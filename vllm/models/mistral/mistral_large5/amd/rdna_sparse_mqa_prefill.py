# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL gfx1151 sparse-MQA FP8 (`fp8_ds_mla`) prefill kernels.

Prefill accelerator for `triton_sparse_mqa_fp8_fwd` in
`vllm/models/mistral/mistral_large5/amd/sparse_mqa_triton.py` on Strix Halo
(`gfx1151`). Matches selected indices, valid/bounds masking, FP32 online softmax,
and `(out, max_logits, lse)` outputs within Triton's own split variance
(96.2%-99.9% bit-exact vs Triton `num_splits=1`, max abs diff <= 0.0078-0.0156,
vs Triton-vs-Triton split variance 71.8%-79.8% bit-exact, max abs diff 0.015625)
with deterministic fixed reduction order for any given index order.

Key architectural elements:
  1. Orientation-2 WMMA (`S^T = K @ Q^T`, `O^T = V^T @ P^T`):
     Every lane `(half, cc)` owns one query head `h = cc` (`0..15`). Online
     softmax row-max and row-sum require only 1 `shuffle_xor(16)` each, `P`
     packs directly into WMMA `B` layout in registers via loop-invariant
     `v_perm_b32` (zero LDS), and `acc` rescaling uses the lane's scalar
     `rescale` with zero broadcasts.
  2. `W_D = 2` Split-D (`D/2 = 128` dims/wave, 64 threads/WG):
     - Each wave aligns exactly to one 128-element `fp8_ds_mla` scale group
       (zero per-group scale branching).
     - `Q[16, 128]` (64 VGPRs) and `acc[16, 128]` (64 VGPRs) stay permanently
       in VGPRs (eliminating Triton's 128x global Q reloads on RDNA).
     - Half the redundant softmax, half the scale loads, 1-add `smem_dot`
       reduction, lightweight 2-wave workgroup barrier and load overlap.
  3. Zero-unpack-perm E4M3 -> BF16 decoder (3.25 ops/byte):
     Uses direct bit alignment into FP16 pairs + `v_fma_mix_f32` (`* scale*256`)
     + 1-op `v_perm_b32` BF16 packing (exact for power-of-two `write_fp8_rows`
     scales since E4M3 has <= 3 mantissa bits so FP32 bits[19:0] == 0).
  4. Two specialized kernels:
     - `flydsl_wd2_bn32_1bar` (TP1 `H=16` / general `H>8`): `BLOCK_N=32`
       unified 32-row softmax (2x fewer rescales, 32-lane non-duplicated
       index/scale loads), double-buffered `smem_dot` (**1 `s_barrier` per 32
       KV rows**, 10 KiB LDS), V0/V1 + `idx_next` +
       `scales_next` async overlap, longest-job-first reverse grid.
     - `flydsl_wd2_bq2_tp2` (TP2 `H<=8`): pairs 2 adjacent query tokens x 8
       heads into 16 WMMA columns (6 KiB LDS) with shared-index fast path
       (1.7x-1.9x faster
       when indices match, e.g. ctx <= 2K or shared prefixes) and V-pipelined
       lossless divergent fallback.

"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151, GFX1201
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    HEAD_SIZE,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

logger = init_logger(__name__)

_LOG2E = math.log2(math.e)
_LOGE2 = math.log(2.0)
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_POS_INF_BITS = 0x7F800000
_SIGN_HI16 = 0x80008000 - (1 << 32)
_NT_STORE_AUX = 1 if GFX1201 else 6  # gfx12 TH_STORE_NT, gfx11 slc | dlc
_MAX_BUF_BYTES = (1 << 31) - 1  # 32-bit signed raw-buffer byte-offset guard
_MIN_PREFILL_TOKENS = 16  # FlyDSL beats Triton from >=16 tokens (2.2x-6.4x at 16-64)
_MIN_TP2_PAIRED_TOKENS = (
    64  # Below 64 tokens, 1-tok/WG saturates 20 WGPs better than 2-tok/WG
)


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _ballot32(cond):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.ballot.i32", [fx.Boolean(cond).ir_value()], [], []
        )
    )


def _exp2_hw(x):
    """Single-instruction hardware v_exp_f32 (matches Triton tl.exp2 on AMDGPU)."""
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.inline_asm(
            f32,
            [fx.Float32(x).ir_value()],
            "v_exp_f32 $0, $1",
            "=v,v",
            has_side_effects=False,
        )
    )


def _log2_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(f32, "llvm.log2.f32", [fx.Float32(x).ir_value()], [], [])
    )


def _maxnum_f32(a, b):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32,
            "llvm.maxnum.f32",
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            [],
            [],
        )
    )


def _wmma_bf16_gfx11(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _kv_load(base, stride, row, offset):
    # The interleaved KV cache can span multiple GiB even for a short prompt.
    # Extend the row number before multiplication, and use a global load.
    addr = base + fx.Int64(row) * fx.Int64(stride) + fx.Int64(offset)
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr.ir_value())
    ty = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    return fx.Vector(llvm.load(ty, ptr, alignment=1), shape=4, dtype=fx.Int32)


def _raw_load_i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(res)


def _store_raw_bf16(ptr, off_elems, val_bf16, aux=_NT_STORE_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_elems) * fx.Int32(2)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i16",
        [
            val_bf16.bitcast(fx.Int16).ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _store_raw_f32(ptr, off_elems, val_f32, aux=_NT_STORE_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_elems) * fx.Int32(4)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            val_f32.bitcast(fx.Int32).ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _decode_4fp8_fast(word, scale256):
    """Zero-unpack-perm 3.25-op/byte OCP E4M3 -> BF16x2 decoder.

    Bit-exact for all power-of-two scales written by `write_fp8_rows` because
    finite E4M3 values have <= 3 mantissa bits (FP32 bits[19:0] are all zero).
    """
    bits13 = ((word >> 1) & 0x3F803F80) | (word & _SIGN_HI16)
    bits02 = ((word << 7) & 0x3F803F80) | ((word << 8) & _SIGN_HI16)
    f0 = bits02.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    f1 = bits13.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    f2 = (bits02 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    f3 = (bits13 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256
    return (
        _perm(f1.bitcast(fx.Int32), f0.bitcast(fx.Int32), 0x07060302),
        _perm(f3.bitcast(fx.Int32), f2.bitcast(fx.Int32), 0x07060302),
    )


def _make_wmma_pair_gfx11(raw8, half):
    b0, b1 = [], []
    for t in range_constexpr(8):
        d = raw8[t]
        od = d.shuffle_xor(16, 32)
        b0.append((half == 0).select(d, od))
        b1.append((half == 0).select(od, d))
    return (
        fx.Vector.from_elements(b0, fx.Int32),
        fx.Vector.from_elements(b1, fx.Int32),
    )


def _pack_probs_fast(probs, sel_p):
    """Exact RNE FP32->BF16 + half-pair pack for non-negative finite probs in [0, 1]."""
    elems = []
    for j in range_constexpr(8):
        u = probs[j].bitcast(fx.Int32)
        rne = u + fx.Int32(0x7FFF) + ((u >> 16) & fx.Int32(1))
        rne_o = rne.shuffle_xor(16, 32)
        elems.append(_perm(rne_o, rne, sel_p))
    return fx.Vector.from_elements(elems, fx.Int32)


# ============================================================================
# Kernel 1: W_D=2, BLOCK_N=32, 1-Barrier Split-D (TP1 H=16 / general H>8)
# ============================================================================
@functools.cache
def _build_wd2_bn32_1bar(HAS_COUNTS: bool = True):
    W_D = 2
    D_W = 128
    D_TILES = 8
    D_HALF = 64
    THREADS = 64

    DOT_STAGE_ELEMS = 2 * W_D * 8 * 32  # 1024 f32 = 4096 B
    DOT_ELEMS = 2 * DOT_STAGE_ELEMS  # 8192 B (double-buffered -> 1 barrier/32!)
    V_WAVE_DW = 8 * 32  # 1024 B/wave (32-dim chunks)
    V_TOTAL_DW = (
        W_D * V_WAVE_DW
    )  # 2048 B -> 10240 B total LDS (12 WGs/WGP = 6 waves/SIMD)

    @flyc.kernel
    def flydsl_sparse_mqa_wd2_bn32_kernel(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
    ):
        qp, idxp, cntp, op, maxp, lsep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (q_t, idx_t, cnt_t, out_t, max_t, lse_t)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_dot = (
            shared.allocate(fx.Array[fx.Float32, DOT_ELEMS, 16])
            .peek()
            .view(fx.make_layout((DOT_ELEMS,), (1,)))
        )
        smem_v = (
            shared.allocate(fx.Array[fx.Int32, V_TOTAL_DW, 16])
            .peek()
            .view(fx.make_layout((V_TOTAL_DW,), (1,)))
        )

        # Longest-job-first reverse grid preserves adjacent-token L2/MALL locality
        token = num_tokens - fx.Int32(1) - fx.block_idx.x
        h_grp = fx.block_idx.y
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        d_wave = wk * D_W
        scale_grp = wk
        head = h_grp * 16 + cc
        head_valid = head < num_heads
        head_safe = head_valid.select(head, fx.Int32(0))

        is_odd_r = (cc & 1) != 0
        sel_v = is_odd_r.select(fx.Int32(0x03020706), fx.Int32(0x05040100))
        sel_p = (half == 0).select(fx.Int32(0x07060302), fx.Int32(0x03020706))

        # Permanent VGPR-resident Q[16, 128] (64 VGPRs)
        q_base_bytes = (token * q_tok_stride + head_safe * q_head_stride + d_wave) * 2
        q_reg = []
        for dt in range_constexpr(D_TILES):
            v0 = _raw_load_v4i32(qp, q_base_bytes, dt * 32, 0)
            v1 = _raw_load_v4i32(qp, q_base_bytes, dt * 32 + 16, 0)
            elems = [
                head_valid.select(e, fx.Int32(0))
                for e in (v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3])
            ]
            q_reg.append(fx.Vector.from_elements(elems, fx.Int32))

        neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
        pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
        max_logit = fx.make_rmem_tensor(1, fx.Float32)
        max_logit[0] = neg_inf
        total = fx.make_rmem_tensor(1, fx.Float32)
        total[0] = fx.Float32(0.0)

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(D_TILES)]
        for dt in range_constexpr(D_TILES):
            accs[dt].fill(0)

        hi = topk
        if const_expr(HAS_COUNTS):
            cnt = _raw_load_i32(cntp, token * 4, 0, 0)
            hi = (cnt < topk).select(cnt, topk)
            hi = (hi > fx.Int32(0)).select(hi, fx.Int32(0))

        idx_base_bytes = token * idx_tok_stride * 4
        v_wave_base = wk * V_WAVE_DW
        r_pair = cc >> 1
        swiz_mask = r_pair * 2
        k_off = d_wave + half * D_HALF
        v_off = HEAD_SIZE + d_wave + half * 16

        def issue_idx(step_i):
            offs = step_i * fx.Int32(32) + lane
            in_r = offs < hi
            raw = in_r.select(
                _raw_load_i32(idxp, idx_base_bytes + offs * 4, 0, 0), fx.Int32(-1)
            )
            val = in_r & (raw >= fx.Int32(0)) & (raw < num_rows)
            safe = val.select(raw, fx.Int32(0))
            vm32 = _ballot32(val)
            return val, vm32, safe

        def issue_scales(val32, rb32):
            sc_v4 = _kv_load(kv_addr, kv_row_stride, rb32, 2 * HEAD_SIZE)
            sk_my = val32.select(
                (scale_grp == 0).select(sc_v4[0], sc_v4[1]).bitcast(fx.Float32)
                * fx.Float32(256.0),
                fx.Float32(0.0),
            )
            sv_my = val32.select(
                (scale_grp == 0).select(sc_v4[2], sc_v4[3]).bitcast(fx.Float32)
                * fx.Float32(256.0),
                fx.Float32(0.0),
            )
            rb_o = rb32.shuffle_xor(16, 32)
            rb0 = (half == 0).select(rb32, rb_o)
            rb1 = (half == 0).select(rb_o, rb32)
            sk_o = sk_my.shuffle_xor(16, 32)
            sk0 = (half == 0).select(sk_my, sk_o)
            sk1 = (half == 0).select(sk_o, sk_my)
            sv_o = sv_my.shuffle_xor(16, 32)
            sv0 = (half == 0).select(sv_my, sv_o)
            sv1 = (half == 0).select(sv_o, sv_my)
            return rb0, rb1, sk0, sk1, sv0, sv1

        def compute_dot(rb, sk):
            dot = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
            k_a = _kv_load(kv_addr, kv_row_stride, rb, k_off)
            k_b = _kv_load(kv_addr, kv_row_stride, rb, k_off + 16)
            k_c = _kv_load(kv_addr, kv_row_stride, rb, k_off + 32)
            k_d = _kv_load(kv_addr, kv_row_stride, rb, k_off + 48)
            fx.rocdl.sched_barrier(0)
            for vi, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                k_bf = []
                for wj in range_constexpr(4):
                    p0, p1 = _decode_4fp8_fast(kv4[wj], sk)
                    k_bf.append(p0)
                    k_bf.append(p1)
                ka0, ka1 = _make_wmma_pair_gfx11(k_bf, half)
                dot = _wmma_bf16_gfx11(ka0, q_reg[vi], dot)
                dot = _wmma_bf16_gfx11(ka1, q_reg[4 + vi], dot)
                fx.rocdl.sched_barrier(0)
            return dot

        def run_pv_chunk(ch, vv4, sv_row, p_b_vec, do_rescale, rescale_val):
            for wj in range_constexpr(4):
                p0, p1 = _decode_4fp8_fast(vv4[wj], sv_row)
                for sub, p in ((0, p0), (1, p1)):
                    ot = p.shuffle_xor(1, 32)
                    packed = _perm(ot, p, sel_v)
                    col_full = half * 16 + (wj * 2 + sub) * 2 + (cc & 1)
                    smem_v[v_wave_base + r_pair * 32 + (col_full ^ swiz_mask)] = packed
            fx.rocdl.sched_barrier(0)
            for ldt in range_constexpr(2):
                dt = ch * 2 + ldt
                cur_acc = accs[dt].load()
                if const_expr(do_rescale):
                    cur_acc = fx.Vector.from_elements(
                        [cur_acc[j] * rescale_val for j in range_constexpr(8)],
                        fx.Float32,
                    )
                d_col = ldt * 16 + cc
                v_a = fx.Vector.from_elements(
                    [
                        smem_v[v_wave_base + rp * 32 + (d_col ^ (rp * 2))]
                        for rp in range_constexpr(8)
                    ],
                    fx.Int32,
                )
                accs[dt].store(_wmma_bf16_gfx11(v_a, p_b_vec, cur_acc))
            fx.rocdl.sched_barrier(0)

        num_steps = (hi + fx.Int32(31)) // fx.Int32(32)
        if num_steps > fx.Int32(0):
            vm_b = fx.make_rmem_tensor(1, fx.Int32)
            rb0_b = fx.make_rmem_tensor(1, fx.Int32)
            rb1_b = fx.make_rmem_tensor(1, fx.Int32)
            sk0_b = fx.make_rmem_tensor(1, fx.Float32)
            sk1_b = fx.make_rmem_tensor(1, fx.Float32)
            sv0_b = fx.make_rmem_tensor(1, fx.Float32)
            sv1_b = fx.make_rmem_tensor(1, fx.Float32)

            v_i0, vm_i0, rb_i0 = issue_idx(fx.Int32(0))
            r0, r1, k0s, k1s, v0s, v1s = issue_scales(v_i0, rb_i0)
            vm_b[0] = vm_i0
            rb0_b[0] = r0
            rb1_b[0] = r1
            sk0_b[0] = k0s
            sk1_b[0] = k1s
            sv0_b[0] = v0s
            sv1_b[0] = v1s

            for step in range(num_steps):
                dot_stage_off = (step & fx.Int32(1)) * fx.Int32(DOT_STAGE_ELEMS)
                vm32 = vm_b[0]
                rb0 = rb0_b[0]
                rb1 = rb1_b[0]
                sk0 = sk0_b[0]
                sk1 = sk1_b[0]
                sv0 = sv0_b[0]
                sv1 = sv1_b[0]
                vmask0 = vm32 & fx.Int32(0xFFFF)
                vmask1 = (vm32 >> 16) & fx.Int32(0xFFFF)

                has_nxt = step + fx.Int32(1) < num_steps
                nxt_s = has_nxt.select(step + fx.Int32(1), fx.Int32(0))
                val_n, vm_n, rb32_n = issue_idx(nxt_s)

                dot0 = compute_dot(rb0, sk0)
                for j in range_constexpr(8):
                    smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot0[j]

                v0_c0 = _kv_load(kv_addr, kv_row_stride, rb0, v_off)
                v0_c1 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 32)

                dot1 = compute_dot(rb1, sk1)
                for j in range_constexpr(8):
                    smem_dot[dot_stage_off + ((W_D + wk) * 8 + j) * 32 + lane] = dot1[j]

                # Single workgroup barrier per 32 KV rows!
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                logits0, valids0 = [], []
                lmax = neg_inf
                for j in range_constexpr(8):
                    s0 = (
                        smem_dot[dot_stage_off + j * 32 + lane]
                        + smem_dot[dot_stage_off + (8 + j) * 32 + lane]
                    )
                    s1 = (
                        smem_dot[dot_stage_off + (16 + j) * 32 + lane]
                        + smem_dot[dot_stage_off + (24 + j) * 32 + lane]
                    )
                    iv0 = (((vmask0 >> (2 * j + half)) & 1) != 0) & head_valid
                    iv1 = (((vmask1 >> (2 * j + half)) & 1) != 0) & head_valid
                    lg0 = iv0.select(s0 * scale_log2, neg_inf)
                    lg1 = iv1.select(s1 * scale_log2, neg_inf)
                    valids0.append(iv0)
                    logits0.append(lg0)
                    lmax = _maxnum_f32(lmax, _maxnum_f32(lg0, lg1))

                tmax = _maxnum_f32(lmax, lmax.shuffle_xor(16, 32))
                cur_max = max_logit[0]
                next_max = _maxnum_f32(cur_max, tmax)
                safe_max = (next_max == neg_inf).select(fx.Float32(0.0), next_max)
                rescale = _exp2_hw(cur_max - safe_max)

                probs0 = [
                    valids0[j].select(_exp2_hw(logits0[j] - safe_max), fx.Float32(0.0))
                    for j in range_constexpr(8)
                ]
                lsum0 = ((probs0[0] + probs0[1]) + (probs0[2] + probs0[3])) + (
                    (probs0[4] + probs0[5]) + (probs0[6] + probs0[7])
                )
                tsum0 = lsum0 + lsum0.shuffle_xor(16, 32)
                p_b0 = _pack_probs_fast(probs0, sel_p)

                v0_c2 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 64)
                v0_c3 = _kv_load(kv_addr, kv_row_stride, rb0, v_off + 96)
                fx.rocdl.sched_barrier(0)
                run_pv_chunk(0, v0_c0, sv0, p_b0, True, rescale)
                run_pv_chunk(1, v0_c1, sv0, p_b0, True, rescale)

                v1_c0 = _kv_load(kv_addr, kv_row_stride, rb1, v_off)
                v1_c1 = _kv_load(kv_addr, kv_row_stride, rb1, v_off + 32)
                fx.rocdl.sched_barrier(0)
                run_pv_chunk(2, v0_c2, sv0, p_b0, True, rescale)
                run_pv_chunk(3, v0_c3, sv0, p_b0, True, rescale)

                sc_v4_n = _kv_load(kv_addr, kv_row_stride, rb32_n, 2 * HEAD_SIZE)

                if vmask1 != fx.Int32(0):
                    probs1 = []
                    for j in range_constexpr(8):
                        s1 = (
                            smem_dot[dot_stage_off + (16 + j) * 32 + lane]
                            + smem_dot[dot_stage_off + (24 + j) * 32 + lane]
                        )
                        iv1 = (((vmask1 >> (2 * j + half)) & 1) != 0) & head_valid
                        probs1.append(
                            iv1.select(
                                _exp2_hw(s1 * scale_log2 - safe_max), fx.Float32(0.0)
                            )
                        )
                    lsum1 = ((probs1[0] + probs1[1]) + (probs1[2] + probs1[3])) + (
                        (probs1[4] + probs1[5]) + (probs1[6] + probs1[7])
                    )
                    tsum1 = lsum1 + lsum1.shuffle_xor(16, 32)
                    total[0] = total[0] * rescale + (tsum0 + tsum1)
                    p_b1 = _pack_probs_fast(probs1, sel_p)
                    v1_c2 = _kv_load(kv_addr, kv_row_stride, rb1, v_off + 64)
                    v1_c3 = _kv_load(kv_addr, kv_row_stride, rb1, v_off + 96)
                    fx.rocdl.sched_barrier(0)
                    run_pv_chunk(0, v1_c0, sv1, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(1, v1_c1, sv1, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(2, v1_c2, sv1, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(3, v1_c3, sv1, p_b1, False, fx.Float32(1.0))
                else:
                    total[0] = total[0] * rescale + tsum0
                max_logit[0] = next_max

                sk_my_n = val_n.select(
                    (scale_grp == 0).select(sc_v4_n[0], sc_v4_n[1]).bitcast(fx.Float32)
                    * fx.Float32(256.0),
                    fx.Float32(0.0),
                )
                sv_my_n = val_n.select(
                    (scale_grp == 0).select(sc_v4_n[2], sc_v4_n[3]).bitcast(fx.Float32)
                    * fx.Float32(256.0),
                    fx.Float32(0.0),
                )
                rb_on = rb32_n.shuffle_xor(16, 32)
                sk_on = sk_my_n.shuffle_xor(16, 32)
                sv_on = sv_my_n.shuffle_xor(16, 32)
                vm_b[0] = vm_n
                rb0_b[0] = (half == 0).select(rb32_n, rb_on)
                rb1_b[0] = (half == 0).select(rb_on, rb32_n)
                sk0_b[0] = (half == 0).select(sk_my_n, sk_on)
                sk1_b[0] = (half == 0).select(sk_on, sk_my_n)
                sv0_b[0] = (half == 0).select(sv_my_n, sv_on)
                sv1_b[0] = (half == 0).select(sv_on, sv_my_n)

        if head_valid:
            tot = total[0]
            ml = max_logit[0]
            nonempty = tot > fx.Float32(0.0)
            denom = nonempty.select(tot, fx.Float32(1.0))
            inv_denom = fx.Float32(1.0) / denom
            out_row_base = token * out_tok_stride + head * out_head_stride + d_wave
            for dt in range_constexpr(D_TILES):
                av = accs[dt].load()
                for j in range_constexpr(8):
                    _store_raw_bf16(
                        op,
                        out_row_base + dt * 16 + 2 * j + half,
                        (av[j] * inv_denom).to(fx.BFloat16),
                    )
            if (wk == fx.Int32(0)) & (half == fx.Int32(0)):
                scalar_idx = token * num_heads + head
                _store_raw_f32(
                    lsep,
                    scalar_idx,
                    nonempty.select(
                        (ml + _log2_f32(denom)) * fx.Float32(_LOGE2), pos_inf
                    ),
                )
                _store_raw_f32(maxp, scalar_idx, ml * fx.Float32(_LOGE2))

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_sparse_mqa_wd2_bn32_kernel(
            q_t,
            kv_addr,
            idx_t,
            cnt_t,
            out_t,
            max_t,
            lse_t,
            q_tok_stride,
            q_head_stride,
            kv_row_stride,
            idx_tok_stride,
            out_tok_stride,
            out_head_stride,
            num_tokens,
            num_rows,
            num_heads,
            topk,
            scale_log2,
        ).launch(grid=[grid_x, grid_y, 1], block=[THREADS, 1, 1], stream=stream)

    return go


# ============================================================================
# Kernel 2: W_D=2 Paired 2-Token x 8-Head TP2 Kernel (H <= 8, 6 KiB LDS)
# ============================================================================
@functools.cache
def _build_wd2_bq2_tp2(HAS_COUNTS: bool = True):
    W_D = 2
    D_W = 128
    D_TILES = 8
    D_HALF = 64
    THREADS = 64

    DOT_STAGE_ELEMS = W_D * 8 * 32  # 2048 B
    DOT_ELEMS = 2 * DOT_STAGE_ELEMS  # 4096 B
    V_WAVE_DW = 8 * 32  # 1024 B/wave
    V_TOTAL_DW = W_D * V_WAVE_DW  # 2048 B -> 6144 B total LDS

    @flyc.kernel
    def flydsl_sparse_mqa_wd2_bq2_tp2_kernel(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
    ):
        qp, idxp, cntp, op, maxp, lsep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (q_t, idx_t, cnt_t, out_t, max_t, lse_t)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_dot = (
            shared.allocate(fx.Array[fx.Float32, DOT_ELEMS, 16])
            .peek()
            .view(fx.make_layout((DOT_ELEMS,), (1,)))
        )
        smem_v = (
            shared.allocate(fx.Array[fx.Int32, V_TOTAL_DW, 16])
            .peek()
            .view(fx.make_layout((V_TOTAL_DW,), (1,)))
        )

        pair_idx = (
            (num_tokens + fx.Int32(1)) // fx.Int32(2) - fx.Int32(1) - fx.block_idx.x
        )
        t0 = pair_idx * fx.Int32(2)
        t1 = t0 + fx.Int32(1)
        has_t1 = t1 < num_tokens
        t1_safe = has_t1.select(t1, t0)

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        d_wave = wk * D_W
        scale_grp = wk
        is_t1_col = cc >= fx.Int32(8)
        my_tok = is_t1_col.select(t1_safe, t0)
        my_head = cc & fx.Int32(7)
        col_valid = (my_head < num_heads) & ((~is_t1_col) | has_t1)
        head_safe = col_valid.select(my_head, fx.Int32(0))

        is_odd_r = (cc & 1) != 0
        sel_v = is_odd_r.select(fx.Int32(0x03020706), fx.Int32(0x05040100))
        sel_p = (half == 0).select(fx.Int32(0x07060302), fx.Int32(0x03020706))

        q_base_bytes = (my_tok * q_tok_stride + head_safe * q_head_stride + d_wave) * 2
        q_frags = []
        for dt in range_constexpr(D_TILES):
            v0 = _raw_load_v4i32(qp, q_base_bytes, dt * 32, 0)
            v1 = _raw_load_v4i32(qp, q_base_bytes, dt * 32 + 16, 0)
            elems = [
                col_valid.select(e, fx.Int32(0))
                for e in (v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3])
            ]
            q_frags.append(fx.Vector.from_elements(elems, fx.Int32))

        neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
        pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
        max_logit = fx.make_rmem_tensor(1, fx.Float32)
        max_logit[0] = neg_inf
        total = fx.make_rmem_tensor(1, fx.Float32)
        total[0] = fx.Float32(0.0)

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(D_TILES)]
        for dt in range_constexpr(D_TILES):
            accs[dt].fill(0)

        hi0 = topk
        hi1 = has_t1.select(topk, fx.Int32(0))
        if const_expr(HAS_COUNTS):
            c0 = _raw_load_i32(cntp, t0 * 4, 0, 0)
            hi0 = (c0 < topk).select(c0, topk)
            hi0 = (hi0 > fx.Int32(0)).select(hi0, fx.Int32(0))
            c1 = has_t1.select(_raw_load_i32(cntp, t1_safe * 4, 0, 0), fx.Int32(0))
            hi1 = (c1 < topk).select(c1, topk)
            hi1 = (hi1 > fx.Int32(0)).select(hi1, fx.Int32(0))
        hi_max = (hi0 > hi1).select(hi0, hi1)

        idx0_bytes = t0 * idx_tok_stride * 4
        idx1_bytes = t1_safe * idx_tok_stride * 4
        v_wave_base = wk * V_WAVE_DW
        r_pair = cc >> 1
        swiz_mask = r_pair * 2
        k_off = d_wave + half * D_HALF
        v_off = HEAD_SIZE + d_wave + half * 16

        def process_tile16(row_safe, row_valid, vmask_col, col_active, stage_bit):
            dot_stage_off = stage_bit * fx.Int32(DOT_STAGE_ELEMS)
            rb = row_safe
            sc_v4 = _kv_load(kv_addr, kv_row_stride, rb, 2 * HEAD_SIZE)
            sk256 = row_valid.select(
                (scale_grp == 0).select(sc_v4[0], sc_v4[1]).bitcast(fx.Float32)
                * fx.Float32(256.0),
                fx.Float32(0.0),
            )
            sv256 = row_valid.select(
                (scale_grp == 0).select(sc_v4[2], sc_v4[3]).bitcast(fx.Float32)
                * fx.Float32(256.0),
                fx.Float32(0.0),
            )

            k_a = _kv_load(kv_addr, kv_row_stride, rb, k_off)
            k_b = _kv_load(kv_addr, kv_row_stride, rb, k_off + 16)
            k_c = _kv_load(kv_addr, kv_row_stride, rb, k_off + 32)
            k_d = _kv_load(kv_addr, kv_row_stride, rb, k_off + 48)
            v_c0 = _kv_load(kv_addr, kv_row_stride, rb, v_off)
            v_c1 = _kv_load(kv_addr, kv_row_stride, rb, v_off + 32)
            fx.rocdl.sched_barrier(0)

            dot_t = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
            for vi, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                k_bf = []
                for wj in range_constexpr(4):
                    p0, p1 = _decode_4fp8_fast(kv4[wj], sk256)
                    k_bf.append(p0)
                    k_bf.append(p1)
                ka0, ka1 = _make_wmma_pair_gfx11(k_bf, half)
                dot_t = _wmma_bf16_gfx11(ka0, q_frags[vi], dot_t)
                dot_t = _wmma_bf16_gfx11(ka1, q_frags[4 + vi], dot_t)
                fx.rocdl.sched_barrier(0)

            for j in range_constexpr(8):
                smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot_t[j]
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            logits, valids = [], []
            for j in range_constexpr(8):
                s_val = (
                    smem_dot[dot_stage_off + j * 32 + lane]
                    + smem_dot[dot_stage_off + (8 + j) * 32 + lane]
                )
                iv = (((vmask_col >> (2 * j + half)) & 1) != 0) & col_active
                valids.append(iv)
                logits.append(iv.select(s_val * scale_log2, neg_inf))

            m01 = _maxnum_f32(logits[0], logits[1])
            m23 = _maxnum_f32(logits[2], logits[3])
            m45 = _maxnum_f32(logits[4], logits[5])
            m67 = _maxnum_f32(logits[6], logits[7])
            lmax = _maxnum_f32(_maxnum_f32(m01, m23), _maxnum_f32(m45, m67))
            tmax = _maxnum_f32(lmax, lmax.shuffle_xor(16, 32))
            cur_max = max_logit[0]
            next_max = _maxnum_f32(cur_max, tmax)
            safe_max = (next_max == neg_inf).select(fx.Float32(0.0), next_max)
            rescale = col_active.select(_exp2_hw(cur_max - safe_max), fx.Float32(1.0))

            probs = [
                valids[j].select(_exp2_hw(logits[j] - safe_max), fx.Float32(0.0))
                for j in range_constexpr(8)
            ]
            lsum = ((probs[0] + probs[1]) + (probs[2] + probs[3])) + (
                (probs[4] + probs[5]) + (probs[6] + probs[7])
            )
            total[0] = col_active.select(
                total[0] * rescale + (lsum + lsum.shuffle_xor(16, 32)), total[0]
            )
            max_logit[0] = col_active.select(next_max, cur_max)
            p_b = _pack_probs_fast(probs, sel_p)

            v_c2 = _kv_load(kv_addr, kv_row_stride, rb, v_off + 64)
            v_c3 = _kv_load(kv_addr, kv_row_stride, rb, v_off + 96)
            fx.rocdl.sched_barrier(0)
            for ch, vv4 in ((0, v_c0), (1, v_c1), (2, v_c2), (3, v_c3)):
                for wj in range_constexpr(4):
                    p0, p1 = _decode_4fp8_fast(vv4[wj], sv256)
                    for sub, p in ((0, p0), (1, p1)):
                        ot = p.shuffle_xor(1, 32)
                        packed = _perm(ot, p, sel_v)
                        col_full = half * 16 + (wj * 2 + sub) * 2 + (cc & 1)
                        smem_v[v_wave_base + r_pair * 32 + (col_full ^ swiz_mask)] = (
                            packed
                        )
                fx.rocdl.sched_barrier(0)
                for ldt in range_constexpr(2):
                    dt = ch * 2 + ldt
                    ca = accs[dt].load()
                    sa = fx.Vector.from_elements(
                        [ca[j] * rescale for j in range_constexpr(8)], fx.Float32
                    )
                    d_col = ldt * 16 + cc
                    va = fx.Vector.from_elements(
                        [
                            smem_v[v_wave_base + rp * 32 + (d_col ^ (rp * 2))]
                            for rp in range_constexpr(8)
                        ],
                        fx.Int32,
                    )
                    accs[dt].store(_wmma_bf16_gfx11(va, p_b, sa))
                fx.rocdl.sched_barrier(0)

        stage_ctr = fx.make_rmem_tensor(1, fx.Int32)
        stage_ctr[0] = fx.Int32(0)
        num_steps = (hi_max + fx.Int32(15)) // fx.Int32(16)
        for step in range(num_steps):
            pos = step * fx.Int32(16)
            offs = pos + cc
            in_r0 = offs < hi0
            in_r1 = offs < hi1
            raw0 = in_r0.select(
                _raw_load_i32(idxp, idx0_bytes + offs * 4, 0, 0), fx.Int32(-1)
            )
            raw1 = in_r1.select(
                _raw_load_i32(idxp, idx1_bytes + offs * 4, 0, 0), fx.Int32(-1)
            )
            val0 = in_r0 & (raw0 >= fx.Int32(0)) & (raw0 < num_rows)
            val1 = in_r1 & (raw1 >= fx.Int32(0)) & (raw1 < num_rows)
            safe0 = val0.select(raw0, fx.Int32(0))
            safe1 = val1.select(raw1, fx.Int32(0))
            vm0 = _ballot32(val0)
            vm1 = _ballot32(val1)
            mismatch = val0 & val1 & (safe0 != safe1)
            if (_ballot32(mismatch) & fx.Int32(0xFFFF)) == fx.Int32(0):
                st = stage_ctr[0]
                process_tile16(
                    val0.select(safe0, safe1),
                    val0 | val1,
                    is_t1_col.select(vm1, vm0),
                    col_valid,
                    st & fx.Int32(1),
                )
                stage_ctr[0] = st + fx.Int32(1)
            else:
                st = stage_ctr[0]
                if (vm0 & fx.Int32(0xFFFF)) != fx.Int32(0):
                    process_tile16(
                        safe0, val0, vm0, col_valid & (~is_t1_col), st & fx.Int32(1)
                    )
                    st = st + fx.Int32(1)
                if (vm1 & fx.Int32(0xFFFF)) != fx.Int32(0):
                    process_tile16(
                        safe1, val1, vm1, col_valid & is_t1_col, st & fx.Int32(1)
                    )
                    st = st + fx.Int32(1)
                stage_ctr[0] = st

        if col_valid:
            tot = total[0]
            ml = max_logit[0]
            nonempty = tot > fx.Float32(0.0)
            denom = nonempty.select(tot, fx.Float32(1.0))
            inv_denom = fx.Float32(1.0) / denom
            ob = my_tok * out_tok_stride + my_head * out_head_stride + d_wave
            for dt in range_constexpr(D_TILES):
                av = accs[dt].load()
                for j in range_constexpr(8):
                    _store_raw_bf16(
                        op,
                        ob + dt * 16 + 2 * j + half,
                        (av[j] * inv_denom).to(fx.BFloat16),
                    )
            if (wk == fx.Int32(0)) & (half == fx.Int32(0)):
                sidx = my_tok * num_heads + my_head
                _store_raw_f32(
                    lsep,
                    sidx,
                    nonempty.select(
                        (ml + _log2_f32(denom)) * fx.Float32(_LOGE2), pos_inf
                    ),
                )
                _store_raw_f32(maxp, sidx, ml * fx.Float32(_LOGE2))

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        kv_addr: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int32,
        idx_tok_stride: fx.Int32,
        out_tok_stride: fx.Int32,
        out_head_stride: fx.Int32,
        num_tokens: fx.Int32,
        num_rows: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_sparse_mqa_wd2_bq2_tp2_kernel(
            q_t,
            kv_addr,
            idx_t,
            cnt_t,
            out_t,
            max_t,
            lse_t,
            q_tok_stride,
            q_head_stride,
            kv_row_stride,
            idx_tok_stride,
            out_tok_stride,
            out_head_stride,
            num_tokens,
            num_rows,
            num_heads,
            topk,
            scale_log2,
        ).launch(grid=[grid_x, 1, 1], block=[THREADS, 1, 1], stream=stream)

    return go


def _can_use_flydsl_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    out: torch.Tensor,
    num_splits: int | None,
) -> bool:
    if not GFX1151:
        return False
    if num_splits not in (None, 1):
        return False
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or q.shape[-1] != HEAD_SIZE
        or q.stride(-1) != 1
    ):
        return False
    if (
        kv.device != q.device
        or kv.dtype != torch.uint8
        or kv.shape[1:] != (1, FP8_ROW_BYTES)
        or kv.stride(-1) != 1
    ):
        return False
    tokens, heads, _ = q.shape
    if (
        tokens < _MIN_PREFILL_TOKENS
        or heads <= 0
        or out.dtype != q.dtype
        or not kv.shape[0]
    ):
        return False
    if (
        indices.ndim != 3
        or not indices.shape[-1]
        or indices.shape[:2] != (tokens, 1)
        or indices.stride(-1) != 1
        or indices.dtype != torch.int32
    ):
        return False
    if topk_length is not None and (
        topk_length.shape != (tokens,)
        or not topk_length.is_contiguous()
        or topk_length.dtype != torch.int32
    ):
        return False
    # The KV cache uses global loads. Other tensors use 32-bit raw buffers.
    q_max_bytes = (
        (tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE
    ) * 2
    out_max_bytes = (
        (tokens - 1) * out.stride(0) + (heads - 1) * out.stride(1) + HEAD_SIZE
    ) * 2
    if max(kv.shape[0], kv.stride(0)) >= (1 << 31):
        return False
    idx_max_bytes = ((tokens - 1) * indices.stride(0) + indices.shape[-1]) * 4
    return max(q_max_bytes, out_max_bytes, idx_max_bytes) <= _MAX_BUF_BYTES


def _flat_span_view(t: torch.Tensor, span_elems: int) -> torch.Tensor:
    """Return a 1D view covering the full strided span so AMD raw buffer descriptors
    never clamp out-of-numel accesses on non-contiguous slices."""
    return t.as_strided((span_elems,), (1,))


def flydsl_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None,
    out: torch.Tensor,
    num_splits: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return None for layouts requiring the Triton implementation."""
    if not _can_use_flydsl_prefill(q, kv, indices, topk_length, out, num_splits):
        return None
    tokens, heads, _ = q.shape
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    has_counts = topk_length is not None
    q_span = (tokens - 1) * q.stride(0) + (heads - 1) * q.stride(1) + HEAD_SIZE
    out_span = (tokens - 1) * out.stride(0) + (heads - 1) * out.stride(1) + HEAD_SIZE
    idx_span = (tokens - 1) * indices.stride(0) + indices.shape[-1]
    q_arg = _flat_span_view(q, q_span)
    out_arg = _flat_span_view(out, out_span)
    logger.info_once(
        "Using FlyDSL sparse MQA prefill on gfx1151 (%d KV rows, %d-byte stride)",
        kv.shape[0],
        kv.stride(0),
    )
    kv_arg = kv.data_ptr()
    idx_arg = _flat_span_view(indices, idx_span)
    cnt_arg = topk_length if has_counts else idx_arg

    stream = torch.cuda.current_stream(q.device)
    if heads <= 8 and tokens >= _MIN_TP2_PAIRED_TOKENS:
        fn = _build_wd2_bq2_tp2(has_counts)
        _run_compiled(
            fn,
            q_arg,
            kv_arg,
            idx_arg,
            cnt_arg,
            out_arg,
            max_logits,
            lse,
            int(q.stride(0)),
            int(q.stride(1)),
            int(kv.stride(0)),
            int(indices.stride(0)),
            int(out.stride(0)),
            int(out.stride(1)),
            int(tokens),
            int(kv.shape[0]),
            int(heads),
            int(indices.shape[-1]),
            float(sm_scale * _LOG2E),
            int((tokens + 1) // 2),
            stream,
        )
    else:
        fn = _build_wd2_bn32_1bar(has_counts)
        groups = (heads + 15) // 16
        _run_compiled(
            fn,
            q_arg,
            kv_arg,
            idx_arg,
            cnt_arg,
            out_arg,
            max_logits,
            lse,
            int(q.stride(0)),
            int(q.stride(1)),
            int(kv.stride(0)),
            int(indices.stride(0)),
            int(out.stride(0)),
            int(out.stride(1)),
            int(tokens),
            int(kv.shape[0]),
            int(heads),
            int(indices.shape[-1]),
            float(sm_scale * _LOG2E),
            int(tokens),
            int(groups),
            stream,
        )
    return out, max_logits, lse
