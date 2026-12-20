# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired and single-query sparse MQA for gfx1201 TP2 with 64-bit KV addressing."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.runtime.device import get_rocm_arch

from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd import rdna_decode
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
_MAX_BUF_BYTES = (1 << 31) - 1
_MIN_PREFILL_TOKENS = 32
_MIN_TP2_PAIRED_TOKENS = 256


def is_target_gfx12() -> bool:
    return get_rocm_arch().startswith("gfx120")


def nt_store_aux(is_gfx12: bool) -> int:
    return 1 if is_gfx12 else 6  # gfx12 TH_STORE_NT=1, gfx11 slc|dlc=6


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


def _wmma_bf16_16x16x16(a, b, c, is_gfx12: bool):
    n_bf16 = 8 if is_gfx12 else 16
    ty = ir.VectorType.get([n_bf16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _zext_i64(x):
    """Unsigned zero-extend Int32 -> Int64."""
    i64 = ir.IntegerType.get_signless(64)
    return fx.Int64(llvm.zext(i64, fx.Int32(x).ir_value()))


def _trunc_i32(x):
    """Truncate Int64 -> Int32 (low 32 bits)."""
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(arith.trunci(i32, fx.Int64(x).ir_value()))


def _global_load_v4i32(base_i64, off_i64, imm_bytes: int = 0):
    """64-bit global_load_b128 for arbitrary >4 GiB / interleaved KV caches."""
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    addr = fx.Int64(base_i64) + fx.Int64(off_i64) + fx.Int64(imm_bytes)
    ptr_ty = ir.Type.parse("!llvm.ptr<1>")
    p = llvm.inttoptr(ptr_ty, addr.ir_value())
    res = llvm.load(v4i32, p, alignment=16)
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _join_i64(lo_i32, hi_i32):
    """Recombine (lo_i32, hi_i32) into 64-bit offset."""
    return (_zext_i64(hi_i32) << fx.Int64(32)) | _zext_i64(lo_i32)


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


def _store_raw_v4i32(ptr, voff_bytes, vec4, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _store_raw_bf16(ptr, off_elems, val_bf16, aux=0):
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


def _store_raw_f32(ptr, off_elems, val_f32, aux=0):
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


def _pack_f32_pair_rtne(x0, x1):
    u0 = fx.Float32(x0).bitcast(fx.Int32)
    r0 = u0 + fx.Int32(0x7FFF) + ((u0 >> 16) & fx.Int32(1))
    u1 = fx.Float32(x1).bitcast(fx.Int32)
    r1 = u1 + fx.Int32(0x7FFF) + ((u1 >> 16) & fx.Int32(1))
    return _perm(r1, r0, 0x07060302)


def _decode_4fp8_fast(word, scale_arg, use_hw_fp8: bool):
    """OCP E4M3 (4 bytes in i32) -> 2x BF16x2 words.

    - `use_hw_fp8=False`: bit-align to FP16 + `v_fma_mix_f32` (`* scale*256`) +
      `v_perm_b32` (13 ops/4B, works on gfx1151 & gfx1201).
    - `use_hw_fp8=True` (gfx1201 only): `v_cvt_f32_fp8` (`byte_sel=0..3`) +
      `v_mul_f32` (`* scale`) + `v_perm_b32` (10 ops/4B).
    Both are bit-exact for power-of-two `write_fp8_rows` scales.
    """
    if use_hw_fp8:
        f32 = fx.Float32.ir_type
        w_ir = fx.Int32(word).ir_value()
        f0 = (
            fx.Float32(
                llvm.call_intrinsic(
                    f32,
                    "llvm.amdgcn.cvt.f32.fp8",
                    [w_ir, fx.Int32(0).ir_value()],
                    [],
                    [],
                )
            )
            * scale_arg
        )
        f1 = (
            fx.Float32(
                llvm.call_intrinsic(
                    f32,
                    "llvm.amdgcn.cvt.f32.fp8",
                    [w_ir, fx.Int32(1).ir_value()],
                    [],
                    [],
                )
            )
            * scale_arg
        )
        f2 = (
            fx.Float32(
                llvm.call_intrinsic(
                    f32,
                    "llvm.amdgcn.cvt.f32.fp8",
                    [w_ir, fx.Int32(2).ir_value()],
                    [],
                    [],
                )
            )
            * scale_arg
        )
        f32_3 = (
            fx.Float32(
                llvm.call_intrinsic(
                    f32,
                    "llvm.amdgcn.cvt.f32.fp8",
                    [w_ir, fx.Int32(3).ir_value()],
                    [],
                    [],
                )
            )
            * scale_arg
        )
        return (
            _perm(f1.bitcast(fx.Int32), f0.bitcast(fx.Int32), 0x07060302),
            _perm(f32_3.bitcast(fx.Int32), f2.bitcast(fx.Int32), 0x07060302),
        )
    bits13 = ((word >> 1) & 0x3F803F80) | (word & _SIGN_HI16)
    bits02 = ((word << 7) & 0x3F803F80) | ((word << 8) & _SIGN_HI16)
    f0 = bits02.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale_arg
    f1 = bits13.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale_arg
    f2 = (bits02 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale_arg
    f3 = (bits13 >> 16).to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale_arg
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


def _pack_probs_fast(probs, sel_p, is_gfx12: bool):
    """Exact RNE FP32->BF16 packing directly into WMMA B layout in registers."""
    if is_gfx12:
        # On gfx1201, probs[0..7] in lane (half, cc) ALREADY are k_row = half*8 + 0..7
        # for head = cc -> ZERO shuffle_xor(16)!
        return fx.Vector.from_elements(
            [
                _pack_f32_pair_rtne(probs[2 * i], probs[2 * i + 1])
                for i in range_constexpr(4)
            ],
            fx.Int32,
        )
    elems = []
    for j in range_constexpr(8):
        u = probs[j].bitcast(fx.Int32)
        rne = u + fx.Int32(0x7FFF) + ((u >> 16) & fx.Int32(1))
        rne_o = rne.shuffle_xor(16, 32)
        elems.append(_perm(rne_o, rne, sel_p))
    return fx.Vector.from_elements(elems, fx.Int32)


def _smem_v_addr_gfx12(v_wave_base, rp, col):
    """Bank-conflict-free V tile address for wave stores and split reads."""
    return (
        v_wave_base
        + rp * fx.Int32(32)
        + (rp >> 2) * fx.Int32(16)
        + (col ^ (rp * fx.Int32(2)))
    )


# ============================================================================
# Kernel 1a: W_D=1, BLOCK_N=16, ZERO-BARRIER Single-Wave (gfx1201 only, 1 KiB LDS)
# ============================================================================
@functools.cache
def _build_bn32(
    W_D: int = 2,
    HAS_COUNTS: bool = True,
    IS_GFX12: bool = True,
    USE_HW_FP8: bool = False,
):
    assert (not USE_HW_FP8) or IS_GFX12
    assert W_D == 2
    D_W = HEAD_SIZE // W_D  # 256 (W_D=1) or 128 (W_D=2)
    D_TILES = D_W // 16  # 16 (W_D=1) or 8 (W_D=2)
    D_CHUNKS = D_W // 32  # 8 (W_D=1) or 4 (W_D=2)
    D_HALF = D_W // 2  # 64 (for gfx11 W_D=2)
    THREADS = W_D * 32
    SCALE_MUL = 1.0 if USE_HW_FP8 else 256.0
    STORE_AUX = nt_store_aux(IS_GFX12)

    DOT_STAGE_ELEMS = (2 * W_D * 8 * 32) if W_D > 1 else 1
    DOT_ELEMS = (2 * DOT_STAGE_ELEMS) if W_D > 1 else 1
    V_WAVE_DW = 272 if IS_GFX12 else (8 * 32)
    V_TOTAL_DW = W_D * V_WAVE_DW

    @flyc.kernel
    def flydsl_sparse_mqa_bn32_kernel(
        q_t: fx.Tensor,
        kv_base: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int64,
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
        smem_v = (
            shared.allocate(fx.Array[fx.Int32, V_TOTAL_DW, 16])
            .peek()
            .view(fx.make_layout((V_TOTAL_DW,), (1,)))
        )
        if const_expr(W_D > 1):
            smem_dot = (
                shared.allocate(fx.Array[fx.Float32, DOT_ELEMS, 16])
                .peek()
                .view(fx.make_layout((DOT_ELEMS,), (1,)))
            )
        else:
            smem_dot = smem_v

        token = num_tokens - fx.Int32(1) - fx.block_idx.x
        h_grp = fx.block_idx.y
        tid = fx.thread_idx.x
        wk = tid // 32 if const_expr(W_D > 1) else fx.Int32(0)
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        d_wave = wk * fx.Int32(D_W)
        head = h_grp * fx.Int32(16) + cc
        head_valid = head < num_heads
        head_safe = head_valid.select(head, fx.Int32(0))

        is_odd_r = (cc & 1) != 0
        sel_v = is_odd_r.select(fx.Int32(0x03020706), fx.Int32(0x05040100))
        sel_p = (half == 0).select(fx.Int32(0x07060302), fx.Int32(0x03020706))

        # Permanent VGPR-resident Q
        # On gfx1201, 32-dim pairing: for chunk g=0..D_CHUNKS-1,
        #   q_reg[2*g]   = d = g*32 + half*16 + 0..7   (v4i32)
        #   q_reg[2*g+1] = d = g*32 + half*16 + 8..15  (v4i32)
        q_base_bytes = (
            token * q_tok_stride + head_safe * q_head_stride + d_wave
        ) * fx.Int32(2)
        q_reg = []
        if const_expr(IS_GFX12):
            for g in range_constexpr(D_CHUNKS):
                q_off = g * 64 + half * fx.Int32(32)
                v0 = _raw_load_v4i32(qp, q_base_bytes + q_off, 0, 0)
                v1 = _raw_load_v4i32(qp, q_base_bytes + q_off, 16, 0)
                q_reg.append(
                    fx.Vector.from_elements(
                        [
                            head_valid.select(v0[i], fx.Int32(0))
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                )
                q_reg.append(
                    fx.Vector.from_elements(
                        [
                            head_valid.select(v1[i], fx.Int32(0))
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                )
        else:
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

        idx_base_bytes = token * idx_tok_stride * fx.Int32(4)
        v_wave_base = wk * fx.Int32(V_WAVE_DW)
        r_pair = cc >> 1
        swiz_mask = r_pair * fx.Int32(2)
        k_off64 = _zext_i64(
            (d_wave + half * fx.Int32(16))
            if const_expr(IS_GFX12)
            else (d_wave + half * fx.Int32(D_HALF))
        )
        v_off64 = _zext_i64(fx.Int32(HEAD_SIZE) + d_wave + half * fx.Int32(16))

        def issue_idx(step_i):
            offs = step_i * fx.Int32(32) + lane
            in_r = offs < hi
            raw = in_r.select(
                _raw_load_i32(idxp, idx_base_bytes + offs * 4, 0, 0), fx.Int32(-1)
            )
            val = in_r & (raw >= fx.Int32(0)) & (raw < num_rows)
            safe = val.select(raw, fx.Int32(0))
            vm32 = _ballot32(val)
            rb64 = _zext_i64(safe) * kv_row_stride
            return val, vm32, rb64

        def unpack_scales(val32, rb64, sc_v4):
            smul = fx.Float32(SCALE_MUL)
            rb_lo = _trunc_i32(rb64)
            rb_hi = _trunc_i32(rb64 >> fx.Int64(32))
            rb_lo_o = rb_lo.shuffle_xor(16, 32)
            rb_hi_o = rb_hi.shuffle_xor(16, 32)
            rb0 = _join_i64(
                (half == 0).select(rb_lo, rb_lo_o), (half == 0).select(rb_hi, rb_hi_o)
            )
            rb1 = _join_i64(
                (half == 0).select(rb_lo_o, rb_lo), (half == 0).select(rb_hi_o, rb_hi)
            )
            sk_my = val32.select(
                (wk == 0).select(sc_v4[0], sc_v4[1]).bitcast(fx.Float32) * smul,
                fx.Float32(0.0),
            )
            sv_my = val32.select(
                (wk == 0).select(sc_v4[2], sc_v4[3]).bitcast(fx.Float32) * smul,
                fx.Float32(0.0),
            )
            sk_o = sk_my.shuffle_xor(16, 32)
            sv_o = sv_my.shuffle_xor(16, 32)
            return (
                rb0,
                rb1,
                (half == 0).select(sk_my, sk_o),
                (half == 0).select(sk_o, sk_my),
                (half == 0).select(sv_my, sv_o),
                (half == 0).select(sv_o, sv_my),
            )

        def compute_dot(rb, sk_a, sk_b=None):
            dot = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
            if const_expr(IS_GFX12):
                k_a = _global_load_v4i32(kv_base, rb + k_off64, 0)
                k_b = _global_load_v4i32(kv_base, rb + k_off64, 32)
                k_c = _global_load_v4i32(kv_base, rb + k_off64, 64)
                k_d = _global_load_v4i32(kv_base, rb + k_off64, 96)
                fx.rocdl.sched_barrier(0)
                for g, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                    p0, p1 = _decode_4fp8_fast(kv4[0], sk_a, USE_HW_FP8)
                    p2, p3 = _decode_4fp8_fast(kv4[1], sk_a, USE_HW_FP8)
                    p4, p5 = _decode_4fp8_fast(kv4[2], sk_a, USE_HW_FP8)
                    p6, p7 = _decode_4fp8_fast(kv4[3], sk_a, USE_HW_FP8)
                    ka0 = fx.Vector.from_elements([p0, p1, p2, p3], fx.Int32)
                    ka1 = fx.Vector.from_elements([p4, p5, p6, p7], fx.Int32)
                    dot = _wmma_bf16_16x16x16(ka0, q_reg[2 * g], dot, True)
                    dot = _wmma_bf16_16x16x16(ka1, q_reg[2 * g + 1], dot, True)
                    fx.rocdl.sched_barrier(0)
            else:
                k_a = _global_load_v4i32(kv_base, rb + k_off64, 0)
                k_b = _global_load_v4i32(kv_base, rb + k_off64, 16)
                k_c = _global_load_v4i32(kv_base, rb + k_off64, 32)
                k_d = _global_load_v4i32(kv_base, rb + k_off64, 48)
                fx.rocdl.sched_barrier(0)
                for vi, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                    k_bf = []
                    for wj in range_constexpr(4):
                        p0, p1 = _decode_4fp8_fast(kv4[wj], sk_a, False)
                        k_bf.append(p0)
                        k_bf.append(p1)
                    ka0, ka1 = _make_wmma_pair_gfx11(k_bf, half)
                    dot = _wmma_bf16_16x16x16(ka0, q_reg[vi], dot, False)
                    dot = _wmma_bf16_16x16x16(ka1, q_reg[4 + vi], dot, False)
                    fx.rocdl.sched_barrier(0)
            return dot

        def run_pv_chunk(ch, vv4, sv_row, p_b_vec, do_rescale, rescale_val):
            for wj in range_constexpr(4):
                p0, p1 = _decode_4fp8_fast(vv4[wj], sv_row, USE_HW_FP8)
                for sub, p in ((0, p0), (1, p1)):
                    ot = p.shuffle_xor(1, 32)
                    packed = _perm(ot, p, sel_v)
                    col_full = (
                        half * fx.Int32(16) + fx.Int32((wj * 2 + sub) * 2) + (cc & 1)
                    )
                    if const_expr(IS_GFX12):
                        smem_v[_smem_v_addr_gfx12(v_wave_base, r_pair, col_full)] = (
                            packed
                        )
                    else:
                        smem_v[
                            v_wave_base + r_pair * fx.Int32(32) + (col_full ^ swiz_mask)
                        ] = packed
            fx.rocdl.sched_barrier(0)
            for ldt in range_constexpr(2):
                dt = ch * 2 + ldt
                cur_acc = accs[dt].load()
                if const_expr(do_rescale):
                    cur_acc = fx.Vector.from_elements(
                        [cur_acc[j] * rescale_val for j in range_constexpr(8)],
                        fx.Float32,
                    )
                d_col = fx.Int32(ldt * 16) + cc
                if const_expr(IS_GFX12):
                    rp_base = half * fx.Int32(4)
                    v_a = fx.Vector.from_elements(
                        [
                            smem_v[
                                _smem_v_addr_gfx12(
                                    v_wave_base, rp_base + fx.Int32(i), d_col
                                )
                            ]
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                else:
                    v_a = fx.Vector.from_elements(
                        [
                            smem_v[
                                v_wave_base
                                + fx.Int32(rp * 32)
                                + (d_col ^ fx.Int32(rp * 2))
                            ]
                            for rp in range_constexpr(8)
                        ],
                        fx.Int32,
                    )
                accs[dt].store(_wmma_bf16_16x16x16(v_a, p_b_vec, cur_acc, IS_GFX12))
            fx.rocdl.sched_barrier(0)

        num_steps = (hi + fx.Int32(31)) // fx.Int32(32)
        if num_steps > fx.Int32(0):
            vm_b = fx.make_rmem_tensor(1, fx.Int32)
            rb0_b = fx.make_rmem_tensor(1, fx.Int64)
            rb1_b = fx.make_rmem_tensor(1, fx.Int64)
            sk0a_b = fx.make_rmem_tensor(1, fx.Float32)
            sk1a_b = fx.make_rmem_tensor(1, fx.Float32)
            sv0a_b = fx.make_rmem_tensor(1, fx.Float32)
            sv1a_b = fx.make_rmem_tensor(1, fx.Float32)

            v_i0, vm_i0, rb_i0 = issue_idx(fx.Int32(0))
            sc_i0 = _global_load_v4i32(kv_base, rb_i0, 2 * HEAD_SIZE)
            vm_b[0] = vm_i0
            r0, r1, k0a, k1a, v0a, v1a = unpack_scales(v_i0, rb_i0, sc_i0)
            rb0_b[0] = r0
            rb1_b[0] = r1
            sk0a_b[0] = k0a
            sk1a_b[0] = k1a
            sv0a_b[0] = v0a
            sv1a_b[0] = v1a

            for step in range(num_steps):
                vm32 = vm_b[0]
                rb0 = rb0_b[0]
                rb1 = rb1_b[0]
                sk0a = sk0a_b[0]
                sk1a = sk1a_b[0]
                sv0a = sv0a_b[0]
                sv1a = sv1a_b[0]
                vmask0 = vm32 & fx.Int32(0xFFFF)
                vmask1 = (vm32 >> 16) & fx.Int32(0xFFFF)

                has_nxt = step + fx.Int32(1) < num_steps
                nxt_s = has_nxt.select(step + fx.Int32(1), fx.Int32(0))
                val_n, vm_n, rb64_n = issue_idx(nxt_s)

                dot0 = compute_dot(rb0, sk0a)
                dot_stage_off = (step & fx.Int32(1)) * fx.Int32(DOT_STAGE_ELEMS)
                for j in range_constexpr(8):
                    smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot0[j]

                v0_c0 = _global_load_v4i32(kv_base, rb0 + v_off64, 0)
                v0_c1 = _global_load_v4i32(kv_base, rb0 + v_off64, 32)

                dot1 = compute_dot(rb1, sk1a)
                for j in range_constexpr(8):
                    smem_dot[dot_stage_off + ((W_D + wk) * 8 + j) * 32 + lane] = dot1[j]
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
                    bit_idx = (
                        (half * fx.Int32(8) + fx.Int32(j))
                        if const_expr(IS_GFX12)
                        else (fx.Int32(2 * j) + half)
                    )
                    iv0 = (((vmask0 >> bit_idx) & 1) != 0) & head_valid
                    iv1 = (((vmask1 >> bit_idx) & 1) != 0) & head_valid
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
                p_b0 = _pack_probs_fast(probs0, sel_p, IS_GFX12)

                v0_c2 = _global_load_v4i32(kv_base, rb0 + v_off64, 64)
                v0_c3 = _global_load_v4i32(kv_base, rb0 + v_off64, 96)
                fx.rocdl.sched_barrier(0)
                run_pv_chunk(0, v0_c0, sv0a, p_b0, True, rescale)
                run_pv_chunk(1, v0_c1, sv0a, p_b0, True, rescale)

                v1_c0 = _global_load_v4i32(kv_base, rb1 + v_off64, 0)
                v1_c1 = _global_load_v4i32(kv_base, rb1 + v_off64, 32)
                fx.rocdl.sched_barrier(0)
                run_pv_chunk(2, v0_c2, sv0a, p_b0, True, rescale)
                run_pv_chunk(3, v0_c3, sv0a, p_b0, True, rescale)

                sc_v4_n = _global_load_v4i32(kv_base, rb64_n, 2 * HEAD_SIZE)

                if vmask1 != fx.Int32(0):
                    probs1 = []
                    for j in range_constexpr(8):
                        bit_idx = (
                            (half * fx.Int32(8) + fx.Int32(j))
                            if const_expr(IS_GFX12)
                            else (fx.Int32(2 * j) + half)
                        )
                        iv1 = (((vmask1 >> bit_idx) & 1) != 0) & head_valid
                        s1 = (
                            smem_dot[dot_stage_off + (16 + j) * 32 + lane]
                            + smem_dot[dot_stage_off + (24 + j) * 32 + lane]
                        )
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
                    p_b1 = _pack_probs_fast(probs1, sel_p, IS_GFX12)
                    v1_c2 = _global_load_v4i32(kv_base, rb1 + v_off64, 64)
                    v1_c3 = _global_load_v4i32(kv_base, rb1 + v_off64, 96)
                    fx.rocdl.sched_barrier(0)
                    run_pv_chunk(0, v1_c0, sv1a, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(1, v1_c1, sv1a, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(2, v1_c2, sv1a, p_b1, False, fx.Float32(1.0))
                    run_pv_chunk(3, v1_c3, sv1a, p_b1, False, fx.Float32(1.0))
                else:
                    total[0] = total[0] * rescale + tsum0
                max_logit[0] = next_max

                vm_b[0] = vm_n
                r0, r1, k0a, k1a, v0a, v1a = unpack_scales(val_n, rb64_n, sc_v4_n)
                rb0_b[0] = r0
                rb1_b[0] = r1
                sk0a_b[0] = k0a
                sk1a_b[0] = k1a
                sv0a_b[0] = v0a
                sv1a_b[0] = v1a

        if head_valid:
            tot = total[0]
            ml = max_logit[0]
            nonempty = tot > fx.Float32(0.0)
            denom = nonempty.select(tot, fx.Float32(1.0))
            inv_denom = fx.Float32(1.0) / denom
            out_row_base = token * out_tok_stride + head * out_head_stride + d_wave
            for dt in range_constexpr(D_TILES):
                av = accs[dt].load()
                if const_expr(IS_GFX12):
                    # 8 contiguous BF16 elements (d = dt*16 + half*8 + 0..7) -> ONE
                    # v4i32 store!
                    pk4 = fx.Vector.from_elements(
                        [
                            _pack_f32_pair_rtne(
                                av[2 * i] * inv_denom, av[2 * i + 1] * inv_denom
                            )
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    _store_raw_v4i32(
                        op,
                        (out_row_base + fx.Int32(dt * 16) + half * fx.Int32(8))
                        * fx.Int32(2),
                        pk4,
                        STORE_AUX,
                    )
                else:
                    for j in range_constexpr(8):
                        _store_raw_bf16(
                            op,
                            out_row_base + fx.Int32(dt * 16 + 2 * j) + half,
                            (av[j] * inv_denom).to(fx.BFloat16),
                            STORE_AUX,
                        )
            if (wk == fx.Int32(0)) & (half == fx.Int32(0)):
                scalar_idx = token * num_heads + head
                _store_raw_f32(
                    lsep,
                    scalar_idx,
                    nonempty.select(
                        (ml + _log2_f32(denom)) * fx.Float32(_LOGE2), pos_inf
                    ),
                    STORE_AUX,
                )
                _store_raw_f32(maxp, scalar_idx, ml * fx.Float32(_LOGE2), STORE_AUX)

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        kv_base: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int64,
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
        flydsl_sparse_mqa_bn32_kernel(
            q_t,
            kv_base,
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
# Kernel 2: Paired 2-Token x 8-Head TP2 (W_D in {1, 2}, H <= 8)
# ============================================================================
@functools.cache
def _build_bq2_tp2(
    W_D: int = 2,
    HAS_COUNTS: bool = True,
    IS_GFX12: bool = True,
    USE_HW_FP8: bool = False,
):
    assert (not USE_HW_FP8) or IS_GFX12
    assert W_D == 2
    D_W = HEAD_SIZE // W_D
    D_TILES = D_W // 16
    D_CHUNKS = D_W // 32
    D_HALF = D_W // 2
    THREADS = W_D * 32
    SCALE_MUL = 1.0 if USE_HW_FP8 else 256.0
    STORE_AUX = nt_store_aux(IS_GFX12)

    DOT_STAGE_ELEMS = (W_D * 8 * 32) if W_D > 1 else 1
    DOT_ELEMS = (2 * DOT_STAGE_ELEMS) if W_D > 1 else 1
    V_WAVE_DW = 272 if IS_GFX12 else (8 * 32)
    V_TOTAL_DW = W_D * V_WAVE_DW

    @flyc.kernel
    def flydsl_sparse_mqa_bq2_tp2_kernel(
        q_t: fx.Tensor,
        kv_base: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int64,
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
        smem_v = (
            shared.allocate(fx.Array[fx.Int32, V_TOTAL_DW, 16])
            .peek()
            .view(fx.make_layout((V_TOTAL_DW,), (1,)))
        )
        if const_expr(W_D > 1):
            smem_dot = (
                shared.allocate(fx.Array[fx.Float32, DOT_ELEMS, 16])
                .peek()
                .view(fx.make_layout((DOT_ELEMS,), (1,)))
            )
        else:
            smem_dot = smem_v

        pair_idx = (
            (num_tokens + fx.Int32(1)) // fx.Int32(2) - fx.Int32(1) - fx.block_idx.x
        )
        t0 = pair_idx * fx.Int32(2)
        t1 = t0 + fx.Int32(1)
        has_t1 = t1 < num_tokens
        t1_safe = has_t1.select(t1, t0)

        tid = fx.thread_idx.x
        wk = tid // 32 if const_expr(W_D > 1) else fx.Int32(0)
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        d_wave = wk * fx.Int32(D_W)
        is_t1_col = cc >= fx.Int32(8)
        my_tok = is_t1_col.select(t1_safe, t0)
        my_head = cc & fx.Int32(7)
        col_valid = (my_head < num_heads) & ((~is_t1_col) | has_t1)
        head_safe = col_valid.select(my_head, fx.Int32(0))

        is_odd_r = (cc & 1) != 0
        sel_v = is_odd_r.select(fx.Int32(0x03020706), fx.Int32(0x05040100))
        sel_p = (half == 0).select(fx.Int32(0x07060302), fx.Int32(0x03020706))

        q_base_bytes = (
            my_tok * q_tok_stride + head_safe * q_head_stride + d_wave
        ) * fx.Int32(2)
        q_frags = []
        if const_expr(IS_GFX12):
            for g in range_constexpr(D_CHUNKS):
                q_off = g * 64 + half * fx.Int32(32)
                v0 = _raw_load_v4i32(qp, q_base_bytes + q_off, 0, 0)
                v1 = _raw_load_v4i32(qp, q_base_bytes + q_off, 16, 0)
                q_frags.append(
                    fx.Vector.from_elements(
                        [
                            col_valid.select(v0[i], fx.Int32(0))
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                )
                q_frags.append(
                    fx.Vector.from_elements(
                        [
                            col_valid.select(v1[i], fx.Int32(0))
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                )
        else:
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

        idx0_bytes = t0 * idx_tok_stride * fx.Int32(4)
        idx1_bytes = t1_safe * idx_tok_stride * fx.Int32(4)
        v_wave_base = wk * fx.Int32(V_WAVE_DW)
        r_pair = cc >> 1
        swiz_mask = r_pair * fx.Int32(2)
        k_off64 = _zext_i64(
            (d_wave + half * fx.Int32(16))
            if const_expr(IS_GFX12)
            else (d_wave + half * fx.Int32(D_HALF))
        )
        v_off64 = _zext_i64(fx.Int32(HEAD_SIZE) + d_wave + half * fx.Int32(16))

        def run_pv_chunk_bq2(ch, vv4, sv_row, p_b_vec, rescale_val):
            for wj in range_constexpr(4):
                p0, p1 = _decode_4fp8_fast(vv4[wj], sv_row, USE_HW_FP8)
                for sub, p in ((0, p0), (1, p1)):
                    ot = p.shuffle_xor(1, 32)
                    packed = _perm(ot, p, sel_v)
                    col_full = (
                        half * fx.Int32(16) + fx.Int32((wj * 2 + sub) * 2) + (cc & 1)
                    )
                    if const_expr(IS_GFX12):
                        smem_v[_smem_v_addr_gfx12(v_wave_base, r_pair, col_full)] = (
                            packed
                        )
                    else:
                        smem_v[
                            v_wave_base + r_pair * fx.Int32(32) + (col_full ^ swiz_mask)
                        ] = packed
            fx.rocdl.sched_barrier(0)
            for ldt in range_constexpr(2):
                dt = ch * 2 + ldt
                ca = accs[dt].load()
                sa = fx.Vector.from_elements(
                    [ca[j] * rescale_val for j in range_constexpr(8)], fx.Float32
                )
                d_col = fx.Int32(ldt * 16) + cc
                if const_expr(IS_GFX12):
                    rp_base = half * fx.Int32(4)
                    va = fx.Vector.from_elements(
                        [
                            smem_v[
                                _smem_v_addr_gfx12(
                                    v_wave_base, rp_base + fx.Int32(i), d_col
                                )
                            ]
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                else:
                    va = fx.Vector.from_elements(
                        [
                            smem_v[
                                v_wave_base
                                + fx.Int32(rp * 32)
                                + (d_col ^ fx.Int32(rp * 2))
                            ]
                            for rp in range_constexpr(8)
                        ],
                        fx.Int32,
                    )
                accs[dt].store(_wmma_bf16_16x16x16(va, p_b_vec, sa, IS_GFX12))
            fx.rocdl.sched_barrier(0)

        def process_tile16(row_safe, row_valid, vmask_col, col_active, stage_bit):
            rb = _zext_i64(row_safe) * kv_row_stride
            sc_v4 = _global_load_v4i32(kv_base, rb, 2 * HEAD_SIZE)
            smul = fx.Float32(SCALE_MUL)
            sk_a = row_valid.select(
                (wk == 0).select(sc_v4[0], sc_v4[1]).bitcast(fx.Float32) * smul,
                fx.Float32(0.0),
            )
            sv_a = row_valid.select(
                (wk == 0).select(sc_v4[2], sc_v4[3]).bitcast(fx.Float32) * smul,
                fx.Float32(0.0),
            )

            dot_t = fx.Vector.from_elements([fx.Float32(0.0)] * 8, fx.Float32)
            v_c0 = _global_load_v4i32(kv_base, rb + v_off64, 0)
            v_c1 = _global_load_v4i32(kv_base, rb + v_off64, 32)
            if const_expr(IS_GFX12):
                k_a = _global_load_v4i32(kv_base, rb + k_off64, 0)
                k_b = _global_load_v4i32(kv_base, rb + k_off64, 32)
                k_c = _global_load_v4i32(kv_base, rb + k_off64, 64)
                k_d = _global_load_v4i32(kv_base, rb + k_off64, 96)
                fx.rocdl.sched_barrier(0)
                for g, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                    p0, p1 = _decode_4fp8_fast(kv4[0], sk_a, USE_HW_FP8)
                    p2, p3 = _decode_4fp8_fast(kv4[1], sk_a, USE_HW_FP8)
                    p4, p5 = _decode_4fp8_fast(kv4[2], sk_a, USE_HW_FP8)
                    p6, p7 = _decode_4fp8_fast(kv4[3], sk_a, USE_HW_FP8)
                    dot_t = _wmma_bf16_16x16x16(
                        fx.Vector.from_elements([p0, p1, p2, p3], fx.Int32),
                        q_frags[2 * g],
                        dot_t,
                        True,
                    )
                    dot_t = _wmma_bf16_16x16x16(
                        fx.Vector.from_elements([p4, p5, p6, p7], fx.Int32),
                        q_frags[2 * g + 1],
                        dot_t,
                        True,
                    )
                    fx.rocdl.sched_barrier(0)
            else:
                k_a = _global_load_v4i32(kv_base, rb + k_off64, 0)
                k_b = _global_load_v4i32(kv_base, rb + k_off64, 16)
                k_c = _global_load_v4i32(kv_base, rb + k_off64, 32)
                k_d = _global_load_v4i32(kv_base, rb + k_off64, 48)
                fx.rocdl.sched_barrier(0)
                for vi, kv4 in ((0, k_a), (1, k_b), (2, k_c), (3, k_d)):
                    k_bf = []
                    for wj in range_constexpr(4):
                        p0, p1 = _decode_4fp8_fast(kv4[wj], sk_a, False)
                        k_bf.append(p0)
                        k_bf.append(p1)
                    ka0, ka1 = _make_wmma_pair_gfx11(k_bf, half)
                    dot_t = _wmma_bf16_16x16x16(ka0, q_frags[vi], dot_t, False)
                    dot_t = _wmma_bf16_16x16x16(ka1, q_frags[4 + vi], dot_t, False)
                    fx.rocdl.sched_barrier(0)

            dot_stage_off = stage_bit * fx.Int32(DOT_STAGE_ELEMS)
            for j in range_constexpr(8):
                smem_dot[dot_stage_off + (wk * 8 + j) * 32 + lane] = dot_t[j]
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            logits, valids = [], []
            for j in range_constexpr(8):
                s_val = (
                    smem_dot[dot_stage_off + j * 32 + lane]
                    + smem_dot[dot_stage_off + (8 + j) * 32 + lane]
                )
                bit_idx = (
                    (half * fx.Int32(8) + fx.Int32(j))
                    if const_expr(IS_GFX12)
                    else (fx.Int32(2 * j) + half)
                )
                iv = (((vmask_col >> bit_idx) & 1) != 0) & col_active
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
            p_b = _pack_probs_fast(probs, sel_p, IS_GFX12)

            v_c2 = _global_load_v4i32(kv_base, rb + v_off64, 64)
            v_c3 = _global_load_v4i32(kv_base, rb + v_off64, 96)
            fx.rocdl.sched_barrier(0)
            run_pv_chunk_bq2(0, v_c0, sv_a, p_b, rescale)
            run_pv_chunk_bq2(1, v_c1, sv_a, p_b, rescale)
            run_pv_chunk_bq2(2, v_c2, sv_a, p_b, rescale)
            run_pv_chunk_bq2(3, v_c3, sv_a, p_b, rescale)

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
                if const_expr(IS_GFX12):
                    pk4 = fx.Vector.from_elements(
                        [
                            _pack_f32_pair_rtne(
                                av[2 * i] * inv_denom, av[2 * i + 1] * inv_denom
                            )
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    _store_raw_v4i32(
                        op,
                        (ob + fx.Int32(dt * 16) + half * fx.Int32(8)) * fx.Int32(2),
                        pk4,
                        STORE_AUX,
                    )
                else:
                    for j in range_constexpr(8):
                        _store_raw_bf16(
                            op,
                            ob + fx.Int32(dt * 16 + 2 * j) + half,
                            (av[j] * inv_denom).to(fx.BFloat16),
                            STORE_AUX,
                        )
            if (wk == fx.Int32(0)) & (half == fx.Int32(0)):
                sidx = my_tok * num_heads + my_head
                _store_raw_f32(
                    lsep,
                    sidx,
                    nonempty.select(
                        (ml + _log2_f32(denom)) * fx.Float32(_LOGE2), pos_inf
                    ),
                    STORE_AUX,
                )
                _store_raw_f32(maxp, sidx, ml * fx.Float32(_LOGE2), STORE_AUX)

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        kv_base: fx.Int64,
        idx_t: fx.Tensor,
        cnt_t: fx.Tensor,
        out_t: fx.Tensor,
        max_t: fx.Tensor,
        lse_t: fx.Tensor,
        q_tok_stride: fx.Int32,
        q_head_stride: fx.Int32,
        kv_row_stride: fx.Int64,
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
        flydsl_sparse_mqa_bq2_tp2_kernel(
            q_t,
            kv_base,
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
        tokens < (1 if rdna_decode.INVARIANT else _MIN_PREFILL_TOKENS)
        or heads != 8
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
    if kv.shape[0] >= (1 << 31) or kv.data_ptr() % 16 or kv.stride(0) % 16:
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
        "Using FlyDSL sparse MQA prefill on gfx1201 (%d KV rows, %d-byte stride)",
        kv.shape[0],
        kv.stride(0),
    )
    kv_arg = kv.data_ptr()
    idx_arg = _flat_span_view(indices, idx_span)
    cnt_arg = topk_length if has_counts else idx_arg

    stream = torch.cuda.current_stream(q.device)
    gfx12 = is_target_gfx12()
    if rdna_decode.INVARIANT or tokens >= _MIN_TP2_PAIRED_TOKENS:
        fn = _build_bq2_tp2(2, has_counts, gfx12, gfx12)
        grid = ((tokens + 1) // 2,)
    else:
        fn = _build_bn32(2, has_counts, gfx12, gfx12)
        grid = (tokens, 1)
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
        *grid,
        stream,
    )
    return out, max_logits, lse
