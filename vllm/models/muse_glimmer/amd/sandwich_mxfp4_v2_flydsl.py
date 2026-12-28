# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) Low-VGPR Fused Sandwich RMSNorm
+ Residual + Dynamic Block-32 MXFP4 Quantization v2.

Fixes BOTH root causes that kept `3d214d86d7` Deliverable 2
(`VLLM_ROCM_GLIMMER_FUSED_SANDWICH_MXFP4_QUANT`) disabled on MI355X silicon
(`mi-g4-17` / `mi-g4-19` / `mi-g7-27`):

  1. **Silicon bit-exactness (`diff_bytes == 0` on ALL 3 outputs:
     `residual_new`, `x_q`, `x_s`):**
     Forensic disassembly of the live serving container's Triton
     `_sandwich_norm_kernel-17318beb917ef8e0.hsaco` proved Triton emits
     `v_pk_fma_f32` for BOTH `leaf(a, b) = fma(a, a, b * b)` AND
     `residual_new = fma(post + 1.0, x * scale, r)`. `3d214d86d7` used
     non-FMA `mul + add`, causing 1-ULP FP32 differences crossing BF16 RNE
     ties in ~1/43,000 elements (`diff_bytes = 3..79` at `M=16..512`).
     v2 emits explicit `llvm.fma.f32` (`v_fma_f32` / `v_pk_fma_f32`) in both
     places and mirrors `_sandwich_norm_kernel`'s exact reduction tree and
     `v_rsq_f32` (`llvm.amdgcn.rsq.f32`) + AITER's exact RoundUp E8M0 scale
     and CDNA4 `v_cvt_scalef32_pk_fp4_f32`.

  2. **Low-VGPR turn-streamed schedule (`<= 68-80` VGPRs, `6-8 w/SIMD` vs
     `3d214d86d7`'s `111-143` VGPRs / `3-4 w/SIMD`):**
     Instead of hoisting all 4 turns of all 4 input tensors (`x`, `r`, `post`,
     `pre`) simultaneously before Barrier #1, v2 loads `x[0..3]` + pre-issues
     only turn 0 of `(r, post)` before Barrier #1, streams `(r[t], post[t])`
     turn-by-turn (retiring `x[t], r[t], post[t]` immediately as `r_values[t]`
     is written via `b128`), and streams `pre[t]` turn-by-turn after Barrier #2
     (retiring `r_values[t]` as MXFP4 `(x_q, x_s)` is emitted). Cuts peak VGPR
     pressure nearly in half while keeping 0 spills, 32 B 0-bank-conflict LDS
     (`ds_write_b32` + `ds_read_b128`), 2 barriers, and `KARG_PRELOAD` (14 dw).

Covers `K = 6656` (`208` block-32 groups) and any `0 < K <= 8192, K % 32 == 0`
across `M in [1, 4096]` (`c1..c128` + prefill) with 0 late JIT after warmup,
feeding `gate_up_proj` (Deliverable 1, `glimmer_mxfp4_m16`, and `aiter`/`largem`
MXFP4) directly to delete all 52 `aiter::dynamic_per_group_scaled_quant_kernel`
launches/step.
"""

from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace

import torch

import vllm.envs as envs
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

MXFP4_GROUP = 32
_AMAX_FLOOR = 1e-10
_INV_FP4_MAX = 1.0 / 6.0
# CDNA (gfx9xx) AMD buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)

_FP4X2_DTYPE = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", torch.uint8)

SHUFFLE_NONE = 0
SHUFFLE_ALWAYS = 1
SHUFFLE_M_GE_32 = 2


@dataclass(slots=True)
class GlimmerMxfp4V2Input:
    """Pre-quantized MXFP4 activation pair consumed by gate_up_proj / down_proj."""

    x_q: torch.Tensor
    x_s: torch.Tensor
    orig_shape: torch.Size


def _tree_sum(vals: list):
    """Balanced pairwise reduction matching power-of-2 tree for any length >= 1."""
    cur = list(vals)
    while len(cur) > 1:
        nxt = [cur[2 * i] + cur[2 * i + 1] for i in range(len(cur) // 2)]
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


# ---------------------------------------------------------------------------
# Pure-FlyDSL MLIR/ROCDL helpers (zero int4_gfx950 or aiter dependency)
# ---------------------------------------------------------------------------


@cache
def _fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, rocdl
    from flydsl._mlir.ir import Type
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    def uniform_i32(v):
        return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(v))))

    def uniform_i64(v):
        v64 = fx.Int64(v)
        lo = uniform_i32(v64.to(fx.Int32))
        hi = uniform_i32((v64 >> fx.Int64(32)).to(fx.Int32))
        return (hi.to(fx.Int64) << fx.Int64(32)) | (
            lo.to(fx.Int64) & fx.Int64(0xFFFFFFFF)
        )

    def make_rsrc(addr_i64, num_records_i32):
        u_addr = uniform_i64(addr_i64)
        u_nrec = uniform_i32(num_records_i32)
        base_ptr = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr"), fx.as_ir_value(u_addr)
        ).result
        stride = arith.ConstantOp(T.i16, 0).result
        flags = arith.ConstantOp(T.i32, _CDNA_BUF_FLAGS).result
        return rocdl.MakeBufferRsrcOp(
            Type.parse("!llvm.ptr<8>"),
            base_ptr,
            stride,
            fx.as_ir_value(u_nrec),
            flags,
        ).result

    def buf_load_v4i32(rsrc, voff_bytes):
        return Vec(
            rocdl.RawPtrBufferLoadOp(
                T.vec(4, T.i32),
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(fx.Int32(0)),
                aux=ir.IntegerAttr.get(T.i32, 0),
            ).result
        )

    def buf_store_v4i32(v4, rsrc, voff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(v4),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(0)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_i32(val_i32, rsrc, voff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Int32(val_i32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(0)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_u8(val_i32, rsrc, voff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Uint8(val_i32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(0)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def lds_a3_ptr(base_i32, byte_off_i32):
        addr = fx.Int32(base_i32) + fx.Int32(byte_off_i32)
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def lds_store_f32(val_f32, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(fx.Float32(val_f32)), p, alignment=4)

    def lds_load_v4f32(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return Vec(llvm.LoadOp(T.vec(4, T.f32), p, alignment=16).result)

    def bpermute(lane_byte_idx, val_i32):
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32,
                "llvm.amdgcn.ds.bpermute",
                [
                    fx.as_ir_value(fx.Int32(lane_byte_idx)),
                    fx.as_ir_value(fx.Int32(val_i32)),
                ],
                [],
                [],
            )
        )

    def fma_f32(a, b, c):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.fma.f32",
                [
                    fx.as_ir_value(fx.Float32(a)),
                    fx.as_ir_value(fx.Float32(b)),
                    fx.as_ir_value(fx.Float32(c)),
                ],
                [],
                [],
            )
        )

    def rsq_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32, "llvm.amdgcn.rsq.f32", [fx.as_ir_value(fx.Float32(a))], [], []
            )
        )

    def fabs_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32, "llvm.fabs.f32", [fx.as_ir_value(fx.Float32(a))], [], []
            )
        )

    def maxnum_f32(a, b):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.maxnum.f32",
                [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
                [],
                [],
            )
        )

    def pk_bf16_round_pair(a_f32, b_f32):
        i32, f32 = fx.Int32, fx.Float32
        pk = i32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(f32(a_f32)), fx.as_ir_value(f32(b_f32))
            )
        )
        return (pk << i32(16)).bitcast(f32), (pk & i32(-65536)).bitcast(f32), pk

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        ir=ir,
        arith=arith,
        llvm=llvm,
        rocdl=rocdl,
        T=T,
        Vec=Vec,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        buf_load_v4i32=buf_load_v4i32,
        buf_store_v4i32=buf_store_v4i32,
        buf_store_i32=buf_store_i32,
        buf_store_u8=buf_store_u8,
        lds_store_f32=lds_store_f32,
        lds_load_v4f32=lds_load_v4f32,
        bpermute=bpermute,
        fma_f32=fma_f32,
        rsq_f32=rsq_f32,
        fabs_f32=fabs_f32,
        maxnum_f32=maxnum_f32,
        pk_bf16_round_pair=pk_bf16_round_pair,
    )


def _shuffled_scale_offset(fx, row_lo16, row_hi16, group):
    """Within-32-row-super-row byte offset matching `aiter::mx_scale_shuffle_idx`."""
    i32 = fx.Int32
    return (
        group.shrui(i32(3)) * i32(256)
        + (group & i32(3)) * i32(64)
        + row_lo16 * i32(4)
        + (group & i32(4)).shrui(i32(1))
        + row_hi16
    )


def _mx_e8m0_roundup(fx, amax):
    """Exact AITER `fp_f32_to_e8m0_scale<RoundUp, FP4_E2M1>` (`ceil_pow2(amax/6)`)."""
    i32, u32, f32 = fx.Int32, fx.Uint32, fx.Float32
    bits = (amax * f32(_INV_FP4_MAX)).bitcast(i32)
    exp = ((bits & i32(0x7FFFFFFF)) + i32(0x7FFFFF)).shrui(i32(23))
    e8m0 = (u32(exp) < u32(0xFF)).select(exp, i32(0xFF))
    scale_f32 = (e8m0 << i32(23)).bitcast(f32)
    return e8m0, scale_f32


@cache
def build_sandwich_mxfp4_v2_kernel(
    k: int,
    post_fp32: bool = False,
    pre_fp32: bool = False,
    shuffle: bool = True,
    pad_unshuffled_stride: bool = False,
    preload: bool = False,
    inject_race: int = 0,
    drop_residual: bool = False,
    e8m0_bias: int = 0,
    decode: bool = False,
    bf16_output: bool = False,
    fp_fusion: bool = True,
):
    """Build the streamed MXFP4 kernel or a front-loaded decode variant."""
    assert 0 < k <= 8192 and k % MXFP4_GROUP == 0
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    waves = 4
    width = 8
    threads = waves * 64  # 256 threads
    turns = -(-k // (threads * width))  # 4 turns for K=6656
    exact_fit = (turns * threads * width) == k
    scale_n = k // MXFP4_GROUP
    scale_n_pad = ((scale_n + 7) // 8) * 8
    unshuf_stride = scale_n_pad if pad_unshuffled_stride else scale_n
    # 2 inter-wave reduction slots x 4 waves x 4 B = 32 B LDS (0 bank conflicts).
    smem_bytes = waves * 2 * 4

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    mut_tag = "_decode" if decode else ""
    if bf16_output:
        mut_tag += "_bf16" if fp_fusion else "_bf16_no_fma"
    if inject_race:
        mut_tag += f"_race{inject_race}"
    if drop_residual:
        mut_tag += "_dropres"
    if e8m0_bias:
        mut_tag += f"_bias{e8m0_bias}"
    name = (
        f"glimmer_sandwich_mxfp4_v2_k{k}_w{int(post_fp32)}{int(pre_fp32)}"
        f"_sh{int(shuffle)}_ps{int(pad_unshuffled_stride)}{mut_tag}"
    )

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_x",
        "p_r",
        "p_post",
        "p_pre",
        "row_stride_x",
        "row_stride_r",
        "eps_post",
        "eps_pre",
        "p_out",
        force=preload,
    )
    def kernel(
        p_x: fx.Int64,
        p_r: fx.Int64,
        p_post: fx.Int64,
        p_pre: fx.Int64,
        p_q: fx.Int64,
        p_s: fx.Int64,
        p_out: fx.Int64,
        row_stride_x: fx.Int32,
        row_stride_r: fx.Int32,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        row = f.uniform_i32(fx.block_idx.x)
        lane = tid % i32(64)
        wave = f.uniform_i32(tid.shrui(i32(6)))

        row_x_bytes = i64(row) * i64(row_stride_x) * i64(2)
        row_r_bytes = i64(row) * i64(row_stride_r) * i64(2)
        row_out_bytes = i64(row) * i64(k * 2)

        x_buf = f.make_rsrc(p_x + row_x_bytes, i32(k * 2))
        r_buf = f.make_rsrc(p_r + row_r_bytes, i32(k * 2))
        out_buf = f.make_rsrc(p_out + row_out_bytes, i32(k * 2))
        post_buf = f.make_rsrc(p_post, i32(k * (4 if post_fp32 else 2)))
        pre_buf = f.make_rsrc(p_pre, i32(k * (4 if pre_fp32 else 2)))
        if const_expr(bf16_output):
            q_buf = f.make_rsrc(p_q + row_out_bytes, i32(k * 2))
        else:
            q_buf = f.make_rsrc(p_q + i64(row) * i64(k // 2), i32(k // 2))

        if const_expr(shuffle):
            row_blk = row.shrui(i32(5))
            s_buf = f.make_rsrc(
                p_s + i64(row_blk) * i64(scale_n_pad * 32),
                i32(scale_n_pad * 32),
            )
        else:
            s_buf = f.make_rsrc(
                p_s + i64(row) * i64(unshuf_stride),
                i32(scale_n),
            )

        raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(raw)))

        def load_bf16_raw(res, col):
            return f.buf_load_v4i32(res, col * i32(2))

        def unpack_bf16(words):
            vals = []
            for j in range_constexpr(4):
                w = i32(words[j])
                vals.extend(
                    ((w << i32(16)).bitcast(f32), (w & i32(-65536)).bitcast(f32))
                )
            return vals

        def load_weight_raw(res, col, is_fp32):
            if const_expr(is_fp32):
                return (
                    f.buf_load_v4i32(res, col * i32(4)),
                    f.buf_load_v4i32(res, col * i32(4) + i32(16)),
                )
            return load_bf16_raw(res, col)

        def unpack_weight(raw_w, is_fp32):
            if const_expr(is_fp32):
                vals = []
                for j in range_constexpr(2):
                    words = raw_w[j]
                    vals.extend(i32(words[t]).bitcast(f32) for t in range_constexpr(4))
                return vals
            return unpack_bf16(raw_w)

        def pair_squares(a, b):
            if const_expr(fp_fusion):
                av = fx.as_ir_value(a)
                return Vec(
                    f.llvm.call_intrinsic(
                        T.vec(2, T.f32),
                        "llvm.fma.v2f32",
                        [av, av, fx.as_ir_value(b * b)],
                        [],
                        [],
                    )
                )
            return a * a + b * b

        def turn_sq_pair(vals):
            if const_expr(decode):
                # Keep adjacent FP32 values paired through the reduction.
                pairs = [
                    Vec.from_elements(vals[i : i + 2], f32)
                    for i in range_constexpr(0, 8, 2)
                ]
                sums = pair_squares(pairs[0], pairs[1]) + pair_squares(
                    pairs[2], pairs[3]
                )
                return f32(sums[0]), f32(sums[1])
            e0 = f.fma_f32(vals[0], vals[0], vals[2] * vals[2])
            o0 = f.fma_f32(vals[1], vals[1], vals[3] * vals[3])
            e1 = f.fma_f32(vals[4], vals[4], vals[6] * vals[6])
            o1 = f.fma_f32(vals[5], vals[5], vals[7] * vals[7])
            return (e0 + e1), (o0 + o1)

        def dpp(value, control):
            bits = fx.as_ir_value(value.bitcast(i32))
            return i32(
                f.rocdl.update_dpp(T.i32, bits, bits, control, 15, 15, True)
            ).bitcast(f32)

        def wave_sum(value):
            if const_expr(decode):
                # Accumulate into lane 63 in Triton's butterfly order.
                for control in (0x118, 0x114, 0x112, 0x111, 0x142, 0x143):
                    value = value + dpp(value, control)
            else:
                for d in (8, 4, 2, 1, 16, 32):
                    peer = (lane ^ i32(d)) << i32(2)
                    remote = f.bpermute(peer, value.bitcast(i32))
                    value = value + remote.bitcast(f32)
            return value

        def interwave_scale(local_sum, slot_off, eps, barrier_id, *, pre_issue_fn=None):
            w_sum = wave_sum(local_sum)
            if lane == i32(63 if decode else 0):
                f.lds_store_f32(w_sum, smem + i32(slot_off), wave * i32(4))
            # Optional low-VGPR single-turn prefetch overlapping Barrier latency.
            pref = pre_issue_fn() if pre_issue_fn is not None else None
            if const_expr(inject_race != barrier_id):
                fx.gpu.barrier()
            v4 = f.lds_load_v4f32(smem, i32(slot_off))
            tot = (f32(v4[0]) + f32(v4[2])) + (f32(v4[1]) + f32(v4[3]))
            scale = f.rsq_f32(tot / f32(k) + eps)
            return scale, pref

        def quantize_block32(vals):
            m0 = f.maxnum_f32(f.fabs_f32(vals[0]), f.fabs_f32(vals[1]))
            m1 = f.maxnum_f32(f.fabs_f32(vals[2]), f.fabs_f32(vals[3]))
            m2 = f.maxnum_f32(f.fabs_f32(vals[4]), f.fabs_f32(vals[5]))
            m3 = f.maxnum_f32(f.fabs_f32(vals[6]), f.fabs_f32(vals[7]))
            amax = f.maxnum_f32(f.maxnum_f32(m0, m1), f.maxnum_f32(m2, m3))
            amax = f.maxnum_f32(amax, f32(_AMAX_FLOOR))
            if const_expr(decode):
                # quad_perm XOR 1, then XOR 2.
                for control in (0xB1, 0x4E):
                    amax = f.maxnum_f32(amax, dpp(amax, control))
            else:
                for d in (1, 2):
                    peer = (lane ^ i32(d)) << i32(2)
                    remote = f.bpermute(peer, amax.bitcast(i32))
                    amax = f.maxnum_f32(amax, remote.bitcast(f32))
            e8m0, scale_f32 = _mx_e8m0_roundup(fx, amax)
            if const_expr(e8m0_bias != 0):
                u32 = fx.Uint32
                biased = e8m0 + i32(e8m0_bias)
                e8m0 = (u32(biased) < u32(0xFF)).select(biased, i32(0xFF))
                scale_f32 = (e8m0 << i32(23)).bitcast(f32)
            packed = fx.as_ir_value(i32(0))
            scale_ir = fx.as_ir_value(scale_f32)
            for w_i in range_constexpr(4):
                packed = fx.rocdl.cvt_scalef32_pk_fp4_f32(
                    T.i32,
                    packed,
                    fx.as_ir_value(vals[2 * w_i]),
                    fx.as_ir_value(vals[2 * w_i + 1]),
                    scale_ir,
                    w_i,
                )
            return i32(packed), e8m0

        cols = [
            (tid + i32(turn * threads)) * i32(width) for turn in range_constexpr(turns)
        ]

        x_raw = [load_bf16_raw(x_buf, cols[t]) for t in range_constexpr(turns)]
        # With few rows there are no other workgroups to hide load latency.
        if const_expr(decode):
            fx.rocdl.sched_barrier(0)
            r_raw = [load_bf16_raw(r_buf, c) for c in cols]
            post_raw = [load_weight_raw(post_buf, c, post_fp32) for c in cols]
            pre_raw = [load_weight_raw(pre_buf, c, pre_fp32) for c in cols]
            fx.rocdl.sched_barrier(0)

        def residual_inputs(t):
            if const_expr(decode):
                return r_raw[t], post_raw[t]
            return load_bf16_raw(r_buf, cols[t]), load_weight_raw(
                post_buf, cols[t], post_fp32
            )

        def pre_input(t):
            if const_expr(decode):
                return pre_raw[t]
            return load_weight_raw(pre_buf, cols[t], pre_fp32)

        x_evens = []
        x_odds = []
        for t in range_constexpr(turns):
            ev_t, od_t = turn_sq_pair(unpack_bf16(x_raw[t]))
            x_evens.append(ev_t)
            x_odds.append(od_t)
        x_local = _tree_sum(x_evens) + _tree_sum(x_odds)

        a, (r_cur, post_cur) = interwave_scale(
            x_local,
            0,
            eps_post,
            1,
            pre_issue_fn=lambda: residual_inputs(0),
        )

        # ------------------------------------------------------------------
        # Stage 2: Turn-streamed residual update (`fma(post+1, x*a, r)`),
        # immediate `b128` `residual_out` store, and immediate `r_values^2`
        # leaf accumulation. Retires `x[t], r[t], post[t]` immediately!
        # ------------------------------------------------------------------
        r_vals_turns = []
        r_evens = []
        r_odds = []
        one = f32(1.0)
        for t in range_constexpr(turns):
            c = cols[t]
            if const_expr(t + 1 < turns):
                r_nxt, post_nxt = residual_inputs(t + 1)
            x_v = unpack_bf16(x_raw[t])
            r_v = unpack_bf16(r_cur)
            p_v = unpack_weight(post_cur, post_fp32)
            new_v = []
            for j in range_constexpr(width):
                xa = x_v[j] * a
                p1 = p_v[j] + one
                if const_expr(drop_residual):
                    nv = p1 * xa
                elif const_expr(fp_fusion):
                    nv = f.fma_f32(p1, xa, r_v[j])
                else:
                    nv = p1 * xa + r_v[j]
                new_v.append(nv)

            bf16_words = [
                f.pk_bf16_round_pair(new_v[j], new_v[j + 1])[2]
                for j in range_constexpr(0, width, 2)
            ]
            if const_expr(exact_fit):
                f.buf_store_v4i32(
                    Vec.from_elements(bf16_words, i32), out_buf, c * i32(2)
                )
            else:
                if c < i32(k):
                    f.buf_store_v4i32(
                        Vec.from_elements(bf16_words, i32), out_buf, c * i32(2)
                    )

            ev_r, od_r = turn_sq_pair(new_v)
            r_evens.append(ev_r)
            r_odds.append(od_r)
            r_vals_turns.append(new_v)

            if const_expr(t + 1 < turns):
                r_cur, post_cur = r_nxt, post_nxt

        r_local = _tree_sum(r_evens) + _tree_sum(r_odds)
        b, pre_cur = interwave_scale(
            r_local,
            waves * 4,
            eps_pre,
            2,
            pre_issue_fn=lambda: pre_input(0),
        )

        # ------------------------------------------------------------------
        # Stage 3: Turn-streamed pre-MLP RMSNorm + BF16 round + block-32
        # hardware MXFP4 quant (`v_cvt_scalef32_pk_fp4_f32`). Retires each
        # turn of `r_vals_turns` as it emits `(x_q, x_s)`!
        # ------------------------------------------------------------------
        is_leader = (lane & i32(3)) == i32(0)
        row_lo16 = row & i32(15)
        row_hi16 = row.shrui(i32(4)) & i32(1)

        for t in range_constexpr(turns):
            c = cols[t]
            if const_expr(t + 1 < turns):
                pre_nxt = pre_input(t + 1)
            pre_v = unpack_weight(pre_cur, pre_fp32)
            rv = r_vals_turns[t]
            norm_vals = []
            words = []
            for j in range_constexpr(0, width, 2):
                n0, n1, word = f.pk_bf16_round_pair(
                    (rv[j] * b) * (pre_v[j] + one),
                    (rv[j + 1] * b) * (pre_v[j + 1] + one),
                )
                norm_vals.extend((n0, n1))
                words.append(word)

            if const_expr(bf16_output):
                if c < i32(k):
                    f.buf_store_v4i32(Vec.from_elements(words, i32), q_buf, c * i32(2))
            else:
                packed, e8m0 = quantize_block32(norm_vals)
                if const_expr(exact_fit):
                    f.buf_store_i32(packed, q_buf, c.shrui(i32(1)))
                else:
                    if c < i32(k):
                        f.buf_store_i32(packed, q_buf, c.shrui(i32(1)))

                group = c.shrui(i32(5))
                if const_expr(shuffle):
                    s_off = _shuffled_scale_offset(fx, row_lo16, row_hi16, group)
                else:
                    s_off = group

                if const_expr(exact_fit):
                    if is_leader:
                        f.buf_store_u8(e8m0, s_buf, s_off)
                else:
                    if is_leader & (group < i32(scale_n)):
                        f.buf_store_u8(e8m0, s_buf, s_off)

            if const_expr(t + 1 < turns):
                pre_cur = pre_nxt

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_r: fx.Int64,
        p_post: fx.Int64,
        p_pre: fx.Int64,
        p_q: fx.Int64,
        p_s: fx.Int64,
        p_out: fx.Int64,
        row_stride_x: fx.Int32,
        row_stride_r: fx.Int32,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x=p_x,
            p_r=p_r,
            p_post=p_post,
            p_pre=p_pre,
            p_q=p_q,
            p_s=p_s,
            p_out=p_out,
            row_stride_x=row_stride_x,
            row_stride_r=row_stride_r,
            eps_post=eps_post,
            eps_pre=eps_pre,
        ).launch(grid=(m, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Host Wrapper, Custom Op (torch.compile-safe) & Serving Hooks
# ---------------------------------------------------------------------------


def _alloc_mxfp4_outputs(
    device: torch.device, m: int, k: int, shuffle_mode: int
) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
    scale_n = k // MXFP4_GROUP
    scale_n_pad = ((scale_n + 7) // 8) * 8
    x_q = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
    if shuffle_mode == SHUFFLE_NONE:
        x_s = torch.empty((m, scale_n), dtype=torch.uint8, device=device)
        return x_q, x_s, False, False
    m_pad = ((m + 255) // 256) * 256 if m > 0 else 0
    x_s = torch.empty((m_pad, scale_n_pad), dtype=torch.uint8, device=device)
    if shuffle_mode == SHUFFLE_ALWAYS:
        return x_q, x_s, True, False
    do_shuffle = m >= 32
    return x_q, x_s, do_shuffle, not do_shuffle


def sandwich_norm_mxfp4_v2_flydsl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    shuffle_mode: int = SHUFFLE_ALWAYS,
    inject_race: int = 0,
    drop_residual: bool = False,
    e8m0_bias: int = 0,
    out_scales_buf: torch.Tensor | None = None,
    decode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute low-VGPR fused sandwich RMSNorm + residual + MXFP4 quant v2."""
    m, k = x.shape
    assert 0 < k <= 8192 and k % MXFP4_GROUP == 0 and x.shape == residual.shape
    if x.stride(-1) != 1 or x.data_ptr() % 4 != 0 or x.stride(0) % 2 != 0:
        x = x.clone(memory_format=torch.contiguous_format)
    if (
        residual.stride(-1) != 1
        or residual.data_ptr() % 4 != 0
        or residual.stride(0) % 2 != 0
    ):
        residual = residual.clone(memory_format=torch.contiguous_format)
    if not post.is_contiguous() or post.data_ptr() % 4 != 0:
        post = post.clone(memory_format=torch.contiguous_format)
    if not pre.is_contiguous() or pre.data_ptr() % 4 != 0:
        pre = pre.clone(memory_format=torch.contiguous_format)

    if out_scales_buf is None:
        x_q, x_s, do_shuffle, pad_unshuf = _alloc_mxfp4_outputs(
            x.device, m, k, shuffle_mode
        )
    else:
        x_q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        x_s = out_scales_buf.view(torch.uint8)
        do_shuffle = shuffle_mode == SHUFFLE_ALWAYS or (
            shuffle_mode == SHUFFLE_M_GE_32 and m >= 32
        )
        pad_unshuf = shuffle_mode == SHUFFLE_M_GE_32 and not do_shuffle

    r_out = x.new_empty((m, k))
    if m:
        launch = build_sandwich_mxfp4_v2_kernel(
            k,
            post_fp32=(post.dtype == torch.float32),
            pre_fp32=(pre.dtype == torch.float32),
            shuffle=do_shuffle,
            pad_unshuffled_stride=pad_unshuf,
            preload=preload_enabled(),
            inject_race=inject_race,
            drop_residual=drop_residual,
            e8m0_bias=e8m0_bias,
            decode=decode,
        )
        _launch(launch, x, residual, post, pre, post_eps, pre_eps, x_q, r_out, x_s)
    if shuffle_mode == SHUFFLE_NONE:
        return x_q, x_s, r_out
    return x_q.view(_FP4X2_DTYPE), x_s.view(_E8M0_DTYPE), r_out


def _launch(launch, x, residual, post, pre, post_eps, pre_eps, y, out, scales=None):
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    _run_compiled(
        launch,
        x.data_ptr(),
        residual.data_ptr(),
        post.data_ptr(),
        pre.data_ptr(),
        y.data_ptr(),
        scales.data_ptr() if scales is not None else 0,
        out.data_ptr(),
        x.stride(0),
        residual.stride(0),
        float(post_eps),
        float(pre_eps),
        x.shape[0],
        torch.cuda.current_stream(x.device),
    )


def decode_norm_enabled(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
) -> bool:
    return (
        envs.VLLM_ROCM_GLIMMER_MI355X_FP4_DECODE_NORM
        and x.ndim == 2
        and 1 <= x.shape[0] <= 64
        and x.shape[1] == 6656
        and residual.shape == x.shape
        and post.shape == pre.shape == (6656,)
        and all(
            t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.storage_offset() % 2 == 0
            for t in (x, residual, post, pre)
        )
    )


@cache
def _triton_fp_fusion() -> bool:
    from vllm.triton_utils import triton

    # Older ROCm Triton defaults to contraction. Newer builds expose the knob.
    language = getattr(getattr(triton, "knobs", None), "language", None)
    if hasattr(language, "fp_fusion_enabled"):
        return language.fp_fusion_enabled(None)
    return getattr(language, "default_fp_fusion", True)


def _decode_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    y, out = torch.empty_like(x), torch.empty_like(x)
    launch = build_sandwich_mxfp4_v2_kernel(
        x.shape[1],
        preload=preload_enabled(),
        decode=True,
        bf16_output=True,
        fp_fusion=_triton_fp_fusion(),
    )
    _launch(launch, x, residual, post, pre, post_eps, pre_eps, y, out)
    return y, out


direct_register_custom_op(
    "glimmer_mi355x_decode_norm",
    _decode_norm,
    fake_impl=lambda x, *args: (torch.empty_like(x), torch.empty_like(x)),
)
decode_norm = eager_bypass_custom_op("glimmer_mi355x_decode_norm", _decode_norm)


def _sandwich_mxfp4_v2_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    shuffle_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return sandwich_norm_mxfp4_v2_flydsl(
        x,
        residual,
        post,
        pre,
        post_eps,
        pre_eps,
        shuffle_mode=shuffle_mode,
        decode=decode_norm_enabled(x, residual, post, pre)
        and (
            shuffle_mode == SHUFFLE_ALWAYS
            or (shuffle_mode == SHUFFLE_M_GE_32 and x.shape[0] >= 32)
        ),
    )


def _sandwich_mxfp4_v2_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    shuffle_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    scale_n = k // MXFP4_GROUP
    if shuffle_mode == SHUFFLE_NONE:
        x_q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        x_s = torch.empty((m, scale_n), dtype=torch.uint8, device=x.device)
    else:
        scale_n_pad = ((scale_n + 7) // 8) * 8
        m_pad = ((m + 255) // 256) * 256
        x_q = torch.empty((m, k // 2), dtype=_FP4X2_DTYPE, device=x.device)
        x_s = torch.empty((m_pad, scale_n_pad), dtype=_E8M0_DTYPE, device=x.device)
    r_out = x.new_empty((m, k))
    return x_q, x_s, r_out


direct_register_custom_op(
    "glimmer_mi355x_sandwich_mxfp4_v2",
    _sandwich_mxfp4_v2_op,
    fake_impl=_sandwich_mxfp4_v2_fake,
)
_sandwich_mxfp4_v2 = eager_bypass_custom_op(
    "glimmer_mi355x_sandwich_mxfp4_v2", _sandwich_mxfp4_v2_op
)


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def _aiter_mxfp4_kernel(layer: torch.nn.Module):
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if kernel is None or getattr(kernel, "backend", None) != "aiter":
        return None
    from vllm.model_executor.kernels.linear.mxfp4.aiter import (
        AiterMxfp4LinearKernel,
    )

    if not isinstance(kernel, AiterMxfp4LinearKernel):
        return None
    if getattr(kernel, "is_hadamard_fused", False):
        return None
    return kernel


def mxfp4_v2_shuffle_mode(layer: torch.nn.Module) -> int:
    kernel = _aiter_mxfp4_kernel(layer)
    assert kernel is not None
    if not kernel.use_asm_gemm:
        return SHUFFLE_NONE
    from vllm._aiter_ops import rocm_aiter_ops

    n, k_bytes = layer.weight.shape
    if (
        not envs.VLLM_BATCH_INVARIANT
        and rocm_aiter_ops.is_triton_gemm_afp4wfp4_presh_ws_tuned(n, k_bytes)
    ):
        return SHUFFLE_M_GE_32
    return SHUFFLE_ALWAYS


_MAX_SANDWICH_MXFP4_V2_ROWS = 4096


def sandwich_mxfp4_v2_enabled(
    layer: torch.nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.nn.Module,
    pre: torch.nn.Module,
) -> bool:
    """Static predicate for Deliverable 2
    (`VLLM_ROCM_GLIMMER_MI355X_FUSED_SANDWICH_MXFP4_V2`).
    """
    if not envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_SANDWICH_MXFP4_V2:
        return False
    if (
        x.ndim != 2
        or x.shape[1] != 6656
        or post.weight.dtype != pre.weight.dtype
        or not (1 <= x.shape[0] <= _MAX_SANDWICH_MXFP4_V2_ROWS)
    ):
        return False
    if (
        not _on_gfx950()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape != residual.shape
        or getattr(layer, "requires_unquantized_input", False)
    ):
        return False
    k = x.shape[1]
    if k == 0 or k > 8192 or k % MXFP4_GROUP != 0:
        return False
    if post.weight.dtype not in (torch.bfloat16, torch.float32):
        return False
    if pre.weight.dtype not in (torch.bfloat16, torch.float32):
        return False
    if _aiter_mxfp4_kernel(layer) is None:
        return False
    return not (
        mxfp4_v2_shuffle_mode(layer) == SHUFFLE_M_GE_32 and (k // MXFP4_GROUP) % 8 != 0
    )


def fused_sandwich_mxfp4_v2_input(
    layer: torch.nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.nn.Module,
    pre: torch.nn.Module,
) -> tuple[GlimmerMxfp4V2Input, torch.Tensor]:
    mode = mxfp4_v2_shuffle_mode(layer)
    x_q, x_s, r_out = _sandwich_mxfp4_v2(
        x,
        residual,
        post.weight,
        pre.weight,
        float(post.variance_epsilon),
        float(pre.variance_epsilon),
        mode,
    )
    return GlimmerMxfp4V2Input(x_q=x_q, x_s=x_s, orig_shape=x.shape), r_out


def apply_mxfp4_v2_input(
    layer: torch.nn.Module, mxfp4_in: GlimmerMxfp4V2Input
) -> torch.Tensor:
    """Invoke AITER / FlyDSL MXFP4 GEMM directly on pre-quantized `(x_q, x_s)`."""
    from vllm._aiter_ops import rocm_aiter_ops

    kernel = _aiter_mxfp4_kernel(layer)
    assert kernel is not None
    if mxfp4_in.x_q.shape[0] == 0:
        return mxfp4_in.x_q.new_empty(
            (0, layer.weight.shape[0]), dtype=kernel.out_dtype
        )
    is_row_parallel = isinstance(layer, RowParallelLinear)
    is_col_parallel = isinstance(layer, ColumnParallelLinear)
    bias = (
        None
        if (is_row_parallel and layer.tp_rank > 0)
        or getattr(layer, "skip_bias_add", False)
        else getattr(layer, "bias", None)
    )
    y = rocm_aiter_ops.mxfp4_gemm_dynamic_quant(
        mxfp4_in.x_q,
        layer.weight,
        layer.weight_scale,
        kernel.use_asm_gemm,
        kernel.out_dtype,
        x_scales=mxfp4_in.x_s,
        hadamard_rotate=False,
    )
    if bias is not None:
        y = y + bias
    if is_row_parallel and layer.reduce_results and layer.tp_size > 1:
        y = tensor_model_parallel_all_reduce(y)
    elif is_col_parallel and layer.gather_output and layer.tp_size > 1:
        y = tensor_model_parallel_all_gather(y)
    return y


def warm_up_sandwich_mxfp4_v2(model: torch.nn.Module) -> int:
    """Precompile all active Deliverable 2 kernels for 0 late
    JIT across M in [1, 4096].
    """
    if not envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_SANDWICH_MXFP4_V2 or not _on_gfx950():
        return 0

    warmed: set[tuple[int, torch.dtype, torch.dtype, int]] = set()
    compiled = 0
    for module in model.modules():
        mlp = getattr(module, "mlp", None)
        if mlp is None:
            continue
        gate_up_proj = getattr(mlp, "gate_up_proj", None)
        if gate_up_proj is None or _aiter_mxfp4_kernel(gate_up_proj) is None:
            continue
        post = getattr(module, "post_attention_layernorm", None)
        pre = getattr(module, "pre_feedforward_layernorm", None)
        if post is None or pre is None:
            continue
        k = gate_up_proj.input_size_per_partition
        mode = mxfp4_v2_shuffle_mode(gate_up_proj)
        sig = (k, post.weight.dtype, pre.weight.dtype, mode)
        if (
            0 < k <= 8192
            and k % MXFP4_GROUP == 0
            and post.weight.dtype in (torch.bfloat16, torch.float32)
            and pre.weight.dtype in (torch.bfloat16, torch.float32)
            and sig not in warmed
        ):
            warmed.add(sig)
            device = gate_up_proj.weight.device
            rows_list = (1, 32) if mode == SHUFFLE_M_GE_32 else (1,)
            for m in rows_list:
                x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                r = torch.zeros_like(x)
                args = (
                    x,
                    r,
                    post.weight,
                    pre.weight,
                    float(post.variance_epsilon),
                    float(pre.variance_epsilon),
                )
                sandwich_norm_mxfp4_v2_flydsl(*args, shuffle_mode=mode)
                compiled += 1
                if m == rows_list[-1] and decode_norm_enabled(
                    x, r, post.weight, pre.weight
                ):
                    _decode_norm(*args)
                    compiled += 1
                    if mode != SHUFFLE_NONE:
                        sandwich_norm_mxfp4_v2_flydsl(*args, decode=True)
                        compiled += 1
    return compiled
