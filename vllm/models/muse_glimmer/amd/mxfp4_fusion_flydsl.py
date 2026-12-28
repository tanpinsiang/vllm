# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL gfx950 (MI355X) MXFP4 MLP epilogue/prologue fusion suite.

Eliminates intermediate BF16 HBM3e round-trips and 104 kernel launches/step on
Glimmer 1.5 MXFP4 AITER MLPs (`model.layers.*.mlp.*`):

  1. `VLLM_ROCM_GLIMMER_FUSED_SILU_MXFP4_QUANT`:
     Fuses `silu_and_mul` (`vllm::act_and_mul_kernel`) + AITER dynamic
     block-32 MXFP4 quantization (`per_1x32_f4_quant_hip`) in one 1-wave
     (64-thread, 0 LDS, 0 barriers) native FlyDSL pass using CDNA4 hardware
     `v_cvt_scalef32_pk_fp4_f32`. Never materializes `[M, inter_size]` BF16.

  2. `VLLM_ROCM_GLIMMER_FUSED_SANDWICH_MXFP4_QUANT`:
     Fuses Glimmer pre-MLP sandwich norm (`_sandwich_norm_kernel`) + AITER
     dynamic block-32 MXFP4 quantization in one 4-wave K4 1-load hoisted
     FlyDSL pass (`loads_before_b1 = 16/24`, `loads_after_b1 = 0`, 2 barriers,
     32 B LDS, 0 bank conflicts). Stores vectorized `b128` `residual_out` and
     emits `(x_fp4, x_scales)` directly for `gate_up_proj`'s `aiter.gemm_a4w4`
     without materializing normalized `[M, hidden_size]` BF16.

Both kernels match AITER `dynamic_per_group_scaled_quant_kernel` (`RoundUp` /
RCEIL `ceil_pow2(amax / 6.0)` with `kAmaxFloor = 1e-10f`, `mx_scale_shuffle_idx`
32x8 E8M0 swizzle, and CDNA4 RNE E2M1 nibble packing) bit-for-bit
(`diff_bytes == 0` on valid FP4/E8M0 outputs and `residual_out`).
"""

from dataclasses import dataclass
from functools import cache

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


def _fly():
    from vllm.models.muse_glimmer.amd.int4_gfx950 import _fly as _get_fly

    return _get_fly()


def _run(launch, *args) -> None:
    from vllm.models.muse_glimmer.amd.int4_gfx950 import _run as _run_fly

    _run_fly(launch, *args)


def _tree_sum(vals: list):
    """Balanced pairwise reduction matching power-of-2 tree and any length >= 1."""
    cur = list(vals)
    while len(cur) > 1:
        nxt = [cur[2 * i] + cur[2 * i + 1] for i in range(len(cur) // 2)]
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


MXFP4_GROUP = 32
_AMAX_FLOOR = 1e-10
_INV_FP4_MAX = 1.0 / 6.0
_NEG_LOG2E = -1.4426950408889634

_FP4X2_DTYPE = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", torch.uint8)

# Shuffle mode contract matching `vllm/_aiter_ops.py`:
#   0 -> unshuffled row-major `(M, K // 32)` (Triton `gemm_afp4wfp4`)
#   1 -> always shuffled `(pad256(M), pad8(K // 32))` (AITER `gemm_a4w4` ASM)
#   2 -> padded `(pad256(M), pad8(K // 32))`, shuffled iff `M >= 32` else
#        row-major in `s[:M, :scaleN]` (`gemm_afp4wfp4_preshuffle` tuned)
SHUFFLE_NONE = 0
SHUFFLE_ALWAYS = 1
SHUFFLE_M_GE_32 = 2


@dataclass(slots=True)
class GlimmerMxfp4Input:
    """Pre-quantized MXFP4 activation pair consumed by AiterMxfp4LinearKernel."""

    x_q: torch.Tensor
    x_s: torch.Tensor
    orig_shape: torch.Size


def _pk_bf16_round_pair(fx, a, b):
    """Round two FP32 values to BF16 RNE via `v_cvt_pk_bf16_f32` and widen back."""
    i32, f32 = fx.Int32, fx.Float32
    pk = i32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(f32(a)), fx.as_ir_value(f32(b))))
    return (pk << i32(16)).bitcast(f32), (pk & i32(-65536)).bitcast(f32), pk


def _mx_e8m0_roundup(fx, amax):
    """Exact AITER `fp_f32_to_e8m0_scale<RoundUp, FP4_E2M1>` (`ceil_pow2(amax/6)`)."""
    i32, u32, f32 = fx.Int32, fx.Uint32, fx.Float32
    bits = (amax * f32(_INV_FP4_MAX)).bitcast(i32)
    exp = ((bits & i32(0x7FFFFFFF)) + i32(0x7FFFFF)).shrui(i32(23))
    e8m0 = (u32(exp) < u32(0xFF)).select(exp, i32(0xFF))
    scale_f32 = (e8m0 << i32(23)).bitcast(f32)
    return e8m0, scale_f32


def _quantize_block32_lane8(f, fx, T, lane, vals, *, e8m0_bias: int = 0):
    """Quantize 8 FP32 elements owned by 1 lane of a 4-lane (32-elem) MXFP4 group.

    Uses zero LDS and zero barriers: 2 `ds_bpermute` steps across `(lane ^ 1)`
    and `(lane ^ 2)` reduce the 32-element amax in-wave, then 4 CDNA4
    `v_cvt_scalef32_pk_fp4_f32` instructions pack 8 E2M1 nibbles into 1 `i32`.
    """
    i32, f32 = fx.Int32, fx.Float32
    from flydsl.expr import const_expr, range_constexpr

    def maxnum(a, b):
        return f32(f.call(T.f32, "llvm.maxnum.f32", a, b))

    def fabs(a):
        return f32(f.call(T.f32, "llvm.fabs.f32", a))

    # Pairwise max tree across the 8 elements in this lane, seeded with kAmaxFloor.
    m0 = maxnum(fabs(vals[0]), fabs(vals[1]))
    m1 = maxnum(fabs(vals[2]), fabs(vals[3]))
    m2 = maxnum(fabs(vals[4]), fabs(vals[5]))
    m3 = maxnum(fabs(vals[6]), fabs(vals[7]))
    amax = maxnum(maxnum(m0, m1), maxnum(m2, m3))
    amax = maxnum(amax, f32(_AMAX_FLOOR))

    # 4-lane quad reduction within the 64-lane wave (zero LDS, zero barriers).
    for d in (1, 2):
        peer = (lane ^ i32(d)) << i32(2)
        remote = f.call(T.i32, "llvm.amdgcn.ds.bpermute", peer, amax.bitcast(i32))
        amax = maxnum(amax, i32(remote).bitcast(f32))

    e8m0, scale_f32 = _mx_e8m0_roundup(fx, amax)
    if const_expr(e8m0_bias != 0):
        u32 = fx.Uint32
        biased = e8m0 + i32(e8m0_bias)
        e8m0 = (u32(biased) < u32(0xFF)).select(biased, i32(0xFF))
        scale_f32 = (e8m0 << i32(23)).bitcast(f32)

    packed = fx.as_ir_value(i32(0))
    scale_ir = fx.as_ir_value(scale_f32)
    for w in range_constexpr(4):
        packed = fx.rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32,
            packed,
            fx.as_ir_value(vals[2 * w]),
            fx.as_ir_value(vals[2 * w + 1]),
            scale_ir,
            w,
        )
    return i32(packed), e8m0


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


# --------------------------------------------------------------------------
# Deliverable 1: Fused SiLU-and-Mul + Dynamic Block-32 MXFP4 Quantization
# --------------------------------------------------------------------------


@cache
def build_silu_mxfp4_quant(
    k: int,
    shuffle: bool = True,
    pad_unshuffled_stride: bool = False,
    preload: bool = False,
):
    """Build 1-wave (64-thread, 0 LDS, 0 barrier) fused SiLU+MXFP4 quantizer."""
    assert k > 0 and k % MXFP4_GROUP == 0
    f = _fly()
    fx, T = f.fx, f.T
    from flydsl.expr import const_expr, range_constexpr

    threads = 64
    width = 8
    cols_per_wg = threads * width  # 512 cols = 16 MXFP4 blocks per wave
    scale_n = k // MXFP4_GROUP
    scale_n_pad = ((scale_n + 7) // 8) * 8
    exact_fit = (k % cols_per_wg) == 0
    unshuf_stride = scale_n_pad if pad_unshuffled_stride else scale_n

    name = (
        f"glimmer_silu_mxfp4_quant_k{k}_sh{int(shuffle)}_ps{int(pad_unshuffled_stride)}"
    )

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first("p_x", "p_q", "p_s", "row_stride_x", force=preload)
    def kernel(
        p_x: fx.Int64,
        p_q: fx.Int64,
        p_s: fx.Int64,
        row_stride_x: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        lane = fx.thread_idx.x
        tile_k = fx.block_idx.x
        row = fx.block_idx.y

        col = tile_k * i32(cols_per_wg) + lane * i32(width)
        group = tile_k * i32(16) + lane.shrui(i32(2))

        row_x_bytes = i64(row) * i64(row_stride_x) * i64(2)
        gate_buf = f.rsrc(p_x + row_x_bytes, i32(k * 2))
        up_buf = f.rsrc(p_x + row_x_bytes + i64(k * 2), i32(k * 2))
        q_buf = f.rsrc(p_q + i64(row) * i64(k // 2), i32(k // 2))

        if const_expr(shuffle):
            row_blk = row.shrui(i32(5))
            s_buf = f.rsrc(
                p_s + i64(row_blk) * i64(scale_n_pad * 32),
                i32(scale_n_pad * 32),
            )
        else:
            s_buf = f.rsrc(
                p_s + i64(row) * i64(unshuf_stride),
                i32(scale_n),
            )

        gate_raw = f.load(gate_buf, col * i32(2), 4)
        up_raw = f.load(up_buf, col * i32(2), 4)

        log2e_neg = f32(_NEG_LOG2E)
        one = f32(1.0)
        vals = []
        for j in range_constexpr(4):
            gw = i32(gate_raw[j])
            uw = i32(up_raw[j])
            g0 = (gw << i32(16)).bitcast(f32)
            g1 = (gw & i32(-65536)).bitcast(f32)
            u0 = (uw << i32(16)).bitcast(f32)
            u1 = (uw & i32(-65536)).bitcast(f32)

            e0 = f32(fx.rocdl.exp2(T.f32, fx.as_ir_value(g0 * log2e_neg)))
            e1 = f32(fx.rocdl.exp2(T.f32, fx.as_ir_value(g1 * log2e_neg)))
            # Exact match with vllm::act_and_mul_kernel: BF16 round #1 after SiLU,
            # then multiply by up and BF16 round #2 before MXFP4 quantization.
            a0, a1, _ = _pk_bf16_round_pair(fx, g0 / (one + e0), g1 / (one + e1))
            h0, h1, _ = _pk_bf16_round_pair(fx, a0 * u0, a1 * u1)
            vals.extend((h0, h1))

        packed, e8m0 = _quantize_block32_lane8(f, fx, T, lane, vals)

        if const_expr(exact_fit):
            f.buffer_store(packed, q_buf, col.shrui(i32(3)))
        else:
            if col < i32(k):
                f.buffer_store(packed, q_buf, col.shrui(i32(3)))

        is_leader = (lane & i32(3)) == i32(0)
        if const_expr(shuffle):
            row_lo16 = row & i32(15)
            row_hi16 = row.shrui(i32(4)) & i32(1)
            s_off = _shuffled_scale_offset(fx, row_lo16, row_hi16, group)
        else:
            s_off = group

        if const_expr(exact_fit):
            if is_leader:
                f.buffer_store(fx.Uint8(e8m0), s_buf, s_off, offset_is_bytes=True)
        else:
            if is_leader & (group < i32(scale_n)):
                f.buffer_store(fx.Uint8(e8m0), s_buf, s_off, offset_is_bytes=True)

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_q: fx.Int64,
        p_s: fx.Int64,
        row_stride_x: fx.Int32,
        grid_k: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x=p_x,
            p_q=p_q,
            p_s=p_s,
            row_stride_x=row_stride_x,
        ).launch(grid=(grid_k, m, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# --------------------------------------------------------------------------
# Deliverable 2: Fused Pre-MLP Sandwich Norm + Dynamic Block-32 MXFP4 Quant
# --------------------------------------------------------------------------


@cache
def build_sandwich_mxfp4_quant(
    k: int,
    post_fp32: bool = False,
    pre_fp32: bool = False,
    shuffle: bool = True,
    pad_unshuffled_stride: bool = False,
    preload: bool = False,
    inject_race: int = 0,
):
    """Build 4-wave K4 1-load hoisted FlyDSL sandwich norm + MXFP4 quantizer.

    Hoists all 4 input tensor loads (`x`, `residual`, `post`, `pre`) across all
    turns before Barrier #1 (0 global/buffer loads after Barrier #1), uses only
    2 `s_barrier`s (32 B LDS, 0 bank conflicts), stores vectorized `b128`
    `residual_out`, and emits `(x_fp4, x_scales)` via `v_cvt_scalef32_pk_fp4_f32`.
    """
    assert 0 < k <= 8192 and k % MXFP4_GROUP == 0
    f = _fly()
    fx, T = f.fx, f.T
    from flydsl.expr import const_expr, range_constexpr

    waves = 4
    width = 8
    threads = waves * 64  # 256 threads
    turns = -(-k // (threads * width))  # 4 turns for K=6656
    exact_fit = (turns * threads * width) == k
    scale_n = k // MXFP4_GROUP
    scale_n_pad = ((scale_n + 7) // 8) * 8
    unshuf_stride = scale_n_pad if pad_unshuffled_stride else scale_n
    # 2 inter-wave reduction slots x 4 waves x 4 bytes = 32 bytes LDS.
    smem_bytes = waves * 2 * 4

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    race_tag = f"_race{inject_race}" if inject_race else ""
    name = (
        f"glimmer_sandwich_mxfp4_quant_k{k}_w{int(post_fp32)}{int(pre_fp32)}"
        f"_sh{int(shuffle)}_ps{int(pad_unshuffled_stride)}{race_tag}"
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
        "p_q",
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
        tid, row = fx.thread_idx.x, fx.block_idx.x
        lane, wave = tid % i32(64), f.uniform(tid.shrui(i32(6)))

        row_x_bytes = i64(row) * i64(row_stride_x) * i64(2)
        row_r_bytes = i64(row) * i64(row_stride_r) * i64(2)
        row_out_bytes = i64(row) * i64(k * 2)

        x = f.rsrc(p_x + row_x_bytes, i32(k * 2))
        r = f.rsrc(p_r + row_r_bytes, i32(k * 2))
        out = f.rsrc(p_out + row_out_bytes, i32(k * 2))
        post = f.rsrc(p_post, i32(k * (4 if post_fp32 else 2)))
        pre = f.rsrc(p_pre, i32(k * (4 if pre_fp32 else 2)))
        q_buf = f.rsrc(p_q + i64(row) * i64(k // 2), i32(k // 2))

        if const_expr(shuffle):
            row_blk = row.shrui(i32(5))
            s_buf = f.rsrc(
                p_s + i64(row_blk) * i64(scale_n_pad * 32),
                i32(scale_n_pad * 32),
            )
        else:
            s_buf = f.rsrc(
                p_s + i64(row) * i64(unshuf_stride),
                i32(scale_n),
            )

        raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = i32(fx.ptrtoint(raw))

        def load_bf16_raw(res, col):
            return f.load(res, col * i32(2), 4)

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
                return [
                    f.load(res, col * i32(4) + i32(j * 16), 4)
                    for j in range_constexpr(2)
                ]
            return load_bf16_raw(res, col)

        def unpack_weight(raw_w, is_fp32):
            if const_expr(is_fp32):
                vals = []
                for j in range_constexpr(2):
                    words = raw_w[j]
                    vals.extend(i32(words[t]).bitcast(f32) for t in range_constexpr(4))
                return vals
            return unpack_bf16(raw_w)

        def wave_sum(value):
            for d in (8, 4, 2, 1, 16, 32):
                peer = (lane ^ i32(d)) << i32(2)
                remote = f.call(
                    T.i32, "llvm.amdgcn.ds.bpermute", peer, value.bitcast(i32)
                )
                value = value + i32(remote).bitcast(f32)
            return value

        def interwave_sum(value, base, barrier_id):
            if lane == i32(0):
                fx.ptr_store(value, f.lds(base, wave * i32(4), T.f32))
            if const_expr(inject_race != barrier_id):
                fx.gpu.barrier()
            v0 = f32(fx.ptr_load(f.lds(base, i32(0), T.f32), result_type=T.f32))
            v1 = f32(fx.ptr_load(f.lds(base, i32(4), T.f32), result_type=T.f32))
            v2 = f32(fx.ptr_load(f.lds(base, i32(8), T.f32), result_type=T.f32))
            v3 = f32(fx.ptr_load(f.lds(base, i32(12), T.f32), result_type=T.f32))
            return (v0 + v2) + (v1 + v3)

        def rms_scale(values, offset, eps, barrier_id):
            # Exact binary tree reduction order matching `_sandwich_norm_kernel`.
            def leaf(i):
                a, b = values[i], values[i + 2]
                return (a * a) + (b * b)

            evens = [leaf(i) for i in range_constexpr(0, turns * width, 4)]
            odds = [leaf(i) for i in range_constexpr(1, turns * width, 4)]
            squares = wave_sum(_tree_sum(evens) + _tree_sum(odds))
            squares = interwave_sum(squares, smem + i32(offset), barrier_id)
            return f32(f.call(T.f32, "llvm.amdgcn.rsq.f32", squares / f32(k) + eps))

        cols = [
            (tid + i32(turn * threads)) * i32(width) for turn in range_constexpr(turns)
        ]

        # ------------------------------------------------------------------
        # K4 branchless 1-load hoist: issue ALL x, r, post, pre loads across
        # every turn BEFORE Barrier #1. Buffer descriptors return 0 for cols
        # >= K with zero branches; 0 global/buffer loads occur after Barrier #1.
        # ------------------------------------------------------------------
        x_raw = [load_bf16_raw(x, c) for c in cols]
        r_raw = [load_bf16_raw(r, c) for c in cols]
        post_raw = [load_weight_raw(post, c, post_fp32) for c in cols]
        pre_raw = [load_weight_raw(pre, c, pre_fp32) for c in cols]

        # Post-attn RMS scale (Barrier #1).
        x_sq_in = []
        for t in range_constexpr(turns):
            x_sq_in.extend(unpack_bf16(x_raw[t]))
        a = rms_scale(x_sq_in, 0, eps_post, 1)

        # Residual update: value = (x * a) * (post + 1) + r, vectorized b128 store.
        r_values = []
        for t in range_constexpr(turns):
            c = cols[t]
            x_vals = unpack_bf16(x_raw[t])
            r_vals = unpack_bf16(r_raw[t])
            post_vals = unpack_weight(post_raw[t], post_fp32)
            new = [
                (x_vals[j] * a) * (post_vals[j] + f32(1.0)) + r_vals[j]
                for j in range_constexpr(width)
            ]
            r_values.extend(new)
            bf16_words = [
                _pk_bf16_round_pair(fx, new[j], new[j + 1])[2]
                for j in range_constexpr(0, width, 2)
            ]
            if const_expr(exact_fit):
                f.buffer_store(
                    fx.as_ir_value(f.Vec.from_elements(bf16_words, i32)),
                    out,
                    c.shrui(i32(1)),
                )
            else:
                if c < i32(k):
                    f.buffer_store(
                        fx.as_ir_value(f.Vec.from_elements(bf16_words, i32)),
                        out,
                        c.shrui(i32(1)),
                    )

        # Pre-MLP RMS scale (Barrier #2 — ZERO Barrier #3 needed for MXFP4!).
        b = rms_scale(r_values, waves * 4, eps_pre, 2)

        is_leader = (lane & i32(3)) == i32(0)
        row_lo16 = row & i32(15)
        row_hi16 = row.shrui(i32(4)) & i32(1)

        # Normalize, round to BF16 (matching _sandwich_norm_kernel HBM store),
        # and quantize each 32-element block (4 consecutive lanes) to MXFP4.
        for t in range_constexpr(turns):
            c = cols[t]
            pre_vals = unpack_weight(pre_raw[t], pre_fp32)
            norm_vals = []
            for j in range_constexpr(0, width, 2):
                n0, n1, _ = _pk_bf16_round_pair(
                    fx,
                    (r_values[t * width + j] * b) * (pre_vals[j] + f32(1.0)),
                    (r_values[t * width + j + 1] * b) * (pre_vals[j + 1] + f32(1.0)),
                )
                norm_vals.extend((n0, n1))

            packed, e8m0 = _quantize_block32_lane8(f, fx, T, lane, norm_vals)
            if const_expr(exact_fit):
                f.buffer_store(packed, q_buf, c.shrui(i32(3)))
            else:
                if c < i32(k):
                    f.buffer_store(packed, q_buf, c.shrui(i32(3)))

            group = c.shrui(i32(5))
            if const_expr(shuffle):
                s_off = _shuffled_scale_offset(fx, row_lo16, row_hi16, group)
            else:
                s_off = group

            if const_expr(exact_fit):
                if is_leader:
                    f.buffer_store(fx.Uint8(e8m0), s_buf, s_off, offset_is_bytes=True)
            else:
                if is_leader & (group < i32(scale_n)):
                    f.buffer_store(fx.Uint8(e8m0), s_buf, s_off, offset_is_bytes=True)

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


# --------------------------------------------------------------------------
# Host Wrappers, Custom Ops (torch.compile-safe), & Glimmer Serving Hooks
# --------------------------------------------------------------------------


def _alloc_mxfp4_outputs(
    device: torch.device, m: int, k: int, shuffle_mode: int
) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
    """Allocate `(x_q, x_s)` and resolve `(do_shuffle, pad_unshuffled_stride)`."""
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
    # SHUFFLE_M_GE_32: shuffled iff M >= 32, else row-major in x_s[:M, :scaleN].
    do_shuffle = m >= 32
    return x_q, x_s, do_shuffle, not do_shuffle


def silu_and_mul_mxfp4_quant_flydsl(
    x: torch.Tensor,
    *,
    shuffle_mode: int = SHUFFLE_ALWAYS,
    out_scales_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU-and-mul + dynamic block-32 MXFP4 quant on gfx950."""
    m, cols = x.shape
    assert cols % (2 * MXFP4_GROUP) == 0, f"expected even 32-group width, got {cols}"
    k = cols // 2
    if x.stride(-1) != 1 or x.data_ptr() % 4 != 0 or x.stride(0) % 2 != 0:
        x = x.clone(memory_format=torch.contiguous_format)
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
    if m:
        grid_k = -(-k // 512)
        _run(
            build_silu_mxfp4_quant(
                k,
                shuffle=do_shuffle,
                pad_unshuffled_stride=pad_unshuf,
                preload=preload_enabled(),
            ),
            x.data_ptr(),
            x_q.data_ptr(),
            x_s.data_ptr(),
            x.stride(0),
            grid_k,
            m,
        )
    if shuffle_mode == SHUFFLE_NONE:
        return x_q, x_s
    return x_q.view(_FP4X2_DTYPE), x_s.view(_E8M0_DTYPE)


def sandwich_norm_mxfp4_quant_flydsl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    shuffle_mode: int = SHUFFLE_ALWAYS,
    inject_race: int = 0,
    out_scales_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused K4 1-load hoisted sandwich norm + dynamic block-32 MXFP4 quant."""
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
        _run(
            build_sandwich_mxfp4_quant(
                k,
                post_fp32=(post.dtype == torch.float32),
                pre_fp32=(pre.dtype == torch.float32),
                shuffle=do_shuffle,
                pad_unshuffled_stride=pad_unshuf,
                preload=preload_enabled(),
                inject_race=inject_race,
            ),
            x.data_ptr(),
            residual.data_ptr(),
            post.data_ptr(),
            pre.data_ptr(),
            x_q.data_ptr(),
            x_s.data_ptr(),
            r_out.data_ptr(),
            x.stride(0),
            residual.stride(0),
            float(post_eps),
            float(pre_eps),
            m,
        )
    if shuffle_mode == SHUFFLE_NONE:
        return x_q, x_s, r_out
    return x_q.view(_FP4X2_DTYPE), x_s.view(_E8M0_DTYPE), r_out


def _silu_mxfp4_op(
    x: torch.Tensor, shuffle_mode: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return silu_and_mul_mxfp4_quant_flydsl(x, shuffle_mode=shuffle_mode)


def _silu_mxfp4_fake(
    x: torch.Tensor, shuffle_mode: int
) -> tuple[torch.Tensor, torch.Tensor]:
    m, cols = x.shape
    k = cols // 2
    scale_n = k // MXFP4_GROUP
    if shuffle_mode == SHUFFLE_NONE:
        x_q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        x_s = torch.empty((m, scale_n), dtype=torch.uint8, device=x.device)
    else:
        scale_n_pad = ((scale_n + 7) // 8) * 8
        m_pad = ((m + 255) // 256) * 256
        x_q = torch.empty((m, k // 2), dtype=_FP4X2_DTYPE, device=x.device)
        x_s = torch.empty((m_pad, scale_n_pad), dtype=_E8M0_DTYPE, device=x.device)
    return x_q, x_s


def _sandwich_mxfp4_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    shuffle_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return sandwich_norm_mxfp4_quant_flydsl(
        x, residual, post, pre, post_eps, pre_eps, shuffle_mode=shuffle_mode
    )


def _sandwich_mxfp4_fake(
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
    "glimmer_silu_mxfp4_quant", _silu_mxfp4_op, fake_impl=_silu_mxfp4_fake
)
_silu_mxfp4_quant = eager_bypass_custom_op("glimmer_silu_mxfp4_quant", _silu_mxfp4_op)

direct_register_custom_op(
    "glimmer_sandwich_mxfp4_quant",
    _sandwich_mxfp4_op,
    fake_impl=_sandwich_mxfp4_fake,
)
_sandwich_mxfp4_quant = eager_bypass_custom_op(
    "glimmer_sandwich_mxfp4_quant", _sandwich_mxfp4_op
)


def _aiter_mxfp4_kernel(layer: torch.nn.Module):
    """Return `AiterMxfp4LinearKernel` if `layer` uses it without Hadamard."""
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


def mxfp4_shuffle_mode(layer: torch.nn.Module) -> int:
    """Static scale-shuffle contract matching `vllm/_aiter_ops.py` (no M guard)."""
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


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def silu_mxfp4_fusion_enabled(layer: torch.nn.Module, gate_up: torch.Tensor) -> bool:
    """True when Deliverable 1 (fused SiLU + MXFP4 quant) should serve `layer`."""
    if not envs.VLLM_ROCM_GLIMMER_FUSED_SILU_MXFP4_QUANT:
        return False
    if (
        not _on_gfx950()
        or not gate_up.is_cuda
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or getattr(layer, "requires_unquantized_input", False)
    ):
        return False
    if (
        isinstance(layer, RowParallelLinear)
        and layer.tp_size > 1
        and not layer.input_is_parallel
    ):
        return False
    kernel = _aiter_mxfp4_kernel(layer)
    if kernel is None:
        return False
    k = gate_up.shape[1] // 2
    if gate_up.shape[1] != 2 * k or k == 0 or k % MXFP4_GROUP != 0:
        return False
    return not (
        mxfp4_shuffle_mode(layer) == SHUFFLE_M_GE_32 and (k // MXFP4_GROUP) % 8 != 0
    )


def sandwich_mxfp4_fusion_enabled(
    layer: torch.nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.nn.Module,
    pre: torch.nn.Module,
) -> bool:
    """True when Deliverable 2 (fused sandwich norm + MXFP4 quant) should run."""
    if not envs.VLLM_ROCM_GLIMMER_FUSED_SANDWICH_MXFP4_QUANT:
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
        mxfp4_shuffle_mode(layer) == SHUFFLE_M_GE_32 and (k // MXFP4_GROUP) % 8 != 0
    )


def fused_silu_mxfp4_input(
    layer: torch.nn.Module, gate_up: torch.Tensor
) -> GlimmerMxfp4Input:
    """Compute pre-quantized `(h_fp4, h_scale)` from `[M, 2*K]` gate_up."""
    mode = mxfp4_shuffle_mode(layer)
    x_q, x_s = _silu_mxfp4_quant(gate_up, mode)
    return GlimmerMxfp4Input(x_q=x_q, x_s=x_s, orig_shape=gate_up.shape)


def fused_sandwich_mxfp4_input(
    layer: torch.nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.nn.Module,
    pre: torch.nn.Module,
) -> tuple[GlimmerMxfp4Input, torch.Tensor]:
    """Compute pre-quantized `(x_fp4, x_scale)` and updated `residual_out`."""
    mode = mxfp4_shuffle_mode(layer)
    x_q, x_s, r_out = _sandwich_mxfp4_quant(
        x,
        residual,
        post.weight,
        pre.weight,
        float(post.variance_epsilon),
        float(pre.variance_epsilon),
        mode,
    )
    return GlimmerMxfp4Input(x_q=x_q, x_s=x_s, orig_shape=x.shape), r_out


def apply_mxfp4_input(
    layer: torch.nn.Module, mxfp4_in: GlimmerMxfp4Input
) -> torch.Tensor:
    """Invoke AITER MXFP4 GEMM directly on pre-quantized `(x_q, x_s)`."""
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


def warm_up_mxfp4_fusions(model: torch.nn.Module) -> int:
    """Precompile all active Glimmer FlyDSL MXFP4 fusion kernels before serving.

    Both kernels take dynamic `M` across `M in [1, 65535]`, so compiling each
    distinct `(K, weight_dtypes, shuffle)` signature at startup guarantees zero
    late JIT across `M in [1, 4096]`.
    """
    use_silu = envs.VLLM_ROCM_GLIMMER_FUSED_SILU_MXFP4_QUANT
    use_sandwich = envs.VLLM_ROCM_GLIMMER_FUSED_SANDWICH_MXFP4_QUANT
    if not (use_silu or use_sandwich) or not _on_gfx950():
        return 0

    warmed_silu: set[tuple[int, int]] = set()
    warmed_sandwich: set[tuple[int, torch.dtype, torch.dtype, int]] = set()
    compiled = 0

    for module in model.modules():
        mlp = getattr(module, "mlp", None)
        if mlp is None:
            continue
        down_proj = getattr(mlp, "down_proj", None)
        gate_up_proj = getattr(mlp, "gate_up_proj", None)

        if (
            use_silu
            and down_proj is not None
            and _aiter_mxfp4_kernel(down_proj) is not None
        ):
            k = down_proj.input_size_per_partition
            mode = mxfp4_shuffle_mode(down_proj)
            sig = (k, mode)
            if k > 0 and k % MXFP4_GROUP == 0 and sig not in warmed_silu:
                warmed_silu.add(sig)
                device = down_proj.weight.device
                rows_list = (1, 32) if mode == SHUFFLE_M_GE_32 else (1,)
                for m in rows_list:
                    x = torch.zeros((m, 2 * k), dtype=torch.bfloat16, device=device)
                    silu_and_mul_mxfp4_quant_flydsl(x, shuffle_mode=mode)
                    compiled += 1

        if (
            use_sandwich
            and gate_up_proj is not None
            and _aiter_mxfp4_kernel(gate_up_proj) is not None
        ):
            post = getattr(module, "post_attention_layernorm", None)
            pre = getattr(module, "pre_feedforward_layernorm", None)
            if post is not None and pre is not None:
                k = gate_up_proj.input_size_per_partition
                mode = mxfp4_shuffle_mode(gate_up_proj)
                sig_s = (k, post.weight.dtype, pre.weight.dtype, mode)
                if (
                    0 < k <= 8192
                    and k % MXFP4_GROUP == 0
                    and post.weight.dtype in (torch.bfloat16, torch.float32)
                    and pre.weight.dtype in (torch.bfloat16, torch.float32)
                    and sig_s not in warmed_sandwich
                ):
                    warmed_sandwich.add(sig_s)
                    device = gate_up_proj.weight.device
                    rows_list = (1, 32) if mode == SHUFFLE_M_GE_32 else (1,)
                    for m in rows_list:
                        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                        r = torch.zeros_like(x)
                        sandwich_norm_mxfp4_quant_flydsl(
                            x,
                            r,
                            post.weight,
                            pre.weight,
                            float(post.variance_epsilon),
                            float(pre.variance_epsilon),
                            shuffle_mode=mode,
                        )
                        compiled += 1

    return compiled
