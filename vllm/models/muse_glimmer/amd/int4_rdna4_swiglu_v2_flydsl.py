# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL fused SwiGLU + INT8 act_quant kernels for RDNA 4 (`gfx1201`).

Implements two independent default-OFF native FlyDSL kernel suites reusing
`int4_rdna4.pack()`'s exact weight layout (ZERO weight repacking) and the exact
`fractional_q4` `GROUP=256` segmented FP32 reduction + BF16 SwiGLU + IEEE-754
FP32 INT8 quantization contract (`diff_bytes == 0` vs unfused
`int4_rdna4.w4a8()` + `silu_input()` across BOTH `parallel=False` and
`parallel=True` and BOTH `single_round=False` and `single_round=True`):

1. `VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU` (`1 <= M <= 32`, TP1 & TP2):
   - 64-col sub-step rolling weight-only prefetch (branchless unconditional
     clamped prefetch pinned after activation loads -> 0 K-loop `vmcnt(0)`
     stalls), commutative-K `v_wmma_i32_16x16x16_iu8` (halving accumulator
     VGPRs vs hi/lo `iu4`, eliminating `_nibbles(x)` VALU overhead, enabling
     single-weight-pass `M=17..32` at `<= 96` VGPRs / `16` w/SIMD!), or
     `v_dot4_i32_iu8` for `M <= 2`, plus lazy post-loop `fs`/`ss` loads and
     optional intra-WG `waves_k` exact segment reduction.
   - Emits `(h_out [M, N/2] BF16, tile_peaks [M, T] FP32)` -> vectorized
     zero-LDS/zero-barrier `peak_act_quant` (or `reduce_row_peaks` +
     `tensor_model_parallel_all_gather` + `peak_act_quant` when `parallel=True`).

2. `VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU` (`M >= 48`, TP1 & TP2):
   - Unpacked-in-`wstore` double-buffered LDS weight staging (100% coalesced
     256-byte `buffer_load_b64`, 0 `v_permlanex16_b32`, unpacked ONCE into
     `ds_store_b128` -> **ZERO weight-unpack VALU inside the inner WMMA loop**
     for `200+ TFLOPS` peak WMMA utilization!) where each WG pairs `BN_OUT`
     gate columns (`col`) and `BN_OUT` up columns (`col + N/2`), sharing the
     exact same coalesced `buffer_load_b128` commutative-K activation loads
     across both `gate` and `up` (2x less activation traffic).
   - Zero-bubble `b`-outside-`j` rolling `rx[0]`/`rx[1]` activation pipeline
     (0 K-loop `vmcnt(0)` stalls, 0 double-buffer VGPR bloat), FlyDSL 0.5.5
     compatible wave-uniform `s_buffer_load_b256` factor loads (`v_fma_mix_f32`
     dequant, 0 factor LDS), in-register `SiLU(gate) * up` + coalesced 16-byte
     (`8` BF16) `h_out` store + 1-shuffle wave peak + LDS-reused tile peak
     emission -> `reduce_row_peaks` + `peak_act_quant` (`peak_tiles == 1` or
     `2`, 0-shuffle scalar-peak fast path), eliminating the `[M, N_total]` BF16
     GDDR6 writeback & double-readback across `c16`/`c32` and `8K..128K` prefill.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW = 0x0F0F0F0F


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


def _i32(value):
    return fx.Int32(value).ir_value()


def _flag(value: bool):
    i1 = ir.IntegerType.get_signless(1)
    return llvm.mlir_constant(ir.IntegerAttr.get(i1, int(value)))


def _uniform(value):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(value)], [], [])
    )


def _lane_id():
    i32 = ir.IntegerType.get_signless(32)
    raw = llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
    res = llvm.inline_asm(i32, [raw], "", "=v,0", has_side_effects=True)
    return fx.Int32(res[0] if isinstance(res, (list, tuple)) else res)


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(hint)]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _store2(ptr, offset, words, soffset=0):
    vec = fx.Vector.from_elements(words, fx.Int32)
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(0),
    ]
    llvm.call_intrinsic(None, "llvm.amdgcn.raw.ptr.buffer.store.v2i32", args, [], [])


def _sload8(ptr, offset):
    """Load 16 contiguous FP16 values using FlyDSL 0.5.5 128-bit scalar loads."""
    off = _uniform(offset)
    lo = fx.rocdl.s_buffer_load(ptr, off, count=4)
    hi = fx.rocdl.s_buffer_load(ptr, _uniform(off + 4), count=4)
    return (
        fx.Int32(lo[0]),
        fx.Int32(lo[1]),
        fx.Int32(lo[2]),
        fx.Int32(lo[3]),
        fx.Int32(hi[0]),
        fx.Int32(hi[1]),
        fx.Int32(hi[2]),
        fx.Int32(hi[3]),
    )


def _sload1(ptr, offset):
    """Wave-uniform 4-byte `s_buffer_load_b32` (FlyDSL 0.5.5 compatible)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=1))


def _load_f16(ptr, offset, soffset=0):
    """One FP16 value as FP32."""
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    half = llvm.call_intrinsic(
        ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
    )
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, half))


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _bits_f32(word):
    return fx.Int32(word).bitcast(fx.Float32)


def _unpack_f16_pair(word):
    """Unpack 2 packed FP16 values in an i32 into `(lo_f32, hi_f32)`."""
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _bf16_f32(val):
    return fx.Float32(
        llvm.fpext(
            ir.F32Type.get(),
            llvm.fptrunc(ir.BF16Type.get(), fx.Float32(val).ir_value()),
        )
    )


def _swiglu_bf16(g_acc, u_acc, scale, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna4.w4a8()` + `silu_input()`."""
    g_bf16 = _bf16_f32(fx.Float32(g_acc) * scale)
    u_bf16 = _bf16_f32(fx.Float32(u_acc) * scale)
    exp_v = fx.Float32(llvm.intr_exp((-g_bf16).ir_value()))
    act = g_bf16 / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = _bf16_f32(act)
    h_raw = llvm.fptrunc(ir.BF16Type.get(), (act * u_bf16).ir_value())
    h_f32 = fx.Float32(llvm.fpext(ir.F32Type.get(), h_raw))
    return h_raw, h_f32


def _bf16_pair_raw(h0_raw, h1_raw):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, h0_raw))
    b1 = llvm.zext(i32, llvm.bitcast(i16, h1_raw))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _wmma_iu8(a, b, acc, sign_a: bool, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v, b_v = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x16_iu8_(
        v8, a_v, b_v, acc.ir_value(), sign_a=sign_a, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _dot4(a, b, acc):
    args = [_flag(True), _i32(a), _flag(False), _i32(b), _i32(acc), _flag(False)]
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.amdgcn.sudot4", args, [], []))


def _code_offset(tile, k: int, block, pos):
    return tile // 2 * (k * 16) + block * 512 + (tile % 2 * 16 + pos) * 16


def _factor_offset(tile, groups: int, pos):
    return tile // 2 * (groups * _FACTOR_BYTES) + (tile % 2 * 16 + pos) * 2


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


# ============================================================================
# Shared Phase-2 Quantizers: `reduce_row_peaks` + `peak_act_quant`
# ============================================================================


@functools.cache
def _build_reduce_row_peaks(peak_tiles: int):
    """Single-wave32 per-row tile-peak reducer (`[M, T] -> [M, 1]` FP32).

    Zero LDS, zero barriers, zero atomics. Feeds BOTH TP2 `parallel=True`
    global shared peak gather AND large-M `parallel=False` 1-scalar-load quant.
    """
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    P_ITERS = -(-N_V4 // 32) if VEC4 else -(-peak_tiles // 32)

    @flyc.kernel(
        name=f"glimmer_r97_reduce_row_peaks_t{peak_tiles}",
        known_block_size=[32, 1, 1],
    )
    def glimmer_r97_reduce_row_peaks(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
    ):
        (pp,) = _buffers(tile_peaks)
        rp = fx.get_iter(row_peaks)
        row = _uniform(fx.block_idx.x)
        lane = fx.thread_idx.x
        p_row_soff = _uniform(row * (peak_tiles * 4))

        p_loads = []
        if const_expr(VEC4):
            for it in range_constexpr(P_ITERS):
                idx = it * 32 + lane
                if const_expr((it + 1) * 32 <= N_V4):
                    p_loads.append((True, _load(pp, idx * 16, 4, soffset=p_row_soff)))
                else:
                    idx_safe = (idx < N_V4).select(idx, fx.Int32(N_V4 - 1))
                    p_loads.append(
                        (idx < N_V4, _load(pp, idx_safe * 16, 4, soffset=p_row_soff))
                    )
        else:
            for it in range_constexpr(P_ITERS):
                idx = it * 32 + lane
                if const_expr((it + 1) * 32 <= peak_tiles):
                    p_loads.append((True, _load(pp, idx * 4, 1, soffset=p_row_soff)))
                else:
                    idx_safe = (idx < peak_tiles).select(idx, fx.Int32(peak_tiles - 1))
                    p_loads.append(
                        (
                            idx < peak_tiles,
                            _load(pp, idx_safe * 4, 1, soffset=p_row_soff),
                        )
                    )

        peak = fx.Float32(0.0)
        if const_expr(VEC4):
            for cond, vec in p_loads:
                lp = fx.Float32(0.0)
                for e in range_constexpr(4):
                    val = _bits_f32(vec[e])
                    lp = fx.Float32(llvm.intr_maxnum(lp.ir_value(), val.ir_value()))
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
        else:
            for cond, word in p_loads:
                lp = _bits_f32(word)
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))

        for dist in (16, 8, 4, 2, 1):
            peer = fx.gpu.shuffle_xor(peak, dist, 32)
            peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

        if lane == 0:
            fx.ptr_store(peak, rp + fx.Int64(row))

    @flyc.jit
    def launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_r97_reduce_row_peaks(tile_peaks, row_peaks).launch(
            grid=(rows,), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


@functools.cache
def _build_peak_act_quant(K: int, peak_tiles: int, groups_per_wg: int = 2):
    """Single-wave32 multi-WG INT8 quantizer using precomputed row/tile peaks.

    Zero LDS, zero barriers, zero atomics. Supports:
    - `peak_tiles == 1`: single `s_buffer_load_b32` (0-shuffle large-M path)
    - `peak_tiles == 2`: two `s_buffer_load_b32` + `maxnum` (0-shuffle TP2 path)
    - `peak_tiles > 2`: vectorized `b128` tile-peak reduction (1-launch small-M)
    Exact IEEE-754 FP32 division + `rint` (`diff_bytes == 0` vs `silu_input`).
    """
    G = K // GROUP
    N_BLOCKS = -(-G // groups_per_wg)
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    P_ITERS = -(-N_V4 // 32) if VEC4 else -(-peak_tiles // 32)

    @flyc.kernel(
        name=f"glimmer_r97_peak_act_quant_k{K}_t{peak_tiles}_g{groups_per_wg}",
        known_block_size=[32, 1, 1],
    )
    def glimmer_r97_peak_act_quant(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
    ):
        f32_ty = ir.F32Type.get()
        f16_ty = ir.F16Type.get()
        i32_ty = ir.IntegerType.get_signless(32)
        hp, pp, qp = _buffers(h, peaks, qx)
        xsp = fx.get_iter(xs)
        sxp = fx.get_iter(sx)
        wg_g = _uniform(fx.block_idx.x)
        row = _uniform(fx.block_idx.y)
        lane = fx.thread_idx.x
        h_row_soff = _uniform(row * (K * 2))
        q_row_soff = _uniform(row * K)

        h_vecs = []
        for j in range_constexpr(groups_per_wg):
            g = _uniform(wg_g * groups_per_wg + j)
            g_safe = (
                g
                if const_expr(G % groups_per_wg == 0)
                else _uniform((g < G).select(g, fx.Int32(G - 1)))
            )
            h_vecs.append(
                _load(
                    hp,
                    lane * 16,
                    4,
                    soffset=_uniform(h_row_soff + g_safe * (GROUP * 2)),
                )
            )

        if const_expr(peak_tiles == 1):
            peak = _bits_f32(_sload1(pp, row))
        elif const_expr(peak_tiles == 2):
            p0 = _bits_f32(_sload1(pp, _uniform(row * 2)))
            p1 = _bits_f32(_sload1(pp, _uniform(row * 2 + 1)))
            peak = fx.Float32(llvm.intr_maxnum(p0.ir_value(), p1.ir_value()))
        else:
            p_row_soff = _uniform(row * (peak_tiles * 4))
            p_loads = []
            if const_expr(VEC4):
                for it in range_constexpr(P_ITERS):
                    idx = it * 32 + lane
                    if const_expr((it + 1) * 32 <= N_V4):
                        p_loads.append(
                            (True, _load(pp, idx * 16, 4, soffset=p_row_soff))
                        )
                    else:
                        idx_safe = (idx < N_V4).select(idx, fx.Int32(N_V4 - 1))
                        p_loads.append(
                            (
                                idx < N_V4,
                                _load(pp, idx_safe * 16, 4, soffset=p_row_soff),
                            )
                        )
            else:
                for it in range_constexpr(P_ITERS):
                    idx = it * 32 + lane
                    if const_expr((it + 1) * 32 <= peak_tiles):
                        p_loads.append(
                            (True, _load(pp, idx * 4, 1, soffset=p_row_soff))
                        )
                    else:
                        idx_safe = (idx < peak_tiles).select(
                            idx, fx.Int32(peak_tiles - 1)
                        )
                        p_loads.append(
                            (
                                idx < peak_tiles,
                                _load(pp, idx_safe * 4, 1, soffset=p_row_soff),
                            )
                        )

            peak = fx.Float32(0.0)
            if const_expr(VEC4):
                for cond, vec in p_loads:
                    lp = fx.Float32(0.0)
                    for e in range_constexpr(4):
                        val = _bits_f32(vec[e])
                        lp = fx.Float32(llvm.intr_maxnum(lp.ir_value(), val.ir_value()))
                    if not isinstance(cond, bool):
                        lp = cond.select(lp, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
            else:
                for cond, word in p_loads:
                    lp = _bits_f32(word)
                    if not isinstance(cond, bool):
                        lp = cond.select(lp, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))

            for dist in (16, 8, 4, 2, 1):
                peer = fx.gpu.shuffle_xor(peak, dist, 32)
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

        quot = peak / fx.Float32(127.0)
        scale = fx.Float32(
            llvm.intr_maxnum(quot.ir_value(), fx.Float32(2.0**-24).ir_value())
        )
        scale = fx.Float32(llvm.fpext(f32_ty, llvm.fptrunc(f16_ty, scale.ir_value())))
        if (wg_g == 0) & (lane == 0):
            fx.ptr_store(scale, xsp + fx.Int64(row))

        def quantize_val(v):
            q = llvm.intr_rint((v / scale).ir_value())
            q = llvm.intr_minnum(q, fx.Float32(127.0).ir_value())
            q = llvm.intr_maxnum(q, fx.Float32(-127.0).ir_value())
            return fx.Int32(llvm.fptosi(i32_ty, q))

        for j in range_constexpr(groups_per_wg):
            g = _uniform(wg_g * groups_per_wg + j)

            def _emit_group(hv, grp):
                total = fx.Int32(0)
                words = []
                for pair_i in range_constexpr(2):
                    w0 = fx.Int32(hv[2 * pair_i])
                    w1 = fx.Int32(hv[2 * pair_i + 1])
                    codes = [
                        quantize_val(_bits_f32(bits))
                        for bits in (w0 << 16, w0 & -65536, w1 << 16, w1 & -65536)
                    ]
                    packed = fx.Int32(0)
                    for e in range_constexpr(4):
                        total = total + codes[e]
                        packed = packed | ((codes[e] & 255) << (8 * e))
                    words.append(packed)
                _store2(qp, lane * 8, words, soffset=_uniform(q_row_soff + grp * GROUP))
                for dist in (16, 8, 4, 2, 1):
                    total = total + fx.Int32(total.shuffle_xor(dist, 32))
                if lane == 0:
                    fx.ptr_store(
                        total, sxp + (fx.Int64(row) * fx.Int64(G) + fx.Int64(grp))
                    )

            if const_expr(G % groups_per_wg == 0):
                _emit_group(h_vecs[j], g)
            else:
                if g < G:
                    _emit_group(h_vecs[j], g)

    @flyc.jit
    def launch(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_r97_peak_act_quant(h, peaks, qx, xs, sx).launch(
            grid=(N_BLOCKS, rows), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    """Reduce compact `[M, T]` tile peaks into `[M, 1]` local row maxima."""
    m, peak_tiles = tile_peaks.shape
    row_peaks = tile_peaks.new_empty((m, 1), dtype=torch.float32)
    if m == 0:
        return row_peaks
    _build_reduce_row_peaks(peak_tiles)(
        tile_peaks.view(-1),
        row_peaks.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return row_peaks


def _default_groups_per_wg(groups: int, large_m: bool) -> int:
    if large_m:
        if groups >= 39 and groups % 3 == 0:
            return 3
        if groups >= 32 and groups % 2 == 0:
            return 2
        return 1
    return 2 if (groups >= 64 and groups % 2 == 0) else 1


def peak_act_quant(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    groups_per_wg: int | None = None,
    *,
    large_m: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase 2 of RDNA4 fused SwiGLU: zero-LDS multi-WG exact INT8 quant."""
    m, half_n = h_out.shape
    peak_tiles = peaks.shape[1]
    groups = half_n // GROUP
    if groups_per_wg is None:
        groups_per_wg = _default_groups_per_wg(groups, large_m)
    qx_out = h_out.new_empty((m, half_n), dtype=torch.int8)
    xs_out = h_out.new_empty((m,), dtype=torch.float32)
    sx_out = h_out.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return qx_out, xs_out, sx_out
    _build_peak_act_quant(half_n, peak_tiles, groups_per_wg)(
        h_out.view(-1),
        peaks.view(-1).view(torch.int32),
        qx_out.view(-1).view(torch.int32),
        xs_out,
        sx_out.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return qx_out, xs_out, sx_out


def _finish_swiglu_quant(
    h_out: torch.Tensor,
    tile_peaks: torch.Tensor,
    *,
    parallel: bool,
    large_m: bool,
    peak_gather=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = h_out.shape[0]
    if parallel:
        if peak_gather is None:
            from vllm import envs

            if envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
                from .rdna_tp2_fused_scale_flydsl import (
                    try_rdna_tp2_p2p_reduce_peak_quant,
                )

                fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
                if fused_res is not None:
                    return fused_res
        local_peaks = reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"Glimmer TP2 fused SwiGLU requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return peak_act_quant(h_out, global_peaks, large_m=large_m)
    if large_m and tile_peaks.shape[1] > 2:
        row_peaks = reduce_row_peaks(tile_peaks)
        return peak_act_quant(h_out, row_peaks, large_m=True)
    return peak_act_quant(h_out, tile_peaks, large_m=large_m)


# ============================================================================
# Deliverable 1: `VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU` (`1 <= M <= 32`)
# ============================================================================


@dataclass(frozen=True)
class PipelinedSwiGLUConfig:
    """Low-VGPR 64-col rolling-prefetch fused gate+up SwiGLU config (`M<=32`)."""

    rows: int
    waves_n: int = 4
    waves_k: int = 1
    hint: int = 1


# TP2 silicon-verified winners (`N=19968, K=6656`), at exact measured row counts.
TP2_PIPELINED_SWIGLU = {
    1: PipelinedSwiGLUConfig(1, 4, 1, 1),
    8: PipelinedSwiGLUConfig(16, 4, 1, 1),
    32: PipelinedSwiGLUConfig(32, 2, 2, 1),
}


def pick_pipelined_swiglu_config(rows: int, n: int, k: int) -> PipelinedSwiGLUConfig:
    """Select an R9700 low-VGPR pipelined SwiGLU config for `1 <= M <= 32`."""
    half_n = n // 2
    g = k // GROUP
    segs = g // segment_groups(g)
    band = rows if rows <= 2 else (16 if rows <= 16 else 32)
    can_wk2 = segs >= 2 and segs % 2 == 0

    if band == 32:
        # Single weight pass across all 32 rows (`BANDS=2`); `waves_k=2` drops
        # `total` from VGPRs -> <=96 VGPRs (16 w/SIMD max occupancy)!
        if can_wk2:
            return PipelinedSwiGLUConfig(rows=32, waves_n=2, waves_k=2, hint=1)
        return PipelinedSwiGLUConfig(rows=32, waves_n=2, waves_k=1, hint=1)

    if half_n <= 9984 and can_wk2:
        # TP2 (N_half=9984 -> 624 pairs): waves_k=2 doubles active waves to
        # 1248 across 64 CUs (~19.5 waves/CU) at <=72 VGPRs (16 w/SIMD)!
        return PipelinedSwiGLUConfig(rows=band, waves_n=2, waves_k=2, hint=1)

    # TP1 (N_half=19968 -> 1248 pairs): 312 WGs x 4 waves = 1248 waves,
    # 0 K-reduction LDS, <=88 VGPRs (16 w/SIMD max occupancy), 0 vmcnt(0)!
    return PipelinedSwiGLUConfig(rows=band, waves_n=4, waves_k=1, hint=1)


@functools.cache
def _build_pipelined_swiglu(
    K: int,
    cfg: PipelinedSwiGLUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
):
    """Low-VGPR 64-col pipelined fused gate+up W4A8 SwiGLU (`1 <= M <= 32`).

    Uses commutative-K `v_wmma_i32_16x16x16_iu8` (for `M >= 3`) or
    `v_dot4_i32_iu8` (for `M <= 2`) on the exact `int4_rdna4.pack()` layout,
    halving accumulator VGPRs vs hi/lo `iu4` (`<= 96` VGPRs = `16` w/SIMD even
    at single-pass `M = 32`!) with branchless clamped prefetch pinned after
    activation loads (`0` K-loop `vmcnt(0)` stalls).
    """
    rows, waves_n, waves_k, hint = cfg.rows, cfg.waves_n, cfg.waves_k, cfg.hint
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert waves_k >= 1 and SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    DOT = rows < 16
    BANDS = 1 if DOT else rows // 16
    ROWS_LANE = rows if DOT else 8
    WAVES = waves_n * waves_k
    THREADS = 32 * WAVES
    CELLS = BANDS * 2 * ROWS_LANE
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)
    K_LDS_SLOTS = (
        (SEGS - 1) if (waves_k > 1 and WAVE_SEGS == 1) else (SEGS if waves_k > 1 else 0)
    )
    K_LDS_SEG_STRIDE = waves_n * rows * 32
    K_LDS_ELEMS = K_LDS_SLOTS * K_LDS_SEG_STRIDE
    PEAK_LDS_ELEMS = waves_n * rows if waves_n > 1 else 0

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"glimmer_r97_swiglu_m32_k{K}_r{rows}_wn{waves_n}_wk{waves_k}_h{hint}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_r97_pipelined_swiglu(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pp = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        if const_expr(K_LDS_ELEMS > 0):
            k_ptr, k_lds = _lds(shared, K_LDS_ELEMS, fx.Float32)
        if const_expr(PEAK_LDS_ELEMS > 0):
            peak_ptr, peak_lds = _lds(shared, PEAK_LDS_ELEMS, fx.Float32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16
        wn = _uniform(wave // waves_k) if const_expr(waves_k > 1) else wave
        wk = _uniform(wave % waves_k) if const_expr(waves_k > 1) else fx.Int32(0)

        half_n = _uniform(n // 2)
        half_tiles16 = _uniform(n // 32)
        out_tile16 = _uniform(fx.block_idx.x * waves_n + wn)
        tile_ok = out_tile16 < half_tiles16
        out_tile16_safe = _uniform(tile_ok.select(out_tile16, half_tiles16 - 1))
        row0 = _uniform(fx.block_idx.y * rows)

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform((wave_seg0 + WAVE_SEGS) * SEG)

        def clamp_m(row):
            return (row < m).select(row, fx.Int32(0))

        if const_expr(DOT):
            x_rows = [clamp_m(row0 + i) for i in range_constexpr(ROWS_LANE)]
        else:
            x_rows = [clamp_m(row0 + b * 16 + pos) for b in range_constexpr(BANDS)]
        x_base = [r * K + half * 32 for r in x_rows]

        t_gate = out_tile16_safe
        t_up = _uniform(out_tile16_safe + half_tiles16)
        w_base_g = _code_offset(t_gate, K, half, pos)
        w_base_u = _code_offset(t_up, K, half, pos)

        # 64-col weight-only rolling prefetch buffer: ONLY 8 VGPRs (4 gate + 4 up)!
        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        def fetch_w(g_val, sub_val):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            wg = _load(wp, w_base_g, width=4, hint=hint, soffset=w_soff)
            wu = _load(wp, w_base_u, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[e] = wg[e]
                w_buf[4 + e] = wu[e]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        acc_g_r = fx.make_rmem_tensor(BANDS * ROWS_LANE, fx.Int32)
        acc_u_r = fx.make_rmem_tensor(BANDS * ROWS_LANE, fx.Int32)

        # Prologue: prefetch first 64-col weight sub-step.
        fetch_w(g_start, fx.Int32(0))

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc_g_r.fill(0)
                acc_u_r.fill(0)

                fg_s = fg_o = fu_s = fu_o = None
                ss_all = None

                for sub_i in range_constexpr(4):
                    w_cur = [fx.Int32(w_buf[i]) for i in range_constexpr(8)]
                    x_soff = _uniform(g_val * GROUP + sub_i * 64)
                    sub_next = fx.Int32(0 if sub_i == 3 else sub_i + 1)
                    g_pf = g_nxt if const_expr(sub_i == 3) else g_val

                    # Issue activation loads (and on sub_i == 3, group fs/ss
                    # loads for BANDS==1 or fs loads for BANDS==2) BEFORE
                    # branchless fetch_w(next) so fetch_w sits strictly at the
                    # tail of loadcnt FIFO (`s_wait_loadcnt >= 2`, ZERO K-loop
                    # vmcnt(0) stalls even across dequant!).
                    xs_vecs = [
                        _load(xp, x_base[r], width=4, soffset=_uniform(x_soff + t * 16))
                        for r in range_constexpr(len(x_base))
                        for t in range_constexpr(2)
                    ]
                    if const_expr(sub_i == 3):
                        dq_lane = _lane_id()
                        dq_pos, dq_half = dq_lane % 16, dq_lane // 16
                        f_soff = _uniform(g_val * _FACTOR_BYTES)
                        fg_s = _load_f16(
                            fp, _factor_offset(t_gate, G, dq_pos), soffset=f_soff
                        )
                        fg_o = _load_f16(
                            zp, _factor_offset(t_gate, G, dq_pos), soffset=f_soff
                        )
                        fu_s = _load_f16(
                            fp, _factor_offset(t_up, G, dq_pos), soffset=f_soff
                        )
                        fu_o = _load_f16(
                            zp, _factor_offset(t_up, G, dq_pos), soffset=f_soff
                        )
                        s_soff = _uniform(g_val * 4)
                        ss_all = [
                            [
                                _load(
                                    sp,
                                    clamp_m(
                                        row0
                                        + (
                                            fx.Int32(i)
                                            if const_expr(DOT)
                                            else dq_half * 8 + b * 16 + i
                                        )
                                    )
                                    * (G * 4),
                                    1,
                                    soffset=s_soff,
                                )
                                for i in range_constexpr(ROWS_LANE)
                            ]
                            for b in range_constexpr(BANDS)
                        ]
                    fx.rocdl.sched_barrier(0)
                    fetch_w(g_pf, sub_next)
                    fx.rocdl.sched_barrier(0)

                    if const_expr(DOT):
                        for r in range_constexpr(ROWS_LANE):
                            v0 = xs_vecs[2 * r]
                            v1 = xs_vecs[2 * r + 1]
                            ag = fx.Int32(acc_g_r[r])
                            au = fx.Int32(acc_u_r[r])
                            for i in range_constexpr(2):
                                x0 = fx.Int32(v0[2 * i])
                                x1 = fx.Int32(v0[2 * i + 1])
                                wg_w = w_cur[i]
                                wu_w = w_cur[4 + i]
                                ag = _dot4(x0, wg_w & _LOW, ag)
                                ag = _dot4(x1, (wg_w >> 4) & _LOW, ag)
                                au = _dot4(x0, wu_w & _LOW, au)
                                au = _dot4(x1, (wu_w >> 4) & _LOW, au)
                            for i in range_constexpr(2):
                                x0 = fx.Int32(v1[2 * i])
                                x1 = fx.Int32(v1[2 * i + 1])
                                wg_w = w_cur[2 + i]
                                wu_w = w_cur[6 + i]
                                ag = _dot4(x0, wg_w & _LOW, ag)
                                ag = _dot4(x1, (wg_w >> 4) & _LOW, ag)
                                au = _dot4(x0, wu_w & _LOW, au)
                                au = _dot4(x1, (wu_w >> 4) & _LOW, au)
                            acc_g_r[r] = ag
                            acc_u_r[r] = au
                        fx.rocdl.sched_barrier(0)
                    else:
                        # Commutative-K `v_wmma_i32_16x16x16_iu8`:
                        # half=0 multiplies K[0..31], half=1 multiplies K[32..63].
                        # Exact bit-for-bit INT32 dot product, HALF accumulator
                        # VGPRs vs hi/lo iu4, ZERO `_nibbles(x)` overhead!
                        for b in range_constexpr(BANDS):
                            ag_v = fx.Vector.from_elements(
                                [
                                    fx.Int32(acc_g_r[b * 8 + e])
                                    for e in range_constexpr(8)
                                ],
                                fx.Int32,
                            )
                            au_v = fx.Vector.from_elements(
                                [
                                    fx.Int32(acc_u_r[b * 8 + e])
                                    for e in range_constexpr(8)
                                ],
                                fx.Int32,
                            )
                            v0, v1 = xs_vecs[2 * b], xs_vecs[2 * b + 1]
                            for i in range_constexpr(4):
                                xv = v0 if const_expr(i < 2) else v1
                                x0 = fx.Int32(xv[(i % 2) * 2])
                                x1 = fx.Int32(xv[(i % 2) * 2 + 1])
                                wg_w = w_cur[i]
                                ag_v = _wmma_iu8(
                                    [x0, x1],
                                    [wg_w & _LOW, (wg_w >> 4) & _LOW],
                                    ag_v,
                                    True,
                                    False,
                                )
                                wu_w = w_cur[4 + i]
                                au_v = _wmma_iu8(
                                    [x0, x1],
                                    [wu_w & _LOW, (wu_w >> 4) & _LOW],
                                    au_v,
                                    True,
                                    False,
                                )
                            for e in range_constexpr(8):
                                acc_g_r[b * 8 + e] = fx.Int32(ag_v[e])
                                acc_u_r[b * 8 + e] = fx.Int32(au_v[e])
                            fx.rocdl.sched_barrier(0)

                # Dequantize using pre-issued fs / ss while fetch_w(g_nxt, 0)
                # stays in flight (`s_wait_loadcnt 2`, ZERO vmcnt(0) stalls!).
                for b in range_constexpr(BANDS):
                    s_f32 = [fx.Int32(word).to(fx.Float32) for word in ss_all[b]]
                    for i in range_constexpr(ROWS_LANE):
                        cg = (b * 2 + 0) * ROWS_LANE + i
                        cu = (b * 2 + 1) * ROWS_LANE + i
                        idx_r = b * ROWS_LANE + i
                        rg = fx.Int32(acc_g_r[idx_r])
                        ru = fx.Int32(acc_u_r[idx_r])
                        if const_expr(DOT):
                            dot_g = (rg + fx.Int32(rg.shuffle_xor(16, 32))).to(
                                fx.Float32
                            )
                            dot_u = (ru + fx.Int32(ru.shuffle_xor(16, 32))).to(
                                fx.Float32
                            )
                        else:
                            dot_g = rg.to(fx.Float32)
                            dot_u = ru.to(fx.Float32)
                        part[cg] = _fma(fg_s, _fma(fg_o, s_f32[i], dot_g), part[cg])
                        part[cu] = _fma(fu_s, _fma(fu_o, s_f32[i], dot_u), part[cu])
                    fx.rocdl.sched_barrier(0)

            if const_expr(waves_k > 1):
                st_lane = _lane_id()
                st_pos, st_half = st_lane % 16, st_lane // 16
                owner_st = (st_half == 0) if const_expr(DOT) else (st_lane >= 0)
                if const_expr(WAVE_SEGS == 1):
                    if (wk > 0) & owner_st:
                        seg_slot = _uniform(seg_abs - 1)
                        base_lds = seg_slot * K_LDS_SEG_STRIDE + wn * (rows * 32)
                        for b in range_constexpr(BANDS):
                            for i in range_constexpr(ROWS_LANE):
                                lr = (
                                    fx.Int32(i)
                                    if const_expr(DOT)
                                    else st_half * 8 + b * 16 + i
                                )
                                idx0 = base_lds + lr * 32 + st_pos
                                fx.ptr_store(
                                    fx.Float32(part[(b * 2 + 0) * ROWS_LANE + i]),
                                    k_ptr + idx0,
                                )
                                fx.ptr_store(
                                    fx.Float32(part[(b * 2 + 1) * ROWS_LANE + i]),
                                    k_ptr + (idx0 + 16),
                                )
                else:
                    if owner_st:
                        base_lds = seg_abs * K_LDS_SEG_STRIDE + wn * (rows * 32)
                        for b in range_constexpr(BANDS):
                            for i in range_constexpr(ROWS_LANE):
                                lr = (
                                    fx.Int32(i)
                                    if const_expr(DOT)
                                    else st_half * 8 + b * 16 + i
                                )
                                idx0 = base_lds + lr * 32 + st_pos
                                fx.ptr_store(
                                    fx.Float32(part[(b * 2 + 0) * ROWS_LANE + i]),
                                    k_ptr + idx0,
                                )
                                fx.ptr_store(
                                    fx.Float32(part[(b * 2 + 1) * ROWS_LANE + i]),
                                    k_ptr + (idx0 + 16),
                                )
            elif const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        if const_expr(waves_k > 1):  # noqa: SIM102
            if const_expr(not _strip_barrier):
                _barrier()

        ep_lane = _lane_id()
        ep_pos, ep_half = ep_lane % 16, ep_lane // 16
        col = out_tile16_safe * 16 + ep_pos
        owner_ep = (ep_half == 0) if const_expr(DOT) else (ep_lane >= 0)
        is_wk0 = (wk == 0) if const_expr(waves_k > 1) else True
        if (is_wk0 & owner_ep) if const_expr(waves_k > 1) else owner_ep:
            src_arr = total if const_expr(HAS_TOTAL) else part
            for b in range_constexpr(BANDS):
                for i in range_constexpr(ROWS_LANE):
                    lr = fx.Int32(i) if const_expr(DOT) else ep_half * 8 + b * 16 + i
                    row = row0 + lr
                    r_safe = clamp_m(row)
                    xs_r = fx.Float32(xs[r_safe])
                    if const_expr(waves_k > 1):
                        if const_expr(WAVE_SEGS == 1):
                            g_acc = fx.Float32(0.0) + fx.Float32(
                                part[(b * 2 + 0) * ROWS_LANE + i]
                            )
                            u_acc = fx.Float32(0.0) + fx.Float32(
                                part[(b * 2 + 1) * ROWS_LANE + i]
                            )
                            for s_i in range_constexpr(SEGS - 1):
                                idx0 = (
                                    s_i * K_LDS_SEG_STRIDE
                                    + wn * (rows * 32)
                                    + lr * 32
                                    + ep_pos
                                )
                                g_acc = g_acc + fx.Float32(k_lds[idx0])
                                u_acc = u_acc + fx.Float32(k_lds[idx0 + 16])
                        else:
                            g_acc = fx.Float32(0.0)
                            u_acc = fx.Float32(0.0)
                            for s_i in range_constexpr(SEGS):
                                idx0 = (
                                    s_i * K_LDS_SEG_STRIDE
                                    + wn * (rows * 32)
                                    + lr * 32
                                    + ep_pos
                                )
                                g_acc = g_acc + fx.Float32(k_lds[idx0])
                                u_acc = u_acc + fx.Float32(k_lds[idx0 + 16])
                    else:
                        g_acc = fx.Float32(src_arr[(b * 2 + 0) * ROWS_LANE + i])
                        u_acc = fx.Float32(src_arr[(b * 2 + 1) * ROWS_LANE + i])
                        if const_expr(not HAS_TOTAL):
                            g_acc = fx.Float32(0.0) + g_acc
                            u_acc = fx.Float32(0.0) + u_acc

                    h_raw, h_val = _swiglu_bf16(g_acc, u_acc, xs_r, single_round)
                    if (row < m) & tile_ok:
                        fx.ptr_store(
                            fx.BFloat16(h_raw),
                            hp + (fx.Int64(row) * fx.Int64(half_n) + fx.Int64(col)),
                        )
                    p = fx.Float32(llvm.intr_fabs(h_val.ir_value()))
                    p = tile_ok.select(p, fx.Float32(0.0))
                    for dist in (8, 4, 2, 1):
                        peer = fx.gpu.shuffle_xor(p, dist, 32)
                        p = fx.Float32(llvm.intr_maxnum(p.ir_value(), peer.ir_value()))
                    if const_expr(waves_n == 1):
                        if (ep_pos == 0) & (row < m):
                            fx.ptr_store(
                                p,
                                pp
                                + (
                                    fx.Int64(row) * fx.Int64(grid_n)
                                    + fx.Int64(fx.block_idx.x)
                                ),
                            )
                    else:
                        if ep_pos == 0:
                            fx.ptr_store(p, peak_ptr + (wn * rows + lr))

        if const_expr(waves_n > 1):
            if const_expr(not _strip_barrier):
                _barrier()
            if wave == 0:
                p_lane = _lane_id()
                for r_pass in range_constexpr(-(-rows // 32)):
                    lr = p_lane + r_pass * 32
                    if lr < rows:
                        p = fx.Float32(peak_lds[lr])
                        for w_i in range_constexpr(1, waves_n):
                            other = fx.Float32(peak_lds[w_i * rows + lr])
                            p = fx.Float32(
                                llvm.intr_maxnum(p.ir_value(), other.ir_value())
                            )
                        row = row0 + lr
                        if row < m:
                            fx.ptr_store(
                                p,
                                pp
                                + (
                                    fx.Int64(row) * fx.Int64(grid_n)
                                    + fx.Int64(fx.block_idx.x)
                                ),
                            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_r97_pipelined_swiglu(
            qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_n
        ).launch(grid=(grid_n, grid_m), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


def w4a8_pipelined_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: PipelinedSwiGLUConfig | None = None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of Deliverable 1 (`M=1..32`) -> `(h_out [M, N/2] BF16, tile_peaks)`."""
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    cfg = config or pick_pipelined_swiglu_config(m, n, k)
    g = k // GROUP
    segs = g // segment_groups(g)
    if segs % cfg.waves_k != 0:
        cfg = PipelinedSwiGLUConfig(cfg.rows, cfg.waves_n, 1, cfg.hint)
    half_tiles16 = half_n // 16
    grid_n = -(-half_tiles16 // cfg.waves_n)
    grid_m = -(-m // cfg.rows)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, peaks
    _build_pipelined_swiglu(
        k, cfg, single_round=bool(single_round), _strip_barrier=_strip_barrier
    )(
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        h_out.view(-1),
        peaks.view(-1),
        m,
        n,
        grid_n,
        grid_m,
        torch.cuda.current_stream(),
    )
    return h_out, peaks


def w4a8_pipelined_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    config: PipelinedSwiGLUConfig | None = None,
    peak_gather=None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Deliverable 1 (`PIPELINED_SWIGLU`, `1 <= M <= 32`) end-to-end."""
    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = w4a8_pipelined_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
    )
    return _finish_swiglu_quant(
        h_out, tile_peaks, parallel=parallel, large_m=False, peak_gather=peak_gather
    )


# ============================================================================
# Deliverable 2: `VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU` (`M >= 48`)
# ============================================================================


@dataclass(frozen=True)
class K3V2SwiGLUConfig:
    """Unpacked-LDS + A-direct paired-(gate,up) `iu8` WMMA SwiGLU tile."""

    bm: int
    bn_out: int
    waves_m: int
    waves_n: int
    k_stage: int = 64
    group_n: int = 4
    hint: int = 0


K3V2_SWIGLU_SWEEP_CONFIGS: tuple[tuple[str, K3V2SwiGLUConfig], ...] = (
    # Mid-M (M=48..128) TP1 & TP2 tiles (`k_stage=64` unpacked LDS = 0 inner unpack!)
    ("k3v2_sw_64x64_w2x4_ks64_gn2", K3V2SwiGLUConfig(64, 64, 2, 4, 64, 2, 0)),
    ("k3v2_sw_64x64_w2x4_ks64_gn4", K3V2SwiGLUConfig(64, 64, 2, 4, 64, 4, 0)),
    ("k3v2_sw_64x64_w4x2_ks64_gn2", K3V2SwiGLUConfig(64, 64, 4, 2, 64, 2, 0)),
    ("k3v2_sw_64x32_w2x2_ks64_gn2", K3V2SwiGLUConfig(64, 32, 2, 2, 64, 2, 0)),
    # TP2 M=65..256 high-CU-fill tiles (`128x32_out` = 312 WGs @ M=128, 8 KiB LDS!)
    ("k3v2_sw_128x32_w4x2_ks64_gn2", K3V2SwiGLUConfig(128, 32, 4, 2, 64, 2, 0)),
    ("k3v2_sw_128x32_w4x2_ks128_gn2", K3V2SwiGLUConfig(128, 32, 4, 2, 128, 2, 0)),
    # Large-M (M >= 65..2048+) prefill & c16/c32 tiles (128x128 total cols, 200+ T!)
    ("k3v2_sw_128x64_w4x4_ks64_gn1", K3V2SwiGLUConfig(128, 64, 4, 4, 64, 1, 0)),
    ("k3v2_sw_128x64_w4x4_ks64_gn2", K3V2SwiGLUConfig(128, 64, 4, 4, 64, 2, 0)),
    ("k3v2_sw_128x64_w4x4_ks64_gn4", K3V2SwiGLUConfig(128, 64, 4, 4, 64, 4, 0)),
    ("k3v2_sw_128x64_w4x4_ks64_gn8", K3V2SwiGLUConfig(128, 64, 4, 4, 64, 8, 0)),
    ("k3v2_sw_128x64_w4x4_ks128_gn4", K3V2SwiGLUConfig(128, 64, 4, 4, 128, 4, 0)),
    ("k3v2_sw_128x64_w8x2_ks64_gn4", K3V2SwiGLUConfig(128, 64, 8, 2, 64, 4, 0)),
    ("k3v2_sw_128x64_w8x2_ks128_gn4", K3V2SwiGLUConfig(128, 64, 8, 2, 128, 4, 0)),
)


def pick_k3v2_swiglu_config(rows: int, n: int, k: int) -> K3V2SwiGLUConfig:
    """Select an R9700 (64-CU) unpacked-LDS fused SwiGLU tile for `M >= 48`."""
    half_n = n // 2
    if (n, k) == (39936, 6656) and rows in (512, 1024):
        return K3V2SwiGLUConfig(128, 64, 8, 2, 128, 4, 0)
    if rows <= 64:
        if half_n // 64 >= 128:
            return K3V2SwiGLUConfig(64, 64, 2, 4, 64, 2, 0)
        return K3V2SwiGLUConfig(64, 32, 2, 2, 64, 2, 0)
    # TP2 M=65..256: `128x32_out` doubles CU fill (`312` WGs @ M=128, `624` WGs
    # @ M=256, 8 KiB LDS, B_PER_WAVE=1) matching cr97-g0-13's `128x64` winner!
    if rows <= 256 and half_n <= 9984:
        return K3V2SwiGLUConfig(128, 32, 4, 2, 64, 2, 0)
    # TP1 M >= 65 and TP2 M >= 512: `128x64_out` (`128x128` total cols), 16 KiB
    # double-buffered unpacked LDS (4 WGs/WGP!), B_PER_WAVE=1, 0 inner unpack!
    gn = 4 if rows >= 256 else 2
    return K3V2SwiGLUConfig(128, 64, 4, 4, 64, gn, 0)


@functools.cache
def _build_k3v2_swiglu(
    K: int,
    cfg: K3V2SwiGLUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
):
    """Build native FlyDSL unpacked-LDS paired-(gate,up) fused SwiGLU (`M>=48`).

    Combines `53a8034a14`'s 0-VALU-in-WMMA-loop unpacked LDS (`200+ TFLOPS` on
    R9700) with `ba3ddb5f57`'s `buffer_load_b128` commutative-K activation
    streaming + wave-uniform `s_buffer_load_b256` factors (0 factor LDS, FlyDSL
    0.5.5 wheel compatible) + 100% coalesced 256B `buffer_load_b64` weight loads
    (0 `v_permlanex16_b32`, unpacked ONCE in `wstore` via `ds_store_b128` ->
    single `ds_load_b128` per tile in the inner loop) + zero-bubble `b`-outside-`j`
    rolling `rx[0]`/`rx[1]` pipeline (0 K-loop `vmcnt(0)` stalls!).
    """
    bm, bn_out = cfg.bm, cfg.bn_out
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, group_n, hint = cfg.k_stage, cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bn_out % 32 == 0 and bm % (16 * waves_m) == 0
    BN_OUT_TILES = bn_out // 16
    assert BN_OUT_TILES % waves_n == 0
    TM = bm // (16 * waves_m)
    TN_PAIR = BN_OUT_TILES // waves_n
    TOTAL_TILES = 2 * BN_OUT_TILES

    assert k_stage in (64, 128)
    STAGES_PER_G = GROUP // k_stage  # 4 for ks64, 2 for ks128
    K_BLK32 = k_stage // 32  # 2 for ks64, 4 for ks128
    B_UNITS = K_BLK32 * TOTAL_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    B_HALF = B_PER_WAVE // 2

    # Unpacked UINT8 LDS layout: [K_BLK32, 2 (gate/up), BN_OUT_TILES, 32 lanes, 4 dw]
    # = 128 dwords (512 bytes) per (k32, tile) panel -> 1x ds_store_b128 in wstore
    # and 1x ds_load_b128 in WMMA loop (0 bank conflicts, 0 inner unpack VALU!).
    PANEL_DW = 128
    STAGE_DW = K_BLK32 * TOTAL_TILES * PANEL_DW
    PEAK_LDS_DW = bm * waves_n
    assert 2 * STAGE_DW >= PEAK_LDS_DW
    HOLD_DW = B_PER_WAVE * 2  # 2 dwords (8 bytes) per 16-col tile x K32 unit!
    CELLS = TM * TN_PAIR * 2 * 8
    HAS_TOTAL = SEGS > 1

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, 2 * STAGE_DW, 16]

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"glimmer_r97_k3v2_swiglu_k{K}_{bm}x{bn_out}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_h{hint}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_r97_k3v2_swiglu(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pp = fx.get_iter(peaks)
        lds_base = fx.SharedAllocator().allocate(Smem).peek().buf.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16

        pid = _uniform(fx.block_idx.x)
        if const_expr(group_n > 1):
            strip_size = _uniform(grid_m * group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * group_n)
            rem_n_blk = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n_blk < group_n).select(rem_n_blk, fx.Int32(group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)
        else:
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)

        half_n = _uniform(n // 2)
        half_tiles = _uniform(half_n // 16)
        row0 = _uniform(m_block * bm)
        tile0 = _uniform(n_block * BN_OUT_TILES)

        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)
        wtile0 = _uniform(wn * TN_PAIR)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_half_tile(t):
            return _uniform((t < half_tiles).select(t, fx.Int32(0)))

        # Direct coalesced activation (`qx`) offsets: ONLY TM VGPRs live in loop,
        # shared identically across BOTH gate and up columns!
        x_voffs = [
            clamp_m(row0 + (band0 + b) * 16 + pos) * K + half * 16
            for b in range_constexpr(TM)
        ]

        # Paired (gate, up) weight staging: 100% coalesced 256B `buffer_load_b64`
        # per 16-col tile x K32 block (0 `v_permlanex16_b32`, only 2 hold VGPRs!).
        w_unit_soffs = []
        w_lds_panel_soffs = []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave * B_PER_WAVE + c) if const_expr(B_PER_WAVE > 1) else wave
            u_k32 = _uniform(u // TOTAL_TILES)
            u_ltile = _uniform(u % TOTAL_TILES)
            u_is_up = _uniform(u_ltile // BN_OUT_TILES)
            u_t = _uniform(u_ltile % BN_OUT_TILES)
            tl_gate = clamp_half_tile(tile0 + u_t)
            tl_global = _uniform(tl_gate + u_is_up * half_tiles)
            # Strip = tl_global // 2, sub-tile = tl_global % 2 (256B offset).
            w_unit_soffs.append(
                _uniform(
                    (tl_global // 2) * (K * 16) + u_k32 * 512 + (tl_global % 2) * 256
                )
            )
            w_lds_panel_soffs.append(
                _uniform((u_k32 * TOTAL_TILES + u_ltile) * PANEL_DW)
            )

        w_rd_g_voff = wtile0 * PANEL_DW + lane * 4
        w_rd_u_voff = (BN_OUT_TILES + wtile0) * PANEL_DW + lane * 4

        hold = fx.make_rmem_tensor(HOLD_DW, fx.Int32)

        def wfetch_range(g_val, s_idx_val, c_lo: int, c_hi: int):
            fl = _lane_id()
            w_voff = (fl % 16) * 16 + (fl // 16) * 8
            stage_soff = _uniform(g_val * _CODE_BYTES + s_idx_val * (K_BLK32 * 512))
            for c in range_constexpr(c_lo, c_hi):
                v = _load(
                    wp,
                    w_voff,
                    width=2,
                    hint=hint,
                    soffset=_uniform(w_unit_soffs[c] + stage_soff),
                )
                hold[c * 2 + 0] = v[0]
                hold[c * 2 + 1] = v[1]

        def wfetch_all(g_val, s_idx_val):
            wfetch_range(g_val, s_idx_val, 0, B_PER_WAVE)

        def wstore(buf_off):
            ws_l4 = _lane_id() * 4
            for c in range_constexpr(B_PER_WAVE):
                w0 = fx.Int32(hold[c * 2 + 0])
                w1 = fx.Int32(hold[c * 2 + 1])
                unpacked = fx.Vector.from_elements(
                    [w0 & _LOW, (w0 >> 4) & _LOW, w1 & _LOW, (w1 >> 4) & _LOW],
                    fx.Int32,
                )
                fx.ptr_store(
                    unpacked,
                    lds_base + (buf_off + w_lds_panel_soffs[c] + ws_l4),
                )

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def _load_x_band(g_val, k32_byte_off: int, b: int):
            soff = _uniform(g_val * GROUP + k32_byte_off)
            return _load(xp, x_voffs[b], width=4, soffset=soff)

        def _load_sx_band(g_val, b: int):
            sx_pos = _lane_id() % 16
            sx_soff = _uniform(g_val * 4)
            return _load(
                sp,
                clamp_m(row0 + (band0 + b) * 16 + sx_pos) * (G * 4),
                width=1,
                soffset=sx_soff,
            )

        def _wmma_unpacked(bw4, xv, acc_in):
            # ZERO weight-unpack VALU in the WMMA loop!
            # t=0: half=0 multiplies K[0..7], half=1 multiplies K[16..23].
            # t=1: half=0 multiplies K[8..15], half=1 multiplies K[24..31].
            a_out = _wmma_iu8(
                [fx.Int32(bw4[0]), fx.Int32(bw4[1])],
                [fx.Int32(xv[0]), fx.Int32(xv[1])],
                acc_in,
                False,
                True,
            )
            a_out = _wmma_iu8(
                [fx.Int32(bw4[2]), fx.Int32(bw4[3])],
                [fx.Int32(xv[2]), fx.Int32(xv[3])],
                a_out,
                False,
                True,
            )
            return a_out

        def _dequant_group(g_val, acc, sx_raw, part):
            dq_half = _lane_id() // 16
            is_h0 = dq_half == 0
            sx_f = [fx.Int32(sx_raw[b]).to(fx.Float32) for b in range_constexpr(TM)]
            g_f_dw = _uniform(g_val * 16)
            for j in range_constexpr(TN_PAIR):
                tl_g = clamp_half_tile(tile0 + wtile0 + j)
                tl_u = _uniform(tl_g + half_tiles)
                for pair_k, tl in ((0, tl_g), (1, tl_u)):
                    f_dw = _uniform((tl // 2) * (G * 16) + g_f_dw + (tl % 2) * 8)
                    ws_s = _sload8(fp, f_dw)
                    off_s = _sload8(zp, f_dw)
                    ws_v = []
                    off_v = []
                    for e in range_constexpr(4):
                        ww = is_h0.select(fx.Int32(ws_s[e]), fx.Int32(ws_s[4 + e]))
                        ow = is_h0.select(fx.Int32(off_s[e]), fx.Int32(off_s[4 + e]))
                        w0, w1 = _unpack_f16_pair(ww)
                        o0, o1 = _unpack_f16_pair(ow)
                        ws_v.append(w0)
                        ws_v.append(w1)
                        off_v.append(o0)
                        off_v.append(o1)
                    for b in range_constexpr(TM):
                        c = (b * TN_PAIR + j) * 2 + pair_k
                        s_b = sx_f[b]
                        for i in range_constexpr(8):
                            dot = fx.Int32(acc[c][i]).to(fx.Float32)
                            val = _fma(off_v[i], s_b, dot)
                            part[c * 8 + i] = _fma(ws_v[i], val, part[c * 8 + i])
                    fx.rocdl.sched_barrier(0)

        def _pf_target(g_val, g_nxt, s_idx: int):
            if const_expr(s_idx + 2 < STAGES_PER_G):
                return g_val, fx.Int32(s_idx + 2)
            return g_nxt, fx.Int32((s_idx + 2) - STAGES_PER_G)

        def run_stage(g_val, g_nxt, s_idx: int, cur_off, nxt_off, acc, is_last: bool):
            k_base_bytes = s_idx * k_stage
            rx = [_load_x_band(g_val, k_base_bytes, b) for b in range_constexpr(TM)]
            fx.rocdl.sched_barrier(0)
            wstore(nxt_off)
            fx.rocdl.sched_barrier(0)
            sx_raw = [None] * TM
            g_pf, s_pf = _pf_target(g_val, g_nxt, s_idx)

            if const_expr(TM == 2 and TN_PAIR == 1):
                # Zero-bubble `b`-outside-`j` rolling `rx[0]`/`rx[1]` pipeline:
                # 1x ds_load_b128 for gate + 1x ds_load_b128 for up -> pure
                # WMMA pipe with ZERO inner unpack VALU and ZERO vmcnt(0)!
                for k32 in range_constexpr(K_BLK32):
                    p_off = cur_off + k32 * TOTAL_TILES * PANEL_DW
                    bw_g = fx.ptr_load(
                        lds_base + (p_off + w_rd_g_voff), result_type=v4i32
                    )
                    bw_u = fx.ptr_load(
                        lds_base + (p_off + w_rd_u_voff), result_type=v4i32
                    )
                    fx.rocdl.sched_barrier(0)

                    acc[0] = _wmma_unpacked(bw_g, rx[0], acc[0])
                    acc[1] = _wmma_unpacked(bw_u, rx[0], acc[1])
                    if const_expr(k32 + 1 < K_BLK32):
                        rx[0] = _load_x_band(g_val, k_base_bytes + (k32 + 1) * 32, 0)
                    else:
                        if const_expr(is_last):
                            sx_raw[0] = _load_sx_band(g_val, 0)
                        if const_expr(B_PER_WAVE == 1):
                            if const_expr(not is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, 0, B_HALF)
                    fx.rocdl.sched_barrier(0)

                    acc[2] = _wmma_unpacked(bw_g, rx[1], acc[2])
                    acc[3] = _wmma_unpacked(bw_u, rx[1], acc[3])
                    if const_expr(k32 + 1 < K_BLK32):
                        rx[1] = _load_x_band(g_val, k_base_bytes + (k32 + 1) * 32, 1)
                    else:
                        if const_expr(is_last):
                            sx_raw[1] = _load_sx_band(g_val, 1)
                        if const_expr(B_PER_WAVE == 1):
                            if const_expr(is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, B_HALF, B_PER_WAVE)
                    fx.rocdl.sched_barrier(0)
            else:
                for k32 in range_constexpr(K_BLK32):
                    p_off = cur_off + k32 * TOTAL_TILES * PANEL_DW
                    rx_nxt = None
                    for j in range_constexpr(TN_PAIR):
                        for pair_k, base_rd in ((0, w_rd_g_voff), (1, w_rd_u_voff)):
                            bw = fx.ptr_load(
                                lds_base + (p_off + base_rd + j * PANEL_DW),
                                result_type=v4i32,
                            )
                            if const_expr(j == 0 and pair_k == 0):
                                if const_expr(k32 + 1 < K_BLK32):
                                    rx_nxt = [
                                        _load_x_band(
                                            g_val, k_base_bytes + (k32 + 1) * 32, b
                                        )
                                        for b in range_constexpr(TM)
                                    ]
                                else:
                                    if const_expr(is_last):
                                        sx_raw = [
                                            _load_sx_band(g_val, b)
                                            for b in range_constexpr(TM)
                                        ]
                                    wfetch_all(g_pf, s_pf)
                            fx.rocdl.sched_barrier(0)
                            for b in range_constexpr(TM):
                                c = (b * TN_PAIR + j) * 2 + pair_k
                                acc[c] = _wmma_unpacked(bw, rx[b], acc[c])
                            fx.rocdl.sched_barrier(0)
                    if const_expr(k32 + 1 < K_BLK32):
                        rx = rx_nxt

            return acc, sx_raw

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        # Prologue: load stage 0 into LDS buf 0, barrier, then prefetch stage 1.
        wfetch_all(fx.Int32(0), fx.Int32(0))
        wstore(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        wfetch_all(fx.Int32(0), fx.Int32(1))

        for seg_i in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                acc = [zero_v8] * (TM * TN_PAIR * 2)

                for s_idx in range_constexpr(STAGES_PER_G):
                    cur_off = fx.Int32(0 if (s_idx % 2 == 0) else STAGE_DW)
                    nxt_off = fx.Int32(STAGE_DW if (s_idx % 2 == 0) else 0)
                    is_last = s_idx == STAGES_PER_G - 1
                    acc, sx_raw = run_stage(
                        g_val, g_nxt, s_idx, cur_off, nxt_off, acc, is_last
                    )
                    if const_expr(is_last):
                        _dequant_group(g_val, acc, sx_raw, part)
                    if const_expr(not _strip_barrier):
                        _barrier()

            if const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        # Epilogue: in-register BF16 SwiGLU + coalesced 16B (8 BF16) h_out store
        # + 1-shuffle wave peak + LDS-reused cross-waves_n tile peak emission!
        ep_lane = _lane_id()
        ep_pos, ep_half = ep_lane % 16, ep_lane // 16
        half_n_dw = fx.Int64(half_n // 2)
        src_arr = total if const_expr(HAS_TOTAL) else part

        for b in range_constexpr(TM):
            lr = (band0 + b) * 16 + ep_pos
            row = row0 + lr
            r_valid = row < m
            r_safe = clamp_m(row)
            scale = fx.Float32(xs[r_safe])
            row_off = fx.Int64(row) * half_n_dw
            row_peak = fx.Float32(0.0)

            for j in range_constexpr(TN_PAIR):
                col0 = (tile0 + wtile0 + j) * 16 + ep_half * 8
                c_valid = col0 < half_n
                cg = (b * TN_PAIR + j) * 2 + 0
                cu = (b * TN_PAIR + j) * 2 + 1
                words = []
                for e in range_constexpr(4):
                    g0 = fx.Float32(src_arr[cg * 8 + 2 * e])
                    u0 = fx.Float32(src_arr[cu * 8 + 2 * e])
                    g1 = fx.Float32(src_arr[cg * 8 + 2 * e + 1])
                    u1 = fx.Float32(src_arr[cu * 8 + 2 * e + 1])
                    if const_expr(not HAS_TOTAL):
                        g0 = fx.Float32(0.0) + g0
                        u0 = fx.Float32(0.0) + u0
                        g1 = fx.Float32(0.0) + g1
                        u1 = fx.Float32(0.0) + u1
                    h0_raw, h0_f32 = _swiglu_bf16(g0, u0, scale, single_round)
                    h1_raw, h1_f32 = _swiglu_bf16(g1, u1, scale, single_round)
                    words.append(_bf16_pair_raw(h0_raw, h1_raw))
                    a0 = fx.Float32(llvm.intr_fabs(h0_f32.ir_value()))
                    a1 = fx.Float32(llvm.intr_fabs(h1_f32.ir_value()))
                    ap = fx.Float32(llvm.intr_maxnum(a0.ir_value(), a1.ir_value()))
                    ap = c_valid.select(ap, fx.Float32(0.0))
                    row_peak = fx.Float32(
                        llvm.intr_maxnum(row_peak.ir_value(), ap.ir_value())
                    )
                if r_valid & c_valid:
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        hp + (row_off + fx.Int64(col0 // 2)),
                    )

            peer_p = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = fx.Float32(
                llvm.intr_maxnum(row_peak.ir_value(), peer_p.ir_value())
            )
            if const_expr(waves_n == 1):
                if (ep_half == 0) & r_valid:
                    fx.ptr_store(
                        row_peak,
                        pp + (fx.Int64(row) * fx.Int64(grid_n) + fx.Int64(n_block)),
                    )
            else:
                if ep_half == 0:
                    fx.ptr_store(
                        row_peak.bitcast(fx.Int32),
                        lds_base + (lr * waves_n + wn),
                    )

        if const_expr(waves_n > 1):
            if const_expr(not _strip_barrier):
                _barrier()
            if wn == 0:
                p_lane = _lane_id()
                p_pos, p_half = p_lane % 16, p_lane // 16
                if p_half == 0:
                    for b in range_constexpr(TM):
                        lr = (band0 + b) * 16 + p_pos
                        row = row0 + lr
                        if row < m:
                            p_acc = _bits_f32(
                                fx.ptr_load(
                                    lds_base + (lr * waves_n), result_type=fx.Int32
                                )
                            )
                            for w_i in range_constexpr(1, waves_n):
                                other = _bits_f32(
                                    fx.ptr_load(
                                        lds_base + (lr * waves_n + w_i),
                                        result_type=fx.Int32,
                                    )
                                )
                                p_acc = fx.Float32(
                                    llvm.intr_maxnum(p_acc.ir_value(), other.ir_value())
                                )
                            fx.ptr_store(
                                p_acc,
                                pp
                                + (
                                    fx.Int64(row) * fx.Int64(grid_n) + fx.Int64(n_block)
                                ),
                            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_r97_k3v2_swiglu(
            qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


def w4a8_k3v2_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: K3V2SwiGLUConfig | None = None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of Deliverable 2 (`M>=48`) -> `(h_out [M, N/2] BF16, tile_peaks)`."""
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    cfg = config or pick_k3v2_swiglu_config(m, n, k)
    grid_m = -(-m // cfg.bm)
    grid_n = -(-half_n // cfg.bn_out)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, peaks
    _build_k3v2_swiglu(
        k, cfg, single_round=bool(single_round), _strip_barrier=_strip_barrier
    )(
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1).view(torch.int32),
        off.view(-1).view(torch.int32),
        h_out.view(-1).view(torch.int32),
        peaks.view(-1),
        m,
        n,
        grid_m,
        grid_n,
        torch.cuda.current_stream(),
    )
    return h_out, peaks


def w4a8_k3v2_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    config: K3V2SwiGLUConfig | None = None,
    peak_gather=None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Deliverable 2 (`K3V2_FUSED_SWIGLU`, `M >= 48`) end-to-end."""
    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = w4a8_k3v2_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
    )
    return _finish_swiglu_quant(
        h_out, tile_peaks, parallel=parallel, large_m=True, peak_gather=peak_gather
    )


# ============================================================================
# Unified Dispatcher & Zero-Late-JIT Warmup
# ============================================================================


def w4a8_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    peak_gather=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified RDNA4 fused SwiGLU v2 entry point (Deliverables 1 & 2)."""
    from vllm import envs

    m = qx.shape[0]
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    if (
        1 <= m <= 32
        and envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
        and n % (2 * GROUP) == 0
    ):
        return w4a8_pipelined_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=single_round,
            parallel=parallel,
            peak_gather=peak_gather,
        )
    if (
        m >= 48
        and envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU
        and n % (2 * GROUP) == 0
    ):
        return w4a8_k3v2_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=single_round,
            parallel=parallel,
            peak_gather=peak_gather,
        )
    from . import int4_rdna4
    from .fuse_mlp import fused_silu_and_mul_int8_quant

    gate_up = int4_rdna4.w4a8(qx, xs, sx, qw, ws, off)
    return tuple(
        fused_silu_and_mul_int8_quant(
            gate_up, "flydsl", parallel=parallel, single_round=single_round
        )
    )


def warm_up_swiglu_v2(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    pipelined: bool | None = None,
    k3v2: bool | None = None,
    warm_single_round: bool = True,
) -> None:
    """Precompile EVERY reachable D1/D2 SwiGLU + quant schedule for 0 late JIT.

    Always warms BOTH `parallel=False` (local row peak, 0 all_gathers) AND
    `parallel=True` (`reduce_row_peaks` + `peak_act_quant(peak_tiles=2)`), plus
    both `single_round=False` and `single_round=True` when requested.
    """
    from vllm import envs

    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    use_d1 = (
        envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
        if pipelined is None
        else pipelined
    )
    use_d2 = envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU if k3v2 is None else k3v2
    if not (use_d1 or use_d2):
        return

    sr_modes = (False, True) if warm_single_round else (False,)
    half_n = n // 2
    dev = qw.device

    if use_d1:
        d1_cfgs = sorted(
            {pick_pipelined_swiglu_config(r, n, k) for r in (1, 2, 16, 32)},
            key=lambda c: (c.rows, c.waves_n, c.waves_k, c.hint),
        )
        seen_t: set[int] = set()
        for cfg in d1_cfgs:
            x = torch.zeros((cfg.rows, k), dtype=torch.bfloat16, device=dev)
            qx, xs, sx = int4_rdna4.act_quant(x)
            for sr in sr_modes:
                h_out, tile_peaks = w4a8_pipelined_swiglu_peaks(
                    qx, xs, sx, qw, ws, off, single_round=sr, config=cfg
                )
            t_val = tile_peaks.shape[1]
            if t_val not in seen_t:
                seen_t.add(t_val)
                peak_act_quant(h_out, tile_peaks, large_m=False)
                reduce_row_peaks(tile_peaks)
        dummy_h = torch.zeros((1, half_n), dtype=torch.bfloat16, device=dev)
        dummy_p2 = torch.zeros((1, 2), dtype=torch.float32, device=dev)
        peak_act_quant(dummy_h, dummy_p2, large_m=False)

    if use_d2:
        d2_cfgs = sorted(
            {pick_k3v2_swiglu_config(r, n, k) for r in (48, 64, 65, 128, 256, 512)},
            key=lambda c: (c.bm, c.bn_out, c.waves_m, c.waves_n, c.k_stage, c.group_n),
        )
        x48 = torch.zeros((48, k), dtype=torch.bfloat16, device=dev)
        qx48, xs48, sx48 = int4_rdna4.act_quant(x48)
        seen_t2: set[int] = set()
        for cfg in d2_cfgs:
            for sr in sr_modes:
                h_out, tile_peaks = w4a8_k3v2_swiglu_peaks(
                    qx48, xs48, sx48, qw, ws, off, single_round=sr, config=cfg
                )
            t_val = tile_peaks.shape[1]
            if t_val not in seen_t2:
                seen_t2.add(t_val)
                row_p = reduce_row_peaks(tile_peaks)
                peak_act_quant(h_out, row_p, large_m=True)
        dummy_h = torch.zeros((48, half_n), dtype=torch.bfloat16, device=dev)
        dummy_p2 = torch.zeros((48, 2), dtype=torch.float32, device=dev)
        peak_act_quant(dummy_h, dummy_p2, large_m=True)
