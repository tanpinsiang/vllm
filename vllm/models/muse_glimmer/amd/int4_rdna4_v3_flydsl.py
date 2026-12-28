# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-TOPS Native FlyDSL W4A8 v3 Kernels for RDNA 4 (`gfx1201` / R9700).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA4_W4A8_V3=1` (default OFF).
100% native FlyDSL (zero HIP C++, zero Triton, zero weight repacking),
100% FlyDSL 0.5.5 compatible (all scalar loads strictly <= 4 dwords / 128-bit;
zero `s_load_b256`), preserving the exact `fractional_q4` integer contract
(`GROUP=256`, untouched `int4_rdna4.pack()` layout, exact segmented FP32
reduction order -> `diff_elems == 0` vs `int4_rdna4.w4a8()` and strict row
invariance across all `M = 1..2048`).

Addresses every forensic root cause of the K3 (`196 TOPS`) ceiling and the
`ba3ddb5f57` (`K3 v2 + M16`) TP1 regressions:

1. **`V3-AB-IU4` (`family="ab_iu4"`):**
   - Double-buffered A+B LDS using A/B-swapped `v_wmma_i32_16x16x32_iu4`
     (`373 TOPS` effective W4A8 hardware ceiling on R9700 vs `353 TOPS` `iu8`).
   - Zero weight unpacking and zero `v_permlanex16_b32`: coalesced 512-byte
     `buffer_load_b128` -> bank-conflict-free `ds_store_2addr_b64` -> single
     `ds_load_2addr_b64` reading both `TN=2` weight tiles per K=32 step.
   - Interleaved `[hi, lo]` activation LDS (`1x ds_store_b128` -> `1x ds_load_b128`)
     so each weight tile is read from LDS only ONCE per K=32 step (2x less B LDS
     traffic than `_build_staged`).
   - Double-buffered LDS->VGPR registers (`0` inner-loop `s_wait_dscnt 0x0` stalls),
     alternating `[fetch_b, fetch_a]` FIFO invariant (`0` K-loop `s_wait_loadcnt 0x0`),
     precomputed `sx` offsets (`1` VGPR), and wave-uniform 128-bit `s_buffer_load`
     factors (`count=4`, FlyDSL 0.5.5 native, `0` factor LDS).
   - `<= 96` VGPRs (`16` waves/SIMD max occupancy!) with `16-32 KiB` LDS and
     only `2` barriers per `K=256` group (`k_stage=128`).

2. **`V3-AD-IU8` (`family="ad_iu8"`):**
   - Evolved A-direct `v_wmma_i32_16x16x16_iu8` (`128x128 w8x2`, `128x64 w8x1`,
     `64x128 w4x2`, `64x64 w4x1`): 100% coalesced 512B `buffer_load_b128` for
     both `qw` and `qx`, unpacked ONCE on `wstore` with zero `v_permlanex16_b32`
     (no inner-loop weight unpack), double-buffered `ds_load_2addr_b64`,
     precomputed `sx` offsets, 128-bit `s_buffer_load` factors, `<= 120` VGPRs
     (`12` w/SIMD), `0` K-loop `s_wait_loadcnt 0x0`.

3. **`V3-AB-IU8` (`family="ab_iu8"`):**
   - Double-buffered A+B LDS `v_wmma_i32_16x16x16_iu8` (`TM=2, TN=2`), zero
     activation nibble splitting, zero `v_permlanex16_b32`, only `6` VMEM loads
     per 64 WMMAs, `<= 120` VGPRs (`12` w/SIMD), `0` K-loop `s_wait_loadcnt 0x0`.

4. **`V3-STREAM` (`family="stream"`, `M = 1..32`):**
   - `M=1..2`: `v_dot4_i32_iu8` rolling weight prefetch with `sx`/`ws`/`off`
     issued BEFORE `fetch_w(next)` -> `0` K-loop `s_wait_loadcnt 0x0` (fixes
     `ba3ddb5f57`'s group-boundary full VMEM drain!).
   - `M=3..32`: A/B-swapped `v_wmma_i32_16x16x16_iu8` streaming over full
     512-byte coalesced strips (`tiles in {2, 4}` -> `BN in {32, 64}`),
     `1-2` `sx` loads (8x fewer than `ba3ddb5f57`), 128-bit `s_buffer_load`
     factors on scalar `kmcnt` (`0` `loadcnt` drain), coalesced 16-byte BF16
     epilogue stores, `<= 96` VGPRs (`16` w/SIMD).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)
_PLX_SEL0 = 0x76543210
_PLX_SEL1 = 0xFEDCBA98 - (1 << 32)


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


def _permlanex16(val):
    i32 = ir.IntegerType.get_signless(32)
    v = _i32(val)
    return fx.Int32(
        fx.rocdl.permlanex16(i32, v, v, _i32(_PLX_SEL0), _i32(_PLX_SEL1), False, False)
    )


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(hint)]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _sload4(ptr, offset):
    """Wave-uniform 16-byte `s_buffer_load_b128` (4 dwords = 8 FP16s).

    Strictly <= 4 dwords so FlyDSL 0.5.5 compiles natively without any compat patch.
    """
    return fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)


def _load_f16(ptr, offset, soffset=0):
    """One FP16 value as FP32."""
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    half = llvm.call_intrinsic(
        ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
    )
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, half))


def _load_f16_raw(ptr, offset, soffset=0):
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    return fx.Float16(
        llvm.call_intrinsic(
            ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
        )
    )


def _f16_to_f32(val):
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, val.ir_value()))


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _unpack_f16_pair(word):
    """Unpack 2 packed FP16 values in an i32 into `(lo_f32, hi_f32)`."""
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _bf16_pair(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v0).to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v1).to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _wmma_iu8(a, b, acc, sign_a: bool, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v, b_v = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x16_iu8_(
        v8, a_v, b_v, acc.ir_value(), sign_a=sign_a, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _wmma_iu4(a, b, acc, sign_a: bool, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v, b_v = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=sign_a, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _dot4(a, b, acc):
    args = [_flag(True), _i32(a), _flag(False), _i32(b), _i32(acc), _flag(False)]
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.amdgcn.sudot4", args, [], []))


def _nibbles(words):
    """16 INT8 values (4 i32) -> high (signed nibble) and low
    (unsigned nibble) planes.
    """
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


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
# Shared Exact Segment-Slot Split-K Reduction Kernel
# ============================================================================


@functools.cache
def _build_reduce_segs(segs: int):
    """Reduce `[SEGS, M, N]` FP32 segment partials in exact ascending order.

    Preserves exact `bf16(xs[row] * (0.0 + part_0 + part_1 + ...))` rounding
    (`diff_elems == 0`) with coalesced `buffer_load_b128` + `global_store_b128`.
    """
    THREADS = 256

    @flyc.kernel(
        name=f"glimmer_v3_reduce_segs_s{segs}",
        known_block_size=[THREADS, 1, 1],
    )
    def glimmer_v3_reduce_segs(
        parts: fx.Tensor,
        xs: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        pp = fx.get_iter(fx.rocdl.make_buffer_tensor(parts))
        op = fx.get_iter(out)
        idx = fx.block_idx.x * THREADS + fx.thread_idx.x
        chunks_per_row = n // 8
        total_chunks = m * chunks_per_row
        if idx < total_chunks:
            row = idx // chunks_per_row
            col_chunk = idx % chunks_per_row
            elem_base = row * n + col_chunk * 8
            seg_stride_bytes = m * n * 4
            byte_off = elem_base * 4

            acc = [fx.Float32(0.0)] * 8
            for s in range_constexpr(segs):
                s_off = s * seg_stride_bytes
                v0 = _load(pp, byte_off, width=4, soffset=s_off)
                v1 = _load(pp, byte_off + 16, width=4, soffset=s_off)
                for e in range_constexpr(4):
                    acc[e] = acc[e] + fx.Int32(v0[e]).bitcast(fx.Float32)
                    acc[4 + e] = acc[4 + e] + fx.Int32(v1[e]).bitcast(fx.Float32)

            scale = fx.Float32(xs[row])
            words = [
                _bf16_pair(acc[2 * e] * scale, acc[2 * e + 1] * scale)
                for e in range_constexpr(4)
            ]
            out_off = fx.Int64(row) * fx.Int64(n // 2) + fx.Int64(col_chunk * 4)
            fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), op + out_off)

    @flyc.jit
    def launch(
        parts: fx.Tensor,
        xs: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v3_reduce_segs(parts, xs, out, m, n).launch(
            grid=(grid_x,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Unified V3 Configuration
# ============================================================================


@dataclass(frozen=True)
class V3Config:
    """Unified tile/schedule descriptor across all four native FlyDSL v3 families."""

    family: str  # "ab_iu4" | "ad_iu8" | "ab_iu8" | "stream"
    bm: int
    bn: int
    waves_m: int = 1
    waves_n: int = 1
    k_stage: int = 128
    waves_k: int = 1
    split_k: int = 1
    group_n: int = 8
    hint: int = 0


def _swizzle_pid(pid, grid_m, grid_n, group_n: int):
    if const_expr(group_n > 1):
        strip_size = _uniform(grid_m * group_n)
        strip = _uniform(pid // strip_size)
        first_n = _uniform(strip * group_n)
        rem_n_blk = _uniform(grid_n - first_n)
        gsz_n = _uniform((rem_n_blk < group_n).select(rem_n_blk, fx.Int32(group_n)))
        in_strip = _uniform(pid % strip_size)
        m_block = _uniform(in_strip // gsz_n)
        n_block = _uniform(first_n + in_strip % gsz_n)
        return m_block, n_block
    return _uniform(pid % grid_m), _uniform(pid // grid_m)


def _split_k_bounds(split_k: int, SEGS: int, G: int, SEG: int):
    BASE_SEGS = SEGS // split_k
    REM_SEGS = SEGS % split_k
    if const_expr(split_k > 1):
        sk = _uniform(fx.block_idx.y)
        seg_extra_before = _uniform((sk < REM_SEGS).select(sk, fx.Int32(REM_SEGS)))
        seg_start = _uniform(sk * BASE_SEGS + seg_extra_before)
        seg_count = _uniform(
            (sk < REM_SEGS).select(fx.Int32(BASE_SEGS + 1), fx.Int32(BASE_SEGS))
        )
        g_start = _uniform(seg_start * SEG)
        g_end = _uniform((seg_start + seg_count) * SEG)
        return seg_start, seg_count, g_start, g_end
    return fx.Int32(0), fx.Int32(SEGS), fx.Int32(0), fx.Int32(G)


def _load_tile_factors_b128(fp, zp, tile_safe, G: int, g_f_dw):
    """Load 16 FP16 `ws` and 16 FP16 `off` using strictly 128-bit `s_buffer_load`."""
    f_dw = _uniform((tile_safe // 2) * (G * 16) + g_f_dw + (tile_safe % 2) * 8)
    ws_lo = _sload4(fp, f_dw)
    ws_hi = _sload4(fp, f_dw + 4)
    off_lo = _sload4(zp, f_dw)
    off_hi = _sload4(zp, f_dw + 4)
    return ws_lo, ws_hi, off_lo, off_hi


def _select_unpack_tile_factors(ws_lo, ws_hi, off_lo, off_hi, is_h0):
    ws_v, off_v = [], []
    for e in range_constexpr(4):
        ww = is_h0.select(fx.Int32(ws_lo[e]), fx.Int32(ws_hi[e]))
        ow = is_h0.select(fx.Int32(off_lo[e]), fx.Int32(off_hi[e]))
        w0, w1 = _unpack_f16_pair(ww)
        o0, o1 = _unpack_f16_pair(ow)
        ws_v.append(w0)
        ws_v.append(w1)
        off_v.append(o0)
        off_v.append(o1)
    return ws_v, off_v


def _if_then(cond, fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([])


def _epilogue_store(
    op,
    xs,
    part,
    total,
    row0,
    band0,
    tile0,
    wtile0,
    m,
    n,
    TM: int,
    TN: int,
    HAS_TOTAL: bool,
    split_k: int,
    seg_abs=None,
    write_segment_only: bool = False,
):
    ep_lane = _lane_id()
    ep_pos, ep_half = ep_lane % 16, ep_lane // 16
    if const_expr(write_segment_only):
        seg_base = fx.Int64(seg_abs) * fx.Int64(m) * fx.Int64(n)
        n_i64 = fx.Int64(n)
        for b in range_constexpr(TM):
            row = row0 + (band0 + b) * 16 + ep_pos

            def _do_seg_row(row=row, b=b):
                row_off = seg_base + fx.Int64(row) * n_i64
                for j in range_constexpr(TN):
                    col0 = (tile0 + wtile0 + j) * 16 + ep_half * 8

                    def _do_seg_col(col0=col0, j=j):
                        c = b * TN + j
                        v0 = fx.Vector.from_elements(
                            [fx.Float32(part[c * 8 + e]) for e in range_constexpr(4)],
                            fx.Float32,
                        )
                        v1 = fx.Vector.from_elements(
                            [
                                fx.Float32(part[c * 8 + 4 + e])
                                for e in range_constexpr(4)
                            ],
                            fx.Float32,
                        )
                        fx.ptr_store(v0, op + (row_off + fx.Int64(col0)))
                        fx.ptr_store(v1, op + (row_off + fx.Int64(col0 + 4)))

                    _if_then(col0 < n, _do_seg_col)

            _if_then(row < m, _do_seg_row)
        return

    n_half = fx.Int64(n // 2)
    src_arr = total if const_expr(HAS_TOTAL) else part
    for b in range_constexpr(TM):
        row = row0 + (band0 + b) * 16 + ep_pos

        def _do_bf16_row(row=row, b=b):
            scale = fx.Float32(xs[row])
            row_off = fx.Int64(row) * n_half
            for j in range_constexpr(TN):
                col0 = (tile0 + wtile0 + j) * 16 + ep_half * 8

                def _do_bf16_col(col0=col0, j=j):
                    c = b * TN + j
                    words = []
                    for e in range_constexpr(4):
                        v0 = fx.Float32(src_arr[c * 8 + 2 * e])
                        v1 = fx.Float32(src_arr[c * 8 + 2 * e + 1])
                        if const_expr(not HAS_TOTAL):
                            v0 = fx.Float32(0.0) + v0
                            v1 = fx.Float32(0.0) + v1
                        words.append(_bf16_pair(v0 * scale, v1 * scale))
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (row_off + fx.Int64(col0 // 2)),
                    )

                _if_then(col0 < n, _do_bf16_col)

        _if_then(row < m, _do_bf16_row)


# ============================================================================
# Family 1: `V3-AB-IU4` — Double-Buffered A+B LDS, A/B-Swapped `iu4` WMMA
# ============================================================================


@functools.cache
def _build_v3_ab_iu4(K: int, cfg: V3Config, _strip_barrier: bool = False):
    """High-occupancy A+B double-buffered LDS `v_wmma_i32_16x16x32_iu4` kernel.

    Key properties:
    - `<= 96` VGPRs (`16` w/SIMD max occupancy!) on all `TM*TN=2` tiles.
    - `0` weight unpacking, `0` `permlanex16`, `0` factor LDS, `0` `s_load_b256`.
    - `0` K-loop `s_wait_loadcnt 0x0` via alternating `[fetch_b, fetch_a]` FIFO
    invariant.
    - `0` inner WMMA `s_wait_dscnt 0x0` via double-buffered LDS->VGPR registers.
    - Only `2` barriers per `K=256` group (`k_stage=128`).
    """
    assert cfg.family == "ab_iu4"
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, split_k = cfg.k_stage, cfg.split_k
    group_n, hint = cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert 1 <= split_k <= SEGS
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bm % (16 * waves_m) == 0 and bn % 32 == 0
    BM_TILES = bm // 16
    BN_STRIPS = bn // 32
    BN_TILES = bn // 16
    assert BN_TILES % waves_n == 0
    TM = BM_TILES // waves_m
    TN = BN_TILES // waves_n
    assert k_stage in (64, 128)
    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    A_UNITS = K_BLK32 * BM_TILES
    B_UNITS = K_BLK32 * BN_STRIPS
    assert (A_UNITS % WAVES == 0) or (WAVES == 2 * A_UNITS)
    assert (B_UNITS % WAVES == 0) or (WAVES == 2 * B_UNITS)
    A_HALF = WAVES == 2 * A_UNITS
    B_HALF = WAVES == 2 * B_UNITS
    A_PER_WAVE = 1 if A_HALF else A_UNITS // WAVES
    B_PER_WAVE = 1 if B_HALF else B_UNITS // WAVES

    # Interleaved A LDS: [K_BLK32, BM_TILES, 32 lanes, 4 dw (hi0, hi1, lo0, lo1)]
    # Packed B LDS:      [K_BLK32, BN_TILES, 32 lanes, 2 dw]
    A_STAGE_DW = A_UNITS * 128
    B_STAGE_DW = K_BLK32 * BN_TILES * 64
    STAGE_DW = A_STAGE_DW + B_STAGE_DW
    CELLS = TM * TN * 8
    HAS_TOTAL = (split_k == 1) and (SEGS > 1)

    kname = (
        f"glimmer_v3_ab_iu4_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_sk{split_k}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v3_ab_iu4(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        lds_base, _ = _lds(fx.SharedAllocator(), 2 * STAGE_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        seg_start, seg_count, g_start, g_end = _split_k_bounds(split_k, SEGS, G, SEG)

        row0 = _uniform(m_block * bm)
        strip0 = _uniform(n_block * BN_STRIPS)
        tile0 = _uniform(n_block * BN_TILES)
        n_strips = _uniform(n // 32)
        n_tiles = _uniform(n // 16)
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)
        wtile0 = _uniform(wn * TN)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_strip(s):
            return _uniform((s < n_strips).select(s, fx.Int32(0)))

        def clamp_tile(t):
            return _uniform((t < n_tiles).select(t, fx.Int32(0)))

        # Precompute A load voffs (ONLY A_PER_WAVE VGPRs), B strip soffs (SGPRs!),
        # and sx voffs (ONLY TM VGPRs -> 0 loop address VALUs!).
        a_voffs = []
        a_lds_soffs = []
        if const_expr(A_HALF):
            # WAVES == 2 * A_UNITS (e.g. 64x128 ks64, 32x128 ks64):
            # half_a = wave & 1 owns 8 rows (pos_half*8 + (lane&7)), kh=(lane>>3)&1,
            # wp=lane>>4
            u_a = _uniform(wave >> 1)
            pos_half = _uniform(wave & 1)
            u_k32 = _uniform(u_a // BM_TILES)
            u_m = _uniform(u_a % BM_TILES)
            r_local = lane & 7
            kh = (lane >> 3) & 1
            wp_a = lane >> 4
            r = clamp_m(row0 + u_m * 16 + pos_half * 8 + r_local)
            a_voffs.append(r * K + u_k32 * 32 + kh * 16 + wp_a * 8)
            a_lds_soffs.append(_uniform(u_a * 128))
        else:
            for c in range_constexpr(A_PER_WAVE):
                u = (
                    _uniform(wave * A_PER_WAVE + c)
                    if const_expr(A_PER_WAVE > 1)
                    else wave
                )
                u_k32 = _uniform(u // BM_TILES)
                u_m = _uniform(u % BM_TILES)
                r = clamp_m(row0 + u_m * 16 + pos)
                a_voffs.append(r * K + u_k32 * 32 + half * 16)
                a_lds_soffs.append(_uniform(u * 128))

        b_unit_soffs = []
        b_lds_soffs = []
        if const_expr(B_HALF):
            # WAVES == 2 * B_UNITS (e.g. 64x128 ks64, 64x64 ks64):
            # half_strip = wave & 1 owns one full 16-output tile (256B contiguous b64!)
            u_b = _uniform(wave >> 1)
            half_strip = _uniform(wave & 1)
            u_k32 = _uniform(u_b // BN_STRIPS)
            u_strip = _uniform(u_b % BN_STRIPS)
            st_safe = clamp_strip(strip0 + u_strip)
            b_unit_soffs.append(
                _uniform(st_safe * (K * 16) + u_k32 * 512 + half_strip * 256)
            )
            b_lds_soffs.append(
                _uniform(
                    A_STAGE_DW + ((u_strip * 2 + half_strip) * K_BLK32 + u_k32) * 64
                )
            )
        else:
            for c in range_constexpr(B_PER_WAVE):
                u = (
                    _uniform(wave * B_PER_WAVE + c)
                    if const_expr(B_PER_WAVE > 1)
                    else wave
                )
                u_k32 = _uniform(u // BN_STRIPS)
                u_strip = _uniform(u % BN_STRIPS)
                st_safe = clamp_strip(strip0 + u_strip)
                b_unit_soffs.append(_uniform(st_safe * (K * 16) + u_k32 * 512))
                # B layout: [BN_TILES, K_BLK32, 32 lanes, 2 dw] so ALL k32 + TN=2
                # fit inside 8-bit ds_load_2addr_b64 offsets from ONE base VGPR!
                b_lds_soffs.append(
                    _uniform(A_STAGE_DW + (u_strip * 2 * K_BLK32 + u_k32) * 64)
                )

        sx_voffs = [
            clamp_m(row0 + (band0 + b) * 16 + pos) * (G * 4)
            for b in range_constexpr(TM)
        ]
        tile_safes = [clamp_tile(tile0 + wtile0 + j) for j in range_constexpr(TN)]

        a_rd_base = band0 * 128 + lane * 4
        b_rd_base = A_STAGE_DW + wtile0 * (K_BLK32 * 64) + lane * 2

        hold_a = fx.make_rmem_tensor(2 if A_HALF else A_PER_WAVE * 4, fx.Int32)
        hold_b = fx.make_rmem_tensor(2 if B_HALF else B_PER_WAVE * 4, fx.Int32)

        def fetch_b(g_val, s_idx_val):
            stage_soff = _uniform(g_val * _CODE_BYTES + s_idx_val * (K_BLK32 * 512))
            if const_expr(B_HALF):
                w_voff = _lane_id() << 3
                v = _load(
                    wp,
                    w_voff,
                    width=2,
                    hint=hint,
                    soffset=_uniform(b_unit_soffs[0] + stage_soff),
                )
                hold_b[0] = v[0]
                hold_b[1] = v[1]
            else:
                w_voff = _lane_id() << 4
                for c in range_constexpr(B_PER_WAVE):
                    v = _load(
                        wp,
                        w_voff,
                        width=4,
                        hint=hint,
                        soffset=_uniform(b_unit_soffs[c] + stage_soff),
                    )
                    for i in range_constexpr(4):
                        hold_b[c * 4 + i] = v[i]

        def fetch_a(g_val, s_idx_val):
            stage_soff = _uniform(g_val * GROUP + s_idx_val * k_stage)
            if const_expr(A_HALF):
                v = _load(xp, a_voffs[0], width=2, soffset=stage_soff)
                hold_a[0] = v[0]
                hold_a[1] = v[1]
            else:
                for c in range_constexpr(A_PER_WAVE):
                    v = _load(xp, a_voffs[c], width=4, soffset=stage_soff)
                    for i in range_constexpr(4):
                        hold_a[c * 4 + i] = v[i]

        def store_b(buf_off):
            bl = _lane_id()
            if const_expr(B_HALF):
                b_lane_dw = ((bl & 1) << 5) + ((bl >> 1) << 1)
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold_b[0]), fx.Int32(hold_b[1])], fx.Int32
                    ),
                    lds_base + (buf_off + b_lds_soffs[0] + b_lane_dw),
                )
            else:
                # Bitwise lane decode (0 signed div/mod!): tile=bl>>4, pos=bl&15
                b_lane_dw = (bl >> 4) * (K_BLK32 * 64) + ((bl & 15) << 1)
                for c in range_constexpr(B_PER_WAVE):
                    base_p = buf_off + b_lds_soffs[c] + b_lane_dw
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold_b[c * 4 + 0]), fx.Int32(hold_b[c * 4 + 1])],
                            fx.Int32,
                        ),
                        lds_base + base_p,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold_b[c * 4 + 2]), fx.Int32(hold_b[c * 4 + 3])],
                            fx.Int32,
                        ),
                        lds_base + (base_p + 32),
                    )

        def store_a(buf_off):
            al = _lane_id()
            if const_expr(A_HALF):
                d0 = fx.Int32(hold_a[0])
                d1 = fx.Int32(hold_a[1])
                hi_w = ((d0 >> 4) & _LOW) | (d1 & _HIGH)
                lo_w = (d0 & _LOW) | ((d1 << 4) & _HIGH)
                t_lane = (((al >> 3) & 1) << 4) + (_uniform(wave & 1) << 3) + (al & 7)
                wp_a = al >> 4
                base_a = buf_off + a_lds_soffs[0] + (t_lane << 2) + wp_a
                fx.ptr_store(hi_w, lds_base + base_a)
                fx.ptr_store(lo_w, lds_base + (base_a + 2))
            else:
                al4 = al << 2
                for c in range_constexpr(A_PER_WAVE):
                    words = [fx.Int32(hold_a[c * 4 + i]) for i in range_constexpr(4)]
                    hi, lo = _nibbles(words)
                    fx.ptr_store(
                        fx.Vector.from_elements(hi + lo, fx.Int32),
                        lds_base + (buf_off + a_lds_soffs[c] + al4),
                    )

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def load_ab_k32(cur_off, k32: int):
            a_k = [
                fx.ptr_load(
                    lds_base + (cur_off + k32 * BM_TILES * 128 + a_rd_base + b * 128),
                    result_type=v4i32,
                )
                for b in range_constexpr(TM)
            ]
            b_k = [
                fx.ptr_load(
                    lds_base + (cur_off + b_rd_base + j * (K_BLK32 * 64) + k32 * 64),
                    result_type=v2i32,
                )
                for j in range_constexpr(TN)
            ]
            return a_k, b_k

        def mma_k32(a_k, b_k, acc_hi, acc_lo):
            for b in range_constexpr(TM):
                av = a_k[b]
                a_hi = [fx.Int32(av[0]), fx.Int32(av[1])]
                a_lo = [fx.Int32(av[2]), fx.Int32(av[3])]
                for j in range_constexpr(TN):
                    c = b * TN + j
                    bv = b_k[j]
                    b2 = [fx.Int32(bv[0]), fx.Int32(bv[1])]
                    acc_hi[c] = _wmma_iu4(b2, a_hi, acc_hi[c], False, True)
                    acc_lo[c] = _wmma_iu4(b2, a_lo, acc_lo[c], False, False)
            return acc_hi, acc_lo

        def next_stage_coords(g_val, g_nxt, s_idx: int):
            if const_expr(s_idx + 2 < STAGES_PER_G):
                return g_val, fx.Int32(s_idx + 2)
            elif const_expr(s_idx + 2 == STAGES_PER_G):
                return g_nxt, fx.Int32(0)
            else:
                return g_nxt, fx.Int32(1)

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        # Prologue: load stage (g_start, 0) -> buf 0, barrier, then prefetch
        # stage 1 in strict [fetch_b, fetch_a] FIFO order!
        fetch_b(g_start, fx.Int32(0))
        fetch_a(g_start, fx.Int32(0))
        store_b(fx.Int32(0))
        store_a(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        fetch_b(g_start, fx.Int32(1))
        fx.rocdl.sched_barrier(0)
        fetch_a(g_start, fx.Int32(1))
        fx.rocdl.sched_barrier(0)

        for seg_i in range(seg_count):
            seg_abs = _uniform(seg_start + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc_hi = [zero_v8] * (TM * TN)
                acc_lo = [zero_v8] * (TM * TN)
                sx_raw = None

                for s_idx in range_constexpr(STAGES_PER_G):
                    cur_off = fx.Int32((s_idx % 2) * STAGE_DW)
                    nxt_off = fx.Int32((1 - (s_idx % 2)) * STAGE_DW)
                    is_last = s_idx == STAGES_PER_G - 1
                    g_pf, s_pf = next_stage_coords(g_val, g_nxt, s_idx)

                    # Alternating [store_b -> fetch_b -> store_a], then delay
                    # [sx_raw + fetch_a] to the final k32 step so hold_a (4*A_PER_WAVE
                    # VGPRs) and sx_raw (TM VGPRs) are DEAD during peak double-buffered
                    # LDS->VGPR WMMA! Cuts peak VGPRs into <=96 (16 w/SIMD) while
                    # preserving strict FIFO (0 K-loop s_wait_loadcnt 0x0)!
                    store_b(nxt_off)
                    fx.rocdl.sched_barrier(0)
                    fetch_b(g_pf, s_pf)
                    fx.rocdl.sched_barrier(0)
                    store_a(nxt_off)
                    fx.rocdl.sched_barrier(0)

                    # Double-buffered LDS->VGPR WMMA pipeline (0 inner s_wait_dscnt
                    # 0x0!)
                    a_cur, b_cur = load_ab_k32(cur_off, 0)
                    for k32 in range_constexpr(K_BLK32):
                        a_nxt, b_nxt = None, None
                        if const_expr(k32 + 1 < K_BLK32):
                            a_nxt, b_nxt = load_ab_k32(cur_off, k32 + 1)
                        else:
                            if const_expr(is_last):
                                sx_soff = _uniform(g_val * 4)
                                sx_raw = [
                                    _load(sp, sx_voffs[b], width=1, soffset=sx_soff)
                                    for b in range_constexpr(TM)
                                ]
                            fetch_a(g_pf, s_pf)
                        fx.rocdl.sched_barrier(0)
                        acc_hi, acc_lo = mma_k32(a_cur, b_cur, acc_hi, acc_lo)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(k32 + 1 < K_BLK32):
                            a_cur, b_cur = a_nxt, b_nxt

                    if const_expr(not is_last):  # noqa: SIM102
                        if const_expr(not _strip_barrier):
                            _barrier()

                # Group dequant using strictly 128-bit s_buffer_load (FlyDSL 0.5.5!)
                # Pipelined across j with sched_barrier capping live factor VGPRs.
                dq_is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[b]).to(fx.Float32) for b in range_constexpr(TM)]
                g_f_dw = _uniform(g_val * 16)
                f_cur = _load_tile_factors_b128(fp, zp, tile_safes[0], G, g_f_dw)
                for j in range_constexpr(TN):
                    f_nxt = None
                    if const_expr(j + 1 < TN):
                        f_nxt = _load_tile_factors_b128(
                            fp, zp, tile_safes[j + 1], G, g_f_dw
                        )
                    fx.rocdl.sched_barrier(0)
                    ws_v, off_v = _select_unpack_tile_factors(*f_cur, dq_is_h0)
                    for b in range_constexpr(TM):
                        c = b * TN + j
                        s_b = sx_f[b]
                        for i in range_constexpr(8):
                            dot_i = (fx.Int32(acc_hi[c][i]) << 4) + fx.Int32(
                                acc_lo[c][i]
                            )
                            val = _fma(off_v[i], s_b, dot_i.to(fx.Float32))
                            part[c * 8 + i] = _fma(ws_v[i], val, part[c * 8 + i])
                    fx.rocdl.sched_barrier(0)
                    if const_expr(j + 1 < TN):
                        f_cur = f_nxt
                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(split_k > 1 and split_k < SEGS):
                _epilogue_store(
                    op,
                    xs,
                    part,
                    None,
                    row0,
                    band0,
                    tile0,
                    wtile0,
                    m,
                    n,
                    TM,
                    TN,
                    False,
                    split_k,
                    seg_abs=seg_abs,
                    write_segment_only=True,
                )
            elif const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        if const_expr(split_k == 1):
            _epilogue_store(
                op,
                xs,
                part,
                total if const_expr(HAS_TOTAL) else None,
                row0,
                band0,
                tile0,
                wtile0,
                m,
                n,
                TM,
                TN,
                HAS_TOTAL,
                1,
            )
        elif const_expr(split_k == SEGS):
            _epilogue_store(
                op,
                xs,
                part,
                None,
                row0,
                band0,
                tile0,
                wtile0,
                m,
                n,
                TM,
                TN,
                False,
                split_k,
                seg_abs=seg_start,
                write_segment_only=True,
            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v3_ab_iu4(qx, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, split_k), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 2: `V3-AD-IU8` — Evolved A-Direct `iu8` (Zero `permlanex16`, Coalesced `b128`)
# ============================================================================


@functools.cache
def _build_v3_ad_iu8(K: int, cfg: V3Config, _strip_barrier: bool = False):
    """Evolved A-direct `v_wmma_i32_16x16x16_iu8` kernel for `gfx1201`.

    Upgrades K3 (`ad_iu8_128x128_16w_k64`) across every bottleneck:
    - 100% coalesced 512B `buffer_load_b128` for both `qw` and `qx` (2x fewer VMEM).
    - Zero `permlanex16`, unpacked ONCE on `wstore` (`2x ds_store_2addr_b64`, 0 bank
      conflicts, zero inner-loop weight unpacking).
    - Double-buffered `ds_load_2addr_b64` (`0` inner-loop `s_wait_dscnt 0x0` stalls).
    - Precomputed `sx` offset + 128-bit `s_buffer_load` factors (`0` factor LDS).
    - `<= 120` VGPRs (`12` w/SIMD), `0` K-loop `s_wait_loadcnt 0x0`.
    """
    assert cfg.family == "ad_iu8"
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, split_k = cfg.k_stage, cfg.split_k
    group_n, hint = cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert 1 <= split_k <= SEGS
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bm % (16 * waves_m) == 0 and bn % 32 == 0
    BN_STRIPS = bn // 32
    BN_TILES = bn // 16
    assert BN_TILES % waves_n == 0
    TM = bm // (16 * waves_m)
    TN = BN_TILES // waves_n
    assert TN % 2 == 0 and TM == 1
    assert k_stage in (64, 128)
    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    B_UNITS = K_BLK32 * BN_STRIPS
    assert (B_UNITS % WAVES == 0) or (WAVES == 2 * B_UNITS)
    B_HALF = WAVES == 2 * B_UNITS
    B_PER_WAVE = 1 if B_HALF else B_UNITS // WAVES

    # Unpacked UINT8 LDS layout: [K_BLK32, BN_TILES, t_slice=2, 32 lanes, 2 dw].
    # Putting t_slice inside BN_TILES makes ALL 4 pairs (j=0..3, t=0..1) fit in
    # 8-bit ds_load_2addr_b64 offsets (0..224) from ONE base VGPR per k32!
    K32_DW = BN_TILES * 128
    STAGE_DW = K_BLK32 * K32_DW
    CELLS = TM * TN * 8
    HAS_TOTAL = (split_k == 1) and (SEGS > 1)

    kname = (
        f"glimmer_v3_ad_iu8_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_sk{split_k}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v3_ad_iu8(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        lds_base, _ = _lds(fx.SharedAllocator(), 2 * STAGE_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        seg_start, seg_count, g_start, g_end = _split_k_bounds(split_k, SEGS, G, SEG)

        row0 = _uniform(m_block * bm)
        strip0 = _uniform(n_block * BN_STRIPS)
        tile0 = _uniform(n_block * BN_TILES)
        n_strips = _uniform(n // 32)
        n_tiles = _uniform(n // 16)
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)
        wtile0 = _uniform(wn * TN)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_strip(s):
            return _uniform((s < n_strips).select(s, fx.Int32(0)))

        def clamp_tile(t):
            return _uniform((t < n_tiles).select(t, fx.Int32(0)))

        # ONLY 2 live address VGPRs across the K-loop: x_voff & sx_voff!
        r_safe = clamp_m(row0 + band0 * 16 + pos)
        x_voff = r_safe * K + half * 16
        sx_voff = r_safe * (G * 4)

        w_unit_soffs = []
        w_lds_soffs = []
        if const_expr(B_HALF):
            # Branchless coalesced 256B buffer_load_b64 (WAVES == 2 * B_UNITS, e.g.
            # ks64):
            # half_strip=wave%2 owns one full 16-output tile (256B contiguous)!
            u = _uniform(wave >> 1)
            half_strip = _uniform(wave & 1)
            u_k32 = _uniform(u // BN_STRIPS)
            u_strip = _uniform(u % BN_STRIPS)
            st_safe = clamp_strip(strip0 + u_strip)
            w_unit_soffs.append(
                _uniform(st_safe * (K * 16) + u_k32 * 512 + half_strip * 256)
            )
            w_lds_soffs.append(
                _uniform(u_k32 * K32_DW + (u_strip * 2 + half_strip) * 128)
            )
        else:
            for c in range_constexpr(B_PER_WAVE):
                u = (
                    _uniform(wave * B_PER_WAVE + c)
                    if const_expr(B_PER_WAVE > 1)
                    else wave
                )
                u_k32 = _uniform(u // BN_STRIPS)
                u_strip = _uniform(u % BN_STRIPS)
                st_safe = clamp_strip(strip0 + u_strip)
                w_unit_soffs.append(_uniform(st_safe * (K * 16) + u_k32 * 512))
                w_lds_soffs.append(_uniform(u_k32 * K32_DW + u_strip * 256))

        tile_safes = [clamp_tile(tile0 + wtile0 + j) for j in range_constexpr(TN)]
        w_rd_base = wtile0 * 128 + lane * 2

        hold = fx.make_rmem_tensor(2 if B_HALF else B_PER_WAVE * 4, fx.Int32)

        def wfetch(g_val, s_idx_val):
            stage_soff = _uniform(g_val * _CODE_BYTES + s_idx_val * (K_BLK32 * 512))
            if const_expr(B_HALF):
                w_voff = _lane_id() << 3
                v = _load(
                    wp,
                    w_voff,
                    width=2,
                    hint=hint,
                    soffset=_uniform(w_unit_soffs[0] + stage_soff),
                )
                hold[0] = v[0]
                hold[1] = v[1]
            else:
                w_voff = _lane_id() << 4
                for c in range_constexpr(B_PER_WAVE):
                    v = _load(
                        wp,
                        w_voff,
                        width=4,
                        hint=hint,
                        soffset=_uniform(w_unit_soffs[c] + stage_soff),
                    )
                    for i in range_constexpr(4):
                        hold[c * 4 + i] = v[i]

        def wstore(buf_off):
            bl = _lane_id()
            if const_expr(B_HALF):
                # l = pos*2 + wp -> write t_slice=0 at +0, t_slice=1 at +64 dw
                b_lane_dw = ((bl & 1) << 5) + ((bl >> 1) << 1)
                w_a = fx.Int32(hold[0])
                w_b = fx.Int32(hold[1])
                base0 = buf_off + w_lds_soffs[0] + b_lane_dw
                fx.ptr_store(
                    fx.Vector.from_elements([w_a & _LOW, (w_a >> 4) & _LOW], fx.Int32),
                    lds_base + base0,
                )
                fx.ptr_store(
                    fx.Vector.from_elements([w_b & _LOW, (w_b >> 4) & _LOW], fx.Int32),
                    lds_base + (base0 + 64),
                )
            else:
                # Zero permlanex16! tile=bl>>4 (+128 dw), pos=bl&15 (+2 dw):
                #   t_slice=0: unpack(w0) -> +0,  unpack(w2) -> +32
                #   t_slice=1: unpack(w1) -> +64, unpack(w3) -> +96
                b_lane_dw = ((bl >> 4) << 7) + ((bl & 15) << 1)
                for c in range_constexpr(B_PER_WAVE):
                    w0 = fx.Int32(hold[c * 4 + 0])
                    w1 = fx.Int32(hold[c * 4 + 1])
                    w2 = fx.Int32(hold[c * 4 + 2])
                    w3 = fx.Int32(hold[c * 4 + 3])
                    base0 = buf_off + w_lds_soffs[c] + b_lane_dw
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [w0 & _LOW, (w0 >> 4) & _LOW], fx.Int32
                        ),
                        lds_base + base0,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [w2 & _LOW, (w2 >> 4) & _LOW], fx.Int32
                        ),
                        lds_base + (base0 + 32),
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [w1 & _LOW, (w1 >> 4) & _LOW], fx.Int32
                        ),
                        lds_base + (base0 + 64),
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [w3 & _LOW, (w3 >> 4) & _LOW], fx.Int32
                        ),
                        lds_base + (base0 + 96),
                    )

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def load_b_pair(cur_off, k32: int, t_slice: int, j0: int):
            base = cur_off + k32 * K32_DW + w_rd_base
            off0 = j0 * 128 + t_slice * 64
            b0 = fx.ptr_load(lds_base + (base + off0), result_type=v2i32)
            b1 = fx.ptr_load(lds_base + (base + (off0 + 128)), result_type=v2i32)
            return b0, b1

        def mma_pair(b_pair, x2, j0: int, acc):
            b0, b1 = b_pair
            acc[j0] = _wmma_iu8(
                [fx.Int32(b0[0]), fx.Int32(b0[1])], x2, acc[j0], False, True
            )
            acc[j0 + 1] = _wmma_iu8(
                [fx.Int32(b1[0]), fx.Int32(b1[1])], x2, acc[j0 + 1], False, True
            )
            return acc

        def next_stage_coords(g_val, g_nxt, s_idx: int):
            if const_expr(s_idx + 2 < STAGES_PER_G):
                return g_val, fx.Int32(s_idx + 2)
            elif const_expr(s_idx + 2 == STAGES_PER_G):
                return g_nxt, fx.Int32(0)
            else:
                return g_nxt, fx.Int32(1)

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        wfetch(g_start, fx.Int32(0))
        wstore(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        wfetch(g_start, fx.Int32(1))

        for seg_i in range(seg_count):
            seg_abs = _uniform(seg_start + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc = [zero_v8] * TN
                sx_raw = None

                for s_idx in range_constexpr(STAGES_PER_G):
                    cur_off = fx.Int32((s_idx % 2) * STAGE_DW)
                    nxt_off = fx.Int32((1 - (s_idx % 2)) * STAGE_DW)
                    is_last = s_idx == STAGES_PER_G - 1
                    k_base = s_idx * k_stage
                    g_pf, s_pf = next_stage_coords(g_val, g_nxt, s_idx)

                    # Issue first activation load BEFORE wstore so wstore waits on
                    # s_wait_loadcnt 1 (NEVER 0!).
                    rx_cur = _load(
                        xp, x_voff, width=4, soffset=_uniform(g_val * GROUP + k_base)
                    )
                    fx.rocdl.sched_barrier(0)
                    wstore(nxt_off)
                    fx.rocdl.sched_barrier(0)

                    # Double-buffered LDS->VGPR (strictly 2 pairs in flight = 8 VGPRs
                    # -> <=120 VGPRs = 12 w/SIMD, unlocking 3 WGs/WGP on ks64!)
                    b_cur = load_b_pair(cur_off, 0, 0, 0)
                    for k32 in range_constexpr(K_BLK32):
                        rx_nxt = None
                        if const_expr(k32 + 1 < K_BLK32):
                            rx_nxt = _load(
                                xp,
                                x_voff,
                                width=4,
                                soffset=_uniform(
                                    g_val * GROUP + k_base + (k32 + 1) * 32
                                ),
                            )

                        x_t0 = [fx.Int32(rx_cur[0]), fx.Int32(rx_cur[1])]
                        x_t1 = [fx.Int32(rx_cur[2]), fx.Int32(rx_cur[3])]

                        if const_expr(TN == 4):
                            b_nxt = load_b_pair(cur_off, k32, 0, 2)
                            fx.rocdl.sched_barrier(0)
                            acc = mma_pair(b_cur, x_t0, 0, acc)
                            fx.rocdl.sched_barrier(0)
                            b_cur = load_b_pair(cur_off, k32, 1, 0)
                            fx.rocdl.sched_barrier(0)
                            acc = mma_pair(b_nxt, x_t0, 2, acc)
                            fx.rocdl.sched_barrier(0)
                            b_nxt = load_b_pair(cur_off, k32, 1, 2)
                            if const_expr(k32 + 1 == K_BLK32):
                                # Issue sx_raw + wfetch here (still BEFORE final 4 WMMAs
                                # + dequant = 180+ cycles hiding, and AFTER x_t0 is
                                # dead!)
                                if const_expr(is_last):
                                    sx_raw = _load(
                                        sp,
                                        sx_voff,
                                        width=1,
                                        soffset=_uniform(g_val * 4),
                                    )
                                wfetch(g_pf, s_pf)
                            fx.rocdl.sched_barrier(0)
                            acc = mma_pair(b_cur, x_t1, 0, acc)
                            fx.rocdl.sched_barrier(0)
                            if const_expr(k32 + 1 < K_BLK32):
                                b_cur = load_b_pair(cur_off, k32 + 1, 0, 0)
                            fx.rocdl.sched_barrier(0)
                            acc = mma_pair(b_nxt, x_t1, 2, acc)
                            fx.rocdl.sched_barrier(0)
                        else:
                            # TN == 2
                            b_nxt = load_b_pair(cur_off, k32, 1, 0)
                            if const_expr(k32 + 1 == K_BLK32):
                                if const_expr(is_last):
                                    sx_raw = _load(
                                        sp,
                                        sx_voff,
                                        width=1,
                                        soffset=_uniform(g_val * 4),
                                    )
                                wfetch(g_pf, s_pf)
                            fx.rocdl.sched_barrier(0)
                            acc = mma_pair(b_cur, x_t0, 0, acc)
                            fx.rocdl.sched_barrier(0)
                            if const_expr(k32 + 1 < K_BLK32):
                                b_cur = load_b_pair(cur_off, k32 + 1, 0, 0)
                            fx.rocdl.sched_barrier(0)
                            acc = mma_pair(b_nxt, x_t1, 0, acc)
                            fx.rocdl.sched_barrier(0)

                        if const_expr(k32 + 1 < K_BLK32):
                            rx_cur = rx_nxt

                    if const_expr(not is_last):  # noqa: SIM102
                        if const_expr(not _strip_barrier):
                            _barrier()

                # Group dequant: wave-uniform 128-bit s_buffer_load pipelined across j
                # sched_barrier per j caps live factor VGPRs to 8 instead of 32!
                dq_is_h0 = (_lane_id() >> 4) == 0
                s_f = fx.Int32(sx_raw).to(fx.Float32)
                g_f_dw = _uniform(g_val * 16)
                f_cur = _load_tile_factors_b128(fp, zp, tile_safes[0], G, g_f_dw)
                for j in range_constexpr(TN):
                    f_nxt = None
                    if const_expr(j + 1 < TN):
                        f_nxt = _load_tile_factors_b128(
                            fp, zp, tile_safes[j + 1], G, g_f_dw
                        )
                    fx.rocdl.sched_barrier(0)
                    ws_v, off_v = _select_unpack_tile_factors(*f_cur, dq_is_h0)
                    for i in range_constexpr(8):
                        dot = fx.Int32(acc[j][i]).to(fx.Float32)
                        val = _fma(off_v[i], s_f, dot)
                        part[j * 8 + i] = _fma(ws_v[i], val, part[j * 8 + i])
                    fx.rocdl.sched_barrier(0)
                    if const_expr(j + 1 < TN):
                        f_cur = f_nxt
                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(split_k > 1 and split_k < SEGS):
                _epilogue_store(
                    op,
                    xs,
                    part,
                    None,
                    row0,
                    band0,
                    tile0,
                    wtile0,
                    m,
                    n,
                    TM,
                    TN,
                    False,
                    split_k,
                    seg_abs=seg_abs,
                    write_segment_only=True,
                )
            elif const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        if const_expr(split_k == 1):
            _epilogue_store(
                op,
                xs,
                part,
                total if const_expr(HAS_TOTAL) else None,
                row0,
                band0,
                tile0,
                wtile0,
                m,
                n,
                TM,
                TN,
                HAS_TOTAL,
                1,
            )
        elif const_expr(split_k == SEGS):
            _epilogue_store(
                op,
                xs,
                part,
                None,
                row0,
                band0,
                tile0,
                wtile0,
                m,
                n,
                TM,
                TN,
                False,
                split_k,
                seg_abs=seg_start,
                write_segment_only=True,
            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v3_ad_iu8(qx, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, split_k), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 3: `V3-AB-IU8` — Double-Buffered A+B LDS `iu8` (`TM=2, TN=2`)
# ============================================================================


@functools.cache
def _build_v3_ab_iu8(K: int, cfg: V3Config, _strip_barrier: bool = False):
    """Double-buffered A+B LDS `v_wmma_i32_16x16x16_iu8`
    (`TM=2, TN=2`, `<=120` VGPRs).
    """
    assert cfg.family == "ab_iu8"
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, split_k = cfg.k_stage, cfg.split_k
    group_n, hint = cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert 1 <= split_k <= SEGS
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bm % (16 * waves_m) == 0 and bn % 32 == 0
    BM_TILES = bm // 16
    BN_STRIPS = bn // 32
    BN_TILES = bn // 16
    assert BN_TILES % waves_n == 0
    TM = BM_TILES // waves_m
    TN = BN_TILES // waves_n
    assert k_stage in (64, 128)
    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    A_UNITS = K_BLK32 * BM_TILES
    B_UNITS = K_BLK32 * BN_STRIPS
    assert (A_UNITS % WAVES == 0) or (WAVES == 2 * A_UNITS)
    assert (B_UNITS % WAVES == 0) or (WAVES == 2 * B_UNITS)
    A_HALF = WAVES == 2 * A_UNITS
    B_HALF = WAVES == 2 * B_UNITS
    A_PER_WAVE = 1 if A_HALF else A_UNITS // WAVES
    B_PER_WAVE = 1 if B_HALF else B_UNITS // WAVES

    # A layout: [K_BLK32, BM_TILES, t_slice=2, 32 lanes, 2 dw]
    # B layout: [K_BLK32, BN_TILES, t_slice=2, 32 lanes, 2 dw]
    # Placing t_slice inside tile makes both TM=2 and TN=2 fit in 8-bit
    # ds_load_2addr_b64 offsets from ONE base VGPR per k32!
    A_K32_DW = BM_TILES * 128
    A_STAGE_DW = K_BLK32 * A_K32_DW

    B_K32_DW = BN_TILES * 128
    B_STAGE_DW = K_BLK32 * B_K32_DW

    STAGE_DW = A_STAGE_DW + B_STAGE_DW
    CELLS = TM * TN * 8
    HAS_TOTAL = (split_k == 1) and (SEGS > 1)

    kname = (
        f"glimmer_v3_ab_iu8_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_sk{split_k}_gn{group_n}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v3_ab_iu8(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        lds_base, _ = _lds(fx.SharedAllocator(), 2 * STAGE_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)
        seg_start, seg_count, g_start, g_end = _split_k_bounds(split_k, SEGS, G, SEG)

        row0 = _uniform(m_block * bm)
        strip0 = _uniform(n_block * BN_STRIPS)
        tile0 = _uniform(n_block * BN_TILES)
        n_strips = _uniform(n // 32)
        n_tiles = _uniform(n // 16)
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)
        wtile0 = _uniform(wn * TN)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_strip(s):
            return _uniform((s < n_strips).select(s, fx.Int32(0)))

        def clamp_tile(t):
            return _uniform((t < n_tiles).select(t, fx.Int32(0)))

        a_voffs = []
        a_lds_soffs = []
        for c in range_constexpr(A_PER_WAVE):
            u = _uniform(wave * A_PER_WAVE + c) if const_expr(A_PER_WAVE > 1) else wave
            u_k32 = _uniform(u // BM_TILES)
            u_m = _uniform(u % BM_TILES)
            r = clamp_m(row0 + u_m * 16 + pos)
            a_voffs.append(r * K + u_k32 * 32 + half * 16)
            a_lds_soffs.append(_uniform(u_k32 * A_K32_DW + u_m * 128))

        b_unit_soffs = []
        b_lds_soffs = []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave * B_PER_WAVE + c) if const_expr(B_PER_WAVE > 1) else wave
            u_k32 = _uniform(u // BN_STRIPS)
            u_strip = _uniform(u % BN_STRIPS)
            st_safe = clamp_strip(strip0 + u_strip)
            b_unit_soffs.append(_uniform(st_safe * (K * 16) + u_k32 * 512))
            b_lds_soffs.append(_uniform(A_STAGE_DW + u_k32 * B_K32_DW + u_strip * 256))

        sx_voffs = [
            clamp_m(row0 + (band0 + b) * 16 + pos) * (G * 4)
            for b in range_constexpr(TM)
        ]
        tile_safes = [clamp_tile(tile0 + wtile0 + j) for j in range_constexpr(TN)]

        a_rd_base = band0 * 128 + lane * 2
        b_rd_base = A_STAGE_DW + wtile0 * 128 + lane * 2

        hold_a = fx.make_rmem_tensor(A_PER_WAVE * 4, fx.Int32)
        hold_b = fx.make_rmem_tensor(B_PER_WAVE * 4, fx.Int32)

        def fetch_b(g_val, s_idx_val):
            w_voff = _lane_id() << 4
            stage_soff = _uniform(g_val * _CODE_BYTES + s_idx_val * (K_BLK32 * 512))
            for c in range_constexpr(B_PER_WAVE):
                v = _load(
                    wp,
                    w_voff,
                    width=4,
                    hint=hint,
                    soffset=_uniform(b_unit_soffs[c] + stage_soff),
                )
                for i in range_constexpr(4):
                    hold_b[c * 4 + i] = v[i]

        def fetch_a(g_val, s_idx_val):
            stage_soff = _uniform(g_val * GROUP + s_idx_val * k_stage)
            for c in range_constexpr(A_PER_WAVE):
                v = _load(xp, a_voffs[c], width=4, soffset=stage_soff)
                for i in range_constexpr(4):
                    hold_a[c * 4 + i] = v[i]

        def store_b(buf_off):
            bl = _lane_id()
            b_lane_dw = ((bl >> 4) << 7) + ((bl & 15) << 1)
            for c in range_constexpr(B_PER_WAVE):
                w0 = fx.Int32(hold_b[c * 4 + 0])
                w1 = fx.Int32(hold_b[c * 4 + 1])
                w2 = fx.Int32(hold_b[c * 4 + 2])
                w3 = fx.Int32(hold_b[c * 4 + 3])
                base0 = buf_off + b_lds_soffs[c] + b_lane_dw
                fx.ptr_store(
                    fx.Vector.from_elements([w0 & _LOW, (w0 >> 4) & _LOW], fx.Int32),
                    lds_base + base0,
                )
                fx.ptr_store(
                    fx.Vector.from_elements([w2 & _LOW, (w2 >> 4) & _LOW], fx.Int32),
                    lds_base + (base0 + 32),
                )
                fx.ptr_store(
                    fx.Vector.from_elements([w1 & _LOW, (w1 >> 4) & _LOW], fx.Int32),
                    lds_base + (base0 + 64),
                )
                fx.ptr_store(
                    fx.Vector.from_elements([w3 & _LOW, (w3 >> 4) & _LOW], fx.Int32),
                    lds_base + (base0 + 96),
                )

        def store_a(buf_off):
            al2 = _lane_id() << 1
            for c in range_constexpr(A_PER_WAVE):
                base0 = buf_off + a_lds_soffs[c] + al2
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold_a[c * 4 + 0]), fx.Int32(hold_a[c * 4 + 1])],
                        fx.Int32,
                    ),
                    lds_base + base0,
                )
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold_a[c * 4 + 2]), fx.Int32(hold_a[c * 4 + 3])],
                        fx.Int32,
                    ),
                    lds_base + (base0 + 64),
                )

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def load_ab_slice(cur_off, k32: int, t_slice: int):
            a_base = cur_off + k32 * A_K32_DW + a_rd_base
            b_base = cur_off + k32 * B_K32_DW + b_rd_base
            a_s = [
                fx.ptr_load(
                    lds_base + (a_base + b * 128 + t_slice * 64), result_type=v2i32
                )
                for b in range_constexpr(TM)
            ]
            b_s = [
                fx.ptr_load(
                    lds_base + (b_base + j * 128 + t_slice * 64), result_type=v2i32
                )
                for j in range_constexpr(TN)
            ]
            return a_s, b_s

        def mma_slice(a_s, b_s, acc):
            for b in range_constexpr(TM):
                av = a_s[b]
                a2 = [fx.Int32(av[0]), fx.Int32(av[1])]
                for j in range_constexpr(TN):
                    c = b * TN + j
                    bv = b_s[j]
                    b2 = [fx.Int32(bv[0]), fx.Int32(bv[1])]
                    acc[c] = _wmma_iu8(b2, a2, acc[c], False, True)
            return acc

        def next_stage_coords(g_val, g_nxt, s_idx: int):
            if const_expr(s_idx + 2 < STAGES_PER_G):
                return g_val, fx.Int32(s_idx + 2)
            elif const_expr(s_idx + 2 == STAGES_PER_G):
                return g_nxt, fx.Int32(0)
            else:
                return g_nxt, fx.Int32(1)

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        fetch_b(g_start, fx.Int32(0))
        fetch_a(g_start, fx.Int32(0))
        store_b(fx.Int32(0))
        store_a(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        fetch_b(g_start, fx.Int32(1))
        fx.rocdl.sched_barrier(0)
        fetch_a(g_start, fx.Int32(1))
        fx.rocdl.sched_barrier(0)

        for seg_i in range(seg_count):
            seg_abs = _uniform(seg_start + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc = [zero_v8] * (TM * TN)
                sx_raw = None

                for s_idx in range_constexpr(STAGES_PER_G):
                    cur_off = fx.Int32((s_idx % 2) * STAGE_DW)
                    nxt_off = fx.Int32((1 - (s_idx % 2)) * STAGE_DW)
                    is_last = s_idx == STAGES_PER_G - 1
                    g_pf, s_pf = next_stage_coords(g_val, g_nxt, s_idx)

                    store_b(nxt_off)
                    fx.rocdl.sched_barrier(0)
                    fetch_b(g_pf, s_pf)
                    fx.rocdl.sched_barrier(0)
                    store_a(nxt_off)
                    fx.rocdl.sched_barrier(0)

                    a_cur, b_cur = load_ab_slice(cur_off, 0, 0)
                    for k32 in range_constexpr(K_BLK32):
                        a_nxt, b_nxt = load_ab_slice(cur_off, k32, 1)
                        if const_expr(k32 + 1 == K_BLK32):
                            if const_expr(is_last):
                                sx_soff = _uniform(g_val * 4)
                                sx_raw = [
                                    _load(sp, sx_voffs[b], width=1, soffset=sx_soff)
                                    for b in range_constexpr(TM)
                                ]
                            fetch_a(g_pf, s_pf)
                        fx.rocdl.sched_barrier(0)
                        acc = mma_slice(a_cur, b_cur, acc)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(k32 + 1 < K_BLK32):
                            a_cur, b_cur = load_ab_slice(cur_off, k32 + 1, 0)
                        fx.rocdl.sched_barrier(0)
                        acc = mma_slice(a_nxt, b_nxt, acc)
                        fx.rocdl.sched_barrier(0)

                    if const_expr(not is_last):  # noqa: SIM102
                        if const_expr(not _strip_barrier):
                            _barrier()

                dq_is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[b]).to(fx.Float32) for b in range_constexpr(TM)]
                g_f_dw = _uniform(g_val * 16)
                f_cur = _load_tile_factors_b128(fp, zp, tile_safes[0], G, g_f_dw)
                for j in range_constexpr(TN):
                    f_nxt = None
                    if const_expr(j + 1 < TN):
                        f_nxt = _load_tile_factors_b128(
                            fp, zp, tile_safes[j + 1], G, g_f_dw
                        )
                    fx.rocdl.sched_barrier(0)
                    ws_v, off_v = _select_unpack_tile_factors(*f_cur, dq_is_h0)
                    for b in range_constexpr(TM):
                        c = b * TN + j
                        s_b = sx_f[b]
                        for i in range_constexpr(8):
                            dot = fx.Int32(acc[c][i]).to(fx.Float32)
                            val = _fma(off_v[i], s_b, dot)
                            part[c * 8 + i] = _fma(ws_v[i], val, part[c * 8 + i])
                    fx.rocdl.sched_barrier(0)
                    if const_expr(j + 1 < TN):
                        f_cur = f_nxt
                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(split_k > 1 and split_k < SEGS):
                _epilogue_store(
                    op,
                    xs,
                    part,
                    None,
                    row0,
                    band0,
                    tile0,
                    wtile0,
                    m,
                    n,
                    TM,
                    TN,
                    False,
                    split_k,
                    seg_abs=seg_abs,
                    write_segment_only=True,
                )
            elif const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        if const_expr(split_k == 1):
            _epilogue_store(
                op,
                xs,
                part,
                total if const_expr(HAS_TOTAL) else None,
                row0,
                band0,
                tile0,
                wtile0,
                m,
                n,
                TM,
                TN,
                HAS_TOTAL,
                1,
            )
        elif const_expr(split_k == SEGS):
            _epilogue_store(
                op,
                xs,
                part,
                None,
                row0,
                band0,
                tile0,
                wtile0,
                m,
                n,
                TM,
                TN,
                False,
                split_k,
                seg_abs=seg_start,
                write_segment_only=True,
            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v3_ab_iu8(qx, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, split_k), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 4: `V3-STREAM` — Zero-Stall High-BW Streaming (`M = 1..32`)
# ============================================================================


@functools.cache
def _build_v3_stream(K: int, cfg: V3Config, _strip_barrier: bool = False):
    """Low-VGPR (`<= 96` = `16` w/SIMD) zero-stall streaming kernel for `M = 1..32`.

    - `bm in (1, 2)`: `v_dot4_i32_iu8` rolling 64-col prefetch with `sx`/`ws`/`off`
      issued BEFORE `fetch_w(g_nxt, 0)` -> `0` K-loop `s_wait_loadcnt 0x0`!
    - `bm in (16, 32)`: A/B-swapped `v_wmma_i32_16x16x16_iu8` over full 512-byte
      coalesced weight strips (`bn in {32, 64}`, `tiles in {2, 4}`), `1-2` `sx`
      loads, 128-bit `s_buffer_load` factors (`0` `loadcnt` drain), coalesced
      16-byte BF16 epilogue stores.
    """
    assert cfg.family == "stream"
    rows, bn = cfg.bm, cfg.bn
    waves_k, split_k, hint = cfg.waves_k, cfg.split_k, cfg.hint
    assert rows in (1, 2, 16, 32)
    DOT = rows < 16
    assert (bn % 16 == 0) if DOT else (bn % 32 == 0)
    tiles = bn // 16
    STRIPS = bn // 32

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert split_k >= 1 and waves_k >= 1 and split_k * waves_k <= SEGS
    if split_k == 1:
        assert SEGS % waves_k == 0
        WAVE_SEGS = SEGS // waves_k
        BASE_WORK_SEGS = SEGS
        REM_WORK_SEGS = 0
    else:
        assert waves_k == 1 or (SEGS % (split_k * waves_k) == 0)
        BASE_WORK_SEGS = SEGS // split_k
        REM_WORK_SEGS = SEGS % split_k
        WAVE_SEGS = BASE_WORK_SEGS // waves_k

    BANDS = 1 if DOT else rows // 16
    ROWS_LANE = rows if DOT else 8
    THREADS = 32 * waves_k
    COLS = bn
    CELLS = BANDS * tiles * ROWS_LANE
    HAS_TOTAL = (split_k == 1) and (waves_k == 1) and (SEGS > 1)
    LDS_PARTS = (
        SEGS * rows * COLS
        if (waves_k > 1 and split_k == 1)
        else (BASE_WORK_SEGS * rows * COLS if waves_k > 1 else 0)
    )

    kname = f"glimmer_v3_stream_k{K}_r{rows}_n{bn}_wk{waves_k}_sk{split_k}_h{hint}" + (
        "_noracebar" if _strip_barrier else ""
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v3_stream(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        if const_expr(waves_k > 1):
            part_ptr, parts_lds = _lds(shared, LDS_PARTS, fx.Float32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16
        tile0 = _uniform(fx.block_idx.x * tiles)
        strip0 = _uniform(fx.block_idx.x * STRIPS)
        row0 = _uniform(fx.block_idx.y * rows)
        n_tiles = _uniform(n // 16)
        n_strips = _uniform(n // 32)

        if const_expr(split_k > 1):
            sk = _uniform(fx.block_idx.z)
            extra_before = _uniform(
                (sk < REM_WORK_SEGS).select(sk, fx.Int32(REM_WORK_SEGS))
            )
            wg_seg0 = _uniform(sk * BASE_WORK_SEGS + extra_before)
            wg_segs = _uniform(
                (sk < REM_WORK_SEGS).select(
                    fx.Int32(BASE_WORK_SEGS + 1), fx.Int32(BASE_WORK_SEGS)
                )
            )
            wave_seg0 = _uniform(wg_seg0 + wave * WAVE_SEGS)
            wave_segs = wg_segs if const_expr(waves_k == 1) else fx.Int32(WAVE_SEGS)
        else:
            wg_seg0 = fx.Int32(0)
            wave_seg0 = _uniform(wave * WAVE_SEGS)
            wave_segs = fx.Int32(WAVE_SEGS)

        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform((wave_seg0 + wave_segs) * SEG)

        def clamp_m(row):
            return (row < m).select(row, fx.Int32(0))

        def clamp_tile(t):
            return _uniform((t < n_tiles).select(t, fx.Int32(0)))

        def clamp_strip(s):
            return _uniform((s < n_strips).select(s, fx.Int32(0)))

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)

        if const_expr(DOT):
            x_rows = [clamp_m(row0 + i) for i in range_constexpr(ROWS_LANE)]
            x_base = [r * K + half * 32 for r in x_rows]
            s_voffs = [r * (G * 4) for r in x_rows]
            tile_safes = [clamp_tile(tile0 + j) for j in range_constexpr(tiles)]
            w_base = [
                _code_offset(tile_safes[j], K, half, pos)
                for j in range_constexpr(tiles)
            ]
            f_voffs = [
                _factor_offset(tile_safes[j], G, pos) for j in range_constexpr(tiles)
            ]
            w_buf = fx.make_rmem_tensor(4 * tiles, fx.Int32)
            acc_d = fx.make_rmem_tensor(CELLS, fx.Int32)

            def fetch_w_dot(g_val, sub_val):
                w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
                for j in range_constexpr(tiles):
                    wv = _load(wp, w_base[j], width=4, hint=hint, soffset=w_soff)
                    for e in range_constexpr(4):
                        w_buf[j * 4 + e] = wv[e]

            fetch_w_dot(g_start, fx.Int32(0))

            for seg_i in range(wave_segs):
                seg_abs = _uniform(wave_seg0 + seg_i)
                part.fill(0)
                for step in range(SEG):
                    g_val = _uniform(seg_abs * SEG + step)
                    g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                    acc_d.fill(0)
                    sx_raw = None
                    fs_raw = None

                    for sub_i in range_constexpr(4):
                        w_cur = [fx.Int32(w_buf[i]) for i in range_constexpr(4 * tiles)]
                        x_soff = _uniform(g_val * GROUP + sub_i * 64)
                        xs_vecs = [
                            _load(
                                xp,
                                x_base[r],
                                width=4,
                                soffset=_uniform(x_soff + t * 16),
                            )
                            for r in range_constexpr(ROWS_LANE)
                            for t in range_constexpr(2)
                        ]
                        if const_expr(sub_i == 3):
                            # Issue sx & ws/off BEFORE fetch_w(g_nxt, 0) so w_next
                            # sits at the TAIL of loadcnt FIFO -> ZERO s_wait_loadcnt
                            # 0x0!
                            s_soff = _uniform(g_val * 4)
                            f_soff = _uniform(g_val * _FACTOR_BYTES)
                            sx_raw = [
                                _load(sp, s_voffs[r], width=1, soffset=s_soff)
                                for r in range_constexpr(ROWS_LANE)
                            ]
                            fs_raw = [
                                _load_f16_raw(p, f_voffs[j], soffset=f_soff)
                                for j in range_constexpr(tiles)
                                for p in (fp, zp)
                            ]
                            fx.rocdl.sched_barrier(0)
                            fetch_w_dot(g_nxt, fx.Int32(0))
                        else:
                            fx.rocdl.sched_barrier(0)
                            fetch_w_dot(g_val, fx.Int32(sub_i + 1))
                        fx.rocdl.sched_barrier(0)

                        for r in range_constexpr(ROWS_LANE):
                            v0 = xs_vecs[2 * r]
                            v1 = xs_vecs[2 * r + 1]
                            for j in range_constexpr(tiles):
                                c = j * ROWS_LANE + r
                                a = fx.Int32(acc_d[c])
                                for i in range_constexpr(2):
                                    ww = w_cur[j * 4 + i]
                                    a = _dot4(fx.Int32(v0[2 * i]), ww & _LOW, a)
                                    a = _dot4(
                                        fx.Int32(v0[2 * i + 1]), (ww >> 4) & _LOW, a
                                    )
                                for i in range_constexpr(2):
                                    ww = w_cur[j * 4 + 2 + i]
                                    a = _dot4(fx.Int32(v1[2 * i]), ww & _LOW, a)
                                    a = _dot4(
                                        fx.Int32(v1[2 * i + 1]), (ww >> 4) & _LOW, a
                                    )
                                acc_d[c] = a

                    s_f32 = [
                        fx.Int32(sx_raw[r]).to(fx.Float32)
                        for r in range_constexpr(ROWS_LANE)
                    ]
                    for j in range_constexpr(tiles):
                        scale = _f16_to_f32(fs_raw[2 * j])
                        offset = _f16_to_f32(fs_raw[2 * j + 1])
                        for r in range_constexpr(ROWS_LANE):
                            c = j * ROWS_LANE + r
                            raw_acc = fx.Int32(acc_d[c])
                            dot_i = raw_acc + fx.Int32(raw_acc.shuffle_xor(16, 32))
                            value = _fma(offset, s_f32[r], dot_i.to(fx.Float32))
                            part[c] = _fma(scale, value, part[c])

                if const_expr(waves_k > 1):
                    if half == 0:
                        local_seg = _uniform(seg_abs - wg_seg0)
                        base_lds = local_seg * rows * COLS
                        for j in range_constexpr(tiles):
                            for r in range_constexpr(ROWS_LANE):
                                idx = base_lds + r * COLS + j * 16 + pos
                                fx.ptr_store(
                                    fx.Float32(part[j * ROWS_LANE + r]), part_ptr + idx
                                )
                elif const_expr(split_k > 1):
                    if half == 0:
                        seg_base = fx.Int64(seg_abs) * fx.Int64(m) * fx.Int64(n)
                        n_i64 = fx.Int64(n)
                        for r in range_constexpr(ROWS_LANE):
                            row = row0 + r
                            if row < m:
                                r_off = seg_base + fx.Int64(row) * n_i64
                                for j in range_constexpr(tiles):
                                    col = (tile0 + j) * 16 + pos
                                    if col < n:
                                        fx.ptr_store(
                                            fx.Float32(part[j * ROWS_LANE + r]),
                                            op + (r_off + fx.Int64(col)),
                                        )
                elif const_expr(HAS_TOTAL):
                    for c in range_constexpr(CELLS):
                        total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

            if const_expr(waves_k > 1):
                if const_expr(not _strip_barrier):
                    _barrier()
                cells = rows * COLS
                n_segs_red = SEGS if const_expr(split_k == 1) else BASE_WORK_SEGS
                for p_i in range_constexpr(-(-cells // THREADS)):
                    cell = tid + p_i * THREADS
                    if cell < cells:
                        r_out = row0 + cell // COLS
                        c_out = tile0 * 16 + cell % COLS
                        if const_expr(split_k == 1):
                            val_sum = fx.Float32(0.0)
                            for s_i in range_constexpr(n_segs_red):
                                val_sum = val_sum + fx.Float32(
                                    parts_lds[s_i * cells + cell]
                                )
                            if r_out < m:  # noqa: SIM102
                                if c_out < n:
                                    scaled = val_sum * fx.Float32(xs[r_out])
                                    fx.ptr_store(
                                        scaled.to(fx.BFloat16),
                                        op
                                        + (
                                            fx.Int64(r_out) * fx.Int64(n)
                                            + fx.Int64(c_out)
                                        ),
                                    )
                        else:
                            if r_out < m:  # noqa: SIM102
                                if c_out < n:
                                    n_i64 = fx.Int64(n)
                                    for s_i in range_constexpr(n_segs_red):
                                        seg_slot = _uniform(wg_seg0 + s_i)
                                        seg_off = (
                                            fx.Int64(seg_slot) * fx.Int64(m) * n_i64
                                            + fx.Int64(r_out) * n_i64
                                            + fx.Int64(c_out)
                                        )
                                        fx.ptr_store(
                                            fx.Float32(parts_lds[s_i * cells + cell]),
                                            op + seg_off,
                                        )
            elif const_expr(split_k == 1):
                if half == 0:
                    src_arr = total if const_expr(HAS_TOTAL) else part
                    for r in range_constexpr(ROWS_LANE):
                        row = row0 + r
                        if row < m:
                            scale = fx.Float32(xs[row])
                            for j in range_constexpr(tiles):
                                col = (tile0 + j) * 16 + pos
                                if col < n:
                                    val = fx.Float32(src_arr[j * ROWS_LANE + r])
                                    if const_expr(not HAS_TOTAL):
                                        val = fx.Float32(0.0) + val
                                    fx.ptr_store(
                                        (val * scale).to(fx.BFloat16),
                                        op
                                        + (fx.Int64(row) * fx.Int64(n) + fx.Int64(col)),
                                    )
        else:
            # A/B-swapped `v_wmma_i32_16x16x16_iu8` streaming over full 512B strips!
            # Each lane owns BANDS rows (pos) x 8*tiles contiguous cols (half*8 + 0..7).
            # 1-2 sx loads (not 8-16!), 128-bit s_buffer_load factors on kmcnt (0
            # loadcnt
            # drain!), coalesced 512B weight loads, coalesced 16B BF16 epilogue stores!
            x_rows = [clamp_m(row0 + b * 16 + pos) for b in range_constexpr(BANDS)]
            x_voffs = [r * K + half * 16 for r in x_rows]
            sx_voffs = [r * (G * 4) for r in x_rows]
            strip_safes = [clamp_strip(strip0 + st) for st in range_constexpr(STRIPS)]
            tile_safes = [clamp_tile(tile0 + j) for j in range_constexpr(tiles)]
            strip_soffs = [
                _uniform(strip_safes[st] * (K * 16)) for st in range_constexpr(STRIPS)
            ]
            w_buf = fx.make_rmem_tensor(4 * STRIPS, fx.Int32)
            zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

            def fetch_w_strip(g_val, k32_val):
                w_voff = _lane_id() * 16
                k_soff = _uniform(g_val * _CODE_BYTES + k32_val * 512)
                for st in range_constexpr(STRIPS):
                    wv = _load(
                        wp,
                        w_voff,
                        width=4,
                        hint=hint,
                        soffset=_uniform(strip_soffs[st] + k_soff),
                    )
                    for e in range_constexpr(4):
                        w_buf[st * 4 + e] = wv[e]

            def xchg_strip(w0, w1, w2, w3, is_h0):
                pa = _permlanex16(is_h0.select(w2, w0))
                pb = _permlanex16(is_h0.select(w3, w1))
                t0_0 = is_h0.select(w0, pa)
                t0_1 = is_h0.select(w1, pb)
                t1_0 = is_h0.select(pa, w2)
                t1_1 = is_h0.select(pb, w3)
                return t0_0, t0_1, t1_0, t1_1

            fetch_w_strip(g_start, fx.Int32(0))

            for seg_i in range(wave_segs):
                seg_abs = _uniform(wave_seg0 + seg_i)
                part.fill(0)
                for step in range(SEG):
                    g_val = _uniform(seg_abs * SEG + step)
                    g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                    acc = [zero_v8] * (BANDS * tiles)
                    sx_raw = None

                    for k32 in range_constexpr(8):
                        w_cur = [
                            fx.Int32(w_buf[i]) for i in range_constexpr(4 * STRIPS)
                        ]
                        x_soff = _uniform(g_val * GROUP + k32 * 32)
                        rx = [
                            _load(xp, x_voffs[b], width=4, soffset=x_soff)
                            for b in range_constexpr(BANDS)
                        ]
                        if const_expr(k32 == 7):
                            sx_soff = _uniform(g_val * 4)
                            sx_raw = [
                                _load(sp, sx_voffs[b], width=1, soffset=sx_soff)
                                for b in range_constexpr(BANDS)
                            ]
                            fx.rocdl.sched_barrier(0)
                            fetch_w_strip(g_nxt, fx.Int32(0))
                        else:
                            fx.rocdl.sched_barrier(0)
                            fetch_w_strip(g_val, fx.Int32(k32 + 1))
                        fx.rocdl.sched_barrier(0)

                        is_h0 = _lane_id() < 16
                        for st in range_constexpr(STRIPS):
                            t0_0, t0_1, t1_0, t1_1 = xchg_strip(
                                w_cur[st * 4 + 0],
                                w_cur[st * 4 + 1],
                                w_cur[st * 4 + 2],
                                w_cur[st * 4 + 3],
                                is_h0,
                            )
                            j0 = st * 2
                            j1 = st * 2 + 1
                            # Tile 0, k_slice 0 & 1
                            u0_lo = t0_0 & _LOW
                            u0_hi = (t0_0 >> 4) & _LOW
                            for b in range_constexpr(BANDS):
                                c = b * tiles + j0
                                acc[c] = _wmma_iu8(
                                    [u0_lo, u0_hi],
                                    [fx.Int32(rx[b][0]), fx.Int32(rx[b][1])],
                                    acc[c],
                                    False,
                                    True,
                                )
                            u1_lo = t0_1 & _LOW
                            u1_hi = (t0_1 >> 4) & _LOW
                            for b in range_constexpr(BANDS):
                                c = b * tiles + j0
                                acc[c] = _wmma_iu8(
                                    [u1_lo, u1_hi],
                                    [fx.Int32(rx[b][2]), fx.Int32(rx[b][3])],
                                    acc[c],
                                    False,
                                    True,
                                )
                            # Tile 1, k_slice 0 & 1
                            v0_lo = t1_0 & _LOW
                            v0_hi = (t1_0 >> 4) & _LOW
                            for b in range_constexpr(BANDS):
                                c = b * tiles + j1
                                acc[c] = _wmma_iu8(
                                    [v0_lo, v0_hi],
                                    [fx.Int32(rx[b][0]), fx.Int32(rx[b][1])],
                                    acc[c],
                                    False,
                                    True,
                                )
                            v1_lo = t1_1 & _LOW
                            v1_hi = (t1_1 >> 4) & _LOW
                            for b in range_constexpr(BANDS):
                                c = b * tiles + j1
                                acc[c] = _wmma_iu8(
                                    [v1_lo, v1_hi],
                                    [fx.Int32(rx[b][2]), fx.Int32(rx[b][3])],
                                    acc[c],
                                    False,
                                    True,
                                )
                            fx.rocdl.sched_barrier(0)

                    # Dequant on independent scalar kmcnt pipe (0 loadcnt drain!)
                    dq_is_h0 = (_lane_id() >> 4) == 0
                    sx_f = [
                        fx.Int32(sx_raw[b]).to(fx.Float32)
                        for b in range_constexpr(BANDS)
                    ]
                    g_f_dw = _uniform(g_val * 16)
                    f_cur = _load_tile_factors_b128(fp, zp, tile_safes[0], G, g_f_dw)
                    for j in range_constexpr(tiles):
                        f_nxt = None
                        if const_expr(j + 1 < tiles):
                            f_nxt = _load_tile_factors_b128(
                                fp, zp, tile_safes[j + 1], G, g_f_dw
                            )
                        fx.rocdl.sched_barrier(0)
                        ws_v, off_v = _select_unpack_tile_factors(*f_cur, dq_is_h0)
                        for b in range_constexpr(BANDS):
                            c = b * tiles + j
                            s_b = sx_f[b]
                            for i in range_constexpr(8):
                                dot = fx.Int32(acc[c][i]).to(fx.Float32)
                                val = _fma(off_v[i], s_b, dot)
                                part[c * 8 + i] = _fma(ws_v[i], val, part[c * 8 + i])
                        fx.rocdl.sched_barrier(0)
                        if const_expr(j + 1 < tiles):
                            f_cur = f_nxt

                if const_expr(waves_k > 1):
                    ep_lane = _lane_id()
                    ep_pos, ep_half = ep_lane % 16, ep_lane // 16
                    local_seg = _uniform(seg_abs - wg_seg0)
                    base_lds = local_seg * rows * COLS
                    for b in range_constexpr(BANDS):
                        r_loc = b * 16 + ep_pos
                        for j in range_constexpr(tiles):
                            c = b * tiles + j
                            col_loc = j * 16 + ep_half * 8
                            idx = base_lds + r_loc * COLS + col_loc
                            v0 = fx.Vector.from_elements(
                                [
                                    fx.Float32(part[c * 8 + e])
                                    for e in range_constexpr(4)
                                ],
                                fx.Float32,
                            )
                            v1 = fx.Vector.from_elements(
                                [
                                    fx.Float32(part[c * 8 + 4 + e])
                                    for e in range_constexpr(4)
                                ],
                                fx.Float32,
                            )
                            fx.ptr_store(v0, part_ptr + idx)
                            fx.ptr_store(v1, part_ptr + (idx + 4))
                elif const_expr(split_k > 1):
                    _epilogue_store(
                        op,
                        xs,
                        part,
                        None,
                        row0,
                        fx.Int32(0),
                        tile0,
                        fx.Int32(0),
                        m,
                        n,
                        BANDS,
                        tiles,
                        False,
                        split_k,
                        seg_abs=seg_abs,
                        write_segment_only=True,
                    )
                elif const_expr(HAS_TOTAL):
                    for c in range_constexpr(CELLS):
                        total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

            if const_expr(waves_k > 1):
                if const_expr(not _strip_barrier):
                    _barrier()
                cells = rows * COLS
                n_segs_red = SEGS if const_expr(split_k == 1) else BASE_WORK_SEGS
                if const_expr(split_k == 1):
                    # Coalesced BF16 pair reduction (2 cols per thread pass)
                    pairs = cells // 2
                    for p_i in range_constexpr(-(-pairs // THREADS)):
                        pr = tid + p_i * THREADS
                        if pr < pairs:
                            cell0 = pr * 2
                            r_out = row0 + cell0 // COLS
                            c_out = tile0 * 16 + cell0 % COLS
                            v0 = fx.Float32(0.0)
                            v1 = fx.Float32(0.0)
                            for s_i in range_constexpr(n_segs_red):
                                v0 = v0 + fx.Float32(parts_lds[s_i * cells + cell0])
                                v1 = v1 + fx.Float32(parts_lds[s_i * cells + cell0 + 1])
                            if r_out < m:  # noqa: SIM102
                                if c_out < n:
                                    scale = fx.Float32(xs[r_out])
                                    fx.ptr_store(
                                        _bf16_pair(v0 * scale, v1 * scale),
                                        op
                                        + (
                                            fx.Int64(r_out) * fx.Int64(n // 2)
                                            + fx.Int64(c_out // 2)
                                        ),
                                    )
                else:
                    for p_i in range_constexpr(-(-cells // THREADS)):
                        cell = tid + p_i * THREADS
                        if cell < cells:
                            r_out = row0 + cell // COLS
                            c_out = tile0 * 16 + cell % COLS
                            if r_out < m:  # noqa: SIM102
                                if c_out < n:
                                    n_i64 = fx.Int64(n)
                                    for s_i in range_constexpr(n_segs_red):
                                        seg_slot = _uniform(wg_seg0 + s_i)
                                        seg_off = (
                                            fx.Int64(seg_slot) * fx.Int64(m) * n_i64
                                            + fx.Int64(r_out) * n_i64
                                            + fx.Int64(c_out)
                                        )
                                        fx.ptr_store(
                                            fx.Float32(parts_lds[s_i * cells + cell]),
                                            op + seg_off,
                                        )
            elif const_expr(split_k == 1):
                _epilogue_store(
                    op,
                    xs,
                    part,
                    total if const_expr(HAS_TOTAL) else None,
                    row0,
                    fx.Int32(0),
                    tile0,
                    fx.Int32(0),
                    m,
                    n,
                    BANDS,
                    tiles,
                    HAS_TOTAL,
                    1,
                )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_v3_stream(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n, grid_m, split_k), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Separate TP1 & TP2 Dispatch Tables + Targeted Sweep Lists
# ============================================================================

# Named presets for clear silicon sweep reporting & tuning locks
V3_LARGE_SWEEP: tuple[tuple[str, V3Config], ...] = (
    # Flagship V3-AB-IU4 (373 T peak, <=96 VGPR = 16 w/SIMD, 0 W-unpack, 0 plx)
    (
        "ab_iu4_64x128_w4x4_ks128_gn8",
        V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0),
    ),
    (
        "ab_iu4_64x128_w4x4_ks128_gn4",
        V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 4, 0),
    ),
    ("ab_iu4_64x128_w4x4_ks64_gn8", V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0)),
    ("ab_iu4_64x64_w4x2_ks64_gn4", V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0)),
    ("ab_iu4_64x64_w4x2_ks64_sk2", V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 2, 4, 0)),
    ("ab_iu4_64x64_w4x2_ks128_gn4", V3Config("ab_iu4", 64, 64, 4, 2, 128, 1, 1, 4, 0)),
    ("ab_iu4_32x128_w2x4_ks64_gn4", V3Config("ab_iu4", 32, 128, 2, 4, 64, 1, 1, 4, 0)),
    ("ab_iu4_32x64_w2x2_ks64_gn4", V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0)),
    ("ab_iu4_16x64_w1x2_ks64_sk2", V3Config("ab_iu4", 16, 64, 1, 2, 64, 1, 2, 4, 0)),
    # Evolved V3-AD-IU8 (coalesced b128/b64, 0 plx, ds_load DB, <=119 VGPR = 12 w/SIMD!)
    (
        "ad_iu8_128x128_w8x2_ks128_gn8",
        V3Config("ad_iu8", 128, 128, 8, 2, 128, 1, 1, 8, 0),
    ),
    (
        "ad_iu8_128x128_w8x2_ks128_gn4",
        V3Config("ad_iu8", 128, 128, 8, 2, 128, 1, 1, 4, 0),
    ),
    (
        "ad_iu8_128x128_w8x2_ks64_gn8",
        V3Config("ad_iu8", 128, 128, 8, 2, 64, 1, 1, 8, 0),
    ),
    (
        "ad_iu8_128x64_w8x1_ks128_gn4",
        V3Config("ad_iu8", 128, 64, 8, 1, 128, 1, 1, 4, 0),
    ),
    (
        "ad_iu8_64x128_w4x2_ks128_gn8",
        V3Config("ad_iu8", 64, 128, 4, 2, 128, 1, 1, 8, 0),
    ),
    # V3-AB-IU8 (A+B shared LDS iu8, TM=2 TN=2)
    ("ab_iu8_64x128_w2x4_ks64_gn8", V3Config("ab_iu8", 64, 128, 2, 4, 64, 1, 1, 8, 0)),
)


def _clamp_split_k(cfg: V3Config, k: int) -> V3Config:
    g = k // GROUP
    segs = g // segment_groups(g)
    if cfg.family == "stream":
        if cfg.split_k * cfg.waves_k <= segs:
            return cfg
        wk = 1 if cfg.split_k > 1 else min(cfg.waves_k, segs)
        while wk > 1 and segs % wk != 0:
            wk -= 1
        return V3Config(
            cfg.family,
            cfg.bm,
            cfg.bn,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            wk,
            min(cfg.split_k, segs),
            cfg.group_n,
            cfg.hint,
        )
    if cfg.split_k <= segs:
        return cfg
    return V3Config(
        cfg.family,
        cfg.bm,
        cfg.bn,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        cfg.waves_k,
        segs,
        cfg.group_n,
        cfg.hint,
    )


def _pick_tp1_config(rows: int, n: int, k: int) -> V3Config | None:
    """Dedicated 1x R9700 (64-CU gfx1201) TP1 dispatch table."""
    # TP1 shapes: qkv(8704,6656), o(6656,4096), gate_up(39936,6656),
    #             down(6656,19968), lm_head(202048,6656)
    g = k // GROUP
    segs = g // segment_groups(g)

    if (n, k) == (8704, 6656):  # TP1 qkv (SEGS=2)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0)
        if rows <= 128:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    if (n, k) == (6656, 4096):  # TP1 o (SEGS=2)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 16:
            # 80 VGPR (16 w/SIMD), 10 WGs/WGP, 208 WGs, eliminates qx L2 amplification!
            return V3Config("ab_iu4", 16, 64, 1, 2, 64, 1, 2, 4, 0)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0)
        if rows <= 128:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    if (n, k) == (39936, 6656):  # TP1 gate_up (SEGS=2)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 128, 2, 4, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    if (n, k) == (6656, 19968):  # TP1 down (SEGS=6)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, 3, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, 3, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0)
        if rows <= 128:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 4, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 4, 0)

    if (n, k) == (202048, 6656):  # TP1 lm_head (SEGS=2)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 128, 2, 4, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    return None


def _pick_tp2_config(rows: int, n: int, k: int) -> V3Config | None:
    """Dedicated 2x R9700 (64-CU gfx1201 per rank) TP2 sharded dispatch table."""
    # TP2 shapes: qkv(4352,6656), o(6656,2048), gate_up(19968,6656),
    #             down(6656,9984), lm_head(101024,6656)
    g = k // GROUP
    segs = g // segment_groups(g)

    if (n, k) == (4352, 6656):  # TP2 qkv (SEGS=2)
        if rows <= 2:
            return V3Config("stream", rows, 16, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 32:
            return V3Config("stream", 32, 32, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 64:
            # 68 * 2 = 136 WGs (>= 128 WGs across 64 CUs!), 89 VGPR = 16 w/SIMD!
            return V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 2, 4, 0)
        if rows <= 128:
            return V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    if (n, k) == (6656, 2048):  # TP2 o (SEGS=1)
        if rows <= 2:
            return V3Config("stream", rows, 16, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0)
        if rows <= 128:
            return V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    if (n, k) == (19968, 6656):  # TP2 gate_up (SEGS=2)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 128, 2, 4, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    if (n, k) == (6656, 9984):  # TP2 down (SEGS=3)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, segs, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0)
        if rows <= 128:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 4, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 4, 0)

    if (n, k) == (101024, 6656):  # TP2 lm_head (SEGS=2)
        if rows <= 2:
            return V3Config("stream", rows, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 16:
            return V3Config("stream", 16, 32, 1, 1, 128, 1, 1, 1, 1)
        if rows <= 32:
            return V3Config("ab_iu4", 32, 128, 2, 4, 64, 1, 1, 4, 0)
        if rows <= 64:
            return V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0)
        return V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0)

    return None


def pick_v3_config(rows: int, n: int, k: int) -> V3Config:
    """Select an R9700 (`gfx1201`) v3 kernel across TP1, TP2, and generic shapes."""
    cfg = _pick_tp1_config(rows, n, k)
    if cfg is None:
        cfg = _pick_tp2_config(rows, n, k)
    if cfg is not None:
        return _clamp_split_k(cfg, k)

    # Generic fallback (covers scaled-down CPU verification shapes & any custom N/K).
    g = k // GROUP
    segs = g // segment_groups(g)
    gn = 8 if k <= 8192 else 4
    if rows <= 2:
        wk = min(segs, 2) if segs % 2 == 0 else (segs if segs <= 3 else 1)
        return _clamp_split_k(V3Config("stream", rows, 32, 1, 1, 128, wk, 1, 1, 1), k)
    if rows <= 16:
        wk = min(segs, 2) if segs % 2 == 0 else (segs if segs <= 3 else 1)
        return _clamp_split_k(V3Config("stream", 16, 32, 1, 1, 128, wk, 1, 1, 1), k)
    if rows <= 32:
        return _clamp_split_k(V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0), k)
    if rows <= 64:
        return _clamp_split_k(V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0), k)
    if rows <= 128:
        return _clamp_split_k(V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, gn, 0), k)
    return _clamp_split_k(V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, gn, 0), k)


def get_sweep_configs(rows: int, n: int, k: int) -> list[tuple[str, V3Config]]:
    """Return 4-7 high-value candidate configs for `--sweep` at `(rows, n, k)`."""
    g = k // GROUP
    segs = g // segment_groups(g)
    cands: list[tuple[str, V3Config]] = []

    if rows <= 2:
        wk_opts = sorted(
            {
                1,
                min(segs, 2) if segs % 2 == 0 else 1,
                segs if segs <= 3 else (3 if segs % 3 == 0 else 1),
            }
        )
        for bn in (16, 32):
            for wk in wk_opts:
                if segs % wk == 0:
                    cands.append(
                        (
                            f"stream_r{rows}_n{bn}_wk{wk}",
                            V3Config("stream", rows, bn, 1, 1, 128, wk, 1, 1, 1),
                        )
                    )
        if segs >= 2:
            cands.append(
                (
                    f"stream_r{rows}_n32_sk2",
                    V3Config("stream", rows, 32, 1, 1, 128, 1, 2, 1, 1),
                )
            )
        else:
            cands.append(
                (
                    f"stream_r{rows}_n64_wk1",
                    V3Config("stream", rows, 64, 1, 1, 128, 1, 1, 1, 1),
                )
            )
        return cands

    if rows <= 16:
        wk_opts = sorted({1, 2 if segs % 2 == 0 else 1, 3 if segs % 3 == 0 else 1})
        for bn in (32, 64):
            for wk in wk_opts:
                if segs % wk == 0:
                    cands.append(
                        (
                            f"stream_r16_n{bn}_wk{wk}",
                            V3Config("stream", 16, bn, 1, 1, 128, wk, 1, 1, 1),
                        )
                    )
        cands.append(
            (
                "ab_iu4_16x64_w1x2_ks64_sk1",
                V3Config("ab_iu4", 16, 64, 1, 2, 64, 1, 1, 4, 0),
            )
        )
        if segs >= 2:
            cands.append(
                (
                    "ab_iu4_16x64_w1x2_ks64_sk2",
                    V3Config("ab_iu4", 16, 64, 1, 2, 64, 1, 2, 4, 0),
                )
            )
        return cands

    if rows <= 32:
        wk_hi = 3 if segs % 3 == 0 else (2 if segs % 2 == 0 else 1)
        cands.append(
            (
                f"stream_r32_n32_wk{wk_hi}",
                V3Config("stream", 32, 32, 1, 1, 128, wk_hi, 1, 1, 1),
            )
        )
        if wk_hi != 1:
            cands.append(
                (
                    "stream_r32_n32_wk1",
                    V3Config("stream", 32, 32, 1, 1, 128, 1, 1, 1, 1),
                )
            )
        cands.append(
            (
                "ab_iu4_32x64_w2x2_ks64_sk1",
                V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 1, 4, 0),
            )
        )
        cands.append(
            (
                "ab_iu4_32x128_w2x4_ks64_sk1",
                V3Config("ab_iu4", 32, 128, 2, 4, 64, 1, 1, 4, 0),
            )
        )
        if segs >= 2:
            cands.append(
                (
                    "ab_iu4_32x64_w2x2_ks64_sk2",
                    V3Config("ab_iu4", 32, 64, 2, 2, 64, 1, 2, 4, 0),
                )
            )
        return cands

    if rows <= 64:
        cands.append(
            (
                "ab_iu4_64x64_w4x2_ks64_sk1",
                V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0),
            )
        )
        if segs >= 2:
            cands.append(
                (
                    "ab_iu4_64x64_w4x2_ks64_sk2",
                    V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 2, 4, 0),
                )
            )
        cands.append(
            (
                "ab_iu4_64x128_w4x4_ks64_gn8",
                V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0),
            )
        )
        cands.append(
            (
                "ab_iu4_64x128_w4x4_ks128_gn8",
                V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0),
            )
        )
        cands.append(
            (
                "ad_iu8_64x128_w4x2_ks128_gn8",
                V3Config("ad_iu8", 64, 128, 4, 2, 128, 1, 1, 8, 0),
            )
        )
        cands.append(
            (
                "ab_iu8_64x128_w2x4_ks64_gn8",
                V3Config("ab_iu8", 64, 128, 2, 4, 64, 1, 1, 8, 0),
            )
        )
        return cands

    if rows <= 256:
        cands.append(
            (
                "ab_iu4_64x128_w4x4_ks128_gn8",
                V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0),
            )
        )
        cands.append(
            (
                "ab_iu4_64x128_w4x4_ks64_gn8",
                V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0),
            )
        )
        cands.append(
            (
                "ab_iu4_64x64_w4x2_ks64_gn4",
                V3Config("ab_iu4", 64, 64, 4, 2, 64, 1, 1, 4, 0),
            )
        )
        cands.append(
            (
                "ad_iu8_128x128_w8x2_ks128_gn8",
                V3Config("ad_iu8", 128, 128, 8, 2, 128, 1, 1, 8, 0),
            )
        )
        cands.append(
            (
                "ad_iu8_128x128_w8x2_ks64_gn8",
                V3Config("ad_iu8", 128, 128, 8, 2, 64, 1, 1, 8, 0),
            )
        )
        cands.append(
            (
                "ab_iu8_64x128_w2x4_ks64_gn8",
                V3Config("ab_iu8", 64, 128, 2, 4, 64, 1, 1, 8, 0),
            )
        )
        return cands

    # M >= 512 prefill heavyweights (AB-IU4 ks128/ks64 vs AD-IU8 ks128/ks64 vs AB-IU8)
    cands.append(
        (
            "ab_iu4_64x128_w4x4_ks128_gn8",
            V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 8, 0),
        )
    )
    cands.append(
        (
            "ab_iu4_64x128_w4x4_ks128_gn4",
            V3Config("ab_iu4", 64, 128, 4, 4, 128, 1, 1, 4, 0),
        )
    )
    cands.append(
        (
            "ab_iu4_64x128_w4x4_ks64_gn8",
            V3Config("ab_iu4", 64, 128, 4, 4, 64, 1, 1, 8, 0),
        )
    )
    cands.append(
        (
            "ad_iu8_128x128_w8x2_ks128_gn8",
            V3Config("ad_iu8", 128, 128, 8, 2, 128, 1, 1, 8, 0),
        )
    )
    cands.append(
        (
            "ad_iu8_128x128_w8x2_ks128_gn4",
            V3Config("ad_iu8", 128, 128, 8, 2, 128, 1, 1, 4, 0),
        )
    )
    cands.append(
        (
            "ad_iu8_128x128_w8x2_ks64_gn8",
            V3Config("ad_iu8", 128, 128, 8, 2, 64, 1, 1, 8, 0),
        )
    )
    cands.append(
        (
            "ab_iu8_64x128_w2x4_ks64_gn8",
            V3Config("ab_iu8", 64, 128, 2, 4, 64, 1, 1, 8, 0),
        )
    )
    return cands


# ============================================================================
# Public Entrypoint & Zero-Late-JIT Warmup
# ============================================================================


def w4a8_v3(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: V3Config | None = None,
    *,
    _strip_barrier: bool = False,
) -> torch.Tensor:
    """Execute RDNA 4 (`gfx1201`) Native FlyDSL W4A8 v3 matmul."""
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    cfg = _clamp_split_k(config or pick_v3_config(m, n, k), k)
    g = k // GROUP
    segs = g // segment_groups(g)
    stream = torch.cuda.current_stream()

    qx_i32 = qx.view(-1).view(torch.int32)
    sx_i32 = sx.view(-1)
    qw_i32 = qw.view(-1).view(torch.int32)

    if cfg.family == "stream":
        grid_n = -(-n // cfg.bn)
        grid_m = -(-m // cfg.bm)
        is_dot = cfg.bm < 16
        ws_arg = ws.view(-1) if is_dot else ws.view(-1).view(torch.int32)
        off_arg = off.view(-1) if is_dot else off.view(-1).view(torch.int32)
        if cfg.split_k == 1:
            out_arg = out.view(-1) if is_dot else out.view(-1).view(torch.int32)
            _build_v3_stream(k, cfg, _strip_barrier=_strip_barrier)(
                qx_i32,
                xs,
                sx_i32,
                qw_i32,
                ws_arg,
                off_arg,
                out_arg,
                m,
                n,
                grid_n,
                grid_m,
                stream,
            )
            return out
        parts = qx.new_empty((segs, m, n), dtype=torch.float32)
        _build_v3_stream(k, cfg, _strip_barrier=_strip_barrier)(
            qx_i32,
            xs,
            sx_i32,
            qw_i32,
            ws_arg,
            off_arg,
            parts.view(-1),
            m,
            n,
            grid_n,
            grid_m,
            stream,
        )
        chunks = m * (n // 8)
        _build_reduce_segs(segs)(
            parts.view(-1).view(torch.int32),
            xs,
            out.view(-1).view(torch.int32),
            m,
            n,
            -(-chunks // 256),
            stream,
        )
        return out

    builder = {
        "ab_iu4": _build_v3_ab_iu4,
        "ad_iu8": _build_v3_ad_iu8,
        "ab_iu8": _build_v3_ab_iu8,
    }[cfg.family]
    grid_m = -(-m // cfg.bm)
    grid_n = -(-n // cfg.bn)
    ws_i32 = ws.view(-1).view(torch.int32)
    off_i32 = off.view(-1).view(torch.int32)

    if cfg.split_k == 1:
        builder(k, cfg, _strip_barrier=_strip_barrier)(
            qx_i32,
            xs,
            sx_i32,
            qw_i32,
            ws_i32,
            off_i32,
            out.view(-1).view(torch.int32),
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
        return out

    parts = qx.new_empty((segs, m, n), dtype=torch.float32)
    builder(k, cfg, _strip_barrier=_strip_barrier)(
        qx_i32,
        xs,
        sx_i32,
        qw_i32,
        ws_i32,
        off_i32,
        parts.view(-1),
        m,
        n,
        grid_m,
        grid_n,
        stream,
    )
    chunks = m * (n // 8)
    _build_reduce_segs(segs)(
        parts.view(-1).view(torch.int32),
        xs,
        out.view(-1).view(torch.int32),
        m,
        n,
        -(-chunks // 256),
        stream,
    )
    return out


_WARMUP_ROWS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048)


# TP1 cold-ring sweep winners, with a non-split-K AR down tile for parity.
_TP1_PINNED_TILES = {
    (1, 6656, 4096): "stream_r1_n16_wk2",
    (1, 6656, 19968): "stream_r1_n32_wk1",
    (1, 8704, 6656): "stream_r1_n32_wk2",
    (1, 39936, 6656): "stream_r1_n32_wk1",
    (2, 6656, 4096): "stream_r2_n16_wk2",
    (2, 6656, 19968): "stream_r2_n16_wk1",
    (2, 8704, 6656): "stream_r2_n16_wk1",
    (16, 6656, 19968): "stream_r16_n32_wk3",
    (16, 8704, 6656): "stream_r16_n32_wk2",
    (16, 39936, 6656): "stream_r16_n64_wk1",
    (32, 8704, 6656): "stream_r32_n32_wk1",
    (32, 39936, 6656): "stream_r32_n32_wk1",
    (32, 202048, 6656): "ab_iu4_32x128_w2x4_ks64_sk1",
    (64, 8704, 6656): "default",
    (64, 39936, 6656): "ab_iu4_64x128_w4x4_ks128_gn8",
    (64, 202048, 6656): "ab_iu4_64x128_w4x4_ks128_gn8",
    (128, 202048, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
    (256, 202048, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
    (512, 6656, 4096): "ad_iu8_128x128_w8x2_ks128_gn8",
    (512, 6656, 19968): "ad_iu8_128x128_w8x2_ks128_gn8",
    (512, 8704, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
    (512, 39936, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
    (512, 202048, 6656): "ad_iu8_128x128_w8x2_ks128_gn4",
    (1024, 6656, 19968): "ad_iu8_128x128_w8x2_ks128_gn8",
    (1024, 39936, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
    (1024, 202048, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
    (2048, 6656, 4096): "ad_iu8_128x128_w8x2_ks128_gn8",
    (2048, 6656, 19968): "ad_iu8_128x128_w8x2_ks128_gn4",
    (2048, 39936, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
    (2048, 202048, 6656): "ad_iu8_128x128_w8x2_ks128_gn8",
}


def _tp1_pin_bucket(rows: int) -> int:
    # Reuse the winning tile only within its measured upper endpoint.
    if 48 <= rows <= 64:
        return 64
    if 385 <= rows <= 2048:
        for upper in (512, 1024, 2048):
            if rows <= upper:
                return upper
    return rows


def pinned_v3_config(rows: int, n: int, k: int) -> V3Config | None:
    if rows < 48:
        return None
    return _pinned_v3_config_for_bucket(_tp1_pin_bucket(rows), n, k)


@functools.cache
def _pinned_v3_config_for_bucket(bucket: int, n: int, k: int) -> V3Config | None:
    name = _TP1_PINNED_TILES.get((bucket, n, k))
    if name is None:
        return None
    if name == "default":
        return pick_v3_config(bucket, n, k)
    return dict(get_sweep_configs(bucket, n, k))[name]


def warm_up_pinned_v3(qw, ws, off) -> None:
    from . import int4_rdna4

    n, k = ws.shape[0], qw.shape[1] * 2
    for rows, tile_n, tile_k in _TP1_PINNED_TILES:
        if rows >= 48 and (n, k) == (tile_n, tile_k):
            x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
            w4a8_v3(
                *int4_rdna4.act_quant(x),
                qw,
                ws,
                off,
                config=pinned_v3_config(rows, n, k),
            )


def warm_up_v3(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile EVERY reachable V3 kernel + reducer for this packed `(N, K)` layer."""
    n, k = ws.shape[0], qw.shape[1] * 2
    from . import int4_rdna4

    cfgs: list[V3Config] = []
    seen: set[V3Config] = set()
    for rows in _WARMUP_ROWS:
        cfg = pick_v3_config(rows, n, k)
        if cfg not in seen:
            seen.add(cfg)
            cfgs.append(cfg)
    x = torch.zeros((16, k), dtype=torch.bfloat16, device=qw.device)
    qx, xs, sx = int4_rdna4.act_quant(x)
    for cfg in cfgs:
        w4a8_v3(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_v3_pins(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Warm the measured TP2 routes at their exact row counts."""
    from . import int4_rdna4
    from .int4_rdna4_v3_tp2_winners import TP2_WINNERS

    n, k = ws.shape[0], qw.shape[1] * 2
    for (rows, pin_n, pin_k), config in TP2_WINNERS.items():
        if (n, k) == (pin_n, pin_k):
            x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
            w4a8_v3(*int4_rdna4.act_quant(x), qw, ws, off, config=config)
