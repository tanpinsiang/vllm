# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-TOPS Native FlyDSL Paired-`iu4` Fused Gate+Up+SwiGLU+ActQuant for RDNA 4
(`gfx1201`).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3=1` (default OFF).
100% native FlyDSL 0.5.5 compatible (strictly `<= 4`-dword / 128-bit
`s_buffer_load(..., count=1|4)` — ZERO `s_load_b256`, ZERO HIP/C++, ZERO Triton,
ZERO weight repacking), preserving the exact `fractional_q4` integer contract
(`GROUP=256`, untouched `int4_rdna4.pack()` layout, exact segmented FP32
reduction order, exact BF16 SwiGLU rounding for both `single_round=False|True`,
and exact IEEE-754 FP32 division + `v_rndne_f32` quantization -> `diff_bytes == 0`
vs `int4_rdna4.w4a8() + fuse_mlp` across BOTH TP1 `N=39936` and TP2 `N=19968`,
`K=6656`, BOTH `parallel=False` and `parallel=True`).

Architecture — Three Orthogonal Paired-`(gate, up)` `v_wmma_i32_16x16x32_iu4` Families:
1. **`bl_iu4` (Flagship Large-M, `M >= 96..2048`):**
   - Full-`K=256` double-buffered B-LDS (ONLY **1 barrier per `K=256` group**!),
     paired `[gate, up]` adjacent in LDS (`1× ds_load_2addr_b64` fetches BOTH
     `wg` and `wu`), single-accumulator `MAGIC_BITS` (`acc << 4 + 0x4B400000`,
     eliminating `acc_hi/acc_lo` VGPR doubling and `v_cvt_f32_i32` on dots!),
     direct coalesced `buffer_load_b128` (`K=64` per load) from pre-split nibble
     planes `qp`, `0` weight unpack VALUs, `0` `v_permlanex16_b32`, `0` K-loop
     `s_wait_loadcnt 0x0`, and `0` epilogue `h_out` LDS (direct `global_store_b128`
     from A/B-swapped `gfx1201` WMMA registers!).
2. **`reg_iu4` (0-LDS, 0-Barrier K-loop Register-Streamed Paired `iu4`):**
   - RDNA4 (`16x16x32_iu4`, `2×` wider K than RDNA3.5) register-streamed paired
     `(gate, up)` kernel consuming `qp` (`b128`) and raw `qw` (`b64`, 100%
     coalesced 256B blocks) directly into registers with `0` K-loop LDS, `0`
     K-loop barriers, `0` K-loop `s_wait_loadcnt 0x0`, single-accumulator
     `MAGIC_BITS`, and direct `global_store_b128` epilogue.
3. **`ab_iu4` (Zero-Preprocess Double-Buffered A+B LDS Paired `iu4`):**
   - Consumes raw `qx [M, K]` directly (ZERO `planes` kernel launch — ideal for
     `M=32..64` latency-sensitive `c16` decoding!), sharing nibble-split `A`
     across BOTH `gate` and `up` and all `waves_n` waves, `<= 96` VGPRs
     (`16` w/SIMD) at `TM=1` (`4-5` WGs/WGP!), `0` weight unpack, `0`
     `v_permlanex16_b32`, `0` K-loop `s_wait_loadcnt 0x0`, and direct
     `global_store_b128` epilogue.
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
# Exact IEEE-754 integer-to-FP32 magic bias: 1.5 * 2^23 = 12582912.0 (0x4B400000).
# For every signed integer `dot` in [-487680, +487680] (max |dot| over K=256 of
# INT8[-127..127] * UINT4[0..15]), bitcast_f32(0x4B400000 + dot) - 12582912.0f
# is 100% bit-exact to `sitofp(dot)`.
_MAGIC_BITS = 0x4B400000
_MAGIC_F32 = 12582912.0


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


def _i32(value):
    return fx.Int32(value).ir_value()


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


def _store(ptr, offset, words, width: int = 4, soffset=0):
    vec = fx.Vector.from_elements(words, fx.Int32)
    name = f"v{width}i32"
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(0),
    ]
    llvm.call_intrinsic(None, f"llvm.amdgcn.raw.ptr.buffer.store.{name}", args, [], [])


def _sload4(ptr, offset):
    """Wave-uniform 16-byte `s_buffer_load_b128` (4 dwords, FlyDSL 0.5.5 native)."""
    return fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)


def _sload1(ptr, offset):
    """Wave-uniform 4-byte `s_buffer_load_b32` (1 dword, FlyDSL 0.5.5 native)."""
    return fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=1)


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _maxnum(a, b):
    return fx.Float32(
        llvm.intr_maxnum(fx.Float32(a).ir_value(), fx.Float32(b).ir_value())
    )


def _minnum(a, b):
    return fx.Float32(
        llvm.intr_minnum(fx.Float32(a).ir_value(), fx.Float32(b).ir_value())
    )


def _fabs(a):
    return fx.Float32(llvm.intr_fabs(fx.Float32(a).ir_value()))


def _bf16_f32(val):
    bf = llvm.fptrunc(ir.BF16Type.get(), fx.Float32(val).ir_value())
    return fx.Float32(llvm.fpext(ir.F32Type.get(), bf))


def _swiglu_bf16(g_acc, u_acc, scale, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna4.w4a8()` + `fuse_mlp`."""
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


def _unpack_f16_pair(word):
    """Unpack 2 packed FP16 values in an i32 into `(lo_f32, hi_f32)`."""
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _wmma_iu4(a, b, acc, sign_a: bool, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v, b_v = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=sign_a, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _nibbles(words):
    """16 INT8 values (4 i32) -> high (signed nibble) and low
    (unsigned nibble) planes.
    """
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


def _if_then(cond, fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([])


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


def _load_tile_factors_b128(fp, zp, f_dw_base, g_f_dw):
    """Load 16 FP16 `ws` and 16 FP16 `off` via strictly 128-bit `s_buffer_load`."""
    f_dw = _uniform(f_dw_base + g_f_dw)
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


def _epilogue_swiglu_direct(
    hp,
    peak_p,
    xs,
    peak_lds_i32,
    res_g,
    res_u,
    row0,
    wm,
    wn,
    out_tile0,
    n_block,
    m,
    half_n,
    grid_n,
    tile_ok,
    TM: int,
    waves_m: int,
    waves_n: int,
    HAS_TOTAL: bool,
    single_round: bool,
    _strip_barrier: bool = False,
):
    """Direct register->global coalesced `global_store_b128` BF16 SwiGLU epilogue.

    Because A/B-swapped `v_wmma_i32_16x16x32_iu4` on `gfx1201` gives each lane
    `(pos = lane % 16, half = lane // 16)` ONE row `pos` and 8 CONTIGUOUS output
    columns `half * 8 .. half * 8 + 7`, `h_out` writes directly via 16-byte
    `global_store_b128` with ZERO epilogue `h_out` LDS! Only tiny cross-wave
    row peaks (`BM * waves_n * 4` bytes) touch LDS.
    """
    ep_lane = _lane_id()
    ep_pos = ep_lane & 15
    ep_half = ep_lane >> 4
    BM_WAVE = 16 * TM
    n_half_dw = fx.Int64(half_n // 2)
    grid_n_i64 = fx.Int64(grid_n)
    col0 = (out_tile0 + wn) * 16 + ep_half * 8
    col0_dw = fx.Int64(col0 // 2)
    wm_peak_off = wm * (BM_WAVE * waves_n)

    for b in range_constexpr(TM):
        r_in_wave = b * 16 + ep_pos
        row = row0 + wm * BM_WAVE + r_in_wave
        row_valid = row < m
        row_safe = row_valid.select(row, fx.Int32(0))
        scale = fx.Float32(xs[row_safe])
        row_peak = fx.Float32(0.0)
        words = []
        for e in range_constexpr(4):
            g0 = fx.Float32(res_g[b * 8 + 2 * e])
            g1 = fx.Float32(res_g[b * 8 + 2 * e + 1])
            u0 = fx.Float32(res_u[b * 8 + 2 * e])
            u1 = fx.Float32(res_u[b * 8 + 2 * e + 1])
            if const_expr(not HAS_TOTAL):
                g0 = fx.Float32(0.0) + g0
                g1 = fx.Float32(0.0) + g1
                u0 = fx.Float32(0.0) + u0
                u1 = fx.Float32(0.0) + u1
            h0_raw, h0_f32 = _swiglu_bf16(g0, u0, scale, single_round)
            h1_raw, h1_f32 = _swiglu_bf16(g1, u1, scale, single_round)
            row_peak = _maxnum(row_peak, _fabs(h0_f32))
            row_peak = _maxnum(row_peak, _fabs(h1_f32))
            words.append(_bf16_pair_raw(h0_raw, h1_raw))

        def _do_store(row=row, words=words):
            fx.ptr_store(
                fx.Vector.from_elements(words, fx.Int32),
                hp + (fx.Int64(row) * n_half_dw + col0_dw),
            )

        _if_then(row_valid & tile_ok, _do_store)

        # 1-shuffle reduction across the 2 halves of this 16-col output tile.
        peer = fx.gpu.shuffle_xor(row_peak, 16, 32)
        row_peak = _maxnum(row_peak, peer)
        row_peak = tile_ok.select(row_peak, fx.Float32(0.0))

        def _store_pk(r_in_wave=r_in_wave, row_peak=row_peak):
            fx.ptr_store(
                row_peak.bitcast(fx.Int32),
                peak_lds_i32 + (wm_peak_off + r_in_wave * waves_n + wn),
            )

        _if_then(ep_half == 0, _store_pk)

    if const_expr(not _strip_barrier):
        _barrier()

    # Wave `wn == 0` of each `wm` reduces across `waves_n` and emits `peaks[row,
    # n_block]`.
    def _reduce_peaks():
        for r_pass in range_constexpr((BM_WAVE + 31) // 32):
            lr = ep_lane + r_pass * 32

            def _do_lr(lr=lr):
                out_row = row0 + wm * BM_WAVE + lr

                def _do_row(out_row=out_row, lr=lr):
                    base_idx = wm_peak_off + lr * waves_n
                    p_val = fx.Int32(
                        fx.ptr_load(peak_lds_i32 + base_idx, result_type=fx.Int32)
                    ).bitcast(fx.Float32)
                    for w_i in range_constexpr(1, waves_n):
                        other = fx.Int32(
                            fx.ptr_load(
                                peak_lds_i32 + (base_idx + w_i), result_type=fx.Int32
                            )
                        ).bitcast(fx.Float32)
                        p_val = _maxnum(p_val, other)
                    fx.ptr_store(
                        p_val,
                        peak_p + (fx.Int64(out_row) * grid_n_i64 + fx.Int64(n_block)),
                    )

                _if_then(out_row < m, _do_row)

            if const_expr((r_pass + 1) * 32 <= BM_WAVE):
                _do_lr()
            else:
                _if_then(lr < BM_WAVE, _do_lr)

    _if_then(wn == 0, _reduce_peaks)


# ============================================================================
# Unified Configuration & Range-Bucketed Dispatch
# ============================================================================


@dataclass(frozen=True)
class IU4SwiGLUConfig:
    """Schedule descriptor across all three native FlyDSL paired-`iu4` families."""

    family: str  # "bl_iu4" | "reg_iu4" | "ab_iu4"
    bm: int
    bn_out: int
    waves_m: int
    waves_n: int
    k_stage: int = 256  # 256 for bl_iu4, 64 for reg_iu4, 64|128 for ab_iu4
    group_n: int = 8
    hint: int = 0


# Clean, comprehensive sweep covering ALL 3 orthogonal paired-`iu4` families!
SWEEP_CONFIGS: tuple[tuple[str, IU4SwiGLUConfig], ...] = (
    # Family 1: `bl_iu4` — Full-K256 double-buffered B-LDS + direct `qp` b128 (1 bar/G!)
    ("bl_iu4_128x64_w4x4_gn8", IU4SwiGLUConfig("bl_iu4", 128, 64, 4, 4, 256, 8, 0)),
    ("bl_iu4_128x64_w4x4_gn4", IU4SwiGLUConfig("bl_iu4", 128, 64, 4, 4, 256, 4, 0)),
    ("bl_iu4_128x64_w2x4_gn8", IU4SwiGLUConfig("bl_iu4", 128, 64, 2, 4, 256, 8, 0)),
    ("bl_iu4_128x32_w4x2_gn8", IU4SwiGLUConfig("bl_iu4", 128, 32, 4, 2, 256, 8, 0)),
    ("bl_iu4_64x64_w2x4_gn8", IU4SwiGLUConfig("bl_iu4", 64, 64, 2, 4, 256, 8, 0)),
    ("bl_iu4_64x64_w1x4_gn8", IU4SwiGLUConfig("bl_iu4", 64, 64, 1, 4, 256, 8, 0)),
    ("bl_iu4_64x32_w2x2_gn4", IU4SwiGLUConfig("bl_iu4", 64, 32, 2, 2, 256, 4, 0)),
    ("bl_iu4_48x64_w1x4_gn4", IU4SwiGLUConfig("bl_iu4", 48, 64, 1, 4, 256, 4, 0)),
    ("bl_iu4_32x64_w1x4_gn4", IU4SwiGLUConfig("bl_iu4", 32, 64, 1, 4, 256, 4, 0)),
    # Family 2: `reg_iu4` — 0-LDS, 0-barrier K-loop register-streamed paired `iu4`
    ("reg_iu4_32x64_w1x4_gn4", IU4SwiGLUConfig("reg_iu4", 32, 64, 1, 4, 64, 4, 0)),
    ("reg_iu4_48x64_w1x4_gn4", IU4SwiGLUConfig("reg_iu4", 48, 64, 1, 4, 64, 4, 0)),
    ("reg_iu4_64x64_w1x4_gn8", IU4SwiGLUConfig("reg_iu4", 64, 64, 1, 4, 64, 8, 0)),
    ("reg_iu4_64x64_w2x4_gn8", IU4SwiGLUConfig("reg_iu4", 64, 64, 2, 4, 64, 8, 0)),
    ("reg_iu4_128x64_w2x4_gn8", IU4SwiGLUConfig("reg_iu4", 128, 64, 2, 4, 64, 8, 0)),
    ("reg_iu4_128x64_w4x4_gn8", IU4SwiGLUConfig("reg_iu4", 128, 64, 4, 4, 64, 8, 0)),
    ("reg_iu4_64x128_w1x8_gn4", IU4SwiGLUConfig("reg_iu4", 64, 128, 1, 8, 64, 4, 0)),
    # Family 3: `ab_iu4` — Zero-preprocess double-buffered A+B LDS paired `iu4`
    ("ab_iu4_32x64_w2x4_ks64_gn4", IU4SwiGLUConfig("ab_iu4", 32, 64, 2, 4, 64, 4, 0)),
    ("ab_iu4_64x64_w4x4_ks64_gn4", IU4SwiGLUConfig("ab_iu4", 64, 64, 4, 4, 64, 4, 0)),
    ("ab_iu4_64x64_w4x4_ks128_gn8", IU4SwiGLUConfig("ab_iu4", 64, 64, 4, 4, 128, 8, 0)),
    ("ab_iu4_64x64_w2x4_ks64_gn8", IU4SwiGLUConfig("ab_iu4", 64, 64, 2, 4, 64, 8, 0)),
    ("ab_iu4_128x64_w4x4_ks64_gn8", IU4SwiGLUConfig("ab_iu4", 128, 64, 4, 4, 64, 8, 0)),
)


def _m_bucket(m: int) -> int:
    """Deterministic range-bucketed M selector (ZERO exact-only gaps!)."""
    if m <= 40:
        return 32
    if m <= 56:
        return 48
    if m <= 80:
        return 64
    if m <= 112:
        return 96
    if m <= 192:
        return 128
    if m <= 384:
        return 256
    return 512


def _default_iu4_swiglu_config(m: int, n: int, k: int) -> IU4SwiGLUConfig | None:
    """Range-bucketed default schedule for TP1 (`N=39936`) & TP2 (`N=19968`) `M >= 32`.

    Covers EVERY `M >= 32` using only 4 unique compiled kernels per `(N, K)`,
    guaranteeing `0` late JIT across all batch/chunk sizes `M = 32..2048+`.
    """
    if m < 32 or n <= 0 or n % (2 * GROUP) != 0 or k <= 0 or k % GROUP != 0:
        return None
    bucket = _m_bucket(m)
    is_tp2 = (n // 2) <= 9984
    gn_large = 4 if is_tp2 else 8

    if bucket == 32:
        # M=32..40: zero-preprocess ab_iu4 (<=96 VGPR 16w/SIMD, 12 KiB LDS = 5 WG/WGP!)
        return IU4SwiGLUConfig("ab_iu4", 32, 64, 2, 4, 64, 4, 0)
    if bucket == 48:
        # M=41..56 (c16 3-tok/req): zero-preprocess ab_iu4 64x64 (<=96 VGPR, 4 WG/WGP!)
        return IU4SwiGLUConfig("ab_iu4", 64, 64, 4, 4, 64, 4, 0)
    if bucket == 64:
        # M=57..80 (c16 4-tok/req): zero-preprocess ab_iu4 64x64 (<=96 VGPR, 4 WG/WGP!)
        return IU4SwiGLUConfig("ab_iu4", 64, 64, 4, 4, 64, 4, 0)
    if bucket == 96:
        # M=81..112 (c16/c32): bl_iu4 48x64 (TM=3 -> 96 WMMAs/wave, exact 2*48=96!)
        return IU4SwiGLUConfig("bl_iu4", 48, 64, 1, 4, 256, 4, 0)
    if bucket == 128:
        # M=113..192 (c32): bl_iu4 128x64 (TM=2, 64 WMMAs/w, 1 bar/G, 32w/WGP!)
        return IU4SwiGLUConfig("bl_iu4", 128, 64, 4, 4, 256, gn_large, 0)
    # M=193..2048+ (c64 & 2K..128K prefill): flagship bl_iu4 128x64 w4x4 (1 bar/G,
    # 2x weight reuse via BM=128, 32w/WGP, 0 unpack, 0 lc0, 0 epilogue h_out LDS!)
    return IU4SwiGLUConfig("bl_iu4", 128, 64, 4, 4, 256, gn_large, 0)


# TP2 gfx1201 intervals qualified at their boundaries and profiled shapes.
_TP2_IU4_SWIGLU_V3_RANGES = (
    (49, 80, "reg_iu4_32x64_w1x4_gn4"),
    (81, 112, "reg_iu4_48x64_w1x4_gn4"),
    (113, 192, "bl_iu4_128x32_w4x2_gn8"),
    (384, 768, "reg_iu4_128x64_w2x4_gn8"),
    (769, 8192, "bl_iu4_128x64_w2x4_gn8"),
)
_IU4_SWIGLU_BY_NAME = dict(SWEEP_CONFIGS)


def pick_iu4_swiglu_config(m: int, n: int, k: int) -> IU4SwiGLUConfig | None:
    if (n, k) != (19968, 6656):
        return _default_iu4_swiglu_config(m, n, k)
    for first, last, tile in _TP2_IU4_SWIGLU_V3_RANGES:
        if first <= m <= last:
            return _IU4_SWIGLU_BY_NAME[tile]
    return None


def get_sweep_configs(m: int, n: int, k: int) -> list[tuple[str, IU4SwiGLUConfig]]:
    """Return valid sweep candidates for `(m, n, k)` across all 3 families."""
    if m < 32 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return []
    out: list[tuple[str, IU4SwiGLUConfig]] = []
    for name, cfg in SWEEP_CONFIGS:
        # Avoid degenerate grids where bm >> m (e.g. bm=128 at m=32 wastes 75% work)
        if cfg.bm > max(64, 2 * m):
            continue
        out.append((name, cfg))
    return out


# ============================================================================
# Shared Helper Kernel 1: Zero-LDS, Zero-Barrier `b128` Nibble-Plane Splitter
# ============================================================================


@functools.cache
def _build_split_planes(K: int):
    """Split INT8 `qx [M, K]` -> `qp [M_tiles16, G, 2 planes, 4 k64_pairs, 32, 4 dw]`.

    0 LDS, 0 barriers, 0 loops, 100% coalesced `buffer_load_b128` ->
    `buffer_store_b128` (`512` bytes per wave). `grid = (M_tiles16, G)`,
    `block = (128,)` (4 waves, one per `k64_pair = 0..3`).
    """
    G = K // GROUP
    THREADS = 128

    @flyc.kernel(
        name=f"glimmer_iu4_sw_planes_k{K}",
        known_block_size=[THREADS, 1, 1],
    )
    def glimmer_iu4_sw_planes(qx: fx.Tensor, qp: fx.Tensor, m: fx.Int32):
        xp, qpp = _buffers(qx, qp)
        m_tile = _uniform(fx.block_idx.x)
        g = _uniform(fx.block_idx.y)
        tid = fx.thread_idx.x
        p = _uniform(tid >> 5)  # k64 pair 0..3
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4

        row = m_tile * 16 + pos
        row_safe = (row < m).select(row, fx.Int32(0))
        src_voff = row_safe * K + half * 16
        src_soff0 = _uniform(g * GROUP + p * 64)
        src_soff1 = _uniform(src_soff0 + 32)

        v0 = _load(xp, src_voff, width=4, soffset=src_soff0)
        v1 = _load(xp, src_voff, width=4, soffset=src_soff1)

        hi0, lo0 = _nibbles([fx.Int32(v0[i]) for i in range_constexpr(4)])
        hi1, lo1 = _nibbles([fx.Int32(v1[i]) for i in range_constexpr(4)])

        dst_voff = lane << 4
        base_soff = _uniform((m_tile * G + g) * 4096)
        hi_soff = _uniform(base_soff + p * 512)
        lo_soff = _uniform(base_soff + (4 + p) * 512)

        _store(qpp, dst_voff, hi0 + hi1, width=4, soffset=hi_soff)
        _store(qpp, dst_voff, lo0 + lo1, width=4, soffset=lo_soff)

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        qp: fx.Tensor,
        m: fx.Int32,
        m_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_iu4_sw_planes(qx, qp, m).launch(
            grid=(m_tiles, G), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def split_act_planes(qx: torch.Tensor) -> torch.Tensor:
    """Split INT8 `qx [M, K]` into `v_wmma_i32_16x16x32_iu4` nibble planes `qp`."""
    m, k = qx.shape
    m_tiles = (m + 15) // 16
    qp = qx.new_empty((m_tiles, 16 * k), dtype=torch.int8)
    if m == 0:
        return qp
    _build_split_planes(k)(
        qx.reshape(-1).view(torch.int32),
        qp.view(-1).view(torch.int32),
        m,
        m_tiles,
        torch.cuda.current_stream(),
    )
    return qp


# ============================================================================
# Family 1: `bl_iu4` — Full-K256 Double-Buffered B-LDS + Direct `qp` `b128`
# ============================================================================


@functools.cache
def _build_bl_iu4_swiglu(
    K: int,
    cfg: IU4SwiGLUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """Full-`K=256` double-buffered B-LDS paired-`iu4` fused SwiGLU kernel.

    - ONLY **1 `_barrier()` per `K=256` group** (`26` barriers for `K=6656`!).
    - `B` (`gate` + `up`) loaded from memory ONCE per `K=256` group via coalesced
      `512B` `buffer_load_b128` -> `ds_store_2addr_b64`, then read via single
      `ds_load_2addr_b64` fetching BOTH `wg` and `wu` for both nibble planes!
    - `A` (`qp`) loaded directly via coalesced `512B` `buffer_load_b128` (`K=64`
      per load) with strict FIFO prefetch (`0` K-loop `s_wait_loadcnt 0x0`!).
    - Single accumulator (`(acc << 4) + _MAGIC_BITS`), `0` `v_cvt_f32_i32` on dots,
      `0` weight unpack VALUs, `0` `v_permlanex16`, strictly `<= 128-bit`
      `s_buffer_load(..., count=4)` factors, direct `global_store_b128` epilogue!
    """
    assert cfg.family == "bl_iu4"
    bm, bn_out = cfg.bm, cfg.bn_out
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    group_n, hint = cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bm % (16 * waves_m) == 0 and bn_out % 32 == 0
    BN_OUT_STRIPS = bn_out // 32
    BN_OUT_TILES = bn_out // 16
    assert waves_n == BN_OUT_TILES
    TM = bm // (16 * waves_m)
    assert TM in (1, 2, 3, 4)

    # B LDS per buffer: [BN_OUT_TILES, 8 b32, 2 (gate/up), 32 lanes, 2 dw]
    # = BN_OUT_TILES * 1024 dwords (`bn_out=64` -> 4096 dw = 16 KiB/buf -> 32 KiB
    # total).
    B_UNITS = 2 * BN_OUT_STRIPS * 8  # 512B weight blocks per K=256 group
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    STAGE_DW = BN_OUT_TILES * 1024
    PEAK_DW = bm * waves_n
    LDS_DW = max(2 * STAGE_DW, PEAK_DW)
    CELLS = TM * 8
    HAS_TOTAL = SEGS > 1

    sr_tag = "sr1" if single_round else "sr0"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    kname = (
        f"glimmer_iu4_sw_bl_k{K}_{bm}x{bn_out}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_h{hint}_{sr_tag}{bar_tag}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_iu4_sw_bl(
        qp: fx.Tensor,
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
        qpp, sp, wp, fp, zp = _buffers(qp, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = _lane_id()
        pos = lane & 15

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)

        row0 = _uniform(m_block * bm)
        out_tile0 = _uniform(n_block * BN_OUT_TILES)
        out_strip0 = _uniform(n_block * BN_OUT_STRIPS)
        half_n = _uniform(n >> 1)
        half_tiles16 = _uniform(n >> 5)
        half_strips32 = _uniform(n >> 6)
        last_m_tile = _uniform(((m + 15) >> 4) - 1)

        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        m_tile_base = _uniform(m_block * (waves_m * TM) + wm * TM)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_m_tile(t):
            return _uniform((t < last_m_tile).select(t, last_m_tile))

        def clamp_strip(s):
            return _uniform((s < half_strips32).select(s, fx.Int32(0)))

        # Precompute wave-uniform SGPR offsets for `qp` and `qw`, plus `TM` sx VGPRs.
        qp_soffs = [
            _uniform(clamp_m_tile(m_tile_base + r) * (G * 4096))
            for r in range_constexpr(TM)
        ]
        sx_voffs = [
            clamp_m(row0 + (wm * TM + r) * 16 + pos) * (G * 4)
            for r in range_constexpr(TM)
        ]

        # B staging units (each wave owns `B_PER_WAVE` 512B blocks = `b128` loads).
        b_unit_soffs = []
        b_lds_soffs = []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave * B_PER_WAVE + c) if const_expr(B_PER_WAVE > 1) else wave
            u_is_up = _uniform(u // (BN_OUT_STRIPS * 8))
            u_rem = _uniform(u % (BN_OUT_STRIPS * 8))
            u_strip = _uniform(u_rem // 8)
            u_b32 = _uniform(u_rem % 8)
            st_base = clamp_strip(out_strip0 + u_strip)
            if const_expr(_mutant == "swap_gate_up"):
                st_actual = _uniform(st_base + (1 - u_is_up) * half_strips32)
            else:
                st_actual = _uniform(st_base + u_is_up * half_strips32)
            b_unit_soffs.append(_uniform(st_actual * (K * 16) + u_b32 * 512))
            b_lds_soffs.append(
                _uniform((u_strip * 2) * 1024 + u_b32 * 128 + u_is_up * 64)
            )

        # Factors (`ws`, `off`) SGPR base dword offsets for this wave's paired `(gate,
        # up)`.
        raw_out_tile = _uniform(out_tile0 + wn)
        tile_ok = raw_out_tile < half_tiles16
        safe_out_tile = _uniform(tile_ok.select(raw_out_tile, fx.Int32(0)))
        gate_strip = _uniform(safe_out_tile >> 1)
        sub16 = _uniform(safe_out_tile & 1)
        up_strip = _uniform(gate_strip + half_strips32)
        if const_expr(_mutant == "swap_gate_up"):
            f_dw_g = _uniform(up_strip * (G * 16) + sub16 * 8)
            f_dw_u = _uniform(gate_strip * (G * 16) + sub16 * 8)
        else:
            f_dw_g = _uniform(gate_strip * (G * 16) + sub16 * 8)
            f_dw_u = _uniform(up_strip * (G * 16) + sub16 * 8)

        b_rd_base = wn * 1024 + (lane << 1)
        voff16 = lane << 4

        hold_b = fx.make_rmem_tensor(B_PER_WAVE * 4, fx.Int32)

        def fetch_b(g_val):
            g_soff = _uniform(g_val * _CODE_BYTES)
            for c in range_constexpr(B_PER_WAVE):
                v = _load(
                    wp,
                    voff16,
                    width=4,
                    hint=hint,
                    soffset=_uniform(b_unit_soffs[c] + g_soff),
                )
                for i in range_constexpr(4):
                    hold_b[c * 4 + i] = v[i]

        def store_b(buf_off):
            bl = _lane_id()
            b_lane_dw = ((bl >> 4) << 10) + ((bl & 15) << 1)
            for c in range_constexpr(B_PER_WAVE):
                base_p = buf_off + b_lds_soffs[c] + b_lane_dw
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold_b[c * 4 + 0]), fx.Int32(hold_b[c * 4 + 1])],
                        fx.Int32,
                    ),
                    lds_i32 + base_p,
                )
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(hold_b[c * 4 + 2]), fx.Int32(hold_b[c * 4 + 3])],
                        fx.Int32,
                    ),
                    lds_i32 + (base_p + 32),
                )

        def fetch_a(g_val, plane: int, pair: int):
            a_soff = _uniform(g_val * 4096 + (plane * 4 + pair) * 512)
            return [
                _load(qpp, voff16, width=4, soffset=_uniform(qp_soffs[r] + a_soff))
                for r in range_constexpr(TM)
            ]

        def fetch_a_k32(g_val, plane: int, b32: int):
            a_soff = _uniform(g_val * 4096 + (plane * 4 + (b32 >> 1)) * 512)
            voff_b = voff16 if const_expr((b32 & 1) == 0) else (voff16 + 8)
            return [
                _load(qpp, voff_b, width=2, soffset=_uniform(qp_soffs[r] + a_soff))
                for r in range_constexpr(TM)
            ]

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def load_b_pair(cur_off, b32: int):
            base = cur_off + b_rd_base + b32 * 128
            bg = fx.ptr_load(lds_i32 + base, result_type=v2i32)
            bu = fx.ptr_load(lds_i32 + (base + 64), result_type=v2i32)
            return bg, bu

        def mma_half(a_list, b_pair, half_idx: int, signed_x: bool, acc_g, acc_u):
            bg, bu = b_pair
            wg2 = [fx.Int32(bg[0]), fx.Int32(bg[1])]
            wu2 = [fx.Int32(bu[0]), fx.Int32(bu[1])]
            o0 = half_idx * 2
            for r in range_constexpr(TM):
                av = a_list[r]
                x2 = [fx.Int32(av[o0]), fx.Int32(av[o0 + 1])]
                acc_g[r] = _wmma_iu4(wg2, x2, acc_g[r], False, signed_x)
                acc_u[r] = _wmma_iu4(wu2, x2, acc_u[r], False, signed_x)
            return acc_g, acc_u

        def mma_k32(a_list, b_pair, signed_x: bool, acc_g, acc_u):
            bg, bu = b_pair
            wg2 = [fx.Int32(bg[0]), fx.Int32(bg[1])]
            wu2 = [fx.Int32(bu[0]), fx.Int32(bu[1])]
            for r in range_constexpr(TM):
                av = a_list[r]
                x2 = [fx.Int32(av[0]), fx.Int32(av[1])]
                acc_g[r] = _wmma_iu4(wg2, x2, acc_g[r], False, signed_x)
                acc_u[r] = _wmma_iu4(wu2, x2, acc_u[r], False, signed_x)
            return acc_g, acc_u

        USE_K32_A = (TM >= 4) and (B_PER_WAVE >= 8)

        part_g = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_u = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(CELLS, fx.Float32)
            total_u = fx.make_rmem_tensor(CELLS, fx.Float32)
            total_g.fill(0)
            total_u.fill(0)

        # Prologue: load B(0) -> buf 0, barrier, then prefetch B(1) into hold_b!
        g1 = fx.Int32(1 if G > 1 else 0)
        fetch_b(fx.Int32(0))
        store_b(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        fetch_b(g1)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part_g.fill(0)
            part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_pf = _uniform((g_val + 2 < G).select(g_val + 2, fx.Int32(0)))
                buf_bit = _uniform(g_val & 1)
                cur_off = _uniform(buf_bit * STAGE_DW)
                nxt_off = _uniform((1 - buf_bit) * STAGE_DW)

                # Strict FIFO: issue a_cur(g, 0, 0) BEFORE store_b(nxt_off) so
                # store_b waits on loadcnt(TM), NEVER loadcnt(0)!
                if const_expr(USE_K32_A):
                    a_cur = fetch_a_k32(g_val, 0, 0)
                else:
                    a_cur = fetch_a(g_val, 0, 0)
                fx.rocdl.sched_barrier(0)
                store_b(nxt_off)
                fx.rocdl.sched_barrier(0)

                acc_g = [zero_v8] * TM
                acc_u = [zero_v8] * TM

                # ---- Plane 0 (signed high nibbles, K=0..255) ----
                b_cur = load_b_pair(cur_off, 0)
                if const_expr(USE_K32_A):
                    for b32 in range_constexpr(8):
                        if const_expr(b32 + 1 < 8):
                            a_nxt = fetch_a_k32(g_val, 0, b32 + 1)
                            b_nxt = load_b_pair(cur_off, b32 + 1)
                        else:
                            a_nxt = fetch_a_k32(g_val, 1, 0)
                            b_nxt = load_b_pair(cur_off, 0)
                        fx.rocdl.sched_barrier(0)
                        acc_g, acc_u = mma_k32(a_cur, b_cur, True, acc_g, acc_u)
                        fx.rocdl.sched_barrier(0)
                        a_cur, b_cur = a_nxt, b_nxt
                else:
                    for p in range_constexpr(4):
                        if const_expr(p + 1 < 4):
                            a_nxt = fetch_a(g_val, 0, p + 1)
                        else:
                            a_nxt = fetch_a(g_val, 1, 0)
                        b_nxt = load_b_pair(cur_off, 2 * p + 1)
                        fx.rocdl.sched_barrier(0)
                        acc_g, acc_u = mma_half(a_cur, b_cur, 0, True, acc_g, acc_u)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(p + 1 < 4):
                            b_cur = load_b_pair(cur_off, 2 * (p + 1))
                        else:
                            b_cur = load_b_pair(cur_off, 0)
                        fx.rocdl.sched_barrier(0)
                        acc_g, acc_u = mma_half(a_cur, b_nxt, 1, True, acc_g, acc_u)
                        fx.rocdl.sched_barrier(0)
                        a_cur = a_nxt

                # Plane switch: scale hi-nibble dot by 16 and add exact FP32 magic bias!
                # Also issue FlyDSL 0.5.5 128-bit SMEM factor loads here so kmcnt is
                # 100% hidden behind all of Plane 1 (256-512 WMMA cycles!).
                g_f_dw = _uniform(g_val * 16)
                fg = _load_tile_factors_b128(fp, zp, f_dw_g, g_f_dw)
                fu = _load_tile_factors_b128(fp, zp, f_dw_u, g_f_dw)
                for r in range_constexpr(TM):
                    acc_g[r] = fx.Vector.from_elements(
                        [
                            (fx.Int32(acc_g[r][i]) << 4) + fx.Int32(_MAGIC_BITS)
                            for i in range_constexpr(8)
                        ],
                        fx.Int32,
                    )
                    acc_u[r] = fx.Vector.from_elements(
                        [
                            (fx.Int32(acc_u[r][i]) << 4) + fx.Int32(_MAGIC_BITS)
                            for i in range_constexpr(8)
                        ],
                        fx.Int32,
                    )

                # ---- Plane 1 (unsigned low nibbles, K=0..255) ----
                sx_raw = None
                if const_expr(USE_K32_A):
                    for b32 in range_constexpr(8):
                        if const_expr(b32 + 1 < 8):
                            a_nxt = fetch_a_k32(g_val, 1, b32 + 1)
                            b_nxt = load_b_pair(cur_off, b32 + 1)
                        if const_expr(b32 == 6):
                            sx_soff = _uniform(g_val * 4)
                            sx_raw = [
                                _load(sp, sx_voffs[r], width=1, soffset=sx_soff)
                                for r in range_constexpr(TM)
                            ]
                        if const_expr(b32 == 7):
                            fetch_b(g_pf)
                        fx.rocdl.sched_barrier(0)
                        acc_g, acc_u = mma_k32(a_cur, b_cur, False, acc_g, acc_u)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(b32 + 1 < 8):
                            a_cur, b_cur = a_nxt, b_nxt
                else:
                    for p in range_constexpr(4):
                        if const_expr(p + 1 < 4):
                            a_nxt = fetch_a(g_val, 1, p + 1)
                        if const_expr(p == 2):
                            sx_soff = _uniform(g_val * 4)
                            sx_raw = [
                                _load(sp, sx_voffs[r], width=1, soffset=sx_soff)
                                for r in range_constexpr(TM)
                            ]
                        if const_expr(p == 3):
                            fetch_b(g_pf)
                        b_nxt = load_b_pair(cur_off, 2 * p + 1)
                        fx.rocdl.sched_barrier(0)
                        acc_g, acc_u = mma_half(a_cur, b_cur, 0, False, acc_g, acc_u)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(p + 1 < 4):
                            b_cur = load_b_pair(cur_off, 2 * (p + 1))
                        fx.rocdl.sched_barrier(0)
                        acc_g, acc_u = mma_half(a_cur, b_nxt, 1, False, acc_g, acc_u)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(p + 1 < 4):
                            a_cur = a_nxt

                # Group dequant (exact bitcast - _MAGIC_F32, 0 v_cvt_f32_i32 on dots!).
                # `sx_raw` waits on loadcnt(B_PER_WAVE), NEVER 0!
                dq_is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[r]).to(fx.Float32) for r in range_constexpr(TM)]
                ws_g, off_g = _select_unpack_tile_factors(*fg, dq_is_h0)
                for r in range_constexpr(TM):
                    s_r = sx_f[r]
                    for i in range_constexpr(8):
                        dg = fx.Int32(acc_g[r][i]).bitcast(fx.Float32) - fx.Float32(
                            _MAGIC_F32
                        )
                        if const_expr(_mutant == "drop_offset"):
                            val_g = dg
                        else:
                            val_g = _fma(off_g[i], s_r, dg)
                        part_g[r * 8 + i] = _fma(ws_g[i], val_g, part_g[r * 8 + i])
                fx.rocdl.sched_barrier(0)
                ws_u, off_u = _select_unpack_tile_factors(*fu, dq_is_h0)
                for r in range_constexpr(TM):
                    s_r = sx_f[r]
                    for i in range_constexpr(8):
                        du = fx.Int32(acc_u[r][i]).bitcast(fx.Float32) - fx.Float32(
                            _MAGIC_F32
                        )
                        if const_expr(_mutant == "drop_offset"):
                            val_u = du
                        else:
                            val_u = _fma(off_u[i], s_r, du)
                        part_u[r * 8 + i] = _fma(ws_u[i], val_u, part_u[r * 8 + i])
                fx.rocdl.sched_barrier(0)

                # ONLY 1 barrier per K=256 group! Syncs store_b(nxt_off) AND frees
                # cur_off.
                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total_g[c] = fx.Float32(total_g[c]) + fx.Float32(part_g[c])
                    total_u[c] = fx.Float32(total_u[c]) + fx.Float32(part_u[c])

        res_g = total_g if const_expr(HAS_TOTAL) else part_g
        res_u = total_u if const_expr(HAS_TOTAL) else part_u
        _epilogue_swiglu_direct(
            hp,
            peak_p,
            xs,
            lds_i32,
            res_g,
            res_u,
            row0,
            wm,
            wn,
            out_tile0,
            n_block,
            m,
            half_n,
            grid_n,
            tile_ok,
            TM,
            waves_m,
            waves_n,
            HAS_TOTAL,
            single_round,
            _strip_barrier=_strip_barrier,
        )

    @flyc.jit
    def launch(
        qp: fx.Tensor,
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
        glimmer_iu4_sw_bl(
            qp, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 2: `reg_iu4` — 0-LDS, 0-Barrier K-Loop Register-Streamed Paired `iu4`
# ============================================================================


@functools.cache
def _build_reg_iu4_swiglu(
    K: int,
    cfg: IU4SwiGLUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """0-LDS, 0-barrier K-loop register-streamed A/B-swapped paired `iu4` kernel.

    - Streams `qp` (`buffer_load_b128`, `K=64` per load) and paired `(wg, wu)`
      (`buffer_load_b64`, 256B 100% coalesced per `K=32` block) directly into
      registers with software prefetch (`lead = 1` `K=64` stage).
    - `0` K-loop LDS, `0` K-loop barriers, `0` K-loop `s_wait_loadcnt 0x0`,
      `0` weight unpack VALUs, `0` `v_permlanex16`, single-accumulator `MAGIC_BITS`,
      strictly `<= 128-bit` `s_buffer_load(..., count=4)` factors, direct
      `global_store_b128` epilogue!
    """
    assert cfg.family == "reg_iu4"
    bm, bn_out = cfg.bm, cfg.bn_out
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    group_n, hint = cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bm % (16 * waves_m) == 0 and bn_out % 32 == 0
    BN_OUT_TILES = bn_out // 16
    assert waves_n == BN_OUT_TILES
    TM = bm // (16 * waves_m)
    assert TM in (1, 2, 3, 4)

    # Epilogue-only tiny peak LDS (`<= 4 KiB`!), ZERO K-loop LDS!
    PEAK_DW = bm * waves_n
    CELLS = TM * 8
    HAS_TOTAL = SEGS > 1

    sr_tag = "sr1" if single_round else "sr0"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    kname = (
        f"glimmer_iu4_sw_reg_k{K}_{bm}x{bn_out}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_h{hint}_{sr_tag}{bar_tag}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_iu4_sw_reg(
        qp: fx.Tensor,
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
        qpp, sp, wp, fp, zp = _buffers(qp, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, PEAK_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)

        row0 = _uniform(m_block * bm)
        out_tile0 = _uniform(n_block * BN_OUT_TILES)
        half_n = _uniform(n >> 1)
        half_tiles16 = _uniform(n >> 5)
        half_strips32 = _uniform(n >> 6)
        last_m_tile = _uniform(((m + 15) >> 4) - 1)

        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        m_tile_base = _uniform(m_block * (waves_m * TM) + wm * TM)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_m_tile(t):
            return _uniform((t < last_m_tile).select(t, last_m_tile))

        qp_soffs = [
            _uniform(clamp_m_tile(m_tile_base + r) * (G * 4096))
            for r in range_constexpr(TM)
        ]
        sx_voffs = [
            clamp_m(row0 + (wm * TM + r) * 16 + pos) * (G * 4)
            for r in range_constexpr(TM)
        ]

        raw_out_tile = _uniform(out_tile0 + wn)
        tile_ok = raw_out_tile < half_tiles16
        safe_out_tile = _uniform(tile_ok.select(raw_out_tile, fx.Int32(0)))
        gate_strip = _uniform(safe_out_tile >> 1)
        sub16 = _uniform(safe_out_tile & 1)
        up_strip = _uniform(gate_strip + half_strips32)

        if const_expr(_mutant == "swap_gate_up"):
            w_soff_g = _uniform(up_strip * (K * 16) + sub16 * 256)
            w_soff_u = _uniform(gate_strip * (K * 16) + sub16 * 256)
            f_dw_g = _uniform(up_strip * (G * 16) + sub16 * 8)
            f_dw_u = _uniform(gate_strip * (G * 16) + sub16 * 8)
        else:
            w_soff_g = _uniform(gate_strip * (K * 16) + sub16 * 256)
            w_soff_u = _uniform(up_strip * (K * 16) + sub16 * 256)
            f_dw_g = _uniform(gate_strip * (G * 16) + sub16 * 8)
            f_dw_u = _uniform(up_strip * (G * 16) + sub16 * 8)

        # `qp` voff = lane * 16 (512B b128 or 256B b64); `qw` voff = pos * 16 + half * 8
        # (256B b64).
        a_voff = lane << 4
        w_voff = (pos << 4) + (half << 3)
        USE_K32_STAGE = TM >= 4
        N_STAGES = 16 if USE_K32_STAGE else 8
        HALF_STAGES = N_STAGES // 2

        def fetch_stage(g_val, stage_idx: int):
            if const_expr(USE_K32_STAGE):
                plane = stage_idx // 8
                b32 = stage_idx % 8
                a_soff = _uniform(g_val * 4096 + (plane * 4 + (b32 >> 1)) * 512)
                av_off = a_voff if const_expr((b32 & 1) == 0) else (a_voff + 8)
                w_soff = _uniform(g_val * _CODE_BYTES + b32 * 512)
                a_vecs = [
                    _load(qpp, av_off, width=2, soffset=_uniform(qp_soffs[r] + a_soff))
                    for r in range_constexpr(TM)
                ]
                wg = _load(
                    wp, w_voff, width=2, hint=hint, soffset=_uniform(w_soff_g + w_soff)
                )
                wu = _load(
                    wp, w_voff, width=2, hint=hint, soffset=_uniform(w_soff_u + w_soff)
                )
                return a_vecs, (wg, wu)
            plane = stage_idx // 4
            p = stage_idx % 4
            a_soff = _uniform(g_val * 4096 + (plane * 4 + p) * 512)
            w_soff0 = _uniform(g_val * _CODE_BYTES + (2 * p) * 512)
            w_soff1 = _uniform(w_soff0 + 512)
            a_vecs = [
                _load(qpp, a_voff, width=4, soffset=_uniform(qp_soffs[r] + a_soff))
                for r in range_constexpr(TM)
            ]
            wg0 = _load(
                wp, w_voff, width=2, hint=hint, soffset=_uniform(w_soff_g + w_soff0)
            )
            wu0 = _load(
                wp, w_voff, width=2, hint=hint, soffset=_uniform(w_soff_u + w_soff0)
            )
            wg1 = _load(
                wp, w_voff, width=2, hint=hint, soffset=_uniform(w_soff_g + w_soff1)
            )
            wu1 = _load(
                wp, w_voff, width=2, hint=hint, soffset=_uniform(w_soff_u + w_soff1)
            )
            return a_vecs, (wg0, wu0, wg1, wu1)

        def mma_stage(a_vecs, w_pack, signed_x: bool, acc_g, acc_u):
            if const_expr(USE_K32_STAGE):
                wg, wu = w_pack
                wg_p = [fx.Int32(wg[0]), fx.Int32(wg[1])]
                wu_p = [fx.Int32(wu[0]), fx.Int32(wu[1])]
                for r in range_constexpr(TM):
                    av = a_vecs[r]
                    x0 = [fx.Int32(av[0]), fx.Int32(av[1])]
                    acc_g[r] = _wmma_iu4(wg_p, x0, acc_g[r], False, signed_x)
                    acc_u[r] = _wmma_iu4(wu_p, x0, acc_u[r], False, signed_x)
                return acc_g, acc_u
            wg0, wu0, wg1, wu1 = w_pack
            wg0_p = [fx.Int32(wg0[0]), fx.Int32(wg0[1])]
            wu0_p = [fx.Int32(wu0[0]), fx.Int32(wu0[1])]
            wg1_p = [fx.Int32(wg1[0]), fx.Int32(wg1[1])]
            wu1_p = [fx.Int32(wu1[0]), fx.Int32(wu1[1])]
            for r in range_constexpr(TM):
                av = a_vecs[r]
                x0 = [fx.Int32(av[0]), fx.Int32(av[1])]
                acc_g[r] = _wmma_iu4(wg0_p, x0, acc_g[r], False, signed_x)
                acc_u[r] = _wmma_iu4(wu0_p, x0, acc_u[r], False, signed_x)
            for r in range_constexpr(TM):
                av = a_vecs[r]
                x1 = [fx.Int32(av[2]), fx.Int32(av[3])]
                acc_g[r] = _wmma_iu4(wg1_p, x1, acc_g[r], False, signed_x)
                acc_u[r] = _wmma_iu4(wu1_p, x1, acc_u[r], False, signed_x)
            return acc_g, acc_u

        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part_g = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_u = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(CELLS, fx.Float32)
            total_u = fx.make_rmem_tensor(CELLS, fx.Float32)
            total_g.fill(0)
            total_u.fill(0)

        # Software prefetch queue (`lead = 1` stage held in rmem across loop).
        A_DW = 2 if USE_K32_STAGE else 4
        W_N = 2 if USE_K32_STAGE else 4
        q_a = fx.make_rmem_tensor(TM * A_DW, fx.Int32)
        q_w = fx.make_rmem_tensor(W_N * 2, fx.Int32)

        def save_stage(a_vecs, w_pack):
            for r in range_constexpr(TM):
                for i in range_constexpr(A_DW):
                    q_a[r * A_DW + i] = a_vecs[r][i]
            for j in range_constexpr(W_N):
                q_w[j * 2 + 0] = w_pack[j][0]
                q_w[j * 2 + 1] = w_pack[j][1]

        def load_saved_stage():
            a_vecs = [
                fx.Vector.from_elements(
                    [fx.Int32(q_a[r * A_DW + i]) for i in range_constexpr(A_DW)],
                    fx.Int32,
                )
                for r in range_constexpr(TM)
            ]
            w_pack = tuple(
                fx.Vector.from_elements(
                    [fx.Int32(q_w[j * 2 + 0]), fx.Int32(q_w[j * 2 + 1])], fx.Int32
                )
                for j in range_constexpr(W_N)
            )
            return a_vecs, w_pack

        save_stage(*fetch_stage(fx.Int32(0), 0))
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part_g.fill(0)
            part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                a_cur, w_cur = load_saved_stage()

                # Issue FlyDSL 0.5.5 128-bit SMEM factor loads at top of group
                # (SMEM kmcnt independent of VMEM, hidden behind all stages!).
                g_f_dw = _uniform(g_val * 16)
                fg = _load_tile_factors_b128(fp, zp, f_dw_g, g_f_dw)
                fu = _load_tile_factors_b128(fp, zp, f_dw_u, g_f_dw)

                acc_g = [zero_v8] * TM
                acc_u = [zero_v8] * TM
                sx_raw = None

                for stage in range_constexpr(N_STAGES):
                    if const_expr(stage == HALF_STAGES):
                        for r in range_constexpr(TM):
                            acc_g[r] = fx.Vector.from_elements(
                                [
                                    (fx.Int32(acc_g[r][i]) << 4) + fx.Int32(_MAGIC_BITS)
                                    for i in range_constexpr(8)
                                ],
                                fx.Int32,
                            )
                            acc_u[r] = fx.Vector.from_elements(
                                [
                                    (fx.Int32(acc_u[r][i]) << 4) + fx.Int32(_MAGIC_BITS)
                                    for i in range_constexpr(8)
                                ],
                                fx.Int32,
                            )

                    # Issue sx_raw BEFORE final stage prefetch so sx finishes strictly
                    # ahead of final stage + stage(g+1, 0) -> 0 K-loop s_wait_loadcnt
                    # 0x0!
                    if const_expr(stage == N_STAGES - 2):
                        sx_soff = _uniform(g_val * 4)
                        sx_raw = [
                            _load(sp, sx_voffs[r], width=1, soffset=sx_soff)
                            for r in range_constexpr(TM)
                        ]

                    if const_expr(stage + 1 < N_STAGES):
                        a_nxt, w_nxt = fetch_stage(g_val, stage + 1)
                    else:
                        a_nxt, w_nxt = fetch_stage(g_nxt, 0)
                    fx.rocdl.sched_barrier(0)

                    acc_g, acc_u = mma_stage(
                        a_cur, w_cur, stage < HALF_STAGES, acc_g, acc_u
                    )
                    fx.rocdl.sched_barrier(0)
                    a_cur, w_cur = a_nxt, w_nxt

                save_stage(a_cur, w_cur)

                dq_is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[r]).to(fx.Float32) for r in range_constexpr(TM)]
                ws_g, off_g = _select_unpack_tile_factors(*fg, dq_is_h0)
                for r in range_constexpr(TM):
                    s_r = sx_f[r]
                    for i in range_constexpr(8):
                        dg = fx.Int32(acc_g[r][i]).bitcast(fx.Float32) - fx.Float32(
                            _MAGIC_F32
                        )
                        if const_expr(_mutant == "drop_offset"):
                            val_g = dg
                        else:
                            val_g = _fma(off_g[i], s_r, dg)
                        part_g[r * 8 + i] = _fma(ws_g[i], val_g, part_g[r * 8 + i])
                fx.rocdl.sched_barrier(0)
                ws_u, off_u = _select_unpack_tile_factors(*fu, dq_is_h0)
                for r in range_constexpr(TM):
                    s_r = sx_f[r]
                    for i in range_constexpr(8):
                        du = fx.Int32(acc_u[r][i]).bitcast(fx.Float32) - fx.Float32(
                            _MAGIC_F32
                        )
                        if const_expr(_mutant == "drop_offset"):
                            val_u = du
                        else:
                            val_u = _fma(off_u[i], s_r, du)
                        part_u[r * 8 + i] = _fma(ws_u[i], val_u, part_u[r * 8 + i])
                fx.rocdl.sched_barrier(0)

            if const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total_g[c] = fx.Float32(total_g[c]) + fx.Float32(part_g[c])
                    total_u[c] = fx.Float32(total_u[c]) + fx.Float32(part_u[c])

        res_g = total_g if const_expr(HAS_TOTAL) else part_g
        res_u = total_u if const_expr(HAS_TOTAL) else part_u
        _epilogue_swiglu_direct(
            hp,
            peak_p,
            xs,
            lds_i32,
            res_g,
            res_u,
            row0,
            wm,
            wn,
            out_tile0,
            n_block,
            m,
            half_n,
            grid_n,
            tile_ok,
            TM,
            waves_m,
            waves_n,
            HAS_TOTAL,
            single_round,
            _strip_barrier=_strip_barrier,
        )

    @flyc.jit
    def launch(
        qp: fx.Tensor,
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
        glimmer_iu4_sw_reg(
            qp, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 3: `ab_iu4` — Zero-Preprocess Double-Buffered A+B LDS Paired `iu4`
# ============================================================================


@functools.cache
def _build_ab_iu4_swiglu(
    K: int,
    cfg: IU4SwiGLUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """Zero-preprocess double-buffered A+B LDS paired-`iu4` fused SwiGLU kernel.

    - Consumes raw `qx [M, K]` directly (ZERO `planes` launch — lowest latency at
      `M = 32..64` `c16` decode!).
    - Shares nibble-split interleaved `[hi0, hi1, lo0, lo1]` `A` in LDS across
      BOTH `gate` and `up` AND all `waves_n` waves!
    - Paired `[gate, up]` adjacent in B LDS (`1× ds_load_2addr_b64` fetches both),
      `<= 96` VGPRs (`16` w/SIMD) at `TM=1` (`4-5` WGs/WGP!), `0` weight unpack,
      `0` `v_permlanex16`, `0` K-loop `s_wait_loadcnt 0x0`, strictly `<= 128-bit`
      `s_buffer_load(..., count=4)` factors, direct `global_store_b128` epilogue!
    """
    assert cfg.family == "ab_iu4"
    bm, bn_out = cfg.bm, cfg.bn_out
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, group_n, hint = cfg.k_stage, cfg.group_n, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert bm % (16 * waves_m) == 0 and bn_out % 32 == 0
    BM_TILES = bm // 16
    BN_OUT_STRIPS = bn_out // 32
    BN_OUT_TILES = bn_out // 16
    assert waves_n == BN_OUT_TILES
    TM = BM_TILES // waves_m
    assert TM in (1, 2)
    assert k_stage in (64, 128)
    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32

    A_UNITS = K_BLK32 * BM_TILES
    B_UNITS = K_BLK32 * (2 * BN_OUT_STRIPS)
    assert (A_UNITS % WAVES == 0) or (WAVES == 2 * A_UNITS)
    assert (B_UNITS % WAVES == 0) or (WAVES == 2 * B_UNITS)
    A_HALF = WAVES == 2 * A_UNITS
    B_HALF = WAVES == 2 * B_UNITS
    A_PER_WAVE = 1 if A_HALF else A_UNITS // WAVES
    B_PER_WAVE = 1 if B_HALF else B_UNITS // WAVES

    # A LDS: [K_BLK32, BM_TILES, 32 lanes, 4 dw (hi0, hi1, lo0, lo1)]
    # B LDS: [BN_OUT_TILES, K_BLK32, 2 (gate/up), 32 lanes, 2 dw]
    A_STAGE_DW = A_UNITS * 128
    B_STAGE_DW = BN_OUT_TILES * K_BLK32 * 128
    STAGE_DW = A_STAGE_DW + B_STAGE_DW
    PEAK_DW = bm * waves_n
    LDS_DW = max(2 * STAGE_DW, PEAK_DW)
    CELLS = TM * 8
    HAS_TOTAL = SEGS > 1

    sr_tag = "sr1" if single_round else "sr0"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    kname = (
        f"glimmer_iu4_sw_ab_k{K}_{bm}x{bn_out}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_h{hint}_{sr_tag}{bar_tag}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_iu4_sw_ab(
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
        peak_p = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        pid = _uniform(fx.block_idx.x)
        m_block, n_block = _swizzle_pid(pid, grid_m, grid_n, group_n)

        row0 = _uniform(m_block * bm)
        out_tile0 = _uniform(n_block * BN_OUT_TILES)
        out_strip0 = _uniform(n_block * BN_OUT_STRIPS)
        half_n = _uniform(n >> 1)
        half_tiles16 = _uniform(n >> 5)
        half_strips32 = _uniform(n >> 6)

        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_strip(s):
            return _uniform((s < half_strips32).select(s, fx.Int32(0)))

        # Precompute A load voffs (`A_PER_WAVE` VGPRs) and B strip soffs (SGPRs).
        a_voffs = []
        a_lds_soffs = []
        if const_expr(A_HALF):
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
            u_b = _uniform(wave >> 1)
            half_strip = _uniform(wave & 1)
            u_is_up = _uniform(u_b // (K_BLK32 * BN_OUT_STRIPS))
            u_rem = _uniform(u_b % (K_BLK32 * BN_OUT_STRIPS))
            u_k32 = _uniform(u_rem // BN_OUT_STRIPS)
            u_strip = _uniform(u_rem % BN_OUT_STRIPS)
            st_base = clamp_strip(out_strip0 + u_strip)
            if const_expr(_mutant == "swap_gate_up"):
                st_actual = _uniform(st_base + (1 - u_is_up) * half_strips32)
            else:
                st_actual = _uniform(st_base + u_is_up * half_strips32)
            b_unit_soffs.append(
                _uniform(st_actual * (K * 16) + u_k32 * 512 + half_strip * 256)
            )
            b_lds_soffs.append(
                _uniform(
                    A_STAGE_DW
                    + (u_strip * 2 + half_strip) * (K_BLK32 * 128)
                    + u_k32 * 128
                    + u_is_up * 64
                )
            )
        else:
            for c in range_constexpr(B_PER_WAVE):
                u = (
                    _uniform(wave * B_PER_WAVE + c)
                    if const_expr(B_PER_WAVE > 1)
                    else wave
                )
                u_is_up = _uniform(u // (K_BLK32 * BN_OUT_STRIPS))
                u_rem = _uniform(u % (K_BLK32 * BN_OUT_STRIPS))
                u_k32 = _uniform(u_rem // BN_OUT_STRIPS)
                u_strip = _uniform(u_rem % BN_OUT_STRIPS)
                st_base = clamp_strip(out_strip0 + u_strip)
                if const_expr(_mutant == "swap_gate_up"):
                    st_actual = _uniform(st_base + (1 - u_is_up) * half_strips32)
                else:
                    st_actual = _uniform(st_base + u_is_up * half_strips32)
                b_unit_soffs.append(_uniform(st_actual * (K * 16) + u_k32 * 512))
                b_lds_soffs.append(
                    _uniform(
                        A_STAGE_DW
                        + (u_strip * 2) * (K_BLK32 * 128)
                        + u_k32 * 128
                        + u_is_up * 64
                    )
                )

        sx_voffs = [
            clamp_m(row0 + (band0 + r) * 16 + pos) * (G * 4)
            for r in range_constexpr(TM)
        ]

        raw_out_tile = _uniform(out_tile0 + wn)
        tile_ok = raw_out_tile < half_tiles16
        safe_out_tile = _uniform(tile_ok.select(raw_out_tile, fx.Int32(0)))
        gate_strip = _uniform(safe_out_tile >> 1)
        sub16 = _uniform(safe_out_tile & 1)
        up_strip = _uniform(gate_strip + half_strips32)
        if const_expr(_mutant == "swap_gate_up"):
            f_dw_g = _uniform(up_strip * (G * 16) + sub16 * 8)
            f_dw_u = _uniform(gate_strip * (G * 16) + sub16 * 8)
        else:
            f_dw_g = _uniform(gate_strip * (G * 16) + sub16 * 8)
            f_dw_u = _uniform(up_strip * (G * 16) + sub16 * 8)

        a_rd_base = band0 * 128 + (lane << 2)
        b_rd_base = A_STAGE_DW + wn * (K_BLK32 * 128) + (lane << 1)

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
                    lds_i32 + (buf_off + b_lds_soffs[0] + b_lane_dw),
                )
            else:
                b_lane_dw = (bl >> 4) * (K_BLK32 * 128) + ((bl & 15) << 1)
                for c in range_constexpr(B_PER_WAVE):
                    base_p = buf_off + b_lds_soffs[c] + b_lane_dw
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold_b[c * 4 + 0]), fx.Int32(hold_b[c * 4 + 1])],
                            fx.Int32,
                        ),
                        lds_i32 + base_p,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [fx.Int32(hold_b[c * 4 + 2]), fx.Int32(hold_b[c * 4 + 3])],
                            fx.Int32,
                        ),
                        lds_i32 + (base_p + 32),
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
                fx.ptr_store(hi_w, lds_i32 + base_a)
                fx.ptr_store(lo_w, lds_i32 + (base_a + 2))
            else:
                al4 = al << 2
                for c in range_constexpr(A_PER_WAVE):
                    words = [fx.Int32(hold_a[c * 4 + i]) for i in range_constexpr(4)]
                    hi, lo = _nibbles(words)
                    fx.ptr_store(
                        fx.Vector.from_elements(hi + lo, fx.Int32),
                        lds_i32 + (buf_off + a_lds_soffs[c] + al4),
                    )

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def load_ab_k32(cur_off, k32: int):
            a_k = [
                fx.ptr_load(
                    lds_i32 + (cur_off + k32 * BM_TILES * 128 + a_rd_base + r * 128),
                    result_type=v4i32,
                )
                for r in range_constexpr(TM)
            ]
            b_base = cur_off + b_rd_base + k32 * 128
            bg = fx.ptr_load(lds_i32 + b_base, result_type=v2i32)
            bu = fx.ptr_load(lds_i32 + (b_base + 64), result_type=v2i32)
            return a_k, (bg, bu)

        def mma_k32(a_k, b_pair, acc_gh, acc_gl, acc_uh, acc_ul):
            bg, bu = b_pair
            wg2 = [fx.Int32(bg[0]), fx.Int32(bg[1])]
            wu2 = [fx.Int32(bu[0]), fx.Int32(bu[1])]
            for r in range_constexpr(TM):
                av = a_k[r]
                a_hi = [fx.Int32(av[0]), fx.Int32(av[1])]
                a_lo = [fx.Int32(av[2]), fx.Int32(av[3])]
                acc_gh[r] = _wmma_iu4(wg2, a_hi, acc_gh[r], False, True)
                acc_gl[r] = _wmma_iu4(wg2, a_lo, acc_gl[r], False, False)
                acc_uh[r] = _wmma_iu4(wu2, a_hi, acc_uh[r], False, True)
                acc_ul[r] = _wmma_iu4(wu2, a_lo, acc_ul[r], False, False)
            return acc_gh, acc_gl, acc_uh, acc_ul

        def next_stage_coords(g_val, g_nxt, s_idx: int):
            if const_expr(s_idx + 2 < STAGES_PER_G):
                return g_val, fx.Int32(s_idx + 2)
            elif const_expr(s_idx + 2 == STAGES_PER_G):
                return g_nxt, fx.Int32(0)
            else:
                return g_nxt, fx.Int32(1)

        part_g = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_u = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(CELLS, fx.Float32)
            total_u = fx.make_rmem_tensor(CELLS, fx.Float32)
            total_g.fill(0)
            total_u.fill(0)

        # Prologue: load stage (0, 0) -> buf 0, barrier, prefetch stage 1 in strict
        # FIFO!
        fetch_b(fx.Int32(0), fx.Int32(0))
        fetch_a(fx.Int32(0), fx.Int32(0))
        store_b(fx.Int32(0))
        store_a(fx.Int32(0))
        if const_expr(not _strip_barrier):
            _barrier()
        fetch_b(fx.Int32(0), fx.Int32(1))
        fx.rocdl.sched_barrier(0)
        fetch_a(fx.Int32(0), fx.Int32(1))
        fx.rocdl.sched_barrier(0)

        for seg_i in range(SEGS):
            part_g.fill(0)
            part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                acc_gh = [zero_v8] * TM
                acc_gl = [zero_v8] * TM
                acc_uh = [zero_v8] * TM
                acc_ul = [zero_v8] * TM
                sx_raw = None
                fg = None
                fu = None

                for s_idx in range_constexpr(STAGES_PER_G):
                    cur_off = fx.Int32((s_idx % 2) * STAGE_DW)
                    nxt_off = fx.Int32((1 - (s_idx % 2)) * STAGE_DW)
                    is_last = s_idx == STAGES_PER_G - 1
                    g_pf, s_pf = next_stage_coords(g_val, g_nxt, s_idx)

                    if const_expr(is_last):
                        # Issue SMEM 128-bit factor loads before final stage WMMAs
                        # so kmcnt is 100% hidden behind 128-256 WMMA cycles!
                        g_f_dw = _uniform(g_val * 16)
                        fg = _load_tile_factors_b128(fp, zp, f_dw_g, g_f_dw)
                        fu = _load_tile_factors_b128(fp, zp, f_dw_u, g_f_dw)

                    store_b(nxt_off)
                    fx.rocdl.sched_barrier(0)
                    fetch_b(g_pf, s_pf)
                    fx.rocdl.sched_barrier(0)
                    store_a(nxt_off)
                    fx.rocdl.sched_barrier(0)

                    a_cur, b_cur = load_ab_k32(cur_off, 0)
                    for k32 in range_constexpr(K_BLK32):
                        a_nxt, b_nxt = None, None
                        if const_expr(k32 + 1 < K_BLK32):
                            a_nxt, b_nxt = load_ab_k32(cur_off, k32 + 1)
                        else:
                            if const_expr(is_last):
                                sx_soff = _uniform(g_val * 4)
                                sx_raw = [
                                    _load(sp, sx_voffs[r], width=1, soffset=sx_soff)
                                    for r in range_constexpr(TM)
                                ]
                            fetch_a(g_pf, s_pf)
                        fx.rocdl.sched_barrier(0)
                        acc_gh, acc_gl, acc_uh, acc_ul = mma_k32(
                            a_cur, b_cur, acc_gh, acc_gl, acc_uh, acc_ul
                        )
                        fx.rocdl.sched_barrier(0)
                        if const_expr(k32 + 1 < K_BLK32):
                            a_cur, b_cur = a_nxt, b_nxt

                    if const_expr(not is_last):  # noqa: SIM102
                        if const_expr(not _strip_barrier):
                            _barrier()

                # Group dequant: strictly 128-bit `s_buffer_load(..., count=4)` (already
                # prefetched!)
                dq_is_h0 = (_lane_id() >> 4) == 0
                sx_f = [fx.Int32(sx_raw[r]).to(fx.Float32) for r in range_constexpr(TM)]
                ws_g, off_g = _select_unpack_tile_factors(*fg, dq_is_h0)
                for r in range_constexpr(TM):
                    s_r = sx_f[r]
                    for i in range_constexpr(8):
                        dot_g = (fx.Int32(acc_gh[r][i]) << 4) + fx.Int32(acc_gl[r][i])
                        if const_expr(_mutant == "drop_offset"):
                            val_g = dot_g.to(fx.Float32)
                        else:
                            val_g = _fma(off_g[i], s_r, dot_g.to(fx.Float32))
                        part_g[r * 8 + i] = _fma(ws_g[i], val_g, part_g[r * 8 + i])
                fx.rocdl.sched_barrier(0)
                ws_u, off_u = _select_unpack_tile_factors(*fu, dq_is_h0)
                for r in range_constexpr(TM):
                    s_r = sx_f[r]
                    for i in range_constexpr(8):
                        dot_u = (fx.Int32(acc_uh[r][i]) << 4) + fx.Int32(acc_ul[r][i])
                        if const_expr(_mutant == "drop_offset"):
                            val_u = dot_u.to(fx.Float32)
                        else:
                            val_u = _fma(off_u[i], s_r, dot_u.to(fx.Float32))
                        part_u[r * 8 + i] = _fma(ws_u[i], val_u, part_u[r * 8 + i])
                fx.rocdl.sched_barrier(0)

                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total_g[c] = fx.Float32(total_g[c]) + fx.Float32(part_g[c])
                    total_u[c] = fx.Float32(total_u[c]) + fx.Float32(part_u[c])

        res_g = total_g if const_expr(HAS_TOTAL) else part_g
        res_u = total_u if const_expr(HAS_TOTAL) else part_u
        _epilogue_swiglu_direct(
            hp,
            peak_p,
            xs,
            lds_i32,
            res_g,
            res_u,
            row0,
            wm,
            wn,
            out_tile0,
            n_block,
            m,
            half_n,
            grid_n,
            tile_ok,
            TM,
            waves_m,
            waves_n,
            HAS_TOTAL,
            single_round,
            _strip_barrier=_strip_barrier,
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
        glimmer_iu4_sw_ab(
            qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Shared Phase-2 Quantizers (`reduce_row_peaks` + `peak_act_quant`)
# ============================================================================


@functools.cache
def _build_reduce_row_peaks(peak_tiles: int):
    """Lean 0-LDS, 0-barrier single-wave32 reducer `[M, T] -> [M, 1]` FP32."""
    vec4 = peak_tiles % 4 == 0
    n_v4 = peak_tiles // 4

    @flyc.kernel(
        name=f"glimmer_iu4_sw_reduce_peaks_t{peak_tiles}",
        known_block_size=[32, 1, 1],
    )
    def glimmer_iu4_sw_reduce_peaks(tile_peaks: fx.Tensor, row_peaks: fx.Tensor):
        tp = fx.get_iter(fx.rocdl.make_buffer_tensor(tile_peaks))
        rp = fx.get_iter(row_peaks)
        row = _uniform(fx.block_idx.x)
        lane = _lane_id()
        row_byte = _uniform(row * (peak_tiles * 4))

        peak = fx.Float32(0.0)
        if const_expr(vec4):
            p_iters = (n_v4 + 31) // 32
            loads = []
            for it in range_constexpr(p_iters):
                idx = lane + it * 32
                if const_expr((it + 1) * 32 <= n_v4):
                    loads.append((True, _load(tp, idx << 4, width=4, soffset=row_byte)))
                else:
                    idx_s = (idx < n_v4).select(idx, fx.Int32(n_v4 - 1))
                    loads.append(
                        (idx < n_v4, _load(tp, idx_s << 4, width=4, soffset=row_byte))
                    )
            for cond, v4 in loads:
                lp = fx.Float32(0.0)
                for e in range_constexpr(4):
                    lp = _maxnum(lp, fx.Int32(v4[e]).bitcast(fx.Float32))
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = _maxnum(peak, lp)
        else:
            p_iters = (peak_tiles + 31) // 32
            loads = []
            for it in range_constexpr(p_iters):
                idx = lane + it * 32
                if const_expr((it + 1) * 32 <= peak_tiles):
                    loads.append((True, _load(tp, idx << 2, width=1, soffset=row_byte)))
                else:
                    idx_s = (idx < peak_tiles).select(idx, fx.Int32(peak_tiles - 1))
                    loads.append(
                        (
                            idx < peak_tiles,
                            _load(tp, idx_s << 2, width=1, soffset=row_byte),
                        )
                    )
            for cond, wi in loads:
                lp = fx.Int32(wi).bitcast(fx.Float32)
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = _maxnum(peak, lp)

        for shift in range_constexpr(5):
            peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
            peak = _maxnum(peak, peer)

        def _write():
            fx.ptr_store(peak, rp + fx.Int64(row))

        _if_then(lane == 0, _write)

    @flyc.jit
    def launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_iu4_sw_reduce_peaks(tile_peaks, row_peaks).launch(
            grid=(m,), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    """Reduce per-tile peaks `[M, T]` FP32 -> `[M, 1]` FP32."""
    m, t = tile_peaks.shape
    row_peaks = tile_peaks.new_empty((m, 1), dtype=torch.float32)
    if m == 0:
        return row_peaks
    _build_reduce_row_peaks(t)(
        tile_peaks.reshape(-1).view(torch.int32),
        row_peaks.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return row_peaks


@functools.cache
def _build_peak_act_quant(
    half_n: int,
    peak_tiles: int,
    groups_per_wg: int,
    _mutant: str | None = None,
):
    """0-LDS, 0-barrier exact IEEE-754 `fractional_q4` INT8 quantizer.

    - `peak_tiles == 1`: single FlyDSL 0.5.5 `s_buffer_load(..., count=1)`
      (0 shuffles, 0 VMEM peak reads!).
    - `peak_tiles == 2` (`parallel=True` TP2 shared peaks): two `count=1` scalar
      loads (`maxnum(p0, p1)`, 0 shuffles, 0 VMEM peak reads!).
    - Exact IEEE-754 FP32 division (`v / scale`) + `llvm.intr_rint` (`v_rndne_f32`)
      matching `fuse_mlp_flydsl` & `fuse_mlp_triton` bit-for-bit (`diff_bytes == 0`)!
    """
    assert peak_tiles in (1, 2)
    groups = half_n // GROUP
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_iu4_sw_peak_quant_k{half_n}_t{peak_tiles}_g{groups_per_wg}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def glimmer_iu4_sw_peak_quant(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
    ):
        hp, pp, qp = _buffers(h, peaks, qx)
        xs_p = fx.get_iter(xs)
        sx_p = fx.get_iter(sx)

        wg_g = _uniform(fx.block_idx.x)
        row = _uniform(fx.block_idx.y)
        lane = _lane_id()

        # Hoist coalesced 512B BF16 loads (`8` BF16s/lane = `buffer_load_b128`).
        row_h_byte = _uniform(row * (half_n * 2))
        h_chunks = []
        v8bf16 = ir.VectorType.get([8], ir.BF16Type.get())
        for j in range_constexpr(groups_per_wg):
            g = _uniform(wg_g * groups_per_wg + j)
            g_safe = (
                g
                if const_expr(groups % groups_per_wg == 0)
                else _uniform((g < groups).select(g, fx.Int32(groups - 1)))
            )
            h_v4 = _load(hp, (g_safe * 512) + (lane << 4), width=4, soffset=row_h_byte)
            h_chunks.append(llvm.bitcast(v8bf16, h_v4.ir_value()))

        # Scalar SMEM peak load (strictly `count=1`, FlyDSL 0.5.5 native, 0 shuffles!).
        if const_expr(peak_tiles == 1):
            peak = _sload1(pp, row).bitcast(fx.Float32)
        else:
            p0 = _sload1(pp, _uniform(row * 2)).bitcast(fx.Float32)
            p1 = _sload1(pp, _uniform(row * 2 + 1)).bitcast(fx.Float32)
            peak = _maxnum(p0, p1)

        # Exact fractional_q4 scale: max(peak / 127.0, 2^-24) rounded to FP16 -> FP32.
        scale_raw = _maxnum(peak / fx.Float32(127.0), fx.Float32(2.0**-24))
        scale_f16 = llvm.fptrunc(ir.F16Type.get(), scale_raw.ir_value())
        scale = fx.Float32(llvm.fpext(ir.F32Type.get(), scale_f16))
        if const_expr(_mutant == "wrong_peak_scale"):
            scale = scale * fx.Float32(0.99)

        if const_expr(_mutant == "rcp_div"):
            inv_scale = fx.Float32(
                llvm.call_intrinsic(
                    fx.Float32.ir_type,
                    "llvm.amdgcn.rcp.f32",
                    [scale.ir_value()],
                    [],
                    [],
                )
            )

        def _write_xs():
            fx.ptr_store(scale, xs_p + fx.Int64(row))

        _if_then((wg_g == 0) & (lane == 0), _write_xs)

        row_q_byte = _uniform(row * half_n)
        for j in range_constexpr(groups_per_wg):
            g = _uniform(wg_g * groups_per_wg + j)

            def _emit_group(hv=h_chunks[j], grp=g):
                total = fx.Int32(0)
                words = []
                for e in range_constexpr(8):
                    v = fx.Float32(
                        llvm.fpext(ir.F32Type.get(), llvm.extractelement(hv, _i32(e)))
                    )
                    if const_expr(_mutant == "rcp_div"):
                        quot = v * inv_scale
                    else:
                        # Exact IEEE-754 FP32 division (NEVER approximate rcp!).
                        quot = v / scale
                    code = fx.Float32(llvm.intr_rint(quot.ir_value()))
                    code = _minnum(code, fx.Float32(127.0))
                    code = _maxnum(code, fx.Float32(-127.0))
                    qi = fx.Int32(
                        llvm.fptosi(ir.IntegerType.get_signless(32), code.ir_value())
                    )
                    total = total + qi
                    byte = (qi & 255) << (8 * (e % 4))
                    if e % 4:
                        words[-1] = words[-1] | byte
                    else:
                        words.append(byte)
                _store(
                    qp, grp * GROUP + (lane << 3), words, width=2, soffset=row_q_byte
                )
                for shift in range_constexpr(5):
                    total = total + fx.Int32(fx.gpu.shuffle_xor(total, 1 << shift, 32))

                def _write_sx():
                    fx.ptr_store(
                        total,
                        sx_p + (fx.Int64(row) * fx.Int64(groups) + fx.Int64(grp)),
                    )

                _if_then(lane == 0, _write_sx)

            if const_expr(groups % groups_per_wg == 0):
                _emit_group()
            else:
                _if_then(g < groups, _emit_group)

    @flyc.jit
    def launch(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        m: fx.Int32,
        grid_g: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_iu4_sw_peak_quant(h, peaks, qx, xs, sx).launch(
            grid=(grid_g, m), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def peak_act_quant(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    *,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16 `h_out [M, half_n]` using precomputed `peaks [M, 1|2]` FP32."""
    m, half_n = h_out.shape
    groups = half_n // GROUP
    qx = h_out.new_empty((m, half_n), dtype=torch.int8)
    xs = h_out.new_empty((m,), dtype=torch.float32)
    sx = h_out.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return qx, xs, sx
    peak_tiles = peaks.shape[1]
    assert peak_tiles in (1, 2)
    g_per_wg = (
        3 if (groups % 3 == 0 and groups >= 39) else (2 if groups % 2 == 0 else 1)
    )
    grid_g = -(-groups // g_per_wg)
    _build_peak_act_quant(half_n, peak_tiles, g_per_wg, _mutant=_mutant)(
        h_out.reshape(-1).view(torch.int32),
        peaks.reshape(-1).view(torch.int32),
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        m,
        grid_g,
        torch.cuda.current_stream(),
    )
    return qx, xs, sx


# ============================================================================
# Public Entry Points (BF16 + Quantized, TP1 & TP2, Zero-Late-JIT Warmup)
# ============================================================================


def w4a8_iu4_swiglu_bf16(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: IU4SwiGLUConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1: Fused paired-`iu4` gate+up+SwiGLU -> `(h_out [M, N/2] BF16,
    tile_peaks)`.
    """
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    cfg = config if config is not None else pick_iu4_swiglu_config(m, n, k)
    if cfg is None:
        raise ValueError(f"Unsupported RDNA4 iu4 SwiGLU v3 shape: M={m}, N={n}, K={k}")
    grid_m = -(-m // cfg.bm)
    grid_n = -(-half_n // cfg.bn_out)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, peaks

    stream = torch.cuda.current_stream()
    if cfg.family == "ab_iu4":
        _build_ab_iu4_swiglu(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qx.reshape(-1).view(torch.int32),
            xs,
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
    else:
        qp = split_act_planes(qx)
        builder = (
            _build_bl_iu4_swiglu if cfg.family == "bl_iu4" else _build_reg_iu4_swiglu
        )
        builder(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qp.view(-1).view(torch.int32),
            xs,
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
    return h_out, peaks


def _finish_swiglu_quant(
    h_out: torch.Tensor,
    tile_peaks: torch.Tensor,
    *,
    parallel: bool = False,
    peak_gather=None,
    _quant_mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if parallel:
        if peak_gather is None and _quant_mutant is None:
            from vllm import envs

            if envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
                from .rdna_tp2_fused_scale_flydsl import (
                    try_rdna_tp2_p2p_reduce_peak_quant,
                )

                fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
                if fused_res is not None:
                    return fused_res
    row_peaks = tile_peaks if tile_peaks.shape[1] == 1 else reduce_row_peaks(tile_peaks)
    if parallel:
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            shared_peaks = tensor_model_parallel_all_gather(row_peaks).contiguous()
        else:
            shared_peaks = peak_gather(row_peaks).contiguous()
        return peak_act_quant(h_out, shared_peaks, _mutant=_quant_mutant)
    return peak_act_quant(h_out, row_peaks, _mutant=_quant_mutant)


def w4a8_iu4_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    config: IU4SwiGLUConfig | None = None,
    peak_gather=None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
    _quant_mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """End-to-end RDNA4 paired-`iu4` fused gate+up+SwiGLU+INT8 act_quant (`M >= 32`).

    Preserves exact TP1 (`parallel=False`) & TP2 (`parallel=True`,
    `fractional_q4_tp_activations`) activation scale contract.
    """
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    cfg = config if config is not None else pick_iu4_swiglu_config(m, n, k)
    if cfg is None:
        from . import int4_rdna4
        from .fuse_mlp import fused_silu_and_mul_int8_quant

        gate_up = int4_rdna4.w4a8(qx, xs, sx, qw, ws, off)
        return tuple(
            fused_silu_and_mul_int8_quant(
                gate_up, "flydsl", parallel=parallel, single_round=single_round
            )
        )
    h_out, tile_peaks = w4a8_iu4_swiglu_bf16(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=cfg,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    return _finish_swiglu_quant(
        h_out,
        tile_peaks,
        parallel=parallel,
        peak_gather=peak_gather,
        _quant_mutant=_quant_mutant,
    )


_WARMUP_M_PROBES = (32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096)


def warm_up_iu4_swiglu_v3(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    warm_single_round: bool = True,
) -> None:
    """Precompile EVERY reachable paired-`iu4` SwiGLU + quant kernel (`0` late JIT).

    Warms every range bucket across `M = 32..2048`, BOTH `single_round=False`
    and `single_round=True`, AND BOTH `parallel=False` (`peak_tiles=1`) and
    `parallel=True` (`peak_tiles=2`) quantizers!
    """
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0 or k % GROUP != 0:
        return
    half_n = n // 2
    dev = qw.device
    sr_modes = (False, True) if warm_single_round else (False,)

    seen_cfgs: list[IU4SwiGLUConfig] = []
    seen_set: set[IU4SwiGLUConfig] = set()
    for m_probe in _WARMUP_M_PROBES:
        cfg = pick_iu4_swiglu_config(m_probe, n, k)
        if cfg is not None and cfg not in seen_set:
            seen_set.add(cfg)
            seen_cfgs.append(cfg)
    if not seen_cfgs:
        return

    # Use compact row count (`M=32`) to compile fast since M is 100% dynamic!
    x32 = torch.zeros((32, k), dtype=torch.bfloat16, device=dev)
    qx32, xs32, sx32 = int4_rdna4.act_quant(x32)
    seen_t: set[int] = set()
    for cfg in seen_cfgs:
        h_out, tile_peaks = None, None
        for sr in sr_modes:
            h_out, tile_peaks = w4a8_iu4_swiglu_bf16(
                qx32, xs32, sx32, qw, ws, off, single_round=sr, config=cfg
            )
        t_val = tile_peaks.shape[1]
        if t_val not in seen_t:
            seen_t.add(t_val)
            row_p = tile_peaks if t_val == 1 else reduce_row_peaks(tile_peaks)
            peak_act_quant(h_out, row_p)
    # Also warm TP2 shared-peak (`peak_tiles=2`) quantizer!
    dummy_h = torch.zeros((32, half_n), dtype=torch.bfloat16, device=dev)
    dummy_p2 = torch.zeros((32, 2), dtype=torch.float32, device=dev)
    peak_act_quant(dummy_h, dummy_p2)


# Common cold-ring wins across every measured point in each TP1 interval.
_TP1_IU4_PINS = (
    (41, 80, "ab_iu4_64x64_w2x4_ks64_gn8"),
    (81, 112, "reg_iu4_48x64_w1x4_gn4"),
    (113, 256, "bl_iu4_128x64_w2x4_gn8"),
    (257, 512, "bl_iu4_128x64_w2x4_gn8"),
    (513, 1024, "bl_iu4_128x64_w2x4_gn8"),
    (1025, 2048, "bl_iu4_128x64_w2x4_gn8"),
)


def tp1_iu4_swiglu_pin(rows: int) -> IU4SwiGLUConfig | None:
    configs = dict(SWEEP_CONFIGS)
    for lower, upper, name in _TP1_IU4_PINS:
        if lower <= rows <= upper:
            return configs[name]
    return None
