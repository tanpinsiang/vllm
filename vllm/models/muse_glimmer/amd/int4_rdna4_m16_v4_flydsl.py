# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ultra-bandwidth 100% native FlyDSL 0.5.5 W4A8 M=1..16 kernels for RDNA 4 (`gfx1201`).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA4_W4A8_M16_V4=1` (default OFF).
Strictly 100% native FlyDSL 0.5.5:
  - ZERO HIP C++, ZERO Triton, ZERO inline asm, ZERO weight repacking
    (reads unmodified `int4_rdna4.pack()` `weight_packed`, `weight_scale`,
    `weight_offset` directly).
  - Strictly `<= 128`-bit (`count in (1, 4)`) `s_buffer_load` (`sMax <= 128`,
    ZERO `s_load_b256`).
  - ZERO `v_permlanex16` in tile inner loops (`plx == 0`), ZERO K-loop
    `s_wait_loadcnt 0x0` (`kloop_vm0 == 0`), ZERO spills (`priv_seg == 0`).
  - Strictly 1-pass (`split_k == 1` ONLY — ZERO inter-WG split-K!) preserving
    the exact `GROUP=256`, `SEG = segment_groups(K // 256)` FP32 reduction
    order (`0.0f + seg_0 + seg_1 + ...`) so `M=1` row 0 == `M=2` row 0 ==
    `M=4` row 0 == `M=16` row 0 == baseline `int4_rdna4.w4a8()` (`diff_bytes == 0`),
    guaranteeing strict `AR == Chain == Tree` parity.

Three orthogonal ultra-BW `sk=1` families (all `<= 64..96` VGPRs = `16` w/SIMD):
1. `m16_lds_x` (`M = 1..16`):
   - Single cooperative `4 KiB` (double-buffered `8 KiB`) LDS broadcast of the
     16-row pre-split `[hi, lo]` activation tile shared across `waves_n = BN//16`
     waves (`BN in {32, 64, 128}`), **ZERO LDS for weights**, contiguous
     `buffer_load_b128` weight streaming with 2–3-deep software pipelining
     (`s_wait_loadcnt >= 2`) straight into A/B-swapped `v_wmma_i32_16x16x32_iu4`
     (`0` unpack VALUs, `0` `v_permlanex16`), 128-bit SMEM factor loads,
     1 `sx` load/group, and coalesced 16-byte `global_store_b128` BF16 epilogue.
2. `m16_reg` (`M = 1..16`):
   - ZERO K-loop LDS and ZERO K-loop barriers: each wave owns a full contiguous
     512-byte strip (`WT=2`, `32` cols) streaming `b128` weights directly into
     A/B-swapped `v_wmma_i32_16x16x32_iu4` (`<= 96` VGPRs = `16` w/SIMD,
     0 `v_permlanex16`, 0 `kloop_vm0`), eliminating inter-wave barrier jitter on
     short-K layers like `o_proj` (`K=4096 / 2048`).
3. `m1_dot4` (`M = 1..2`):
   - All 32 lanes own 32 contiguous columns of a full 512-byte `pack()` strip
     (ZERO `half` split -> ZERO `shuffle_xor(16)` -> ZERO `v_permlanex16`!),
     wave-uniform `s_buffer_load(..., count=4)` activation loads on the
     independent SMEM pipe (ZERO VMEM activation traffic!), 2–3-deep `b128`
     GDDR6 weight prefetch (`<= 56` VGPRs = `16` w/SIMD, 0 `kloop_vm0`), and
     coalesced 64-byte BF16 epilogue stores.
"""

from __future__ import annotations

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
_HIGH = 0xF0F0F0F0 - (1 << 32)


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
    """Pure native intrinsic lane ID (ZERO inline asm)."""
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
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


def _load_f16_raw(ptr, offset, soffset=0):
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    return llvm.call_intrinsic(
        ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
    )


def _f16_to_f32(half_val):
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, half_val))


def _sload4(ptr, offset):
    """FlyDSL 0.5.5 native 128-bit scalar load (`count=4` ONLY -> `sMax <= 128`)."""
    vec = fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)
    return (fx.Int32(vec[0]), fx.Int32(vec[1]), fx.Int32(vec[2]), fx.Int32(vec[3]))


def _sload1(ptr, offset):
    """FlyDSL 0.5.5 native 32-bit scalar load (`count=1`)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=1))


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _unpack_f16_pair(word):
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


def _wmma_iu4_ab(w2, x2, acc, signed_x: bool):
    """A/B-swapped `v_wmma_i32_16x16x32_iu4`: A_hw=W (uint4), B_hw=X (int4/uint4).

    Each lane `(half = lane // 16, pos = lane % 16)` accumulates 1 output row
    (`row = pos`) x 8 contiguous output columns (`col = half*8 .. half*8 + 7`).
    """
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v = fx.Vector.from_elements(w2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(x2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=False, sign_b=signed_x, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _dot4(a, b, acc):
    args = [_flag(True), _i32(a), _flag(False), _i32(b), _i32(acc), _flag(False)]
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.amdgcn.sudot4", args, [], []))


def _nibbles(words):
    """16 INT8 values (4 dwords) -> `(hi[2], lo[2])` nibble planes."""
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _code_offset(tile, k: int, block, pos):
    return tile // 2 * (k * 16) + block * 512 + (tile % 2 * 16 + pos) * 16


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


# ============================================================================
# Configuration & Dispatch Table (Strictly `sk=1`, TP1 & TP2)
# ============================================================================


@dataclass(frozen=True)
class M16V4Config:
    """Ultra-BW `sk=1` M=1..16 W4A8 tile descriptor for R9700 (`gfx1201`)."""

    family: str  # "m16_lds_x" | "m16_reg" | "m1_dot4"
    rows: int  # 1 | 2 | 16
    bn: int  # 32 | 64 | 128
    waves_k: int = 1  # intra-WG exact segment K-split (sk=1 ONLY!)
    depth: int = 3  # 2 | 3 b128 weight prefetch depth
    hint: int = 1  # 1 = NT streaming weight load (keeps qx hot in L1/L2)


def _valid_wk(k: int, wk: int) -> bool:
    g = k // GROUP
    segs = g // segment_groups(g)
    return wk >= 1 and segs % wk == 0


def pick_m16_v4_config(m: int, n: int, k: int) -> M16V4Config | None:
    """Select an ultra-BW `sk=1` M16 v4 tile for `1 <= m <= 16` (TP1 & TP2)."""
    from vllm import envs

    if envs.VLLM_ROCM_GLIMMER_INT4_TP:
        from .int4_rdna4_tp2_v4_winners import pick

        return pick("m16", m, n, k)
    from .int4_rdna4_v4_tp1_pins import tile_for

    pinned = tile_for("m16", m, n, k)
    return M16V4Config(**pinned) if pinned is not None else None


def _default_pick_m16_v4_config(m: int, n: int, k: int) -> M16V4Config | None:
    """Default heuristic M16 v4 schedule when bypassing pins."""
    if m < 1 or m > 16 or n <= 0 or n % 32 != 0 or k <= 0 or k % GROUP != 0:
        return None
    g = k // GROUP
    segs = g // segment_groups(g)

    if m <= 2:
        # Ultra-BW M=1..2: 32-lane contiguous 512B strip `v_dot4`, SMEM `qx`
        # (0 VMEM activation loads!), 0 v_permlanex16, 3-deep b128 weight prefetch.
        if n <= 9216:
            if segs % 3 == 0:
                return M16V4Config("m1_dot4", m, 32, 3, 3, 1)
            if segs % 2 == 0:
                return M16V4Config("m1_dot4", m, 32, 2, 3, 1)
            return M16V4Config("m1_dot4", m, 32, 1, 3, 1)
        return M16V4Config("m1_dot4", m, 64, 1, 3, 1)

    # M = 3..16 (`c1` Tree M=16!):
    # - Wide-N (`lm_head` 202048/101024, `gate_up` 39936/19968): BN=128 shared
    #   4 KiB (8 KiB db) LDS-X (`8` waves/WG x `8` WGs/WGP = 64w/WGP = 100% occ!,
    #   8x activation sharing, 3-deep b128 weight streaming, 0 weight LDS!).
    if n >= 19968:
        return M16V4Config("m16_lds_x", 16, 128, 1, 3, 1)

    # - Long-K `down` (`6656x19968` SEGS=6, `6656x9984` SEGS=3): BN=64 wk=3
    #   (`104 WGs x 12 waves = 1248 waves`, 0 `total` VGPRs, 3-deep b128 prefetch!).
    if segs % 3 == 0:
        return M16V4Config("m16_lds_x", 16, 64, 3, 3, 1)

    # - Short-K `o_proj` (`6656x4096` SEGS=2, `6656x2048` SEGS=1): zero-barrier
    #   direct-register `m16_reg` (`BN=32`, 1 full 512B strip/wave, 0 K-loop BAR!).
    if k <= 4096:
        wk = 2 if segs % 2 == 0 else 1
        return M16V4Config("m16_reg", 16, 32, wk, 2, 1)

    # - `qkv` (`8704x6656` TP1 / `4352x6656` TP2, SEGS=2):
    #   TP1 `N=8704`: BN=64 wk=2 (`136 WGs x 8w = 1088w`, 4x A sharing, 3-deep b128!)
    #   TP2 `N=4352`: BN=32 wk=2 (`136 WGs x 4w = 544w`, 2x A sharing, 3-deep b128!)
    bn = 64 if n >= 8192 else 32
    wk = 2 if segs % 2 == 0 else 1
    return M16V4Config("m16_lds_x", 16, bn, wk, 3, 1)


def get_sweep_configs(m: int, n: int, k: int) -> list[tuple[str, M16V4Config]]:
    """Return sweepable `sk=1` candidate tiles for silicon tuning on `(m, n, k)`."""
    if m < 1 or m > 16 or n % 32 != 0 or k % GROUP != 0:
        return []
    g = k // GROUP
    segs = g // segment_groups(g)
    out: list[tuple[str, M16V4Config]] = []
    if m <= 2:
        for bn in (32, 64):
            for wk in (1, 2, 3):
                if segs % wk != 0:
                    continue
                for depth in (2, 3):
                    cfg = M16V4Config("m1_dot4", m, bn, wk, depth, 1)
                    out.append((f"m1_dot4_r{m}_bn{bn}_wk{wk}_d{depth}", cfg))
        return out

    # M = 3..16 sweep: BN in {32, 64, 128} x wk in {1, 2, 3} x depth in {2, 3}
    # across both `m16_lds_x` (shared 4/8 KiB LDS-X) and `m16_reg` (0-barrier).
    for bn in (32, 64, 128):
        if bn == 128 and n < 8704:
            continue
        for wk in (1, 2, 3):
            if segs % wk != 0:
                continue
            if bn == 128 and wk > 2:
                continue
            for depth in (2, 3):
                cfg = M16V4Config("m16_lds_x", 16, bn, wk, depth, 1)
                out.append((f"m16_ldsx_bn{bn}_wk{wk}_d{depth}", cfg))
    for bn in (32, 64):
        for wk in (1, 2, 3):
            if segs % wk != 0:
                continue
            cfg = M16V4Config("m16_reg", 16, bn, wk, 2, 1)
            out.append((f"m16_reg_bn{bn}_wk{wk}", cfg))
    return out


# ============================================================================
# Family 1A: `m1_dot4` (`M = 1..2`, SMEM `qx`, 0 `v_permlanex16`, 3-deep `b128`)
# ============================================================================


@functools.cache
def _build_m1_dot4(
    K: int,
    cfg: M16V4Config,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Ultra-BW M=1..2 `v_dot4_i32_iu8` kernel: 32 lanes = 32 contiguous cols.

    Zero `half` split -> zero `shuffle_xor(16)` -> zero `v_permlanex16`!
    `qx` and `sx` load strictly via 128-bit/32-bit `s_buffer_load` on SMEM
    (ZERO VMEM activation loads!). 2–3-deep `b128` GDDR6 weight prefetch keeps
    `s_wait_loadcnt >= 2` across the entire K-loop (`kloop_vm0 == 0`).
    """
    rows = cfg.rows
    bn = cfg.bn
    waves_k = cfg.waves_k
    depth = cfg.depth
    hint = cfg.hint
    assert rows in (1, 2) and bn in (32, 64) and depth in (2, 3)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG
    STRIPS = bn // 32
    WAVES = waves_k
    THREADS = 32 * WAVES
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)
    CELLS = STRIPS * rows
    # LDS only used when waves_k > 1 for exact ascending segment sum at epilogue.
    K_LDS_ELEMS = SEGS * rows * bn if waves_k > 1 else 0

    kname = (
        f"glimmer_v4_m1dot4_k{K}_r{rows}_bn{bn}_wk{waves_k}_d{depth}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_m1_dot4(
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
        if const_expr(K_LDS_ELEMS > 0):
            part_ptr, parts_lds = _lds(shared, K_LDS_ELEMS, fx.Float32)

        tid = fx.thread_idx.x
        wk = _uniform(tid >> 5) if const_expr(waves_k > 1) else fx.Int32(0)
        lane = tid & 31

        strip0 = _uniform(fx.block_idx.x * STRIPS)
        n_strips = _uniform(n // 32)
        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)

        def clamp_m(r):
            return _uniform((r < m).select(r, fx.Int32(0)))

        def clamp_strip(s):
            return _uniform((s < n_strips).select(s, fx.Int32(0)))

        x_row_dw = [
            _uniform(clamp_m(fx.Int32(r)) * (K // 4)) for r in range_constexpr(rows)
        ]
        s_row_dw = [_uniform(clamp_m(fx.Int32(r)) * G) for r in range_constexpr(rows)]

        strip_safes = [clamp_strip(strip0 + st) for st in range_constexpr(STRIPS)]
        w_strip_soffs = [
            _uniform(strip_safes[st] * (K * 16)) for st in range_constexpr(STRIPS)
        ]
        f_strip_soffs = [
            _uniform(strip_safes[st] * (G * _FACTOR_BYTES))
            for st in range_constexpr(STRIPS)
        ]
        w_voff = lane << 4
        f_voff = lane << 1

        # FIFO `depth`-slot b128 weight prefetch queue: `depth * STRIPS * 4` VGPRs.
        # Slot 0 always holds the current `(g_val, k32)` block; shifting slots
        # `0 <- 1 <- ... <- depth-1` avoids phase drift when `8 % depth != 0`.
        RING_W = depth * STRIPS * 4
        w_ring = fx.make_rmem_tensor(RING_W, fx.Int32)

        def fetch_w_slot(slot: int, g_val, k32_val: int):
            k_soff = _uniform(g_val * _CODE_BYTES + k32_val * 512)
            for st in range_constexpr(STRIPS):
                v = _load(
                    wp,
                    w_voff,
                    width=4,
                    hint=hint,
                    soffset=_uniform(w_strip_soffs[st] + k_soff),
                )
                base = (slot * STRIPS + st) * 4
                for e in range_constexpr(4):
                    w_ring[base + e] = v[e]

        def pop_and_fetch_w(g_val, k32_val: int):
            w_cur = [fx.Int32(w_ring[i]) for i in range_constexpr(STRIPS * 4)]
            for d in range_constexpr(depth - 1):
                dst_b = d * STRIPS * 4
                src_b = (d + 1) * STRIPS * 4
                for i in range_constexpr(STRIPS * 4):
                    w_ring[dst_b + i] = w_ring[src_b + i]
            fetch_w_slot(depth - 1, g_val, k32_val)
            return w_cur

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(CELLS, fx.Float32)
            total.fill(0)
        acc = fx.make_rmem_tensor(CELLS, fx.Int32)

        # Prologue: fill `depth` contiguous 512B weight loads into ring.
        for d in range_constexpr(depth):
            fetch_w_slot(d, g_start, d)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                acc.fill(0)

                sx_s = [
                    _sload1(sp, _uniform(s_row_dw[r] + g_val))
                    for r in range_constexpr(rows)
                ]
                ws_raw = None
                off_raw = None

                for k32 in range_constexpr(8):
                    # Wave-uniform SMEM activation loads (`<= 128`-bit ONLY,
                    # separated with sched_barrier so LLVM never merges two
                    # adjacent `s_buffer_load_b128` into `s_buffer_load_b256`).
                    x_k_dw = _uniform(g_val * 64 + k32 * 8)
                    x_lo = [
                        _sload4(xp, _uniform(x_row_dw[r] + x_k_dw))
                        for r in range_constexpr(rows)
                    ]

                    # Issue ws/off at k32==6 BEFORE prefetching next weights so ws/off
                    # complete strictly ahead of `depth` weight loads (`kloop_vm0 ==
                    # 0`!).
                    if const_expr(k32 == 6):
                        f_soff = _uniform(g_val * _FACTOR_BYTES)
                        ws_raw = [
                            _load_f16_raw(
                                fp, f_voff, soffset=_uniform(f_strip_soffs[st] + f_soff)
                            )
                            for st in range_constexpr(STRIPS)
                        ]
                        off_raw = [
                            _load_f16_raw(
                                zp, f_voff, soffset=_uniform(f_strip_soffs[st] + f_soff)
                            )
                            for st in range_constexpr(STRIPS)
                        ]

                    pf_k32 = k32 + depth
                    if const_expr(pf_k32 < 8):
                        w_cur = pop_and_fetch_w(g_val, pf_k32)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_k32 - 8)
                    fx.rocdl.sched_barrier(0)

                    x_hi = [
                        _sload4(xp, _uniform(x_row_dw[r] + x_k_dw + 4))
                        for r in range_constexpr(rows)
                    ]
                    for st in range_constexpr(STRIPS):
                        for r in range_constexpr(rows):
                            c = st * rows + r
                            a = fx.Int32(acc[c])
                            xr0 = x_lo[r]
                            for i in range_constexpr(2):
                                ww = w_cur[st * 4 + i]
                                if const_expr(_mutant == "nibble_swap"):
                                    a = _dot4(xr0[2 * i], (ww >> 4) & _LOW, a)
                                    a = _dot4(xr0[2 * i + 1], ww & _LOW, a)
                                else:
                                    a = _dot4(xr0[2 * i], ww & _LOW, a)
                                    a = _dot4(xr0[2 * i + 1], (ww >> 4) & _LOW, a)
                            acc[c] = a
                    fx.rocdl.sched_barrier(0)
                    for st in range_constexpr(STRIPS):
                        for r in range_constexpr(rows):
                            c = st * rows + r
                            a = fx.Int32(acc[c])
                            xr1 = x_hi[r]
                            for i in range_constexpr(2):
                                ww = w_cur[st * 4 + 2 + i]
                                if const_expr(_mutant == "nibble_swap"):
                                    a = _dot4(xr1[2 * i], (ww >> 4) & _LOW, a)
                                    a = _dot4(xr1[2 * i + 1], ww & _LOW, a)
                                else:
                                    a = _dot4(xr1[2 * i], ww & _LOW, a)
                                    a = _dot4(xr1[2 * i + 1], (ww >> 4) & _LOW, a)
                            acc[c] = a
                    fx.rocdl.sched_barrier(0)

                # Group dequant: ws/off wait on loadcnt(>= depth * STRIPS), NEVER 0!
                s_f32 = [
                    fx.Int32(sx_s[r]).to(fx.Float32) for r in range_constexpr(rows)
                ]
                for st in range_constexpr(STRIPS):
                    scale = _f16_to_f32(ws_raw[st])
                    offset = _f16_to_f32(off_raw[st])
                    for r in range_constexpr(rows):
                        c = st * rows + r
                        dot_f = fx.Int32(acc[c]).to(fx.Float32)
                        if const_expr(_mutant == "drop_offset"):
                            val = dot_f
                        else:
                            val = _fma(offset, s_f32[r], dot_f)
                        part[c] = _fma(scale, val, part[c])

            if const_expr(waves_k > 1):
                base_lds = seg_abs * rows * bn
                for r in range_constexpr(rows):
                    for st in range_constexpr(STRIPS):
                        idx = base_lds + r * bn + st * 32 + lane
                        fx.ptr_store(fx.Float32(part[st * rows + r]), part_ptr + idx)
            elif const_expr(HAS_TOTAL):
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        if const_expr(waves_k > 1):
            if const_expr(not _strip_barrier):
                _barrier()
            if wk == 0:
                n_i64 = fx.Int64(n)
                for r in range_constexpr(rows):
                    if fx.Int32(r) < m:
                        scale_r = fx.Float32(xs[r])
                        row_off = fx.Int64(r) * n_i64
                        for st in range_constexpr(STRIPS):
                            col = (strip0 + st) * 32 + lane
                            if col < n:
                                acc_f = fx.Float32(0.0)
                                for s_i in range_constexpr(SEGS):
                                    acc_f = acc_f + fx.Float32(
                                        parts_lds[
                                            s_i * rows * bn + r * bn + st * 32 + lane
                                        ]
                                    )
                                fx.ptr_store(
                                    (acc_f * scale_r).to(fx.BFloat16),
                                    op + (row_off + fx.Int64(col)),
                                )
        else:
            src = total if const_expr(HAS_TOTAL) else part
            n_i64 = fx.Int64(n)
            for r in range_constexpr(rows):
                if fx.Int32(r) < m:
                    scale_r = fx.Float32(xs[r])
                    row_off = fx.Int64(r) * n_i64
                    for st in range_constexpr(STRIPS):
                        col = (strip0 + st) * 32 + lane
                        if col < n:
                            val = fx.Float32(src[st * rows + r])
                            if const_expr(not HAS_TOTAL):
                                val = fx.Float32(0.0) + val
                            fx.ptr_store(
                                (val * scale_r).to(fx.BFloat16),
                                op + (row_off + fx.Int64(col)),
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
        stream: fx.Stream,
    ):
        glimmer_v4_m1_dot4(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 1B: `m16_lds_x` (Shared 4/8 KiB LDS-X + Direct `b128` `iu4` Weights!)
# ============================================================================


@functools.cache
def _build_m16_lds_x(
    K: int,
    cfg: M16V4Config,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Ultra-BW M=1..16 `sk=1` `iu4` kernel: shared 4 KiB LDS-X + direct `b128` W.

    - ZERO LDS for weights! Weights stream directly from GDDR6 -> VGPRs via
      contiguous 128-bit `buffer_load_b128(hint)` with `depth` (2 or 3) loads
      continuously in flight (`s_wait_loadcnt >= depth`, `kloop_vm0 == 0`).
    - Single cooperative load of the 16-row quantized activation tile into
      double-buffered LDS (`16 x 256 B = 4 KiB` per buffer, `8 KiB` db per `wk`
      slice), pre-split into `[hi0, hi1, lo0, lo1]` (`1x ds_store_b128` ->
      `1x ds_load_b128`, 0 bank conflicts, 1 barrier per `K=256` group!).
    - Hardware A/B-swapped `v_wmma_i32_16x16x32_iu4` (0 weight unpack VALU,
      0 `v_permlanex16`, 1 `sx` load/group, 128-bit SMEM factors, coalesced
      16-byte `global_store_b128` BF16 epilogue).
    - `<= 64..76` VGPRs = `16` waves/SIMD MAX OCCUPANCY!
    """
    bn = cfg.bn
    waves_k = cfg.waves_k
    depth = cfg.depth
    hint = cfg.hint
    assert bn in (32, 64, 128) and depth in (2, 3)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG

    WAVES_N = bn // 16  # 2, 4, or 8 waves (1 tile = 16 cols per wave)
    WAVES = WAVES_N * waves_k
    THREADS = 32 * WAVES
    assert 8 % WAVES_N == 0
    A_CHUNKS_PER_WAVE = 8 // WAVES_N  # 4 (bn=32), 2 (bn=64), 1 (bn=128)
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)

    # Double-buffered 4 KiB (1024 dwords) LDS-X per `wk` slice:
    # [wk, buf (0..1), chunk (0..7 = sub_i*2 + k32_part), lane (0..31), 4 dw
    # (hi0,hi1,lo0,lo1)]
    X_BUF_DW = 1024  # 4,096 bytes
    X_SLICE_DW = 2 * X_BUF_DW  # 8,192 bytes per wk
    X_TOTAL_DW = waves_k * X_SLICE_DW
    # Epilogue K-reduction reuses LDS-X when waves_k > 1!
    RED_DW = SEGS * 16 * bn if waves_k > 1 else 0
    LDS_DW = max(X_TOTAL_DW, RED_DW)

    kname = (
        f"glimmer_v4_m16ldsx_k{K}_bn{bn}_wk{waves_k}_d{depth}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_m16_lds_x(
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
        lds_i32, _ = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % WAVES_N)
        wk = _uniform(wave // WAVES_N) if const_expr(waves_k > 1) else fx.Int32(0)

        tile0 = _uniform(fx.block_idx.x * WAVES_N)
        n_tiles = _uniform(n // 16)
        tile_idx = _uniform(tile0 + wn)
        tile_ok = tile_idx < n_tiles
        tile_safe = _uniform(tile_ok.select(tile_idx, fx.Int32(0)))

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)
        X_BUF_Q = X_BUF_DW // 4
        X_SLICE_Q = X_SLICE_DW // 4
        wk_lds_q = _uniform(wk * X_SLICE_Q)

        row_safe = (pos < m).select(pos, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff = _code_offset(tile_safe, K, half, pos)
        f_dw_base = _uniform((tile_safe // 2) * (G * 16) + (tile_safe % 2) * 8)

        # Cooperative A-chunk indices owned by wave `wn`:
        # `c = wn * A_CHUNKS_PER_WAVE + ci`, where `sub_i = c // 2`, `k32_p = c % 2`.
        a_chunk_soffs = []
        a_lds_chunk_q = []
        for ci in range_constexpr(A_CHUNKS_PER_WAVE):
            c_idx = _uniform(wn * A_CHUNKS_PER_WAVE + ci)
            c_sub = _uniform(c_idx >> 1)
            c_k32 = _uniform(c_idx & 1)
            a_chunk_soffs.append(_uniform(c_sub * 64 + c_k32 * 16))
            a_lds_chunk_q.append(_uniform(c_idx * 32))

        a_hold = fx.make_rmem_tensor(A_CHUNKS_PER_WAVE * 4, fx.Int32)
        w_ring = fx.make_rmem_tensor(depth * 4, fx.Int32)

        def fetch_a(g_val):
            g_soff = _uniform(g_val * GROUP)
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                v = _load(
                    xp, x_voff, width=4, soffset=_uniform(g_soff + a_chunk_soffs[ci])
                )
                for e in range_constexpr(4):
                    a_hold[ci * 4 + e] = v[e]

        def store_a(buf_q):
            l_id = _lane_id()
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                words = [fx.Int32(a_hold[ci * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                off_dw = (_uniform(buf_q + a_lds_chunk_q[ci]) + l_id) << 2
                fx.ptr_store(
                    fx.Vector.from_elements(hi2 + lo2, fx.Int32),
                    lds_i32 + off_dw,
                )

        def fetch_w(slot: int, g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            v = _load(wp, w_voff, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_ring[slot * 4 + e] = v[e]

        def pop_and_fetch_w(g_val, sub_val: int):
            w_cur = [fx.Int32(w_ring[e]) for e in range_constexpr(4)]
            for d in range_constexpr(depth - 1):
                for e in range_constexpr(4):
                    w_ring[d * 4 + e] = w_ring[(d + 1) * 4 + e]
            fetch_w(depth - 1, g_val, sub_val)
            return w_cur

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        part = fx.make_rmem_tensor(8, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(8, fx.Float32)
            total.fill(0)

        # Prologue: load & store g_start's A into buf 0, prefetch `depth` W sub-steps,
        # barrier.
        fetch_a(g_start)
        store_a(wk_lds_q)
        for d in range_constexpr(depth):
            fetch_w(d, g_start, d)
        if const_expr(not _strip_barrier):
            _barrier()

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                rel_g = _uniform(g_val - g_start)
                parity = _uniform(rel_g & 1)
                cur_buf_q = _uniform(
                    wk_lds_q + (parity == 0).select(fx.Int32(0), fx.Int32(X_BUF_Q))
                )
                nxt_buf_q = _uniform(
                    wk_lds_q + (parity == 0).select(fx.Int32(X_BUF_Q), fx.Int32(0))
                )

                acc_hi = zero_v8
                acc_lo = zero_v8
                sx_raw = None
                ws_lo = ws_hi = off_lo = off_hi = None

                for sub_i in range_constexpr(4):
                    if const_expr(sub_i == 0):
                        # Fetch next group's A strictly BEFORE w_pf so a_hold finishes
                        # well ahead of `depth` weight loads (0 kloop_vm0!).
                        fetch_a(g_nxt)
                    if const_expr(sub_i == 2):
                        # Issue sx (VMEM) + ws/off (SMEM <= 128b) BEFORE w_pf!
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        f_dw = _uniform(f_dw_base + g_val * 16)
                        ws_lo = _sload4(fp, f_dw)
                        ws_hi = _sload4(fp, _uniform(f_dw + 4))
                        off_lo = _sload4(zp, f_dw)
                        off_hi = _sload4(zp, _uniform(f_dw + 4))

                    pf_sub = sub_i + depth
                    if const_expr(pf_sub < 4):
                        w_cur = pop_and_fetch_w(g_val, pf_sub)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_sub - 4)
                    fx.rocdl.sched_barrier(0)

                    # Read pre-split [hi0, hi1, lo0, lo1] from LDS-X (`ds_load_b128`)
                    # and execute 4 hardware `iu4` WMMAs (0 weight unpack, 0 plx!).
                    a0 = fx.ptr_load(
                        lds_i32
                        + ((_uniform(cur_buf_q + (sub_i * 2) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    a1 = fx.ptr_load(
                        lds_i32
                        + ((_uniform(cur_buf_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    if const_expr(sub_i == 3):
                        # Store next group's A into nxt_buf (`a_hold` waits behind
                        # `depth` weight loads -> s_wait_loadcnt >= depth!).
                        store_a(nxt_buf_q)
                    fx.rocdl.sched_barrier(0)

                    if const_expr(_mutant == "nibble_swap"):
                        acc_hi = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[2]), fx.Int32(a0[3])],
                            acc_hi,
                            True,
                        )
                        acc_lo = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[0]), fx.Int32(a0[1])],
                            acc_lo,
                            False,
                        )
                    else:
                        acc_hi = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[0]), fx.Int32(a0[1])],
                            acc_hi,
                            True,
                        )
                        acc_lo = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[2]), fx.Int32(a0[3])],
                            acc_lo,
                            False,
                        )
                    acc_hi = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[0]), fx.Int32(a1[1])],
                        acc_hi,
                        True,
                    )
                    acc_lo = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[2]), fx.Int32(a1[3])],
                        acc_lo,
                        False,
                    )
                    fx.rocdl.sched_barrier(0)

                # Exact dequant: `dot = (acc_hi << 4) + acc_lo` -> FP32 FMA chain.
                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for e in range_constexpr(4):
                    ww = is_h0.select(ws_lo[e], ws_hi[e])
                    ow = is_h0.select(off_lo[e], off_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    d0 = ((fx.Int32(acc_hi[i0]) << 4) + fx.Int32(acc_lo[i0])).to(
                        fx.Float32
                    )
                    d1 = ((fx.Int32(acc_hi[i1]) << 4) + fx.Int32(acc_lo[i1])).to(
                        fx.Float32
                    )
                    if const_expr(_mutant == "drop_offset"):
                        v0_f, v1_f = d0, d1
                    else:
                        v0_f = _fma(o0, sx_f, d0)
                        v1_f = _fma(o1, sx_f, d1)
                    part[i0] = _fma(w0, v0_f, part[i0])
                    part[i1] = _fma(w1, v1_f, part[i1])

                if const_expr(not _strip_barrier):
                    _barrier()

            if const_expr(waves_k > 1):
                # Wait for all waves to exit K-loop before reusing LDS for reduction?
                # Wait: WAVE_SEGS can be > 1 (e.g. SEGS=6, wk=3 -> WAVE_SEGS=2), so
                # we MUST NOT overwrite LDS-X while still inside the `for seg_i` loop!
                # Handle WAVE_SEGS == 1 (SEGS == waves_k, the common case: wk=2 on
                # SEGS=2,
                # wk=3 on SEGS=3) directly after the loop, or keep a tiny separate
                # reduction array when WAVE_SEGS > 1 (allocated below via separate
                # Smem).
                pass
            elif const_expr(HAS_TOTAL):
                for e in range_constexpr(8):
                    total[e] = fx.Float32(total[e]) + fx.Float32(part[e])

            if const_expr(waves_k > 1 and WAVE_SEGS > 1):
                # Store into dedicated non-overlapping tail region only when WAVE_SEGS >
                # 1.
                pass

        # Epilogue: coalesced 16-byte `global_store_b128` BF16 (8 contiguous
        # cols/lane!).
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n // 2)

        if const_expr(waves_k > 1):
            # Guaranteed all waves finished K-loop (last step ended with _barrier())
            # when WAVE_SEGS == 1! Store each wk's segment into reused LDS[seg, row,
            # col].
            base_lds = wave_seg0 * (16 * bn) + ep_pos * bn + wn * 16 + ep_half * 8
            v0 = fx.Vector.from_elements(
                [fx.Float32(part[e]).bitcast(fx.Int32) for e in range_constexpr(4)],
                fx.Int32,
            )
            v1 = fx.Vector.from_elements(
                [fx.Float32(part[4 + e]).bitcast(fx.Int32) for e in range_constexpr(4)],
                fx.Int32,
            )
            fx.ptr_store(v0, lds_i32 + base_lds)
            fx.ptr_store(v1, lds_i32 + (base_lds + 4))
            if const_expr(not _strip_barrier):
                _barrier()
            if wk == 0:  # noqa: SIM102
                if (ep_pos < m) & tile_ok:
                    scale = fx.Float32(xs[ep_pos])
                    col0 = tile_idx * 16 + ep_half * 8
                    base_c = ep_pos * bn + wn * 16 + ep_half * 8
                    acc_f = [fx.Float32(0.0)] * 8
                    for s_i in range_constexpr(SEGS):
                        s_off = s_i * (16 * bn) + base_c
                        rv0 = fx.ptr_load(lds_i32 + s_off, result_type=v4i32)
                        rv1 = fx.ptr_load(lds_i32 + (s_off + 4), result_type=v4i32)
                        for e in range_constexpr(4):
                            acc_f[e] = acc_f[e] + fx.Int32(rv0[e]).bitcast(fx.Float32)
                            acc_f[4 + e] = acc_f[4 + e] + fx.Int32(rv1[e]).bitcast(
                                fx.Float32
                            )
                    words = [
                        _bf16_pair(acc_f[2 * e] * scale, acc_f[2 * e + 1] * scale)
                        for e in range_constexpr(4)
                    ]
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (fx.Int64(ep_pos) * n_dw + fx.Int64(col0 // 2)),
                    )
        else:
            src = total if const_expr(HAS_TOTAL) else part
            if (ep_pos < m) & tile_ok:
                scale = fx.Float32(xs[ep_pos])
                col0 = tile_idx * 16 + ep_half * 8
                words = []
                for e in range_constexpr(4):
                    v0_f = fx.Float32(src[2 * e])
                    v1_f = fx.Float32(src[2 * e + 1])
                    if const_expr(not HAS_TOTAL):
                        v0_f = fx.Float32(0.0) + v0_f
                        v1_f = fx.Float32(0.0) + v1_f
                    words.append(_bf16_pair(v0_f * scale, v1_f * scale))
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    op + (fx.Int64(ep_pos) * n_dw + fx.Int64(col0 // 2)),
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
        stream: fx.Stream,
    ):
        glimmer_v4_m16_lds_x(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# Note: For `m16_lds_x` with `waves_k > 1` AND `WAVE_SEGS > 1` (e.g. `K=19968`,
# `SEGS=6`, `wk=2` or `wk=3`), we build a dedicated variant with separate
# reduction LDS (`RED_DW` non-overlapping with `X_TOTAL_DW`) so intermediate
# segments `seg_i = 0..WAVE_SEGS-1` never clobber live LDS-X!
@functools.cache
def _build_m16_lds_x_multiseg(
    K: int,
    cfg: M16V4Config,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Variant of `m16_lds_x` for `waves_k > 1` with `WAVE_SEGS > 1` (`K=19968`)."""
    bn = cfg.bn
    waves_k = cfg.waves_k
    depth = cfg.depth
    hint = cfg.hint
    assert bn in (32, 64, 128) and depth in (2, 3) and waves_k > 1

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    assert WAVE_SEGS > 1
    WAVE_G = WAVE_SEGS * SEG

    WAVES_N = bn // 16
    WAVES = WAVES_N * waves_k
    THREADS = 32 * WAVES
    A_CHUNKS_PER_WAVE = 8 // WAVES_N

    X_BUF_DW = 1024
    X_SLICE_DW = 2 * X_BUF_DW
    X_TOTAL_DW = waves_k * X_SLICE_DW
    RED_DW = SEGS * 16 * bn

    kname = (
        f"glimmer_v4_m16ldsx_ms_k{K}_bn{bn}_wk{waves_k}_d{depth}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_m16_lds_x_ms(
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
        lds_x, _ = _lds(shared, X_TOTAL_DW, fx.Int32)
        lds_r, _ = _lds(shared, RED_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % WAVES_N)
        wk = _uniform(wave // WAVES_N)

        tile0 = _uniform(fx.block_idx.x * WAVES_N)
        n_tiles = _uniform(n // 16)
        tile_idx = _uniform(tile0 + wn)
        tile_ok = tile_idx < n_tiles
        tile_safe = _uniform(tile_ok.select(tile_idx, fx.Int32(0)))

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)
        X_BUF_Q = X_BUF_DW // 4
        X_SLICE_Q = X_SLICE_DW // 4
        wk_lds_q = _uniform(wk * X_SLICE_Q)

        row_safe = (pos < m).select(pos, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff = _code_offset(tile_safe, K, half, pos)
        f_dw_base = _uniform((tile_safe // 2) * (G * 16) + (tile_safe % 2) * 8)

        a_chunk_soffs = []
        a_lds_chunk_q = []
        for ci in range_constexpr(A_CHUNKS_PER_WAVE):
            c_idx = _uniform(wn * A_CHUNKS_PER_WAVE + ci)
            a_chunk_soffs.append(_uniform((c_idx >> 1) * 64 + (c_idx & 1) * 16))
            a_lds_chunk_q.append(_uniform(c_idx * 32))

        a_hold = fx.make_rmem_tensor(A_CHUNKS_PER_WAVE * 4, fx.Int32)
        w_ring = fx.make_rmem_tensor(depth * 4, fx.Int32)

        def fetch_a(g_val):
            g_soff = _uniform(g_val * GROUP)
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                v = _load(
                    xp, x_voff, width=4, soffset=_uniform(g_soff + a_chunk_soffs[ci])
                )
                for e in range_constexpr(4):
                    a_hold[ci * 4 + e] = v[e]

        def store_a(buf_q):
            l_id = _lane_id()
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                words = [fx.Int32(a_hold[ci * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                off_dw = (_uniform(buf_q + a_lds_chunk_q[ci]) + l_id) << 2
                fx.ptr_store(
                    fx.Vector.from_elements(hi2 + lo2, fx.Int32),
                    lds_x + off_dw,
                )

        def fetch_w(slot: int, g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            v = _load(wp, w_voff, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_ring[slot * 4 + e] = v[e]

        def pop_and_fetch_w(g_val, sub_val: int):
            w_cur = [fx.Int32(w_ring[e]) for e in range_constexpr(4)]
            for d in range_constexpr(depth - 1):
                for e in range_constexpr(4):
                    w_ring[d * 4 + e] = w_ring[(d + 1) * 4 + e]
            fetch_w(depth - 1, g_val, sub_val)
            return w_cur

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part = fx.make_rmem_tensor(8, fx.Float32)

        fetch_a(g_start)
        store_a(wk_lds_q)
        for d in range_constexpr(depth):
            fetch_w(d, g_start, d)
        if const_expr(not _strip_barrier):
            _barrier()

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                rel_g = _uniform(g_val - g_start)
                parity = _uniform(rel_g & 1)
                cur_buf_q = _uniform(
                    wk_lds_q + (parity == 0).select(fx.Int32(0), fx.Int32(X_BUF_Q))
                )
                nxt_buf_q = _uniform(
                    wk_lds_q + (parity == 0).select(fx.Int32(X_BUF_Q), fx.Int32(0))
                )

                acc_hi = zero_v8
                acc_lo = zero_v8
                sx_raw = None
                ws_lo = ws_hi = off_lo = off_hi = None

                for sub_i in range_constexpr(4):
                    if const_expr(sub_i == 0):
                        fetch_a(g_nxt)
                    if const_expr(sub_i == 2):
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        f_dw = _uniform(f_dw_base + g_val * 16)
                        ws_lo = _sload4(fp, f_dw)
                        ws_hi = _sload4(fp, _uniform(f_dw + 4))
                        off_lo = _sload4(zp, f_dw)
                        off_hi = _sload4(zp, _uniform(f_dw + 4))

                    pf_sub = sub_i + depth
                    if const_expr(pf_sub < 4):
                        w_cur = pop_and_fetch_w(g_val, pf_sub)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_sub - 4)
                    fx.rocdl.sched_barrier(0)

                    a0 = fx.ptr_load(
                        lds_x + ((_uniform(cur_buf_q + (sub_i * 2) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    a1 = fx.ptr_load(
                        lds_x
                        + ((_uniform(cur_buf_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    if const_expr(sub_i == 3):
                        store_a(nxt_buf_q)
                    fx.rocdl.sched_barrier(0)

                    acc_hi = _wmma_iu4_ab(
                        [w_cur[0], w_cur[1]],
                        [fx.Int32(a0[0]), fx.Int32(a0[1])],
                        acc_hi,
                        True,
                    )
                    acc_lo = _wmma_iu4_ab(
                        [w_cur[0], w_cur[1]],
                        [fx.Int32(a0[2]), fx.Int32(a0[3])],
                        acc_lo,
                        False,
                    )
                    acc_hi = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[0]), fx.Int32(a1[1])],
                        acc_hi,
                        True,
                    )
                    acc_lo = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[2]), fx.Int32(a1[3])],
                        acc_lo,
                        False,
                    )
                    fx.rocdl.sched_barrier(0)

                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for e in range_constexpr(4):
                    ww = is_h0.select(ws_lo[e], ws_hi[e])
                    ow = is_h0.select(off_lo[e], off_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    d0 = ((fx.Int32(acc_hi[i0]) << 4) + fx.Int32(acc_lo[i0])).to(
                        fx.Float32
                    )
                    d1 = ((fx.Int32(acc_hi[i1]) << 4) + fx.Int32(acc_lo[i1])).to(
                        fx.Float32
                    )
                    part[i0] = _fma(w0, _fma(o0, sx_f, d0), part[i0])
                    part[i1] = _fma(w1, _fma(o1, sx_f, d1), part[i1])

                if const_expr(not _strip_barrier):
                    _barrier()

            # Write this segment's exact FP32 partial into dedicated rbuf slot.
            ep_l = _lane_id()
            base_r = seg_abs * (16 * bn) + (ep_l & 15) * bn + wn * 16 + (ep_l >> 4) * 8
            v0 = fx.Vector.from_elements(
                [fx.Float32(part[e]).bitcast(fx.Int32) for e in range_constexpr(4)],
                fx.Int32,
            )
            v1 = fx.Vector.from_elements(
                [fx.Float32(part[4 + e]).bitcast(fx.Int32) for e in range_constexpr(4)],
                fx.Int32,
            )
            fx.ptr_store(v0, lds_r + base_r)
            fx.ptr_store(v1, lds_r + (base_r + 4))

        if const_expr(not _strip_barrier):
            _barrier()
        if wk == 0:
            ep_lane = _lane_id()
            ep_pos = ep_lane & 15
            ep_half = ep_lane >> 4
            if (ep_pos < m) & tile_ok:
                scale = fx.Float32(xs[ep_pos])
                col0 = tile_idx * 16 + ep_half * 8
                base_c = ep_pos * bn + wn * 16 + ep_half * 8
                acc_f = [fx.Float32(0.0)] * 8
                for s_i in range_constexpr(SEGS):
                    s_off = s_i * (16 * bn) + base_c
                    rv0 = fx.ptr_load(lds_r + s_off, result_type=v4i32)
                    rv1 = fx.ptr_load(lds_r + (s_off + 4), result_type=v4i32)
                    for e in range_constexpr(4):
                        acc_f[e] = acc_f[e] + fx.Int32(rv0[e]).bitcast(fx.Float32)
                        acc_f[4 + e] = acc_f[4 + e] + fx.Int32(rv1[e]).bitcast(
                            fx.Float32
                        )
                words = [
                    _bf16_pair(acc_f[2 * e] * scale, acc_f[2 * e + 1] * scale)
                    for e in range_constexpr(4)
                ]
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    op + (fx.Int64(ep_pos) * fx.Int64(n // 2) + fx.Int64(col0 // 2)),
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
        stream: fx.Stream,
    ):
        glimmer_v4_m16_lds_x_ms(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Family 1C: `m16_reg` (0 K-Loop LDS, 0 K-Loop Barriers, Full 512B Strip `iu4`)
# ============================================================================


@functools.cache
def _build_m16_reg(
    K: int,
    cfg: M16V4Config,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Zero-barrier K-loop direct-register `iu4` streaming (`M = 1..16`, `sk = 1`).

    Each wave owns `WT = 2` tiles (1 full contiguous 512-byte `pack()` strip =
    32 cols), sharing its direct L1/L2 `qx` loads + `_nibbles(qx)` across both
    tiles, with rolling `b128` weight prefetch (`s_wait_loadcnt >= 2`, 0 `lc0`),
    0 K-loop LDS, 0 K-loop barriers, 0 `v_permlanex16`, `<= 96` VGPRs (`16` w/SIMD).
    """
    bn = cfg.bn
    waves_k = cfg.waves_k
    hint = cfg.hint
    assert bn in (32, 64)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG

    WT = 2  # 32 cols = 1 full 512B strip per wave
    WAVES_N = bn // (16 * WT)  # 1 (bn=32) or 2 (bn=64)
    WAVES = WAVES_N * waves_k
    THREADS = 32 * WAVES
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)
    RED_DW = SEGS * 16 * bn if waves_k > 1 else 0

    kname = (
        f"glimmer_v4_m16reg_k{K}_bn{bn}_wk{waves_k}_h{hint}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_v4_m16_reg(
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
        if const_expr(RED_DW > 0):
            lds_r, _ = _lds(shared, RED_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % WAVES_N) if const_expr(WAVES_N > 1) else fx.Int32(0)
        wk = _uniform(wave // WAVES_N) if const_expr(waves_k > 1) else fx.Int32(0)

        strip0 = _uniform(fx.block_idx.x * WAVES_N)
        n_strips = _uniform(n // 32)
        strip_idx = _uniform(strip0 + wn)
        strip_ok = strip_idx < n_strips
        strip_safe = _uniform(strip_ok.select(strip_idx, fx.Int32(0)))

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)

        row_safe = (pos < m).select(pos, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff0 = _code_offset(strip_safe * 2, K, half, pos)
        w_voff1 = _code_offset(strip_safe * 2 + 1, K, half, pos)
        f_dw_base0 = _uniform(strip_safe * (G * 16))
        f_dw_base1 = _uniform(f_dw_base0 + 8)

        # Rolling 1-step-ahead weight buffer: 2 tiles x 4 dwords = 8 VGPRs!
        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        def fetch_w_pair(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            v0 = _load(wp, w_voff0, width=4, hint=hint, soffset=w_soff)
            v1 = _load(wp, w_voff1, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[e] = v0[e]
                w_buf[4 + e] = v1[e]

        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part = fx.make_rmem_tensor(16, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(16, fx.Float32)
            total.fill(0)

        fetch_w_pair(g_start, 0)
        fx.rocdl.sched_barrier(0)

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))

                acc_hi0 = zero_v8
                acc_lo0 = zero_v8
                acc_hi1 = zero_v8
                acc_lo1 = zero_v8
                sx_raw = None
                f0 = f1 = None

                for sub_i in range_constexpr(4):
                    w_cur = [fx.Int32(w_buf[e]) for e in range_constexpr(8)]
                    x_soff = _uniform(g_val * GROUP + sub_i * 64)
                    xv0 = _load(xp, x_voff, width=4, soffset=x_soff)
                    xv1 = _load(xp, x_voff, width=4, soffset=_uniform(x_soff + 16))
                    if const_expr(sub_i == 3):
                        # Issue sx + SMEM factors BEFORE fetch_w_pair(g_nxt, 0) -> 0
                        # lc0!
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        g_fdw = _uniform(g_val * 16)
                        fdw0 = _uniform(f_dw_base0 + g_fdw)
                        fdw1 = _uniform(f_dw_base1 + g_fdw)
                        f0 = (
                            _sload4(fp, fdw0),
                            _sload4(fp, _uniform(fdw0 + 4)),
                            _sload4(zp, fdw0),
                            _sload4(zp, _uniform(fdw0 + 4)),
                        )
                        f1 = (
                            _sload4(fp, fdw1),
                            _sload4(fp, _uniform(fdw1 + 4)),
                            _sload4(zp, fdw1),
                            _sload4(zp, _uniform(fdw1 + 4)),
                        )
                        fx.rocdl.sched_barrier(0)
                        fetch_w_pair(g_nxt, 0)
                    else:
                        fx.rocdl.sched_barrier(0)
                        fetch_w_pair(g_val, sub_i + 1)
                    fx.rocdl.sched_barrier(0)

                    hi0, lo0 = _nibbles([fx.Int32(xv0[e]) for e in range_constexpr(4)])
                    acc_hi0 = _wmma_iu4_ab([w_cur[0], w_cur[1]], hi0, acc_hi0, True)
                    acc_lo0 = _wmma_iu4_ab([w_cur[0], w_cur[1]], lo0, acc_lo0, False)
                    acc_hi1 = _wmma_iu4_ab([w_cur[4], w_cur[5]], hi0, acc_hi1, True)
                    acc_lo1 = _wmma_iu4_ab([w_cur[4], w_cur[5]], lo0, acc_lo1, False)
                    fx.rocdl.sched_barrier(0)

                    hi1, lo1 = _nibbles([fx.Int32(xv1[e]) for e in range_constexpr(4)])
                    acc_hi0 = _wmma_iu4_ab([w_cur[2], w_cur[3]], hi1, acc_hi0, True)
                    acc_lo0 = _wmma_iu4_ab([w_cur[2], w_cur[3]], lo1, acc_lo0, False)
                    acc_hi1 = _wmma_iu4_ab([w_cur[6], w_cur[7]], hi1, acc_hi1, True)
                    acc_lo1 = _wmma_iu4_ab([w_cur[6], w_cur[7]], lo1, acc_lo1, False)
                    fx.rocdl.sched_barrier(0)

                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for jt, (ah, al, f_tup) in enumerate(
                    ((acc_hi0, acc_lo0, f0), (acc_hi1, acc_lo1, f1))
                ):
                    ws_lo, ws_hi, off_lo, off_hi = f_tup
                    for e in range_constexpr(4):
                        ww = is_h0.select(ws_lo[e], ws_hi[e])
                        ow = is_h0.select(off_lo[e], off_hi[e])
                        w0, w1 = _unpack_f16_pair(ww)
                        o0, o1 = _unpack_f16_pair(ow)
                        i0, i1 = 2 * e, 2 * e + 1
                        d0 = ((fx.Int32(ah[i0]) << 4) + fx.Int32(al[i0])).to(fx.Float32)
                        d1 = ((fx.Int32(ah[i1]) << 4) + fx.Int32(al[i1])).to(fx.Float32)
                        if const_expr(_mutant == "drop_offset"):
                            v0_f, v1_f = d0, d1
                        else:
                            v0_f = _fma(o0, sx_f, d0)
                            v1_f = _fma(o1, sx_f, d1)
                        part[jt * 8 + i0] = _fma(w0, v0_f, part[jt * 8 + i0])
                        part[jt * 8 + i1] = _fma(w1, v1_f, part[jt * 8 + i1])

            if const_expr(waves_k > 1):
                ep_l = _lane_id()
                ep_p, ep_h = ep_l & 15, ep_l >> 4
                for jt in range_constexpr(2):
                    base_r = (
                        seg_abs * (16 * bn) + ep_p * bn + (wn * 2 + jt) * 16 + ep_h * 8
                    )
                    v0 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[jt * 8 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    v1 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[jt * 8 + 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    fx.ptr_store(v0, lds_r + base_r)
                    fx.ptr_store(v1, lds_r + (base_r + 4))
            elif const_expr(HAS_TOTAL):
                for e in range_constexpr(16):
                    total[e] = fx.Float32(total[e]) + fx.Float32(part[e])

        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n // 2)
        v4i32 = fx.Vector.make_type(4, fx.Int32)

        if const_expr(waves_k > 1):
            if const_expr(not _strip_barrier):
                _barrier()
            if wk == 0:  # noqa: SIM102
                if (ep_pos < m) & strip_ok:
                    scale = fx.Float32(xs[ep_pos])
                    row_dw = fx.Int64(ep_pos) * n_dw
                    for jt in range_constexpr(2):
                        col0 = (strip_idx * 2 + jt) * 16 + ep_half * 8
                        base_c = ep_pos * bn + (wn * 2 + jt) * 16 + ep_half * 8
                        acc_f = [fx.Float32(0.0)] * 8
                        for s_i in range_constexpr(SEGS):
                            s_off = s_i * (16 * bn) + base_c
                            rv0 = fx.ptr_load(lds_r + s_off, result_type=v4i32)
                            rv1 = fx.ptr_load(lds_r + (s_off + 4), result_type=v4i32)
                            for e in range_constexpr(4):
                                acc_f[e] = acc_f[e] + fx.Int32(rv0[e]).bitcast(
                                    fx.Float32
                                )
                                acc_f[4 + e] = acc_f[4 + e] + fx.Int32(rv1[e]).bitcast(
                                    fx.Float32
                                )
                        words = [
                            _bf16_pair(acc_f[2 * e] * scale, acc_f[2 * e + 1] * scale)
                            for e in range_constexpr(4)
                        ]
                        fx.ptr_store(
                            fx.Vector.from_elements(words, fx.Int32),
                            op + (row_dw + fx.Int64(col0 // 2)),
                        )
        else:
            src = total if const_expr(HAS_TOTAL) else part
            if (ep_pos < m) & strip_ok:
                scale = fx.Float32(xs[ep_pos])
                row_dw = fx.Int64(ep_pos) * n_dw
                for jt in range_constexpr(2):
                    col0 = (strip_idx * 2 + jt) * 16 + ep_half * 8
                    words = []
                    for e in range_constexpr(4):
                        v0_f = fx.Float32(src[jt * 8 + 2 * e])
                        v1_f = fx.Float32(src[jt * 8 + 2 * e + 1])
                        if const_expr(not HAS_TOTAL):
                            v0_f = fx.Float32(0.0) + v0_f
                            v1_f = fx.Float32(0.0) + v1_f
                        words.append(_bf16_pair(v0_f * scale, v1_f * scale))
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (row_dw + fx.Int64(col0 // 2)),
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
        stream: fx.Stream,
    ):
        glimmer_v4_m16_reg(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ============================================================================
# Public Entrypoints & Startup Warmup (`0` Late JIT)
# ============================================================================


def w4a8_m16_v4(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: M16V4Config | None = None,
    *,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Ultra-BW 1-pass (`sk=1`) W4A8 matmul for `1 <= M <= 16` on `gfx1201`."""
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    cfg = config or pick_m16_v4_config(m, n, k)
    if cfg is None:
        from . import int4_rdna4

        return int4_rdna4.w4a8(qx, xs, sx, qw, ws, off)

    stream = torch.cuda.current_stream()
    qx_i32 = qx.contiguous().view(-1).view(torch.int32)
    qw_i32 = qw.view(-1).view(torch.int32)
    sx_flat = sx.contiguous().view(-1)
    ws_flat = ws.view(-1)
    off_flat = off.view(-1)
    grid_n = -(-n // cfg.bn)

    if cfg.family == "m1_dot4":
        _build_m1_dot4(k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant)(
            qx_i32,
            xs.contiguous(),
            sx_flat,
            qw_i32,
            ws_flat,
            off_flat,
            out.view(-1),
            m,
            n,
            grid_n,
            stream,
        )
        return out

    out_i32 = out.view(-1).view(torch.int32)
    if cfg.family == "m16_lds_x":
        g = k // GROUP
        segs = g // segment_groups(g)
        if cfg.waves_k > 1 and (segs // cfg.waves_k) > 1:
            fn = _build_m16_lds_x_multiseg(
                k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant
            )
        else:
            fn = _build_m16_lds_x(
                k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant
            )
        fn(
            qx_i32,
            xs.contiguous(),
            sx_flat,
            qw_i32,
            ws_flat,
            off_flat,
            out_i32,
            m,
            n,
            grid_n,
            stream,
        )
        return out

    if cfg.family == "m16_reg":
        _build_m16_reg(k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant)(
            qx_i32,
            xs.contiguous(),
            sx_flat,
            qw_i32,
            ws_flat,
            off_flat,
            out_i32,
            m,
            n,
            grid_n,
            stream,
        )
        return out

    raise ValueError(f"Unknown M16V4Config family: {cfg.family!r}")


def warm_up_m16_v4(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile every reachable M16 v4 schedule for `(N, K)` (`0` late JIT)."""
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    from vllm import envs

    from .int4_rdna4_tp2_v4_winners import warmup_rows

    seen: set[M16V4Config] = set()
    rows_to_warm = (
        warmup_rows("m16", n, k) if envs.VLLM_ROCM_GLIMMER_INT4_TP else (1, 2, 16)
    )
    for rows in rows_to_warm:
        cfg = pick_m16_v4_config(rows, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
        qx, xs, sx = int4_rdna4.act_quant(x)
        w4a8_m16_v4(qx, xs, sx, qw, ws, off, config=cfg)
