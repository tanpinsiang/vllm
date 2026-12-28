# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ATT-guided stall-killer Split-Wave fused W4A8 gate+up+SwiGLU v2 for R9700
(`gfx1201`), `M=17..64`.

Opt-in behind `VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2=1` (default OFF); tiles
are chosen by `VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC`.

Directly attacks the top 4 stall PCs (66.1% of all wave stalls) uncovered by
the `cr97-g0-106` R9700 hardware thread trace of `swg_64x64_f4m1n4_d1_h0`:
1. **Zero-`kmcnt` 1-K-group-ahead scalar factor prefetch (`24.5%` + `2.0%` of
   all stalls):** Original `swg` let LLVM sink all 4 `s_buffer_load_b128`
   factor loads to the bottom of the K-loop right before `s_wait_kmcnt 0x0`,
   stalling up to 4,345 cycles/group. `swg2` prefetches group 0 in the
   prologue, selects lane factors immediately after `frag_group 0`, runs
   `dequant(frag_group 0)` immediately (freeing 16 VGPRs before `frag_group 1`),
   and refills `fac(g+1)` into the exact same 16 SGPRs locked ABOVE
   `frag_group 1` with `_sched_barrier(0)` — hiding factor loads across a full
   K-group with +0 SGPR overhead.
2. **Exact 32 KiB LDS cliff fix (`33,280 B -> 32,768 B` at `BM=64`):** Removes
   `sx` from double-buffered LDS (loading `sx` into VGPRs alongside `qx`),
   raising R9700 WGP occupancy from 3 WGs/WGP (24w/WGP) to 4 WGs/WGP (32w/WGP,
   +33% occupancy).
3. **100% coalesced 128B-row `qx` staging (`4x` fewer cache lines/load):**
   Replaces strided `stride=K` `qx` loads (16 cache lines per `b128`) with
   contiguous 4-row x 128B loads (4 cache lines per `b128`), keeping `x_lds_dw`
   loop-invariant.
4. **Interleaved 2-stage (`d2`) and 1-stage (`d1`) weight prefetch + `dequant`
   before `store_x`:** Interleaves each `buffer_load_b128` weight load during
   the last fragment group's low-plane WMMAs (`step 4..7`) and executes
   `dequant(frag_group 1)` before `store_x`, keeping GDDR6 weight loads in
   flight across `store_x` and `_lds_barrier`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.logger import init_logger

from .int4_r9700_bw_midm_flydsl import (
    _C0_I32_SIGNED,
    _CODE_BYTES,
    _POW2_46,
    _POW2_M46,
    GROUP,
    _bf16_pair_raw,
    _buffers,
    _code_offset,
    _fabs,
    _fma,
    _i32,
    _lane_id,
    _lds,
    _lds_barrier,
    _load,
    _maxnum,
    _nibbles,
    _run_compiled,
    _sched_barrier,
    _sload4,
    _stream,
    _swiglu_bf16,
    _uniform,
    _unpack_f16_pair,
    _wmma_iu4_ab,
    _wmma_iu4_ab_init,
    segment_groups,
)

logger = init_logger(__name__)

_FRAG_Q = 256  # 16-byte LDS slots per 16-row fragment (hi + lo nibble planes)

_builders: dict[tuple, tuple[Callable, int]] = {}
_spec_cache: tuple[str, dict[str, str]] | None = None


def reset_cache() -> None:
    global _spec_cache
    _spec_cache = None


@dataclass(frozen=True)
class R9700SplitWaveGuV2Config:
    """ATT-guided GU v2 tile (`swg2` split-wave or `pwg2` paired-wave)."""

    mf: int  # 16-row fragments held by each wave
    mh: int  # M slices per workgroup
    wn: int  # output 16-col panels per M slice
    depth: int  # 1: 1-stage interleaved W reload, 2: 2-stage interleaved W prefetch
    w_hint: int = 0  # 0 (RT) or 1 (NT streaming)
    family: str = "swg2"
    group_n: int = 1  # N-strip swizzle (>1 for grid_m>1 MALL reuse in pwg2)

    @property
    def bm(self) -> int:
        return 16 * self.mf * self.mh

    @property
    def bn_out(self) -> int:
        return 16 * self.wn

    @property
    def waves(self) -> int:
        return (2 if self.family == "swg2" else 1) * self.wn * self.mh

    @property
    def name(self) -> str:
        gn_s = f"_gn{self.group_n}" if self.family == "pwg2" else ""
        return (
            f"{self.family}_{self.bm}x{self.bn_out}_f{self.mf}m{self.mh}n{self.wn}"
            f"_d{self.depth}{gn_s}_h{self.w_hint}"
        )


def _build_catalog() -> dict[str, R9700SplitWaveGuV2Config]:
    swg2_shapes = (
        # M=32 bucket (LDS = 16 KiB)
        (2, 1, 2, 2),
        (2, 1, 4, 1),
        (2, 1, 4, 2),
        (2, 1, 8, 1),
        # M=48 bucket (LDS = 24 KiB -> 5 WGs/WGP)
        (3, 1, 2, 2),
        (3, 1, 4, 1),
        (3, 1, 4, 2),
        # M=64 bucket (LDS = 32 KiB exact -> 4 WGs/WGP!)
        (4, 1, 2, 2),
        (4, 1, 4, 1),
        (4, 1, 4, 2),
        (4, 1, 8, 1),
        (4, 1, 8, 2),
        (2, 2, 4, 1),
        (2, 2, 4, 2),
    )
    out: dict[str, R9700SplitWaveGuV2Config] = {}
    for mf, mh, wn, depth in swg2_shapes:
        for h in (0, 1):
            cfg = R9700SplitWaveGuV2Config(mf, mh, wn, depth, h, family="swg2")
            out[cfg.name] = cfg

    # Design 2 (`pwg2`): Paired-Wave gate+up (0 gate/up epilogue exchange,
    # 8x b128 weights, hoisted SMEM factors, interleaved d1/d2, coalesced qx).
    pwg2_specs = (
        # 32x128 (LDS = 16 KiB, grid_m=2 at M=48/64 with MALL gn4/gn8 swizzle)
        (2, 1, 8, 1, 4, (0, 1)),
        (2, 1, 8, 2, 4, (0, 1)),
        (2, 1, 8, 1, 8, (0,)),
        (2, 1, 8, 2, 8, (0,)),
        # 32x64 (LDS = 16 KiB, 4w -> 8 WGs/WGP, minimal 4-wave barrier!)
        (2, 1, 4, 1, 4, (0, 1)),
        (2, 1, 4, 2, 4, (0, 1)),
        (2, 1, 4, 1, 8, (0,)),
        # 48x64 (LDS = 24 KiB, 4w -> 5 WGs/WGP, grid_m=1 at M=48)
        (3, 1, 4, 1, 1, (0, 1)),
        # 48x128 (LDS = 24 KiB, 8w -> 4 WGs/WGP, grid_m=1 at M=48, 0 wasted rows)
        (3, 1, 8, 1, 1, (0, 1)),
        (3, 1, 8, 2, 1, (0, 1)),
        # 64x64 2x4 (LDS = 32 KiB exact -> 4 WGs/WGP = 32w/WGP, grid_m=1, 2x L0$ W)
        (2, 2, 4, 1, 1, (0, 1)),
        (2, 2, 4, 2, 1, (0, 1)),
        # 64x128 2x8 (LDS = 32 KiB exact, 16w -> 32w/WGP, grid_m=1, UPW=2)
        (2, 2, 8, 1, 1, (0, 1)),
        (2, 2, 8, 2, 1, (0, 1)),
        # 64x128 1x8 (LDS = 32 KiB exact, 8w, grid_m=1, 0 dup wave W loads)
        (4, 1, 8, 1, 1, (0, 1)),
    )
    for mf, mh, wn, depth, gn, hints in pwg2_specs:
        for h in hints:
            cfg = R9700SplitWaveGuV2Config(
                mf, mh, wn, depth, h, family="pwg2", group_n=gn
            )
            out[cfg.name] = cfg
    return out


SPLITWAVE_GU_V2_CONFIGS: dict[str, R9700SplitWaveGuV2Config] = _build_catalog()


def _shl4(acc):
    v8_ty = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    sh = llvm.mlir_undef(v8_ty)
    for i in range_constexpr(8):
        sh = llvm.insertelement(sh, (fx.Int32(acc[i]) << 4).ir_value(), _i32(i))
    return fx.Vector(sh, shape=8, dtype=fx.Int32)


def get_splitwave_gu_v2_launcher(
    K: int,
    cfg: R9700SplitWaveGuV2Config,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    if cfg.family == "pwg2":
        return _get_pairedwave_gu_v2_launcher(
            K, cfg, single_round, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    key = ("swg2", K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1
    assert G % 2 == 0

    MF, MH, WN, depth, hint = cfg.mf, cfg.mh, cfg.wn, cfg.depth, cfg.w_hint
    assert MF in (2, 3, 4) and MH in (1, 2) and depth in (1, 2)
    NF = MF * MH
    BM = cfg.bm
    WAVES = cfg.waves
    THREADS = 32 * WAVES
    assert THREADS <= 512

    # 100% coalesced 4-row x 128B units: 2 k-halves x (BM // 4) row-quads = NF * 8.
    UNITS = NF * 8
    assert UNITS % WAVES == 0
    UPW = UNITS // WAVES
    FRAG_GROUPS = [list(range(i, min(i + 2, MF))) for i in range(0, MF, 2)]

    # Exact power-of-2 / 8 KiB-aligned double-buffered A-LDS (NO sx in LDS!).
    # BM=32 -> 16,384 B; BM=48 -> 24,576 B; BM=64 -> 32,768 B (exact 32 KiB!).
    BUF_DW = NF * _FRAG_Q * 4
    X_BUF_Q = BUF_DW // 4
    X_DW = 2 * BUF_DW
    PK_DW = BM * WN
    # Keep epilogue exchange + peak buffer strictly <= X_DW (<= 32 KiB at BM=64).
    if NF * WN * 256 + PK_DW <= X_DW:
        EXCH_STEP = MF
    elif MH * 2 * WN * 256 + PK_DW <= X_DW:
        EXCH_STEP = 2
    else:
        EXCH_STEP = 1
    assert (MH * EXCH_STEP * WN * 256 + PK_DW) <= X_DW
    XCH_PASS_DW = MH * EXCH_STEP * WN * 256
    LDS_DW = max(X_DW, XCH_PASS_DW + PK_DW)
    LDS_BYTES = LDS_DW * 4
    assert LDS_BYTES <= 32768

    kname = (
        f"glimmer_r97swg2_{BM}x{cfg.bn_out}_f{MF}m{MH}n{WN}_d{depth}_h{hint}"
        f"_k{K}_sr{int(single_round)}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pkp = fx.get_iter(tile_peaks)
        shared = fx.SharedAllocator()
        lds_i32 = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % WN)
        role = _uniform(wave // WN)
        is_up = _uniform(role & 1)
        mh = _uniform(role >> 1)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)
        tile_row0 = _uniform(m_block * BM)
        row0 = _uniform(tile_row0 + mh * (MF * 16))
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)

        p_idx = _uniform(n_block * WN + wn)
        p_ok = p_idx < half_panels
        p_safe = _uniform(p_ok.select(p_idx, fx.Int32(0)))
        proj = is_up
        if const_expr(_mutant == "swap_roles"):
            proj = _uniform(1 - is_up)
        tile = _uniform(p_safe + proj * half_panels)
        w_voff = _code_offset(tile, K, half, pos)
        f_dw_base = _uniform((tile >> 1) * (G * 16) + ((tile & 1) << 3))
        my_frag_q = _uniform(mh * (MF * _FRAG_Q))

        def safe_row(r):
            return (r < m).select(r, fx.Int32(0))

        # Per-fragment sx row offsets computed inline inside fetch_sx to keep
        # VGPR count <= 176 (4 WGs/WGP = 32 waves/WGP at BM=64!).
        # 100% coalesced 4-row x 128B (4 cache lines/b128) qx staging layout:
        # lane_row = lane >> 3 (0..3), lane_k16 = lane & 7 (0..7 => 128B).
        lane_row = lane >> 3
        lane_k16 = lane & 7
        c_lo = lane_k16 >> 2  # 0..1
        half_k = (lane_k16 >> 1) & 1  # 0..1
        sub_dw = (lane_k16 & 1) << 1  # 0 or 2

        units = [_uniform(wave + i * WAVES) for i in range(UPW)]
        u0_kh = _uniform(units[0] & 1)
        u0_rq = _uniform(units[0] >> 1)
        u0_frag = _uniform(u0_rq >> 2)
        u0_pos_t = _uniform((u0_rq & 3) << 2) + lane_row
        u0_c_idx = _uniform(u0_kh << 1) | c_lo
        u0_wm_lane = (half_k << 4) | u0_pos_t
        x_lds_dw0 = ((u0_frag * _FRAG_Q + u0_c_idx * 32 + u0_wm_lane) << 2) + sub_dw
        # When WAVES % 8 == 0, every unit i has identical (k_half, row_quad&3)
        # and shifts u_frag by i * (WAVES // 8), so x_lds_dw[i] = x_lds_dw0 + const!
        const_lds_step = (WAVES % 8) == 0
        x_lds_dw_arr = []
        if const_expr(not const_lds_step):
            for i in range_constexpr(UPW):
                u = units[i]
                k_half = _uniform(u & 1)
                row_quad = _uniform(u >> 1)
                u_frag = _uniform(row_quad >> 2)
                pos_t = _uniform((row_quad & 3) << 2) + lane_row
                c_idx = _uniform(k_half << 1) | c_lo
                wm_lane = (half_k << 4) | pos_t
                x_lds_dw_arr.append(
                    ((u_frag * _FRAG_Q + c_idx * 32 + wm_lane) << 2) + sub_dw
                )

        x_hold = fx.make_rmem_tensor(UPW * 4, fx.Int32)
        # Single-buffered sx_buf (MF VGPRs only, NOT 2*MF!): refilled right
        # after dequant(frag_group 1) so sx(g+1) hides behind store_x + barrier
        # + frag_group 0 of g+1 (0 LDS bytes, 0 extra VGPRs!).
        sx_buf = fx.make_rmem_tensor(MF, fx.Int32)

        def fetch_sx_all(g_val):
            s_soff = _uniform(g_val * 4)
            for f in range_constexpr(MF):
                sx_voff = safe_row(row0 + f * 16 + pos) * (G * 4)
                sx_buf[f] = _load(sp, sx_voff, width=1, soffset=s_soff)

        k16_b = lane_k16 << 4
        x_voffs = []
        x_k_halves = []
        for u in units:
            k_half = _uniform(u & 1)
            row_quad = _uniform(u >> 1)
            u_frag = _uniform(row_quad >> 2)
            pos_t = _uniform((row_quad & 3) << 2) + lane_row
            x_voffs.append(safe_row(tile_row0 + u_frag * 16 + pos_t) * K + k16_b)
            x_k_halves.append(k_half)

        def fetch_x(g_val):
            g_soff = _uniform(g_val * GROUP)
            for i in range_constexpr(UPW):
                v = _load(
                    xp,
                    x_voffs[i],
                    width=4,
                    soffset=_uniform(g_soff + x_k_halves[i] * 128),
                )
                for e in range_constexpr(4):
                    x_hold[i * 4 + e] = v[e]

        def store_x(buf_dw):
            for i in range_constexpr(UPW):
                words = [fx.Int32(x_hold[i * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                if const_expr(const_lds_step):
                    dw_hi = buf_dw + (x_lds_dw0 + i * (WAVES // 8) * (_FRAG_Q * 4))
                else:
                    dw_hi = buf_dw + x_lds_dw_arr[i]
                fx.ptr_store(fx.Vector.from_elements(hi2, fx.Int32), lds_i32 + dw_hi)
                fx.ptr_store(
                    fx.Vector.from_elements(lo2, fx.Int32), lds_i32 + (dw_hi + 512)
                )

        # Two 16-SGPR factor slots (32 SGPRs total out of 106, 0 SGPR spills!)
        # so fac(g+1) is prefetched into slot (1-hh) while fac(g) sits in slot hh.
        fac_reg = fx.make_rmem_tensor(32, fx.Int32)

        def fetch_fac(slot: int, g_val):
            f_dw = _uniform(f_dw_base + g_val * 16)
            ws_lo = _sload4(fp, f_dw)
            off_lo = _sload4(zp, f_dw)
            ws_hi = _sload4(fp, _uniform(f_dw + 4))
            off_hi = _sload4(zp, _uniform(f_dw + 4))
            base = slot * 16
            for e in range_constexpr(4):
                fac_reg[base + e] = ws_lo[e]
                fac_reg[base + 4 + e] = ws_hi[e]
                fac_reg[base + 8 + e] = off_lo[e]
                fac_reg[base + 12 + e] = off_hi[e]

        def select_lane_fac(slot: int):
            is_h0 = (_lane_id() >> 4) == 0
            base = slot * 16
            ws_l = [
                is_h0.select(
                    fx.Int32(fac_reg[base + e]), fx.Int32(fac_reg[base + 4 + e])
                )
                for e in range_constexpr(4)
            ]
            of_l = [
                is_h0.select(
                    fx.Int32(fac_reg[base + 8 + e]), fx.Int32(fac_reg[base + 12 + e])
                )
                for e in range_constexpr(4)
            ]
            return ws_l, of_l

        w_buf = fx.make_rmem_tensor(16 * depth, fx.Int32)

        def fetch_w(slot0: int, g_val, sub: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub * 1024)
            v = _load(wp, w_voff, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[slot0 + sub * 4 + e] = v[e]

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        p2_46 = fx.Float32(_POW2_46)
        p2_m46 = fx.Float32(_POW2_M46)

        def lds_x(buf_q, f: int, step: int):
            if const_expr(_mutant == "nibble_swap" and (step & 3) == 0):
                step = step ^ 4
            q = f * _FRAG_Q + (step >> 2) * 128 + (step & 3) * 32
            return fx.ptr_load(
                lds_i32 + ((_uniform(buf_q + q) + lane) << 2), result_type=v4i32
            )

        def mma_frags(frags, buf_q, w0: int, reload_g):
            """Exact `_C_INIT_I32` hi, `<< 4`, lo dot of `frags` (16 WMMAs each)."""
            accs = [None] * len(frags)
            cur = [lds_x(buf_q, f, 0) for f in frags]
            for step in range_constexpr(8):
                nxt = cur
                if const_expr(step < 7):
                    nxt = [lds_x(buf_q, f, step + 1) for f in frags]
                if const_expr(step == 4):
                    accs = [_shl4(a) for a in accs]
                s = step & 3
                for j in range_constexpr(2):
                    wv = [
                        fx.Int32(w_buf[w0 + s * 4 + 2 * j + e])
                        for e in range_constexpr(2)
                    ]
                    for i in range_constexpr(len(frags)):
                        xv = [fx.Int32(cur[i][2 * j + e]) for e in range_constexpr(2)]
                        if const_expr(step == 0 and j == 0):
                            accs[i] = _wmma_iu4_ab_init(wv, xv)
                        else:
                            accs[i] = _wmma_iu4_ab(wv, xv, accs[i], step < 4)
                if const_expr(step >= 4 and reload_g is not None):
                    _sched_barrier(0)
                    fetch_w(w0, reload_g, s)
                _sched_barrier(0)
                cur = nxt
            return [
                [
                    c0_f32 - fx.Int32(a[i]).bitcast(fx.Float32)
                    for i in range_constexpr(8)
                ]
                for a in accs
            ]

        part = fx.make_rmem_tensor(MF * 8, fx.Float32)
        part.fill(0)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(MF * 8, fx.Float32)
            total.fill(0)

        def fold():
            for e in range_constexpr(MF * 8):
                total[e] = fx.Float32(total[e]) + fx.Float32(part[e])
                part[e] = fx.Float32(0.0)

        def dequant(f: int, dots, ws_l, of_l):
            sx_f = fx.Int32(sx_buf[f]).to(fx.Float32)
            for e in range_constexpr(4):
                w0_f, w1_f = _unpack_f16_pair(ws_l[e])
                o0_f, o1_f = _unpack_f16_pair(of_l[e])
                i0, i1 = f * 8 + 2 * e, f * 8 + 2 * e + 1
                pv0, pv1 = dots[2 * e], dots[2 * e + 1]
                if const_expr(_mutant != "drop_offset"):
                    pv0 = _fma(sx_f, o0_f * p2_46, pv0)
                    pv1 = _fma(sx_f, o1_f * p2_46, pv1)
                part[i0] = _fma(w0_f * p2_m46, pv0, part[i0])
                part[i1] = _fma(w1_f * p2_m46, pv1, part[i1])

        def run_group(g_val, hh: int):
            """K group `g_val`; parity `hh` picks LDS buffer, fac slot, and d2 W slot."""
            g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(G - 1)))
            g_rel = (
                _uniform((g_val + 2 < G).select(g_val + 2, fx.Int32(G - 1)))
                if const_expr(depth == 2)
                else g_nxt
            )

            # Issue fac(g+1) into opposite 16-SGPR slot + coalesced qx(g+1) at
            # the very top of the group, locked ABOVE all 64 WMMAs!
            fetch_fac(1 - hh, g_nxt)
            fetch_x(g_nxt)
            _sched_barrier(0)

            w0 = 16 * hh * (depth - 1)
            all_dots = []
            for gi in range_constexpr(len(FRAG_GROUPS)):
                frags = FRAG_GROUPS[gi]
                reload_g = g_rel if const_expr(gi == len(FRAG_GROUPS) - 1) else None
                all_dots.append(
                    mma_frags(frags, my_frag_q + hh * X_BUF_Q, w0, reload_g)
                )
                # Stage qx(g+1) into opposite LDS buffer right after frag_group 0:
                # (1) x_hold (12-16 VGPRs) dies BEFORE frag_group 1 + dequant,
                #     dropping swg2_64x64_d2 <= 192 VGPRs (4 WGs/WGP = 32 w/WGP!)
                #     and swg2_48x64_d2 <= 152 VGPRs (5 WGs/WGP = 40 w/WGP!),
                # (2) ds_store overlaps frag_group 1 WMMAs + dequant VALU,
                # (3) qw(g+2) issued in frag_group 1 stays untouched in flight!
                if const_expr(gi == 0):
                    store_x(fx.Int32((1 - hh) * BUF_DW))
                    _sched_barrier(0)

            # Consume prefetched fac(g) from slot hh (issued 1+ K-group ago!)
            # and dequant all fragments, then refill sx(g+1) into the same MF VGPRs.
            ws_l, of_l = select_lane_fac(hh)
            for gi in range_constexpr(len(FRAG_GROUPS)):
                frags = FRAG_GROUPS[gi]
                for i in range_constexpr(len(frags)):
                    dequant(frags[i], all_dots[gi][i], ws_l, of_l)
            _sched_barrier(0)
            fetch_sx_all(g_nxt)
            if const_expr(HAS_TOTAL):  # noqa: SIM102
                if (g_val + 1) % SEG == 0:
                    fold()
            _lds_barrier(_mutant == "strip_kbar")

        def prologue():
            fetch_fac(0, fx.Int32(0))
            fetch_sx_all(fx.Int32(0))
            fetch_x(fx.Int32(0))
            for s in range_constexpr(4 * depth):
                fetch_w(16 * (s // 4), fx.Int32(min(s // 4, G - 1)), s % 4)
            _sched_barrier(0)
            store_x(fx.Int32(0))
            _lds_barrier(_mutant == "strip_kbar")

        prologue()
        for pair in range(G // 2):
            for hh in range_constexpr(2):
                run_group(_uniform(pair * 2 + hh), hh)

        # Epilogue: up waves hand accumulators to paired gate waves in LDS.
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        is_gate = is_up == 0
        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((p_safe * 16 + ep_half * 8) >> 1)
        xch_dw = _uniform((mh * WN + wn) * (EXCH_STEP * 256)) + ep_lane * 8

        for f_base in range_constexpr(0, MF, EXCH_STEP):
            n_pf = min(EXCH_STEP, MF - f_base)
            for df in range_constexpr(n_pf):
                f = f_base + df
                for hv in range_constexpr(2):
                    vals = fx.Vector.from_elements(
                        [
                            fx.Float32(res[f * 8 + hv * 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    if is_up == 1:
                        fx.ptr_store(vals, lds_i32 + (xch_dw + (df * 256 + hv * 4)))
            _lds_barrier(_strip_barrier)

            for df in range_constexpr(n_pf):
                f = f_base + df
                u_lo = fx.ptr_load(lds_i32 + (xch_dw + df * 256), result_type=v4i32)
                u_hi = fx.ptr_load(
                    lds_i32 + (xch_dw + (df * 256 + 4)), result_type=v4i32
                )
                ep_row = row0 + f * 16 + ep_pos
                row_valid = ep_row < m
                scale = fx.Float32(xs[row_valid.select(ep_row, fx.Int32(0))])
                words = []
                w_pk = fx.Float32(0.0)
                for e in range_constexpr(4):
                    u_vec = u_lo if const_expr(e < 2) else u_hi
                    g0 = fx.Float32(res[f * 8 + 2 * e])
                    g1 = fx.Float32(res[f * 8 + 2 * e + 1])
                    u0 = fx.Int32(u_vec[(2 * e) % 4]).bitcast(fx.Float32)
                    u1 = fx.Int32(u_vec[(2 * e + 1) % 4]).bitcast(fx.Float32)
                    if const_expr(not HAS_TOTAL):
                        g0 = fx.Float32(0.0) + g0
                        g1 = fx.Float32(0.0) + g1
                        u0 = fx.Float32(0.0) + u0
                        u1 = fx.Float32(0.0) + u1
                    h0_raw, h0_f = _swiglu_bf16(g0, u0, scale, single_round)
                    h1_raw, h1_f = _swiglu_bf16(g1, u1, scale, single_round)
                    words.append(_bf16_pair_raw(h0_raw, h1_raw))
                    w_pk = _maxnum(w_pk, _maxnum(_fabs(h0_f), _fabs(h1_f)))
                if is_gate & row_valid & p_ok:
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        hp + (fx.Int64(ep_row) * half_n_dw + col0_dw),
                    )
                w_pk = p_ok.select(w_pk, fx.Float32(0.0))
                w_pk = _maxnum(w_pk, fx.Float32(w_pk.shuffle_xor(16, 32)))
                lrow = mh * (MF * 16) + f * 16 + ep_pos
                if is_gate & (ep_half == 0):
                    fx.ptr_store(
                        w_pk.bitcast(fx.Int32),
                        lds_i32 + (XCH_PASS_DW + lrow * WN + wn),
                    )
            if const_expr(f_base + EXCH_STEP < MF):
                _lds_barrier(False)

        _lds_barrier(False)
        for f in range_constexpr(MF):
            ep_row = row0 + f * 16 + ep_pos
            lrow = mh * (MF * 16) + f * 16 + ep_pos
            pk_acc = fx.Float32(0.0)
            for w_i in range_constexpr(WN):
                v_i32 = fx.Int32(
                    fx.ptr_load(lds_i32 + (XCH_PASS_DW + lrow * WN + w_i))
                )
                pk_acc = _maxnum(pk_acc, v_i32.bitcast(fx.Float32))
            if is_gate & (wn == 0) & (ep_half == 0) & (ep_row < m):
                fx.ptr_store(pk_acc, pkp + (ep_row * grid_n + n_block))

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _get_pairedwave_gu_v2_launcher(
    K: int,
    cfg: R9700SplitWaveGuV2Config,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    """Design 2 (`pwg2`): Paired-Wave fused gate+up+SwiGLU+peaks for R9700.

    Each wave owns BOTH gate and up for 16 output columns (`MH x WN` waves):
      - 0 gate/up epilogue LDS exchange (all waves run SwiGLU + BF16 stores;
        only 1 tiny `BM * WN * 4` <= 2 KiB peak reduction barrier).
      - 8x `buffer_load_b128` weights per wave (half the weight loads & half
        the `loadcnt` queue depth of `alds_sw`'s 16x `buffer_load_b64`).
      - Hoisted 1-K-group-ahead SMEM `s_buffer_load_b128` factors (32 SGPRs
        total = 16 gate + 16 up, refilled immediately after each projection's
        dequant -> 0 `kmcnt` stalls, 0 `loadcnt` pollution, -16 VGPRs).
      - 100% coalesced 4-row x 128B `qx` staging between `p=0` (gate) and
        `p=1` (up) so `x_hold` dies before `p=1` and `ds_store` overlaps `p=1`.
      - 1-fragment streaming `ds_load_b128` (16 VGPRs for `acc+lds` instead of
        32) so `d2` 2-stage weight prefetch fits <= 192 VGPRs (4 WGs/WGP!).
    """
    key = ("pwg2", K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1
    assert G % 2 == 0

    MF, MH, WN, depth, hint = cfg.mf, cfg.mh, cfg.wn, cfg.depth, cfg.w_hint
    GN = cfg.group_n
    assert MF in (2, 3, 4) and MH in (1, 2) and depth in (1, 2) and GN >= 1
    NF = MF * MH
    BM = cfg.bm
    WAVES = cfg.waves
    THREADS = 32 * WAVES
    assert THREADS <= 512

    UNITS = NF * 8
    assert UNITS % WAVES == 0
    UPW = UNITS // WAVES

    # Exact double-buffered A-LDS (BM=32: 16 KiB, BM=48: 24 KiB, BM=64: 32 KiB).
    # Reused in epilogue for tiny wave-peak reduction (BM * WN * 4 <= 2 KiB).
    BUF_DW = NF * _FRAG_Q * 4
    X_BUF_Q = BUF_DW // 4
    X_DW = 2 * BUF_DW
    PK_DW = BM * WN
    LDS_DW = max(X_DW, PK_DW)
    LDS_BYTES = LDS_DW * 4
    assert LDS_BYTES <= 32768

    kname = (
        f"glimmer_r97pwg2_{BM}x{cfg.bn_out}_f{MF}m{MH}n{WN}_d{depth}_gn{GN}_h{hint}"
        f"_k{K}_sr{int(single_round)}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pkp = fx.get_iter(tile_peaks)
        shared = fx.SharedAllocator()
        lds_i32 = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % WN)
        mh = _uniform(wave // WN)

        pid = _uniform(fx.block_idx.x)
        if const_expr(GN == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * GN)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * GN)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n < GN).select(rem_n, fx.Int32(GN)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        tile_row0 = _uniform(m_block * BM)
        row0 = _uniform(tile_row0 + mh * (MF * 16))
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)

        p_idx = _uniform(n_block * WN + wn)
        p_ok = p_idx < half_panels
        p_safe = _uniform(p_ok.select(p_idx, fx.Int32(0)))
        tile_g = p_safe
        tile_u = _uniform(p_safe + half_panels)
        if const_expr(_mutant == "swap_roles"):
            tile_g, tile_u = tile_u, tile_g

        # Single shared VGPR w_voff + 2 uniform SGPR bases (half_n % 32 == 0
        # guarantees (tile_u & 1) == (tile_g & 1)), saving 1 live VGPR!
        w_voff = half * 512 + (((tile_g & 1) << 4) + pos) * 16
        w_soffs = (
            _uniform((tile_g >> 1) * (K * 16)),
            _uniform((tile_u >> 1) * (K * 16)),
        )
        f_dw_bases = (
            _uniform((tile_g >> 1) * (G * 16) + ((tile_g & 1) << 3)),
            _uniform((tile_u >> 1) * (G * 16) + ((tile_u & 1) << 3)),
        )
        my_frag_q = _uniform(mh * (MF * _FRAG_Q))

        def safe_row(r):
            return (r < m).select(r, fx.Int32(0))

        # 100% coalesced 4-row x 128B (4 cache lines/b128) qx staging layout.
        lane_row = lane >> 3
        lane_k16 = lane & 7
        c_lo = lane_k16 >> 2
        half_k = (lane_k16 >> 1) & 1
        sub_dw = (lane_k16 & 1) << 1

        units = [_uniform(wave + i * WAVES) for i in range(UPW)]
        u0_kh = _uniform(units[0] & 1)
        u0_rq = _uniform(units[0] >> 1)
        u0_frag = _uniform(u0_rq >> 2)
        u0_pos_t = _uniform((u0_rq & 3) << 2) + lane_row
        u0_c_idx = _uniform(u0_kh << 1) | c_lo
        u0_wm_lane = (half_k << 4) | u0_pos_t
        x_lds_dw0 = ((u0_frag * _FRAG_Q + u0_c_idx * 32 + u0_wm_lane) << 2) + sub_dw
        const_lds_step = (WAVES % 8) == 0
        x_lds_dw_arr = []
        if const_expr(not const_lds_step):
            for i in range_constexpr(UPW):
                u = units[i]
                k_half = _uniform(u & 1)
                row_quad = _uniform(u >> 1)
                u_frag = _uniform(row_quad >> 2)
                pos_t = _uniform((row_quad & 3) << 2) + lane_row
                c_idx = _uniform(k_half << 1) | c_lo
                wm_lane = (half_k << 4) | pos_t
                x_lds_dw_arr.append(
                    ((u_frag * _FRAG_Q + c_idx * 32 + wm_lane) << 2) + sub_dw
                )

        k16_b = lane_k16 << 4
        x_voffs = []
        x_k_halves = []
        for i in range_constexpr(UPW):
            u = units[i]
            k_half = _uniform(u & 1)
            row_quad = _uniform(u >> 1)
            u_frag = _uniform(row_quad >> 2)
            pos_t = _uniform((row_quad & 3) << 2) + lane_row
            x_voffs.append(safe_row(tile_row0 + u_frag * 16 + pos_t) * K + k16_b)
            x_k_halves.append(k_half)

        x_hold = fx.make_rmem_tensor(UPW * 4, fx.Int32)
        sx_buf = fx.make_rmem_tensor(MF, fx.Int32)

        def fetch_sx_all(g_val):
            # Compute sx_voff inline from live `lane` to save MF live VGPRs!
            s_soff = _uniform(g_val * 4)
            s_pos = lane & 15
            for f in range_constexpr(MF):
                sx_voff = safe_row(row0 + f * 16 + s_pos) * (G * 4)
                sx_buf[f] = _load(sp, sx_voff, width=1, soffset=s_soff)

        def fetch_x(g_val):
            g_soff = _uniform(g_val * GROUP)
            for i in range_constexpr(UPW):
                v = _load(
                    xp,
                    x_voffs[i],
                    width=4,
                    soffset=_uniform(g_soff + x_k_halves[i] * 128),
                )
                for e in range_constexpr(4):
                    x_hold[i * 4 + e] = v[e]

        def store_x(buf_dw):
            for i in range_constexpr(UPW):
                words = [fx.Int32(x_hold[i * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                if const_expr(const_lds_step):
                    dw_hi = buf_dw + (x_lds_dw0 + i * (WAVES // 8) * (_FRAG_Q * 4))
                else:
                    dw_hi = buf_dw + x_lds_dw_arr[i]
                fx.ptr_store(fx.Vector.from_elements(hi2, fx.Int32), lds_i32 + dw_hi)
                fx.ptr_store(
                    fx.Vector.from_elements(lo2, fx.Int32), lds_i32 + (dw_hi + 512)
                )

        # 32 SGPRs total = 16 for gate (p=0) + 16 for up (p=1).
        # Refilled right after each projection finishes dequant -> 1 full
        # K-group of hiding latency with 0 vector loadcnt pollution!
        fac_reg = fx.make_rmem_tensor(32, fx.Int32)

        def fetch_fac(p_loc: int, g_val):
            f_dw = _uniform(f_dw_bases[p_loc] + g_val * 16)
            ws_lo = _sload4(fp, f_dw)
            off_lo = _sload4(zp, f_dw)
            ws_hi = _sload4(fp, _uniform(f_dw + 4))
            off_hi = _sload4(zp, _uniform(f_dw + 4))
            base = p_loc * 16
            for e in range_constexpr(4):
                fac_reg[base + e] = ws_lo[e]
                fac_reg[base + 4 + e] = ws_hi[e]
                fac_reg[base + 8 + e] = off_lo[e]
                fac_reg[base + 12 + e] = off_hi[e]

        def select_lane_fac(p_loc: int):
            is_h0 = (_lane_id() >> 4) == 0
            base = p_loc * 16
            ws_l = [
                is_h0.select(
                    fx.Int32(fac_reg[base + e]), fx.Int32(fac_reg[base + 4 + e])
                )
                for e in range_constexpr(4)
            ]
            of_l = [
                is_h0.select(
                    fx.Int32(fac_reg[base + 8 + e]), fx.Int32(fac_reg[base + 12 + e])
                )
                for e in range_constexpr(4)
            ]
            return ws_l, of_l

        w_buf = fx.make_rmem_tensor(32 * depth, fx.Int32)

        def fetch_w(w0: int, p_loc: int, g_val, sub: int):
            w_soff = _uniform(w_soffs[p_loc] + g_val * _CODE_BYTES + sub * 1024)
            v = _load(wp, w_voff, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[w0 + sub * 4 + e] = v[e]

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        p2_46 = fx.Float32(_POW2_46)
        p2_m46 = fx.Float32(_POW2_M46)

        def lds_x(buf_q, f: int, step: int):
            if const_expr(_mutant == "nibble_swap" and (step & 3) == 0):
                step = step ^ 4
            q = f * _FRAG_Q + (step >> 2) * 128 + (step & 3) * 32
            return fx.ptr_load(
                lds_i32 + ((_uniform(buf_q + q) + lane) << 2), result_type=v4i32
            )

        def mma_one(f: int, buf_q, w0: int, p_loc: int, reload_g):
            """1-fragment streaming 16-WMMA dot (only 16 VGPRs for acc+lds!)."""
            cur = lds_x(buf_q, f, 0)
            acc = None
            for step in range_constexpr(8):
                nxt = lds_x(buf_q, f, step + 1) if const_expr(step < 7) else cur
                if const_expr(step == 4):
                    acc = _shl4(acc)
                s = step & 3
                for j in range_constexpr(2):
                    wv = [
                        fx.Int32(w_buf[w0 + s * 4 + 2 * j + e])
                        for e in range_constexpr(2)
                    ]
                    xv = [fx.Int32(cur[2 * j + e]) for e in range_constexpr(2)]
                    if const_expr(step == 0 and j == 0):
                        acc = _wmma_iu4_ab_init(wv, xv)
                    else:
                        acc = _wmma_iu4_ab(wv, xv, acc, step < 4)
                if const_expr(step >= 4 and reload_g is not None):
                    _sched_barrier(0)
                    fetch_w(w0, p_loc, reload_g, s)
                _sched_barrier(0)
                cur = nxt
            return [
                c0_f32 - fx.Int32(acc[i]).bitcast(fx.Float32)
                for i in range_constexpr(8)
            ]

        part = [fx.make_rmem_tensor(MF * 8, fx.Float32) for _ in range_constexpr(2)]
        for p_loc in range_constexpr(2):
            part[p_loc].fill(0)
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(MF * 8, fx.Float32) for _ in range_constexpr(2)
            ]
            for p_loc in range_constexpr(2):
                total[p_loc].fill(0)

        def fold():
            for p_loc in range_constexpr(2):
                for e in range_constexpr(MF * 8):
                    total[p_loc][e] = fx.Float32(total[p_loc][e]) + fx.Float32(
                        part[p_loc][e]
                    )
                    part[p_loc][e] = fx.Float32(0.0)

        def dequant_one(p_loc: int, f: int, dots, ws_l, of_l):
            sx_f = fx.Int32(sx_buf[f]).to(fx.Float32)
            for e in range_constexpr(4):
                w0_f, w1_f = _unpack_f16_pair(ws_l[e])
                o0_f, o1_f = _unpack_f16_pair(of_l[e])
                i0, i1 = f * 8 + 2 * e, f * 8 + 2 * e + 1
                pv0, pv1 = dots[2 * e], dots[2 * e + 1]
                if const_expr(_mutant != "drop_offset"):
                    pv0 = _fma(sx_f, o0_f * p2_46, pv0)
                    pv1 = _fma(sx_f, o1_f * p2_46, pv1)
                part[p_loc][i0] = _fma(w0_f * p2_m46, pv0, part[p_loc][i0])
                part[p_loc][i1] = _fma(w1_f * p2_m46, pv1, part[p_loc][i1])

        def run_group(g_val, hh: int):
            g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(G - 1)))
            g_rel = (
                _uniform((g_val + 2 < G).select(g_val + 2, fx.Int32(G - 1)))
                if const_expr(depth == 2)
                else g_nxt
            )
            buf_q = my_frag_q + hh * X_BUF_Q

            # Issue coalesced qx(g+1) at top of group, hidden behind p=0 (gate).
            fetch_x(g_nxt)
            _sched_barrier(0)

            # Pass p=0 (gate): run WMMAs first + stage qx(g+1) BEFORE dequant so:
            # (1) x_hold dies before w/o FP32 unpacking,
            # (2) w/o (16 VGPRs) is NOT kept live across f=1..MF-1 WMMAs, lifting
            #     32x128_d1 <= 152 (5 WGs/WGP), 48x128_d1 <= 192 (4 WGs/WGP), and
            #     64x64_f2m2n4_d2 <= 192 (4 WGs/WGP)!,
            # (3) s_wait_kmcnt hides behind ALL p=0 WMMAs + store_x!
            w0_g = 32 * hh * (depth - 1)
            if const_expr(MF <= 3):
                dots_g = []
                for f in range_constexpr(MF):
                    rel = g_rel if const_expr(f == MF - 1) else None
                    dots_g.append(mma_one(f, buf_q, w0_g, 0, rel))
                    # Stage qx(g+1) right after f=0 so x_hold dies before f=1..MF-1:
                    # lifts pwg2_32x128_d1 <= 152 (5 WGs/WGP = 40w/WGP),
                    # pwg2_48x128_d1 <= 192 (4 WGs/WGP = 32w/WGP), and
                    # pwg2_64x64_d2 <= 192 (4 WGs/WGP = 32w/WGP)!
                    if const_expr(f == 0):
                        store_x(fx.Int32((1 - hh) * BUF_DW))
                        _sched_barrier(0)
                ws_g, of_g = select_lane_fac(0)
                for f in range_constexpr(MF):
                    dequant_one(0, f, dots_g[f], ws_g, of_g)
            else:
                dots_g0 = [mma_one(f, buf_q, w0_g, 0, None) for f in range_constexpr(2)]
                store_x(fx.Int32((1 - hh) * BUF_DW))
                _sched_barrier(0)
                ws_g, of_g = select_lane_fac(0)
                for f in range_constexpr(2):
                    dequant_one(0, f, dots_g0[f], ws_g, of_g)
                dots_g1 = [
                    mma_one(f, buf_q, w0_g, 0, g_rel if const_expr(f == MF - 1) else None)
                    for f in range_constexpr(2, MF)
                ]
                for i in range_constexpr(MF - 2):
                    dequant_one(0, 2 + i, dots_g1[i], ws_g, of_g)
            _sched_barrier(0)
            fetch_fac(0, g_nxt)
            _sched_barrier(0)

            # Pass p=1 (up): run WMMAs first, dequant all frags, then refill
            # up factors + sx for g+1.
            w0_u = w0_g + 16
            if const_expr(MF <= 3):
                dots_u = [
                    mma_one(f, buf_q, w0_u, 1, g_rel if const_expr(f == MF - 1) else None)
                    for f in range_constexpr(MF)
                ]
                _sched_barrier(0)
                ws_u, of_u = select_lane_fac(1)
                for f in range_constexpr(MF):
                    dequant_one(1, f, dots_u[f], ws_u, of_u)
            else:
                dots_u0 = [mma_one(f, buf_q, w0_u, 1, None) for f in range_constexpr(2)]
                ws_u, of_u = select_lane_fac(1)
                for f in range_constexpr(2):
                    dequant_one(1, f, dots_u0[f], ws_u, of_u)
                dots_u1 = [
                    mma_one(f, buf_q, w0_u, 1, g_rel if const_expr(f == MF - 1) else None)
                    for f in range_constexpr(2, MF)
                ]
                for i in range_constexpr(MF - 2):
                    dequant_one(1, 2 + i, dots_u1[i], ws_u, of_u)
            _sched_barrier(0)
            fetch_fac(1, g_nxt)
            fetch_sx_all(g_nxt)
            if const_expr(HAS_TOTAL):  # noqa: SIM102
                if (g_val + 1) % SEG == 0:
                    fold()
            _lds_barrier(_mutant == "strip_kbar")

        def prologue():
            fetch_fac(0, fx.Int32(0))
            fetch_fac(1, fx.Int32(0))
            fetch_sx_all(fx.Int32(0))
            fetch_x(fx.Int32(0))
            for d_i in range_constexpr(depth):
                g_i = fx.Int32(min(d_i, G - 1))
                for p_loc in range_constexpr(2):
                    for s in range_constexpr(4):
                        fetch_w(32 * d_i + 16 * p_loc, p_loc, g_i, s)
            _sched_barrier(0)
            store_x(fx.Int32(0))
            _lds_barrier(_mutant == "strip_kbar")

        prologue()
        for pair in range(G // 2):
            for hh in range_constexpr(2):
                run_group(_uniform(pair * 2 + hh), hh)

        # Zero-exchange epilogue: every wave directly computes BF16 SwiGLU
        # from its own gate+up accumulators and stores coalesced b128 h_out.
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((p_safe * 16 + ep_half * 8) >> 1)

        for f in range_constexpr(MF):
            ep_row = row0 + f * 16 + ep_pos
            row_valid = ep_row < m
            scale = fx.Float32(xs[row_valid.select(ep_row, fx.Int32(0))])
            words = []
            w_pk = fx.Float32(0.0)
            for e in range_constexpr(4):
                g0 = fx.Float32(res[0][f * 8 + 2 * e])
                g1 = fx.Float32(res[0][f * 8 + 2 * e + 1])
                u0 = fx.Float32(res[1][f * 8 + 2 * e])
                u1 = fx.Float32(res[1][f * 8 + 2 * e + 1])
                if const_expr(not HAS_TOTAL):
                    g0 = fx.Float32(0.0) + g0
                    g1 = fx.Float32(0.0) + g1
                    u0 = fx.Float32(0.0) + u0
                    u1 = fx.Float32(0.0) + u1
                h0_raw, h0_f = _swiglu_bf16(g0, u0, scale, single_round)
                h1_raw, h1_f = _swiglu_bf16(g1, u1, scale, single_round)
                words.append(_bf16_pair_raw(h0_raw, h1_raw))
                w_pk = _maxnum(w_pk, _maxnum(_fabs(h0_f), _fabs(h1_f)))
            if row_valid & p_ok:
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    hp + (fx.Int64(ep_row) * half_n_dw + col0_dw),
                )
            w_pk = p_ok.select(w_pk, fx.Float32(0.0))
            w_pk = _maxnum(w_pk, fx.Float32(w_pk.shuffle_xor(16, 32)))
            lrow = mh * (MF * 16) + f * 16 + ep_pos
            if ep_half == 0:
                fx.ptr_store(w_pk.bitcast(fx.Int32), lds_i32 + (lrow * WN + wn))

        _lds_barrier(_strip_barrier)
        for f in range_constexpr(MF):
            ep_row = row0 + f * 16 + ep_pos
            lrow = mh * (MF * 16) + f * 16 + ep_pos
            pk_acc = fx.Float32(0.0)
            for w_i in range_constexpr(WN):
                v_i32 = fx.Int32(fx.ptr_load(lds_i32 + (lrow * WN + w_i)))
                pk_acc = _maxnum(pk_acc, v_i32.bitcast(fx.Float32))
            if (wn == 0) & (ep_half == 0) & (ep_row < m):
                fx.ptr_store(pk_acc, pkp + (ep_row * grid_n + n_block))

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _parse_spec() -> dict[str, str]:
    global _spec_cache
    raw = (envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC or "auto").strip()
    if _spec_cache is not None and _spec_cache[0] == raw:
        return _spec_cache[1]
    out: dict[str, str] = {}
    if raw and raw.lower() != "auto":
        for item in raw.split(","):
            if "=" in item:
                k_s, v_s = item.split("=", 1)
                out[k_s.strip().lower()] = v_s.strip()
    _spec_cache = (raw, out)
    return out


_AUTO = {
    32: "swg2_32x64_f2m1n4_d1_h1",
    48: "pwg2_48x128_f3m1n8_d1_gn1_h0",
    64: "pwg2_32x128_f2m1n8_d1_gn4_h0",
}


def pick_r9700_splitwave_gu_v2(
    m: int, n: int, k: int
) -> R9700SplitWaveGuV2Config | None:
    """ATT-guided SplitWave v2 tile for fused gate+up (`17 <= M <= 64`), or None."""
    tp_s = {(39936, 6656): "tp1", (19968, 6656): "tp2"}.get((n, k))
    if tp_s is None or not 17 <= m <= 64:
        return None
    bkt = 32 if m <= 32 else (48 if m <= 48 else 64)
    spec = _parse_spec()
    for key in (
        f"{tp_s}_gu:{m}",
        f"gu:{m}",
        f"{tp_s}_gu:m{bkt}",
        f"gu:m{bkt}",
        f"{tp_s}_gu",
        "gu",
    ):
        name = spec.get(key)
        if name is None:
            continue
        if name.lower() in ("off", "none", "0"):
            return None
        cfg = SPLITWAVE_GU_V2_CONFIGS.get(name)
        if cfg is None or (cfg.family == "swg2" and cfg.bm < m):
            raise ValueError(
                f"Invalid VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC tile "
                f"{name!r} for M={m}"
            )
        return cfg
    return SPLITWAVE_GU_V2_CONFIGS[_AUTO[bkt]] if tp_s == "tp1" else None


def r9700_splitwave_gu_v2_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: R9700SplitWaveGuV2Config | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of R9700 SplitWave v2 fused SwiGLU -> `(h_out, tile_peaks)`."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config or pick_r9700_splitwave_gu_v2(m, n, k)
    if cfg is None:
        raise ValueError(f"No R9700 SplitWave v2 config for ({m}, {n}, {k})")
    if cfg.family == "pwg2" and (half_n % 32) != 0:
        raise ValueError(f"pwg2 requires half_n % 32 == 0, got half_n={half_n}")
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    grid_total = grid_m * grid_n

    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    tile_peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, tile_peaks

    logger.info_once("Glimmer R9700 SplitWave GU v2 (%s) is active.", cfg.name)

    launch, _ = get_splitwave_gu_v2_launcher(
        k, cfg, single_round, _strip_barrier=_strip_barrier, _mutant=_mutant
    )
    ckey = ("r97bw_sw", qx.device, k, cfg, single_round, _strip_barrier, _mutant)
    _run_compiled(
        ckey,
        launch,
        (
            qx.contiguous().reshape(-1).view(torch.int32),
            xs.contiguous().reshape(-1),
            sx.contiguous().reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1),
            off.reshape(-1),
            h_out.reshape(-1).view(torch.int32),
            tile_peaks.reshape(-1),
        ),
        (int(m), int(n), int(grid_m), int(grid_n), int(grid_total), _stream(qx)),
    )
    return h_out, tile_peaks


def r9700_splitwave_gu_v2_quant(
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
    config: R9700SplitWaveGuV2Config | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full fused W4A8 `gate+up` + BF16 SwiGLU + exact TP1/TP2 INT8 quant."""
    from . import int4_rdna4

    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = r9700_splitwave_gu_v2_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    if parallel:
        if (
            peak_gather is None
            and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR
            and m <= 128
        ):
            from .rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_reduce_peak_quant,
            )

            fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
            if fused_res is not None:
                return fused_res
        local_peaks = int4_rdna4.reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"R9700 SplitWave v2 TP2 SwiGLU requires global peaks {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return int4_rdna4.peak_act_quant(h_out, global_peaks)
    return int4_rdna4.peak_act_quant(h_out, tile_peaks)


def warm_up_r9700_splitwave_gu_v2(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_rounds: tuple[bool, ...] = (False, True),
) -> None:
    """Precompile every reachable `gfx1201` SplitWave v2 kernel (`0` late JIT)."""
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    seen: set[R9700SplitWaveGuV2Config] = set()
    for m in range(17, 65):
        cfg = pick_r9700_splitwave_gu_v2(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        for sr in single_rounds:
            h_out, tile_peaks = r9700_splitwave_gu_v2_peaks(
                qx, xs, sx, qw, ws, off, single_round=sr, config=cfg
            )
            int4_rdna4.peak_act_quant(h_out, tile_peaks)
            if parallel:
                int4_rdna4.reduce_row_peaks(tile_peaks)
                dummy_global = torch.zeros((m, 2), dtype=torch.float32, device=device)
                int4_rdna4.peak_act_quant(h_out, dummy_global)
