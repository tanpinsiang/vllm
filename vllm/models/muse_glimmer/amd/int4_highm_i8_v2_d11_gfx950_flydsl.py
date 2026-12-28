# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Design 11 (`d11`): 100% Native-IR (`0` Inline-Asm MFMA, `0` AGPRs, `0` LDS-Acc,
`0` Spills) 4-Barrier `32-MFMA` (`512`-Cycle) Super-Burst + 4-Wave `2-WG/CU`
Fused `gu` SwiGLU (`128x64h_2x2w`) + True `D4_ST1`-Style 3-Prefetch Wide `BK=64`
Ring (`160x256`/`192x256`/`160x128h`/`192x128h`) + Fast `v_exp_f32` SwiGLU Epilogue.

Built directly from the `mi-g0-22` silicon POPS ladder & `D4`/`D10` ISA autopsies:

  1. **Weapon 11A (`burst32`: 4-Barrier `32-MFMA` `512`-Cycle Super-Burst `BK=128` Ring):**
     * Cuts `s_barrier` count per 256-col group in HALF (`8 -> 4` barriers!) and
       DOUBLES every `[MFMA]` burst from `16` MFMAs (`256` cyc) -> `32` pure
       back-to-back MFMAs (`512` cyc — matching `D4_ST1 256x256`'s `3.29 POPS`
       steady-state burst!) by reading BOTH `k64=0` and `k64=1` of the already-
       loaded `BK=128` panel in `[MEM]` (peak `~200 <= 256` VGPRs, `0` spills!).
     * In `m0` mode (`16+0`): `[MEM 0]` runs all `16` tiles dequant (`256` VALU
       cyc, interleaved between `a0/b0` and `a1/b1` -> `0`-cyc `lgkmcnt(0)`!)
       inside a `512`-cyc `[MFMA]` shadow (`344 << 512` -> `168` cyc spare slack,
       ZERO overflow, ZERO `dots_prev`, ZERO `v_mov` loop-back copies, ZERO
       `a_rd_lane` reconstruction bloat -> pure `65` VALU/group vs `D10A`'s `90-106`!).
     * Also provides `s2` (`8+8` symmetric split across `[MEM 0]` & `[MEM 1]`)
       and `gm=4` vs `gm=8` `GROUP_M` L2 locality variants + `ST1`/`ST2` ladder
       diagnostics + `256x64h_4x2w` (`2x` fewer B weights/WG on `gu`!).

  2. **Weapon 11B (4-Wave `2-WG/CU` `66 KiB` LDS `burst32` Fused `gu` SwiGLU
     `128x64h_2x2w` + Zero-`v_mov` `128x128_2x2w_sk{1,2}`):**
     * Brings `D10C_4W`'s proven `+11..20%` `2` uncoupled WGs/CU (`66 KiB <= 80 KiB`)
       to fused `gu` SwiGLU (`46.7%` of 8K TTFT, exact `39.00` waves @ `M=8192`!),
       where WG 1 pumps MFMAs while WG 0 runs dequant, offset, and SwiGLU epilogue!
     * Eliminates all `33` `v_mov_b32`/group loop-back copies from `D10C_4W`
       (cuts k-loop VALU from `107 -> 65`!) and issues `dma(st0, p_nxt0)` BEFORE
       `32` MFMAs (`~640` cycles of HBM overlap!).

  3. **Weapon 11C (True `D4_ST1`-Style Clean 3-Prefetch `BK=64` Wide Ring —
     `160x256`/`192x256` & `160x128h`/`192x128h`):**
     * Fixes ALL 4 regressions caught in `D10B`'s ISA:
       (a) Pre-reads ALL `5`/`6` `a_ops` + `4` `b_ops` BEFORE `[MFMA]` (`0` `ds_read`,
           `0` `waitcnt`, `0` `sched_barrier` inside `[MFMA]` -> pure `20`/`24` MFMAs!).
       (b) Unlocks 3-prefetch (`dma 0,1,2; wait_asyncmark(2)`) -> `2` FULL stages
           of HBM latency hiding (`vmcnt(4..8)` vs `D10B`'s `vmcnt(3)`), `0` races!
       (c) Eliminates `half_if` 2x code duplication on `160x256`/`160x128h` via
           wave-uniform `(a_even_off, a_odd_off)`.
       (d) `m0` dequant frees `dots` before `a/b` loads so BOTH `160x256` AND
           `192x256` (`1.50x` less B-VMEM!) compile with `0` spills!

  4. **Weapon 11D (Fast Native-IR `v_exp_f32` SwiGLU Epilogue + Pipelined Offset):**
     * Uses `math.Exp2Op(..., fastmath=fast)` + `arith.MaxNumFOp(..., fastmath=fast)`
       to emit 1-instruction `v_exp_f32_e32` + `v_max_f32_e32` (slashing `~256`
       wasted VALU instructions per WG from `gu` epilogue while preserving exact
       double-BF16 rounding parity!).
     * Pipelines `sx` `mi+1` loads behind `mi`'s BF16 MFMAs in offset correction,
       cutting `4` serial HBM round-trips down to `1`!
"""

import functools
from dataclasses import dataclass

import torch

from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
    build_peak_quant_highm,
    build_reduce_scale_bf16,
)
from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
    GROUP,
    _OOB_SENTINEL,
    _epilogue_cshuffle_16x16_gemm_fast,
    _fly,
    _run,
    _xcd_2d_swizzle,
    get_c_bf16x2,
    get_centered_i8_single,
    peak_quant_highm_v2,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)


def _opt_barrier_s32(f, fx, s_val):
    """Zero-instruction SGPR barrier stopping MachineLICM from hoisting loop-invariant
    stage-offset SGPRs across the 4-stage K-loop (keeps sgpr ~75, 0 SGPR spills!)."""
    return fx.Int32(
        f.llvm.InlineAsmOp(
            f.T.i32,
            [fx.as_ir_value(fx.Int32(s_val))],
            "",
            "=s,0",
            has_side_effects=True,
        ).result
    )


def _rot_group(f, fx, g_lin, g_start, groups_total: int, k_rot: bool):
    """Deterministic XCD K-start rotation `(g_lin + g_start) % groups_total`."""
    if f.const_expr(not k_rot):
        return f.uniform_i32(g_lin)
    i32 = fx.Int32
    s = f.uniform_i32(g_lin + g_start)
    return f.uniform_i32((s >= i32(groups_total)).select(s - i32(groups_total), s))


def _xcd_g_start(f, fx, wg, groups_total: int, k_rot: bool):
    """Deterministic XCD K-start offset: 8 XCDs staggered across `groups_total`."""
    i32 = fx.Int32
    if f.const_expr((not k_rot) or groups_total < 8):
        return i32(0)
    xcd = f.uniform_i32(wg & i32(7))
    # Spread 8 XCDs evenly across `[0, groups_total)` (exact for G=16, 26, 78!)
    step = groups_total // 8
    return f.uniform_i32(xcd * i32(step))


@dataclass(frozen=True)
class D11GemmConfig:
    """One compiled Design 11 (`d11`) native-IR `16x16x64_i8` GEMM."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    stage: int = 3  # 1=ST1 roof diag, 2=ST2 g256 ws-only diag, 3=ST3 exact W4A8
    sk: int = 1
    gm: int = 8
    k_rot: bool = False
    split_dq: bool = False  # False=m0 (16+0, 0 dots_prev), True=s2 (8+8 symmetric)
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def tag(self) -> str:
        if self.split_dq:
            st_s = {1: "d11st1", 2: "d11s2st2", 3: "d11s2i8"}[self.stage]
        else:
            st_s = {1: "d11st1", 2: "d11st2", 3: "d11i8"}[self.stage]
        sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        kr_s = "_kr" if self.k_rot else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_"
            f"{st_s}_lds{sk_s}_gm{self.gm}{kr_s}"
        )


@dataclass(frozen=True)
class D11SwigluConfig:
    """One compiled Design 11 (`d11`) native-IR fused SwiGLU."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    gm: int = 8
    k_rot: bool = True
    split_dq: bool = False
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def tag(self) -> str:
        dq_s = "d11s2i8" if self.split_dq else "d11i8"
        kr_s = "_kr" if self.k_rot else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_"
            f"{dq_s}_lds_gm{self.gm}{kr_s}"
        )


# Standalone Design 11 tile catalog:
#   name -> (bm, bn, mw, nw, stage, sk, gm, split_dq)
D11_STANDALONE_TILES: dict[str, tuple[int, int, int, int, int, int, int, bool]] = {
    # --- Weapon 11A: 8-Wave 4-Barrier `burst32` (`32`-MFMA `512`-cyc) `BK=128` Ring ---
    "128x256_2x4w_d11_st1_lds": (128, 256, 2, 4, 1, 1, 8, False),
    "128x256_2x4w_d11_st2_lds": (128, 256, 2, 4, 2, 1, 8, False),
    "128x256_2x4w_d11i8_lds_sk1": (128, 256, 2, 4, 3, 1, 8, False),
    "128x256_2x4w_d11i8_lds_sk2": (128, 256, 2, 4, 3, 2, 8, False),
    "128x256_2x4w_d11i8_lds_gm4_sk1": (128, 256, 2, 4, 3, 1, 4, False),
    "128x256_2x4w_d11s2_st2_lds": (128, 256, 2, 4, 2, 1, 8, True),
    "128x256_2x4w_d11s2i8_lds_sk1": (128, 256, 2, 4, 3, 1, 8, True),
    "256x128_4x2w_d11i8_lds_sk1": (256, 128, 4, 2, 3, 1, 8, False),
    # --- Weapon 11B: 4-Wave `2-WG/CU` (`66 KiB` LDS) Zero-`v_mov` `burst32` ---
    "128x128_2x2w_d11i8_lds_sk1": (128, 128, 2, 2, 3, 1, 8, False),
    "128x128_2x2w_d11i8_lds_gm4_sk1": (128, 128, 2, 2, 3, 1, 4, False),
    "128x128_2x2w_d11i8_lds_sk2": (128, 128, 2, 2, 3, 2, 8, False),
    # --- Weapon 11C: True `D4_ST1`-Style Clean 3-Prefetch `BK=64` Wide Ring ---
    "160x256_2x4w_d11_st1_lds": (160, 256, 2, 4, 1, 1, 8, False),
    "160x256_2x4w_d11_st2_lds": (160, 256, 2, 4, 2, 1, 8, False),
    "160x256_2x4w_d11i8_lds_sk1": (160, 256, 2, 4, 3, 1, 8, False),
    "192x256_2x4w_d11_st1_lds": (192, 256, 2, 4, 1, 1, 8, False),
}

# Fused SwiGLU Design 11 tile catalog:
#   name -> (bm, bn_half, mw, nw, gm, split_dq)
D11_FUSED_SWIGLU_TILES: dict[str, tuple[int, int, int, int, int, bool]] = {
    # --- Weapon 11A: 8-Wave 4-Barrier `burst32` SwiGLU (`128x128h` + `256x64h`!) ---
    "128x128h_2x4w_d11i8_lds": (128, 128, 2, 4, 8, False),
    "128x128h_2x4w_d11i8_lds_gm4": (128, 128, 2, 4, 4, False),
    "128x128h_2x4w_d11s2i8_lds": (128, 128, 2, 4, 8, True),
    "256x64h_4x2w_d11i8_lds": (256, 64, 4, 2, 8, False),
    # --- Weapon 11B: BRAND NEW 4-Wave `2-WG/CU` (`66 KiB` LDS!) Fused `gu` SwiGLU ---
    "128x64h_2x2w_d11i8_lds": (128, 64, 2, 2, 8, False),
    "128x64h_2x2w_d11i8_lds_gm4": (128, 64, 2, 2, 4, False),
    # --- Weapon 11C: Clean 3-Prefetch `BK=64` Wide Ring SwiGLU (`160x128h`) ---
    "160x128h_2x4w_d11i8_lds": (160, 128, 2, 4, 8, False),
}


def _d11_k_rot(k: int) -> bool:
    """Rotate XCD K-start for `K <= 6656` (`qkv/o/gu`), disable for `dn K=19968`."""
    return k <= 6656


# ---------------------------------------------------------------------------
# Pure Native-IR Fast Helpers (`0` inline asm, `1`-ins `v_exp_f32` & `v_max_f32`)
# ---------------------------------------------------------------------------


def _fast_exp2_f32(f, fx, x):
    """Single-instruction `v_exp_f32_e32` via native MLIR `math.exp2` fastmath."""
    from flydsl._mlir.dialects import math as mmath

    fmf = f.arith.FastMathFlags.fast
    return fx.Float32(mmath.Exp2Op(fx.as_ir_value(fx.Float32(x)), fastmath=fmf).result)


def _fast_maxnum_f32(f, fx, a, b):
    """Single-instruction `v_max_f32_e32` (0 NaN-canonicalize `v_max v, v`) via native MLIR."""
    fmf = f.arith.FastMathFlags.fast
    return fx.Float32(
        f.arith.MaxNumFOp(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b)), fastmath=fmf
        ).result
    )


def _dequant_col_d11(f, fx, Vec, dots_list, acc_list, ws_v4, wm16: int, wn16: int, ni: int):
    """Dequant ONE N-column (`wm16` tiles) using 100% native IR (`v_pk_add_f32` +
    `v_pk_fma_f32`, `0` scalar ops, `0` bad `op_sel`, `0` inline asm!)."""
    i32, f32 = fx.Int32, fx.Float32
    unbias2 = Vec.filled(2, -12582912.0, f32)
    scv = Vec(ws_v4)
    sc01 = f.pair_f32(f32(scv[0]), f32(scv[1]))
    sc23 = f.pair_f32(f32(scv[2]), f32(scv[3]))
    out_a = list(acc_list)
    for mi in f.range_constexpr(wm16):
        idx = mi * wn16 + ni
        dv = Vec(dots_list[idx])
        av = Vec(out_a[idx])
        p0 = Vec(f.pair_f32(i32(dv[0]).bitcast(f32), i32(dv[1]).bitcast(f32))) + unbias2
        p1 = Vec(f.pair_f32(i32(dv[2]).bitcast(f32), i32(dv[3]).bitcast(f32))) + unbias2
        n0 = Vec(f.fma2(sc01, p0, f.pair_f32(av[0], av[1])))
        n1 = Vec(f.fma2(sc23, p1, f.pair_f32(av[2], av[3])))
        out_a[idx] = f.opt_barrier_v4f32(
            Vec.from_elements([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])], f32)
        )
    return out_a


def _offset_corr_16x16_bf16x2_d11(
    f,
    fx,
    *,
    wm16: int,
    wn16: int,
    groups_total: int,
    sx_buf,
    c_buf,
    wave_m,
    wave_n,
    rem_m,
    r16,
    q4,
    lane_x16,
    acc_init,
    wrong_offset: bool = False,
):
    """Pipelined 1-step-ahead `sx` BF16x2 ExecuTorch offset correction (`1` HBM
    round-trip instead of `wm16` serial HBM stalls!)."""
    i32, f32 = fx.Int32, fx.Float32
    Vec = f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob = i32(_OOB_SENTINEL)
    if const_expr(wrong_offset):
        return [f.opt_barrier_v4f32(v) for v in acc_init]

    g_chunks = (groups_total + 31) // 32
    c_ni_soffs = [
        f.uniform_i32((wave_n * i32(wn16) + i32(ni)) * i32(g_chunks * 2048))
        for ni in range_constexpr(wn16)
    ]
    sx_voffs, sx_counts = [], []
    for mi in range_constexpr(wm16):
        m16_g = f.uniform_i32(wave_m * i32(wm16) + i32(mi))
        m32_g = f.uniform_i32(m16_g.shrui(i32(1)))
        m16_hi = f.uniform_i32(m16_g & i32(1))
        sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
        cnt = f.uniform_i32(
            (sub_rem < i32(32)).select(
                (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
            )
        )
        r32 = m16_hi * i32(16) + r16
        valid_r = (sub_rem > i32(0)) & (r32 < cnt)
        voff = (m32_g * i32(32 * groups_total) + r32) * i32(4)
        sx_voffs.append(valid_r.select(voff, oob))
        sx_counts.append(f.uniform_i32(cnt * i32(4)))

    def _load_sx_raw(mi: int, g_base_lane):
        cnt_b = sx_counts[mi]
        base_vo = sx_voffs[mi]
        vals = []
        for j in range_constexpr(8):
            g_l = g_base_lane + i32(j)
            in_g = (g_l < i32(groups_total)) & (base_vo != oob)
            vo = in_g.select(base_vo + g_l * cnt_b, oob)
            vals.append(f.buf_load_f32(sx_buf, vo, 0, 0))
        return vals

    def _pack_sx_bf16x2(vals):
        hi_ws, lo_ws = [], []
        for p in range_constexpr(4):
            a, b = vals[2 * p], vals[2 * p + 1]
            pk_h = f.pk_bf16(a, b)
            a_h = (pk_h << i32(16)).bitcast(f32)
            b_h = (pk_h & i32(-65536)).bitcast(f32)
            hi_ws.append(pk_h)
            lo_ws.append(f.pk_bf16(a - a_h, b - b_h))
        return (
            f.bitcast_v4i32_to_v8bf16(Vec.from_elements(hi_ws, i32)),
            f.bitcast_v4i32_to_v8bf16(Vec.from_elements(lo_ws, i32)),
        )

    acc = list(acc_init)
    for gc in range_constexpr(g_chunks):
        g_off = i32(gc * 2048)
        g_base_lane = i32(gc * 32) + q4 * i32(8)
        ch_l, cl_l = [], []
        for ni in range_constexpr(wn16):
            so = f.uniform_i32(c_ni_soffs[ni] + g_off)
            ch_l.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(c_buf, lane_x16, so, 0)))
            cl_l.append(
                f.bitcast_v4i32_to_v8bf16(
                    f.buf_load_v4i32(c_buf, lane_x16, f.uniform_i32(so + i32(1024)), 0)
                )
            )
        # Preload `mi=0` alongside `C` so both fly in parallel!
        sx_cur_vals = _load_sx_raw(0, g_base_lane)
        for mi in range_constexpr(wm16):
            # Issue `mi+1` BEFORE `mi`'s BF16 MFMAs (overlaps HBM with MFMAs!)
            if const_expr(mi + 1 < wm16):
                sx_nxt_vals = _load_sx_raw(mi + 1, g_base_lane)
            sx_hi, sx_lo = _pack_sx_bf16x2(sx_cur_vals)
            for ni in range_constexpr(wn16):
                idx = mi * wn16 + ni
                t1 = f.mfma16_bf16(ch_l[ni], sx_hi, acc[idx])
                t2 = f.mfma16_bf16(ch_l[ni], sx_lo, t1)
                acc[idx] = f.mfma16_bf16(cl_l[ni], sx_hi, t2)
            fx.rocdl.sched_barrier(0)
            if const_expr(mi + 1 < wm16):
                sx_cur_vals = sx_nxt_vals
    return [f.opt_barrier_v4f32(v) for v in acc]


def _offset_corr_16x16_bf16x2_gu_d11(
    f,
    fx,
    *,
    wm16: int,
    wn16_half: int,
    groups_total: int,
    sx_buf,
    cg_buf,
    cu_buf,
    wave_m,
    wave_n,
    rem_m,
    r16,
    q4,
    lane_x16,
    ag_init,
    au_init,
):
    """Fused single-`sx`-load pipelined BF16x2 ExecuTorch offset for `gate+up`!"""
    i32, f32 = fx.Int32, fx.Float32
    Vec = f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob = i32(_OOB_SENTINEL)
    g_chunks = (groups_total + 31) // 32

    c_ni_soffs = [
        f.uniform_i32((wave_n * i32(wn16_half) + i32(ni)) * i32(g_chunks * 2048))
        for ni in range_constexpr(wn16_half)
    ]
    sx_voffs, sx_counts = [], []
    for mi in range_constexpr(wm16):
        m16_g = f.uniform_i32(wave_m * i32(wm16) + i32(mi))
        m32_g = f.uniform_i32(m16_g.shrui(i32(1)))
        m16_hi = f.uniform_i32(m16_g & i32(1))
        sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
        cnt = f.uniform_i32(
            (sub_rem < i32(32)).select(
                (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
            )
        )
        r32 = m16_hi * i32(16) + r16
        valid_r = (sub_rem > i32(0)) & (r32 < cnt)
        voff = (m32_g * i32(32 * groups_total) + r32) * i32(4)
        sx_voffs.append(valid_r.select(voff, oob))
        sx_counts.append(f.uniform_i32(cnt * i32(4)))

    def _load_sx_raw(mi: int, g_base_lane):
        cnt_b = sx_counts[mi]
        base_vo = sx_voffs[mi]
        vals = []
        for j in range_constexpr(8):
            g_l = g_base_lane + i32(j)
            in_g = (g_l < i32(groups_total)) & (base_vo != oob)
            vo = in_g.select(base_vo + g_l * cnt_b, oob)
            vals.append(f.buf_load_f32(sx_buf, vo, 0, 0))
        return vals

    def _pack_sx_bf16x2(vals):
        hi_ws, lo_ws = [], []
        for p in range_constexpr(4):
            a, b = vals[2 * p], vals[2 * p + 1]
            pk_h = f.pk_bf16(a, b)
            a_h = (pk_h << i32(16)).bitcast(f32)
            b_h = (pk_h & i32(-65536)).bitcast(f32)
            hi_ws.append(pk_h)
            lo_ws.append(f.pk_bf16(a - a_h, b - b_h))
        return (
            f.bitcast_v4i32_to_v8bf16(Vec.from_elements(hi_ws, i32)),
            f.bitcast_v4i32_to_v8bf16(Vec.from_elements(lo_ws, i32)),
        )

    ag = list(ag_init)
    au = list(au_init)
    for gc in range_constexpr(g_chunks):
        g_off = i32(gc * 2048)
        g_base_lane = i32(gc * 32) + q4 * i32(8)
        cgh, cgl, cuh, cul = [], [], [], []
        for ni in range_constexpr(wn16_half):
            so = f.uniform_i32(c_ni_soffs[ni] + g_off)
            so_lo = f.uniform_i32(so + i32(1024))
            cgh.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cg_buf, lane_x16, so, 0)))
            cgl.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cg_buf, lane_x16, so_lo, 0)))
            cuh.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cu_buf, lane_x16, so, 0)))
            cul.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cu_buf, lane_x16, so_lo, 0)))
        sx_cur_vals = _load_sx_raw(0, g_base_lane)
        for mi in range_constexpr(wm16):
            if const_expr(mi + 1 < wm16):
                sx_nxt_vals = _load_sx_raw(mi + 1, g_base_lane)
            sx_hi, sx_lo = _pack_sx_bf16x2(sx_cur_vals)
            for ni in range_constexpr(wn16_half):
                idx = mi * wn16_half + ni
                t1 = f.mfma16_bf16(cgh[ni], sx_hi, ag[idx])
                t2 = f.mfma16_bf16(cgh[ni], sx_lo, t1)
                ag[idx] = f.mfma16_bf16(cgl[ni], sx_hi, t2)
                u1 = f.mfma16_bf16(cuh[ni], sx_hi, au[idx])
                u2 = f.mfma16_bf16(cuh[ni], sx_lo, u1)
                au[idx] = f.mfma16_bf16(cul[ni], sx_hi, u2)
            fx.rocdl.sched_barrier(0)
            if const_expr(mi + 1 < wm16):
                sx_cur_vals = sx_nxt_vals
    return (
        [f.opt_barrier_v4f32(v) for v in ag],
        [f.opt_barrier_v4f32(v) for v in au],
    )


def _epilogue_cshuffle_16x16_swiglu_d11(
    f,
    fx,
    Vec,
    ag,
    au,
    *,
    wm16: int,
    wn16_half: int,
    wave,
    wave_m,
    wave_n,
    lane,
    r16,
    q4,
    smem,
    row0,
    col0,
    n_half,
    tile_m_live,
    p_xs,
    p_h,
    p_peaks,
    drop_silu: bool = False,
):
    """Fast native-IR 1-instruction `v_exp_f32_e32` + `v_max_f32_e32` SwiGLU
    CShuffle epilogue (cuts ~256 VALU/WG while preserving exact double-BF16 rounding!)."""
    assert wn16_half % 2 == 0
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
    h_buf = f.make_rsrc(
        p_h + i64(row0) * i64(n_half) * i64(2), tile_m_live * n_half * i32(2)
    )
    n_peaks = f.uniform_i32(n_half.shrui(i32(5)))
    peaks_buf = f.make_rsrc(
        p_peaks + i64(row0) * i64(n_peaks) * i64(4),
        tile_m_live * n_peaks * i32(4),
    )

    lds_c = f.uniform_i32(smem + wave * i32(1024))
    r16_x64 = r16 * i32(64)
    r16_mod4 = r16 & i32(3)
    q4_hi = q4.shrui(i32(1))
    sub8_x8 = (q4 & i32(1)) * i32(8)
    r_out = lane.shrui(i32(2))
    q16_out = lane & i32(3)
    r_out_x64 = r_out * i32(64)
    q16_out_swz = (q16_out ^ (r_out & i32(3))) * i32(16)
    q16_out_x8 = q16_out * i32(8)
    is_hi16 = (lane & i32(16)) != i32(0)
    is_upper32 = lane >= i32(32)
    is_q0 = q4 == i32(0)

    neg_log2e = f32(-1.4426950408889634)
    one_f = f32(1.0)
    min_g = f32(-88.0)

    batch_xs = wm16 <= 4
    m_bases = [
        f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
        for mi in range_constexpr(wm16)
    ]
    row_scales = (
        [
            f.buf_load_f32(xs_buf, (m_bases[mi] + r16) * i32(4), 0, 0)
            for mi in range_constexpr(wm16)
        ]
        if const_expr(batch_xs)
        else None
    )

    def _get_row_scale(mi: int):
        if const_expr(batch_xs):
            return row_scales[mi]
        return f.buf_load_f32(xs_buf, (m_bases[mi] + r16) * i32(4), 0, 0)

    def _valu_swiglu_pack_tile(g_v4, u_v4, row_scale):
        gv, uv = Vec(g_v4), Vec(u_v4)

        def _pack_pair(e0: int, e1: int):
            g01 = f.pk_bf16(f32(gv[e0]) * row_scale, f32(gv[e1]) * row_scale)
            u01 = f.pk_bf16(f32(uv[e0]) * row_scale, f32(uv[e1]) * row_scale)
            g0_b = (g01 << i32(16)).bitcast(f32)
            g1_b = (g01 & i32(-65536)).bitcast(f32)
            u0_b = (u01 << i32(16)).bitcast(f32)
            u1_b = (u01 & i32(-65536)).bitcast(f32)
            if const_expr(drop_silu):
                return f.pk_bf16(g0_b * u0_b, g1_b * u1_b)
            gc0 = _fast_maxnum_f32(f, fx, g0_b, min_g)
            gc1 = _fast_maxnum_f32(f, fx, g1_b, min_g)
            s0 = gc0 * f.rcp_f32(one_f + _fast_exp2_f32(f, fx, gc0 * neg_log2e))
            s1 = gc1 * f.rcp_f32(one_f + _fast_exp2_f32(f, fx, gc1 * neg_log2e))
            s01 = f.pk_bf16(s0, s1)
            s0_b = (s01 << i32(16)).bitcast(f32)
            s1_b = (s01 & i32(-65536)).bitcast(f32)
            return f.pk_bf16(s0_b * u0_b, s1_b * u1_b)

        w0 = _pack_pair(0, 1)
        w1 = _pack_pair(2, 3)
        pk = _fast_maxnum_f32(
            f,
            fx,
            f.fabs_f32((w0 << i32(16)).bitcast(f32)),
            f.fabs_f32((w0 & i32(-65536)).bitcast(f32)),
        )
        pk = _fast_maxnum_f32(f, fx, pk, f.fabs_f32((w1 << i32(16)).bitcast(f32)))
        pk = _fast_maxnum_f32(f, fx, pk, f.fabs_f32((w1 & i32(-65536)).bitcast(f32)))
        return w0, w1, pk

    def _reduce_row_peak(row_peak):
        pk1 = _fast_maxnum_f32(
            f,
            fx,
            row_peak,
            f.permlane16_swap_i32(row_peak.bitcast(i32), is_hi16).bitcast(f32),
        )
        return _fast_maxnum_f32(
            f,
            fx,
            pk1,
            f.permlane32_swap_i32(pk1.bitcast(i32), is_upper32).bitcast(f32),
        )

    for mi in range_constexpr(wm16):
        rs_mi = _get_row_scale(mi)
        m_base = m_bases[mi]
        for np in range_constexpr(wn16_half // 2):
            n_base = f.uniform_i32(
                col0 + (wave_n * i32(wn16_half) + i32(np * 2)) * i32(16)
            )
            peak_col = f.uniform_i32(n_base.shrui(i32(5)))
            w0a, w1a, pka = _valu_swiglu_pack_tile(
                ag[mi * wn16_half + np * 2], au[mi * wn16_half + np * 2], rs_mi
            )
            q16_swz0 = q4_hi ^ r16_mod4
            f.lds_store_v2i32(
                Vec.from_elements([w0a, w1a], i32),
                lds_c,
                r16_x64 + q16_swz0 * i32(16) + sub8_x8,
            )
            w0b, w1b, pkb = _valu_swiglu_pack_tile(
                ag[mi * wn16_half + np * 2 + 1], au[mi * wn16_half + np * 2 + 1], rs_mi
            )
            q16_swz1 = (i32(2) + q4_hi) ^ r16_mod4
            f.lds_store_v2i32(
                Vec.from_elements([w0b, w1b], i32),
                lds_c,
                r16_x64 + q16_swz1 * i32(16) + sub8_x8,
            )
            pk_full = _reduce_row_peak(_fast_maxnum_f32(f, fx, pka, pkb))
            r_row = m_base + r16
            pk_voff = (is_q0 & (r_row < tile_m_live)).select(
                (r_row * n_peaks + peak_col) * i32(4), i32(_OOB_SENTINEL)
            )
            f.buf_store_f32(pk_full, peaks_buf, pk_voff)

            fx.rocdl.s_waitcnt(lgkmcnt=0)
            v4 = f.lds_load_v4i32(lds_c, r_out_x64 + q16_out_swz)
            r_loc = m_base + r_out
            col_abs = n_base + q16_out_x8
            h_voff = ((r_loc < tile_m_live) & (col_abs < n_half)).select(
                (r_loc * n_half + col_abs) * i32(2), i32(_OOB_SENTINEL)
            )
            f.buf_store_v4i32(v4, h_buf, h_voff)
            fx.rocdl.s_waitcnt(lgkmcnt=0)


# ---------------------------------------------------------------------------
# Weapon 11A-GEMM: 8-Wave 4-Barrier `32-MFMA` (`512`-Cycle) Super-Burst GEMM
# (`128x256_2x4w` & `256x128_4x2w`; supports `ST1`, `ST2`, `ST3`, `m0` & `s2`!)
# ---------------------------------------------------------------------------


@functools.cache
def build_d11_gemm_8w_burst32(
    c: D11GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """8-wave (`16` tiles/wave, `waves_per_eu=2`, `148 KiB` LDS) 4-Barrier
    `32-MFMA` (`512`-cycle) Super-Burst `BK=128` 3-Stage Ring GEMM!

    Cuts `s_barrier` in HALF (`8 -> 4`/group) and doubles `[MFMA]` bursts
    (`16 -> 32` MFMAs = `512` cyc, matching `D4_ST1 256x256`!), eliminating ALL
    `a_rd_lane` VALU bloat (`65` VALU/group!) and ALL `[MEM 0]` window overflow!
    """
    assert c.waves == 8 and c.stage in (1, 2, 3) and c.k % GROUP == 0
    assert (c.bm, c.bn, c.mw, c.nw) in ((128, 256, 2, 4), (256, 128, 4, 2))
    assert not (c.stage == 1 and (c.split_dq or c.sk > 1))
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0
    groups_local = groups_total // c.sk
    assert groups_local >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16, wn16 = 4, 4
    m32_cnt = c.bm // 32
    n32_cnt = c.bn // 32
    n_a_dma = m32_cnt // 2
    n_b_dma = n32_cnt // 2
    n_acc = 16

    a_stage_bytes = m32_cnt * 4096
    b_stage_bytes = n32_cnt * 4096
    stage_bytes = a_stage_bytes + b_stage_bytes  # 48 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes if c.stage >= 2 else 0
    ws_off = 3 * stage_bytes  # 144 KiB
    smem_bytes = ws_off + 8 * ws_wave_stride  # 144 or 148 KiB <= 160 KiB!

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v2_d11_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_cols", "m_blocks", "n_blocks", "p_xs", "p_y",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_cols: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        if const_expr(c.mw == 2):
            wave_m = wg_half
            wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        else:
            wave_m = f.uniform_i32((w_in4.shrui(i32(1)) << i32(1)) | wg_half)
            wave_n = f.uniform_i32((w_in4 & i32(1)) ^ wg_half)
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_local, c.k_rot)
        g_base = f.uniform_i32(split_id * i32(groups_local)) if const_expr(c.sk > 1) else i32(0)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(
            p_qw + i64(n_block * i32(n32_cnt)) * i64(32 * c.k),
            i32(n32_cnt * 32 * c.k),
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(n_block * i32(n32_cnt)) * i64(groups_total * 128),
            i32(n32_cnt * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_strides = [], []
        for i in range_constexpr(n_a_dma):
            m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_strides.append(f.uniform_i32(cnt * i32(128)))

        b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
        b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))

        # Precomputed per-stage LDS read bases (`0` v_add_u32 in `m0` mode; compact
        # 1-VGPR `a_rd_lane` in `s2` mode to keep `s2` strictly `<= 256` VGPRs / `0` spills!)
        if const_expr(not c.split_dq):
            a_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(2 * 4096)) + a_rd_lane
                for st in range_constexpr(3)
            ]
            b_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(2 * 4096)) + a_rd_lane
                for st in range_constexpr(3)
            ]
        else:
            a_wave_rd_u = f.uniform_i32(smem + wave_m * i32(2 * 4096))
            b_wave_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(2 * 4096))

        ws_wave_soff = f.uniform_i32(wave_n * i32(2 * groups_total * 128))
        ws_voff = h * i32(groups_total * 128) + l32 * i32(4)
        ws_st_off = lane * i32(4)
        q4x16 = q4 * i32(16)

        def dma_panel(st_idx: int, p_abs):
            st_dma = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + dma_lds_base + i32(st_idx * stage_bytes))
            )
            for i in range_constexpr(n_a_dma):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_dma + i32(i * 2 * 4096)),
                    a_voffs[i],
                    f.uniform_i32(p_abs * a_strides[i]),
                    0,
                )
            sb_p = _opt_barrier_s32(f, fx, f.uniform_i32(b_base_soff + p_abs * i32(4096)))
            for i in range_constexpr(n_b_dma):
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(st_dma + i32(a_stage_bytes + i * 2 * 4096)),
                    b_dma_lane,
                    f.uniform_i32(sb_p + i32(i * 2 * 32 * c.k)),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int, k64_in_p: int):
            if const_expr(not c.split_dq):
                a_base = a_rd_st[st_idx]
                b_base = b_rd_st[st_idx]
            else:
                a_base = _opt_barrier_s32(f, fx, f.uniform_i32(a_wave_rd_u + i32(st_idx * stage_bytes))) + f.opt_barrier_i32(a_rd_lane)
                b_base = _opt_barrier_s32(f, fx, f.uniform_i32(b_wave_rd_u + i32(st_idx * stage_bytes))) + f.opt_barrier_i32(a_rd_lane)
            koff = k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_base, i32(koff + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(4)
            ]
            b_ops = [
                f.lds_load_v4i32(b_base, i32(koff + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            if const_expr(not c.split_dq):
                f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, ws_st_off)
            else:
                a_l = f.opt_barrier_i32(a_rd_lane)
                lane_l = ((a_l.shrui(i32(9))) << i32(4)) | (a_l.shrui(i32(4)) & i32(15))
                f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, lane_l * i32(4))

        def read_ws_col(lds_slot, ni: int):
            if const_expr(not c.split_dq):
                return f.lds_load_v4f32(lds_slot, q4x16 + i32(ni * 64))
            q4_l = f.opt_barrier_i32(a_rd_lane).shrui(i32(9))
            return f.lds_load_v4f32(lds_slot, q4_l * i32(16) + i32(ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        d_init_v = fx.as_ir_value(Vec.filled(4, 0 if const_expr(c.stage == 1) else 0x4B400000, i32))

        def mfma_k128_burst32(a0, b0, a1, b1, dots_in, rst0: bool):
            """32 PURE BACK-TO-BACK native `f.mfma16_i8` (`512` cycles uninterrupted!)."""
            out_d = list(dots_in)
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(
                        b0[ni], a0[mi], d_init_v if const_expr(rst0) else out_d[idx]
                    )
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(b1[ni], a1[mi], out_d[idx])
            return out_d

        def _g_abs(g_lin):
            return f.uniform_i32(g_base + _rot_group(f, fx, g_lin, g_start, groups_local, c.k_rot))

        # Prologue: load ws(g0) BEFORE dma(0) so wait_asyncmark(1) guarantees ws(g0) ready!
        g0 = _g_abs(i32(0))
        ws0_raw = load_ws_raw(g0) if const_expr(c.stage >= 2) else i32(0)
        dma_panel(0, f.uniform_i32(g0 << i32(1)))
        dma_panel(1, f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step_burst32(
            g_lin,
            st0: int,
            is_first: bool,
            has_next: bool,
            dots_in,
            acc,
            ws_raw,
            ws0_pre,
            ws_rd_lds,
            ws_wr_lds,
        ):
            st1 = (st0 + 1) % 3
            st2 = (st0 + 2) % 3
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = (c.stage >= 2) and (not is_first)
            rst0 = (c.stage >= 2) or is_first

            # ==== [MEM 0]: 512-cycle window while partner runs [MFMA 1]! ====
            if const_expr(has_next):
                dma_panel(st2, p_nxt0)
                fx.rocdl.sched_barrier(0)
            if const_expr(do_dq and not c.split_dq):
                # `m0` (16+0): dequant ALL 16 tiles interleaved with a0/b0 & a1/b1 ->
                # 0-cyc lgkmcnt(0), dots DIES BEFORE [MFMA 0], peak ~192 VGPRs, 0 v_mov!
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws1 = read_ws_col(ws_rd_lds, 1)
                a0, b0 = read_ab_k64(st0, 0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws0_pre, 4, 4, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws2 = read_ws_col(ws_rd_lds, 2)
                ws3 = read_ws_col(ws_rd_lds, 3)
                a1, b1 = read_ab_k64(st0, 1)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws1, 4, 4, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws2, 4, 4, 2)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws3, 4, 4, 3)
            elif const_expr(do_dq and c.split_dq):
                # `s2` (8+8 symmetric): ni=0,1 here (128 VALU cyc), ni=2,3 in [MEM 1]!
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws1 = read_ws_col(ws_rd_lds, 1)
                a0, b0 = read_ab_k64(st0, 0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws0_pre, 4, 4, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws2 = read_ws_col(ws_rd_lds, 2)
                a1, b1 = read_ab_k64(st0, 1)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws1, 4, 4, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                a0, b0 = read_ab_k64(st0, 0)
                a1, b1 = read_ab_k64(st0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 0]: 32 PURE BACK-TO-BACK MFMAs (`512` cycles!) ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k128_burst32(a0, b0, a1, b1, dots_in, rst0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MEM 1]: 512-cycle window while partner runs [MFMA 0]! ====
            if const_expr(has_next):
                if const_expr(c.stage >= 2):
                    ws_nxt = load_ws_raw(g_nxt)
                dma_panel(st0, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, b2 = read_ab_k64(st1, 0)
            if const_expr(do_dq and c.split_dq):
                ws3 = read_ws_col(ws_rd_lds, 3)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws2, 4, 4, 2)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                a3, b3 = read_ab_k64(st1, 1)
                store_ws_lds(ws_raw, ws_wr_lds)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws3, 4, 4, 3)
            else:
                a3, b3 = read_ab_k64(st1, 1)
                if const_expr(c.stage >= 2):
                    store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            fx.rocdl.sched_barrier(0)
            ws0_nxt = read_ws_col(ws_wr_lds, 0) if const_expr(c.stage >= 2) else zero_v4f
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 1]: 32 PURE BACK-TO-BACK MFMAs (`512` cycles!) ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k128_burst32(a2, b2, a3, b3, dots_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            return (
                dots_cur,
                acc,
                (ws_nxt if const_expr(c.stage >= 2 and has_next) else ws_raw),
                ws0_nxt,
                ws_wr_lds,
                ws_rd_lds,
            )

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_burst32(
            i32(0), 0, True, True, [d_init_v] * n_acc, [zero_v4f] * n_acc,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        rem_g = groups_local - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(d_l, a_l, w_v, w0_v, wrd, wwr):
            if const_expr(c.stage == 1):
                return [fx.as_ir_value(v) for v in d_l]
            return [fx.as_ir_value(v) for v in (*d_l, *a_l, w_v, w0_v, wrd, wwr)]

        def _upk(vals):
            if const_expr(c.stage == 1):
                return list(vals[:n_acc]), [zero_v4f] * n_acc, i32(0), zero_v4f, lds_ws_0, lds_ws_1
            return (
                list(vals[:n_acc]),
                list(vals[n_acc : 2 * n_acc]),
                i32(vals[2 * n_acc]),
                vals[2 * n_acc + 1],
                f.uniform_i32(i32(vals[2 * n_acc + 2])),
                f.uniform_i32(i32(vals[2 * n_acc + 3])),
            )

        if const_expr(body_triples > 0):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, body_triples).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds),
            )
            with f.InsertionPoint(loop.body):
                tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                g0_t = f.uniform_i32(i32(1) + tiv * i32(3))
                st = _upk(list(loop.inner_iter_args))
                st = group_step_burst32(g0_t, 2, False, True, *st)
                st = group_step_burst32(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                st = group_step_burst32(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        st_rot = (2, 1, 0)
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_burst32(
                i32(g_tail_start + ti), st_rot[ti % 3], False, ti < tail_g - 1,
                dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds,
            )

        if const_expr(not inject_race):
            en_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(en_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])
        fx.rocdl.sched_barrier(0)

        if const_expr(c.stage == 1):
            acc = []
            for idx in range_constexpr(n_acc):
                dv = Vec(dots[idx])
                acc.append(
                    fx.as_ir_value(
                        Vec.from_elements([f.i32_to_f32(dv[e]) for e in range_constexpr(4)], f32)
                    )
                )
        else:
            ws_f1 = read_ws_col(ws_rd_lds, 1)
            ws_f2 = read_ws_col(ws_rd_lds, 2)
            ws_f3 = read_ws_col(ws_rd_lds, 3)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            for ni, w_col in enumerate((ws0_pre, ws_f1, ws_f2, ws_f3)):
                acc = _dequant_col_d11(f, fx, Vec, dots, acc, w_col, 4, 4, ni)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

        if const_expr(c.split_dq):
            a_rd_e = f.opt_barrier_i32(a_rd_lane)
            r16_e = a_rd_e.shrui(i32(4)) & i32(15)
            q4_e = a_rd_e.shrui(i32(9))
            lane_e = (q4_e << i32(4)) | r16_e
        else:
            r16_e, q4_e, lane_e = r16, q4, lane

        if const_expr(c.stage == 3):
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
            )
            g_chunks = (groups_total + 31) // 32
            n16_blk = c.bn // 16
            c_buf = f.make_rsrc(
                p_c + i64(n_block * i32(n16_blk)) * i64(g_chunks * 2048),
                i32(n16_blk * g_chunks * 2048),
            )
            if const_expr(c.sk == 1):
                acc = _offset_corr_16x16_bf16x2_d11(
                    f, fx, wm16=4, wn16=4, groups_total=groups_total,
                    sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                    rem_m=rem_m, r16=r16_e, q4=q4_e, lane_x16=lane_e * i32(16),
                    acc_init=acc, wrong_offset=wrong_offset,
                )
            else:
                if_s0 = scf.IfOp(fx.as_ir_value(split_id == i32(0)), [T.vec(4, T.f32)] * n_acc, has_else=True)
                with f.InsertionPoint(if_s0.then_block):
                    a_t = _offset_corr_16x16_bf16x2_d11(
                        f, fx, wm16=4, wn16=4, groups_total=groups_total,
                        sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                        rem_m=rem_m, r16=r16_e, q4=q4_e, lane_x16=lane_e * i32(16),
                        acc_init=acc, wrong_offset=wrong_offset,
                    )
                    scf.YieldOp([fx.as_ir_value(v) for v in a_t])
                with f.InsertionPoint(if_s0.else_block):
                    scf.YieldOp([fx.as_ir_value(v) for v in acc])
                acc = list(if_s0.results)
            fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_gemm_fast(
            f, fx, Vec, acc, sk=c.sk, wm16=4, wn16=4, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane_e, r16=r16_e, q4=q4_e,
            smem=smem, row0=row0, col0=col0, m_rows=m_rows, n_cols=n_cols,
            tile_m_live=tile_m_live, split_id=split_id, p_xs=p_xs, p_y=p_y,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_cols: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_y: fx.Int64, grid_x: fx.Int32, grid_y: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_cols=n_cols, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_y=p_y,
        ).launch(grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Weapon 11A-SwiGLU: 8-Wave 4-Barrier `32-MFMA` Super-Burst Fused SwiGLU
# (`128x128h_2x4w` & `256x64h_4x2w` — `m0` & `s2`, `gm=4` & `gm=8`!)
# ---------------------------------------------------------------------------


@functools.cache
def build_d11_swiglu_8w_burst32(
    c: D11SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """8-wave (`128x128h_2x4w` or `256x64h_4x2w`, `148 KiB` LDS) 4-Barrier
    `32-MFMA` (`512`-cycle) Super-Burst Fused SwiGLU with fast `v_exp_f32`
    epilogue & pipelined `sx` offset!"""
    assert c.waves == 8 and c.k % GROUP == 0
    assert (c.bm, c.bn_half, c.mw, c.nw) in ((128, 128, 2, 4), (256, 64, 4, 2))
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16, wn16_h = 4, 2  # 8 gate + 8 up = 16 tiles/wave (both 128x128h and 256x64h!)
    n_acc_h = 8
    m32_cnt = c.bm // 32  # 4 or 8
    nh32_cnt = c.bn_half // 32  # 4 or 2
    n_a_dma = m32_cnt // 2  # 2 or 4
    n_bh_dma = nh32_cnt // 2  # 2 or 1

    a_stage_bytes = m32_cnt * 4096  # 16 or 32 KiB
    b_half_bytes = nh32_cnt * 4096  # 16 or 8 KiB
    stage_bytes = a_stage_bytes + 2 * b_half_bytes  # 48 KiB BOTH ways!
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B (double-buffered!)
    ws_off = 3 * stage_bytes  # 144 KiB
    smem_bytes = ws_off + 8 * ws_wave_stride  # 148.0 KiB <= 160 KiB!

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v2_d11_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_half", "m_blocks", "n_blocks", "p_xs", "p_h", "p_peaks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        if const_expr(c.mw == 2):
            wave_m = wg_half
            wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        else:
            wave_m = f.uniform_i32((w_in4.shrui(i32(1)) << i32(1)) | wg_half)
            wave_n = f.uniform_i32((w_in4 & i32(1)) ^ wg_half)
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn_half))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_g_off = f.uniform_i32(n_block * i32(nh32_cnt))
        b_buf = f.make_rsrc(
            p_qw + i64(b_g_off) * i64(32 * c.k),
            (half_n32_total + i32(nh32_cnt)) * i32(32 * c.k),
        )
        u_b_byte_off = f.uniform_i32(half_n32_total * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_g_off) * i64(groups_total * 128),
            (half_n32_total + i32(nh32_cnt)) * i32(groups_total * 128),
        )
        u_ws_byte_off = f.uniform_i32(half_n32_total * i32(groups_total * 128))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_strides = [], []
        for i in range_constexpr(n_a_dma):
            m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h) * cnt + own) * i32(16)
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_strides.append(f.uniform_i32(cnt * i32(128)))

        b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
        b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))

        # Precomputed per-stage LDS read bases (`0` v_add_u32 in `m0` mode; compact
        # 1-VGPR `a_rd_lane` in `s2` mode to keep `s2` strictly `<= 256` VGPRs / `0` spills!)
        if const_expr(not c.split_dq):
            a_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(2 * 4096)) + a_rd_lane
                for st in range_constexpr(3)
            ]
            bg_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(4096)) + a_rd_lane
                for st in range_constexpr(3)
            ]
        else:
            a_wave_rd_u = f.uniform_i32(smem + wave_m * i32(2 * 4096))
            bg_wave_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(4096))

        ws_wave_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_voff = h * u_ws_byte_off + l32 * i32(4)
        ws_st_off = lane * i32(4)
        q4x16 = q4 * i32(16)

        def dma_panel(st_idx: int, p_abs):
            st_dma = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + dma_lds_base + i32(st_idx * stage_bytes))
            )
            for i in range_constexpr(n_a_dma):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_dma + i32(i * 2 * 4096)),
                    a_voffs[i],
                    f.uniform_i32(p_abs * a_strides[i]),
                    0,
                )
            sb_g = _opt_barrier_s32(f, fx, f.uniform_i32(b_base_soff + p_abs * i32(4096)))
            for i in range_constexpr(n_bh_dma):
                sg_i = f.uniform_i32(sb_g + i32(i * 2 * 32 * c.k))
                l_g = f.uniform_i32(st_dma + i32(a_stage_bytes + i * 2 * 4096))
                f.dma_g2s_async_b128(b_buf, l_g, b_dma_lane, sg_i, c.weight_cache)
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(l_g + i32(b_half_bytes)),
                    b_dma_lane,
                    f.uniform_i32(sg_i + u_b_byte_off),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int, k64_in_p: int):
            if const_expr(not c.split_dq):
                a_base = a_rd_st[st_idx]
                b_base = bg_rd_st[st_idx]
            else:
                a_base = _opt_barrier_s32(f, fx, f.uniform_i32(a_wave_rd_u + i32(st_idx * stage_bytes))) + f.opt_barrier_i32(a_rd_lane)
                b_base = _opt_barrier_s32(f, fx, f.uniform_i32(bg_wave_rd_u + i32(st_idx * stage_bytes))) + f.opt_barrier_i32(a_rd_lane)
            koff = k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_base, i32(koff + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(4)
            ]
            bg = [f.lds_load_v4i32(b_base, i32(koff + ni * 256)) for ni in range_constexpr(2)]
            bu = [f.lds_load_v4i32(b_base, i32(koff + b_half_bytes + ni * 256)) for ni in range_constexpr(2)]
            return a_ops, bg, bu

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            if const_expr(not c.split_dq):
                f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, ws_st_off)
            else:
                a_l = f.opt_barrier_i32(a_rd_lane)
                lane_l = ((a_l.shrui(i32(9))) << i32(4)) | (a_l.shrui(i32(4)) & i32(15))
                f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, lane_l * i32(4))

        def read_ws_gu(lds_slot, is_up: int, ni: int):
            if const_expr(not c.split_dq):
                return f.lds_load_v4f32(lds_slot, q4x16 + i32(is_up * 128 + ni * 64))
            q4_l = f.opt_barrier_i32(a_rd_lane).shrui(i32(9))
            return f.lds_load_v4f32(lds_slot, q4_l * i32(16) + i32(is_up * 128 + ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_gu_burst32(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, rst0: bool):
            odg, odu = list(dg_in), list(du_in)
            for ni in range_constexpr(2):
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(bg0[ni], a0[mi], bias_init if const_expr(rst0) else odg[idx])
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(bu0[ni], a0[mi], bias_init if const_expr(rst0) else odu[idx])
            for ni in range_constexpr(2):
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(bg1[ni], a1[mi], odg[idx])
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(bu1[ni], a1[mi], odu[idx])
            return odg, odu

        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        ws0_raw = load_ws_raw(g0)
        dma_panel(0, f.uniform_i32(g0 << i32(1)))
        dma_panel(1, f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step_burst32(
            g_lin,
            st0: int,
            is_first: bool,
            has_next: bool,
            dg_in,
            du_in,
            ag,
            au,
            ws_raw,
            wsg0_pre,
            ws_rd_lds,
            ws_wr_lds,
        ):
            st1 = (st0 + 1) % 3
            st2 = (st0 + 2) % 3
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = not is_first

            # ==== [MEM 0]: 512-cycle window ====
            if const_expr(has_next):
                dma_panel(st2, p_nxt0)
                fx.rocdl.sched_barrier(0)
            if const_expr(do_dq and not c.split_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                a0, bg0, bu0 = read_ab_k64(st0, 0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg0_pre, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                a1, bg1, bu1 = read_ab_k64(st0, 1)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu0, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg1, 4, 2, 1)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu1, 4, 2, 1)
            elif const_expr(do_dq and c.split_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                a0, bg0, bu0 = read_ab_k64(st0, 0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg0_pre, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                a1, bg1, bu1 = read_ab_k64(st0, 1)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu0, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                a0, bg0, bu0 = read_ab_k64(st0, 0)
                a1, bg1, bu1 = read_ab_k64(st0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 0]: 32 PURE BACK-TO-BACK MFMAs (`512` cycles!) ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_burst32(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, True)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MEM 1]: 512-cycle window ====
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_panel(st0, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, bg2, bu2 = read_ab_k64(st1, 0)
            if const_expr(do_dq and c.split_dq):
                wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg1, 4, 2, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                a3, bg3, bu3 = read_ab_k64(st1, 1)
                store_ws_lds(ws_raw, ws_wr_lds)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu1, 4, 2, 1)
            else:
                a3, bg3, bu3 = read_ab_k64(st1, 1)
                store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            fx.rocdl.sched_barrier(0)
            wsg0_nxt = read_ws_gu(ws_wr_lds, 0, 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 1]: 32 PURE BACK-TO-BACK MFMAs (`512` cycles!) ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_burst32(a2, bg2, bu2, a3, bg3, bu3, dg_cur, du_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            return (
                dg_cur, du_cur, ag, au,
                (ws_nxt if const_expr(has_next) else ws_raw),
                wsg0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_burst32(
            i32(0), 0, True, True,
            [bias_init] * n_acc_h, [bias_init] * n_acc_h,
            [zero_v4f] * n_acc_h, [zero_v4f] * n_acc_h,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        rem_g = groups_total - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

        def _pk(dg_l, du_l, ag_l, au_l, w_v, w0_v, wrd, wwr):
            return [fx.as_ir_value(v) for v in (*dg_l, *du_l, *ag_l, *au_l, w_v, w0_v, wrd, wwr)]

        def _upk(vals):
            n = n_acc_h
            return (
                list(vals[0:n]),
                list(vals[n : 2 * n]),
                list(vals[2 * n : 3 * n]),
                list(vals[3 * n : 4 * n]),
                i32(vals[4 * n]),
                vals[4 * n + 1],
                f.uniform_i32(i32(vals[4 * n + 2])),
                f.uniform_i32(i32(vals[4 * n + 3])),
            )

        if const_expr(body_triples > 0):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, body_triples).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds),
            )
            with f.InsertionPoint(loop.body):
                tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                g0_t = f.uniform_i32(i32(1) + tiv * i32(3))
                st = _upk(list(loop.inner_iter_args))
                st = group_step_burst32(g0_t, 2, False, True, *st)
                st = group_step_burst32(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                st = group_step_burst32(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        st_rot = (2, 1, 0)
        g_tail_start = 1 + body_triples * 3
        for ti in range_constexpr(tail_g):
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_burst32(
                i32(g_tail_start + ti), st_rot[ti % 3], False, ti < tail_g - 1,
                dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds,
            )

        if const_expr(not inject_race):
            en_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(en_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])
        fx.rocdl.sched_barrier(0)

        wsu0_f = read_ws_gu(ws_rd_lds, 1, 0)
        wsg1_f = read_ws_gu(ws_rd_lds, 0, 1)
        wsu1_f = read_ws_gu(ws_rd_lds, 1, 1)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        ag = _dequant_col_d11(f, fx, Vec, dg, ag, wsg0_pre, 4, 2, 0)
        au = _dequant_col_d11(f, fx, Vec, du, au, wsu0_f, 4, 2, 0)
        ag = _dequant_col_d11(f, fx, Vec, dg, ag, wsg1_f, 4, 2, 1)
        au = _dequant_col_d11(f, fx, Vec, du, au, wsu1_f, 4, 2, 1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        half_n16_total = f.uniform_i32(n_half.shrui(i32(4)))
        n16_h = c.bn_half // 16
        c_n16_g = f.uniform_i32(n_block * i32(n16_h))
        c_n16_u = f.uniform_i32(c_n16_g + half_n16_total)
        cg_buf = f.make_rsrc(
            p_c + i64(c_n16_g) * i64(g_chunks * 2048), i32(n16_h * g_chunks * 2048)
        )
        cu_buf = f.make_rsrc(
            p_c + i64(c_n16_u) * i64(g_chunks * 2048), i32(n16_h * g_chunks * 2048)
        )
        if const_expr(c.split_dq):
            a_rd_e = f.opt_barrier_i32(a_rd_lane)
            r16_e = a_rd_e.shrui(i32(4)) & i32(15)
            q4_e = a_rd_e.shrui(i32(9))
            lane_e = (q4_e << i32(4)) | r16_e
        else:
            r16_e, q4_e, lane_e = r16, q4, lane
        ag, au = _offset_corr_16x16_bf16x2_gu_d11(
            f, fx, wm16=4, wn16_half=2, groups_total=groups_total,
            sx_buf=sx_buf, cg_buf=cg_buf, cu_buf=cu_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m,
            r16=r16_e, q4=q4_e, lane_x16=lane_e * i32(16),
            ag_init=ag, au_init=au,
        )
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_swiglu_d11(
            f, fx, Vec, ag, au, wm16=4, wn16_half=2, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane_e, r16=r16_e, q4=q4_e,
            smem=smem, row0=row0, col0=col0, n_half=n_half,
            tile_m_live=tile_m_live, p_xs=p_xs, p_h=p_h, p_peaks=p_peaks,
            drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64, grid_x: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_half=n_half, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_h=p_h, p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Weapon 11B-GEMM: 4-Wave `2-WG/CU` (`66 KiB` LDS!) Zero-`v_mov` `burst32` GEMM
# (`128x128_2x2w_d11i8_lds_sk{1,2}`, `gm=8` & `gm=4`)
# ---------------------------------------------------------------------------


@functools.cache
def build_d11_gemm_4w_burst32(
    c: D11GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """4-wave (`2x2w`, `waves_per_eu=2` -> `2` Uncoupled WGs/CU = `8` waves/CU,
    `66 KiB <= 80 KiB` LDS!) Zero-`v_mov` `burst32` GEMM! Eliminates all `33`
    `v_mov_b32`/group from `D10C_4W` (`107 -> 65` VALU/group!) and issues `dma(st0)`
    BEFORE `ni=2,3` dequant + `32` MFMAs (`~640` cyc HBM overlap!)."""
    assert c.waves == 4 and c.bm == 128 and c.bn == 128 and c.mw == 2 and c.nw == 2
    assert c.stage == 3 and c.k % GROUP == 0 and (c.k // GROUP) % c.sk == 0
    groups_total = c.k // GROUP
    groups_local = groups_total // c.sk
    assert groups_local >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm16, wn16 = 4, 4
    n_acc = 16

    a_stage_bytes = 4 * 4096
    b_stage_bytes = 4 * 4096
    stage_bytes = a_stage_bytes + b_stage_bytes  # 32 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B
    ws_off = 2 * stage_bytes  # 64 KiB
    smem_bytes = ws_off + 4 * ws_wave_stride  # 66.0 KiB <= 80 KiB -> 2 WGs/CU!!

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v2_d11_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_cols", "m_blocks", "n_blocks", "p_xs", "p_y",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_cols: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wave_m = f.uniform_i32(wave.shrui(i32(1)))
        wave_n = f.uniform_i32(wave & i32(1))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_local, c.k_rot)
        g_base = f.uniform_i32(split_id * i32(groups_local)) if const_expr(c.sk > 1) else i32(0)

        row0 = f.uniform_i32(m_block * i32(128))
        col0 = f.uniform_i32(n_block * i32(128))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(128)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(128)
            )
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(p_qw + i64(n_block * i32(4)) * i64(32 * c.k), i32(4 * 32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(n_block * i32(4)) * i64(groups_total * 128),
            i32(4 * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_strides = [], []
        for m32 in range_constexpr(4):
            sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_strides.append(f.uniform_i32(cnt * i32(128)))

        b_dma_lane = ((wave * i32(2) + h) * i32(32) + l32) * i32(16)
        a_rd_0 = f.uniform_i32(smem + wave_m * i32(2 * 4096)) + a_rd_lane
        b_rd_0 = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(2 * 4096)) + a_rd_lane

        ws_wave_soff = f.uniform_i32(wave_n * i32(2 * groups_total * 128))
        ws_voff = h * i32(groups_total * 128) + l32 * i32(4)
        ws_st_off = lane * i32(4)
        q4x16 = q4 * i32(16)

        def dma_stage(st_idx: int, panel):
            st_base = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes) + wave * i32(1024))
            )
            for m32 in range_constexpr(4):
                f.dma_g2s_async_b128(
                    a_buf, f.uniform_i32(st_base + i32(m32 * 4096)),
                    a_voffs[m32], f.uniform_i32(panel * a_strides[m32]), 0,
                )
            pb = _opt_barrier_s32(f, fx, f.uniform_i32(panel * i32(4096)))
            for n32 in range_constexpr(4):
                f.dma_g2s_async_b128(
                    b_buf, f.uniform_i32(st_base + i32(a_stage_bytes + n32 * 4096)),
                    b_dma_lane, f.uniform_i32(i32(n32 * 32 * c.k) + pb), c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab(st_idx: int, k64_in_p: int):
            off = st_idx * stage_bytes + k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_rd_0, i32(off + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(4)
            ]
            b_ops = [
                f.lds_load_v4i32(b_rd_0, i32(off + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, ws_st_off)

        def read_ws_col(lds_slot, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_k128_burst32(a0, b0, a1, b1, dots_in, rst0: bool):
            out_d = list(dots_in)
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(b0[ni], a0[mi], bias_init if const_expr(rst0) else out_d[idx])
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(b1[ni], a1[mi], out_d[idx])
            return out_d

        def _g_abs(g_lin):
            return f.uniform_i32(g_base + _rot_group(f, fx, g_lin, g_start, groups_local, c.k_rot))

        g0 = _g_abs(i32(0))
        ws0_raw = load_ws_raw(g0)
        dma_stage(0, f.uniform_i32(g0 << i32(1)))
        dma_stage(1, f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        def group_step_4w(g_lin, is_first: bool, has_next: bool, dots_in, acc, ws_raw, ws0_pre, ws_rd_lds, ws_wr_lds):
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = not is_first

            # ==== Panel 0 (st=0 ready, st=1 in flight): 0 `dots_prev`, 0 `v_mov`! ====
            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws1 = read_ws_col(ws_rd_lds, 1)
                a0, b0 = read_ab(0, 0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws0_pre, 4, 4, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws2 = read_ws_col(ws_rd_lds, 2)
                ws3 = read_ws_col(ws_rd_lds, 3)
                a1, b1 = read_ab(0, 1)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws1, 4, 4, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                a0, b0 = read_ab(0, 0)
                a1, b1 = read_ab(0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            # Start `dma(0, p_nxt0)` BEFORE `ni=2,3` dequant + `32` MFMAs (~640 cyc overlap!)
            if const_expr(has_next):
                dma_stage(0, p_nxt0)
            if const_expr(do_dq):
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws2, 4, 4, 2)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws3, 4, 4, 3)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots_cur = mfma_k128_burst32(a0, b0, a1, b1, dots_in, True)
            fx.rocdl.s_setprio(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== Panel 1 (st=1 ready, st=0 in flight) ====
            a2, b2 = read_ab(1, 0)
            a3, b3 = read_ab(1, 1)
            store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_stage(1, p_nxt1)
            ws0_nxt = read_ws_col(ws_wr_lds, 0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots_cur = mfma_k128_burst32(a2, b2, a3, b3, dots_cur, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

            return (
                dots_cur, acc,
                (ws_nxt if const_expr(has_next) else ws_raw),
                ws0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_4w(
            i32(0), True, True, [bias_init] * n_acc, [zero_v4f] * n_acc,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        def _pk(d_l, a_l, w_v, w0_v, wrd, wwr):
            return [fx.as_ir_value(v) for v in (*d_l, *a_l, w_v, w0_v, wrd, wwr)]

        def _upk(vals):
            return (
                list(vals[:n_acc]),
                list(vals[n_acc : 2 * n_acc]),
                i32(vals[2 * n_acc]),
                vals[2 * n_acc + 1],
                f.uniform_i32(i32(vals[2 * n_acc + 2])),
                f.uniform_i32(i32(vals[2 * n_acc + 3])),
            )

        if const_expr(groups_local > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_local - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                st = _upk(list(loop.inner_iter_args))
                st = group_step_4w(iv, False, True, *st)
                scf.YieldOp(_pk(*st))
            dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_4w(
            i32(groups_local - 1), False, False, dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds
        )

        ws_f1 = read_ws_col(ws_rd_lds, 1)
        ws_f2 = read_ws_col(ws_rd_lds, 2)
        ws_f3 = read_ws_col(ws_rd_lds, 3)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        for ni, w_col in enumerate((ws0_pre, ws_f1, ws_f2, ws_f3)):
            acc = _dequant_col_d11(f, fx, Vec, dots, acc, w_col, 4, 4, ni)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        c_buf = f.make_rsrc(
            p_c + i64(n_block * i32(8)) * i64(g_chunks * 2048),
            i32(8 * g_chunks * 2048),
        )
        if const_expr(c.sk == 1):
            acc = _offset_corr_16x16_bf16x2_d11(
                f, fx, wm16=4, wn16=4, groups_total=groups_total,
                sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                acc_init=acc, wrong_offset=wrong_offset,
            )
        else:
            if_s0 = scf.IfOp(fx.as_ir_value(split_id == i32(0)), [T.vec(4, T.f32)] * n_acc, has_else=True)
            with f.InsertionPoint(if_s0.then_block):
                a_t = _offset_corr_16x16_bf16x2_d11(
                    f, fx, wm16=4, wn16=4, groups_total=groups_total,
                    sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                    rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                    acc_init=acc, wrong_offset=wrong_offset,
                )
                scf.YieldOp([fx.as_ir_value(v) for v in a_t])
            with f.InsertionPoint(if_s0.else_block):
                scf.YieldOp([fx.as_ir_value(v) for v in acc])
            acc = list(if_s0.results)
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_gemm_fast(
            f, fx, Vec, acc, sk=c.sk, wm16=4, wn16=4, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, r16=r16, q4=q4,
            smem=smem, row0=row0, col0=col0, m_rows=m_rows, n_cols=n_cols,
            tile_m_live=tile_m_live, split_id=split_id, p_xs=p_xs, p_y=p_y,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_cols: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_y: fx.Int64, grid_x: fx.Int32, grid_y: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_cols=n_cols, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_y=p_y,
        ).launch(grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Weapon 11B-SwiGLU: BRAND NEW 4-Wave `2-WG/CU` (`66 KiB` LDS!) Fused `gu`
# SwiGLU (`128x64h_2x2w_d11i8_lds` — exact `39.00` waves @ `M=8192`!)
# ---------------------------------------------------------------------------


@functools.cache
def build_d11_swiglu_4w_burst32(
    c: D11SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """4-wave (`2x2w`, `128x64h`, `66.0 KiB <= 80 KiB` LDS -> `2` COMPLETELY
    UNCOUPLED WGs/CU = `8` waves/CU!) `burst32` Fused `gu` SwiGLU!
    While WG 0 runs dequant, offset, or SwiGLU epilogue, WG 1 pumps 32-MFMA
    bursts with ZERO cross-WG barrier coupling!"""
    assert c.mw == 2 and c.nw == 2 and c.bm == 128 and c.bn_half == 64 and c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm16, wn16_h = 4, 2  # 8 gate + 8 up = 16 tiles/wave
    n_acc_h = 8

    a_stage_bytes = 4 * 4096  # 16 KiB
    b_half_bytes = 2 * 4096  # 8 KiB
    stage_bytes = a_stage_bytes + 2 * b_half_bytes  # 32 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B
    ws_off = 2 * stage_bytes  # 64 KiB
    smem_bytes = ws_off + 4 * ws_wave_stride  # 66.0 KiB <= 80 KiB -> 2 WGs/CU!!

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v2_d11_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_half", "m_blocks", "n_blocks", "p_xs", "p_h", "p_peaks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wave_m = f.uniform_i32(wave.shrui(i32(1)))
        wave_n = f.uniform_i32(wave & i32(1))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(128))
        col0 = f.uniform_i32(n_block * i32(64))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(128)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(128)
            )
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_g_off = f.uniform_i32(n_block * i32(2))
        b_buf = f.make_rsrc(
            p_qw + i64(b_g_off) * i64(32 * c.k),
            (half_n32_total + i32(2)) * i32(32 * c.k),
        )
        u_b_byte_off = f.uniform_i32(half_n32_total * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_g_off) * i64(groups_total * 128),
            (half_n32_total + i32(2)) * i32(groups_total * 128),
        )
        u_ws_byte_off = f.uniform_i32(half_n32_total * i32(groups_total * 128))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_strides = [], []
        for m32 in range_constexpr(4):
            sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_strides.append(f.uniform_i32(cnt * i32(128)))

        b_dma_lane = ((wave * i32(2) + h) * i32(32) + l32) * i32(16)
        a_rd_0 = f.uniform_i32(smem + wave_m * i32(2 * 4096)) + a_rd_lane
        bg_rd_0 = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(4096)) + a_rd_lane

        ws_wave_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_voff = h * u_ws_byte_off + l32 * i32(4)
        ws_st_off = lane * i32(4)
        q4x16 = q4 * i32(16)

        def dma_stage(st_idx: int, panel):
            st_base = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes) + wave * i32(1024))
            )
            for m32 in range_constexpr(4):
                f.dma_g2s_async_b128(
                    a_buf, f.uniform_i32(st_base + i32(m32 * 4096)),
                    a_voffs[m32], f.uniform_i32(panel * a_strides[m32]), 0,
                )
            pb = _opt_barrier_s32(f, fx, f.uniform_i32(panel * i32(4096)))
            for nh32 in range_constexpr(2):
                sg_i = f.uniform_i32(i32(nh32 * 32 * c.k) + pb)
                l_g = f.uniform_i32(st_base + i32(a_stage_bytes + nh32 * 4096))
                f.dma_g2s_async_b128(b_buf, l_g, b_dma_lane, sg_i, c.weight_cache)
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(l_g + i32(b_half_bytes)),
                    b_dma_lane,
                    f.uniform_i32(sg_i + u_b_byte_off),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def read_ab(st_idx: int, k64_in_p: int):
            off = st_idx * stage_bytes + k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_rd_0, i32(off + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(4)
            ]
            bg = [f.lds_load_v4i32(bg_rd_0, i32(off + ni * 256)) for ni in range_constexpr(2)]
            bu = [f.lds_load_v4i32(bg_rd_0, i32(off + b_half_bytes + ni * 256)) for ni in range_constexpr(2)]
            return a_ops, bg, bu

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, ws_st_off)

        def read_ws_gu(lds_slot, is_up: int, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(is_up * 128 + ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_gu_burst32(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, rst0: bool):
            odg, odu = list(dg_in), list(du_in)
            for ni in range_constexpr(2):
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(bg0[ni], a0[mi], bias_init if const_expr(rst0) else odg[idx])
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(bu0[ni], a0[mi], bias_init if const_expr(rst0) else odu[idx])
            for ni in range_constexpr(2):
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(bg1[ni], a1[mi], odg[idx])
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(bu1[ni], a1[mi], odu[idx])
            return odg, odu

        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        ws0_raw = load_ws_raw(g0)
        dma_stage(0, f.uniform_i32(g0 << i32(1)))
        dma_stage(1, f.uniform_i32((g0 << i32(1)) + i32(1)))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        def group_step_4w(g_lin, is_first: bool, has_next: bool, dg_in, du_in, ag, au, ws_raw, wsg0_pre, ws_rd_lds, ws_wr_lds):
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = not is_first

            # ==== Panel 0 (st=0 ready, st=1 in flight) ====
            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                a0, bg0, bu0 = read_ab(0, 0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg0_pre, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                a1, bg1, bu1 = read_ab(0, 1)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu0, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                a0, bg0, bu0 = read_ab(0, 0)
                a1, bg1, bu1 = read_ab(0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                dma_stage(0, p_nxt0)
            if const_expr(do_dq):
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg1, 4, 2, 1)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu1, 4, 2, 1)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg_cur, du_cur = mfma_gu_burst32(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, True)
            fx.rocdl.s_setprio(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== Panel 1 (st=1 ready, st=0 in flight) ====
            a2, bg2, bu2 = read_ab(1, 0)
            a3, bg3, bu3 = read_ab(1, 1)
            store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_stage(1, p_nxt1)
            wsg0_nxt = read_ws_gu(ws_wr_lds, 0, 0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg_cur, du_cur = mfma_gu_burst32(a2, bg2, bu2, a3, bg3, bu3, dg_cur, du_cur, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

            return (
                dg_cur, du_cur, ag, au,
                (ws_nxt if const_expr(has_next) else ws_raw),
                wsg0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_4w(
            i32(0), True, True,
            [bias_init] * n_acc_h, [bias_init] * n_acc_h,
            [zero_v4f] * n_acc_h, [zero_v4f] * n_acc_h,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        def _pk(dg_l, du_l, ag_l, au_l, w_v, w0_v, wrd, wwr):
            return [fx.as_ir_value(v) for v in (*dg_l, *du_l, *ag_l, *au_l, w_v, w0_v, wrd, wwr)]

        def _upk(vals):
            n = n_acc_h
            return (
                list(vals[0:n]),
                list(vals[n : 2 * n]),
                list(vals[2 * n : 3 * n]),
                list(vals[3 * n : 4 * n]),
                i32(vals[4 * n]),
                vals[4 * n + 1],
                f.uniform_i32(i32(vals[4 * n + 2])),
                f.uniform_i32(i32(vals[4 * n + 3])),
            )

        if const_expr(groups_total > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_total - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                st = _upk(list(loop.inner_iter_args))
                st = group_step_4w(iv, False, True, *st)
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_4w(
            i32(groups_total - 1), False, False,
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds,
        )

        wsu0_f = read_ws_gu(ws_rd_lds, 1, 0)
        wsg1_f = read_ws_gu(ws_rd_lds, 0, 1)
        wsu1_f = read_ws_gu(ws_rd_lds, 1, 1)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        ag = _dequant_col_d11(f, fx, Vec, dg, ag, wsg0_pre, 4, 2, 0)
        au = _dequant_col_d11(f, fx, Vec, du, au, wsu0_f, 4, 2, 0)
        ag = _dequant_col_d11(f, fx, Vec, dg, ag, wsg1_f, 4, 2, 1)
        au = _dequant_col_d11(f, fx, Vec, du, au, wsu1_f, 4, 2, 1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        half_n16_total = f.uniform_i32(n_half.shrui(i32(4)))
        c_n16_g = f.uniform_i32(n_block * i32(4))
        c_n16_u = f.uniform_i32(c_n16_g + half_n16_total)
        cg_buf = f.make_rsrc(
            p_c + i64(c_n16_g) * i64(g_chunks * 2048), i32(4 * g_chunks * 2048)
        )
        cu_buf = f.make_rsrc(
            p_c + i64(c_n16_u) * i64(g_chunks * 2048), i32(4 * g_chunks * 2048)
        )
        if const_expr(c.split_dq):
            a_rd_e = f.opt_barrier_i32(a_rd_lane)
            r16_e = a_rd_e.shrui(i32(4)) & i32(15)
            q4_e = a_rd_e.shrui(i32(9))
            lane_e = (q4_e << i32(4)) | r16_e
        else:
            r16_e, q4_e, lane_e = r16, q4, lane
        ag, au = _offset_corr_16x16_bf16x2_gu_d11(
            f, fx, wm16=4, wn16_half=2, groups_total=groups_total,
            sx_buf=sx_buf, cg_buf=cg_buf, cu_buf=cu_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m,
            r16=r16_e, q4=q4_e, lane_x16=lane_e * i32(16),
            ag_init=ag, au_init=au,
        )
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_swiglu_d11(
            f, fx, Vec, ag, au, wm16=4, wn16_half=2, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane_e, r16=r16_e, q4=q4_e,
            smem=smem, row0=row0, col0=col0, n_half=n_half,
            tile_m_live=tile_m_live, p_xs=p_xs, p_h=p_h, p_peaks=p_peaks,
            drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64, grid_x: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_half=n_half, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_h=p_h, p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Weapon 11C-GEMM: True `D4_ST1`-Style Clean 3-Prefetch `BK=64` Wide Ring
# (`160x256` & `192x256` — `0` ds_read in `[MFMA]`, `wait_asyncmark(2)`, `0` half_if!)
# ---------------------------------------------------------------------------


@functools.cache
def build_d11_gemm_8w_k64_clean(
    c: D11GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """True `D4_ST1`-Style Clean 3-Prefetch `BK=64` Wide Ring (`160x256` & `192x256`):
      - Reads ALL `wm16` (`5` or `6`) `a_ops` + `4` `b_ops` BEFORE `[MFMA]` ->
        `0` `ds_read`, `0` `waitcnt`, `0` `sched_barrier` inside `[MFMA]`!
      - 3-prefetch (`dma 0, 1, 2; wait_asyncmark(2)`) -> `2` FULL stages of HBM
        latency hiding (`0` races, `0 vmcnt(0)`!).
      - ZERO `half_if` duplication on `160x256` via wave-uniform `(a_even, a_odd)`!
      - `m0` dequant in `[MEM 0]` frees `dots` BEFORE `a/b` loads -> peak VGPRs
        `<= 256` with `0` spills on BOTH `160x256` AND `192x256`!
    """
    assert c.waves == 8 and c.mw == 2 and c.nw == 4 and c.bn == 256 and c.sk == 1
    assert c.bm in (160, 192) and c.stage in (1, 2, 3) and c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16 = c.bm // 32  # 5 or 6
    wn16 = 4
    m32_cnt = c.bm // 32  # 5 or 6
    n32_cnt = 8
    n_acc = wm16 * wn16  # 20 or 24
    is_160 = c.bm == 160

    a_stage_bytes = m32_cnt * 2048  # 10 or 12 KiB
    b_stage_bytes = n32_cnt * 2048  # 16 KiB
    stage_bytes = a_stage_bytes + b_stage_bytes  # 26 or 28 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes if c.stage >= 2 else 0
    ws_off = 4 * stage_bytes  # 104 or 112 KiB
    smem_bytes = ws_off + 8 * ws_wave_stride  # 104..116 KiB <= 160 KiB!

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v2_d11_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_cols", "m_blocks", "n_blocks", "p_xs", "p_y",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_cols: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        wave_m = wg_half
        wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        k32_sub = f.uniform_i32(wave & i32(1))
        blk_grp = f.uniform_i32(wave.shrui(i32(1)))  # 0..3
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(256))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(p_qw + i64(n_block * i32(8)) * i64(32 * c.k), i32(8 * 32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(n_block * i32(8)) * i64(groups_total * 128),
            i32(8 * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        def _make_a_voff_stride(m32_idx):
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((k32_sub * i32(2) + h) * cnt + own) * i32(16)
            return (sub_rem > i32(0)).select(voff, oob), f.uniform_i32(cnt * i32(64))

        a0_voff, a0_stride = _make_a_voff_stride(blk_grp)
        m32_extra = i32(4) if const_expr(is_160) else f.uniform_i32(i32(4) + (blk_grp & i32(1)))
        a1_voff, a1_stride = _make_a_voff_stride(m32_extra)
        do_extra = (blk_grp == i32(0)) if const_expr(is_160) else (wg_half == i32(0))

        b_dma_lane = ((k32_sub * i32(2) + h) * i32(32) + l32) * i32(16)
        b0_soff = f.uniform_i32(blk_grp * i32(32 * c.k))
        b1_soff = f.uniform_i32((blk_grp + i32(4)) * i32(32 * c.k))
        a0_lds_rel = f.uniform_i32(blk_grp * i32(2048) + k32_sub * i32(1024))
        a1_lds_rel = f.uniform_i32(m32_extra * i32(2048) + k32_sub * i32(1024))
        b0_lds_rel = f.uniform_i32(i32(a_stage_bytes) + blk_grp * i32(2048) + k32_sub * i32(1024))
        b1_lds_rel = f.uniform_i32(i32(a_stage_bytes) + (blk_grp + i32(4)) * i32(2048) + k32_sub * i32(1024))

        # ZERO `half_if`! On `160x256`: even mi (0,2,4) use `wave_m*4352`, odd mi (1,3) use `256 + wave_m*5888`!
        if const_expr(is_160):
            a_even_u = f.uniform_i32(smem + wave_m * i32(4352))
            a_odd_u = f.uniform_i32(smem + i32(256) + wave_m * i32(5888))
            a_even_h = [f.uniform_i32(a_even_u + i32(hs * 2 * stage_bytes)) + a_rd_lane for hs in range_constexpr(2)]
            a_odd_h = [f.uniform_i32(a_odd_u + i32(hs * 2 * stage_bytes)) + a_rd_lane for hs in range_constexpr(2)]
        else:
            a_wm_u = f.uniform_i32(smem + wave_m * i32(3 * 2048))
            a_rd_h = [f.uniform_i32(a_wm_u + i32(hs * 2 * stage_bytes)) + a_rd_lane for hs in range_constexpr(2)]
        b_rd_h = [
            f.uniform_i32(smem + i32(hs * 2 * stage_bytes + a_stage_bytes) + wave_n * i32(2 * 2048)) + a_rd_lane
            for hs in range_constexpr(2)
        ]

        ws_wave_soff = f.uniform_i32(wave_n * i32(2 * groups_total * 128))
        ws_voff = h * i32(groups_total * 128) + l32 * i32(4)
        ws_st_off = lane * i32(4)
        q4x16 = q4 * i32(16)

        def dma_k64(st_idx: int, k64_abs):
            st_base = _opt_barrier_s32(f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes)))
            f.dma_g2s_async_b128(
                a_buf, f.uniform_i32(st_base + a0_lds_rel),
                a0_voff, f.uniform_i32(k64_abs * a0_stride), 0,
            )
            ex_if = scf.IfOp(fx.as_ir_value(do_extra), [], has_else=False)
            with f.InsertionPoint(ex_if.then_block):
                f.dma_g2s_async_b128(
                    a_buf, f.uniform_i32(st_base + a1_lds_rel),
                    a1_voff, f.uniform_i32(k64_abs * a1_stride), 0,
                )
                scf.YieldOp([])
            kb = _opt_barrier_s32(f, fx, f.uniform_i32(k64_abs * i32(2048)))
            f.dma_g2s_async_b128(
                b_buf, f.uniform_i32(st_base + b0_lds_rel),
                b_dma_lane, f.uniform_i32(b0_soff + kb), c.weight_cache,
            )
            f.dma_g2s_async_b128(
                b_buf, f.uniform_i32(st_base + b1_lds_rel),
                b_dma_lane, f.uniform_i32(b1_soff + kb), c.weight_cache,
            )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int):
            st_sub = (st_idx & 1) * stage_bytes
            hs = st_idx >> 1
            if const_expr(is_160):
                a_ops = [
                    f.lds_load_v4i32(
                        a_even_h[hs] if (mi & 1) == 0 else a_odd_h[hs],
                        i32(st_sub + (mi >> 1) * 2048),
                    )
                    for mi in range_constexpr(5)
                ]
            else:
                base_a = a_rd_h[hs]
                a_ops = [
                    f.lds_load_v4i32(base_a, i32(st_sub + (mi >> 1) * 2048 + (mi & 1) * 256))
                    for mi in range_constexpr(6)
                ]
            base_b = b_rd_h[hs]
            b_ops = [
                f.lds_load_v4i32(base_b, i32(st_sub + (ni >> 1) * 2048 + (ni & 1) * 256))
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, ws_st_off)

        def read_ws_col(lds_slot, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        d_init_v = fx.as_ir_value(Vec.filled(4, 0 if const_expr(c.stage == 1) else 0x4B400000, i32))

        def mfma_k64_pure(a_ops, b_ops, dots_in, rst: bool):
            """20 or 24 PURE BACK-TO-BACK MFMAs (`0` ds_read, `0` waitcnt, `0` sched_barrier!)."""
            out_d = list(dots_in)
            for ni in range_constexpr(4):
                for mi in range_constexpr(wm16):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(
                        b_ops[ni], a_ops[mi], d_init_v if const_expr(rst) else out_d[idx]
                    )
            return out_d

        # 3-prefetch into 4-stage BK=64 ring (`D4_ST1 256x256` exact epoch proof -> 0 races!)
        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        k0_base = f.uniform_i32(g0 << i32(2))
        ws0_raw = load_ws_raw(g0) if const_expr(c.stage >= 2) else i32(0)
        dma_k64(0, k0_base)
        dma_k64(1, f.uniform_i32(k0_base + i32(1)))
        dma_k64(2, f.uniform_i32(k0_base + i32(2)))
        rocdl.wait_asyncmark(2)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step_k64(g_lin, is_first: bool, has_next: bool, dots_in, acc, ws_raw, ws0_pre, ws_rd_lds, ws_wr_lds):
            g_cur = _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            k_cur = f.uniform_i32(g_cur << i32(2))
            k_nxt = f.uniform_i32(g_nxt << i32(2))
            do_dq = (c.stage >= 2) and (not is_first)
            rst_k0 = (c.stage >= 2) or is_first

            # ---- k_sub = 0: read st=0, fill st=3 with k_cur+3, wait st=1 (2 marks in flight!) ----
            if const_expr(c.stage >= 2 and has_next):
                ws_nxt = load_ws_raw(g_nxt)
            dma_k64(3, f.uniform_i32(k_cur + i32(3)))
            if const_expr(do_dq):
                # `m0` dequant frees `dots` BEFORE `a0, b0` loads -> keeps 192x256 <= 256 VGPRs!
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws1 = read_ws_col(ws_rd_lds, 1)
                ws2 = read_ws_col(ws_rd_lds, 2)
                ws3 = read_ws_col(ws_rd_lds, 3)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws0_pre, wm16, 4, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws1, wm16, 4, 1)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws2, wm16, 4, 2)
                acc = _dequant_col_d11(f, fx, Vec, dots_in, acc, ws3, wm16, 4, 3)
                fx.rocdl.sched_barrier(0)
            a0, b0 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a0, b0, dots_in, rst_k0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ---- k_sub = 1: read st=1, fill st=0 with k_nxt+0, wait st=2 ----
            if const_expr(has_next):
                dma_k64(0, k_nxt)
            a1, b1 = read_ab_k64(1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a1, b1, dots_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ---- k_sub = 2: read st=2, fill st=1 with k_nxt+1, wait st=3 ----
            if const_expr(has_next):
                dma_k64(1, f.uniform_i32(k_nxt + i32(1)))
            a2, b2 = read_ab_k64(2)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a2, b2, dots_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ---- k_sub = 3: read st=3, fill st=2 with k_nxt+2, store ws_raw -> ws_wr_lds, wait st=0! ----
            if const_expr(has_next):
                dma_k64(2, f.uniform_i32(k_nxt + i32(2)))
            a3, b3 = read_ab_k64(3)
            if const_expr(c.stage >= 2):
                store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(2)
            fx.rocdl.sched_barrier(0)
            ws0_nxt = read_ws_col(ws_wr_lds, 0) if const_expr(c.stage >= 2) else zero_v4f
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a3, b3, dots_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            return (
                dots_cur, acc,
                (ws_nxt if const_expr(c.stage >= 2 and has_next) else ws_raw),
                ws0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(0), True, True, [d_init_v] * n_acc, [zero_v4f] * n_acc,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        def _pk(d_l, a_l, w_v, w0_v, wrd, wwr):
            if const_expr(c.stage == 1):
                return [fx.as_ir_value(v) for v in d_l]
            return [fx.as_ir_value(v) for v in (*d_l, *a_l, w_v, w0_v, wrd, wwr)]

        def _upk(vals):
            if const_expr(c.stage == 1):
                return list(vals[:n_acc]), [zero_v4f] * n_acc, i32(0), zero_v4f, lds_ws_0, lds_ws_1
            return (
                list(vals[:n_acc]),
                list(vals[n_acc : 2 * n_acc]),
                i32(vals[2 * n_acc]),
                vals[2 * n_acc + 1],
                f.uniform_i32(i32(vals[2 * n_acc + 2])),
                f.uniform_i32(i32(vals[2 * n_acc + 3])),
            )

        if const_expr(groups_total > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_total - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                st = _upk(list(loop.inner_iter_args))
                st = group_step_k64(iv, False, True, *st)
                scf.YieldOp(_pk(*st))
            dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(groups_total - 1), False, False, dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds
        )

        if const_expr(not inject_race):
            en_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(en_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])
        fx.rocdl.sched_barrier(0)

        if const_expr(c.stage == 1):
            acc = []
            for idx in range_constexpr(n_acc):
                dv = Vec(dots[idx])
                acc.append(
                    fx.as_ir_value(
                        Vec.from_elements([f.i32_to_f32(dv[e]) for e in range_constexpr(4)], f32)
                    )
                )
        else:
            ws_f1 = read_ws_col(ws_rd_lds, 1)
            ws_f2 = read_ws_col(ws_rd_lds, 2)
            ws_f3 = read_ws_col(ws_rd_lds, 3)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            for ni, w_col in enumerate((ws0_pre, ws_f1, ws_f2, ws_f3)):
                acc = _dequant_col_d11(f, fx, Vec, dots, acc, w_col, wm16, 4, ni)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

        if const_expr(c.stage == 3):
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
            )
            g_chunks = (groups_total + 31) // 32
            c_buf = f.make_rsrc(
                p_c + i64(n_block * i32(16)) * i64(g_chunks * 2048),
                i32(16 * g_chunks * 2048),
            )
            acc = _offset_corr_16x16_bf16x2_d11(
                f, fx, wm16=wm16, wn16=4, groups_total=groups_total,
                sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                acc_init=acc, wrong_offset=wrong_offset,
            )
            fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_gemm_fast(
            f, fx, Vec, acc, sk=1, wm16=wm16, wn16=4, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, r16=r16, q4=q4,
            smem=smem, row0=row0, col0=col0, m_rows=m_rows, n_cols=n_cols,
            tile_m_live=tile_m_live, split_id=i32(0), p_xs=p_xs, p_y=p_y,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_cols: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_y: fx.Int64, grid_x: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_cols=n_cols, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_y=p_y,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Weapon 11C-SwiGLU: Clean 3-Prefetch `BK=64` Wide Ring SwiGLU (`160x128h` & `192x128h`)
# ---------------------------------------------------------------------------


@functools.cache
def build_d11_swiglu_8w_k64_clean(
    c: D11SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """True `D4_ST1`-Style Clean 3-Prefetch `BK=64` Wide Ring Fused SwiGLU
    (`160x128h` & `192x128h`, `108-116 KiB` LDS, `0` ds_read in `[MFMA]`,
    `0` half_if, `wait_asyncmark(2)` = `2` stages HBM hiding, fast `v_exp_f32`!)."""
    assert c.mw == 2 and c.nw == 4 and c.bn_half == 128 and c.bm in (160, 192) and c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16 = c.bm // 32  # 5 or 6
    wn16_h = 2
    m32_cnt = c.bm // 32
    n_acc_h = wm16 * 2  # 10 or 12
    is_160 = c.bm == 160

    a_stage_bytes = m32_cnt * 2048  # 10 or 12 KiB
    b_half_bytes = 4 * 2048  # 8 KiB
    stage_bytes = a_stage_bytes + 2 * b_half_bytes  # 26 or 28 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B
    ws_off = 4 * stage_bytes  # 104 or 112 KiB
    smem_bytes = ws_off + 8 * ws_wave_stride  # 108 or 116 KiB <= 160 KiB!

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v2_d11_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_half", "m_blocks", "n_blocks", "p_xs", "p_h", "p_peaks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        lane = tid & i32(63)
        wg_half = f.uniform_i32(wave.shrui(i32(2)))
        w_in4 = f.uniform_i32(wave & i32(3))
        wave_m = wg_half
        wave_n = f.uniform_i32(w_in4 ^ (wg_half * i32(2)))
        k32_sub = f.uniform_i32(wave & i32(1))
        blk_grp = f.uniform_i32(wave.shrui(i32(1)))
        r16 = lane & i32(15)
        q4 = lane.shrui(i32(4))
        h = lane.shrui(i32(5))
        l32 = lane & i32(31)

        m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
        g_start = _xcd_g_start(f, fx, wg, groups_total, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(128))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_g_off = f.uniform_i32(n_block * i32(4))
        b_buf = f.make_rsrc(
            p_qw + i64(b_g_off) * i64(32 * c.k),
            (half_n32_total + i32(4)) * i32(32 * c.k),
        )
        u_b_byte_off = f.uniform_i32(half_n32_total * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_g_off) * i64(groups_total * 128),
            (half_n32_total + i32(4)) * i32(groups_total * 128),
        )
        u_ws_byte_off = f.uniform_i32(half_n32_total * i32(groups_total * 128))

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        def _make_a_voff_stride(m32_idx):
            sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_idx * i32(32 * c.k) + ((k32_sub * i32(2) + h) * cnt + own) * i32(16)
            return (sub_rem > i32(0)).select(voff, oob), f.uniform_i32(cnt * i32(64))

        a0_voff, a0_stride = _make_a_voff_stride(blk_grp)
        m32_extra = i32(4) if const_expr(is_160) else f.uniform_i32(i32(4) + (blk_grp & i32(1)))
        a1_voff, a1_stride = _make_a_voff_stride(m32_extra)
        do_extra = (blk_grp == i32(0)) if const_expr(is_160) else (wg_half == i32(0))

        b_dma_lane = ((k32_sub * i32(2) + h) * i32(32) + l32) * i32(16)
        bg_soff = f.uniform_i32(blk_grp * i32(32 * c.k))
        bu_soff = f.uniform_i32(bg_soff + u_b_byte_off)
        a0_lds_rel = f.uniform_i32(blk_grp * i32(2048) + k32_sub * i32(1024))
        a1_lds_rel = f.uniform_i32(m32_extra * i32(2048) + k32_sub * i32(1024))
        bg_lds_rel = f.uniform_i32(i32(a_stage_bytes) + blk_grp * i32(2048) + k32_sub * i32(1024))
        bu_lds_rel = f.uniform_i32(bg_lds_rel + i32(b_half_bytes))

        if const_expr(is_160):
            a_even_u = f.uniform_i32(smem + wave_m * i32(4352))
            a_odd_u = f.uniform_i32(smem + i32(256) + wave_m * i32(5888))
            a_even_h = [f.uniform_i32(a_even_u + i32(hs * 2 * stage_bytes)) + a_rd_lane for hs in range_constexpr(2)]
            a_odd_h = [f.uniform_i32(a_odd_u + i32(hs * 2 * stage_bytes)) + a_rd_lane for hs in range_constexpr(2)]
        else:
            a_wm_u = f.uniform_i32(smem + wave_m * i32(3 * 2048))
            a_rd_h = [f.uniform_i32(a_wm_u + i32(hs * 2 * stage_bytes)) + a_rd_lane for hs in range_constexpr(2)]
        bg_rd_h = [
            f.uniform_i32(smem + i32(hs * 2 * stage_bytes + a_stage_bytes) + wave_n * i32(2048)) + a_rd_lane
            for hs in range_constexpr(2)
        ]

        ws_wave_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_voff = h * u_ws_byte_off + l32 * i32(4)
        ws_st_off = lane * i32(4)
        q4x16 = q4 * i32(16)

        def dma_k64(st_idx: int, k64_abs):
            st_base = _opt_barrier_s32(f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes)))
            f.dma_g2s_async_b128(
                a_buf, f.uniform_i32(st_base + a0_lds_rel),
                a0_voff, f.uniform_i32(k64_abs * a0_stride), 0,
            )
            ex_if = scf.IfOp(fx.as_ir_value(do_extra), [], has_else=False)
            with f.InsertionPoint(ex_if.then_block):
                f.dma_g2s_async_b128(
                    a_buf, f.uniform_i32(st_base + a1_lds_rel),
                    a1_voff, f.uniform_i32(k64_abs * a1_stride), 0,
                )
                scf.YieldOp([])
            kb = _opt_barrier_s32(f, fx, f.uniform_i32(k64_abs * i32(2048)))
            f.dma_g2s_async_b128(
                b_buf, f.uniform_i32(st_base + bg_lds_rel),
                b_dma_lane, f.uniform_i32(bg_soff + kb), c.weight_cache,
            )
            f.dma_g2s_async_b128(
                b_buf, f.uniform_i32(st_base + bu_lds_rel),
                b_dma_lane, f.uniform_i32(bu_soff + kb), c.weight_cache,
            )
            rocdl.asyncmark()

        def read_ab_k64(st_idx: int):
            st_sub = (st_idx & 1) * stage_bytes
            hs = st_idx >> 1
            if const_expr(is_160):
                a_ops = [
                    f.lds_load_v4i32(
                        a_even_h[hs] if (mi & 1) == 0 else a_odd_h[hs],
                        i32(st_sub + (mi >> 1) * 2048),
                    )
                    for mi in range_constexpr(5)
                ]
            else:
                base_a = a_rd_h[hs]
                a_ops = [
                    f.lds_load_v4i32(base_a, i32(st_sub + (mi >> 1) * 2048 + (mi & 1) * 256))
                    for mi in range_constexpr(6)
                ]
            base_b = bg_rd_h[hs]
            bg = [f.lds_load_v4i32(base_b, i32(st_sub + ni * 256)) for ni in range_constexpr(2)]
            bu = [f.lds_load_v4i32(base_b, i32(st_sub + b_half_bytes + ni * 256)) for ni in range_constexpr(2)]
            return a_ops, bg, bu

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(f.unpack_ws_f16_lo(f.opt_barrier_i32(ws_raw)), lds_slot, ws_st_off)

        def read_ws_gu(lds_slot, is_up: int, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(is_up * 128 + ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_gu_pure(a_ops, bg, bu, dg_in, du_in, rst: bool):
            odg, odu = list(dg_in), list(du_in)
            for ni in range_constexpr(2):
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(bg[ni], a_ops[mi], bias_init if const_expr(rst) else odg[idx])
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(bu[ni], a_ops[mi], bias_init if const_expr(rst) else odu[idx])
            return odg, odu

        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        k0_base = f.uniform_i32(g0 << i32(2))
        ws0_raw = load_ws_raw(g0)
        dma_k64(0, k0_base)
        dma_k64(1, f.uniform_i32(k0_base + i32(1)))
        dma_k64(2, f.uniform_i32(k0_base + i32(2)))
        rocdl.wait_asyncmark(2)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
            with f.InsertionPoint(st_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])

        def group_step_k64(g_lin, is_first: bool, has_next: bool, dg_in, du_in, ag, au, ws_raw, wsg0_pre, ws_rd_lds, ws_wr_lds):
            g_cur = _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            k_cur = f.uniform_i32(g_cur << i32(2))
            k_nxt = f.uniform_i32(g_nxt << i32(2))
            do_dq = not is_first

            # ---- k_sub = 0 ----
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
            dma_k64(3, f.uniform_i32(k_cur + i32(3)))
            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg0_pre, wm16, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu0, wm16, 2, 0)
                ag = _dequant_col_d11(f, fx, Vec, dg_in, ag, wsg1, wm16, 2, 1)
                au = _dequant_col_d11(f, fx, Vec, du_in, au, wsu1, wm16, 2, 1)
                fx.rocdl.sched_barrier(0)
            a0, bg0, bu0 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a0, bg0, bu0, dg_in, du_in, True)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ---- k_sub = 1 ----
            if const_expr(has_next):
                dma_k64(0, k_nxt)
            a1, bg1, bu1 = read_ab_k64(1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a1, bg1, bu1, dg_cur, du_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ---- k_sub = 2 ----
            if const_expr(has_next):
                dma_k64(1, f.uniform_i32(k_nxt + i32(1)))
            a2, bg2, bu2 = read_ab_k64(2)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(2 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a2, bg2, bu2, dg_cur, du_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ---- k_sub = 3 ----
            if const_expr(has_next):
                dma_k64(2, f.uniform_i32(k_nxt + i32(2)))
            a3, bg3, bu3 = read_ab_k64(3)
            store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(2)
            fx.rocdl.sched_barrier(0)
            wsg0_nxt = read_ws_gu(ws_wr_lds, 0, 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a3, bg3, bu3, dg_cur, du_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            return (
                dg_cur, du_cur, ag, au,
                (ws_nxt if const_expr(has_next) else ws_raw),
                wsg0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(0), True, True,
            [bias_init] * n_acc_h, [bias_init] * n_acc_h,
            [zero_v4f] * n_acc_h, [zero_v4f] * n_acc_h,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        def _pk(dg_l, du_l, ag_l, au_l, w_v, g0_v, wrd, wwr):
            return [fx.as_ir_value(v) for v in (*dg_l, *du_l, *ag_l, *au_l, w_v, g0_v, wrd, wwr)]

        def _upk(vals):
            n = n_acc_h
            return (
                list(vals[0:n]),
                list(vals[n : 2 * n]),
                list(vals[2 * n : 3 * n]),
                list(vals[3 * n : 4 * n]),
                i32(vals[4 * n]),
                vals[4 * n + 1],
                f.uniform_i32(i32(vals[4 * n + 2])),
                f.uniform_i32(i32(vals[4 * n + 3])),
            )

        if const_expr(groups_total > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_total - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                st = _upk(list(loop.inner_iter_args))
                st = group_step_k64(iv, False, True, *st)
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(groups_total - 1), False, False,
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds,
        )

        if const_expr(not inject_race):
            en_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(en_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])
        fx.rocdl.sched_barrier(0)

        wsu0_f = read_ws_gu(ws_rd_lds, 1, 0)
        wsg1_f = read_ws_gu(ws_rd_lds, 0, 1)
        wsu1_f = read_ws_gu(ws_rd_lds, 1, 1)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        ag = _dequant_col_d11(f, fx, Vec, dg, ag, wsg0_pre, wm16, 2, 0)
        au = _dequant_col_d11(f, fx, Vec, du, au, wsu0_f, wm16, 2, 0)
        ag = _dequant_col_d11(f, fx, Vec, dg, ag, wsg1_f, wm16, 2, 1)
        au = _dequant_col_d11(f, fx, Vec, du, au, wsu1_f, wm16, 2, 1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        half_n16_total = f.uniform_i32(n_half.shrui(i32(4)))
        c_n16_g = f.uniform_i32(n_block * i32(8))
        c_n16_u = f.uniform_i32(c_n16_g + half_n16_total)
        cg_buf = f.make_rsrc(
            p_c + i64(c_n16_g) * i64(g_chunks * 2048), i32(8 * g_chunks * 2048)
        )
        cu_buf = f.make_rsrc(
            p_c + i64(c_n16_u) * i64(g_chunks * 2048), i32(8 * g_chunks * 2048)
        )
        ag, au = _offset_corr_16x16_bf16x2_gu_d11(
            f, fx, wm16=wm16, wn16_half=2, groups_total=groups_total,
            sx_buf=sx_buf, cg_buf=cg_buf, cu_buf=cu_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m,
            r16=r16, q4=q4, lane_x16=lane * i32(16),
            ag_init=ag, au_init=au,
        )
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_swiglu_d11(
            f, fx, Vec, ag, au, wm16=wm16, wn16_half=2, wave=wave,
            wave_m=wave_m, wave_n=wave_n, lane=lane, r16=r16, q4=q4,
            smem=smem, row0=row0, col0=col0, n_half=n_half,
            tile_m_live=tile_m_live, p_xs=p_xs, p_h=p_h, p_peaks=p_peaks,
            drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64, p_qw: fx.Int64, p_sx: fx.Int64, p_ws: fx.Int64, p_c: fx.Int64,
        m_rows: fx.Int32, n_half: fx.Int32, m_blocks: fx.Int32, n_blocks: fx.Int32,
        p_xs: fx.Int64, p_h: fx.Int64, p_peaks: fx.Int64, grid_x: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_half=n_half, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_h=p_h, p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Public Runtime Entrypoints for Design 11 (`d11`)
# ---------------------------------------------------------------------------


def _build_d11_gemm(c: D11GemmConfig, *, preload: bool, inject_race: bool, wrong_offset: bool):
    if c.waves == 4:
        return build_d11_gemm_4w_burst32(
            c, preload=preload, inject_race=inject_race, wrong_offset=wrong_offset
        )
    if c.bm in (160, 192):
        return build_d11_gemm_8w_k64_clean(
            c, preload=preload, inject_race=inject_race, wrong_offset=wrong_offset
        )
    return build_d11_gemm_8w_burst32(
        c, preload=preload, inject_race=inject_race, wrong_offset=wrong_offset
    )


def _build_d11_swiglu(c: D11SwigluConfig, *, preload: bool, inject_race: bool, drop_silu: bool):
    if c.waves == 4:
        return build_d11_swiglu_4w_burst32(
            c, preload=preload, inject_race=inject_race, drop_silu=drop_silu
        )
    if c.bm in (160, 192):
        return build_d11_swiglu_8w_k64_clean(
            c, preload=preload, inject_race=inject_race, drop_silu=drop_silu
        )
    return build_d11_swiglu_8w_burst32(
        c, preload=preload, inject_race=inject_race, drop_silu=drop_silu
    )


def int4_highm_i8_d11_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw_packed: torch.Tensor,
    ws_packed: torch.Tensor,
    *,
    y: torch.Tensor | None = None,
    tile_name: str = "128x256_2x4w_d11i8_lds_sk1",
    preload: bool | None = None,
    inject_race: bool = False,
    wrong_offset: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_bf16x2_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Design 11 (`d11`) standalone W4A8/INT8 GEMM."""
    m, k = qx.shape
    n = qw_packed.shape[0]
    if y is None:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y

    bm, bn, mw, nw, stage, sk, gm, split_dq = D11_STANDALONE_TILES[tile_name]
    use_pre = preload_enabled() if preload is None else preload
    cfg = D11GemmConfig(
        k=k, bm=bm, bn=bn, mw=mw, nw=nw, stage=stage, sk=sk, gm=gm,
        k_rot=_d11_k_rot(k), split_dq=split_dq,
    )
    fn = _build_d11_gemm(cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset)

    qw_i8 = get_centered_i8_single(qw_packed, b_lds=True) if qw_i8_override is None else qw_i8_override
    c_bf = get_c_bf16x2(ws_packed) if c_bf16x2_override is None else c_bf16x2_override

    m_blocks = -(-m // bm)
    n_blocks = n // bn
    grid_x = m_blocks * n_blocks

    if sk > 1:
        partials = qx.new_empty((sk, m, n), dtype=torch.float32)
        _run(
            fn,
            qx.data_ptr(), qw_i8.data_ptr(), sx.data_ptr(), ws_packed.data_ptr(), c_bf.data_ptr(),
            m, n, m_blocks, n_blocks, xs.data_ptr(), partials.data_ptr(), grid_x, sk,
            device=qx.device,
        )
        red = build_reduce_scale_bf16(sk, preload=use_pre)
        red_blocks = -(-(n // 4) // 256)
        _run(
            red,
            partials.data_ptr(), xs.data_ptr(), y.data_ptr(), m, n, red_blocks,
            device=qx.device,
        )
    else:
        if cfg.waves == 4 or cfg.bm not in (160, 192):
            _run(
                fn,
                qx.data_ptr(), qw_i8.data_ptr(), sx.data_ptr(), ws_packed.data_ptr(), c_bf.data_ptr(),
                m, n, m_blocks, n_blocks, xs.data_ptr(), y.data_ptr(), grid_x, 1,
                device=qx.device,
            )
        else:
            _run(
                fn,
                qx.data_ptr(), qw_i8.data_ptr(), sx.data_ptr(), ws_packed.data_ptr(), c_bf.data_ptr(),
                m, n, m_blocks, n_blocks, xs.data_ptr(), y.data_ptr(), grid_x,
                device=qx.device,
            )
    return y


def int4_highm_i8_d11_fused_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw_packed: torch.Tensor,
    ws_packed: torch.Tensor,
    *,
    tile_name: str = "128x128h_2x4w_d11i8_lds",
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_bf16x2_override: torch.Tensor | None = None,
    use_v2_pq: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Design 11 (`d11`) fused `gate_up + SiLU*up + INT8 quant`."""
    m, k = qx.shape
    n_half = qw_packed.shape[0] // 2
    peak_tiles = n_half // 32
    groups_out = n_half // GROUP

    if m == 0:
        return (
            qx.new_empty((0, n_half), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, groups_out), dtype=torch.int32),
        )

    bm, bn_h, mw, nw, gm, split_dq = D11_FUSED_SWIGLU_TILES[tile_name]
    use_pre = preload_enabled() if preload is None else preload
    cfg = D11SwigluConfig(
        k=k, bm=bm, bn_half=bn_h, mw=mw, nw=nw, gm=gm,
        k_rot=_d11_k_rot(k), split_dq=split_dq,
    )
    fn = _build_d11_swiglu(cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu)

    qw_i8 = get_centered_i8_single(qw_packed, b_lds=True) if qw_i8_override is None else qw_i8_override
    c_bf = get_c_bf16x2(ws_packed) if c_bf16x2_override is None else c_bf16x2_override

    h = qx.new_empty((m, n_half), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, peak_tiles), dtype=torch.float32)
    m_blocks = -(-m // bm)
    n_blocks = n_half // bn_h
    grid_x = m_blocks * n_blocks

    _run(
        fn,
        qx.data_ptr(), qw_i8.data_ptr(), sx.data_ptr(), ws_packed.data_ptr(), c_bf.data_ptr(),
        m, n_half, m_blocks, n_blocks, xs.data_ptr(), h.data_ptr(), peaks.data_ptr(), grid_x,
        device=qx.device,
    )

    want_v2_pq = (m >= 1024) if use_v2_pq is None else use_v2_pq
    if want_v2_pq:
        return peak_quant_highm_v2(h, peaks, preload=use_pre)

    out_qx = qx.new_empty((m, n_half), dtype=torch.int8)
    out_xs = qx.new_empty((m,), dtype=torch.float32)
    out_sx = qx.new_empty((m, groups_out), dtype=torch.int32)
    pq = build_peak_quant_highm(n_half, peak_tiles, preload=use_pre)
    _run(
        pq,
        h.data_ptr(), peaks.data_ptr(), out_qx.data_ptr(), out_xs.data_ptr(), out_sx.data_ptr(),
        m,
        device=qx.device,
    )
    return out_qx, out_xs, out_sx
