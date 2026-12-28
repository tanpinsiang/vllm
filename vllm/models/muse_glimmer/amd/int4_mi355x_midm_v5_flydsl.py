# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native-IR (`0` Inline-Asm Compute, `0` AGPRs, `0` Spills, `0` Bad `op_sel`)
CDNA4 (gfx950 / MI355X) Mid-M (`M = 224..640`) Design 5 (`MIDM_V5`) Official INT4
W4A8 GEMM & Fused SwiGLU Suite targeting `c128` (`M = 512`) & `c64` (`M = 384`).

Built directly from the `mi-g5-54` (`V4b`) and `mi-g5-53` (`512 MiB` cold-L2)
silicon profiles, attacking BOTH root causes that capped `V3` at `1.07-1.43 POPS`
and `V4b` at `1.24-1.34 POPS` on `M = 512` (`c128`):

  1. **Architecture 5A — High-Occupancy 4-Wave Uncoupled Multi-WG/CU (`49-66 KiB` LDS!)
     `burst32` / `burst16` Native-IR Family (`i8` G2S AND `u4` Zero-Sidecar VRAM):**
     - `128x128_2x2w` & `128x64h_2x2w` (`66.0 KiB <= 80 KiB` LDS -> **`2` uncoupled
       WGs/CU = `512` concurrent slots**): 4-barrier `BK=128` `32-MFMA` (`512`-cycle)
       super-bursts, `m0` dequant (`0` `dots_prev`, `0` `v_mov`), fast 1-ins `v_exp_f32`
       SwiGLU, pipelined `sx` offset, and full `sk in {1, 2, 3}` (filling `416-544`
       slots in 1 wave on `dn`/`qkv`/`o`!).
     - `128x64_2x2w`, `64x128_2x2w`, & `64x64h_2x2w` (`49-50 KiB <= 53.3 KiB` LDS,
       `<= 168` VGPRs -> **`3` uncoupled WGs/CU = `768` concurrent slots, `12` waves/CU!**):
       4-barrier `BK=128` `16-MFMA` bursts, `sk=1` ZERO-reduce launch on `qkv`/`o`/`dn`
       (`416-544` WGs!), and `2x` `BM=128` weight reuse on `128x64_2x2w`!
     - `u4` mode uses 100% pure VMEM-to-VGPR (`0` G2S/VMEM `vmcnt` mixing, `0` weight
       sidecar VRAM, `2x` less HBM traffic, single-panel-live prefetch hidden behind
       `32`-MFMA / `16`-MFMA bursts!).

  2. **Architecture 5B — Zero-Wave-Tail Wide-M (`192x128h`, `160x128h`, `192x256`) &
     8-Wave `burst32` (`128x128h`, `256x64h`, `128x256`, `256x128`) with Fixed `sk=1,2,3`:**
     - `192x128h_2x4w_v5i8` (3-prefetch `BK=64` 4-stage ring, `116 KiB` LDS, `m32=6`
       even -> `0` `half_if`!): cuts `gu M=512` from `624` WGs (`3` waves!) down to
       **`468` WGs (`1.83` -> `2` WAVES, `91.4%` CU util!)** with `1.5x` less weight
       traffic than `128x128h` and `3.0x` less than `V3 64x128h`!
     - `160x128h_2x4w_v5i8` (exact `0%` padding at `M=640`, 3-prefetch `BK=64` ring).
     - `192x256_2x4w_v5i8_sk{1,2,3}` (`234` WGs = `91.4%` of 256 CUs in 1 wave on `dn M=512 sk3`!).
     - `128x128h`/`256x64h`/`128x256`/`256x128` 8-wave `burst32` (4 barriers/group,
       `512`-cycle bursts, fast 1-ins `v_exp_f32`, pipelined `sx`, and FIXED
       `grid_r = -(-(n // 4) // 256)` split-K reduce!).

Default-OFF behind `VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5=0` (+ `_SPEC` override).
Pointer-only FlyDSL ABI, `_run_compiled`, exact 14-dword `KARG_PRELOAD`.
"""

import functools
import os
from dataclasses import dataclass

import torch

import vllm.envs as envs
from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
    build_reduce_scale_bf16,
)
from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
    GROUP,
    _OOB_SENTINEL,
    _fly,
    _run,
    _xcd_2d_swizzle,
    get_c_bf16x2,
    get_centered_i8_single,
    peak_quant_highm_v2,
)
from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
    _epilogue_cshuffle_gemm_v4 as _epilogue_cshuffle_16x16_gemm_fast,
    _get_sk_partial,
    _opt_barrier_i32,
    _opt_barrier_s32,
    _unpack_u4_pair_centered,
    _unpack_u4_pair_raw,
    get_c_u4_bf16x2,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

DEFAULT_MIN_M = 192
DEFAULT_MAX_M = 1024


# ---------------------------------------------------------------------------
# Configs & Named Tile Catalogs (Architecture 5A + Architecture 5B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V5GemmConfig:
    """One compiled Design 5 (`MIDM_V5`) native-IR `16x16x64_i8` GEMM."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    b_mode: str = "i8"  # "i8" (async G2S) or "u4" (pure VMEM-to-VGPR, 0 sidecar VRAM)
    sk: int = 1
    gm: int = 8
    k_rot: bool = True
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def centered_u4(self) -> bool:
        # 1 v4i32/wave (BN=64 on 4w) -> centered 3-term C; 2 v4i32/wave -> raw 4-term C_u4
        return self.b_mode == "u4" and self.bn == 64

    @property
    def is_centered(self) -> bool:
        return self.b_mode == "i8" or self.centered_u4

    @property
    def tag(self) -> str:
        bm_s = "v5u4" if self.b_mode == "u4" else "v5i8"
        sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        kr_s = "_kr" if self.k_rot else ""
        return f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_{bm_s}{sk_s}_gm{self.gm}{kr_s}"


@dataclass(frozen=True)
class V5SwigluConfig:
    """One compiled Design 5 (`MIDM_V5`) native-IR fused SwiGLU."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    b_mode: str = "i8"  # "i8" or "u4"
    gm: int = 8
    k_rot: bool = True
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def centered_u4(self) -> bool:
        return False  # bn_half=64 on 4w loads 2 v4i32/wave (1 gate + 1 up) -> fast raw 3-VALU unpack

    @property
    def is_centered(self) -> bool:
        return self.b_mode == "i8" or self.centered_u4

    @property
    def tag(self) -> str:
        bm_s = "v5u4" if self.b_mode == "u4" else "v5i8"
        kr_s = "_kr" if self.k_rot else ""
        return f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_{bm_s}_gm{self.gm}{kr_s}"


def _v5_k_rot(k: int) -> bool:
    """Rotate XCD K-start for `K <= 6656` (`gu/qkv/o`), disable on `dn K=19968`."""
    return k <= 6656


# Standalone GEMM catalog:
#   name -> (builder_kind, b_mode, bm, bn, mw, nw, sk, gm)
V5_STANDALONE_TILES: dict[str, tuple[str, str, int, int, int, int, int, int]] = {
    # --- Architecture 5A: 4-Wave Uncoupled Multi-WG/CU (`49-66 KiB` LDS!) ---
    # 2 WGs/CU (`66 KiB` LDS, `burst32` 512-cyc!)
    "128x128_2x2w_v5i8_sk1": ("4w_b32", "i8", 128, 128, 2, 2, 1, 8),
    "128x128_2x2w_v5i8_sk2": ("4w_b32", "i8", 128, 128, 2, 2, 2, 8),
    "128x128_2x2w_v5i8_sk3": ("4w_b32", "i8", 128, 128, 2, 2, 3, 8),
    "128x128_2x2w_v5u4_sk1": ("4w_b32", "u4", 128, 128, 2, 2, 1, 8),
    "128x128_2x2w_v5u4_sk2": ("4w_b32", "u4", 128, 128, 2, 2, 2, 8),
    "128x128_2x2w_v5u4_sk3": ("4w_b32", "u4", 128, 128, 2, 2, 3, 8),
    # 3 WGs/CU (`49-50 KiB` LDS, `<= 168V`, `12` waves/CU = `768` slots!)
    "128x64_2x2w_v5i8_sk1": ("4w_b32", "i8", 128, 64, 2, 2, 1, 8),
    "128x64_2x2w_v5i8_sk2": ("4w_b32", "i8", 128, 64, 2, 2, 2, 8),
    "128x64_2x2w_v5u4_sk1": ("4w_b32", "u4", 128, 64, 2, 2, 1, 8),
    "128x64_2x2w_v5u4_sk2": ("4w_b32", "u4", 128, 64, 2, 2, 2, 8),
    "64x128_2x2w_v5i8_sk1": ("4w_b32", "i8", 64, 128, 2, 2, 1, 8),
    "64x128_2x2w_v5i8_sk2": ("4w_b32", "i8", 64, 128, 2, 2, 2, 8),
    "64x128_2x2w_v5u4_sk1": ("4w_b32", "u4", 64, 128, 2, 2, 1, 8),
    "64x128_2x2w_v5u4_sk2": ("4w_b32", "u4", 64, 128, 2, 2, 2, 8),
    # --- Architecture 5B: 8-Wave `burst32` & Wide-M `192x256` w/ Fixed `sk=1,2,3` ---
    "128x256_2x4w_v5i8_sk1": ("8w_b32", "i8", 128, 256, 2, 4, 1, 8),
    "128x256_2x4w_v5i8_sk2": ("8w_b32", "i8", 128, 256, 2, 4, 2, 8),
    "128x256_2x4w_v5i8_sk3": ("8w_b32", "i8", 128, 256, 2, 4, 3, 8),
    "256x128_4x2w_v5i8_sk1": ("8w_b32", "i8", 256, 128, 4, 2, 1, 8),
    "256x128_4x2w_v5i8_sk2": ("8w_b32", "i8", 256, 128, 4, 2, 2, 8),
    "256x128_4x2w_v5i8_sk3": ("8w_b32", "i8", 256, 128, 4, 2, 3, 8),
    "192x256_2x4w_v5i8_sk1": ("8w_k64", "i8", 192, 256, 2, 4, 1, 8),
    "192x256_2x4w_v5i8_sk2": ("8w_k64", "i8", 192, 256, 2, 4, 2, 8),
    "192x256_2x4w_v5i8_sk3": ("8w_k64", "i8", 192, 256, 2, 4, 3, 8),
    "160x256_2x4w_v5i8_sk1": ("8w_k64", "i8", 160, 256, 2, 4, 1, 8),
    "160x256_2x4w_v5i8_sk2": ("8w_k64", "i8", 160, 256, 2, 4, 2, 8),
    "160x256_2x4w_v5i8_sk3": ("8w_k64", "i8", 160, 256, 2, 4, 3, 8),
}

# Fused SwiGLU catalog:
#   name -> (builder_kind, b_mode, bm, bn_half, mw, nw, gm)
V5_FUSED_SWIGLU_TILES: dict[str, tuple[str, str, int, int, int, int, int]] = {
    # --- Architecture 5A: 4-Wave Uncoupled Multi-WG/CU (`50-66 KiB` LDS!) ---
    "128x64h_2x2w_v5i8": ("4w_b32", "i8", 128, 64, 2, 2, 8),
    "128x64h_2x2w_v5u4": ("4w_b32", "u4", 128, 64, 2, 2, 8),
    "64x64h_2x2w_v5i8": ("4w_b32", "i8", 64, 64, 2, 2, 8),
    "64x64h_2x2w_v5u4": ("4w_b32", "u4", 64, 64, 2, 2, 8),
    # --- Architecture 5B: 8-Wave Zero-Wave-Tail Wide-M & `burst32` ---
    "192x128h_2x4w_v5i8": ("8w_k64", "i8", 192, 128, 2, 4, 8),
    "160x128h_2x4w_v5i8": ("8w_k64", "i8", 160, 128, 2, 4, 8),
    "128x128h_2x4w_v5i8": ("8w_b32", "i8", 128, 128, 2, 4, 8),
    "256x64h_4x2w_v5i8": ("8w_b32", "i8", 256, 64, 4, 2, 8),
}


# ---------------------------------------------------------------------------
# Pure Native-IR Helpers (`0` Inline-Asm Compute, 1-ins `v_exp_f32`/`v_max_f32`)
# ---------------------------------------------------------------------------


def _xcd_g_start(f, fx, wg, groups_local: int, k_rot: bool):
    i32 = fx.Int32
    if not k_rot or groups_local <= 1:
        return i32(0)
    xcd = f.uniform_i32(wg & i32(7))
    return f.uniform_i32((xcd * i32(groups_local)).shrui(i32(3)))


def _rot_group(f, fx, g_lin, g_start, groups_local: int, k_rot: bool):
    i32 = fx.Int32
    if not k_rot or groups_local <= 1:
        return f.uniform_i32(g_lin)
    s = f.uniform_i32(g_lin + g_start)
    return f.uniform_i32((s >= i32(groups_local)).select(s - i32(groups_local), s))


def _fast_exp2_f32(f, fx, x):
    from flydsl._mlir.dialects import math as mmath

    fmf = f.arith.FastMathFlags.fast
    return fx.Float32(mmath.Exp2Op(fx.as_ir_value(fx.Float32(x)), fastmath=fmf).result)


def _fast_rcp_f32(f, fx, x):
    return fx.Float32(
        f.llvm.call_intrinsic(f.T.f32, "llvm.amdgcn.rcp.f32", [fx.as_ir_value(fx.Float32(x))], [], [])
    )


def _fast_maxnum_f32(f, fx, a, b):
    fmf = f.arith.FastMathFlags.fast
    return fx.Float32(
        f.arith.MaxNumFOp(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b)), fastmath=fmf
        ).result
    )


def _dequant_col_v5(f, fx, Vec, dots_list, acc_list, ws_v4, wm16: int, wn16: int, ni: int):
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


def _dequant_col_v5_split_lds(
    f, fx, Vec, dots_list, acc_reg, lds_acc_lane, ws_v4, wn16: int, ni: int, slot0: int, slot1: int, slot2: int
):
    """Dequant `mi=0..2` in VGPRs (`acc_reg`) + `mi=3..5` via wave-private LDS
    (`lds_acc_lane`, `-48` VGPRs on `192x256`/`192x128h` -> `0` spills!).
    Issues the 3 LDS loads BEFORE `mi=0..2` VALU so LDS latency is 100% hidden!"""
    i32, f32 = fx.Int32, fx.Float32
    unbias2 = Vec.filled(2, -12582912.0, f32)
    scv = Vec(ws_v4)
    sc01 = f.pair_f32(f32(scv[0]), f32(scv[1]))
    sc23 = f.pair_f32(f32(scv[2]), f32(scv[3]))
    # Preload mi=3,4,5 from wave-private LDS BEFORE mi=0..2 VALU!
    a3_raw = f.lds_load_v4f32(lds_acc_lane, i32(slot0 * 1024))
    a4_raw = f.lds_load_v4f32(lds_acc_lane, i32(slot1 * 1024))
    a5_raw = f.lds_load_v4f32(lds_acc_lane, i32(slot2 * 1024))
    out_a = list(acc_reg)
    for mi in f.range_constexpr(3):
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
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    for mi_off, a_raw, sl in ((3, a3_raw, slot0), (4, a4_raw, slot1), (5, a5_raw, slot2)):
        idx = mi_off * wn16 + ni
        dv = Vec(dots_list[idx])
        av = Vec(a_raw)
        p0 = Vec(f.pair_f32(i32(dv[0]).bitcast(f32), i32(dv[1]).bitcast(f32))) + unbias2
        p1 = Vec(f.pair_f32(i32(dv[2]).bitcast(f32), i32(dv[3]).bitcast(f32))) + unbias2
        n0 = Vec(f.fma2(sc01, p0, f.pair_f32(av[0], av[1])))
        n1 = Vec(f.fma2(sc23, p1, f.pair_f32(av[2], av[3])))
        nv = Vec.from_elements([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])], f32)
        f.lds_store_v4i32(nv, lds_acc_lane, i32(sl * 1024))
    return out_a


def _offset_corr_bf16x2_gemm_v5(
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
    acc_init: list,
    four_term: bool = False,
    wrong_offset: bool = False,
):
    """Pipelined 1-step-ahead `sx` BF16x2 ExecuTorch offset correction for GEMM.
    Supports both 3-term centered (`i8`/`centered_u4`) and 4-term raw `u4`."""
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

    def _load_sx_raw(mi: int, g_base_lane, need_g_chk: bool):
        cnt_b = sx_counts[mi]
        base_vo = sx_voffs[mi]
        vals = []
        for j in range_constexpr(8):
            g_l = g_base_lane + i32(j)
            in_g = (
                (g_l < i32(groups_total)) & (base_vo != oob)
                if const_expr(need_g_chk)
                else (base_vo != oob)
            )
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
    q4_loc = _opt_barrier_i32(f, fx, q4)
    for gc in range_constexpr(g_chunks):
        g_off = i32(gc * 2048)
        g_base_lane = i32(gc * 32) + q4_loc * i32(8)
        need_g_chk = (gc + 1) * 32 > groups_total
        ch_l, cl_l = [], []
        for ni in range_constexpr(wn16):
            so = f.uniform_i32(c_ni_soffs[ni] + g_off)
            ch_l.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(c_buf, lane_x16, so, 0)))
            cl_l.append(
                f.bitcast_v4i32_to_v8bf16(
                    f.buf_load_v4i32(c_buf, lane_x16, f.uniform_i32(so + i32(1024)), 0)
                )
            )
        sx_cur_vals = _load_sx_raw(0, g_base_lane, need_g_chk)
        for mi in range_constexpr(wm16):
            if const_expr(mi + 1 < wm16):
                sx_nxt_vals = _load_sx_raw(mi + 1, g_base_lane, need_g_chk)
            sx_hi, sx_lo = _pack_sx_bf16x2(sx_cur_vals)
            for ni in range_constexpr(wn16):
                idx = mi * wn16 + ni
                t1 = f.mfma16_bf16(ch_l[ni], sx_hi, acc[idx])
                t2 = f.mfma16_bf16(ch_l[ni], sx_lo, t1)
                t3 = f.mfma16_bf16(cl_l[ni], sx_hi, t2)
                acc[idx] = f.mfma16_bf16(cl_l[ni], sx_lo, t3) if const_expr(four_term) else t3
            fx.rocdl.sched_barrier(0)
            if const_expr(mi + 1 < wm16):
                sx_cur_vals = sx_nxt_vals
    return [f.opt_barrier_v4f32(v) for v in acc]


def _offset_corr_bf16x2_gu_v5(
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
    ag_init: list,
    au_init: list,
    four_term: bool = False,
):
    """Fused single-`sx`-load pipelined BF16x2 ExecuTorch offset for `gate+up`."""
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

    def _load_sx_raw(mi: int, g_base_lane, need_g_chk: bool):
        cnt_b = sx_counts[mi]
        base_vo = sx_voffs[mi]
        vals = []
        for j in range_constexpr(8):
            g_l = g_base_lane + i32(j)
            in_g = (
                (g_l < i32(groups_total)) & (base_vo != oob)
                if const_expr(need_g_chk)
                else (base_vo != oob)
            )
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
    q4_loc = _opt_barrier_i32(f, fx, q4)
    for gc in range_constexpr(g_chunks):
        g_off = i32(gc * 2048)
        g_base_lane = i32(gc * 32) + q4_loc * i32(8)
        need_g_chk = (gc + 1) * 32 > groups_total
        cgh, cgl, cuh, cul = [], [], [], []
        for ni in range_constexpr(wn16_half):
            so = f.uniform_i32(c_ni_soffs[ni] + g_off)
            so_lo = f.uniform_i32(so + i32(1024))
            cgh.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cg_buf, lane_x16, so, 0)))
            cgl.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cg_buf, lane_x16, so_lo, 0)))
            cuh.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cu_buf, lane_x16, so, 0)))
            cul.append(f.bitcast_v4i32_to_v8bf16(f.buf_load_v4i32(cu_buf, lane_x16, so_lo, 0)))
        sx_cur_vals = _load_sx_raw(0, g_base_lane, need_g_chk)
        for mi in range_constexpr(wm16):
            if const_expr(mi + 1 < wm16):
                sx_nxt_vals = _load_sx_raw(mi + 1, g_base_lane, need_g_chk)
            sx_hi, sx_lo = _pack_sx_bf16x2(sx_cur_vals)
            for ni in range_constexpr(wn16_half):
                idx = mi * wn16_half + ni
                g1 = f.mfma16_bf16(cgh[ni], sx_hi, ag[idx])
                g2 = f.mfma16_bf16(cgh[ni], sx_lo, g1)
                g3 = f.mfma16_bf16(cgl[ni], sx_hi, g2)
                ag[idx] = f.mfma16_bf16(cgl[ni], sx_lo, g3) if const_expr(four_term) else g3
                u1 = f.mfma16_bf16(cuh[ni], sx_hi, au[idx])
                u2 = f.mfma16_bf16(cuh[ni], sx_lo, u1)
                u3 = f.mfma16_bf16(cul[ni], sx_hi, u2)
                au[idx] = f.mfma16_bf16(cul[ni], sx_lo, u3) if const_expr(four_term) else u3
            fx.rocdl.sched_barrier(0)
            if const_expr(mi + 1 < wm16):
                sx_cur_vals = sx_nxt_vals
    return (
        [f.opt_barrier_v4f32(v) for v in ag],
        [f.opt_barrier_v4f32(v) for v in au],
    )


def _epilogue_cshuffle_swiglu_v5(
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
    CShuffle epilogue (exact double-BF16 rounding, clamped `g >= -88.0` -> 0 NaN)."""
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
            s0 = gc0 * _fast_rcp_f32(f, fx, one_f + _fast_exp2_f32(f, fx, gc0 * neg_log2e))
            s1 = gc1 * _fast_rcp_f32(f, fx, one_f + _fast_exp2_f32(f, fx, gc1 * neg_log2e))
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
# Builder 1 (Architecture 5A): 4-Wave Uncoupled Multi-WG/CU (`49-66 KiB` LDS!)
# `burst32` / `burst16` Native-IR Standalone GEMM (`128x128`, `128x64`, `64x128`)
# ---------------------------------------------------------------------------


@functools.cache
def build_v5_gemm_4w_multiwg(
    c: V5GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """4-wave (`2x2w`) uncoupled multi-WG/CU `BK=128` 4-barrier super-burst GEMM:
      - `128x128_2x2w` (`66.0 KiB <= 80 KiB` LDS -> `2` WGs/CU = `512` slots, `32`-MFMA burst)
      - `128x64_2x2w`  (`49.0 KiB <= 53.3 KiB` LDS, `<= 168V` -> `3` WGs/CU = `768` slots, `16`-MFMA burst)
      - `64x128_2x2w`  (`50.0 KiB <= 53.3 KiB` LDS, `<= 168V` -> `3` WGs/CU = `768` slots, `16`-MFMA burst)
      - Supports BOTH `b_mode="i8"` (async G2S) and `b_mode="u4"` (100% pure VMEM-to-VGPR, 0 sidecar VRAM!)."""
    assert c.mw == 2 and c.nw == 2 and c.k % GROUP == 0
    assert (c.bm, c.bn) in ((128, 128), (128, 64), (64, 128))
    assert c.b_mode in ("i8", "u4")
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0 and (groups_total // c.sk) >= 2
    groups_local = groups_total // c.sk

    is_u4 = c.b_mode == "u4"
    centered_u4 = c.centered_u4
    four_term_off = not c.is_centered

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm16 = c.bm // 32  # 4 or 2
    wn16 = c.bn // 32  # 4 or 2
    n_acc = wm16 * wn16  # 16 or 8
    m32_cnt = c.bm // 32  # 4 or 2
    n32_cnt = c.bn // 32  # 4 or 2
    u4_slots = 2 if n32_cnt == 4 else 1

    a_stage_bytes = m32_cnt * 4096  # 16 or 8 KiB
    b_stage_bytes = n32_cnt * 4096  # 16 or 8 KiB
    stage_bytes = a_stage_bytes + b_stage_bytes  # 32 or 24 KiB
    ws_slot_bytes = 256 if wn16 == 4 else 128
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B or 256 B
    ws_off = 2 * stage_bytes  # 64 or 48 KiB
    smem_bytes = ws_off + 4 * ws_wave_stride  # 66, 50, or 49 KiB!
    target_wpe = 2 if n_acc == 16 else 3  # 2 WGs/CU (66K) or 3 WGs/CU (49-50K, <= 168V)!

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v5_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_cols", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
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
        g_base = f.uniform_i32(split_id * i32(groups_local)) if const_expr(c.sk > 1) else i32(0)
        g_start = _xcd_g_start(f, fx, wg, groups_local, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )
        n32_total = f.uniform_i32(n_cols.shrui(i32(5)))
        b_n32_base = f.uniform_i32(n_block * i32(n32_cnt))
        n32_rem = f.uniform_i32(n32_total - b_n32_base)
        n32_live = f.uniform_i32(
            (n32_rem < i32(n32_cnt)).select(
                (n32_rem > i32(0)).select(n32_rem, i32(0)), i32(n32_cnt)
            )
        )

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_stride = 32 * (c.k // 2) if const_expr(is_u4) else 32 * c.k
        b_buf = f.make_rsrc(
            p_qw + i64(b_n32_base) * i64(b_stride),
            n32_live * i32(b_stride),
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            n32_live * i32(groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_strides = [], []
        for m32 in range_constexpr(m32_cnt):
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

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_rd_0 = f.uniform_i32(smem + wave_m * i32((wm16 // 2) * 4096)) + a_rd_lane
        b_rd_0 = (
            f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32((wn16 // 2) * 4096))
            + a_rd_lane
        )

        lane_x16 = lane * i32(16)
        q4x16 = q4 * i32(16)
        if const_expr(wn16 == 4):
            ws_wave_soff = f.uniform_i32(wave_n * i32(2 * groups_total * 128))
            ws_voff = h * i32(groups_total * 128) + l32 * i32(4)
            ws_st_off = lane * i32(4)
        else:
            ws_wave_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
            ws_voff = l32 * i32(4)
            ws_st_off = l32 * i32(4)

        if const_expr(is_u4):
            a_lds_st_u = f.uniform_i32(smem + wave * i32(1024))
            u4_n32_0 = f.uniform_i32(wave.shrui(i32(1)))  # 0 or 1
            u4_k64 = f.uniform_i32(wave & i32(1))  # 0 or 1
            u4_soff_0 = f.uniform_i32(u4_n32_0 * i32(32 * (c.k // 2)) + u4_k64 * i32(1024))
            if const_expr(u4_slots == 1):
                u4_lds_st_u = [
                    f.uniform_i32(
                        smem + i32(a_stage_bytes) + u4_n32_0 * i32(4096) + u4_k64 * i32(2048)
                    )
                ]
            else:
                u4_n32_1 = f.uniform_i32(u4_n32_0 + i32(2))
                u4_lds_st_u = [
                    f.uniform_i32(
                        smem + i32(a_stage_bytes) + u4_n32_0 * i32(4096) + u4_k64 * i32(2048)
                    ),
                    f.uniform_i32(
                        smem + i32(a_stage_bytes) + u4_n32_1 * i32(4096) + u4_k64 * i32(2048)
                    ),
                ]
        else:
            b_dma_lane = ((wave * i32(2) + h) * i32(32) + l32) * i32(16)

        def dma_stage_i8(st_idx: int, panel):
            st_base = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes) + wave * i32(1024))
            )
            for m32 in range_constexpr(m32_cnt):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_base + i32(m32 * 4096)),
                    a_voffs[m32],
                    f.uniform_i32(panel * a_strides[m32]),
                    0,
                )
            pb = _opt_barrier_s32(f, fx, f.uniform_i32(panel * i32(4096)))
            for n32 in range_constexpr(n32_cnt):
                f.dma_g2s_async_b128(
                    b_buf,
                    f.uniform_i32(st_base + i32(a_stage_bytes + n32 * 4096)),
                    b_dma_lane,
                    f.uniform_i32(i32(n32 * 32 * c.k) + pb),
                    c.weight_cache,
                )
            rocdl.asyncmark()

        def load_a_vmem(panel):
            return [
                f.buf_load_v4i32(a_buf, a_voffs[m32], f.uniform_i32(panel * a_strides[m32]), 0)
                for m32 in range_constexpr(m32_cnt)
            ]

        def store_a_lds(st_idx: int, va_list):
            dst = _opt_barrier_s32(f, fx, a_lds_st_u) + i32(st_idx * stage_bytes) + lane_x16
            for m32 in range_constexpr(m32_cnt):
                f.lds_store_v4i32(va_list[m32], dst, i32(m32 * 4096))

        def load_b_u4(panel):
            soff0 = f.uniform_i32(panel * i32(2048) + u4_soff_0)
            if const_expr(u4_slots == 1):
                return [f.buf_load_v4i32(b_buf, lane_x16, soff0, c.weight_cache)]
            return [
                f.buf_load_v4i32(b_buf, lane_x16, soff0, c.weight_cache),
                f.buf_load_v4i32(
                    b_buf,
                    lane_x16,
                    f.uniform_i32(soff0 + i32(2 * 32 * (c.k // 2))),
                    c.weight_cache,
                ),
            ]

        def unpack_store_b_u4(st_idx: int, vb_list):
            st_off = i32(st_idx * stage_bytes)
            for si in range_constexpr(u4_slots):
                v = Vec(vb_list[si])
                if const_expr(centered_u4):
                    u0 = _unpack_u4_pair_centered(f, fx, Vec, v[0], v[1])
                    u1 = _unpack_u4_pair_centered(f, fx, Vec, v[2], v[3])
                else:
                    u0 = _unpack_u4_pair_raw(f, fx, Vec, v[0], v[1])
                    u1 = _unpack_u4_pair_raw(f, fx, Vec, v[2], v[3])
                dst = _opt_barrier_s32(f, fx, u4_lds_st_u[si]) + st_off + lane_x16
                f.lds_store_v4i32(u0, dst, i32(0))
                f.lds_store_v4i32(u1, dst, i32(1024))

        def read_ab(st_idx: int, k64_in_p: int):
            off = st_idx * stage_bytes + k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_rd_0, i32(off + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(wm16)
            ]
            b_ops = [
                f.lds_load_v4i32(b_rd_0, i32(off + (ni >> 1) * 4096 + (ni & 1) * 256))
                for ni in range_constexpr(wn16)
            ]
            return a_ops, b_ops

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(
                f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)), lds_slot, ws_st_off
            )

        def read_ws_col(lds_slot, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_k128_burst(a0, b0, a1, b1, dots_in, rst0: bool):
            out_d = list(dots_in)
            for ni in range_constexpr(wn16):
                for mi in range_constexpr(wm16):
                    idx = mi * wn16 + ni
                    out_d[idx] = f.mfma16_i8(
                        b0[ni], a0[mi], bias_init if const_expr(rst0) else out_d[idx]
                    )
            for ni in range_constexpr(wn16):
                for mi in range_constexpr(wm16):
                    idx = mi * wn16 + ni
                    out_d[idx] = f.mfma16_i8(b1[ni], a1[mi], out_d[idx])
            return out_d

        def _g_abs(g_lin):
            return f.uniform_i32(g_base + _rot_group(f, fx, g_lin, g_start, groups_local, c.k_rot))

        g0 = _g_abs(i32(0))
        p0_init = f.uniform_i32(g0 << i32(1))
        p1_init = f.uniform_i32(p0_init + i32(1))
        if const_expr(is_u4):
            va_p0 = load_a_vmem(p0_init)
            vb_p0 = load_b_u4(p0_init)
            ws0_raw = load_ws_raw(g0)
            va_init = load_a_vmem(p1_init)
            vb_init = load_b_u4(p1_init)
            store_a_lds(0, va_p0)
            unpack_store_b_u4(0, vb_p0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
        else:
            ws0_raw = load_ws_raw(g0)
            dma_stage_i8(0, p0_init)
            dma_stage_i8(1, p1_init)
            rocdl.wait_asyncmark(1)
            va_init, vb_init = [], []
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        def group_step_4w(
            g_lin,
            is_first: bool,
            has_next: bool,
            dots_in,
            acc,
            ws_raw,
            ws0_pre,
            ws_rd_lds,
            ws_wr_lds,
            va_p1,
            vb_p1,
        ):
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = not is_first

            # ==== Panel 0 (st=0 ready, st=1 free in u4 / in-flight in i8) ====
            if const_expr(is_u4):
                # Store st=1 FIRST so va_p1/vb_p1/u0/u1 die BEFORE a0/b0/a1/b1 (-28 VGPRs, 2 barriers/group!)
                store_a_lds(1, va_p1)
                unpack_store_b_u4(1, vb_p1)
                fx.rocdl.sched_barrier(0)
                if const_expr(do_dq):
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    ws1 = read_ws_col(ws_rd_lds, 1)
                    a0, b0 = read_ab(0, 0)
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws0_pre, wm16, wn16, 0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(wn16 == 4):
                        ws2 = read_ws_col(ws_rd_lds, 2)
                        ws3 = read_ws_col(ws_rd_lds, 3)
                    a1, b1 = read_ab(0, 1)
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws1, wm16, wn16, 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                else:
                    a0, b0 = read_ab(0, 0)
                    a1, b1 = read_ab(0, 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                # After barrier: st=0 is FREE, st=1 is READY!
                if const_expr(has_next):
                    va_n0 = load_a_vmem(p_nxt0)
                    vb_n0 = load_b_u4(p_nxt0)
                if const_expr(do_dq and wn16 == 4):
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws2, wm16, wn16, 2)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws3, wm16, wn16, 3)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dots_cur = mfma_k128_burst(a0, b0, a1, b1, dots_in, True)
                fx.rocdl.s_setprio(0)

                # ==== Panel 1 (st=1 ready, st=0 free!) ====
                if const_expr(has_next):
                    store_a_lds(0, va_n0)
                    unpack_store_b_u4(0, vb_n0)
                store_ws_lds(ws_raw, ws_wr_lds)
                fx.rocdl.sched_barrier(0)
                a2, b2 = read_ab(1, 0)
                a3, b3 = read_ab(1, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                # After barrier: st=1 is FREE, st=0 is READY, ws_wr_lds is READY!
                if const_expr(has_next):
                    ws_nxt = load_ws_raw(g_nxt)
                    va_n1 = load_a_vmem(p_nxt1)
                    vb_n1 = load_b_u4(p_nxt1)
                ws0_nxt = read_ws_col(ws_wr_lds, 0)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dots_cur = mfma_k128_burst(a2, b2, a3, b3, dots_cur, False)
                fx.rocdl.s_setprio(0)

                return (
                    dots_cur,
                    acc,
                    ws_nxt if const_expr(has_next) else ws_raw,
                    ws0_nxt,
                    ws_wr_lds,
                    ws_rd_lds,
                    va_n1 if const_expr(has_next) else va_p1,
                    vb_n1 if const_expr(has_next) else vb_p1,
                )

            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws1 = read_ws_col(ws_rd_lds, 1)
                a0, b0 = read_ab(0, 0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws0_pre, wm16, wn16, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                if const_expr(wn16 == 4):
                    ws2 = read_ws_col(ws_rd_lds, 2)
                    ws3 = read_ws_col(ws_rd_lds, 3)
                a1, b1 = read_ab(0, 1)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws1, wm16, wn16, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                a0, b0 = read_ab(0, 0)
                a1, b1 = read_ab(0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_stage_i8(0, p_nxt0)

            if const_expr(do_dq and wn16 == 4):
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws2, wm16, wn16, 2)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws3, wm16, wn16, 3)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots_cur = mfma_k128_burst(a0, b0, a1, b1, dots_in, True)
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
                dma_stage_i8(1, p_nxt1)

            ws0_nxt = read_ws_col(ws_wr_lds, 0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots_cur = mfma_k128_burst(a2, b2, a3, b3, dots_cur, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

            return (
                dots_cur,
                acc,
                ws_nxt if const_expr(has_next) else ws_raw,
                ws0_nxt,
                ws_wr_lds,
                ws_rd_lds,
                [],
                [],
            )

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur = group_step_4w(
            i32(0), True, True,
            [bias_init] * n_acc, [zero_v4f] * n_acc,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0, va_init, vb_init,
        )

        def _pk(d_l, a_l, w_v, w0_v, wrd, wwr, va_l, vb_l):
            if const_expr(is_u4):
                vals = (*d_l, *a_l, w_v, w0_v, wrd, wwr, *va_l, *vb_l)
            else:
                vals = (*d_l, *a_l, w_v, w0_v, wrd, wwr)
            return [fx.as_ir_value(v) for v in vals]

        def _upk(vals):
            d_l = list(vals[:n_acc])
            a_l = list(vals[n_acc : 2 * n_acc])
            off = 2 * n_acc
            w_v = i32(vals[off])
            w0_v = vals[off + 1]
            wrd = f.uniform_i32(i32(vals[off + 2]))
            wwr = f.uniform_i32(i32(vals[off + 3]))
            if const_expr(is_u4):
                va_l = list(vals[off + 4 : off + 4 + m32_cnt])
                vb_l = list(vals[off + 4 + m32_cnt :])
                return d_l, a_l, w_v, w0_v, wrd, wwr, va_l, vb_l
            return d_l, a_l, w_v, w0_v, wrd, wwr, [], []

        if const_expr(groups_local > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_local - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                st = _upk(list(loop.inner_iter_args))
                st = group_step_4w(iv, False, True, *st)
                scf.YieldOp(_pk(*st))
            dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur = _upk(list(loop.results))

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur = group_step_4w(
            i32(groups_local - 1), False, False,
            dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur,
        )

        ws_tail = [read_ws_col(ws_rd_lds, ni) for ni in range_constexpr(1, wn16)]
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        acc = _dequant_col_v5(f, fx, Vec, dots, acc, ws0_pre, wm16, wn16, 0)
        for ni in range_constexpr(1, wn16):
            acc = _dequant_col_v5(f, fx, Vec, dots, acc, ws_tail[ni - 1], wm16, wn16, ni)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        n16_blk = c.bn // 16
        n16_total = f.uniform_i32(n_cols.shrui(i32(4)))
        c_n16_base = f.uniform_i32(n_block * i32(n16_blk))
        n16_rem = f.uniform_i32(n16_total - c_n16_base)
        n16_live = f.uniform_i32(
            (n16_rem < i32(n16_blk)).select(
                (n16_rem > i32(0)).select(n16_rem, i32(0)), i32(n16_blk)
            )
        )
        c_buf = f.make_rsrc(
            p_c + i64(c_n16_base) * i64(g_chunks * 2048),
            n16_live * i32(g_chunks * 2048),
        )
        if const_expr(c.sk == 1):
            acc = _offset_corr_bf16x2_gemm_v5(
                f, fx, wm16=wm16, wn16=wn16, groups_total=groups_total,
                sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane_x16,
                acc_init=acc, four_term=four_term_off, wrong_offset=wrong_offset,
            )
        else:
            if_s0 = scf.IfOp(
                fx.as_ir_value(split_id == i32(0)), [T.vec(4, T.f32)] * n_acc, has_else=True
            )
            with f.InsertionPoint(if_s0.then_block):
                a_t = _offset_corr_bf16x2_gemm_v5(
                    f, fx, wm16=wm16, wn16=wn16, groups_total=groups_total,
                    sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                    rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane_x16,
                    acc_init=acc, four_term=four_term_off, wrong_offset=wrong_offset,
                )
                scf.YieldOp([fx.as_ir_value(v) for v in a_t])
            with f.InsertionPoint(if_s0.else_block):
                scf.YieldOp([fx.as_ir_value(v) for v in acc])
            acc = list(if_s0.results)
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_gemm_fast(
            f, fx, Vec, acc, sk=c.sk, wm16=wm16, wn16=wn16, wave=wave,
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

    launch.compile_hints["waves_per_eu"] = target_wpe
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Builder 2 (Architecture 5A-SwiGLU): 4-Wave Uncoupled Multi-WG/CU (`50-66 KiB`)
# `burst32` / `burst16` Native-IR Fused SwiGLU (`128x64h` & `64x64h`, `i8` & `u4`)
# ---------------------------------------------------------------------------


@functools.cache
def build_v5_swiglu_4w_multiwg(
    c: V5SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """4-wave (`2x2w`) uncoupled multi-WG/CU `BK=128` 4-barrier Fused SwiGLU:
      - `128x64h_2x2w` (`66.0 KiB <= 80 KiB` LDS -> `2` WGs/CU = `512` slots, `32`-MFMA burst)
      - `64x64h_2x2w`  (`50.0 KiB <= 53.3 KiB` LDS, `<= 168V` -> `3` WGs/CU = `768` slots, `16`-MFMA burst)
      - Supports BOTH `b_mode="i8"` (async G2S) and `b_mode="u4"` (pure VMEM-to-VGPR, 0 sidecar VRAM!)."""
    assert c.mw == 2 and c.nw == 2 and c.bn_half == 64 and c.bm in (128, 64) and c.k % GROUP == 0
    assert c.b_mode in ("i8", "u4")
    groups_total = c.k // GROUP
    assert groups_total >= 2

    is_u4 = c.b_mode == "u4"
    four_term_off = not c.is_centered

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm16 = c.bm // 32  # 4 or 2
    wn16_h = 2
    n_acc_h = wm16 * wn16_h  # 8 or 4
    m32_cnt = c.bm // 32  # 4 or 2

    a_stage_bytes = m32_cnt * 4096  # 16 or 8 KiB
    b_half_bytes = 2 * 4096  # 8 KiB
    stage_bytes = a_stage_bytes + 2 * b_half_bytes  # 32 or 24 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B
    ws_off = 2 * stage_bytes  # 64 or 48 KiB
    smem_bytes = ws_off + 4 * ws_wave_stride  # 66.0 or 50.0 KiB!
    target_wpe = 2 if wm16 == 4 else 3  # 2 WGs/CU (`128x64h`) or 3 WGs/CU (`64x64h`)!

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v5_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_half", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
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

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(64))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        b_g_off = f.uniform_i32(n_block * i32(2))
        b_stride = 32 * (c.k // 2) if const_expr(is_u4) else 32 * c.k
        b_buf = f.make_rsrc(
            p_qw + i64(b_g_off) * i64(b_stride),
            (half_n32_total + i32(2)) * i32(b_stride),
        )
        u_b_byte_off = f.uniform_i32(half_n32_total * i32(b_stride))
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
        for m32 in range_constexpr(m32_cnt):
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

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_rd_0 = f.uniform_i32(smem + wave_m * i32((wm16 // 2) * 4096)) + a_rd_lane
        bg_rd_0 = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(4096)) + a_rd_lane

        ws_wave_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_voff = h * u_ws_byte_off + l32 * i32(4)
        ws_st_off = lane * i32(4)
        lane_x16 = lane * i32(16)
        q4x16 = q4 * i32(16)

        if const_expr(is_u4):
            a_lds_st_u = f.uniform_i32(smem + wave * i32(1024))
            u4_n32_h = f.uniform_i32(wave.shrui(i32(1)))  # 0 or 1
            u4_k64 = f.uniform_i32(wave & i32(1))  # 0 or 1
            u4_soff_0 = f.uniform_i32(u4_n32_h * i32(32 * (c.k // 2)) + u4_k64 * i32(1024))
            lds_g = f.uniform_i32(
                smem + i32(a_stage_bytes) + u4_n32_h * i32(4096) + u4_k64 * i32(2048)
            )
            u4_lds_st_u = [lds_g, f.uniform_i32(lds_g + i32(b_half_bytes))]
        else:
            b_dma_lane = ((wave * i32(2) + h) * i32(32) + l32) * i32(16)

        def dma_stage_i8(st_idx: int, panel):
            st_base = _opt_barrier_s32(
                f, fx, f.uniform_i32(smem + i32(st_idx * stage_bytes) + wave * i32(1024))
            )
            for m32 in range_constexpr(m32_cnt):
                f.dma_g2s_async_b128(
                    a_buf,
                    f.uniform_i32(st_base + i32(m32 * 4096)),
                    a_voffs[m32],
                    f.uniform_i32(panel * a_strides[m32]),
                    0,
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

        def load_a_vmem(panel):
            return [
                f.buf_load_v4i32(a_buf, a_voffs[m32], f.uniform_i32(panel * a_strides[m32]), 0)
                for m32 in range_constexpr(m32_cnt)
            ]

        def store_a_lds(st_idx: int, va_list):
            dst = _opt_barrier_s32(f, fx, a_lds_st_u) + i32(st_idx * stage_bytes) + lane_x16
            for m32 in range_constexpr(m32_cnt):
                f.lds_store_v4i32(va_list[m32], dst, i32(m32 * 4096))

        def load_b_u4(panel):
            soff0 = f.uniform_i32(panel * i32(2048) + u4_soff_0)
            return [
                f.buf_load_v4i32(b_buf, lane_x16, soff0, c.weight_cache),
                f.buf_load_v4i32(b_buf, lane_x16, f.uniform_i32(soff0 + u_b_byte_off), c.weight_cache),
            ]

        def unpack_store_b_u4(st_idx: int, vb_list):
            st_off = i32(st_idx * stage_bytes)
            for si in range_constexpr(2):
                v = Vec(vb_list[si])
                u0 = _unpack_u4_pair_raw(f, fx, Vec, v[0], v[1])
                u1 = _unpack_u4_pair_raw(f, fx, Vec, v[2], v[3])
                dst = _opt_barrier_s32(f, fx, u4_lds_st_u[si]) + st_off + lane_x16
                f.lds_store_v4i32(u0, dst, i32(0))
                f.lds_store_v4i32(u1, dst, i32(1024))

        def read_ab(st_idx: int, k64_in_p: int):
            off = st_idx * stage_bytes + k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_rd_0, i32(off + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(wm16)
            ]
            bg = [f.lds_load_v4i32(bg_rd_0, i32(off + ni * 256)) for ni in range_constexpr(2)]
            bu = [
                f.lds_load_v4i32(bg_rd_0, i32(off + b_half_bytes + ni * 256))
                for ni in range_constexpr(2)
            ]
            return a_ops, bg, bu

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(
                f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)), lds_slot, ws_st_off
            )

        def read_ws_gu(lds_slot, is_up: int, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(is_up * 128 + ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_gu_burst(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, rst0: bool):
            odg, odu = list(dg_in), list(du_in)
            for ni in range_constexpr(2):
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(
                        bg0[ni], a0[mi], bias_init if const_expr(rst0) else odg[idx]
                    )
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(
                        bu0[ni], a0[mi], bias_init if const_expr(rst0) else odu[idx]
                    )
            for ni in range_constexpr(2):
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(bg1[ni], a1[mi], odg[idx])
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(bu1[ni], a1[mi], odu[idx])
            return odg, odu

        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        p0_init = f.uniform_i32(g0 << i32(1))
        p1_init = f.uniform_i32(p0_init + i32(1))
        if const_expr(is_u4):
            va_p0 = load_a_vmem(p0_init)
            vb_p0 = load_b_u4(p0_init)
            ws0_raw = load_ws_raw(g0)
            va_init = load_a_vmem(p1_init)
            vb_init = load_b_u4(p1_init)
            store_a_lds(0, va_p0)
            unpack_store_b_u4(0, vb_p0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
        else:
            ws0_raw = load_ws_raw(g0)
            dma_stage_i8(0, p0_init)
            dma_stage_i8(1, p1_init)
            rocdl.wait_asyncmark(1)
            va_init, vb_init = [], []
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        def group_step_4w(
            g_lin,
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
            va_p1,
            vb_p1,
        ):
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = not is_first

            # ==== Panel 0 ====
            if const_expr(is_u4):
                # Store st=1 FIRST so va_p1/vb_p1/u0/u1 die BEFORE a0/bg0/bu0/a1/bg1/bu1 (-28 VGPRs, 2 barriers/group!)
                store_a_lds(1, va_p1)
                unpack_store_b_u4(1, vb_p1)
                fx.rocdl.sched_barrier(0)
                if const_expr(do_dq):
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                    a0, bg0, bu0 = read_ab(0, 0)
                    fx.rocdl.sched_barrier(0)
                    ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg0_pre, wm16, 2, 0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                    wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                    a1, bg1, bu1 = read_ab(0, 1)
                    fx.rocdl.sched_barrier(0)
                    au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu0, wm16, 2, 0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                else:
                    a0, bg0, bu0 = read_ab(0, 0)
                    a1, bg1, bu1 = read_ab(0, 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                if const_expr(has_next):
                    va_n0 = load_a_vmem(p_nxt0)
                    vb_n0 = load_b_u4(p_nxt0)
                if const_expr(do_dq):
                    fx.rocdl.sched_barrier(0)
                    ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg1, wm16, 2, 1)
                    au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu1, wm16, 2, 1)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dg_cur, du_cur = mfma_gu_burst(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, True)
                fx.rocdl.s_setprio(0)

                # ==== Panel 1 ====
                if const_expr(has_next):
                    store_a_lds(0, va_n0)
                    unpack_store_b_u4(0, vb_n0)
                store_ws_lds(ws_raw, ws_wr_lds)
                fx.rocdl.sched_barrier(0)
                a2, bg2, bu2 = read_ab(1, 0)
                a3, bg3, bu3 = read_ab(1, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                if const_expr(has_next):
                    ws_nxt = load_ws_raw(g_nxt)
                    va_n1 = load_a_vmem(p_nxt1)
                    vb_n1 = load_b_u4(p_nxt1)
                wsg0_nxt = read_ws_gu(ws_wr_lds, 0, 0)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dg_cur, du_cur = mfma_gu_burst(a2, bg2, bu2, a3, bg3, bu3, dg_cur, du_cur, False)
                fx.rocdl.s_setprio(0)

                return (
                    dg_cur,
                    du_cur,
                    ag,
                    au,
                    ws_nxt if const_expr(has_next) else ws_raw,
                    wsg0_nxt,
                    ws_wr_lds,
                    ws_rd_lds,
                    va_n1 if const_expr(has_next) else va_p1,
                    vb_n1 if const_expr(has_next) else vb_p1,
                )

            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                a0, bg0, bu0 = read_ab(0, 0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg0_pre, wm16, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                a1, bg1, bu1 = read_ab(0, 1)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu0, wm16, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                a0, bg0, bu0 = read_ab(0, 0)
                a1, bg1, bu1 = read_ab(0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_stage_i8(0, p_nxt0)

            if const_expr(do_dq):
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg1, wm16, 2, 1)
                au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu1, wm16, 2, 1)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg_cur, du_cur = mfma_gu_burst(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, True)
            fx.rocdl.s_setprio(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== Panel 1 ====
            a2, bg2, bu2 = read_ab(1, 0)
            a3, bg3, bu3 = read_ab(1, 1)
            store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_stage_i8(1, p_nxt1)

            wsg0_nxt = read_ws_gu(ws_wr_lds, 0, 0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg_cur, du_cur = mfma_gu_burst(a2, bg2, bu2, a3, bg3, bu3, dg_cur, du_cur, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

            return (
                dg_cur,
                du_cur,
                ag,
                au,
                ws_nxt if const_expr(has_next) else ws_raw,
                wsg0_nxt,
                ws_wr_lds,
                ws_rd_lds,
                [],
                [],
            )

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur = group_step_4w(
            i32(0), True, True,
            [bias_init] * n_acc_h, [bias_init] * n_acc_h,
            [zero_v4f] * n_acc_h, [zero_v4f] * n_acc_h,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0, va_init, vb_init,
        )

        def _pk(dg_l, du_l, ag_l, au_l, w_v, w0_v, wrd, wwr, va_l, vb_l):
            if const_expr(is_u4):
                vals = (*dg_l, *du_l, *ag_l, *au_l, w_v, w0_v, wrd, wwr, *va_l, *vb_l)
            else:
                vals = (*dg_l, *du_l, *ag_l, *au_l, w_v, w0_v, wrd, wwr)
            return [fx.as_ir_value(v) for v in vals]

        def _upk(vals):
            n = n_acc_h
            dg_l = list(vals[0:n])
            du_l = list(vals[n : 2 * n])
            ag_l = list(vals[2 * n : 3 * n])
            au_l = list(vals[3 * n : 4 * n])
            off = 4 * n
            w_v = i32(vals[off])
            w0_v = vals[off + 1]
            wrd = f.uniform_i32(i32(vals[off + 2]))
            wwr = f.uniform_i32(i32(vals[off + 3]))
            if const_expr(is_u4):
                va_l = list(vals[off + 4 : off + 4 + m32_cnt])
                vb_l = list(vals[off + 4 + m32_cnt :])
                return dg_l, du_l, ag_l, au_l, w_v, w0_v, wrd, wwr, va_l, vb_l
            return dg_l, du_l, ag_l, au_l, w_v, w0_v, wrd, wwr, [], []

        if const_expr(groups_total > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_total - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                st = _upk(list(loop.inner_iter_args))
                st = group_step_4w(iv, False, True, *st)
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur = _upk(list(loop.results))

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur = group_step_4w(
            i32(groups_total - 1), False, False,
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds, va_cur, vb_cur,
        )

        wsu0_f = read_ws_gu(ws_rd_lds, 1, 0)
        wsg1_f = read_ws_gu(ws_rd_lds, 0, 1)
        wsu1_f = read_ws_gu(ws_rd_lds, 1, 1)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        ag = _dequant_col_v5(f, fx, Vec, dg, ag, wsg0_pre, wm16, 2, 0)
        au = _dequant_col_v5(f, fx, Vec, du, au, wsu0_f, wm16, 2, 0)
        ag = _dequant_col_v5(f, fx, Vec, dg, ag, wsg1_f, wm16, 2, 1)
        au = _dequant_col_v5(f, fx, Vec, du, au, wsu1_f, wm16, 2, 1)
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
        ag, au = _offset_corr_bf16x2_gu_v5(
            f, fx, wm16=wm16, wn16_half=2, groups_total=groups_total,
            sx_buf=sx_buf, cg_buf=cg_buf, cu_buf=cu_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m,
            r16=r16, q4=q4, lane_x16=lane_x16,
            ag_init=ag, au_init=au, four_term=four_term_off,
        )
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_swiglu_v5(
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

    launch.compile_hints["waves_per_eu"] = target_wpe
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Builder 3A (Architecture 5B): 8-Wave 4-Barrier `burst32` Standalone GEMM
# (`128x256_2x4w` & `256x128_4x2w`, `sk=1,2,3`, 512-cycle bursts!)
# ---------------------------------------------------------------------------


@functools.cache
def build_v5_gemm_8w_burst32(
    c: V5GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """8-wave (`128x256_2x4w` or `256x128_4x2w`, `148 KiB` LDS) 4-barrier `32-MFMA`
    (`512`-cycle) super-burst GEMM with `m0` dequant, pipelined `sx` offset, and `sk=1,2,3`."""
    assert c.waves == 8 and c.b_mode == "i8" and c.k % GROUP == 0
    assert (c.bm, c.bn, c.mw, c.nw) in ((128, 256, 2, 4), (256, 128, 4, 2))
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0 and (groups_total // c.sk) >= 2
    groups_local = groups_total // c.sk

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16, wn16 = 4, 4
    n_acc = 16
    m32_cnt = c.bm // 32
    n32_cnt = c.bn // 32
    n_a_dma = m32_cnt // 2
    n_b_dma = n32_cnt // 2

    a_stage_bytes = m32_cnt * 4096
    b_stage_bytes = n32_cnt * 4096
    stage_bytes = a_stage_bytes + b_stage_bytes  # 48 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B
    ws_off = 3 * stage_bytes  # 144 KiB
    smem_bytes = ws_off + 8 * ws_wave_stride  # 148 KiB <= 160 KiB!

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v5_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_cols", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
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
        g_base = f.uniform_i32(split_id * i32(groups_local)) if const_expr(c.sk > 1) else i32(0)
        g_start = _xcd_g_start(f, fx, wg, groups_local, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )
        n32_total = f.uniform_i32(n_cols.shrui(i32(5)))
        b_n32_base = f.uniform_i32(n_block * i32(n32_cnt))
        n32_rem = f.uniform_i32(n32_total - b_n32_base)
        n32_live = f.uniform_i32(
            (n32_rem < i32(n32_cnt)).select(
                (n32_rem > i32(0)).select(n32_rem, i32(0)), i32(n32_cnt)
            )
        )

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(p_qw + i64(b_n32_base) * i64(32 * c.k), n32_live * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            n32_live * i32(groups_total * 128),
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

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_rd_st = [
            f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(2 * 4096)) + a_rd_lane
            for st in range_constexpr(3)
        ]
        b_rd_st = [
            f.uniform_i32(smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(2 * 4096))
            + a_rd_lane
            for st in range_constexpr(3)
        ]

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
            a_base = a_rd_st[st_idx]
            b_base = b_rd_st[st_idx]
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
            f.lds_store_f32(
                f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)), lds_slot, ws_st_off
            )

        def read_ws_col(lds_slot, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_k128_burst32(a0, b0, a1, b1, dots_in, rst0: bool):
            out_d = list(dots_in)
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(
                        b0[ni], a0[mi], bias_init if const_expr(rst0) else out_d[idx]
                    )
            for ni in range_constexpr(4):
                for mi in range_constexpr(4):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(b1[ni], a1[mi], out_d[idx])
            return out_d

        def _g_abs(g_lin):
            return f.uniform_i32(g_base + _rot_group(f, fx, g_lin, g_start, groups_local, c.k_rot))

        g0 = _g_abs(i32(0))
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
            g_lin, st0: int, is_first: bool, has_next: bool,
            dots_in, acc, ws_raw, ws0_pre, ws_rd_lds, ws_wr_lds,
        ):
            st1 = (st0 + 1) % 3
            st2 = (st0 + 2) % 3
            g_nxt = _g_abs(g_lin + i32(1))
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = not is_first

            # ==== [MEM 0] ====
            if const_expr(has_next):
                dma_panel(st2, p_nxt0)
                fx.rocdl.sched_barrier(0)
            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws1 = read_ws_col(ws_rd_lds, 1)
                a0, b0 = read_ab_k64(st0, 0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws0_pre, 4, 4, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws2 = read_ws_col(ws_rd_lds, 2)
                ws3 = read_ws_col(ws_rd_lds, 3)
                a1, b1 = read_ab_k64(st0, 1)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws1, 4, 4, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws2, 4, 4, 2)
                acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws3, 4, 4, 3)
            else:
                a0, b0 = read_ab_k64(st0, 0)
                a1, b1 = read_ab_k64(st0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 0]: 32 pure back-to-back MFMAs ====
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k128_burst32(a0, b0, a1, b1, dots_in, True)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MEM 1] ====
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_panel(st0, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, b2 = read_ab_k64(st1, 0)
            a3, b3 = read_ab_k64(st1, 1)
            store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            fx.rocdl.sched_barrier(0)
            ws0_nxt = read_ws_col(ws_wr_lds, 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # ==== [MFMA 1]: 32 pure back-to-back MFMAs ====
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
                dots_cur, acc,
                ws_nxt if const_expr(has_next) else ws_raw,
                ws0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_burst32(
            i32(0), 0, True, True, [bias_init] * n_acc, [zero_v4f] * n_acc,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        rem_g = groups_local - 1
        body_triples = (rem_g - 1) // 3
        tail_g = rem_g - body_triples * 3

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

        ws_f1 = read_ws_col(ws_rd_lds, 1)
        ws_f2 = read_ws_col(ws_rd_lds, 2)
        ws_f3 = read_ws_col(ws_rd_lds, 3)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        for ni, w_col in enumerate((ws0_pre, ws_f1, ws_f2, ws_f3)):
            acc = _dequant_col_v5(f, fx, Vec, dots, acc, w_col, 4, 4, ni)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        n16_blk = c.bn // 16
        n16_total = f.uniform_i32(n_cols.shrui(i32(4)))
        c_n16_base = f.uniform_i32(n_block * i32(n16_blk))
        n16_rem = f.uniform_i32(n16_total - c_n16_base)
        n16_live = f.uniform_i32(
            (n16_rem < i32(n16_blk)).select(
                (n16_rem > i32(0)).select(n16_rem, i32(0)), i32(n16_blk)
            )
        )
        c_buf = f.make_rsrc(
            p_c + i64(c_n16_base) * i64(g_chunks * 2048),
            n16_live * i32(g_chunks * 2048),
        )
        if const_expr(c.sk == 1):
            acc = _offset_corr_bf16x2_gemm_v5(
                f, fx, wm16=4, wn16=4, groups_total=groups_total,
                sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                acc_init=acc, four_term=False, wrong_offset=wrong_offset,
            )
        else:
            if_s0 = scf.IfOp(
                fx.as_ir_value(split_id == i32(0)), [T.vec(4, T.f32)] * n_acc, has_else=True
            )
            with f.InsertionPoint(if_s0.then_block):
                a_t = _offset_corr_bf16x2_gemm_v5(
                    f, fx, wm16=4, wn16=4, groups_total=groups_total,
                    sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                    rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                    acc_init=acc, four_term=False, wrong_offset=wrong_offset,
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
# Builder 3B (Architecture 5B): 8-Wave Wide-M `192x256` 3-Prefetch `BK=64` Ring
# (with full `sk=1,2,3` -> `234` WGs = 91.4% of 256 CUs in 1 wave @ `dn M=512 sk3`!)
# ---------------------------------------------------------------------------


@functools.cache
def build_v5_gemm_8w_k64_wide(
    c: V5GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """8-wave (`160x256` 4-stage 3-prefetch `108 KiB` OR `192x256` 3-stage `152 KiB`
    w/ 8-tile wave-private LDS `acc` stash -> `0` spills!) `BK=64` wide ring GEMM
    with full `sk=1,2,3` and pipelined `sx` offset."""
    assert c.mw == 2 and c.nw == 4 and c.bm in (160, 192) and c.bn == 256 and c.b_mode == "i8"
    groups_total = c.k // GROUP
    assert c.k % GROUP == 0 and groups_total % c.sk == 0 and (groups_total // c.sk) >= 2
    groups_local = groups_total // c.sk

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16, wn16 = c.bm // 32, 4  # 5 or 6
    n_acc = wm16 * wn16  # 20 or 24
    m32_cnt = c.bm // 32  # 5 or 6
    n32_cnt = 8
    is_160 = c.bm == 160
    is_192 = c.bm == 192
    n_acc_reg = 12 if is_192 else n_acc  # 192x256 keeps mi=0..2 in VGPRs, mi=3..5 in LDS!

    a_stage_bytes = m32_cnt * 2048  # 10 or 12 KiB
    b_stage_bytes = n32_cnt * 2048  # 16 KiB
    stage_bytes = a_stage_bytes + b_stage_bytes  # 26 or 28 KiB
    n_stages = 2 if is_192 else 4
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes  # 512 B
    ws_off = n_stages * stage_bytes  # 56 or 104 KiB
    acc_lds_off = ws_off + 8 * ws_wave_stride  # 60 or 108 KiB
    smem_bytes = acc_lds_off + (12 * 8192 if is_192 else 0)  # 156 or 108 KiB <= 160 KiB!

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v5_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_cols", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)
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
        g_base = f.uniform_i32(split_id * i32(groups_local)) if const_expr(c.sk > 1) else i32(0)
        g_start = _xcd_g_start(f, fx, wg, groups_local, c.k_rot)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(256))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32(
            (rem_m < i32(c.bm)).select(
                (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
            )
        )
        n32_total = f.uniform_i32(n_cols.shrui(i32(5)))
        b_n32_base = f.uniform_i32(n_block * i32(8))
        n32_rem = f.uniform_i32(n32_total - b_n32_base)
        n32_live = f.uniform_i32(
            (n32_rem < i32(8)).select(
                (n32_rem > i32(0)).select(n32_rem, i32(0)), i32(8)
            )
        )

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        b_buf = f.make_rsrc(p_qw + i64(b_n32_base) * i64(32 * c.k), n32_live * i32(32 * c.k))
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            n32_live * i32(groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_1 = f.uniform_i32(lds_ws_0 + i32(ws_slot_bytes))
        oob = i32(_OOB_SENTINEL)

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        if const_expr(is_192):
            lds_acc_lane = f.uniform_i32(smem + i32(acc_lds_off) + wave * i32(12288)) + lane * i32(16)
            for si in range_constexpr(12):
                f.lds_store_v4i32(zero_v4f, lds_acc_lane, i32(si * 1024))
            fx.rocdl.s_waitcnt(lgkmcnt=0)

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
        b1_lds_rel = f.uniform_i32(b0_lds_rel + i32(4 * 2048))

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        if const_expr(is_160):
            a_even_u = f.uniform_i32(smem + wave_m * i32(4352))
            a_odd_u = f.uniform_i32(smem + i32(256) + wave_m * i32(5888))
            a_even_h = [
                f.uniform_i32(a_even_u + i32(hs * 2 * stage_bytes)) + a_rd_lane
                for hs in range_constexpr(2)
            ]
            a_odd_h = [
                f.uniform_i32(a_odd_u + i32(hs * 2 * stage_bytes)) + a_rd_lane
                for hs in range_constexpr(2)
            ]
            b_rd_h = [
                f.uniform_i32(smem + i32(hs * 2 * stage_bytes + a_stage_bytes) + wave_n * i32(4096))
                + a_rd_lane
                for hs in range_constexpr(2)
            ]
        else:
            a_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(3 * 2048)) + a_rd_lane
                for st in range_constexpr(2)
            ]
            b_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(4096))
                + a_rd_lane
                for st in range_constexpr(2)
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
            if const_expr(is_160):
                st_sub = (st_idx & 1) * stage_bytes
                hs = st_idx >> 1
                a_ops = [
                    f.lds_load_v4i32(
                        a_even_h[hs] if (mi & 1) == 0 else a_odd_h[hs],
                        i32(st_sub + (mi >> 1) * 2048),
                    )
                    for mi in range_constexpr(5)
                ]
                base_b = b_rd_h[hs]
                b_ops = [
                    f.lds_load_v4i32(base_b, i32(st_sub + (ni >> 1) * 2048 + (ni & 1) * 256))
                    for ni in range_constexpr(4)
                ]
                return a_ops, b_ops
            base_a = a_rd_st[st_idx]
            base_b = b_rd_st[st_idx]
            a_ops = [
                f.lds_load_v4i32(base_a, i32((mi >> 1) * 2048 + (mi & 1) * 256))
                for mi in range_constexpr(6)
            ]
            b_ops = [
                f.lds_load_v4i32(base_b, i32((ni >> 1) * 2048 + (ni & 1) * 256))
                for ni in range_constexpr(4)
            ]
            return a_ops, b_ops

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(
                f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)), lds_slot, ws_st_off
            )

        def read_ws_col(lds_slot, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(ni * 64))

        def mfma_k64_pure(a_ops, b_ops, dots_in, rst: bool):
            out_d = list(dots_in)
            for ni in range_constexpr(4):
                for mi in range_constexpr(wm16):
                    idx = mi * 4 + ni
                    out_d[idx] = f.mfma16_i8(
                        b_ops[ni], a_ops[mi], bias_init if const_expr(rst) else out_d[idx]
                    )
            return out_d

        def _dequant_all_cols(dots_in, acc_in, ws0_v, ws1_v, ws2_v, ws3_v):
            acc_o = acc_in
            for ni, w_v in ((0, ws0_v), (1, ws1_v), (2, ws2_v), (3, ws3_v)):
                if const_expr(is_192):
                    acc_o = _dequant_col_v5_split_lds(
                        f, fx, Vec, dots_in, acc_o, lds_acc_lane, w_v, 4, ni, ni, 4 + ni, 8 + ni
                    )
                else:
                    acc_o = _dequant_col_v5(f, fx, Vec, dots_in, acc_o, w_v, 5, 4, ni)
            return acc_o

        def _g_abs(g_lin):
            return f.uniform_i32(g_base + _rot_group(f, fx, g_lin, g_start, groups_local, c.k_rot))

        g0 = _g_abs(i32(0))
        k0_base = f.uniform_i32(g0 << i32(2))
        ws0_raw = load_ws_raw(g0)
        dma_k64(0, k0_base)
        dma_k64(1, f.uniform_i32(k0_base + i32(1)))
        if const_expr(is_160):
            dma_k64(2, f.uniform_i32(k0_base + i32(2)))
            rocdl.wait_asyncmark(2)
        else:
            rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            if const_expr(is_160):
                st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
                with f.InsertionPoint(st_if.then_block):
                    fx.rocdl.s_barrier()
                    scf.YieldOp([])

        def group_step_k64(
            g_lin, st0: int, is_first: bool, has_next: bool,
            dots_in, acc, ws_raw, ws0_pre, ws_rd_lds, ws_wr_lds,
        ):
            g_cur = _g_abs(g_lin)
            g_nxt = _g_abs(g_lin + i32(1))
            k_cur = f.uniform_i32(g_cur << i32(2))
            k_nxt = f.uniform_i32(g_nxt << i32(2))
            do_dq = not is_first

            if const_expr(is_160):
                # 4-stage 3-prefetch (`160x256`)
                if const_expr(has_next):
                    ws_nxt = load_ws_raw(g_nxt)
                dma_k64(3, f.uniform_i32(k_cur + i32(3)))
                if const_expr(do_dq):
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    ws1 = read_ws_col(ws_rd_lds, 1)
                    ws2 = read_ws_col(ws_rd_lds, 2)
                    ws3 = read_ws_col(ws_rd_lds, 3)
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws0_pre, 5, 4, 0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws1, 5, 4, 1)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws2, 5, 4, 2)
                    acc = _dequant_col_v5(f, fx, Vec, dots_in, acc, ws3, 5, 4, 3)
                    fx.rocdl.sched_barrier(0)
                a0, b0 = read_ab_k64(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.wait_asyncmark(2)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dots_cur = mfma_k64_pure(a0, b0, dots_in, True)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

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

                if const_expr(has_next):
                    dma_k64(2, f.uniform_i32(k_nxt + i32(2)))
                a3, b3 = read_ab_k64(3)
                store_ws_lds(ws_raw, ws_wr_lds)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(has_next):
                    rocdl.wait_asyncmark(2)
                fx.rocdl.sched_barrier(0)
                ws0_nxt = read_ws_col(ws_wr_lds, 0)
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
                    ws_nxt if const_expr(has_next) else ws_raw,
                    ws0_nxt, ws_wr_lds, ws_rd_lds,
                )

            # 2-stage in-sync ring (`192x256`, 12-tile LDS acc stash -> 156 KiB, `0` spills!)
            # k_sub = 0: dequant prev group (1 col at a time), read st=0, DMA st=0 = k_cur+2, mfma(a0,b0), wait st=1
            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                acc = _dequant_col_v5_split_lds(
                    f, fx, Vec, dots_in, acc, lds_acc_lane, ws0_pre, 4, 0, 0, 4, 8
                )
                for ni in range_constexpr(1, 4):
                    wsi = read_ws_col(ws_rd_lds, ni)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_v5_split_lds(
                        f, fx, Vec, dots_in, acc, lds_acc_lane, wsi, 4, ni, ni, 4 + ni, 8 + ni
                    )
                fx.rocdl.sched_barrier(0)
            a0, b0 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            dma_k64(0, f.uniform_i32(k_cur + i32(2)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a0, b0, dots_in, True)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 1: read st=1, DMA st=1 = k_cur+3, mfma(a1,b1), wait st=0
            a1, b1 = read_ab_k64(1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            dma_k64(1, f.uniform_i32(k_cur + i32(3)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a1, b1, dots_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 2: read st=0, load ws_nxt + DMA st=0 = k_nxt+0, mfma(a2,b2), wait st=1
            a2, b2 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_k64(0, k_nxt)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a2, b2, dots_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 3: read st=1 + store ws_raw, DMA st=1 = k_nxt+1, read ws0_nxt, mfma(a3,b3), wait st=0
            a3, b3 = read_ab_k64(1)
            store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                dma_k64(1, f.uniform_i32(k_nxt + i32(1)))
            ws0_nxt = read_ws_col(ws_wr_lds, 0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dots_cur = mfma_k64_pure(a3, b3, dots_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

            return (
                dots_cur, acc,
                ws_nxt if const_expr(has_next) else ws_raw,
                ws0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(0), 0, True, True, [bias_init] * n_acc, [zero_v4f] * n_acc_reg,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        def _pk(d_l, a_l, w_v, w0_v, wrd, wwr):
            return [fx.as_ir_value(v) for v in (*d_l, *a_l, w_v, w0_v, wrd, wwr)]

        def _upk(vals):
            return (
                list(vals[:n_acc]),
                list(vals[n_acc : n_acc + n_acc_reg]),
                i32(vals[n_acc + n_acc_reg]),
                vals[n_acc + n_acc_reg + 1],
                f.uniform_i32(i32(vals[n_acc + n_acc_reg + 2])),
                f.uniform_i32(i32(vals[n_acc + n_acc_reg + 3])),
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
                st = group_step_k64(iv, 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(groups_local - 1), 0, False, False, dots, acc, ws_cur, ws0_pre, ws_rd_lds, ws_wr_lds
        )

        if const_expr(is_160 and not inject_race):
            en_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(en_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])
        fx.rocdl.sched_barrier(0)

        ws_f1 = read_ws_col(ws_rd_lds, 1)
        ws_f2 = read_ws_col(ws_rd_lds, 2)
        ws_f3 = read_ws_col(ws_rd_lds, 3)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        acc = _dequant_all_cols(dots, acc, ws0_pre, ws_f1, ws_f2, ws_f3)
        if const_expr(is_192):
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            acc_tail = [f.lds_load_v4f32(lds_acc_lane, i32(si * 1024)) for si in range_constexpr(12)]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            acc = list(acc) + acc_tail
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        n16_total = f.uniform_i32(n_cols.shrui(i32(4)))
        c_n16_base = f.uniform_i32(n_block * i32(16))
        n16_rem = f.uniform_i32(n16_total - c_n16_base)
        n16_live = f.uniform_i32(
            (n16_rem < i32(16)).select(
                (n16_rem > i32(0)).select(n16_rem, i32(0)), i32(16)
            )
        )
        c_buf = f.make_rsrc(
            p_c + i64(c_n16_base) * i64(g_chunks * 2048),
            n16_live * i32(g_chunks * 2048),
        )
        if const_expr(c.sk == 1):
            acc = _offset_corr_bf16x2_gemm_v5(
                f, fx, wm16=wm16, wn16=4, groups_total=groups_total,
                sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                acc_init=acc, four_term=False, wrong_offset=wrong_offset,
            )
        else:
            if_s0 = scf.IfOp(
                fx.as_ir_value(split_id == i32(0)), [T.vec(4, T.f32)] * n_acc, has_else=True
            )
            with f.InsertionPoint(if_s0.then_block):
                a_t = _offset_corr_bf16x2_gemm_v5(
                    f, fx, wm16=wm16, wn16=4, groups_total=groups_total,
                    sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                    rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                    acc_init=acc, four_term=False, wrong_offset=wrong_offset,
                )
                scf.YieldOp([fx.as_ir_value(v) for v in a_t])
            with f.InsertionPoint(if_s0.else_block):
                scf.YieldOp([fx.as_ir_value(v) for v in acc])
            acc = list(if_s0.results)
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_16x16_gemm_fast(
            f, fx, Vec, acc, sk=c.sk, wm16=wm16, wn16=4, wave=wave,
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
# Builder 4A (Architecture 5B): 8-Wave 4-Barrier `burst32` Fused SwiGLU
# (`128x128h_2x4w` & `256x64h_4x2w`, `148 KiB` LDS, fast `v_exp_f32`!)
# ---------------------------------------------------------------------------


@functools.cache
def build_v5_swiglu_8w_burst32(
    c: V5SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """8-wave (`128x128h_2x4w` or `256x64h_4x2w`, `148 KiB` LDS) 4-barrier `32-MFMA`
    (`512`-cycle) super-burst Fused SwiGLU with fast 1-ins `v_exp_f32` & pipelined `sx`."""
    assert c.waves == 8 and c.b_mode == "i8" and c.k % GROUP == 0
    assert (c.bm, c.bn_half, c.mw, c.nw) in ((128, 128, 2, 4), (256, 64, 4, 2))
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16, wn16_h = 4, 2
    n_acc_h = 8
    m32_cnt = c.bm // 32
    nh32_cnt = c.bn_half // 32
    n_a_dma = m32_cnt // 2
    n_bh_dma = nh32_cnt // 2

    a_stage_bytes = m32_cnt * 4096
    b_half_bytes = nh32_cnt * 4096
    stage_bytes = a_stage_bytes + 2 * b_half_bytes  # 48 KiB
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes
    ws_off = 3 * stage_bytes  # 144 KiB
    smem_bytes = ws_off + 8 * ws_wave_stride  # 148 KiB

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v5_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_half", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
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

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_rd_st = [
            f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(2 * 4096)) + a_rd_lane
            for st in range_constexpr(3)
        ]
        bg_rd_st = [
            f.uniform_i32(smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(4096))
            + a_rd_lane
            for st in range_constexpr(3)
        ]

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
            a_base = a_rd_st[st_idx]
            b_base = bg_rd_st[st_idx]
            koff = k64_in_p * 2048
            a_ops = [
                f.lds_load_v4i32(a_base, i32(koff + (mi >> 1) * 4096 + (mi & 1) * 256))
                for mi in range_constexpr(4)
            ]
            bg = [f.lds_load_v4i32(b_base, i32(koff + ni * 256)) for ni in range_constexpr(2)]
            bu = [
                f.lds_load_v4i32(b_base, i32(koff + b_half_bytes + ni * 256))
                for ni in range_constexpr(2)
            ]
            return a_ops, bg, bu

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(
                f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)), lds_slot, ws_st_off
            )

        def read_ws_gu(lds_slot, is_up: int, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(is_up * 128 + ni * 64))

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        def mfma_gu_burst32(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, rst0: bool):
            odg, odu = list(dg_in), list(du_in)
            for ni in range_constexpr(2):
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(
                        bg0[ni], a0[mi], bias_init if const_expr(rst0) else odg[idx]
                    )
                for mi in range_constexpr(4):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(
                        bu0[ni], a0[mi], bias_init if const_expr(rst0) else odu[idx]
                    )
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
            g_lin, st0: int, is_first: bool, has_next: bool,
            dg_in, du_in, ag, au, ws_raw, wsg0_pre, ws_rd_lds, ws_wr_lds,
        ):
            st1 = (st0 + 1) % 3
            st2 = (st0 + 2) % 3
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            p_nxt0 = f.uniform_i32(g_nxt << i32(1))
            p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))
            do_dq = not is_first

            # [MEM 0]
            if const_expr(has_next):
                dma_panel(st2, p_nxt0)
                fx.rocdl.sched_barrier(0)
            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                a0, bg0, bu0 = read_ab_k64(st0, 0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg0_pre, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                a1, bg1, bu1 = read_ab_k64(st0, 1)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu0, 4, 2, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg1, 4, 2, 1)
                au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu1, 4, 2, 1)
            else:
                a0, bg0, bu0 = read_ab_k64(st0, 0)
                a1, bg1, bu1 = read_ab_k64(st0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # [MFMA 0]
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_burst32(a0, bg0, bu0, a1, bg1, bu1, dg_in, du_in, True)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # [MEM 1]
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_panel(st0, p_nxt1)
                fx.rocdl.sched_barrier(0)
            a2, bg2, bu2 = read_ab_k64(st1, 0)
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

            # [MFMA 1]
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
                ws_nxt if const_expr(has_next) else ws_raw,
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
        ag = _dequant_col_v5(f, fx, Vec, dg, ag, wsg0_pre, 4, 2, 0)
        au = _dequant_col_v5(f, fx, Vec, du, au, wsu0_f, 4, 2, 0)
        ag = _dequant_col_v5(f, fx, Vec, dg, ag, wsg1_f, 4, 2, 1)
        au = _dequant_col_v5(f, fx, Vec, du, au, wsu1_f, 4, 2, 1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4), tile_m_live * i32(groups_total * 4)
        )
        g_chunks = (groups_total + 31) // 32
        half_n16_total = f.uniform_i32(n_half.shrui(i32(4)))
        n16_h_blk = c.bn_half // 16
        c_n16_g = f.uniform_i32(n_block * i32(n16_h_blk))
        c_n16_u = f.uniform_i32(c_n16_g + half_n16_total)
        cg_buf = f.make_rsrc(
            p_c + i64(c_n16_g) * i64(g_chunks * 2048), i32(n16_h_blk * g_chunks * 2048)
        )
        cu_buf = f.make_rsrc(
            p_c + i64(c_n16_u) * i64(g_chunks * 2048), i32(n16_h_blk * g_chunks * 2048)
        )
        ag, au = _offset_corr_bf16x2_gu_v5(
            f, fx, wm16=4, wn16_half=2, groups_total=groups_total,
            sx_buf=sx_buf, cg_buf=cg_buf, cu_buf=cu_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m,
            r16=r16, q4=q4, lane_x16=lane * i32(16),
            ag_init=ag, au_init=au, four_term=False,
        )
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_swiglu_v5(
            f, fx, Vec, ag, au, wm16=4, wn16_half=2, wave=wave,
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
# Builder 4B (Architecture 5B): 8-Wave Zero-Wave-Tail Wide-M `192x128h` & `160x128h`
# 3-Prefetch `BK=64` Ring Fused SwiGLU (`468` WGs = `2` WAVES @ `gu M=512`!!)
# ---------------------------------------------------------------------------


@functools.cache
def build_v5_swiglu_8w_k64_wide(
    c: V5SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """8-wave (`160x128h` 4-stage 3-prefetch `108 KiB` OR `192x128h` 3-stage `152 KiB`
    w/ 8-tile wave-private LDS `acc` stash -> `0` spills!) `BK=64` wide ring Fused SwiGLU.
    At `M=512`, `192x128h` launches `468` WGs = `1.83 -> 2` waves (vs `128x128h`'s `3` waves!)."""
    assert c.mw == 2 and c.nw == 4 and c.bn_half == 128 and c.bm in (160, 192)
    assert c.b_mode == "i8" and c.k % GROUP == 0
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
    is_192 = c.bm == 192
    n_acc_h_reg = 6 if is_192 else n_acc_h  # 192x128h keeps mi=0..2 in VGPRs, mi=3..5 in LDS!

    a_stage_bytes = m32_cnt * 2048  # 10 or 12 KiB
    b_half_bytes = 4 * 2048  # 8 KiB
    stage_bytes = a_stage_bytes + 2 * b_half_bytes  # 26 or 28 KiB
    n_stages = 2 if is_192 else 4
    ws_slot_bytes = 256
    ws_wave_stride = 2 * ws_slot_bytes
    ws_off = n_stages * stage_bytes  # 56 or 104 KiB
    acc_lds_off = ws_off + 8 * ws_wave_stride  # 60 or 108 KiB
    smem_bytes = acc_lds_off + (12 * 8192 if is_192 else 0)  # 156 or 108 KiB <= 160 KiB!

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v5_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
        "m_rows", "n_half", "m_blocks", "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        p_c: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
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

        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
        bias_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))

        if const_expr(is_192):
            lds_acc_lane = f.uniform_i32(smem + i32(acc_lds_off) + wave * i32(12288)) + lane * i32(16)
            for si in range_constexpr(12):
                f.lds_store_v4i32(zero_v4f, lds_acc_lane, i32(si * 1024))
            fx.rocdl.s_waitcnt(lgkmcnt=0)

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

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        if const_expr(is_160):
            a_even_u = f.uniform_i32(smem + wave_m * i32(4352))
            a_odd_u = f.uniform_i32(smem + i32(256) + wave_m * i32(5888))
            a_even_h = [
                f.uniform_i32(a_even_u + i32(hs * 2 * stage_bytes)) + a_rd_lane
                for hs in range_constexpr(2)
            ]
            a_odd_h = [
                f.uniform_i32(a_odd_u + i32(hs * 2 * stage_bytes)) + a_rd_lane
                for hs in range_constexpr(2)
            ]
            bg_rd_h = [
                f.uniform_i32(smem + i32(hs * 2 * stage_bytes + a_stage_bytes) + wave_n * i32(2048))
                + a_rd_lane
                for hs in range_constexpr(2)
            ]
        else:
            a_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes) + wave_m * i32(3 * 2048)) + a_rd_lane
                for st in range_constexpr(2)
            ]
            bg_rd_st = [
                f.uniform_i32(smem + i32(st * stage_bytes + a_stage_bytes) + wave_n * i32(2048))
                + a_rd_lane
                for st in range_constexpr(2)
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
            if const_expr(is_160):
                st_sub = (st_idx & 1) * stage_bytes
                hs = st_idx >> 1
                a_ops = [
                    f.lds_load_v4i32(
                        a_even_h[hs] if (mi & 1) == 0 else a_odd_h[hs],
                        i32(st_sub + (mi >> 1) * 2048),
                    )
                    for mi in range_constexpr(5)
                ]
                base_b = bg_rd_h[hs]
                bg = [f.lds_load_v4i32(base_b, i32(st_sub + ni * 256)) for ni in range_constexpr(2)]
                bu = [
                    f.lds_load_v4i32(base_b, i32(st_sub + b_half_bytes + ni * 256))
                    for ni in range_constexpr(2)
                ]
                return a_ops, bg, bu
            base_a = a_rd_st[st_idx]
            base_b = bg_rd_st[st_idx]
            a_ops = [
                f.lds_load_v4i32(base_a, i32((mi >> 1) * 2048 + (mi & 1) * 256))
                for mi in range_constexpr(6)
            ]
            bg = [f.lds_load_v4i32(base_b, i32(ni * 256)) for ni in range_constexpr(2)]
            bu = [f.lds_load_v4i32(base_b, i32(b_half_bytes + ni * 256)) for ni in range_constexpr(2)]
            return a_ops, bg, bu

        def load_ws_raw(g_abs):
            return f.buf_load_i32(
                ws_buf, ws_voff, f.uniform_i32(ws_wave_soff + g_abs * i32(128)), 0
            )

        def store_ws_lds(ws_raw, lds_slot):
            f.lds_store_f32(
                f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)), lds_slot, ws_st_off
            )

        def read_ws_gu(lds_slot, is_up: int, ni: int):
            return f.lds_load_v4f32(lds_slot, q4x16 + i32(is_up * 128 + ni * 64))

        def mfma_gu_pure(a_ops, bg, bu, dg_in, du_in, rst: bool):
            odg, odu = list(dg_in), list(du_in)
            for ni in range_constexpr(2):
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odg[idx] = f.mfma16_i8(
                        bg[ni], a_ops[mi], bias_init if const_expr(rst) else odg[idx]
                    )
                for mi in range_constexpr(wm16):
                    idx = mi * 2 + ni
                    odu[idx] = f.mfma16_i8(
                        bu[ni], a_ops[mi], bias_init if const_expr(rst) else odu[idx]
                    )
            return odg, odu

        g0 = _rot_group(f, fx, i32(0), g_start, groups_total, c.k_rot)
        k0_base = f.uniform_i32(g0 << i32(2))
        ws0_raw = load_ws_raw(g0)
        dma_k64(0, k0_base)
        dma_k64(1, f.uniform_i32(k0_base + i32(1)))
        if const_expr(is_160):
            dma_k64(2, f.uniform_i32(k0_base + i32(2)))
            rocdl.wait_asyncmark(2)
        else:
            rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            if const_expr(is_160):
                st_if = scf.IfOp(fx.as_ir_value(wg_half == i32(1)), [], has_else=False)
                with f.InsertionPoint(st_if.then_block):
                    fx.rocdl.s_barrier()
                    scf.YieldOp([])

        def group_step_k64(
            g_lin, st0: int, is_first: bool, has_next: bool,
            dg_in, du_in, ag, au, ws_raw, wsg0_pre, ws_rd_lds, ws_wr_lds,
        ):
            g_cur = _rot_group(f, fx, g_lin, g_start, groups_total, c.k_rot)
            g_nxt = _rot_group(f, fx, g_lin + i32(1), g_start, groups_total, c.k_rot)
            k_cur = f.uniform_i32(g_cur << i32(2))
            k_nxt = f.uniform_i32(g_nxt << i32(2))
            do_dq = not is_first

            if const_expr(is_160):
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
                    ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg0_pre, 5, 2, 0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu0, 5, 2, 0)
                    ag = _dequant_col_v5(f, fx, Vec, dg_in, ag, wsg1, 5, 2, 1)
                    au = _dequant_col_v5(f, fx, Vec, du_in, au, wsu1, 5, 2, 1)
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
                    ws_nxt if const_expr(has_next) else ws_raw,
                    wsg0_nxt, ws_wr_lds, ws_rd_lds,
                )

            # 2-stage in-sync ring (`192x128h`, 12-tile LDS acc stash -> 156 KiB, `0` spills!)
            # k_sub = 0: dequant prev group (1 col at a time), read st=0, DMA st=0 = k_cur+2, mfma(a0), wait st=1
            if const_expr(do_dq):
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_v5_split_lds(
                    f, fx, Vec, dg_in, ag, lds_acc_lane, wsg0_pre, 2, 0, 0, 2, 4
                )
                wsu0 = read_ws_gu(ws_rd_lds, 1, 0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_v5_split_lds(
                    f, fx, Vec, du_in, au, lds_acc_lane, wsu0, 2, 0, 6, 8, 10
                )
                wsg1 = read_ws_gu(ws_rd_lds, 0, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ag = _dequant_col_v5_split_lds(
                    f, fx, Vec, dg_in, ag, lds_acc_lane, wsg1, 2, 1, 1, 3, 5
                )
                wsu1 = read_ws_gu(ws_rd_lds, 1, 1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                au = _dequant_col_v5_split_lds(
                    f, fx, Vec, du_in, au, lds_acc_lane, wsu1, 2, 1, 7, 9, 11
                )
                fx.rocdl.sched_barrier(0)
            a0, bg0, bu0 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            dma_k64(0, f.uniform_i32(k_cur + i32(2)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a0, bg0, bu0, dg_in, du_in, True)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 1: read st=1, DMA st=1 = k_cur+3, mfma(a1), wait st=0
            a1, bg1, bu1 = read_ab_k64(1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            dma_k64(1, f.uniform_i32(k_cur + i32(3)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a1, bg1, bu1, dg_cur, du_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 2: read st=0, load ws_nxt + DMA st=0 = k_nxt+0, mfma(a2), wait st=1
            a2, bg2, bu2 = read_ab_k64(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                ws_nxt = load_ws_raw(g_nxt)
                dma_k64(0, k_nxt)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a2, bg2, bu2, dg_cur, du_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # k_sub = 3: read st=1 + store ws_raw, DMA st=1 = k_nxt+1, read wsg0_nxt, mfma(a3), wait st=0
            a3, bg3, bu3 = read_ab_k64(1)
            store_ws_lds(ws_raw, ws_wr_lds)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            if const_expr(has_next):
                dma_k64(1, f.uniform_i32(k_nxt + i32(1)))
            wsg0_nxt = read_ws_gu(ws_wr_lds, 0, 0)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            fx.rocdl.sched_barrier(0)
            dg_cur, du_cur = mfma_gu_pure(a3, bg3, bu3, dg_cur, du_cur, False)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

            return (
                dg_cur, du_cur, ag, au,
                ws_nxt if const_expr(has_next) else ws_raw,
                wsg0_nxt, ws_wr_lds, ws_rd_lds,
            )

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(0), 0, True, True,
            [bias_init] * n_acc_h, [bias_init] * n_acc_h,
            [zero_v4f] * n_acc_h_reg, [zero_v4f] * n_acc_h_reg,
            ws0_raw, zero_v4f, lds_ws_1, lds_ws_0,
        )

        def _pk(dg_l, du_l, ag_l, au_l, w_v, w0_v, wrd, wwr):
            return [fx.as_ir_value(v) for v in (*dg_l, *du_l, *ag_l, *au_l, w_v, w0_v, wrd, wwr)]

        def _upk(vals):
            n = n_acc_h
            nr = n_acc_h_reg
            off = 2 * n + 2 * nr
            return (
                list(vals[0:n]),
                list(vals[n : 2 * n]),
                list(vals[2 * n : 2 * n + nr]),
                list(vals[2 * n + nr : off]),
                i32(vals[off]),
                vals[off + 1],
                f.uniform_i32(i32(vals[off + 2])),
                f.uniform_i32(i32(vals[off + 3])),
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
                st = group_step_k64(iv, 0, False, True, *st)
                scf.YieldOp(_pk(*st))
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = _upk(list(loop.results))

        dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds = group_step_k64(
            i32(groups_total - 1), 0, False, False,
            dg, du, ag, au, ws_cur, wsg0_pre, ws_rd_lds, ws_wr_lds,
        )

        if const_expr(is_160 and not inject_race):
            en_if = scf.IfOp(fx.as_ir_value(wg_half == i32(0)), [], has_else=False)
            with f.InsertionPoint(en_if.then_block):
                fx.rocdl.s_barrier()
                scf.YieldOp([])
        fx.rocdl.sched_barrier(0)

        wsu0_f = read_ws_gu(ws_rd_lds, 1, 0)
        wsg1_f = read_ws_gu(ws_rd_lds, 0, 1)
        wsu1_f = read_ws_gu(ws_rd_lds, 1, 1)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(is_192):
            ag = _dequant_col_v5_split_lds(f, fx, Vec, dg, ag, lds_acc_lane, wsg0_pre, 2, 0, 0, 2, 4)
            au = _dequant_col_v5_split_lds(f, fx, Vec, du, au, lds_acc_lane, wsu0_f, 2, 0, 6, 8, 10)
            ag = _dequant_col_v5_split_lds(f, fx, Vec, dg, ag, lds_acc_lane, wsg1_f, 2, 1, 1, 3, 5)
            au = _dequant_col_v5_split_lds(f, fx, Vec, du, au, lds_acc_lane, wsu1_f, 2, 1, 7, 9, 11)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            ag_tail = [f.lds_load_v4f32(lds_acc_lane, i32(si * 1024)) for si in range_constexpr(6)]
            au_tail = [f.lds_load_v4f32(lds_acc_lane, i32((6 + si) * 1024)) for si in range_constexpr(6)]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            ag = list(ag) + ag_tail
            au = list(au) + au_tail
        else:
            ag = _dequant_col_v5(f, fx, Vec, dg, ag, wsg0_pre, 5, 2, 0)
            au = _dequant_col_v5(f, fx, Vec, du, au, wsu0_f, 5, 2, 0)
            ag = _dequant_col_v5(f, fx, Vec, dg, ag, wsg1_f, 5, 2, 1)
            au = _dequant_col_v5(f, fx, Vec, du, au, wsu1_f, 5, 2, 1)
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
        ag, au = _offset_corr_bf16x2_gu_v5(
            f, fx, wm16=wm16, wn16_half=2, groups_total=groups_total,
            sx_buf=sx_buf, cg_buf=cg_buf, cu_buf=cu_buf,
            wave_m=wave_m, wave_n=wave_n, rem_m=rem_m,
            r16=r16, q4=q4, lane_x16=lane * i32(16),
            ag_init=ag, au_init=au, four_term=False,
        )
        fx.rocdl.sched_barrier(0)

        _epilogue_cshuffle_swiglu_v5(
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
# Runtime Launch Wrappers (FIXED `grid_r = -(-(n // 4) // 256)` Split-K Reduce!)
# ---------------------------------------------------------------------------


def _build_v5_gemm_fn(
    tile_name: str,
    k: int,
    *,
    preload: bool,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    kind, b_mode, bm, bn, mw, nw, sk, gm = V5_STANDALONE_TILES[tile_name]
    cfg = V5GemmConfig(
        k=k, bm=bm, bn=bn, mw=mw, nw=nw, b_mode=b_mode, sk=sk, gm=gm, k_rot=_v5_k_rot(k)
    )
    if kind == "4w_b32":
        fn = build_v5_gemm_4w_multiwg(
            cfg, preload=preload, inject_race=inject_race, wrong_offset=wrong_offset
        )
    elif kind == "8w_b32":
        fn = build_v5_gemm_8w_burst32(
            cfg, preload=preload, inject_race=inject_race, wrong_offset=wrong_offset
        )
    elif kind == "8w_k64":
        fn = build_v5_gemm_8w_k64_wide(
            cfg, preload=preload, inject_race=inject_race, wrong_offset=wrong_offset
        )
    else:
        raise ValueError(f"Unknown V5 GEMM builder kind: {kind}")
    return cfg, fn


def _build_v5_swiglu_fn(
    tile_name: str,
    k: int,
    *,
    preload: bool,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    kind, b_mode, bm, bn_half, mw, nw, gm = V5_FUSED_SWIGLU_TILES[tile_name]
    cfg = V5SwigluConfig(
        k=k, bm=bm, bn_half=bn_half, mw=mw, nw=nw, b_mode=b_mode, gm=gm, k_rot=_v5_k_rot(k)
    )
    if kind == "4w_b32":
        fn = build_v5_swiglu_4w_multiwg(
            cfg, preload=preload, inject_race=inject_race, drop_silu=drop_silu
        )
    elif kind == "8w_b32":
        fn = build_v5_swiglu_8w_burst32(
            cfg, preload=preload, inject_race=inject_race, drop_silu=drop_silu
        )
    elif kind == "8w_k64":
        fn = build_v5_swiglu_8w_k64_wide(
            cfg, preload=preload, inject_race=inject_race, drop_silu=drop_silu
        )
    else:
        raise ValueError(f"Unknown V5 SwiGLU builder kind: {kind}")
    return cfg, fn


def int4_midm_v5_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    *,
    y: torch.Tensor | None = None,
    tile_name: str,
    preload: bool | None = None,
    inject_race: bool = False,
    wrong_offset: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch Design 5 (`MIDM_V5`) standalone W4A8 GEMM (`sk=1,2,3`)."""
    m, k = qx.shape
    n = ws.shape[0]
    if tile_name not in V5_STANDALONE_TILES:
        raise ValueError(f"Unknown V5 GEMM tile: {tile_name}")
    use_pre = preload_enabled() if preload is None else preload
    cfg, fn = _build_v5_gemm_fn(
        tile_name, k, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
    )
    if n % 32 != 0 or k % GROUP != 0 or (k // GROUP) % cfg.sk != 0:
        raise ValueError(f"Incompatible shape (M={m}, N={n}, K={k}) for {tile_name}")

    if y is None:
        y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y

    if cfg.b_mode == "i8":
        w_arg = qw_i8_override if qw_i8_override is not None else get_centered_i8_single(qw, b_lds=True)
    else:
        w_arg = qw
    if c_override is not None:
        c_arg = c_override
    else:
        c_arg = get_c_bf16x2(ws) if cfg.is_centered else get_c_u4_bf16x2(ws)

    m_blocks = (m + cfg.bm - 1) // cfg.bm
    n_blocks = (n + cfg.bn - 1) // cfg.bn
    grid_x = m_blocks * n_blocks

    if cfg.sk > 1:
        part = _get_sk_partial(cfg.sk, m, n, qx.device)
        out_ptr = part.data_ptr()
    else:
        part = None
        out_ptr = y.data_ptr()

    _run(
        fn,
        qx.data_ptr(),
        w_arg.data_ptr(),
        sx.data_ptr(),
        ws.data_ptr(),
        c_arg.data_ptr(),
        m,
        n,
        m_blocks,
        n_blocks,
        xs.data_ptr(),
        out_ptr,
        grid_x,
        cfg.sk,
        device=qx.device,
    )

    if cfg.sk > 1:
        red_fn = build_reduce_scale_bf16(cfg.sk, preload=use_pre)
        # Exact `grid_x = ceil((n / 4) / 256)` (`block_idx.y = row in [0, m)`!)
        grid_red = -(-(n // 4) // 256)
        _run(
            red_fn,
            part.data_ptr(),
            xs.data_ptr(),
            y.data_ptr(),
            m,
            n,
            grid_red,
            device=qx.device,
        )
    return y


def int4_midm_v5_fused_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    *,
    tile_name: str,
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
    qw_i8_override: torch.Tensor | None = None,
    c_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch Design 5 (`MIDM_V5`) fused `gate_up + fast v_exp_f32 SiLU + peaks`
    followed by `peak_quant_highm_v2` -> `(qx_dn, xs_dn, sx_dn)`."""
    m, k = qx.shape
    n_total = ws.shape[0]
    n_half = n_total // 2
    if tile_name not in V5_FUSED_SWIGLU_TILES:
        raise ValueError(f"Unknown V5 SwiGLU tile: {tile_name}")
    use_pre = preload_enabled() if preload is None else preload
    cfg, fn = _build_v5_swiglu_fn(
        tile_name, k, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
    )
    if n_half % cfg.bn_half != 0 or k % GROUP != 0:
        raise ValueError(f"Incompatible shape (M={m}, N_half={n_half}, K={k}) for {tile_name}")

    if m == 0:
        return (
            torch.empty((0, n_half), dtype=torch.int8, device=qx.device),
            torch.empty((0,), dtype=torch.float32, device=qx.device),
            torch.empty((0, n_half // GROUP), dtype=torch.int32, device=qx.device),
        )

    if cfg.b_mode == "i8":
        w_arg = qw_i8_override if qw_i8_override is not None else get_centered_i8_single(qw, b_lds=True)
    else:
        w_arg = qw
    if c_override is not None:
        c_arg = c_override
    else:
        c_arg = get_c_bf16x2(ws) if cfg.is_centered else get_c_u4_bf16x2(ws)

    h = torch.empty((m, n_half), dtype=torch.bfloat16, device=qx.device)
    peaks = torch.empty((m, n_half // 32), dtype=torch.float32, device=qx.device)
    m_blocks = (m + cfg.bm - 1) // cfg.bm
    n_blocks = n_half // cfg.bn_half
    grid_x = m_blocks * n_blocks

    _run(
        fn,
        qx.data_ptr(),
        w_arg.data_ptr(),
        sx.data_ptr(),
        ws.data_ptr(),
        c_arg.data_ptr(),
        m,
        n_half,
        m_blocks,
        n_blocks,
        xs.data_ptr(),
        h.data_ptr(),
        peaks.data_ptr(),
        grid_x,
        device=qx.device,
    )
    return peak_quant_highm_v2(h, peaks, preload=use_pre)


# ---------------------------------------------------------------------------
# Spec Parser, Tile Selector, Sidecar Prebinder & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def _v5_spec_str() -> str:
    return (
        getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5_SPEC", "")
        or os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5_SPEC", "")
        or ""
    ).strip()


@functools.cache
def _parse_v5_spec(spec: str) -> dict:
    out: dict = {
        "min_m": DEFAULT_MIN_M,
        "max_m": DEFAULT_MAX_M,
        "head": False,
        "routes": {},
    }
    if not spec:
        return out
    for raw in spec.split(";"):
        tok = raw.strip()
        if not tok or "=" not in tok:
            continue
        k_s, v_s = [x.strip() for x in tok.split("=", 1)]
        if k_s == "min_m":
            out["min_m"] = int(v_s)
        elif k_s == "max_m":
            out["max_m"] = int(v_s)
        elif k_s == "head":
            out["head"] = v_s.lower() in ("1", "true", "on", "yes")
        elif ":" in k_s:
            proj, m_s = k_s.split(":", 1)
            out["routes"][(proj.strip(), int(m_s.strip()))] = None if v_s == "off" else v_s
        else:
            out["routes"][(k_s, -1)] = None if v_s == "off" else v_s
    return out


def _proj_key(n: int, k: int, *, is_swiglu: bool = False) -> str | None:
    if is_swiglu:
        return "gu" if (n == 19968 and k == 6656) else None
    if (n, k) == (6656, 19968):
        return "dn"
    if (n, k) == (8704, 6656):
        return "qkv"
    if (n, k) == (6656, 4096):
        return "o"
    if (n, k) == (202048, 6656):
        return "head"
    return None


def select_v5_gemm_tile(m: int, n: int, k: int) -> str | None:
    spec = _parse_v5_spec(_v5_spec_str())
    if m < spec["min_m"] or m > spec["max_m"]:
        return None
    proj = _proj_key(n, k, is_swiglu=False)
    if proj is None or (proj == "head" and not spec["head"]):
        return None
    routes = spec["routes"]
    if (proj, m) in routes:
        return routes[(proj, m)]
    if (proj, -1) in routes:
        return routes[(proj, -1)]
    if routes:
        # When explicit `_SPEC` routes are provided, never bleed into unspecified `(proj, m)`.
        return None
    # Conservative defaults when `_SPEC` is empty:
    if proj == "dn":
        return "128x128_2x2w_v5i8_sk2" if m >= 448 else "128x128_2x2w_v5i8_sk3"
    if proj == "qkv":
        return "128x64_2x2w_v5i8_sk1" if m >= 384 else "128x128_2x2w_v5i8_sk2"
    if proj == "o":
        return "128x64_2x2w_v5i8_sk1" if m >= 384 else "64x128_2x2w_v5i8_sk2"
    return None


def select_v5_fused_swiglu_tile(m: int, n_half: int, k: int) -> str | None:
    spec = _parse_v5_spec(_v5_spec_str())
    if m < spec["min_m"] or m > spec["max_m"]:
        return None
    proj = _proj_key(n_half, k, is_swiglu=True)
    if proj is None:
        return None
    routes = spec["routes"]
    if (proj, m) in routes:
        return routes[(proj, m)]
    if (proj, -1) in routes:
        return routes[(proj, -1)]
    if routes:
        # When explicit `_SPEC` routes are provided, never bleed into unspecified `(proj, m)`.
        return None
    if m == 512:
        return "192x128h_2x4w_v5i8"
    if m == 640:
        return "160x128h_2x4w_v5i8"
    return "128x128h_2x4w_v5i8"


def _active_v5_tiles_for_shape(n: int, k: int) -> tuple[set[str], set[str]]:
    spec = _parse_v5_spec(_v5_spec_str())
    ms = sorted({192, 224, 256, 320, 384, 512, 640, 768} | {m for (_, m) in spec["routes"] if m > 0})
    gemm_ts: set[str] = set()
    gu_ts: set[str] = set()
    if (n, k) == (39936, 6656):
        for m in ms:
            t = select_v5_fused_swiglu_tile(m, 19968, k)
            if t is not None:
                gu_ts.add(t)
    else:
        for m in ms:
            t = select_v5_gemm_tile(m, n, k)
            if t is not None:
                gemm_ts.add(t)
    return gemm_ts, gu_ts


def prebind_v5_sidecars(qw: torch.Tensor, ws: torch.Tensor, n: int, k: int) -> None:
    """Eagerly materialize only the sidecars required by active V5 routes."""
    gemm_ts, gu_ts = _active_v5_tiles_for_shape(n, k)
    need_i8 = False
    need_c_cent = False
    need_c_u4 = False
    for tn in gemm_ts:
        _, b_mode, _, bn, _, _, _, _ = V5_STANDALONE_TILES[tn]
        if b_mode == "i8":
            need_i8 = True
            need_c_cent = True
        elif bn == 64:
            need_c_cent = True
        else:
            need_c_u4 = True
    for tn in gu_ts:
        _, b_mode, _, _, _, _, _ = V5_FUSED_SWIGLU_TILES[tn]
        if b_mode == "i8":
            need_i8 = True
            need_c_cent = True
        else:
            need_c_u4 = True
    if need_i8:
        get_centered_i8_single(qw, b_lds=True)
    if need_c_cent:
        get_c_bf16x2(ws)
    if need_c_u4:
        get_c_u4_bf16x2(ws)


def warm_up_int4_midm_v5(
    device: torch.device,
    shapes: tuple[tuple[int, int], ...] = (
        (39936, 6656),
        (6656, 19968),
        (8704, 6656),
        (6656, 4096),
    ),
    m_buckets: tuple[int, ...] = (192, 224, 256, 320, 384, 512, 640, 768),
) -> int:
    """Precompile every reachable Design 5 (`MIDM_V5`) GEMM, fused SwiGLU, split-K
    reduce, and `peak_quant_v2` kernel into `_run_compiled`'s `launcher._cf` cache
    before graph capture (0 late JIT!)."""
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
        select_peak_quant_v2_chunks,
    )

    use_pre = preload_enabled()
    spec = _parse_v5_spec(_v5_spec_str())
    all_ms = sorted(set(m_buckets) | {m for (_, m) in spec["routes"] if m > 0})
    compiled_gemm: set[tuple[str, int]] = set()
    compiled_sw: set[tuple[str, int]] = set()
    compiled_pq: set[tuple[int, int]] = set()

    for n, k in shapes:
        gemm_ts, gu_ts = _active_v5_tiles_for_shape(n, k)
        for tn in sorted(gemm_ts):
            if (tn, k) not in compiled_gemm:
                _, _, _, bn, _, _, sk, _ = V5_STANDALONE_TILES[tn]
                dummy_n = max(bn, 32)
                qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                xs = torch.ones((64,), dtype=torch.float32, device=device)
                sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                qw = torch.zeros((dummy_n, k // 2), dtype=torch.uint8, device=device)
                ws = torch.zeros((dummy_n, k // GROUP, 2), dtype=torch.float16, device=device)
                int4_midm_v5_w4a8(qx, xs, sx, qw, ws, tile_name=tn, preload=use_pre)
                compiled_gemm.add((tn, k))
                if sk > 1:
                    for m in all_ms:
                        if select_v5_gemm_tile(m, n, k) == tn:
                            _get_sk_partial(sk, m, n, device)
        for tn in sorted(gu_ts):
            if (tn, k) not in compiled_sw:
                _, _, _, bn_half, _, _, _ = V5_FUSED_SWIGLU_TILES[tn]
                dummy_h = max(bn_half, GROUP)
                qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                xs = torch.ones((64,), dtype=torch.float32, device=device)
                sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                qw = torch.zeros((2 * dummy_h, k // 2), dtype=torch.uint8, device=device)
                ws = torch.zeros((2 * dummy_h, k // GROUP, 2), dtype=torch.float16, device=device)
                int4_midm_v5_fused_swiglu_quant(qx, xs, sx, qw, ws, tile_name=tn, preload=use_pre)
                compiled_sw.add((tn, k))
            half_n = n // 2
            for m in all_ms:
                kc = select_peak_quant_v2_chunks(m, half_n // GROUP)
                if (half_n, kc) not in compiled_pq:
                    h_b = torch.zeros((4, half_n), dtype=torch.bfloat16, device=device)
                    p_b = torch.zeros((4, half_n // 32), dtype=torch.float32, device=device)
                    peak_quant_highm_v2(h_b, p_b, k_chunks=kc, preload=use_pre)
                    compiled_pq.add((half_n, kc))
    return len(compiled_gemm) + len(compiled_sw) + len(compiled_pq)
