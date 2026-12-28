# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Design 4 (`MIDM_V4`): 100% 8-Wave (`waves_per_eu=2`) Zero-Overflow Ping-Pong +
Lock-Free 256-CU Persistent Stream-K MI355X (`gfx950`) Mid-M (`M = 224..640+`)
Official INT4 W4A8/INT8 GEMM & Fused SwiGLU Suite.

Built to shatter the two bottlenecks that capped `MIDM_V3` (`2e2bb721f3`) at
`~1.40 POPS` on `gu` (`194 us`) and `dn` (`96.7 us`) at `M = 512` (`c128`):

  1. **Wave-Quantization Cliff (`13 / 16 = 0.8125`) & Split-K Reduce Tax:**
     Muse Glimmer widths (`N_half(gu)=19968=13*1536`, `N(dn)=6656=13*512`) are
     multiples of `13`, causing power-of-2 tiles on MI355X's `256` CUs to leave
     `18.75%..39.1%` of CUs idle on the tail round (plus `+6..10 us` separate
     `reduce_sk2/3` kernel launch on `dn`).
     -> **Lock-Free 256-CU Hybrid DP + Stream-K (`grid = 256` = 1 WG/CU):**
        * Full rounds run as zero-overhead Data-Parallel tiles (`0` atomics,
          `0` partials, `512/624` tiles on `gu M=512`).
        * Tail/under-filled tiles split cleanly in 2-group (`K=512`) units across
          all `256` CUs (`99%+` CU utilization, `groups_local >= 2` ALWAYS!).
        * **Lock-Free Last-Arriver Reduction:** `sc0 sc1` MALL-coherent wave-native
          partial writes (`0` CShuffle on partials!) + `agent`-scope `acq_rel`
          atomic counter (`0` spin-wait -> deadlock-free on both real MI355X
          and sequential `rocJITsu`!), self-resetting `flags[t] = 0` (`0` memset
          launch, HIP-graph safe!), and strict ascending-WG reduction order
          (literal `rep_diff == 0` across 20/20 HIP-graph replays!).
        * Eliminates `dn`'s separate `reduce_sk` launch AND applies Stream-K
          directly to fused `gu + BF16-exact VALU SiLU + peaks`!

  2. **Inner-Loop `d9`-Grade 8-Wave Zero-Overflow Pipeline (`1.4 -> 2.0+ POPS`):**
     * **100% 8-Wave (`waves_per_eu=2`)** with tied in-place arch-VGPR
       `v_mfma_i32_16x16x64_i8 $0, $1, $2, $0` (`0` AGPRs, `0` `v_accvgpr_read`,
       `0` spills, `0` `vmcnt(0)` in K-loop!).
     * **`8 + 8` Zero-Overflow Split Dequant:** `ni=0,1` (`8` tiles = `128` cyc)
       in `[MEM 0]` overlapped with `lgkmcnt(10)` hiding all 10 `ds_read_b128`s;
       `ni=2,3` (`8` tiles = `128` cyc) co-issued inside `[MFMA 0]` (`256` cyc).
     * **100% Guaranteed Packed `v_pk_add_f32` / `v_pk_fma_f32`** (`sc_f32 = 0`,
       default `op_sel:[0,0]` -> `pk_bad = 0`, `pk_opsel = 0`!).
     * **64-lane branchless 1-load / 1-store `ws`** (`2 KiB` wave-private LDS).
     * **8x Faster Post-Loop `BF16x2` ExecuTorch Offset** (`v_mfma_f32_16x16x32_bf16`,
       run ONCE per finalized output tile!).
     * **BF16-Exact Pure-VALU SiLU** with 1 Newton-Raphson FMA refinement step
       (`0` differing normal BF16 codes out of `65,280`, incl. `0x40be`; `0` LUT reads).

  3. **Two Structurally Distinct Weight Transports (Head-to-Head on Silicon):**
     * **Design 4A (`u4d9` — Zero extra weight VRAM, 2x less HBM!):** Reads
       existing `int4_gfx950.pack()` `qw [N, K/2]` directly (`132.9 MB` `gu`
       fits 100% in MI355X's 256 MiB MALL!) and schedules cooperative `u4 -> B-LDS`
       unpack+store inside the otherwise-empty `[MEM 1]` & `[MEM 3]` phases
       (`~128 << 256` cyc MFMA shadow, `0` overflow, `0` `vmcnt(0)`!).
     * **Design 4B (`i8d9` — Zero unpack VALU, direct async-G2S B-LDS!):**
       Reuses `rc1-train8`'s existing `get_centered_i8_single(..., b_lds=True)`
       and `get_c_bf16x2(ws)` (`0` extra VRAM over `rc1-train8` `mi355x_int4`!).

Gated behind default-OFF `VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4=0` (and `_SPEC=""`).
Pointer-only FlyDSL ABI (zero dynamic-shape specialization), `_run_compiled`, `KARG_PRELOAD`.
"""

import functools
import os
import weakref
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
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

DEFAULT_MIN_M = 192
DEFAULT_MAX_M = 1024
_STREAMK_MAX_CTAS = 256
_STREAMK_MAX_FLAGS = 4096
# CDNA4 (gfx950) coherent MALL/device-bypass cache policy (`sc0=1 | sc1=1`)
_AUX_COH = 17  # 0x11 -> `sc0 sc1`


# ---------------------------------------------------------------------------
# Compact BF16x2 Offset Cache for Uncooked U4 (`C_u4 = ws * off`, ~2 MB/proj)
# + Persistent Shared Stream-K Workspace (`64 MiB` partials + `16 KiB` flags)
# ---------------------------------------------------------------------------


def pack_c_u4_bf16x2(ws_packed: torch.Tensor) -> torch.Tensor:
    """Precompute exact ExecuTorch offset matrix `C_u4[n, g] = ws[n, g] * off[n, g]`
    (for uncooked `[0, 15]` uint4 weights) as `(C_hi, C_lo)` BF16x2 in
    `v_mfma_f32_16x16x32_bf16` operand order: `[N/16, ceil(G/32), 2, 4, 16, 8]`.
    """
    n, groups, two = ws_packed.shape
    assert n % 32 == 0 and two == 2
    g_chunks = (groups + 31) // 32
    g_pad = g_chunks * 32
    pair = (
        ws_packed.view(n // 32, groups, 32, 2)
        .transpose(1, 2)
        .contiguous()
        .view(n, groups, 2)
    )
    c_f32 = pair[..., 0].float() * pair[..., 1].float()
    if g_pad > groups:
        c_pad = torch.zeros((n, g_pad), dtype=torch.float32, device=ws_packed.device)
        c_pad[:, :groups] = c_f32
    else:
        c_pad = c_f32
    c_hi = c_pad.to(torch.bfloat16)
    c_lo = (c_pad - c_hi.float()).to(torch.bfloat16)
    stacked = torch.stack((c_hi, c_lo), dim=1)
    return (
        stacked.view(n // 16, 16, 2, g_chunks, 4, 8)
        .permute(0, 3, 2, 4, 1, 5)
        .contiguous()
    )


_C_U4_BF16X2_CACHE: dict[tuple[int, int, int, int], tuple[weakref.ref, torch.Tensor]] = {}
_SK_WORKSPACE_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_PARTIAL_SK_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}


def get_c_u4_bf16x2(ws_packed: torch.Tensor) -> torch.Tensor:
    """Lazily cache uncooked-u4 `C_u4 = ws * off` BF16x2 tensor (~2 MB/proj)."""
    key = (
        ws_packed.data_ptr(),
        ws_packed.shape[0],
        ws_packed.shape[1],
        ws_packed.device.index or 0,
    )
    ent = _C_U4_BF16X2_CACHE.get(key)
    if ent is not None and ent[0]() is ws_packed:
        return ent[1]
    c = pack_c_u4_bf16x2(ws_packed)
    try:
        ref = weakref.ref(ws_packed, lambda _r, k=key: _C_U4_BF16X2_CACHE.pop(k, None))
        _C_U4_BF16X2_CACHE[key] = (ref, c)
    except TypeError:
        pass
    return c


def get_streamk_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(partials [512, 8, 16, 64, 4] fp32, flags [4096] int32)` on `device`.

    Allocated ONCE per device (`64 MiB` + `16 KiB`); `flags` starts at `0` and
    every Stream-K last-arriver resets `flags[t_sk] = 0` before returning ->
    ZERO `memset` kernel launches, 100% HIP-graph replay safe!
    """
    dev_idx = device.index if device.index is not None else 0
    ws = _SK_WORKSPACE_CACHE.get(dev_idx)
    if ws is None:
        partials = torch.empty(
            (2 * _STREAMK_MAX_CTAS, 8, 16, 64, 4), dtype=torch.float32, device=device
        )
        flags = torch.zeros((_STREAMK_MAX_FLAGS,), dtype=torch.int32, device=device)
        ws = (partials, flags)
        _SK_WORKSPACE_CACHE[dev_idx] = ws
    return ws


def _get_sk_partial(sk: int, m: int, n: int, device: torch.device) -> torch.Tensor:
    key = (device.index if device.index is not None else 0, sk, m, n)
    t = _PARTIAL_SK_CACHE.get(key)
    if t is None:
        t = torch.empty((sk, m, n), dtype=torch.float32, device=device)
        _PARTIAL_SK_CACHE[key] = t
    return t


def plan_streamk(total_tiles: int, g_units: int, max_ctas: int = _STREAMK_MAX_CTAS) -> tuple[int, int, int]:
    """Deterministic Hybrid DP + Stream-K plan: returns `(dp_tiles, sk_tiles, n_ctas)`.

    Work unit = `2` K-groups (`512` K-cols), guaranteeing `groups_local >= 2`
    on EVERY Stream-K slice.
    """
    if total_tiles <= 0 or g_units <= 0:
        return 0, 0, 0
    if total_tiles * g_units <= max_ctas:
        return 0, total_tiles, total_tiles * g_units
    if total_tiles <= max_ctas:
        return 0, total_tiles, max_ctas
    rem = total_tiles % max_ctas
    if rem == 0:
        return total_tiles, 0, max_ctas
    if rem * g_units >= max_ctas:
        return total_tiles - rem, rem, max_ctas
    dp = max(0, total_tiles - rem - max_ctas)
    return dp, total_tiles - dp, max_ctas


# ---------------------------------------------------------------------------
# Configs & Named Tile Catalogs (Design 4A `u4d9` + Design 4B `i8d9`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4GemmConfig:
    """One compiled Design 4 (`MIDM_V4`) 8-wave `16x16x64_i8` GEMM."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    b_mode: str = "u4"  # "u4" (0 weight VRAM) or "i8" (0 unpack VALU)
    sk: int = 1
    streamk: bool = False
    gm: int = 8
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def centered_u4(self) -> bool:
        # BN=128 loads only 1 v4i32/wave (28 centered VALU ops = 112 cyc << 256!)
        # BN=256 loads 2 v4i32/wave (24 uncooked VALU ops = 96 cyc << 256!)
        return self.b_mode == "u4" and self.bn == 128

    @property
    def is_centered(self) -> bool:
        return self.b_mode == "i8" or self.centered_u4

    @property
    def tag(self) -> str:
        bm_s = "u4d9" if self.b_mode == "u4" else "i8d9"
        if self.streamk:
            sk_s = "_sk256"
        else:
            sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        return f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_{bm_s}{sk_s}_gm{self.gm}"


@dataclass(frozen=True)
class V4SwigluConfig:
    """One compiled Design 4 (`MIDM_V4`) 8-wave fused `gate_up + BF16-exact VALU SiLU`."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    b_mode: str = "u4"  # "u4" or "i8"
    streamk: bool = False
    gm: int = 8
    weight_cache: int = 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

    @property
    def centered_u4(self) -> bool:
        # bn_half=64 (128 total B cols) loads only 1 v4i32/wave -> 28 centered VALU ops!
        # bn_half=128 (256 total B cols) loads 2 v4i32/wave -> 24 uncooked VALU ops!
        return self.b_mode == "u4" and self.bn_half == 64

    @property
    def is_centered(self) -> bool:
        return self.b_mode == "i8" or self.centered_u4

    @property
    def tag(self) -> str:
        bm_s = "u4d9" if self.b_mode == "u4" else "i8d9"
        sk_s = "_sk256" if self.streamk else ""
        return f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_{bm_s}{sk_s}_gm{self.gm}"


# Standalone GEMM tiles: name -> (b_mode, bm, bn, mw, nw, sk, streamk, gm)
V4_STANDALONE_TILES: dict[str, tuple[str, int, int, int, int, int, bool, int]] = {
    # --- Design 4A: u4d9 (ZERO weight sidecar VRAM, 2x less HBM!) ---
    "128x256_2x4w_u4d9_sk256": ("u4", 128, 256, 2, 4, 1, True, 8),
    "256x128_4x2w_u4d9_sk256": ("u4", 256, 128, 4, 2, 1, True, 8),
    "128x256_2x4w_u4d9_sk1": ("u4", 128, 256, 2, 4, 1, False, 8),
    "128x256_2x4w_u4d9_sk2": ("u4", 128, 256, 2, 4, 2, False, 8),
    "128x256_2x4w_u4d9_sk3": ("u4", 128, 256, 2, 4, 3, False, 8),
    "256x128_4x2w_u4d9_sk1": ("u4", 256, 128, 4, 2, 1, False, 8),
    "256x128_4x2w_u4d9_sk2": ("u4", 256, 128, 4, 2, 2, False, 8),
    "256x128_4x2w_u4d9_sk3": ("u4", 256, 128, 4, 2, 3, False, 8),
    # --- Design 4B: i8d9 (ZERO unpack VALU, direct async-G2S B-LDS!) ---
    "128x256_2x4w_i8d9_sk256": ("i8", 128, 256, 2, 4, 1, True, 8),
    "256x128_4x2w_i8d9_sk256": ("i8", 256, 128, 4, 2, 1, True, 8),
    "128x256_2x4w_i8d9_sk1": ("i8", 128, 256, 2, 4, 1, False, 8),
    "128x256_2x4w_i8d9_sk2": ("i8", 128, 256, 2, 4, 2, False, 8),
    "128x256_2x4w_i8d9_sk3": ("i8", 128, 256, 2, 4, 3, False, 8),
    "256x128_4x2w_i8d9_sk1": ("i8", 256, 128, 4, 2, 1, False, 8),
    "256x128_4x2w_i8d9_sk2": ("i8", 256, 128, 4, 2, 2, False, 8),
    "256x128_4x2w_i8d9_sk3": ("i8", 256, 128, 4, 2, 3, False, 8),
}

# Fused SwiGLU tiles: name -> (b_mode, bm, bn_half, mw, nw, streamk, gm)
V4_FUSED_SWIGLU_TILES: dict[str, tuple[str, int, int, int, int, bool, int]] = {
    # --- Design 4A: u4d9 (ZERO weight sidecar VRAM, 132.9 MB fits in MALL!) ---
    "128x128h_2x4w_u4d9_sk256": ("u4", 128, 128, 2, 4, True, 8),
    "256x64h_4x2w_u4d9_sk256": ("u4", 256, 64, 4, 2, True, 8),
    "128x128h_2x4w_u4d9": ("u4", 128, 128, 2, 4, False, 8),
    "256x64h_4x2w_u4d9": ("u4", 256, 64, 4, 2, False, 8),
    # --- Design 4B: i8d9 (ZERO unpack VALU, direct async-G2S B-LDS!) ---
    "128x128h_2x4w_i8d9_sk256": ("i8", 128, 128, 2, 4, True, 8),
    "256x64h_4x2w_i8d9_sk256": ("i8", 256, 64, 4, 2, True, 8),
    "128x128h_2x4w_i8d9": ("i8", 128, 128, 2, 4, False, 8),
    "256x64h_4x2w_i8d9": ("i8", 256, 64, 4, 2, False, 8),
}


# ---------------------------------------------------------------------------
# Low-Level Exact CDNA4 (gfx950) ISA Primitives
# (0 AGPRs, 0 `v_pk_*` scalarization, 0 bad `op_sel`, 0 spills!)
# ---------------------------------------------------------------------------


def _opt_barrier_s32(f, fx, s):
    return fx.Int32(
        f.llvm.InlineAsmOp(
            f.T.i32, [fx.as_ir_value(fx.Int32(s))], "", "=s,0", has_side_effects=True
        ).res
    )


def _opt_barrier_i32(f, fx, v):
    return fx.Int32(
        f.llvm.InlineAsmOp(
            f.T.i32, [fx.as_ir_value(fx.Int32(v))], "", "=v,0", has_side_effects=True
        ).res
    )


def _lds_stash_i32(f, fx, val_i32, lds_vbase, slot: int):
    f.lds_store_i32(fx.Int32(val_i32), lds_vbase, fx.Int32(slot * 4))


def _lds_stash_i64(f, fx, val_i64, lds_vbase, slot: int):
    v64 = fx.as_ir_value(fx.Int64(val_i64))
    lo = fx.Int32(f.arith.TruncIOp(f.T.i32, v64).result)
    hi = fx.Int32(
        f.arith.TruncIOp(
            f.T.i32,
            f.arith.ShRUIOp(v64, f.arith.ConstantOp(f.T.i64, 32).result).result,
        ).result
    )
    _lds_stash_i32(f, fx, lo, lds_vbase, slot)
    _lds_stash_i32(f, fx, hi, lds_vbase, slot + 1)


def _lds_reload_s32(f, fx, lds_vbase, slot: int):
    """Reload 1 uniform i32 from read-only LDS using 1 shared VGPR base + immediate offset."""
    return f.uniform_i32(
        f.lds_load_f32(lds_vbase, fx.Int32(slot * 4)).bitcast(fx.Int32)
    )


def _lds_reload_s64(f, fx, lds_vbase, slot: int):
    lo = f.arith.ExtUIOp(
        f.T.i64, fx.as_ir_value(_lds_reload_s32(f, fx, lds_vbase, slot))
    ).result
    hi = f.arith.ExtUIOp(
        f.T.i64, fx.as_ir_value(_lds_reload_s32(f, fx, lds_vbase, slot + 1))
    ).result
    sh = f.arith.ShLIOp(hi, f.arith.ConstantOp(f.T.i64, 32).result).result
    return fx.Int64(f.arith.OrIOp(lo, sh).result)


def _dequant_col_native(f, fx, Vec, dots_list, acc_list, ws_v4, wm16: int, wn16: int, ni: int):
    """100% Native Upstream LLVM/ROCDL packed `0x4B400000` dequant for 1 N-column (`wm16` tiles).

    Zero inline-asm MFMA/VALU (immune to CDNA4 AKLR E58/E59 hazards), emits 100%
    packed `v_pk_add_f32` + `v_pk_fma_f32` (`pk_bad=0`, `pk_opsel=0`, `sc_f32=0`).
    """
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


def _unpack_u4_pair_raw(f, fx, Vec, w0, w1):
    """Unpack two packed-u4 dwords -> 4 uncooked `[0, 15]` uint8-in-i32 dwords (`6` VALU ops!)."""
    i32 = fx.Int32
    m = i32(0x0F0F0F0F)
    a0 = i32(w0)
    a1 = i32(w1)
    return fx.as_ir_value(
        Vec.from_elements(
            [
                a0 & m,
                a0.shrui(i32(4)) & m,
                a1 & m,
                a1.shrui(i32(4)) & m,
            ],
            i32,
        )
    )


def _unpack_u4_pair_centered(f, fx, Vec, w0, w1):
    """Unpack two packed-u4 dwords -> 4 centered `[-8, 7]` int8-in-i32 dwords (`14` VALU ops!)."""
    i32 = fx.Int32
    m = i32(0x0F0F0F0F)
    add78 = i32(0x78787878)
    xor80 = i32(-2139062144)  # 0x80808080 signed i32
    a0 = i32(w0)
    a1 = i32(w1)
    return fx.as_ir_value(
        Vec.from_elements(
            [
                ((a0 & m) + add78) ^ xor80,
                ((a0.shrui(i32(4)) & m) + add78) ^ xor80,
                ((a1 & m) + add78) ^ xor80,
                ((a1.shrui(i32(4)) & m) + add78) ^ xor80,
            ],
            i32,
        )
    )


def _fast_silu_bf16_exact_f32(f, fx, x_bf16_f32):
    """100% Native-IR BF16-exact pure-VALU `SiLU(x) = x / (1 + exp2(-log2(e) * x))`
    with 1 NR FMA step (`0` inline asm, `0` LUT reads, `0` differing normal BF16 codes!)."""
    f32 = fx.Float32
    # -log2(e) = -1.4426950408889634
    e_arg = x_bf16_f32 * f32(-1.4426950408889634)
    exp_v = f32(
        f.llvm.call_intrinsic(f.T.f32, "llvm.exp2.f32", [fx.as_ir_value(e_arg)], [], [])
    )
    denom = exp_v + f32(1.0)
    rcp0 = f32(
        f.llvm.call_intrinsic(
            f.T.f32, "llvm.amdgcn.rcp.f32", [fx.as_ir_value(denom)], [], []
        )
    )
    # 1 Newton-Raphson FMA step: `rcp = fma(rcp0, fma(-denom, rcp0, 1.0), rcp0)`
    # Guard `rcp0 == 0.0` (occurs when `x <= -88.72` -> `denom = +Inf` -> `-Inf * 0 = NaN`!)
    err = f.fma_f32(f32(0.0) - denom, rcp0, f32(1.0))
    sig_nr = f.fma_f32(rcp0, err, rcp0)
    sig = (rcp0 == f32(0.0)).select(f32(0.0), sig_nr)
    return x_bf16_f32 * sig


def _buf_store_v4f32_coh(f, fx, val_v4f, rsrc, voff_bytes, soff_bytes):
    from flydsl._mlir import ir

    f.rocdl.RawPtrBufferStoreOp(
        fx.as_ir_value(val_v4f),
        rsrc,
        fx.as_ir_value(fx.Int32(voff_bytes)),
        fx.as_ir_value(f.uniform_i32(soff_bytes)),
        aux=ir.IntegerAttr.get(f.T.i32, _AUX_COH),
    )


def _buf_load_v4f32_coh(f, fx, rsrc, voff_bytes, soff_bytes):
    from flydsl._mlir import ir

    return f.rocdl.RawPtrBufferLoadOp(
        f.T.vec(4, f.T.f32),
        rsrc,
        fx.as_ir_value(fx.Int32(voff_bytes)),
        fx.as_ir_value(f.uniform_i32(soff_bytes)),
        aux=ir.IntegerAttr.get(f.T.i32, _AUX_COH),
    ).result


def _pid_to_mn_block(f, fx, pid, m_blocks, n_blocks, gm: int):
    """2D swizzled tile coordinate `(m_block, n_block)` for linear tile index `pid`."""
    i32 = fx.Int32
    group_size = f.uniform_i32(i32(gm) * n_blocks)
    group_id = f.uniform_i32(pid // group_size)
    first_m = f.uniform_i32(group_id * i32(gm))
    rem_m = f.uniform_i32(m_blocks - first_m)
    cur_gm = f.uniform_i32((rem_m < i32(gm)).select(rem_m, i32(gm)))
    in_grp = f.uniform_i32(pid - group_id * group_size)
    m_block = f.uniform_i32(first_m + (in_grp % cur_gm))
    n_block = f.uniform_i32(in_grp // cur_gm)
    return m_block, n_block


def _sk_store_and_arrive_16t(
    f,
    fx,
    Vec,
    acc_16: list,
    *,
    part_buf,
    p_flags,
    slot_id,
    t_sk,
    s_t,
    wave,
    lane,
    lds_flag_addr,
    inject_race: bool = False,
):
    """Write wave-native FP32 partials (`sc0 sc1`) -> `vmcnt(0)` -> `s_barrier` ->
    wave 0 lane 0 `agent`-scope `acq_rel` `atomicrmw add` -> broadcast `is_last`.

    If `is_last`, wave 0 lane 0 resets `flags[t_sk] = 0` (`release`, `agent`) and
    ALL 8 waves issue `acquire` fence (`buffer_inv sc1`) before returning `True`.
    Zero spin-wait -> 100% deadlock-free on both real MI355X and sequential `rocJITsu`!
    """
    from flydsl._mlir import ir

    i32, i64 = fx.Int32, fx.Int64
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    slot_soff = f.uniform_i32(slot_id * i32(131072) + wave * i32(16384))
    # AKLR E65: opaque `lane_sk` + scalar `ti*1024` prevents LLVM LICM from
    # hoisting 15 VGPRs (`lane*16 + 0x400..0x3c00`) across `pers_loop`!
    lane_sk = _opt_barrier_i32(f, fx, lane)
    lane_x16 = lane_sk * i32(16)
    for ti in range_constexpr(16):
        _buf_store_v4f32_coh(
            f,
            fx,
            acc_16[ti],
            part_buf,
            lane_x16,
            f.uniform_i32(slot_soff + i32(ti * 1024)),
        )
    fx.rocdl.s_waitcnt(vmcnt=0)
    if const_expr(not inject_race):
        fx.rocdl.s_barrier()

    # Wave 0 lane 0 performs `agent`-scope `acq_rel` atomic increment on `flags[t_sk]`
    # Barrier-fence `wave`/`lane_sk` so LLVM LICM cannot hoist the 64-bit mask across `pers_loop`.
    is_w0l0 = (_opt_barrier_s32(f, fx, wave) == i32(0)) & (lane_sk == i32(0))
    if_inc = f.scf.IfOp(fx.as_ir_value(is_w0l0), [], has_else=False)
    with f.InsertionPoint(if_inc.then_block):
        f_addr = p_flags + t_sk.to(i64) * i64(4)
        fptr = f.llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), fx.as_ir_value(f_addr)).result
        old = fx.Int32(
            f.llvm.atomicrmw(
                f.llvm.AtomicBinOp.add,
                fptr,
                fx.as_ir_value(i32(1)),
                f.llvm.AtomicOrdering.acq_rel,
                syncscope="agent",
                alignment=4,
            )
        )
        f.lds_store_i32(old, lds_flag_addr)
        f.scf.YieldOp([])
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    if const_expr(not inject_race):
        fx.rocdl.s_barrier()

    old_bcast = f.uniform_i32(f.lds_load_f32(lds_flag_addr).bitcast(i32))
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    is_last = (old_bcast + i32(1)) == s_t
    return is_last


def _sk_reset_and_reduce_16t(
    f,
    fx,
    Vec,
    *,
    part_buf,
    p_flags,
    t_sk,
    w_first,
    w_last,
    tile_u0,
    q_u,
    r_u,
    wave,
    lane,
):
    """Last-arriver: reset `flags[t_sk] = 0` (`release`, `agent`), issue `acquire`
    fence, and sum all partials `k = w_first .. w_last` in STRICT ASCENDING `k`
    order (literal `rep_diff == 0` across 20/20 HIP-graph replays!)."""
    from flydsl._mlir import ir

    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    range_constexpr = f.range_constexpr

    # Reset `flags[t_sk] = 0` before returning (100% race-free: all S_t arrived!)
    lane_sk = _opt_barrier_i32(f, fx, lane)
    is_w0l0 = (_opt_barrier_s32(f, fx, wave) == i32(0)) & (lane_sk == i32(0))
    if_rst = f.scf.IfOp(fx.as_ir_value(is_w0l0), [], has_else=False)
    with f.InsertionPoint(if_rst.then_block):
        f_addr = p_flags + t_sk.to(i64) * i64(4)
        fptr = f.llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), fx.as_ir_value(f_addr)).result
        f.llvm.atomicrmw(
            f.llvm.AtomicBinOp.xchg,
            fptr,
            fx.as_ir_value(i32(0)),
            f.llvm.AtomicOrdering.release,
            syncscope="agent",
            alignment=4,
        )
        f.scf.YieldOp([])

    # Ensure ALL 8 waves invalidate XCD L2 / CU L1 before loading sibling partials
    f.llvm.FenceOp(f.llvm.AtomicOrdering.acquire, syncscope="agent")

    zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
    lane_x16 = lane_sk * i32(16)
    wave_off = f.uniform_i32(wave * i32(16384))
    idx_ty = f.IndexType.get()
    k_cnt = f.uniform_i32(w_last - w_first + i32(1))
    loop = f.scf.ForOp(
        f.arith.ConstantOp(idx_ty, 0).result,
        f.arith.IndexCastOp(idx_ty, fx.as_ir_value(k_cnt)).result,
        f.arith.ConstantOp(idx_ty, 1).result,
        [zero_v4f] * 16,
    )
    with f.InsertionPoint(loop.body):
        step = f.uniform_i32(f.arith.IndexCastOp(f.T.i32, loop.induction_variable).result)
        k_wg = f.uniform_i32(w_first + step)
        k_min_r = f.uniform_i32((k_wg < r_u).select(k_wg, r_u))
        k_ws = f.uniform_i32(k_wg * q_u + k_min_r)
        is_tail = (k_ws < tile_u0).select(i32(1), i32(0))
        k_slot = f.uniform_i32(k_wg * i32(2) + is_tail)
        soff_k = f.uniform_i32(k_slot * i32(131072) + wave_off)
        cur_a = list(loop.inner_iter_args)
        loaded = [
            _buf_load_v4f32_coh(
                f, fx, part_buf, lane_x16, f.uniform_i32(soff_k + i32(ti * 1024))
            )
            for ti in range_constexpr(16)
        ]
        nxt_a = []
        for ti in range_constexpr(16):
            lv = Vec(loaded[ti])
            av = Vec(cur_a[ti])
            s01 = Vec(f.pair_f32(av[0], av[1])) + Vec(f.pair_f32(lv[0], lv[1]))
            s23 = Vec(f.pair_f32(av[2], av[3])) + Vec(f.pair_f32(lv[2], lv[3]))
            nxt_a.append(
                fx.as_ir_value(
                    Vec.from_elements([f32(s01[0]), f32(s01[1]), f32(s23[0]), f32(s23[1])], f32)
                )
            )
        f.scf.YieldOp(nxt_a)
    return list(loop.results)


# ---------------------------------------------------------------------------
# Post-Loop 8x Faster BF16x2 Offset Helpers (3-term Centered OR 4-term Raw U4)
# ---------------------------------------------------------------------------


def _offset_corr_16x16_bf16x2_post_gemm(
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
    """Low-VGPR single-pass post-loop BF16x2 ExecuTorch offset for GEMM.

    Supports BOTH 3-term centered (`C = ws*(off+8)`) AND 4-term uncooked u4
    (`C = ws*off`, adding `sx_lo @ C_lo` for `< 1.8e-4` rel_l2 even on skewed
    post-SiLU `dn_proj`!).
    """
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
        sx_counts.append(cnt)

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
        for mi in range_constexpr(wm16):
            cnt_b = f.uniform_i32(sx_counts[mi] * i32(4))
            base_vo = sx_voffs[mi]
            vals = []
            for j in range_constexpr(8):
                g_l = g_base_lane + i32(j)
                if const_expr(need_g_chk):
                    in_g = (g_l < i32(groups_total)) & (base_vo != oob)
                else:
                    in_g = base_vo != oob
                vo = in_g.select(base_vo + g_l * cnt_b, oob)
                vals.append(f.buf_load_f32(sx_buf, vo, 0, 0))
            hi_ws, lo_ws = [], []
            for p in range_constexpr(4):
                a, b = vals[2 * p], vals[2 * p + 1]
                pk_h = f.pk_bf16(a, b)
                a_h = (pk_h << i32(16)).bitcast(f32)
                b_h = (pk_h & i32(-65536)).bitcast(f32)
                hi_ws.append(pk_h)
                lo_ws.append(f.pk_bf16(a - a_h, b - b_h))
            sx_hi = f.bitcast_v4i32_to_v8bf16(Vec.from_elements(hi_ws, i32))
            sx_lo = f.bitcast_v4i32_to_v8bf16(Vec.from_elements(lo_ws, i32))
            for ni in range_constexpr(wn16):
                idx = mi * wn16 + ni
                t1 = f.mfma16_bf16(ch_l[ni], sx_hi, acc[idx])
                t2 = f.mfma16_bf16(ch_l[ni], sx_lo, t1)
                t3 = f.mfma16_bf16(cl_l[ni], sx_hi, t2)
                if const_expr(four_term):
                    acc[idx] = f.mfma16_bf16(cl_l[ni], sx_lo, t3)
                else:
                    acc[idx] = t3
            fx.rocdl.sched_barrier(0)
    return [f.opt_barrier_v4f32(v) for v in acc]


def _offset_corr_16x16_bf16x2_post_gu(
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
    """Fused single-`sx`-load post-loop BF16x2 ExecuTorch offset for `gate+up`."""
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
        sx_counts.append(cnt)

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
        for mi in range_constexpr(wm16):
            cnt_b = f.uniform_i32(sx_counts[mi] * i32(4))
            base_vo = sx_voffs[mi]
            vals = []
            for j in range_constexpr(8):
                g_l = g_base_lane + i32(j)
                if const_expr(need_g_chk):
                    in_g = (g_l < i32(groups_total)) & (base_vo != oob)
                else:
                    in_g = base_vo != oob
                vo = in_g.select(base_vo + g_l * cnt_b, oob)
                vals.append(f.buf_load_f32(sx_buf, vo, 0, 0))
            hi_ws, lo_ws = [], []
            for p in range_constexpr(4):
                a, b = vals[2 * p], vals[2 * p + 1]
                pk_h = f.pk_bf16(a, b)
                a_h = (pk_h << i32(16)).bitcast(f32)
                b_h = (pk_h & i32(-65536)).bitcast(f32)
                hi_ws.append(pk_h)
                lo_ws.append(f.pk_bf16(a - a_h, b - b_h))
            sx_hi = f.bitcast_v4i32_to_v8bf16(Vec.from_elements(hi_ws, i32))
            sx_lo = f.bitcast_v4i32_to_v8bf16(Vec.from_elements(lo_ws, i32))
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
    return (
        [f.opt_barrier_v4f32(v) for v in ag],
        [f.opt_barrier_v4f32(v) for v in au],
    )


# ---------------------------------------------------------------------------
# Fast Batched-`xs` CShuffle Epilogues (GEMM + BF16-Exact NR-VALU SwiGLU)
# ---------------------------------------------------------------------------


def _epilogue_cshuffle_gemm_v4(
    f,
    fx,
    Vec,
    acc,
    *,
    sk: int,
    wm16: int,
    wn16: int,
    wave,
    wave_m,
    wave_n,
    lane,
    r16,
    q4,
    smem,
    row0,
    col0,
    m_rows,
    n_cols,
    tile_m_live,
    split_id,
    p_xs,
    p_y,
):
    """Per-wave 16x16 CShuffle -> 16B coalesced BF16 (`sk==1`) or FP32 (`sk>1`)."""
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    if const_expr(sk == 1):
        xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
        y_buf = f.make_rsrc(
            p_y + i64(row0) * i64(n_cols) * i64(2), tile_m_live * n_cols * i32(2)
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

        m_bases = [
            f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
            for mi in range_constexpr(wm16)
        ]
        row_scales = [
            f.buf_load_f32(xs_buf, (m_bases[mi] + r16) * i32(4), 0, 0)
            for mi in range_constexpr(wm16)
        ]
        for mi in range_constexpr(wm16):
            m_base = m_bases[mi]
            row_scale = row_scales[mi]
            for np in range_constexpr(wn16 // 2):
                n_base = f.uniform_i32(col0 + (wave_n * i32(wn16) + i32(np * 2)) * i32(16))
                for nh in range_constexpr(2):
                    ni = np * 2 + nh
                    av = Vec(acc[mi * wn16 + ni])
                    w0 = f.pk_bf16(f32(av[0]) * row_scale, f32(av[1]) * row_scale)
                    w1 = f.pk_bf16(f32(av[2]) * row_scale, f32(av[3]) * row_scale)
                    q16_w = i32(nh * 2) + q4_hi
                    q16_swz = q16_w ^ r16_mod4
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        lds_c,
                        r16_x64 + q16_swz * i32(16) + sub8_x8,
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                v4 = f.lds_load_v4i32(lds_c, r_out_x64 + q16_out_swz)
                r_loc = m_base + r_out
                col_abs = n_base + q16_out_x8
                st_voff = ((r_loc < tile_m_live) & (col_abs < n_cols)).select(
                    (r_loc * n_cols + col_abs) * i32(2), i32(_OOB_SENTINEL)
                )
                f.buf_store_v4i32(v4, y_buf, st_voff)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
    else:
        split_elem_off = i64(split_id) * i64(m_rows) * i64(n_cols)
        part_buf = f.make_rsrc(
            p_y + (split_elem_off + i64(row0) * i64(n_cols)) * i64(4),
            tile_m_live * n_cols * i32(4),
        )
        lds_c = f.uniform_i32(smem + wave * i32(1024))
        r16_x64 = r16 * i32(64)
        q4_swz = (q4 ^ (r16 & i32(3))) * i32(16)
        r_out = lane.shrui(i32(2))
        q_out = lane & i32(3)
        r_out_x64 = r_out * i32(64)
        q_out_swz = (q_out ^ (r_out & i32(3))) * i32(16)
        q_out_x4 = q_out * i32(4)

        for mi in range_constexpr(wm16):
            m_base = f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
            r_loc = m_base + r_out
            for ni in range_constexpr(wn16):
                n_base = f.uniform_i32(col0 + (wave_n * i32(wn16) + i32(ni)) * i32(16))
                f.lds_store_v4i32(acc[mi * wn16 + ni], lds_c, r16_x64 + q4_swz)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                v4 = f.lds_load_v4f32(lds_c, r_out_x64 + q_out_swz)
                col_abs = n_base + q_out_x4
                st_voff = ((r_loc < tile_m_live) & (col_abs < n_cols)).select(
                    (r_loc * n_cols + col_abs) * i32(4), i32(_OOB_SENTINEL)
                )
                f.buf_store_v4i32(v4, part_buf, st_voff)
                fx.rocdl.s_waitcnt(lgkmcnt=0)


def _epilogue_cshuffle_swiglu_valu_nr(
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
    """Per-wave 16x16 CShuffle + BF16-exact NR-refined pure-VALU SiLU + per-32-col peaks."""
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

    m_bases = [
        f.uniform_i32((wave_m * i32(wm16) + i32(mi)) * i32(16))
        for mi in range_constexpr(wm16)
    ]
    row_scales = [
        f.buf_load_f32(xs_buf, (m_bases[mi] + r16) * i32(4), 0, 0)
        for mi in range_constexpr(wm16)
    ]

    for mi in range_constexpr(wm16):
        m_base = m_bases[mi]
        row_scale = row_scales[mi]
        for np in range_constexpr(wn16_half // 2):
            n_base = f.uniform_i32(col0 + (wave_n * i32(wn16_half) + i32(np * 2)) * i32(16))
            peak_col = f.uniform_i32(n_base.shrui(i32(5)))
            row_peak = f32(0.0)
            for nh in range_constexpr(2):
                ni = np * 2 + nh
                gv = Vec(ag[mi * wn16_half + ni])
                uv = Vec(au[mi * wn16_half + ni])
                h_vals = []
                for e in range_constexpr(4):
                    g_f32 = f32(gv[e]) * row_scale
                    u_f32 = f32(uv[e]) * row_scale
                    gu_pk = f.pk_bf16(g_f32, u_f32)
                    g_bf16_f32 = (gu_pk << i32(16)).bitcast(f32)
                    u_bf16_f32 = (gu_pk & i32(-65536)).bitcast(f32)
                    if const_expr(drop_silu):
                        silu_bf16_f32 = g_bf16_f32
                    else:
                        silu_raw = _fast_silu_bf16_exact_f32(f, fx, g_bf16_f32)
                        # Match BF16 LUT rounding of `silu(gate_bf16)` before `* up_bf16`
                        s_pk = f.pk_bf16(silu_raw, silu_raw)
                        silu_bf16_f32 = (s_pk << i32(16)).bitcast(f32)
                    h_vals.append(silu_bf16_f32 * u_bf16_f32)
                w0 = f.pk_bf16(h_vals[0], h_vals[1])
                w1 = f.pk_bf16(h_vals[2], h_vals[3])
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w0 << i32(16)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w0 & i32(-65536)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w1 << i32(16)).bitcast(f32))
                )
                row_peak = f.maxnum_f32(
                    row_peak, f.fabs_f32((w1 & i32(-65536)).bitcast(f32))
                )
                q16_w = i32(nh * 2) + q4_hi
                q16_swz = q16_w ^ r16_mod4
                f.lds_store_v2i32(
                    Vec.from_elements([w0, w1], i32),
                    lds_c,
                    r16_x64 + q16_swz * i32(16) + sub8_x8,
                )

            pk1 = f.maxnum_f32(
                row_peak,
                f.permlane16_swap_i32(row_peak.bitcast(i32), is_hi16).bitcast(f32),
            )
            pk_full = f.maxnum_f32(
                pk1,
                f.permlane32_swap_i32(pk1.bitcast(i32), is_upper32).bitcast(f32),
            )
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
# Builder 1: `build_v4_gemm_8w_16t`
# (Supports `128x256_2x4w` & `256x128_4x2w`, `u4d9` & `i8d9`, Standard & Stream-K!)
# ---------------------------------------------------------------------------


@functools.cache
def build_v4_gemm_8w_16t(
    c: V4GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """8-wave (`16` tiles/wave, `waves_per_eu=2`, `146 KiB` LDS) exact W4A8 GEMM:
      - `d9` zero-overflow `8 + 8` split dequant (`ni=0,1` in `[MEM 0]` w/ `lgkmcnt(10)`,
        `ni=2,3` co-issued in `[MFMA 0]`) + `100%` packed `v_pk_*` + `0` AGPRs!
      - `b_mode="u4"` (`Design 4A`): cooperative `u4 -> B-LDS` scheduled in the empty
        `[MEM 1]` & `[MEM 3]` phases (`0` weight sidecar VRAM, `2x` less HBM, `0 vmcnt(0)`!).
      - `b_mode="i8"` (`Design 4B`): direct async-G2S `i8` B-LDS (`0` unpack VALU!).
      - `streamk=True`: Lock-Free Persistent Hybrid DP + Stream-K (`grid = n_ctas`,
        `0` wave tail, `0` separate reduce launch, `0` spin-wait, `rep_diff == 0`!).
    """
    assert c.waves == 8 and c.k % GROUP == 0
    assert (c.bm, c.bn, c.mw, c.nw) in ((128, 256, 2, 4), (256, 128, 4, 2))
    assert c.b_mode in ("u4", "i8")
    groups_total = c.k // GROUP
    assert groups_total >= 2
    if c.streamk:
        assert c.sk == 1 and groups_total % 2 == 0
    else:
        assert groups_total % c.sk == 0 and (groups_total // c.sk) >= 2

    is_u4 = c.b_mode == "u4"
    centered_u4 = c.centered_u4
    four_term_off = not c.is_centered
    groups_static = groups_total // c.sk
    g_units_total = groups_total // 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16, wn16 = 4, 4
    m32_cnt = c.bm // 32  # 4 or 8
    n32_cnt = c.bn // 32  # 8 or 4
    n_a_dma = m32_cnt // 2  # 2 or 4
    n_b_dma = n32_cnt // 2  # 4 or 2
    u4_slots = 2 if n32_cnt == 8 else 1
    n_acc = 16

    a_stage_bytes = m32_cnt * 4096
    b_stage_bytes = n32_cnt * 4096
    stage_bytes = a_stage_bytes + b_stage_bytes  # 48 KiB
    ws_wave_stride = 256
    ws_off = 3 * stage_bytes  # 144 KiB
    ws_slot_bytes = 8 * ws_wave_stride  # 2 KiB per ping-pong ws slot (4 KiB total)
    lds_flag_off = ws_off + 2 * ws_slot_bytes  # 148 KiB
    lds_meta_off = lds_flag_off + 16
    smem_bytes = lds_meta_off + 112  # 148.125 KiB <= 160 KiB!
    n_dma_per_panel = n_a_dma + n_b_dma  # Always 6 for 128x256 and 256x128

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v4_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    # Exact 14-dword even kernarg preload header (08000e00, 0 pad, 0 unused args!)
    _karg_order = (
        (
            "p_qx", "p_qw", "p_ws", "p_sx",
            "m_rows", "n_cols", "m_blocks", "n_blocks", "dp_tiles", "sk_tiles",
        )
        if c.streamk
        else (
            "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
            "m_rows", "n_cols", "m_blocks", "n_blocks",
        )
    )

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(*_karg_order, force=preload)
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
        p_part: fx.Int64,
        p_flags: fx.Int64,
        dp_tiles: fx.Int32,
        sk_tiles: fx.Int32,
        n_ctas: fx.Int32,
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

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_s0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_s1 = f.uniform_i32(lds_ws_s0 + i32(ws_slot_bytes))
        lds_flag_addr = f.uniform_i32(smem + i32(lds_flag_off))
        lds_meta_addr = f.uniform_i32(smem + i32(lds_meta_off))
        oob = i32(_OOB_SENTINEL)

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_wave_rd_u = f.uniform_i32(smem + wave_m * i32(2 * 4096))
        b_wave_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(2 * 4096))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))
        ws_wave_soff = f.uniform_i32(wave_n * i32(2 * groups_total * 128))
        ws_voff = h * i32(groups_total * 128) + l32 * i32(4)
        ws_st_off = lane * i32(4)
        lane_x16 = lane * i32(16)
        q4x16 = q4 * i32(16)

        if const_expr(is_u4):
            a_lds_st_u = f.uniform_i32(smem + dma_lds_base)
            u4_n32_0 = f.uniform_i32(wave.shrui(i32(1)))
            u4_k64 = f.uniform_i32(wave & i32(1))
            u4_soff_0 = f.uniform_i32(u4_n32_0 * i32(32 * (c.k // 2)) + u4_k64 * i32(1024))
            if const_expr(u4_slots == 1):
                u4_lds_st_u = [
                    f.uniform_i32(
                        smem + i32(a_stage_bytes) + u4_n32_0 * i32(4096) + u4_k64 * i32(2048)
                    )
                ]
            else:
                u4_n32_1 = f.uniform_i32(u4_n32_0 + i32(4))
                u4_lds_st_u = [
                    f.uniform_i32(
                        smem + i32(a_stage_bytes) + u4_n32_0 * i32(4096) + u4_k64 * i32(2048)
                    ),
                    f.uniform_i32(
                        smem + i32(a_stage_bytes) + u4_n32_1 * i32(4096) + u4_k64 * i32(2048)
                    ),
                ]
        else:
            b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
            b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))

        zero_v4i = fx.as_ir_value(Vec.filled(4, 0, i32))
        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))

        def run_tile_kloop(m_block, n_block, g_lo, g_cnt_runtime, *, static_g: int | None):
            """100% Native-IR 8-wave ping-pong K-loop (`0` inline-asm MFMA/VALU,
            order-safe `vmcnt`, `0` VALU in `[MFMA 0..3]`, `0` spills):
              - `i8`: full 4-way spread dequant (`4+4+4+4` across `[MEM 0..3]`) + `vmcnt(6)`!
              - `u4`: zero-overlap pure-VMEM-to-VGPR (`768` cyc hiding) + batched-`ws` `[MEM 0]` dequant!"""
            m_b = _opt_barrier_s32(f, fx, m_block)
            n_b = _opt_barrier_s32(f, fx, n_block)
            row0 = f.uniform_i32(m_b * i32(c.bm))
            rem_m = f.uniform_i32(m_rows - row0)
            tile_m_live = f.uniform_i32(
                (rem_m < i32(c.bm)).select(
                    (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
                )
            )
            n32_total = f.uniform_i32(n_cols.shrui(i32(5)))
            b_n32_base = f.uniform_i32(n_b * i32(n32_cnt))
            n32_rem = f.uniform_i32(n32_total - b_n32_base)
            n32_live = f.uniform_i32(
                (n32_rem < i32(n32_cnt)).select(
                    (n32_rem > i32(0)).select(n32_rem, i32(0)), i32(n32_cnt)
                )
            )

            a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
            if const_expr(is_u4):
                b_buf = f.make_rsrc(
                    p_qw + i64(b_n32_base) * i64(32 * (c.k // 2)),
                    n32_live * i32(32 * (c.k // 2)),
                )
            else:
                b_buf = f.make_rsrc(
                    p_qw + i64(b_n32_base) * i64(32 * c.k),
                    n32_live * i32(32 * c.k),
                )
            ws_buf = f.make_rsrc(
                p_ws + i64(b_n32_base) * i64(groups_total * 128),
                n32_live * i32(groups_total * 128),
            )

            a_voffs, a_strides = [], []
            lane_a = _opt_barrier_i32(f, fx, lane)
            h_a = lane_a.shrui(i32(5))
            l32_a = lane_a & i32(31)
            for i in range_constexpr(n_a_dma):
                m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32_a < cnt).select(l32_a, cnt - i32(1))
                voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h_a) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_strides.append(f.uniform_i32(cnt * i32(128)))

            def dma_panel_i8(st_idx: int, p_abs):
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
                sb_p = _opt_barrier_s32(
                    f, fx, f.uniform_i32(b_base_soff + p_abs * i32(4096))
                )
                for i in range_constexpr(n_b_dma):
                    f.dma_g2s_async_b128(
                        b_buf,
                        f.uniform_i32(st_dma + i32(a_stage_bytes + i * 2 * 4096)),
                        b_dma_lane,
                        f.uniform_i32(sb_p + i32(i * 2 * 32 * c.k)),
                        c.weight_cache,
                    )

            def load_a_vmem(p_abs):
                return [
                    f.buf_load_v4i32(
                        a_buf, a_voffs[i], f.uniform_i32(p_abs * a_strides[i]), 0
                    )
                    for i in range_constexpr(n_a_dma)
                ]

            def store_a_lds(st_idx: int, va_list):
                dst = (
                    _opt_barrier_s32(f, fx, a_lds_st_u)
                    + i32(st_idx * stage_bytes)
                    + lane_x16
                )
                for i in range_constexpr(n_a_dma):
                    f.lds_store_v4i32(va_list[i], dst, i32(i * 2 * 4096))

            def load_b_u4(p_abs):
                soff0 = f.uniform_i32(p_abs * i32(2048) + u4_soff_0)
                if const_expr(u4_slots == 1):
                    return [f.buf_load_v4i32(b_buf, lane_x16, soff0, c.weight_cache)]
                return [
                    f.buf_load_v4i32(b_buf, lane_x16, soff0, c.weight_cache),
                    f.buf_load_v4i32(
                        b_buf,
                        lane_x16,
                        f.uniform_i32(soff0 + i32(4 * 32 * (c.k // 2))),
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

            def read_ab_k64(st_idx: int, k64_in_p: int):
                a_st = _opt_barrier_s32(f, fx, a_wave_rd_u) + i32(st_idx * stage_bytes)
                b_st = _opt_barrier_s32(f, fx, b_wave_rd_u) + i32(st_idx * stage_bytes)
                a_base = a_st + _opt_barrier_i32(f, fx, a_rd_lane)
                b_base = b_st + _opt_barrier_i32(f, fx, a_rd_lane)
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
                st_o = lane_x16.shrui(i32(2)) if const_expr(is_u4) else ws_st_off
                f.lds_store_f32(
                    f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)),
                    lds_slot,
                    st_o,
                )

            def read_ws_col(lds_slot, ni: int):
                return f.lds_load_v4f32(lds_slot, q4x16 + i32(ni * 64))

            def mfma_k64_native(a_ops, b_ops, dots_in, rst: bool):
                b_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32)) if const_expr(rst) else None
                out_d = list(dots_in)
                for ni in range_constexpr(4):
                    for mi in range_constexpr(4):
                        idx = mi * 4 + ni
                        out_d[idx] = f.mfma16_i8(
                            b_ops[ni], a_ops[mi], b_init if const_expr(rst) else out_d[idx]
                        )
                return out_d

            # --- Prologue: prime st0=(g_lo, p0) and st1=(g_lo, p1) ---
            p0_init = f.uniform_i32(g_lo << i32(1))
            p1_init = f.uniform_i32(p0_init + i32(1))
            if const_expr(is_u4):
                va_p0 = load_a_vmem(p0_init)
                vb_p0 = load_b_u4(p0_init)
                ws_cur = load_ws_raw(g_lo)
                va_cur = load_a_vmem(p1_init)
                vb_cur = load_b_u4(p1_init)
                store_a_lds(0, va_p0)
                unpack_store_b_u4(0, vb_p0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                ws_cur = load_ws_raw(g_lo)
                dma_panel_i8(0, p0_init)
                dma_panel_i8(1, p1_init)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(vmcnt=n_dma_per_panel)  # drains ws_cur + ALL 6 of st0!
                fx.rocdl.sched_barrier(0)
                va_cur, vb_cur = [], []
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
                wh_st = f.uniform_i32(_opt_barrier_s32(f, fx, wg_half))
                st_if = scf.IfOp(fx.as_ir_value(wh_st == i32(1)), [], has_else=False)
                with f.InsertionPoint(st_if.then_block):
                    fx.rocdl.s_barrier()
                    scf.YieldOp([])

            def group_step_st(
                g_abs, st0: int, is_first: bool, has_next: bool,
                dots_prev, acc, ws_raw, ws0_pre, ws_rd_lds, ws_wr_lds, va_p1, vb_p1,
            ):
                st1 = (st0 + 1) % 3
                st2 = (st0 + 2) % 3
                g_nxt = f.uniform_i32(g_abs + i32(1))
                p_nxt0 = f.uniform_i32(g_nxt << i32(1))
                p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))

                if const_expr(is_u4):
                    # ---- u4 [MEM 0]: batched-ws 16-tile dequant (dots dies BEFORE a0/b0 -> -84 VGPRs!) ----
                    if const_expr(not is_first):
                        ws_a = [read_ws_col(lds_ws_s0, ni) for ni in range_constexpr(4)]
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.rocdl.sched_barrier(0)
                        for ni in range_constexpr(4):
                            acc = _dequant_col_native(f, fx, Vec, dots_prev, acc, ws_a[ni], 4, 4, ni)
                        fx.rocdl.sched_barrier(0)
                    a0, b0 = read_ab_k64(st0, 0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 0]: 16 pure native MFMAs ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dots_cur = mfma_k64_native(a0, b0, dots_prev, True)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MEM 1]: store st1 (va_p1/vb_p1/u0/u1 die BEFORE a1/b1 -> -20 VGPRs!), prefetch p_nxt0, read a1/b1 ----
                    store_a_lds(st1, va_p1)
                    unpack_store_b_u4(st1, vb_p1)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(has_next):
                        va_p2 = load_a_vmem(p_nxt0)
                        vb_p2 = load_b_u4(p_nxt0)
                    a1, b1 = read_ab_k64(st0, 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 1] ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dots_cur = mfma_k64_native(a1, b1, dots_cur, False)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MEM 2]: load ws_nxt, read a2/b2 ----
                    if const_expr(has_next):
                        ws_nxt = load_ws_raw(g_nxt)
                    a2, b2 = read_ab_k64(st1, 0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 2] ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dots_cur = mfma_k64_native(a2, b2, dots_cur, False)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MEM 3]: store ws + st2 (va_p2/vb_p2/u0/u1 die BEFORE a3/b3 -> -20 VGPRs!), prefetch p_nxt1, read a3/b3 ----
                    store_ws_lds(ws_raw, lds_ws_s0)
                    if const_expr(has_next):
                        store_a_lds(st2, va_p2)
                        unpack_store_b_u4(st2, vb_p2)
                        fx.rocdl.sched_barrier(0)
                        va_p3 = load_a_vmem(p_nxt1)
                        vb_p3 = load_b_u4(p_nxt1)
                    a3, b3 = read_ab_k64(st1, 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 3] ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dots_cur = mfma_k64_native(a3, b3, dots_cur, False)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    return (
                        dots_cur,
                        acc,
                        ws_nxt if const_expr(has_next) else ws_raw,
                        ws0_pre,
                        ws_rd_lds,
                        ws_wr_lds,
                        va_p3 if const_expr(has_next) else va_p1,
                        vb_p3 if const_expr(has_next) else vb_p1,
                    )

                # ---- i8 [MEM 0]: DMA st2, drain ws0_pre, read ws1 + a0/b0, dequant ni=0 (64 cyc) ----
                if const_expr(has_next):
                    dma_panel_i8(st2, p_nxt0)
                    fx.rocdl.sched_barrier(0)
                if const_expr(not is_first):
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    ws1 = read_ws_col(ws_rd_lds, 1)
                a0, b0 = read_ab_k64(st0, 0)
                if const_expr(not is_first):
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_native(f, fx, Vec, dots_prev, acc, ws0_pre, 4, 4, 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 0]: 16 pure native MFMAs (256 cyc, 0 VALU!) ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dots_cur = mfma_k64_native(a0, b0, dots_prev, True)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MEM 1]: read a1/b1 + ws2, dequant ni=1, vmcnt(6) + lgkmcnt(0) ----
                a1, b1 = read_ab_k64(st0, 1)
                if const_expr(not is_first):
                    ws2 = read_ws_col(ws_rd_lds, 2)
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_native(f, fx, Vec, dots_prev, acc, ws1, 4, 4, 1)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(
                    vmcnt=n_dma_per_panel if const_expr(has_next) else 0,
                    lgkmcnt=0,
                )
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 1] ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dots_cur = mfma_k64_native(a1, b1, dots_cur, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MEM 2]: load ws_nxt + DMA st0, read ws3 + a2/b2, dequant ni=2 ----
                if const_expr(has_next):
                    ws_nxt = load_ws_raw(g_nxt)
                    dma_panel_i8(st0, p_nxt1)
                    fx.rocdl.sched_barrier(0)
                if const_expr(not is_first):
                    ws3 = read_ws_col(ws_rd_lds, 3)
                a2, b2 = read_ab_k64(st1, 0)
                if const_expr(not is_first):
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_native(f, fx, Vec, dots_prev, acc, ws2, 4, 4, 2)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 2] ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dots_cur = mfma_k64_native(a2, b2, dots_cur, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MEM 3]: read a3/b3, store ws_raw, dequant ni=3, vmcnt(6) + lgkmcnt(0), preload ws0_nxt ----
                a3, b3 = read_ab_k64(st1, 1)
                store_ws_lds(ws_raw, ws_wr_lds)
                if const_expr(not is_first):
                    fx.rocdl.sched_barrier(0)
                    acc = _dequant_col_native(f, fx, Vec, dots_prev, acc, ws3, 4, 4, 3)
                fx.rocdl.sched_barrier(0)
                if const_expr(has_next):
                    # Order-safe `vmcnt(6)` (NOT 7!): drains ALL 6 of st2 even if ws_nxt finished early!
                    fx.rocdl.s_waitcnt(vmcnt=n_dma_per_panel, lgkmcnt=0)
                else:
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                ws0_nxt = read_ws_col(ws_wr_lds, 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 3] ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dots_cur = mfma_k64_native(a3, b3, dots_cur, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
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

            def _pk(d_l, a_l, w_v, ws0_v, wrd, wwr, va_l, vb_l):
                if const_expr(is_u4):
                    vals = [*d_l, *a_l, w_v, *va_l, *vb_l]
                else:
                    vals = [*d_l, *a_l, w_v, ws0_v, wrd, wwr]
                return [fx.as_ir_value(v) for v in vals]

            def _upk(vals):
                d_l = list(vals[:n_acc])
                a_l = list(vals[n_acc : 2 * n_acc])
                off = 2 * n_acc
                w_v = i32(vals[off])
                if const_expr(is_u4):
                    va_l = list(vals[off + 1 : off + 1 + n_a_dma])
                    vb_l = list(vals[off + 1 + n_a_dma :])
                    return d_l, a_l, w_v, zero_v4f, lds_ws_s0, lds_ws_s0, va_l, vb_l
                ws0_v = vals[off + 1]
                wrd = f.uniform_i32(i32(vals[off + 2]))
                wwr = f.uniform_i32(i32(vals[off + 3]))
                return d_l, a_l, w_v, ws0_v, wrd, wwr, [], []

            # Peel group 0 (always has_next=True since groups_local >= 2!)
            dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur = group_step_st(
                g_lo, 0, True, True,
                [zero_v4i] * n_acc, [zero_v4f] * n_acc,
                ws_cur, zero_v4f, lds_ws_s1, lds_ws_s0, va_cur, vb_cur,
            )

            idx_ty = f.IndexType.get()
            if const_expr(static_g is not None):
                rem_g = static_g - 1
                body_triples = (rem_g - 1) // 3
                tail_g = rem_g - body_triples * 3
                if const_expr(body_triples > 0):
                    loop = scf.ForOp(
                        arith.ConstantOp(idx_ty, 0).result,
                        arith.ConstantOp(idx_ty, body_triples).result,
                        arith.ConstantOp(idx_ty, 1).result,
                        _pk(dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur),
                    )
                    with f.InsertionPoint(loop.body):
                        tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                        g0_t = f.uniform_i32(g_lo + i32(1) + tiv * i32(3))
                        st = _upk(list(loop.inner_iter_args))
                        st = group_step_st(g0_t, 2, False, True, *st)
                        st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                        st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                        scf.YieldOp(_pk(*st))
                    dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur = _upk(list(loop.results))

                st_rot = (2, 1, 0)
                g_tail_start = f.uniform_i32(g_lo + i32(1 + body_triples * 3))
                for ti in range_constexpr(tail_g):
                    dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur = group_step_st(
                        f.uniform_i32(g_tail_start + i32(ti)),
                        st_rot[ti % 3],
                        False,
                        ti < tail_g - 1,
                        dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur,
                    )
            else:
                # Runtime `g_cnt_runtime >= 2` (Stream-K slice!)
                rem_g_rt = f.uniform_i32(g_cnt_runtime - i32(1))
                body_triples_rt = f.uniform_i32((rem_g_rt - i32(1)) // i32(3))
                tail_g_rt = f.uniform_i32(rem_g_rt - body_triples_rt * i32(3))  # 1, 2, or 3!
                loop = scf.ForOp(
                    arith.ConstantOp(idx_ty, 0).result,
                    arith.IndexCastOp(idx_ty, fx.as_ir_value(body_triples_rt)).result,
                    arith.ConstantOp(idx_ty, 1).result,
                    _pk(dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur),
                )
                with f.InsertionPoint(loop.body):
                    tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                    g0_t = f.uniform_i32(g_lo + i32(1) + tiv * i32(3))
                    st = _upk(list(loop.inner_iter_args))
                    st = group_step_st(g0_t, 2, False, True, *st)
                    st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                    st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                    scf.YieldOp(_pk(*st))
                dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur = _upk(list(loop.results))

                g_tail0 = f.uniform_i32(g_lo + i32(1) + body_triples_rt * i32(3))
                if const_expr(is_u4):
                    res_tys = (
                        [T.vec(4, T.i32)] * n_acc
                        + [T.vec(4, T.f32)] * n_acc
                        + [T.i32]
                        + [T.vec(4, T.i32)] * (n_a_dma + u4_slots)
                    )
                else:
                    res_tys = (
                        [T.vec(4, T.i32)] * n_acc
                        + [T.vec(4, T.f32)] * n_acc
                        + [T.i32, T.vec(4, T.f32), T.i32, T.i32]
                    )

                if_t1 = scf.IfOp(fx.as_ir_value(tail_g_rt == i32(1)), res_tys, has_else=True)
                with f.InsertionPoint(if_t1.then_block):
                    st1 = group_step_st(
                        g_tail0, 2, False, False,
                        dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur,
                    )
                    scf.YieldOp(_pk(*st1))
                with f.InsertionPoint(if_t1.else_block):
                    st_m = group_step_st(
                        g_tail0, 2, False, True,
                        dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur,
                    )
                    if_t2 = scf.IfOp(fx.as_ir_value(tail_g_rt == i32(2)), res_tys, has_else=True)
                    with f.InsertionPoint(if_t2.then_block):
                        st2 = group_step_st(f.uniform_i32(g_tail0 + i32(1)), 1, False, False, *st_m)
                        scf.YieldOp(_pk(*st2))
                    with f.InsertionPoint(if_t2.else_block):
                        st3a = group_step_st(f.uniform_i32(g_tail0 + i32(1)), 1, False, True, *st_m)
                        st3b = group_step_st(f.uniform_i32(g_tail0 + i32(2)), 0, False, False, *st3a)
                        scf.YieldOp(_pk(*st3b))
                    scf.YieldOp(list(if_t2.results))
                dots, acc, ws_cur, ws0_cur, ws_rd, ws_wr, va_cur, vb_cur = _upk(list(if_t1.results))

            if const_expr(not inject_race):
                wh_en = f.uniform_i32(_opt_barrier_s32(f, fx, wg_half))
                en_if = scf.IfOp(fx.as_ir_value(wh_en == i32(0)), [], has_else=False)
                with f.InsertionPoint(en_if.then_block):
                    fx.rocdl.s_barrier()
                    scf.YieldOp([])
            fx.rocdl.sched_barrier(0)

            # Final drain for last group
            if const_expr(is_u4):
                ws_all_f = [read_ws_col(lds_ws_s0, ni) for ni in range_constexpr(4)]
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                ws_f1 = read_ws_col(ws_rd, 1)
                ws_f2 = read_ws_col(ws_rd, 2)
                ws_f3 = read_ws_col(ws_rd, 3)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                ws_all_f = (ws0_cur, ws_f1, ws_f2, ws_f3)
            for ni in range_constexpr(4):
                acc = _dequant_col_native(f, fx, Vec, dots, acc, ws_all_f[ni], 4, 4, ni)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            return acc

        def finalize_tile_gemm(
            acc, m_b, n_b, *, p_sx_e, p_c_e, p_xs_e, p_y_e, add_offset: bool, sk_out: int, split_id
        ):
            # AKLR E65: opaque lane copy prevents LLVM LICM from hoisting 11 epilogue VGPRs across pers_loop!
            lane_e = _opt_barrier_i32(f, fx, lane)
            r16_e = lane_e & i32(15)
            q4_e = lane_e.shrui(i32(4))
            row0 = f.uniform_i32(m_b * i32(c.bm))
            col0 = f.uniform_i32(n_b * i32(c.bn))
            rem_m = f.uniform_i32(m_rows - row0)
            tile_m_live = f.uniform_i32(
                (rem_m < i32(c.bm)).select(
                    (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
                )
            )
            if const_expr(add_offset):
                sx_buf = f.make_rsrc(
                    p_sx_e + i64(row0) * i64(groups_total * 4),
                    tile_m_live * i32(groups_total * 4),
                )
                g_chunks = (groups_total + 31) // 32
                n16_blk = c.bn // 16
                n16_total = f.uniform_i32(n_cols.shrui(i32(4)))
                c_n16_base = f.uniform_i32(n_b * i32(n16_blk))
                n16_rem = f.uniform_i32(n16_total - c_n16_base)
                n16_live = f.uniform_i32(
                    (n16_rem < i32(n16_blk)).select(
                        (n16_rem > i32(0)).select(n16_rem, i32(0)), i32(n16_blk)
                    )
                )
                c_buf = f.make_rsrc(
                    p_c_e + i64(c_n16_base) * i64(g_chunks * 2048),
                    n16_live * i32(g_chunks * 2048),
                )
                acc = _offset_corr_16x16_bf16x2_post_gemm(
                    f, fx, wm16=4, wn16=4, groups_total=groups_total,
                    sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                    rem_m=rem_m, r16=r16_e, q4=q4_e, lane_x16=lane_e * i32(16),
                    acc_init=acc, four_term=four_term_off, wrong_offset=wrong_offset,
                )
                fx.rocdl.sched_barrier(0)
            _epilogue_cshuffle_gemm_v4(
                f, fx, Vec, acc, sk=sk_out, wm16=4, wn16=4, wave=wave,
                wave_m=wave_m, wave_n=wave_n, lane=lane_e, r16=r16_e, q4=q4_e,
                smem=smem, row0=row0, col0=col0, m_rows=m_rows, n_cols=n_cols,
                tile_m_live=tile_m_live, split_id=split_id, p_xs=p_xs_e, p_y=p_y_e,
            )

        if const_expr(not c.streamk):
            split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
            g_lo = f.uniform_i32(split_id * i32(groups_static)) if const_expr(c.sk > 1) else i32(0)
            acc = run_tile_kloop(
                m_block, n_block, g_lo, i32(groups_static), static_g=groups_static
            )
            if const_expr(c.sk == 1):
                finalize_tile_gemm(
                    acc, m_block, n_block,
                    p_sx_e=p_sx, p_c_e=p_c, p_xs_e=p_xs, p_y_e=p_y,
                    add_offset=True, sk_out=1, split_id=i32(0),
                )
            else:
                row0 = f.uniform_i32(m_block * i32(c.bm))
                rem_m = f.uniform_i32(m_rows - row0)
                tile_m_live = f.uniform_i32(
                    (rem_m < i32(c.bm)).select(
                        (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
                    )
                )
                if_s0 = scf.IfOp(fx.as_ir_value(split_id == i32(0)), [T.vec(4, T.f32)] * n_acc, has_else=True)
                with f.InsertionPoint(if_s0.then_block):
                    sx_buf = f.make_rsrc(
                        p_sx + i64(row0) * i64(groups_total * 4),
                        tile_m_live * i32(groups_total * 4),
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
                    acc_s0 = _offset_corr_16x16_bf16x2_post_gemm(
                        f, fx, wm16=4, wn16=4, groups_total=groups_total,
                        sx_buf=sx_buf, c_buf=c_buf, wave_m=wave_m, wave_n=wave_n,
                        rem_m=rem_m, r16=r16, q4=q4, lane_x16=lane * i32(16),
                        acc_init=acc, four_term=four_term_off, wrong_offset=wrong_offset,
                    )
                    scf.YieldOp([fx.as_ir_value(v) for v in acc_s0])
                with f.InsertionPoint(if_s0.else_block):
                    scf.YieldOp([fx.as_ir_value(v) for v in acc])
                finalize_tile_gemm(
                    list(if_s0.results), m_block, n_block,
                    p_sx_e=p_sx, p_c_e=p_c, p_xs_e=p_xs, p_y_e=p_y,
                    add_offset=False, sk_out=c.sk, split_id=split_id,
                )
        else:
            # --- UNIFIED SINGLE-LOOP LOCK-FREE PERSISTENT HYBRID DP + STREAM-K ---
            # Compute Stream-K WG geometry ONCE at entry and stash cold pointers + geom
            # into 100 bytes of read-only LDS (`lds_meta_addr`) so ZERO cold SGPRs live
            # across `run_tile_kloop` -> literal `sp=0/0` AND zero divisions in `pers_loop`!
            is_xcd_mult = (n_ctas & i32(7)) == i32(0)
            lwg_xcd = f.uniform_i32((wg & i32(7)) * n_ctas.shrui(i32(3)) + wg.shrui(i32(3)))
            lwg0 = f.uniform_i32(is_xcd_mult.select(lwg_xcd, wg))
            dp_r0 = f.uniform_i32(dp_tiles // n_ctas)
            has_sk0 = sk_tiles > i32(0)
            tot_u0 = f.uniform_i32(has_sk0.select(sk_tiles * i32(g_units_total), n_ctas))
            q_u0 = f.uniform_i32(tot_u0 // n_ctas)
            r_u0 = f.uniform_i32(tot_u0 - q_u0 * n_ctas)
            w_min_r0 = f.uniform_i32((lwg0 < r_u0).select(lwg0, r_u0))
            w_start0 = f.uniform_i32(lwg0 * q_u0 + w_min_r0)
            w1_0 = f.uniform_i32(lwg0 + i32(1))
            w1_min_r0 = f.uniform_i32((w1_0 < r_u0).select(w1_0, r_u0))
            w_end0 = f.uniform_i32(w1_0 * q_u0 + w1_min_r0)
            t_first0 = f.uniform_i32(w_start0 // i32(g_units_total))
            t_last0 = f.uniform_i32((w_end0 - i32(1)) // i32(g_units_total))
            sk_sl0 = f.uniform_i32(has_sk0.select(t_last0 - t_first0 + i32(1), i32(0)))
            total_slices = f.uniform_i32(dp_r0 + sk_sl0)

            if_meta = scf.IfOp(fx.as_ir_value(tid == i32(0)), [], has_else=False)
            with f.InsertionPoint(if_meta.then_block):
                mb_w = _opt_barrier_i32(f, fx, lds_meta_addr)
                _lds_stash_i64(f, fx, p_sx, mb_w, 0)
                _lds_stash_i64(f, fx, p_c, mb_w, 2)
                _lds_stash_i64(f, fx, p_xs, mb_w, 4)
                _lds_stash_i64(f, fx, p_y, mb_w, 6)
                _lds_stash_i64(f, fx, p_part, mb_w, 8)
                _lds_stash_i64(f, fx, p_flags, mb_w, 10)
                _lds_stash_i32(f, fx, m_blocks, mb_w, 14)
                _lds_stash_i32(f, fx, n_blocks, mb_w, 15)
                _lds_stash_i32(f, fx, dp_tiles, mb_w, 16)
                _lds_stash_i32(f, fx, n_ctas, mb_w, 17)
                _lds_stash_i32(f, fx, lwg0, mb_w, 18)
                _lds_stash_i32(f, fx, dp_r0, mb_w, 19)
                _lds_stash_i32(f, fx, q_u0, mb_w, 20)
                _lds_stash_i32(f, fx, r_u0, mb_w, 21)
                _lds_stash_i32(f, fx, w_start0, mb_w, 22)
                _lds_stash_i32(f, fx, w_end0, mb_w, 23)
                _lds_stash_i32(f, fx, t_first0, mb_w, 24)
                scf.YieldOp([])
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.s_barrier()

            idx_ty = f.IndexType.get()
            pers_loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.IndexCastOp(idx_ty, fx.as_ir_value(total_slices)).result,
                arith.ConstantOp(idx_ty, 1).result,
                [],
            )
            with f.InsertionPoint(pers_loop.body):
                si_iv = f.uniform_i32(arith.IndexCastOp(T.i32, pers_loop.induction_variable).result)
                mb_r0 = _opt_barrier_i32(f, fx, lds_meta_addr)
                m_blk_p = _lds_reload_s32(f, fx, mb_r0, 14)
                n_blk_p = _lds_reload_s32(f, fx, mb_r0, 15)
                dp_t_p = _lds_reload_s32(f, fx, mb_r0, 16)
                n_ct_p = _lds_reload_s32(f, fx, mb_r0, 17)
                lwg_p = _lds_reload_s32(f, fx, mb_r0, 18)
                dp_rp = _lds_reload_s32(f, fx, mb_r0, 19)
                ws_p = _lds_reload_s32(f, fx, mb_r0, 22)
                we_p = _lds_reload_s32(f, fx, mb_r0, 23)
                tf_p = _lds_reload_s32(f, fx, mb_r0, 24)
                is_dp_p = si_iv < dp_rp
                pid_dp_p = f.uniform_i32(si_iv * n_ct_p + lwg_p)
                t_sk_p = f.uniform_i32(tf_p + (si_iv - dp_rp))
                pid_p = f.uniform_i32(is_dp_p.select(pid_dp_p, dp_t_p + t_sk_p))
                mb_p, nb_p = _pid_to_mn_block(f, fx, pid_p, m_blk_p, n_blk_p, c.gm)
                tu0_p = f.uniform_i32(t_sk_p * i32(g_units_total))
                tu1_p = f.uniform_i32(tu0_p + i32(g_units_total))
                ulo_p = f.uniform_i32((ws_p > tu0_p).select(ws_p, tu0_p))
                uhi_p = f.uniform_i32((we_p < tu1_p).select(we_p, tu1_p))
                g_lo_p = f.uniform_i32(is_dp_p.select(i32(0), (ulo_p - tu0_p) * i32(2)))
                g_cnt_p = f.uniform_i32(is_dp_p.select(i32(groups_total), (uhi_p - ulo_p) * i32(2)))

                acc_s = run_tile_kloop(mb_p, nb_p, g_lo_p, g_cnt_p, static_g=None)

                # Post-K-loop: reload Stream-K scalars via 1 VGPR base (`-23` VGPRs vs LICM!)
                si_e = _opt_barrier_s32(f, fx, si_iv)
                mb_r1 = _opt_barrier_i32(f, fx, lds_meta_addr)
                m_blk_e = _lds_reload_s32(f, fx, mb_r1, 14)
                n_blk_e = _lds_reload_s32(f, fx, mb_r1, 15)
                dp_t_e = _lds_reload_s32(f, fx, mb_r1, 16)
                n_ct_e = _lds_reload_s32(f, fx, mb_r1, 17)
                lwg_e = _lds_reload_s32(f, fx, mb_r1, 18)
                dp_re = _lds_reload_s32(f, fx, mb_r1, 19)
                q_u = _lds_reload_s32(f, fx, mb_r1, 20)
                r_u = _lds_reload_s32(f, fx, mb_r1, 21)
                w_start = _lds_reload_s32(f, fx, mb_r1, 22)
                tf_e = _lds_reload_s32(f, fx, mb_r1, 24)
                is_dp_e = si_e < dp_re
                t_sk = f.uniform_i32(tf_e + (si_e - dp_re))
                pid_e = f.uniform_i32(is_dp_e.select(si_e * n_ct_e + lwg_e, dp_t_e + t_sk))
                mb_e, nb_e = _pid_to_mn_block(f, fx, pid_e, m_blk_e, n_blk_e, c.gm)

                tile_u0 = f.uniform_i32(t_sk * i32(g_units_total))
                u1_m1 = f.uniform_i32(tile_u0 + i32(g_units_total - 1))
                big_end = f.uniform_i32(r_u * (q_u + i32(1)))
                wf_a = f.uniform_i32(tile_u0 // (q_u + i32(1)))
                wf_b = f.uniform_i32(r_u + (tile_u0 - big_end) // q_u)
                w_first = f.uniform_i32((tile_u0 < big_end).select(wf_a, wf_b))
                wl_a = f.uniform_i32(u1_m1 // (q_u + i32(1)))
                wl_b = f.uniform_i32(r_u + (u1_m1 - big_end) // q_u)
                w_last = f.uniform_i32((u1_m1 < big_end).select(wl_a, wl_b))
                s_t = f.uniform_i32(is_dp_e.select(i32(1), w_last - w_first + i32(1)))

                fin_tys = [T.i32] + [T.vec(4, T.f32)] * n_acc
                z_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
                if_full = scf.IfOp(fx.as_ir_value(s_t == i32(1)), fin_tys, has_else=True)
                with f.InsertionPoint(if_full.then_block):
                    scf.YieldOp([fx.as_ir_value(i32(1)), *[fx.as_ir_value(v) for v in acc_s]])
                with f.InsertionPoint(if_full.else_block):
                    mb_r2 = _opt_barrier_i32(f, fx, lds_meta_addr)
                    p_part_e = _lds_reload_s64(f, fx, mb_r2, 8)
                    p_flags_e = _lds_reload_s64(f, fx, mb_r2, 10)
                    part_buf = f.make_rsrc(p_part_e, i32(2 * _STREAMK_MAX_CTAS * 131072))
                    is_tail_sl = (w_start < tile_u0).select(i32(1), i32(0))
                    my_slot = f.uniform_i32(lwg_e * i32(2) + is_tail_sl)
                    is_last = _sk_store_and_arrive_16t(
                        f, fx, Vec, acc_s,
                        part_buf=part_buf, p_flags=p_flags_e,
                        slot_id=my_slot, t_sk=t_sk, s_t=s_t,
                        wave=wave, lane=lane, lds_flag_addr=lds_flag_addr,
                        inject_race=inject_race,
                    )
                    if_fin = scf.IfOp(fx.as_ir_value(is_last), fin_tys, has_else=True)
                    with f.InsertionPoint(if_fin.then_block):
                        acc_red = _sk_reset_and_reduce_16t(
                            f, fx, Vec,
                            part_buf=part_buf, p_flags=p_flags_e,
                            t_sk=t_sk, w_first=w_first, w_last=w_last,
                            tile_u0=tile_u0, q_u=q_u, r_u=r_u,
                            wave=wave, lane=lane,
                        )
                        scf.YieldOp([fx.as_ir_value(i32(1)), *[fx.as_ir_value(v) for v in acc_red]])
                    with f.InsertionPoint(if_fin.else_block):
                        scf.YieldOp([fx.as_ir_value(i32(0)), *[z_v4f] * n_acc])
                    scf.YieldOp(list(if_fin.results))

                do_fin_g = f.uniform_i32(i32(if_full.results[0]))
                if_do_fin = scf.IfOp(fx.as_ir_value(do_fin_g != i32(0)), [], has_else=False)
                with f.InsertionPoint(if_do_fin.then_block):
                    mb_r3 = _opt_barrier_i32(f, fx, lds_meta_addr)
                    p_sx_e = _lds_reload_s64(f, fx, mb_r3, 0)
                    p_c_e = _lds_reload_s64(f, fx, mb_r3, 2)
                    p_xs_e = _lds_reload_s64(f, fx, mb_r3, 4)
                    p_y_e = _lds_reload_s64(f, fx, mb_r3, 6)
                    finalize_tile_gemm(
                        list(if_full.results[1:]), mb_e, nb_e,
                        p_sx_e=p_sx_e, p_c_e=p_c_e, p_xs_e=p_xs_e, p_y_e=p_y_e,
                        add_offset=True, sk_out=1, split_id=i32(0),
                    )
                    scf.YieldOp([])

                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                scf.YieldOp([])

    @f.flyc.jit
    def launch(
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
        p_part: fx.Int64,
        p_flags: fx.Int64,
        dp_tiles: fx.Int32,
        sk_tiles: fx.Int32,
        n_ctas: fx.Int32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_cols=n_cols, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_y=p_y, p_part=p_part, p_flags=p_flags,
            dp_tiles=dp_tiles, sk_tiles=sk_tiles, n_ctas=n_ctas,
        ).launch(grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Builder 2: `build_v4_swiglu_8w_16t`
# (Supports `128x128h_2x4w` & `256x64h_4x2w`, `u4d9` & `i8d9`, Standard & Stream-K!)
# ---------------------------------------------------------------------------


@functools.cache
def build_v4_swiglu_8w_16t(
    c: V4SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """8-wave (`16` tiles/wave = `8` gate + `8` up, `waves_per_eu=2`, `146 KiB` LDS)
    exact W4A8 fused `gate_up + BF16-exact NR-VALU SiLU + per-32-col peaks`:
      - `d9` zero-overflow `8 + 8` split dequant (`ni=0` g+u in `[MEM 0]` w/ `lgkmcnt(10)`,
        `ni=1` g+u co-issued in `[MFMA 0]`) + `100%` packed `v_pk_*` + `0` AGPRs!
      - `b_mode="u4"` (`Design 4A`): cooperative `u4 -> B-LDS` hidden in `[MEM 1]` & `[MEM 3]`!
      - `b_mode="i8"` (`Design 4B`): direct async-G2S `i8` B-LDS!
      - `streamk=True`: Lock-Free 256-CU Hybrid DP + Stream-K (`512` zero-overhead DP tiles
        + `112` Stream-K tail tiles on `M = 512`, `0` spin-wait, `rep_diff == 0`!)!
    """
    assert c.waves == 8 and c.k % GROUP == 0
    assert (c.bm, c.bn_half, c.mw, c.nw) in ((128, 128, 2, 4), (256, 64, 4, 2))
    assert c.b_mode in ("u4", "i8")
    groups_total = c.k // GROUP
    assert groups_total >= 2
    if c.streamk:
        assert groups_total % 2 == 0

    is_u4 = c.b_mode == "u4"
    centered_u4 = c.centered_u4
    four_term_off = not c.is_centered
    g_units_total = groups_total // 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm16, wn16_h = 4, 2  # 8 gate + 8 up = 16 tiles/wave
    n_acc_h = 8
    m32_cnt = c.bm // 32  # 4 or 8
    n32_h = c.bn_half // 32  # 4 or 2
    n_a_dma = m32_cnt // 2  # 2 or 4
    n_b_dma_h = n32_h // 2  # 2 or 1
    u4_slots = 2 if n32_h == 4 else 1

    a_stage_bytes = m32_cnt * 4096  # 16 or 32 KiB
    b_half_bytes = n32_h * 4096  # 16 or 8 KiB
    stage_bytes = a_stage_bytes + 2 * b_half_bytes  # 48 KiB
    ws_wave_stride = 256
    ws_off = 3 * stage_bytes  # 144 KiB
    ws_slot_bytes = 8 * ws_wave_stride  # 2 KiB per ping-pong ws slot (4 KiB total)
    lds_flag_off = ws_off + 2 * ws_slot_bytes  # 148 KiB
    lds_meta_off = lds_flag_off + 16
    smem_bytes = lds_meta_off + 112  # 148.125 KiB <= 160 KiB!
    n_dma_per_panel = n_a_dma + 2 * n_b_dma_h  # Always 6 for 128x128h and 256x64h

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v4_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    # Exact 14-dword even kernarg preload header (08000e00, 0 pad, 0 unused args!)
    _karg_order = (
        (
            "p_qx", "p_qw", "p_ws", "p_sx",
            "m_rows", "n_half", "m_blocks", "n_blocks", "dp_tiles", "sk_tiles",
        )
        if c.streamk
        else (
            "p_qx", "p_qw", "p_sx", "p_ws", "p_c",
            "m_rows", "n_half", "m_blocks", "n_blocks",
        )
    )

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(*_karg_order, force=preload)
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
        p_part: fx.Int64,
        p_flags: fx.Int64,
        dp_tiles: fx.Int32,
        sk_tiles: fx.Int32,
        n_ctas: fx.Int32,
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

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_ws_s0 = f.uniform_i32(smem + i32(ws_off) + wave * i32(ws_wave_stride))
        lds_ws_s1 = f.uniform_i32(lds_ws_s0 + i32(ws_slot_bytes))
        lds_flag_addr = f.uniform_i32(smem + i32(lds_flag_off))
        lds_meta_addr = f.uniform_i32(smem + i32(lds_meta_off))
        oob = i32(_OOB_SENTINEL)

        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        u_ws_byte_off = f.uniform_i32(half_n32_total * i32(groups_total * 128))
        u_b_byte_off = f.uniform_i32(
            half_n32_total * i32(32 * (c.k // 2) if const_expr(is_u4) else 32 * c.k)
        )

        a_rd_lane = q4 * i32(512) + r16 * i32(16)
        a_wave_rd_u = f.uniform_i32(smem + wave_m * i32(2 * 4096))
        bg_wave_rd_u = f.uniform_i32(smem + i32(a_stage_bytes) + wave_n * i32(4096))
        dma_lds_base = f.uniform_i32(wg_half * i32(4096) + w_in4 * i32(1024))
        ws_wave_soff = f.uniform_i32(wave_n * i32(groups_total * 128))
        ws_voff = h * u_ws_byte_off + l32 * i32(4)
        ws_st_off = lane * i32(4)
        lane_x16 = lane * i32(16)
        q4x16 = q4 * i32(16)

        if const_expr(is_u4):
            a_lds_st_u = f.uniform_i32(smem + dma_lds_base)
            u4_k64 = f.uniform_i32(wave & i32(1))
            if const_expr(u4_slots == 1):
                # 256x64h: 2 gate n32 + 2 up n32 = 4 n32 * 2 k64 = 8 blocks = 1 per wave!
                u4_is_up = f.uniform_i32(wave.shrui(i32(2)))  # 0=gate, 1=up
                u4_n32_h = f.uniform_i32((wave.shrui(i32(1))) & i32(1))
                u4_soff_0 = f.uniform_i32(
                    u4_is_up * u_b_byte_off
                    + u4_n32_h * i32(32 * (c.k // 2))
                    + u4_k64 * i32(1024)
                )
                u4_lds_st_u = [
                    f.uniform_i32(
                        smem
                        + i32(a_stage_bytes)
                        + u4_is_up * i32(b_half_bytes)
                        + u4_n32_h * i32(4096)
                        + u4_k64 * i32(2048)
                    )
                ]
            else:
                # 128x128h: 4 gate n32 + 4 up n32 = 8 n32 * 2 k64 = 16 blocks = 2 per wave!
                u4_n32_h = f.uniform_i32(wave.shrui(i32(1)))  # 0..3
                u4_soff_0 = f.uniform_i32(u4_n32_h * i32(32 * (c.k // 2)) + u4_k64 * i32(1024))
                lds_g = f.uniform_i32(
                    smem + i32(a_stage_bytes) + u4_n32_h * i32(4096) + u4_k64 * i32(2048)
                )
                u4_lds_st_u = [lds_g, f.uniform_i32(lds_g + i32(b_half_bytes))]
        else:
            b_dma_lane = ((w_in4 * i32(2) + h) * i32(32) + l32) * i32(16)
            b_base_soff = f.uniform_i32(wg_half * i32(32 * c.k))

        zero_v4i = fx.as_ir_value(Vec.filled(4, 0, i32))
        zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))

        def run_tile_kloop_gu(m_block, n_block, g_lo, g_cnt_runtime, *, static_g: int | None):
            m_b = _opt_barrier_s32(f, fx, m_block)
            n_b = _opt_barrier_s32(f, fx, n_block)
            row0 = f.uniform_i32(m_b * i32(c.bm))
            rem_m = f.uniform_i32(m_rows - row0)
            tile_m_live = f.uniform_i32(
                (rem_m < i32(c.bm)).select(
                    (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
                )
            )
            b_g_off = f.uniform_i32(n_b * i32(n32_h))
            a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
            b_stride = 32 * (c.k // 2) if const_expr(is_u4) else 32 * c.k
            b_buf = f.make_rsrc(
                p_qw + i64(b_g_off) * i64(b_stride),
                (half_n32_total + i32(n32_h)) * i32(b_stride),
            )
            ws_buf = f.make_rsrc(
                p_ws + i64(b_g_off) * i64(groups_total * 128),
                (half_n32_total + i32(n32_h)) * i32(groups_total * 128),
            )

            a_voffs, a_strides = [], []
            lane_a = _opt_barrier_i32(f, fx, lane)
            h_a = lane_a.shrui(i32(5))
            l32_a = lane_a & i32(31)
            for i in range_constexpr(n_a_dma):
                m32_idx = f.uniform_i32(i32(i * 2) + wg_half)
                sub_rem = f.uniform_i32(rem_m - m32_idx * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32_a < cnt).select(l32_a, cnt - i32(1))
                voff = m32_idx * i32(32 * c.k) + ((w_in4 * i32(2) + h_a) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))
                a_strides.append(f.uniform_i32(cnt * i32(128)))

            def dma_panel_i8(st_idx: int, p_abs):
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
                sb_g = _opt_barrier_s32(
                    f, fx, f.uniform_i32(b_base_soff + p_abs * i32(4096))
                )
                for i in range_constexpr(n_b_dma_h):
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

            def load_a_vmem(p_abs):
                return [
                    f.buf_load_v4i32(
                        a_buf, a_voffs[i], f.uniform_i32(p_abs * a_strides[i]), 0
                    )
                    for i in range_constexpr(n_a_dma)
                ]

            def store_a_lds(st_idx: int, va_list):
                dst = (
                    _opt_barrier_s32(f, fx, a_lds_st_u)
                    + i32(st_idx * stage_bytes)
                    + lane_x16
                )
                for i in range_constexpr(n_a_dma):
                    f.lds_store_v4i32(va_list[i], dst, i32(i * 2 * 4096))

            def load_b_u4(p_abs):
                soff0 = f.uniform_i32(p_abs * i32(2048) + u4_soff_0)
                if const_expr(u4_slots == 1):
                    return [f.buf_load_v4i32(b_buf, lane_x16, soff0, c.weight_cache)]
                return [
                    f.buf_load_v4i32(b_buf, lane_x16, soff0, c.weight_cache),
                    f.buf_load_v4i32(
                        b_buf,
                        lane_x16,
                        f.uniform_i32(soff0 + u_b_byte_off),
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

            def read_ab_k64(st_idx: int, k64_in_p: int):
                a_st = _opt_barrier_s32(f, fx, a_wave_rd_u) + i32(st_idx * stage_bytes)
                b_st = _opt_barrier_s32(f, fx, bg_wave_rd_u) + i32(st_idx * stage_bytes)
                a_base = a_st + _opt_barrier_i32(f, fx, a_rd_lane)
                b_base = b_st + _opt_barrier_i32(f, fx, a_rd_lane)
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
                st_o = lane_x16.shrui(i32(2)) if const_expr(is_u4) else ws_st_off
                f.lds_store_f32(
                    f.unpack_ws_f16_lo(_opt_barrier_i32(f, fx, ws_raw)),
                    lds_slot,
                    st_o,
                )

            def read_ws_gu(lds_slot, slot_idx: int):
                # 0=gate ni=0, 1=gate ni=1, 2=up ni=0, 3=up ni=1
                return f.lds_load_v4f32(lds_slot, q4x16 + i32(slot_idx * 64))

            def mfma_gu_native(a_ops, bg, bu, dg_in, du_in, rst: bool):
                b_init = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32)) if const_expr(rst) else None
                odg, odu = list(dg_in), list(du_in)
                for ni in range_constexpr(2):
                    for mi in range_constexpr(4):
                        idx = mi * 2 + ni
                        odg[idx] = f.mfma16_i8(
                            bg[ni], a_ops[mi], b_init if const_expr(rst) else odg[idx]
                        )
                        odu[idx] = f.mfma16_i8(
                            bu[ni], a_ops[mi], b_init if const_expr(rst) else odu[idx]
                        )
                return odg, odu

            p0_init = f.uniform_i32(g_lo << i32(1))
            p1_init = f.uniform_i32(p0_init + i32(1))
            if const_expr(is_u4):
                va_p0 = load_a_vmem(p0_init)
                vb_p0 = load_b_u4(p0_init)
                ws_cur = load_ws_raw(g_lo)
                va_cur = load_a_vmem(p1_init)
                vb_cur = load_b_u4(p1_init)
                store_a_lds(0, va_p0)
                unpack_store_b_u4(0, vb_p0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                ws_cur = load_ws_raw(g_lo)
                dma_panel_i8(0, p0_init)
                dma_panel_i8(1, p1_init)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(vmcnt=n_dma_per_panel)  # drains ws_cur + ALL 6 of st0!
                fx.rocdl.sched_barrier(0)
                va_cur, vb_cur = [], []
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
                wh_st = f.uniform_i32(_opt_barrier_s32(f, fx, wg_half))
                st_if = scf.IfOp(fx.as_ir_value(wh_st == i32(1)), [], has_else=False)
                with f.InsertionPoint(st_if.then_block):
                    fx.rocdl.s_barrier()
                    scf.YieldOp([])

            def group_step_st(
                g_abs, st0: int, is_first: bool, has_next: bool,
                dg_prev, du_prev, ag, au, ws_raw, wsg0_pre, ws_rd_lds, ws_wr_lds, va_p1, vb_p1,
            ):
                st1 = (st0 + 1) % 3
                st2 = (st0 + 2) % 3
                g_nxt = f.uniform_i32(g_abs + i32(1))
                p_nxt0 = f.uniform_i32(g_nxt << i32(1))
                p_nxt1 = f.uniform_i32(p_nxt0 + i32(1))

                if const_expr(is_u4):
                    # ---- u4 [MEM 0]: batched-ws 16-tile dequant (dots dies BEFORE a0/bg0/bu0 -> -84 VGPRs!) ----
                    if const_expr(not is_first):
                        ws_gu = [read_ws_gu(lds_ws_s0, si) for si in range_constexpr(4)]
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.rocdl.sched_barrier(0)
                        ag = _dequant_col_native(f, fx, Vec, dg_prev, ag, ws_gu[0], 4, 2, 0)
                        au = _dequant_col_native(f, fx, Vec, du_prev, au, ws_gu[2], 4, 2, 0)
                        ag = _dequant_col_native(f, fx, Vec, dg_prev, ag, ws_gu[1], 4, 2, 1)
                        au = _dequant_col_native(f, fx, Vec, du_prev, au, ws_gu[3], 4, 2, 1)
                        fx.rocdl.sched_barrier(0)
                    a0, bg0, bu0 = read_ab_k64(st0, 0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 0] ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dg_cur, du_cur = mfma_gu_native(a0, bg0, bu0, dg_prev, du_prev, True)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MEM 1]: store st1 (va_p1/vb_p1/u0/u1 die BEFORE a1/bg1/bu1 -> -20 VGPRs!), prefetch p_nxt0, read a1/bg1/bu1 ----
                    store_a_lds(st1, va_p1)
                    unpack_store_b_u4(st1, vb_p1)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(has_next):
                        va_p2 = load_a_vmem(p_nxt0)
                        vb_p2 = load_b_u4(p_nxt0)
                    a1, bg1, bu1 = read_ab_k64(st0, 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 1] ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dg_cur, du_cur = mfma_gu_native(a1, bg1, bu1, dg_cur, du_cur, False)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MEM 2]: load ws_nxt, read a2/bg2/bu2 ----
                    if const_expr(has_next):
                        ws_nxt = load_ws_raw(g_nxt)
                    a2, bg2, bu2 = read_ab_k64(st1, 0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 2] ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dg_cur, du_cur = mfma_gu_native(a2, bg2, bu2, dg_cur, du_cur, False)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MEM 3]: store ws + st2 (va_p2/vb_p2/u0/u1 die BEFORE a3/bg3/bu3 -> -20 VGPRs!), prefetch p_nxt1, read a3/bg3/bu3 ----
                    store_ws_lds(ws_raw, lds_ws_s0)
                    if const_expr(has_next):
                        store_a_lds(st2, va_p2)
                        unpack_store_b_u4(st2, vb_p2)
                        fx.rocdl.sched_barrier(0)
                        va_p3 = load_a_vmem(p_nxt1)
                        vb_p3 = load_b_u4(p_nxt1)
                    a3, bg3, bu3 = read_ab_k64(st1, 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # ---- u4 [MFMA 3] ----
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    fx.rocdl.sched_barrier(0)
                    dg_cur, du_cur = mfma_gu_native(a3, bg3, bu3, dg_cur, du_cur, False)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(0)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    return (
                        dg_cur,
                        du_cur,
                        ag,
                        au,
                        ws_nxt if const_expr(has_next) else ws_raw,
                        wsg0_pre,
                        ws_rd_lds,
                        ws_wr_lds,
                        va_p3 if const_expr(has_next) else va_p1,
                        vb_p3 if const_expr(has_next) else vb_p1,
                    )

                # ---- i8 [MEM 0]: DMA st2, drain wsg0_pre, read wsu0 + a0/bg0/bu0, dequant dg[ni=0] ----
                if const_expr(has_next):
                    dma_panel_i8(st2, p_nxt0)
                    fx.rocdl.sched_barrier(0)
                if const_expr(not is_first):
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.sched_barrier(0)
                    wsu0 = read_ws_gu(ws_rd_lds, 2)
                a0, bg0, bu0 = read_ab_k64(st0, 0)
                if const_expr(not is_first):
                    fx.rocdl.sched_barrier(0)
                    ag = _dequant_col_native(f, fx, Vec, dg_prev, ag, wsg0_pre, 4, 2, 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 0]: 16 pure native MFMAs (256 cyc, 0 VALU!) ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dg_cur, du_cur = mfma_gu_native(a0, bg0, bu0, dg_prev, du_prev, True)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MEM 1]: read a1/bg1/bu1 + wsg1, dequant du[ni=0], vmcnt(6) + lgkmcnt(0) ----
                a1, bg1, bu1 = read_ab_k64(st0, 1)
                if const_expr(not is_first):
                    wsg1 = read_ws_gu(ws_rd_lds, 1)
                    fx.rocdl.sched_barrier(0)
                    au = _dequant_col_native(f, fx, Vec, du_prev, au, wsu0, 4, 2, 0)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(
                    vmcnt=n_dma_per_panel if const_expr(has_next) else 0,
                    lgkmcnt=0,
                )
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 1] ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dg_cur, du_cur = mfma_gu_native(a1, bg1, bu1, dg_cur, du_cur, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MEM 2]: load ws_nxt + DMA st0, read wsu1 + a2/bg2/bu2, dequant dg[ni=1] ----
                if const_expr(has_next):
                    ws_nxt = load_ws_raw(g_nxt)
                    dma_panel_i8(st0, p_nxt1)
                    fx.rocdl.sched_barrier(0)
                if const_expr(not is_first):
                    wsu1 = read_ws_gu(ws_rd_lds, 3)
                a2, bg2, bu2 = read_ab_k64(st1, 0)
                if const_expr(not is_first):
                    fx.rocdl.sched_barrier(0)
                    ag = _dequant_col_native(f, fx, Vec, dg_prev, ag, wsg1, 4, 2, 1)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 2] ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dg_cur, du_cur = mfma_gu_native(a2, bg2, bu2, dg_cur, du_cur, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MEM 3]: read a3/bg3/bu3, store ws_raw, dequant du[ni=1], vmcnt(6)+lgkmcnt(0), preload wsg0_nxt ----
                a3, bg3, bu3 = read_ab_k64(st1, 1)
                store_ws_lds(ws_raw, ws_wr_lds)
                if const_expr(not is_first):
                    fx.rocdl.sched_barrier(0)
                    au = _dequant_col_native(f, fx, Vec, du_prev, au, wsu1, 4, 2, 1)
                fx.rocdl.sched_barrier(0)
                if const_expr(has_next):
                    # Order-safe `vmcnt(6)` (NOT 7!): drains ALL 6 of st2 even if ws_nxt finished early!
                    fx.rocdl.s_waitcnt(vmcnt=n_dma_per_panel, lgkmcnt=0)
                else:
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.sched_barrier(0)
                wsg0_nxt = read_ws_gu(ws_wr_lds, 0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # ---- i8 [MFMA 3] ----
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                fx.rocdl.sched_barrier(0)
                dg_cur, du_cur = mfma_gu_native(a3, bg3, bu3, dg_cur, du_cur, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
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

            def _pk(dg_l, du_l, ag_l, au_l, w_v, wsg0_v, wrd, wwr, va_l, vb_l):
                if const_expr(is_u4):
                    vals = [*dg_l, *du_l, *ag_l, *au_l, w_v, *va_l, *vb_l]
                else:
                    vals = [*dg_l, *du_l, *ag_l, *au_l, w_v, wsg0_v, wrd, wwr]
                return [fx.as_ir_value(v) for v in vals]

            def _upk(vals):
                n = n_acc_h
                dg_l = list(vals[0:n])
                du_l = list(vals[n : 2 * n])
                ag_l = list(vals[2 * n : 3 * n])
                au_l = list(vals[3 * n : 4 * n])
                off = 4 * n
                w_v = i32(vals[off])
                if const_expr(is_u4):
                    va_l = list(vals[off + 1 : off + 1 + n_a_dma])
                    vb_l = list(vals[off + 1 + n_a_dma :])
                    return dg_l, du_l, ag_l, au_l, w_v, zero_v4f, lds_ws_s0, lds_ws_s0, va_l, vb_l
                wsg0_v = vals[off + 1]
                wrd = f.uniform_i32(i32(vals[off + 2]))
                wwr = f.uniform_i32(i32(vals[off + 3]))
                return dg_l, du_l, ag_l, au_l, w_v, wsg0_v, wrd, wwr, [], []

            dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur = group_step_st(
                g_lo, 0, True, True,
                [zero_v4i] * n_acc_h, [zero_v4i] * n_acc_h,
                [zero_v4f] * n_acc_h, [zero_v4f] * n_acc_h,
                ws_cur, zero_v4f, lds_ws_s1, lds_ws_s0, va_cur, vb_cur,
            )

            idx_ty = f.IndexType.get()
            if const_expr(static_g is not None):
                rem_g = static_g - 1
                body_triples = (rem_g - 1) // 3
                tail_g = rem_g - body_triples * 3
                if const_expr(body_triples > 0):
                    loop = scf.ForOp(
                        arith.ConstantOp(idx_ty, 0).result,
                        arith.ConstantOp(idx_ty, body_triples).result,
                        arith.ConstantOp(idx_ty, 1).result,
                        _pk(dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur),
                    )
                    with f.InsertionPoint(loop.body):
                        tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                        g0_t = f.uniform_i32(g_lo + i32(1) + tiv * i32(3))
                        st = _upk(list(loop.inner_iter_args))
                        st = group_step_st(g0_t, 2, False, True, *st)
                        st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                        st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                        scf.YieldOp(_pk(*st))
                    dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur = _upk(list(loop.results))

                st_rot = (2, 1, 0)
                g_tail_start = f.uniform_i32(g_lo + i32(1 + body_triples * 3))
                for ti in range_constexpr(tail_g):
                    dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur = group_step_st(
                        f.uniform_i32(g_tail_start + i32(ti)),
                        st_rot[ti % 3],
                        False,
                        ti < tail_g - 1,
                        dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur,
                    )
            else:
                rem_g_rt = f.uniform_i32(g_cnt_runtime - i32(1))
                body_triples_rt = f.uniform_i32((rem_g_rt - i32(1)) // i32(3))
                tail_g_rt = f.uniform_i32(rem_g_rt - body_triples_rt * i32(3))
                loop = scf.ForOp(
                    arith.ConstantOp(idx_ty, 0).result,
                    arith.IndexCastOp(idx_ty, fx.as_ir_value(body_triples_rt)).result,
                    arith.ConstantOp(idx_ty, 1).result,
                    _pk(dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur),
                )
                with f.InsertionPoint(loop.body):
                    tiv = f.uniform_i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                    g0_t = f.uniform_i32(g_lo + i32(1) + tiv * i32(3))
                    st = _upk(list(loop.inner_iter_args))
                    st = group_step_st(g0_t, 2, False, True, *st)
                    st = group_step_st(f.uniform_i32(g0_t + i32(1)), 1, False, True, *st)
                    st = group_step_st(f.uniform_i32(g0_t + i32(2)), 0, False, True, *st)
                    scf.YieldOp(_pk(*st))
                dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur = _upk(list(loop.results))

                g_tail0 = f.uniform_i32(g_lo + i32(1) + body_triples_rt * i32(3))
                if const_expr(is_u4):
                    res_tys = (
                        [T.vec(4, T.i32)] * (2 * n_acc_h)
                        + [T.vec(4, T.f32)] * (2 * n_acc_h)
                        + [T.i32]
                        + [T.vec(4, T.i32)] * (n_a_dma + u4_slots)
                    )
                else:
                    res_tys = (
                        [T.vec(4, T.i32)] * (2 * n_acc_h)
                        + [T.vec(4, T.f32)] * (2 * n_acc_h)
                        + [T.i32, T.vec(4, T.f32), T.i32, T.i32]
                    )

                if_t1 = scf.IfOp(fx.as_ir_value(tail_g_rt == i32(1)), res_tys, has_else=True)
                with f.InsertionPoint(if_t1.then_block):
                    st1 = group_step_st(
                        g_tail0, 2, False, False,
                        dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur,
                    )
                    scf.YieldOp(_pk(*st1))
                with f.InsertionPoint(if_t1.else_block):
                    st_m = group_step_st(
                        g_tail0, 2, False, True,
                        dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur,
                    )
                    if_t2 = scf.IfOp(fx.as_ir_value(tail_g_rt == i32(2)), res_tys, has_else=True)
                    with f.InsertionPoint(if_t2.then_block):
                        st2 = group_step_st(f.uniform_i32(g_tail0 + i32(1)), 1, False, False, *st_m)
                        scf.YieldOp(_pk(*st2))
                    with f.InsertionPoint(if_t2.else_block):
                        st3a = group_step_st(f.uniform_i32(g_tail0 + i32(1)), 1, False, True, *st_m)
                        st3b = group_step_st(f.uniform_i32(g_tail0 + i32(2)), 0, False, False, *st3a)
                        scf.YieldOp(_pk(*st3b))
                    scf.YieldOp(list(if_t2.results))
                dg, du, ag, au, ws_cur, wsg0_cur, ws_rd, ws_wr, va_cur, vb_cur = _upk(list(if_t1.results))

            if const_expr(not inject_race):
                wh_en = f.uniform_i32(_opt_barrier_s32(f, fx, wg_half))
                en_if = scf.IfOp(fx.as_ir_value(wh_en == i32(0)), [], has_else=False)
                with f.InsertionPoint(en_if.then_block):
                    fx.rocdl.s_barrier()
                    scf.YieldOp([])
            fx.rocdl.sched_barrier(0)

            if const_expr(is_u4):
                ws_f = [read_ws_gu(lds_ws_s0, si) for si in range_constexpr(4)]
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                wsg_f0, wsg_f1, wsu_f0, wsu_f1 = ws_f[0], ws_f[1], ws_f[2], ws_f[3]
            else:
                wsg_f0 = wsg0_cur
                wsg_f1 = read_ws_gu(ws_rd, 1)
                wsu_f0 = read_ws_gu(ws_rd, 2)
                wsu_f1 = read_ws_gu(ws_rd, 3)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            ag = _dequant_col_native(f, fx, Vec, dg, ag, wsg_f0, 4, 2, 0)
            au = _dequant_col_native(f, fx, Vec, du, au, wsu_f0, 4, 2, 0)
            ag = _dequant_col_native(f, fx, Vec, dg, ag, wsg_f1, 4, 2, 1)
            au = _dequant_col_native(f, fx, Vec, du, au, wsu_f1, 4, 2, 1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            return ag, au

        def finalize_tile_gu(ag, au, m_b, n_b, *, p_sx_e, p_c_e, p_xs_e, p_h_e, p_peaks_e):
            # AKLR E65: opaque lane copy prevents LLVM LICM from hoisting 11 epilogue VGPRs across pers_loop!
            lane_e = _opt_barrier_i32(f, fx, lane)
            r16_e = lane_e & i32(15)
            q4_e = lane_e.shrui(i32(4))
            row0 = f.uniform_i32(m_b * i32(c.bm))
            col0 = f.uniform_i32(n_b * i32(c.bn_half))
            rem_m = f.uniform_i32(m_rows - row0)
            tile_m_live = f.uniform_i32(
                (rem_m < i32(c.bm)).select(
                    (rem_m > i32(0)).select(rem_m, i32(0)), i32(c.bm)
                )
            )
            sx_buf = f.make_rsrc(
                p_sx_e + i64(row0) * i64(groups_total * 4),
                tile_m_live * i32(groups_total * 4),
            )
            g_chunks = (groups_total + 31) // 32
            n16_h = c.bn_half // 16
            half_n16_total = f.uniform_i32(n_half.shrui(i32(4)))
            c_n16_g = f.uniform_i32(n_b * i32(n16_h))
            c_n16_u = f.uniform_i32(c_n16_g + half_n16_total)
            cg_buf = f.make_rsrc(
                p_c_e + i64(c_n16_g) * i64(g_chunks * 2048), i32(n16_h * g_chunks * 2048)
            )
            cu_buf = f.make_rsrc(
                p_c_e + i64(c_n16_u) * i64(g_chunks * 2048), i32(n16_h * g_chunks * 2048)
            )
            ag, au = _offset_corr_16x16_bf16x2_post_gu(
                f, fx, wm16=4, wn16_half=2, groups_total=groups_total,
                sx_buf=sx_buf, cg_buf=cg_buf, cu_buf=cu_buf,
                wave_m=wave_m, wave_n=wave_n, rem_m=rem_m,
                r16=r16_e, q4=q4_e, lane_x16=lane_e * i32(16),
                ag_init=ag, au_init=au, four_term=four_term_off,
            )
            fx.rocdl.sched_barrier(0)
            _epilogue_cshuffle_swiglu_valu_nr(
                f, fx, Vec, ag, au, wm16=4, wn16_half=2, wave=wave,
                wave_m=wave_m, wave_n=wave_n, lane=lane_e, r16=r16_e, q4=q4_e,
                smem=smem, row0=row0, col0=col0, n_half=n_half,
                tile_m_live=tile_m_live, p_xs=p_xs_e, p_h=p_h_e, p_peaks=p_peaks_e,
                drop_silu=drop_silu,
            )

        if const_expr(not c.streamk):
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, c.gm)
            ag, au = run_tile_kloop_gu(
                m_block, n_block, i32(0), i32(groups_total), static_g=groups_total
            )
            finalize_tile_gu(
                ag, au, m_block, n_block,
                p_sx_e=p_sx, p_c_e=p_c, p_xs_e=p_xs, p_h_e=p_h, p_peaks_e=p_peaks,
            )
        else:
            # --- UNIFIED SINGLE-LOOP LOCK-FREE PERSISTENT HYBRID DP + STREAM-K ---
            # Compute Stream-K WG geometry ONCE at entry and stash cold pointers + geom
            # into 100 bytes of read-only LDS (`lds_meta_addr`) -> `sp=0/0`!
            is_xcd_mult = (n_ctas & i32(7)) == i32(0)
            lwg_xcd = f.uniform_i32((wg & i32(7)) * n_ctas.shrui(i32(3)) + wg.shrui(i32(3)))
            lwg0 = f.uniform_i32(is_xcd_mult.select(lwg_xcd, wg))
            dp_r0 = f.uniform_i32(dp_tiles // n_ctas)
            has_sk0 = sk_tiles > i32(0)
            tot_u0 = f.uniform_i32(has_sk0.select(sk_tiles * i32(g_units_total), n_ctas))
            q_u0 = f.uniform_i32(tot_u0 // n_ctas)
            r_u0 = f.uniform_i32(tot_u0 - q_u0 * n_ctas)
            w_min_r0 = f.uniform_i32((lwg0 < r_u0).select(lwg0, r_u0))
            w_start0 = f.uniform_i32(lwg0 * q_u0 + w_min_r0)
            w1_0 = f.uniform_i32(lwg0 + i32(1))
            w1_min_r0 = f.uniform_i32((w1_0 < r_u0).select(w1_0, r_u0))
            w_end0 = f.uniform_i32(w1_0 * q_u0 + w1_min_r0)
            t_first0 = f.uniform_i32(w_start0 // i32(g_units_total))
            t_last0 = f.uniform_i32((w_end0 - i32(1)) // i32(g_units_total))
            sk_sl0 = f.uniform_i32(has_sk0.select(t_last0 - t_first0 + i32(1), i32(0)))
            total_slices = f.uniform_i32(dp_r0 + sk_sl0)

            if_meta = scf.IfOp(fx.as_ir_value(tid == i32(0)), [], has_else=False)
            with f.InsertionPoint(if_meta.then_block):
                mb_w = _opt_barrier_i32(f, fx, lds_meta_addr)
                _lds_stash_i64(f, fx, p_sx, mb_w, 0)
                _lds_stash_i64(f, fx, p_c, mb_w, 2)
                _lds_stash_i64(f, fx, p_xs, mb_w, 4)
                _lds_stash_i64(f, fx, p_h, mb_w, 6)
                _lds_stash_i64(f, fx, p_part, mb_w, 8)
                _lds_stash_i64(f, fx, p_flags, mb_w, 10)
                _lds_stash_i64(f, fx, p_peaks, mb_w, 12)
                _lds_stash_i32(f, fx, m_blocks, mb_w, 14)
                _lds_stash_i32(f, fx, n_blocks, mb_w, 15)
                _lds_stash_i32(f, fx, dp_tiles, mb_w, 16)
                _lds_stash_i32(f, fx, n_ctas, mb_w, 17)
                _lds_stash_i32(f, fx, lwg0, mb_w, 18)
                _lds_stash_i32(f, fx, dp_r0, mb_w, 19)
                _lds_stash_i32(f, fx, q_u0, mb_w, 20)
                _lds_stash_i32(f, fx, r_u0, mb_w, 21)
                _lds_stash_i32(f, fx, w_start0, mb_w, 22)
                _lds_stash_i32(f, fx, w_end0, mb_w, 23)
                _lds_stash_i32(f, fx, t_first0, mb_w, 24)
                scf.YieldOp([])
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.s_barrier()

            idx_ty = f.IndexType.get()
            pers_loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.IndexCastOp(idx_ty, fx.as_ir_value(total_slices)).result,
                arith.ConstantOp(idx_ty, 1).result,
                [],
            )
            with f.InsertionPoint(pers_loop.body):
                si_iv = f.uniform_i32(arith.IndexCastOp(T.i32, pers_loop.induction_variable).result)
                mb_r0 = _opt_barrier_i32(f, fx, lds_meta_addr)
                m_blk_p = _lds_reload_s32(f, fx, mb_r0, 14)
                n_blk_p = _lds_reload_s32(f, fx, mb_r0, 15)
                dp_t_p = _lds_reload_s32(f, fx, mb_r0, 16)
                n_ct_p = _lds_reload_s32(f, fx, mb_r0, 17)
                lwg_p = _lds_reload_s32(f, fx, mb_r0, 18)
                dp_rp = _lds_reload_s32(f, fx, mb_r0, 19)
                ws_p = _lds_reload_s32(f, fx, mb_r0, 22)
                we_p = _lds_reload_s32(f, fx, mb_r0, 23)
                tf_p = _lds_reload_s32(f, fx, mb_r0, 24)
                is_dp_p = si_iv < dp_rp
                pid_dp_p = f.uniform_i32(si_iv * n_ct_p + lwg_p)
                t_sk_p = f.uniform_i32(tf_p + (si_iv - dp_rp))
                pid_p = f.uniform_i32(is_dp_p.select(pid_dp_p, dp_t_p + t_sk_p))
                mb_p, nb_p = _pid_to_mn_block(f, fx, pid_p, m_blk_p, n_blk_p, c.gm)
                tu0_p = f.uniform_i32(t_sk_p * i32(g_units_total))
                tu1_p = f.uniform_i32(tu0_p + i32(g_units_total))
                ulo_p = f.uniform_i32((ws_p > tu0_p).select(ws_p, tu0_p))
                uhi_p = f.uniform_i32((we_p < tu1_p).select(we_p, tu1_p))
                g_lo_p = f.uniform_i32(is_dp_p.select(i32(0), (ulo_p - tu0_p) * i32(2)))
                g_cnt_p = f.uniform_i32(is_dp_p.select(i32(groups_total), (uhi_p - ulo_p) * i32(2)))

                ag_s, au_s = run_tile_kloop_gu(mb_p, nb_p, g_lo_p, g_cnt_p, static_g=None)

                si_e = _opt_barrier_s32(f, fx, si_iv)
                mb_r1 = _opt_barrier_i32(f, fx, lds_meta_addr)
                m_blk_e = _lds_reload_s32(f, fx, mb_r1, 14)
                n_blk_e = _lds_reload_s32(f, fx, mb_r1, 15)
                dp_t_e = _lds_reload_s32(f, fx, mb_r1, 16)
                n_ct_e = _lds_reload_s32(f, fx, mb_r1, 17)
                lwg_e = _lds_reload_s32(f, fx, mb_r1, 18)
                dp_re = _lds_reload_s32(f, fx, mb_r1, 19)
                q_u = _lds_reload_s32(f, fx, mb_r1, 20)
                r_u = _lds_reload_s32(f, fx, mb_r1, 21)
                w_start = _lds_reload_s32(f, fx, mb_r1, 22)
                tf_e = _lds_reload_s32(f, fx, mb_r1, 24)
                is_dp_e = si_e < dp_re
                t_sk = f.uniform_i32(tf_e + (si_e - dp_re))
                pid_e = f.uniform_i32(is_dp_e.select(si_e * n_ct_e + lwg_e, dp_t_e + t_sk))
                mb_e, nb_e = _pid_to_mn_block(f, fx, pid_e, m_blk_e, n_blk_e, c.gm)

                tile_u0 = f.uniform_i32(t_sk * i32(g_units_total))
                u1_m1 = f.uniform_i32(tile_u0 + i32(g_units_total - 1))
                big_end = f.uniform_i32(r_u * (q_u + i32(1)))
                wf_a = f.uniform_i32(tile_u0 // (q_u + i32(1)))
                wf_b = f.uniform_i32(r_u + (tile_u0 - big_end) // q_u)
                w_first = f.uniform_i32((tile_u0 < big_end).select(wf_a, wf_b))
                wl_a = f.uniform_i32(u1_m1 // (q_u + i32(1)))
                wl_b = f.uniform_i32(r_u + (u1_m1 - big_end) // q_u)
                w_last = f.uniform_i32((u1_m1 < big_end).select(wl_a, wl_b))
                s_t = f.uniform_i32(is_dp_e.select(i32(1), w_last - w_first + i32(1)))

                fin_tys = [T.i32] + [T.vec(4, T.f32)] * (2 * n_acc_h)
                z_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
                if_full = scf.IfOp(fx.as_ir_value(s_t == i32(1)), fin_tys, has_else=True)
                with f.InsertionPoint(if_full.then_block):
                    scf.YieldOp(
                        [
                            fx.as_ir_value(i32(1)),
                            *[fx.as_ir_value(v) for v in ag_s],
                            *[fx.as_ir_value(v) for v in au_s],
                        ]
                    )
                with f.InsertionPoint(if_full.else_block):
                    mb_r2 = _opt_barrier_i32(f, fx, lds_meta_addr)
                    p_part_e = _lds_reload_s64(f, fx, mb_r2, 8)
                    p_flags_e = _lds_reload_s64(f, fx, mb_r2, 10)
                    part_buf = f.make_rsrc(p_part_e, i32(2 * _STREAMK_MAX_CTAS * 131072))
                    is_tail_sl = (w_start < tile_u0).select(i32(1), i32(0))
                    my_slot = f.uniform_i32(lwg_e * i32(2) + is_tail_sl)
                    is_last = _sk_store_and_arrive_16t(
                        f, fx, Vec, [*ag_s, *au_s],
                        part_buf=part_buf, p_flags=p_flags_e,
                        slot_id=my_slot, t_sk=t_sk, s_t=s_t,
                        wave=wave, lane=lane, lds_flag_addr=lds_flag_addr,
                        inject_race=inject_race,
                    )
                    if_fin = scf.IfOp(fx.as_ir_value(is_last), fin_tys, has_else=True)
                    with f.InsertionPoint(if_fin.then_block):
                        acc_red = _sk_reset_and_reduce_16t(
                            f, fx, Vec,
                            part_buf=part_buf, p_flags=p_flags_e,
                            t_sk=t_sk, w_first=w_first, w_last=w_last,
                            tile_u0=tile_u0, q_u=q_u, r_u=r_u,
                            wave=wave, lane=lane,
                        )
                        scf.YieldOp([fx.as_ir_value(i32(1)), *[fx.as_ir_value(v) for v in acc_red]])
                    with f.InsertionPoint(if_fin.else_block):
                        scf.YieldOp([fx.as_ir_value(i32(0)), *[z_v4f] * (2 * n_acc_h)])
                    scf.YieldOp(list(if_fin.results))

                do_fin_gu = f.uniform_i32(i32(if_full.results[0]))
                if_do_fin = scf.IfOp(fx.as_ir_value(do_fin_gu != i32(0)), [], has_else=False)
                with f.InsertionPoint(if_do_fin.then_block):
                    mb_r3 = _opt_barrier_i32(f, fx, lds_meta_addr)
                    p_sx_e = _lds_reload_s64(f, fx, mb_r3, 0)
                    p_c_e = _lds_reload_s64(f, fx, mb_r3, 2)
                    p_xs_e = _lds_reload_s64(f, fx, mb_r3, 4)
                    p_h_e = _lds_reload_s64(f, fx, mb_r3, 6)
                    p_peaks_e = _lds_reload_s64(f, fx, mb_r3, 12)
                    fin_all = list(if_full.results[1:])
                    finalize_tile_gu(
                        fin_all[:8], fin_all[8:], mb_e, nb_e,
                        p_sx_e=p_sx_e, p_c_e=p_c_e, p_xs_e=p_xs_e, p_h_e=p_h_e, p_peaks_e=p_peaks_e,
                    )
                    scf.YieldOp([])

                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                scf.YieldOp([])

    @f.flyc.jit
    def launch(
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
        p_part: fx.Int64,
        p_flags: fx.Int64,
        dp_tiles: fx.Int32,
        sk_tiles: fx.Int32,
        n_ctas: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx, p_qw=p_qw, p_sx=p_sx, p_ws=p_ws, p_c=p_c,
            m_rows=m_rows, n_half=n_half, m_blocks=m_blocks, n_blocks=n_blocks,
            p_xs=p_xs, p_h=p_h, p_peaks=p_peaks, p_part=p_part, p_flags=p_flags,
            dp_tiles=dp_tiles, sk_tiles=sk_tiles, n_ctas=n_ctas,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Runtime Entrypoints (Pointer-Only Launch, Zero-Overhead Sidecar Lookup)
# ---------------------------------------------------------------------------


def int4_midm_v4_w4a8(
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
    max_ctas: int = _STREAMK_MAX_CTAS,
    qw_i8_override: torch.Tensor | None = None,
    c_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch a Design 4 (`MIDM_V4`) 8-wave W4A8 standalone GEMM."""
    m, k = qx.shape
    n = ws.shape[0]
    if tile_name not in V4_STANDALONE_TILES:
        raise ValueError(f"Unknown V4 standalone tile: {tile_name}")
    b_mode, bm, bn, mw, nw, sk, streamk, gm = V4_STANDALONE_TILES[tile_name]
    if k % GROUP != 0 or n % 32 != 0:
        raise ValueError(f"Incompatible shape (M={m}, N={n}, K={k}) for {tile_name}")

    use_pre = preload_enabled() if preload is None else preload
    cfg = V4GemmConfig(
        k=k, bm=bm, bn=bn, mw=mw, nw=nw, b_mode=b_mode, sk=sk, streamk=streamk, gm=gm
    )
    fn = build_v4_gemm_8w_16t(
        cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
    )

    if b_mode == "i8":
        w_arg = qw_i8_override if qw_i8_override is not None else get_centered_i8_single(qw, b_lds=True)
    else:
        w_arg = qw
    if c_override is not None:
        c_arg = c_override
    else:
        c_arg = get_c_bf16x2(ws) if cfg.is_centered else get_c_u4_bf16x2(ws)

    if y is None:
        y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y

    m_blocks = (m + bm - 1) // bm
    n_blocks = (n + bn - 1) // bn
    total_tiles = m_blocks * n_blocks

    if streamk:
        dp_tiles, sk_tiles, n_ctas = plan_streamk(total_tiles, (k // GROUP) // 2, max_ctas=max_ctas)
        partials, flags = get_streamk_workspace(qx.device)
        p_part_ptr, p_flags_ptr = partials.data_ptr(), flags.data_ptr()
        grid_x, grid_y = n_ctas, 1
        out_ptr = y.data_ptr()
    else:
        dp_tiles, sk_tiles, n_ctas = 0, 0, 1
        p_part_ptr, p_flags_ptr = y.data_ptr(), y.data_ptr()
        grid_x, grid_y = total_tiles, sk
        if sk > 1:
            part = _get_sk_partial(sk, m, n, qx.device)
            out_ptr = part.data_ptr()
        else:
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
        p_part_ptr,
        p_flags_ptr,
        dp_tiles,
        sk_tiles,
        n_ctas,
        grid_x,
        grid_y,
        device=qx.device,
    )

    if (not streamk) and sk > 1:
        red_fn = build_reduce_scale_bf16(sk, preload=use_pre)
        n_pairs = n // 2
        grid_red = ((m * n_pairs) + 255) // 256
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


def int4_midm_v4_fused_swiglu_quant(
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
    max_ctas: int = _STREAMK_MAX_CTAS,
    qw_i8_override: torch.Tensor | None = None,
    c_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch Design 4 (`MIDM_V4`) fused `gate_up + BF16-exact NR-VALU SiLU + peaks`
    followed by `peak_quant_highm_v2` -> `(qx_dn, xs_dn, sx_dn)`."""
    m, k = qx.shape
    n_total = ws.shape[0]
    n_half = n_total // 2
    if tile_name not in V4_FUSED_SWIGLU_TILES:
        raise ValueError(f"Unknown V4 SwiGLU tile: {tile_name}")
    b_mode, bm, bn_half, mw, nw, streamk, gm = V4_FUSED_SWIGLU_TILES[tile_name]
    if n_half % bn_half != 0 or k % GROUP != 0:
        raise ValueError(f"Incompatible shape (M={m}, N_half={n_half}, K={k}) for {tile_name}")

    use_pre = preload_enabled() if preload is None else preload
    cfg = V4SwigluConfig(
        k=k, bm=bm, bn_half=bn_half, mw=mw, nw=nw, b_mode=b_mode, streamk=streamk, gm=gm
    )
    fn = build_v4_swiglu_8w_16t(
        cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
    )

    if b_mode == "i8":
        w_arg = qw_i8_override if qw_i8_override is not None else get_centered_i8_single(qw, b_lds=True)
    else:
        w_arg = qw
    if c_override is not None:
        c_arg = c_override
    else:
        c_arg = get_c_bf16x2(ws) if cfg.is_centered else get_c_u4_bf16x2(ws)

    h = torch.empty((m, n_half), dtype=torch.bfloat16, device=qx.device)
    peaks = torch.empty((m, n_half // 32), dtype=torch.float32, device=qx.device)
    if m == 0:
        return (
            torch.empty((0, n_half), dtype=torch.int8, device=qx.device),
            torch.empty((0,), dtype=torch.float32, device=qx.device),
            torch.empty((0, n_half // GROUP), dtype=torch.int32, device=qx.device),
        )

    m_blocks = (m + bm - 1) // bm
    n_blocks = n_half // bn_half
    total_tiles = m_blocks * n_blocks

    if streamk:
        dp_tiles, sk_tiles, n_ctas = plan_streamk(total_tiles, (k // GROUP) // 2, max_ctas=max_ctas)
        partials, flags = get_streamk_workspace(qx.device)
        p_part_ptr, p_flags_ptr = partials.data_ptr(), flags.data_ptr()
        grid_x = n_ctas
    else:
        dp_tiles, sk_tiles, n_ctas = 0, 0, 1
        p_part_ptr, p_flags_ptr = h.data_ptr(), h.data_ptr()
        grid_x = total_tiles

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
        p_part_ptr,
        p_flags_ptr,
        dp_tiles,
        sk_tiles,
        n_ctas,
        grid_x,
        device=qx.device,
    )
    return peak_quant_highm_v2(h, peaks, preload=use_pre)


# ---------------------------------------------------------------------------
# Spec Parser, Tile Selector & Pre-Capture Warmup (0 Timed JIT!)
# ---------------------------------------------------------------------------

_DEFAULT_V4_SPEC = (
    "min_m=192;max_m=1024;head=off;"
    "gu:256=256x64h_4x2w_u4d9_sk256;gu:384=128x128h_2x4w_u4d9_sk256;"
    "gu:512=128x128h_2x4w_u4d9_sk256;gu:640=128x128h_2x4w_u4d9_sk256;"
    "gu:1024=128x128h_2x4w_u4d9_sk256;"
    "dn:256=128x256_2x4w_u4d9_sk256;dn:384=128x256_2x4w_u4d9_sk256;"
    "dn:512=128x256_2x4w_u4d9_sk256;dn:640=128x256_2x4w_u4d9_sk256;"
    "dn:1024=128x256_2x4w_u4d9_sk256;"
    "qkv:384=off;qkv:512=128x256_2x4w_u4d9_sk256;qkv:640=128x256_2x4w_u4d9_sk256;"
    "o:384=off;o:512=off;o:640=off"
)

_PROJ_BY_NK: dict[tuple[int, int], str] = {
    (39936, 6656): "gu",
    (19968, 6656): "gu",  # n_half
    (6656, 19968): "dn",
    (8704, 6656): "qkv",
    (6656, 4096): "o",
    (202048, 6656): "head",
}


def _parse_v4_spec(raw: str) -> tuple[int, int, bool, dict[str, list[tuple[int, str]]]]:
    spec_s = (raw or "").strip() or _DEFAULT_V4_SPEC
    min_m, max_m, head_on = DEFAULT_MIN_M, DEFAULT_MAX_M, False
    buckets: dict[str, list[tuple[int, str]]] = {}
    for tok in spec_s.split(";"):
        tok = tok.strip()
        if not tok or "=" not in tok:
            continue
        k_s, v_s = (p.strip() for p in tok.split("=", 1))
        if k_s == "min_m":
            min_m = int(v_s)
        elif k_s == "max_m":
            max_m = int(v_s)
        elif k_s == "head":
            head_on = v_s.lower() in ("1", "on", "true", "yes")
        elif ":" in k_s:
            proj, m_s = k_s.split(":", 1)
            buckets.setdefault(proj.strip(), []).append((int(m_s), v_s))
    for p in buckets:
        buckets[p].sort(key=lambda x: x[0])
    return min_m, max_m, head_on, buckets


@functools.lru_cache(maxsize=8)
def _cached_v4_spec(raw: str):
    return _parse_v4_spec(raw)


def _active_v4_spec():
    raw = os.environ.get("VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4_SPEC")
    if raw is None:
        raw = getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4_SPEC", "")
    return _cached_v4_spec(raw or "")


def _lookup_bucket(buckets: dict[str, list[tuple[int, str]]], proj: str, m: int) -> str | None:
    b = buckets.get(proj)
    if not b:
        return None
    for m_cap, tname in b:
        if m <= m_cap:
            return None if tname.lower() == "off" else tname
    last = b[-1][1]
    return None if last.lower() == "off" else last


def select_v4_gemm_tile(m: int, n: int, k: int) -> str | None:
    min_m, max_m, head_on, buckets = _active_v4_spec()
    if m < min_m or m > max_m or k % GROUP != 0 or n % 32 != 0:
        return None
    proj = _PROJ_BY_NK.get((n, k))
    if proj is None or proj == "gu":
        return None
    if proj == "head" and not head_on:
        return None
    tname = _lookup_bucket(buckets, proj, m)
    if tname is None or tname not in V4_STANDALONE_TILES:
        return None
    return tname


def select_v4_fused_swiglu_tile(m: int, n_half: int, k: int) -> str | None:
    min_m, max_m, _, buckets = _active_v4_spec()
    if m < min_m or m > max_m or k % GROUP != 0:
        return None
    if (n_half, k) != (19968, 6656):
        return None
    tname = _lookup_bucket(buckets, "gu", m)
    if tname is None or tname not in V4_FUSED_SWIGLU_TILES:
        return None
    _, _, bn_half, _, _, _, _ = V4_FUSED_SWIGLU_TILES[tname]
    if n_half % bn_half != 0:
        return None
    return tname


def prebind_v4_sidecars(qw: torch.Tensor, ws: torch.Tensor, n: int, k: int) -> None:
    """Pre-allocate per-layer `C_bf16x2` / `C_u4_bf16x2` (and `qw_i8` if `i8d9` is
    pinned) at model load time so HIP-graph capture never allocates sidecars."""
    proj = _PROJ_BY_NK.get((n, k))
    if proj is None:
        return
    _, _, head_on, buckets = _active_v4_spec()
    if proj == "head" and not head_on:
        return
    tiles = {t for _, t in buckets.get(proj, []) if t.lower() != "off"}
    if not tiles:
        return
    need_i8 = False
    need_c_cent = False
    need_c_u4 = False
    for tname in tiles:
        if proj == "gu" and tname in V4_FUSED_SWIGLU_TILES:
            b_mode, bm, bn_half, mw, nw, streamk, gm = V4_FUSED_SWIGLU_TILES[tname]
            cfg = V4SwigluConfig(
                k=k, bm=bm, bn_half=bn_half, mw=mw, nw=nw, b_mode=b_mode, streamk=streamk, gm=gm
            )
            need_i8 = need_i8 or (b_mode == "i8")
            if cfg.is_centered:
                need_c_cent = True
            else:
                need_c_u4 = True
        elif tname in V4_STANDALONE_TILES:
            b_mode, bm, bn, mw, nw, sk, streamk, gm = V4_STANDALONE_TILES[tname]
            cfg = V4GemmConfig(
                k=k, bm=bm, bn=bn, mw=mw, nw=nw, b_mode=b_mode, sk=sk, streamk=streamk, gm=gm
            )
            need_i8 = need_i8 or (b_mode == "i8")
            if cfg.is_centered:
                need_c_cent = True
            else:
                need_c_u4 = True
    if need_i8:
        get_centered_i8_single(qw, b_lds=True)
    if need_c_cent:
        get_c_bf16x2(ws)
    if need_c_u4:
        get_c_u4_bf16x2(ws)


def warm_up_int4_midm_v4(
    device: torch.device,
    shapes: tuple[tuple[int, int], ...] = (
        (39936, 6656),
        (6656, 19968),
        (8704, 6656),
        (6656, 4096),
    ),
    m_buckets: tuple[int, ...] = (224, 256, 384, 512, 640, 1024),
) -> int:
    """Precompile every reachable `MIDM_V4` GEMM, fused SwiGLU, reduce, and `peak_quant_v2`
    kernel into `_run_compiled`'s cache and preallocate Stream-K workspace before graph capture."""
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
        peak_quant_highm_v2,
        select_peak_quant_v2_chunks,
    )

    _, _, head_on, buckets = _active_v4_spec()
    use_pre = preload_enabled()
    compiled_gemm: set[tuple[str, int]] = set()
    compiled_sw: set[tuple[str, int]] = set()
    compiled_pq: set[tuple[int, int]] = set()
    need_sk_ws = False

    for n, k in shapes:
        proj = _PROJ_BY_NK.get((n, k))
        if proj is None or (proj == "head" and not head_on):
            continue
        tiles = {t for _, t in buckets.get(proj, []) if t.lower() != "off"}
        for tname in sorted(tiles):
            if proj == "gu" and tname in V4_FUSED_SWIGLU_TILES:
                if (tname, k) not in compiled_sw:
                    b_mode, bm, bn_half, mw, nw, streamk, gm = V4_FUSED_SWIGLU_TILES[tname]
                    dummy_h = max(bn_half, GROUP)
                    qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                    xs = torch.ones((64,), dtype=torch.float32, device=device)
                    sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                    qw = torch.zeros((2 * dummy_h, k // 2), dtype=torch.uint8, device=device)
                    ws = torch.zeros((2 * dummy_h, k // GROUP, 2), dtype=torch.float16, device=device)
                    int4_midm_v4_fused_swiglu_quant(
                        qx, xs, sx, qw, ws, tile_name=tname, preload=use_pre, max_ctas=1
                    )
                    compiled_sw.add((tname, k))
                    need_sk_ws = need_sk_ws or streamk
                half_n = n // 2
                for m in m_buckets:
                    kc = select_peak_quant_v2_chunks(m, half_n // GROUP)
                    if (half_n, kc) not in compiled_pq:
                        h_b = torch.zeros((4, half_n), dtype=torch.bfloat16, device=device)
                        p_b = torch.zeros((4, half_n // 32), dtype=torch.float32, device=device)
                        peak_quant_highm_v2(h_b, p_b, k_chunks=kc, preload=use_pre)
                        compiled_pq.add((half_n, kc))
            elif tname in V4_STANDALONE_TILES:
                if (tname, k) not in compiled_gemm:
                    b_mode, bm, bn, mw, nw, sk, streamk, gm = V4_STANDALONE_TILES[tname]
                    qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                    xs = torch.ones((64,), dtype=torch.float32, device=device)
                    sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                    qw = torch.zeros((bn, k // 2), dtype=torch.uint8, device=device)
                    ws = torch.zeros((bn, k // GROUP, 2), dtype=torch.float16, device=device)
                    int4_midm_v4_w4a8(
                        qx, xs, sx, qw, ws, tile_name=tname, preload=use_pre, max_ctas=1
                    )
                    compiled_gemm.add((tname, k))
                    need_sk_ws = need_sk_ws or streamk
    if need_sk_ws:
        get_streamk_workspace(device)
    return len(compiled_gemm) + len(compiled_sw) + len(compiled_pq)
