# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) 5.0-POPS W4A8/INT8 High-M
8-Wave Ping-Pong GEMM + Fused `gate_up + SiLU*up + INT8 Quant` Suite.

Unlocks AMD Instinct MI355X's native **`v_mfma_i32_16x16x64_i8` (`5.0 POPS`,
`2x` BF16!)** on Meta's exact Official INT4 (`Muse-Glimmer-1.5-30B-INT4`
`fractional_q4` group-256) recipe across High-M (`M in [128, 8192+]`,
covering `c32`/`c64`/`c128` + `8K..128K` prefill), replacing the `2.5 PF`
BF16 weight cache with ZERO extra weight VRAM and ZERO disk weight repacking:

  * **Exact `fractional_q4` Group-256 W4A8 Math:**
      `y[m, n] = bf16(xs[m] * sum_g ws[n, g] * (dot_i32(qx, q) + off * sx[m, g]))`
    Consumes `int4_gfx950.pack()` packed `uint4` weights `qw [N, K/2]` (`0.5 B/elem` —
    half the HBM traffic of an INT8 byte cache, quarter of BF16 cache!) and interleaved
    `ws [N, G, 2]` FP16 `(scale, offset)` directly, plus tiled `(qx, xs, sx)` from
    `int4_gfx950.act_quant` / `fused_sandwich_quant` / `fused_gate_quant`.

  * **Pure VGPR-FIFO 8-Wave Ping-Pong (`dma==0`, `kloop_vm0==0`, 0 bank conflicts):**
    - Unpacks `uint4` codes `[0..15]` losslessly into signed `int8` `[0..15]` ONCE
      during cooperative LDS staging (Phase 0, `s_setprio(0)`), storing every `16x64`
      `A` and `B` subtile in linear `[k16=4][mn16=16][16B]` (`1024 B`) lane order so
      BOTH `ds_write_b128` AND `ds_read_b128` (`base + lane * 16`) have **0 LDS bank
      conflicts** (verified live via `rocJITsu --plugin lds-banks`).
    - Wavegroup 0 (`waves 0..3`) and Wavegroup 1 (`waves 4..7`) are staggered by 1
      barrier (`s_setprio(1)` pure-register `v_mfma_i32_16x16x64_i8` burst overlapped
      with `s_setprio(0)` global prefetch + unpack + LDS staging).
    - **100% `dma == 0`:** ZERO `raw_ptr_buffer_load_async_lds` (`buffer_load ... lds`),
      making the pipeline immune to CDNA4 OOO G2S/VGPR `vmcnt` hazards.
    - 2-step unrolled K-loop (`panel 2g` + `panel 2g+1` = 1 full 256-col group) with
      1-step-ahead VMEM prefetch -> LLVM `SIInsertWaitcnts` emits partial `vmcnt(K>0)`
      everywhere (`kloop_vm0 == 0`), `0` spills, 8-XCD L2 WG swizzle, `KARG_PRELOAD=14`.

  * **Two Production Kernel Families (Default-OFF: `INT4_HIGHM_I8=0`):**
    1. **Family 1A — Standalone W4A8/I8 GEMM (`qkv 8704x6656`, `o 6656x4096`,
       `down 6656x19968`, `gate_up 39936x6656`, `lm_head 202048x6656`):**
       Supports `sk in {1, 2, 3}` (0-LDS native FlyDSL `reduce_scale_bf16` for `sk>1`)
       to saturate all 256 CUs across every `M` from `128` to `8192+`.
    2. **Family 1B — Fused `gate_up + SiLU*up + per-token INT8 Quant` (`39936x6656`):**
       - Pass 1 (`fused_gate_up_swiglu_peaks`): shares `A` across `(gate, up)` tiles,
         evaluates exact `silu_bf16_table(bf16(gate)) * bf16(up) -> bf16` in registers,
         writes `h [M, 19968]` (`2x` smaller than `[M, 39936]`) + in-wave 0-LDS DPP
         per-32-col `peaks [M, 624]`.
       - Pass 2 (`peak_quant_highm`): massively parallel `(M, K/512)` 0-LDS, 0-barrier
         Wave64 kernel computing exact tiled `(qx, xs, sx)` directly for `down_proj`,
         deleting the slow 1-WG-per-row Triton `silu_and_mul_int4_act_quant` launch and
         cutting intermediate MLP HBM traffic in half.

All `@flyc.jit` launchers dispatch strictly through
`vllm.v1.attention.ops.flydsl_kernels._run_compiled` (0 MLIR re-traces, 0 late JIT).
"""

import functools
import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch

import vllm.envs as envs
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

GROUP = 256
_BLOCK_K = 128  # 2 stages of 128 cols = 1 exact 256-col fractional_q4 group
_XCDS = 8
_OOB_SENTINEL = 0x7FFFFFF0
# CDNA4 (gfx950) AMD buffer resource flags: DATA_FORMAT=7 (32-bit), NUM_FORMAT=4 (f32).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)

DEFAULT_MIN_M = 128
DEFAULT_MAX_M = 65536


@dataclass(frozen=True)
class Int4HighMGemmConfig:
    """One compiled 8-wave Ping-Pong W4A8/I8 standalone GEMM specialization."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    sk: int = 1
    swizzle: bool = True
    weight_cache: int = 0

    @property
    def wm(self) -> int:
        return self.bm // (self.mw * 16)

    @property
    def wn(self) -> int:
        return self.bn // (self.nw * 16)

    @property
    def tag(self) -> str:
        sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        sw_s = "_sw1" if self.swizzle else "_sw0"
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_pp8{sk_s}{sw_s}{wc_s}"
        )


@dataclass(frozen=True)
class Int4HighMSwigluConfig:
    """Compiled 8-wave Ping-Pong fused `gate_up + SiLU*up + peaks` specialization."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    swizzle: bool = True
    weight_cache: int = 0

    @property
    def wm(self) -> int:
        return self.bm // (self.mw * 16)

    @property
    def wn_half(self) -> int:
        return self.bn_half // (self.nw * 16)

    @property
    def tag(self) -> str:
        sw_s = "_sw1" if self.swizzle else "_sw0"
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_pp8{sw_s}{wc_s}"
        )


# Named tile templates for Family 1A (Standalone W4A8/I8 GEMM):
#   name -> (bm, bn, mw, nw, sk, swizzle, weight_cache)
STANDALONE_TILES: dict[str, tuple[int, int, int, int, int, bool, int]] = {
    "64x128_2x4w_sk1": (64, 128, 2, 4, 1, True, 0),
    "64x128_2x4w_sk2": (64, 128, 2, 4, 2, True, 0),
    "128x64_4x2w_sk1": (128, 64, 4, 2, 1, True, 0),
    "128x64_4x2w_sk2": (128, 64, 4, 2, 2, True, 0),
    "128x128_2x4w_sk1": (128, 128, 2, 4, 1, True, 0),
    "128x128_2x4w_sk2": (128, 128, 2, 4, 2, True, 0),
    "128x128_4x2w_sk1": (128, 128, 4, 2, 1, True, 0),
    "128x128_4x2w_sk2": (128, 128, 4, 2, 2, True, 0),
    "192x128_2x4w_sk1": (192, 128, 2, 4, 1, True, 0),
    "192x128_2x4w_sk2": (192, 128, 2, 4, 2, True, 0),
    "192x128_2x4w_sk3": (192, 128, 2, 4, 3, True, 0),
    "128x256_2x4w_sk1": (128, 256, 2, 4, 1, True, 0),
    "256x128_4x2w_sk1": (256, 128, 4, 2, 1, True, 0),
}

# Named tile templates for Family 1B (Fused gate_up + SiLU*up + peaks):
#   name -> (bm, bn_half, mw, nw, swizzle, weight_cache)
# Every template satisfies `bn_half // nw == 32`, so `peaks` ALWAYS has shape
# `[M, N_half // 32]` (624 columns for N_half=19968) -> single peak_quant binary!
FUSED_SWIGLU_TILES: dict[str, tuple[int, int, int, int, bool, int]] = {
    "64x128h_2x4w": (64, 128, 2, 4, True, 0),
    "128x64h_4x2w": (128, 64, 4, 2, True, 0),
    "128x128h_2x4w": (128, 128, 2, 4, True, 0),
    "256x64h_4x2w": (256, 64, 4, 2, True, 0),
}

# gfx950 routes that beat both the large-M W4A8 and BF16 cache baselines.
_QUALIFIED_I8_SPEC = (
    "qualified_buckets=1;"
    "min_m=384;"
    "max_m=16384;"
    "head=off;"
    "qkv:128=128x128_4x2w_sk2;"
    "qkv:192=64x128_2x4w_sk2;"
    "qkv:256=128x128_4x2w_sk1;"
    "qkv:320=64x128_2x4w_sk1;"
    "qkv:384=128x128_4x2w_sk1;"
    "qkv:512=192x128_2x4w_sk1;"
    "qkv:1024=192x128_2x4w_sk1;"
    "o:320=64x128_2x4w_sk1;"
    "o:384=64x128_2x4w_sk1;"
    "o:512=128x128_4x2w_sk1;"
    "o:1024=256x128_4x2w_sk1;"
    "o:2048=256x128_4x2w_sk1;"
    "dn:128=128x64_4x2w_sk2;"
    "dn:192=192x128_2x4w_sk3;"
    "dn:224=128x128_4x2w_sk2;"
    "dn:256=128x128_4x2w_sk2;"
    "dn:384=192x128_2x4w_sk2;"
    "dn:512=128x128_4x2w_sk1;"
    "dn:1024=256x128_4x2w_sk1;"
    "dn:2048=256x128_4x2w_sk1;"
    "gu:128=128x128h_2x4w;"
    "gu:192=64x128h_2x4w;"
    "gu:224=128x128h_2x4w;"
    "gu:256=128x128h_2x4w;"
    "gu:320=128x128h_2x4w;"
    "gu:384=128x128h_2x4w;"
    "gu:512=256x64h_4x2w;"
    "gu:1024=256x64h_4x2w;"
    "gu:2048=128x128h_2x4w"
)

_PROJ_SHAPES = {
    (8704, 6656): "qkv",
    (6656, 4096): "o",
    (39936, 6656): "gu",
    (6656, 19968): "dn",
    (202048, 6656): "head",
}


def _spec_str() -> str:
    return (
        os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_SPEC", "")
        or getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_SPEC", "")
        or _QUALIFIED_I8_SPEC
    )


@functools.cache
def _parse_spec(spec: str):
    """Parse optional `VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_SPEC`.

    Semicolon-separated entries:
      * `min_m=128`, `max_m=65536`
      * `qkv=off`, `o=off`, `dn=off`, `gu=off`, `head=off`
      * `qualified_buckets=1` (use nearest measured row count per projection)
      * `swiglu=off` (disable fused gate_up SwiGLU, keep standalone GEMM)
      * `<proj>:<M>=<tile|off>` (e.g. `dn:384=128x128_2x4w_sk2;gu:512=128x128h_2x4w`)
      * `<M>x<N>x<K>=<tile|off>` (exact override)
    """
    min_m = DEFAULT_MIN_M
    max_m = DEFAULT_MAX_M
    enabled: dict[str, bool] = {
        "qkv": True,
        "o": True,
        "dn": True,
        "gu": True,
        "head": True,
        "swiglu": True,
        "pinned_only": False,
        "qualified_buckets": False,
    }
    by_proj_m: dict[tuple[str, int], str] = {}
    exact_mnk: dict[tuple[int, int, int], str] = {}
    for raw in spec.split(";"):
        tok = raw.strip()
        if not tok or "=" not in tok:
            continue
        lhs, rhs = (p.strip() for p in tok.split("=", 1))
        if lhs == "min_m":
            min_m = int(rhs)
        elif lhs == "max_m":
            max_m = int(rhs)
        elif lhs in enabled:
            enabled[lhs] = rhs.lower() not in ("0", "off", "false")
        elif ":" in lhs:
            proj, m_s = lhs.split(":", 1)
            by_proj_m[(proj.strip(), int(m_s.strip()))] = rhs
        elif lhs.count("x") == 2:
            m_s, n_s, k_s = lhs.split("x")
            exact_mnk[(int(m_s), int(n_s), int(k_s))] = rhs
    return min_m, max_m, enabled, by_proj_m, exact_mnk


@functools.lru_cache(maxsize=4096)
def _qualified_tile(spec: str, proj: str, m: int) -> str:
    _, _, _, pins, _ = _parse_spec(spec)
    # At and above this measured crossover, cached BF16 is the QKV default.
    if proj == "qkv" and m >= 2048:
        return "off"
    rows = [rows for name, rows in pins if name == proj]
    if not rows:
        return "off"
    nearest = min(rows, key=lambda rows: (abs(rows - m), rows))
    return pins[proj, nearest]


def _m_bucket(m: int) -> int:
    """Map arbitrary `M >= 128` to a canonical bucket for spec lookup & selection."""
    if m <= 192:
        return 192
    if m <= 224:
        return 224
    if m <= 256:
        return 256
    if m <= 320:
        return 320
    if m <= 384:
        return 384
    if m <= 512:
        return 512
    if m <= 1024:
        return 1024
    return 2048


def supports_int4_highm_i8(n: int, k: int) -> bool:
    """Check whether `(N, K)` can run on the 8-wave Ping-Pong W4A8/I8 kernels."""
    if n <= 0 or k < 3 * GROUP or k % GROUP != 0 or n % 64 != 0:
        return False
    proj = _PROJ_SHAPES.get((n, k))
    if proj is not None:
        _, _, enabled, _, _ = _parse_spec(_spec_str())
        if not enabled.get(proj, True):
            return False
    return True


def highm_i8_min_m() -> int:
    min_m, _, _, _, _ = _parse_spec(_spec_str())
    return min_m


def select_gemm_tile(m: int, n: int, k: int) -> str | None:
    """Select CU- & L2-optimal 8-wave Ping-Pong tile for standalone W4A8/I8 GEMM."""
    min_m, max_m, enabled, by_proj_m, exact_mnk = _parse_spec(_spec_str())
    if m < min_m or m > max_m:
        return None
    if n <= 0 or k < 3 * GROUP or k % GROUP != 0 or n % 64 != 0:
        return None
    groups = k // GROUP
    proj = _PROJ_SHAPES.get((n, k), "other")
    if proj in enabled and not enabled[proj]:
        return None

    def _valid(tname: str) -> str | None:
        if tname.lower() == "off":
            return None
        spec = STANDALONE_TILES.get(tname)
        if spec is None:
            return None
        _, bn, _, _, sk, _, _ = spec
        if n % bn != 0 or groups % sk != 0 or (groups // sk) < 3:
            return None
        return tname

    if (m, n, k) in exact_mnk:
        return _valid(exact_mnk[(m, n, k)])
    if (proj, m) in by_proj_m:
        return _valid(by_proj_m[(proj, m)])
    if enabled["pinned_only"]:
        return None
    if enabled["qualified_buckets"]:
        return _valid(_qualified_tile(_spec_str(), proj, m))
    bkt = _m_bucket(m)
    if (proj, bkt) in by_proj_m:
        return _valid(by_proj_m[(proj, bkt)])

    # Default CU-saturating geometry on MI355X (256 CUs, 8 XCDs):
    can_bn128 = n % 128 == 0
    can_bn256 = n % 256 == 0
    can_sk2 = groups % 2 == 0 and (groups // 2) >= 3
    can_sk3 = groups % 3 == 0 and (groups // 3) >= 3

    if proj == "dn":  # 6656 x 19968 (52 x 128 tiles, G=78)
        if m <= 256:
            if can_bn128 and can_sk2:
                return "64x128_2x4w_sk2"
            return "128x64_4x2w_sk2" if can_sk2 else "128x64_4x2w_sk1"
        if m <= 384:
            if m == 384 and can_bn128 and can_sk3:
                return "192x128_2x4w_sk3"
            if can_bn128 and can_sk2:
                return "128x128_2x4w_sk2"
        if m <= 512:
            return "128x128_2x4w_sk2" if (can_bn128 and can_sk2) else "128x64_4x2w_sk1"
        if m <= 1024:
            return "128x128_2x4w_sk1" if can_bn128 else "128x64_4x2w_sk1"
        return "256x128_4x2w_sk1" if can_bn128 else "128x64_4x2w_sk1"

    if proj == "o":  # 6656 x 4096 (52 x 128 tiles, G=16)
        if m <= 256:
            return "64x128_2x4w_sk2" if (can_bn128 and can_sk2) else "128x64_4x2w_sk1"
        if m <= 512:
            return "128x128_2x4w_sk2" if (can_bn128 and can_sk2) else "128x64_4x2w_sk1"
        if m <= 1024:
            return "128x128_2x4w_sk1" if can_bn128 else "128x64_4x2w_sk1"
        return "256x128_4x2w_sk1" if can_bn128 else "128x64_4x2w_sk1"

    if proj == "qkv":  # 8704 x 6656 (68 x 128 tiles, G=26)
        if m <= 192:
            return "64x128_2x4w_sk2" if (can_bn128 and can_sk2) else "128x64_4x2w_sk1"
        if m <= 384:
            return "128x128_2x4w_sk2" if (can_bn128 and can_sk2) else "128x64_4x2w_sk1"
        if m <= 1024:
            return "128x128_2x4w_sk1" if can_bn128 else "128x64_4x2w_sk1"
        return "256x128_4x2w_sk1" if can_bn128 else "128x64_4x2w_sk1"

    # Wide projections (gate_up 39936x6656, lm_head 202048x6656, or generic):
    if m <= 256:
        return "128x128_2x4w_sk1" if can_bn128 else "128x64_4x2w_sk1"
    if m <= 512:
        return "128x128_2x4w_sk1" if can_bn128 else "128x64_4x2w_sk1"
    if m <= 1024 and can_bn256:
        return "128x256_2x4w_sk1"
    return "256x128_4x2w_sk1" if can_bn128 else "128x64_4x2w_sk1"


def select_fused_swiglu_tile(m: int, n_half: int, k: int) -> str | None:
    """Select CU- & L2-optimal 8-wave Ping-Pong tile for fused gate_up+SwiGLU."""
    min_m, max_m, enabled, by_proj_m, exact_mnk = _parse_spec(_spec_str())
    if not enabled.get("swiglu", True) or not enabled.get("gu", True):
        return None
    if m < min_m or m > max_m:
        return None
    if k < 3 * GROUP or k % GROUP != 0 or n_half % 64 != 0 or n_half % GROUP != 0:
        return None

    def _valid(tname: str) -> str | None:
        if tname.lower() == "off":
            return None
        spec = FUSED_SWIGLU_TILES.get(tname)
        if spec is None:
            return None
        _, bn_h, _, _, _, _ = spec
        if n_half % bn_h != 0:
            return None
        return tname

    if (m, 2 * n_half, k) in exact_mnk:
        return _valid(exact_mnk[(m, 2 * n_half, k)])
    if ("gu", m) in by_proj_m:
        return _valid(by_proj_m[("gu", m)])
    if enabled["pinned_only"]:
        return None
    if enabled["qualified_buckets"]:
        return _valid(_qualified_tile(_spec_str(), "gu", m))
    bkt = _m_bucket(m)
    if ("gu", bkt) in by_proj_m:
        return _valid(by_proj_m[("gu", bkt)])

    can_128h = n_half % 128 == 0
    if m <= 192:
        return "64x128h_2x4w" if can_128h else "128x64h_4x2w"
    if m <= 256:
        return "128x128h_2x4w" if can_128h else "128x64h_4x2w"
    if m <= 320:
        return "64x128h_2x4w" if can_128h else "128x64h_4x2w"
    if m <= 512:
        return "128x128h_2x4w" if can_128h else "128x64h_4x2w"
    return "256x64h_4x2w"


# ---------------------------------------------------------------------------
# Pure FlyDSL / MLIR / ROCDL Helpers (0 HIP, 0 Triton, 0 inline asm, 0 aiter)
# ---------------------------------------------------------------------------


@functools.cache
def _fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, rocdl, scf
    from flydsl._mlir.ir import Attribute, IndexType, InsertionPoint, Type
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

    def buf_load_v4i32(rsrc, voff_bytes, soff_bytes=0, cache_modifier=0):
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, cache_modifier),
        ).result

    def buf_load_v2i32(rsrc, voff_bytes, soff_bytes=0, cache_modifier=0):
        return rocdl.RawPtrBufferLoadOp(
            T.vec(2, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, cache_modifier),
        ).result

    def buf_load_i32(rsrc, voff_bytes, soff_bytes=0, cache_modifier=0):
        return fx.Int32(
            rocdl.RawPtrBufferLoadOp(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(fx.Int32(soff_bytes)),
                aux=ir.IntegerAttr.get(T.i32, cache_modifier),
            ).result
        )

    def buf_load_f32(rsrc, voff_bytes, soff_bytes=0, cache_modifier=0):
        return fx.Float32(
            rocdl.RawPtrBufferLoadOp(
                T.f32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(fx.Int32(soff_bytes)),
                aux=ir.IntegerAttr.get(T.i32, cache_modifier),
            ).result
        )

    def buf_store_v4i32(val, rsrc, voff_bytes, soff_bytes=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(val),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_v2i32(val, rsrc, voff_bytes, soff_bytes=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(val),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_i32(val_i32, rsrc, voff_bytes, soff_bytes=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Int32(val_i32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_f32(val_f32, rsrc, voff_bytes, soff_bytes=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Float32(val_f32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_i16(val_i16, rsrc, voff_bytes, soff_bytes=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(val_i16),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def lds_a3_ptr(base_i32, byte_off_i32):
        addr = fx.Int32(base_i32) + fx.Int32(byte_off_i32)
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def lds_store_v4i32(val, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(val), p, alignment=16)

    def lds_load_v4i32(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return llvm.LoadOp(T.vec(4, T.i32), p, alignment=16).result

    def fma2(a, b, c):
        return llvm.call_intrinsic(
            T.vec(2, T.f32),
            "llvm.fma.v2f32",
            [fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(c)],
            [],
            [],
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

    def minnum_f32(a, b):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.minnum.f32",
                [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
                [],
                [],
            )
        )

    def roundeven_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32, "llvm.roundeven.f32", [fx.as_ir_value(fx.Float32(a))], [], []
            )
        )

    def unpack_f16_pair(word_i32):
        v2f16 = llvm.BitcastOp(
            T.vec(2, T.f16), fx.as_ir_value(fx.Int32(word_i32))
        ).result
        v2f32 = arith.ExtFOp(T.vec(2, T.f32), v2f16).result
        v = Vec(v2f32)
        return fx.Float32(v[0]), fx.Float32(v[1])

    def pair_f32(a, b):
        return fx.as_ir_value(
            Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
        )

    def pk_bf16(a, b):
        return fx.Int32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
            )
        )

    def dpp_i32(val_i32, dpp_ctrl: int):
        vi = fx.Int32(val_i32)
        r = llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.update.dpp.i32",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Int32(dpp_ctrl)),
                fx.as_ir_value(fx.Int32(0xF)),
                fx.as_ir_value(fx.Int32(0xF)),
                fx.as_ir_value(fx.Boolean(True)),
            ],
            [],
            [],
        )
        return fx.Int32(r)

    def dpp_f32(val_f32, dpp_ctrl: int):
        vi = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(fx.Float32(val_f32))).result)
        r = dpp_i32(vi, dpp_ctrl)
        return fx.Float32(llvm.BitcastOp(T.f32, fx.as_ir_value(r)).result)

    def permlane16_swap_i32(val_i32, is_upper16):
        vi = fx.Int32(val_i32)
        st_ty = Type.parse("!llvm.struct<(i32, i32)>")
        sw = llvm.call_intrinsic(
            st_ty,
            "llvm.amdgcn.permlane16.swap",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Boolean(False)),
                fx.as_ir_value(fx.Boolean(False)),
            ],
            [],
            [],
        )
        s0 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [0]).result)
        s1 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [1]).result)
        return is_upper16.select(s0, s1)

    def permlane32_swap_i32(val_i32, is_upper32):
        vi = fx.Int32(val_i32)
        st_ty = Type.parse("!llvm.struct<(i32, i32)>")
        sw = llvm.call_intrinsic(
            st_ty,
            "llvm.amdgcn.permlane32.swap",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Boolean(False)),
                fx.as_ir_value(fx.Boolean(False)),
            ],
            [],
            [],
        )
        s0 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [0]).result)
        s1 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [1]).result)
        return is_upper32.select(s0, s1)

    def reduce16_max_dpp(val_f32):
        """Exact 16-lane in-row max using 4 single-cycle DPP ops (0 LDS, 0 bpermute)."""
        m = maxnum_f32(val_f32, dpp_f32(val_f32, 0xB1))  # quad_perm:[1,0,3,2] (XOR 1)
        m = maxnum_f32(m, dpp_f32(m, 0x4E))  # quad_perm:[2,3,0,1] (XOR 2)
        m = maxnum_f32(m, dpp_f32(m, 0x141))  # row_half_mirror (XOR 4 within 8)
        m = maxnum_f32(m, dpp_f32(m, 0x128))  # row_ror:8 (XOR 8 within 16)
        return m

    def reduce32_sum_i32_dpp(val_i32, is_upper16):
        """Exact 32-lane int32 sum via 4 DPP + 1 permlane16_swap (0 LDS, 0 bpermute)."""
        s = fx.Int32(val_i32) + dpp_i32(val_i32, 0xB1)
        s = s + dpp_i32(s, 0x4E)
        s = s + dpp_i32(s, 0x141)
        s = s + dpp_i32(s, 0x128)
        s = s + permlane16_swap_i32(s, is_upper16)
        return s

    def reduce64_max_dpp(val_f32, is_upper16, is_upper32):
        """Exact 64-lane max via 4 DPP + permlane16 + permlane32 (0 LDS, 0 bpermute)."""
        m = reduce16_max_dpp(val_f32)
        mi = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(m)).result)
        m16 = fx.Float32(
            llvm.BitcastOp(
                T.f32, fx.as_ir_value(permlane16_swap_i32(mi, is_upper16))
            ).result
        )
        m = maxnum_f32(m, m16)
        mi2 = fx.Int32(llvm.BitcastOp(T.i32, fx.as_ir_value(m)).result)
        m32 = fx.Float32(
            llvm.BitcastOp(
                T.f32, fx.as_ir_value(permlane32_swap_i32(mi2, is_upper32))
            ).result
        )
        return maxnum_f32(m, m32)

    def mfma_i8(a_v4i32, b_v4i32, c_v4i32):
        return rocdl.mfma_i32_16x16x64_i8_(
            T.vec(4, T.i32),
            fx.as_ir_value(a_v4i32),
            fx.as_ir_value(b_v4i32),
            fx.as_ir_value(c_v4i32),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
        )

    def unpack_u4_pair(w0_i32, w1_i32):
        """Unpack 2 packed u4 dwords (16 weights) into 1 v4i32 (16 int8 [0..15])."""
        i32 = fx.Int32
        mask = i32(0x0F0F0F0F)
        a = i32(w0_i32)
        b = i32(w1_i32)
        return fx.as_ir_value(
            Vec.from_elements(
                [a & mask, a.shrui(i32(4)) & mask, b & mask, b.shrui(i32(4)) & mask],
                i32,
            )
        )

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        ir=ir,
        arith=arith,
        llvm=llvm,
        rocdl=rocdl,
        scf=scf,
        IndexType=IndexType,
        InsertionPoint=InsertionPoint,
        T=T,
        Vec=Vec,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_v2i32=buf_load_v2i32,
        buf_load_i32=buf_load_i32,
        buf_load_f32=buf_load_f32,
        buf_store_v4i32=buf_store_v4i32,
        buf_store_v2i32=buf_store_v2i32,
        buf_store_i32=buf_store_i32,
        buf_store_f32=buf_store_f32,
        buf_store_i16=buf_store_i16,
        lds_store_v4i32=lds_store_v4i32,
        lds_load_v4i32=lds_load_v4i32,
        fma2=fma2,
        fma_f32=fma_f32,
        fabs_f32=fabs_f32,
        maxnum_f32=maxnum_f32,
        minnum_f32=minnum_f32,
        roundeven_f32=roundeven_f32,
        unpack_f16_pair=unpack_f16_pair,
        pair_f32=pair_f32,
        pk_bf16=pk_bf16,
        dpp_i32=dpp_i32,
        dpp_f32=dpp_f32,
        reduce16_max_dpp=reduce16_max_dpp,
        reduce32_sum_i32_dpp=reduce32_sum_i32_dpp,
        reduce64_max_dpp=reduce64_max_dpp,
        mfma_i8=mfma_i8,
        unpack_u4_pair=unpack_u4_pair,
    )


def _run(launch, *args, device: torch.device) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    _run_compiled(launch, *args, torch.cuda.current_stream(device))


# ---------------------------------------------------------------------------
# Family 1A: Standalone 8-Wave Ping-Pong W4A8/INT8 GEMM (`v_mfma_i32_16x16x64_i8`)
# ---------------------------------------------------------------------------


@functools.cache
def build_int4_highm_i8_gemm(
    c: Int4HighMGemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """Build 8-wave 2-stage Ping-Pong W4A8/INT8 standalone GEMM kernel (`dma == 0`).

    * Reads tiled `qx [M, K]` (int8), `xs [M]` (f32), `sx [M, G]` (f32 bits in i32),
      packed `qw [N, K/2]` (u8, `int4_gfx950.pack()`), interleaved `ws [N, G, 2]` (f16).
    * When `c.sk == 1`, applies `xs[row]` and stores BF16 directly to `p_y [M, N]`.
    * When `c.sk > 1`, stores FP32 partials to `p_y [sk, M, N]` for `reduce_scale_bf16`.
    """
    assert c.mw * c.nw == 8
    assert c.bm % 64 == 0 and c.bn in (64, 128, 256)
    assert c.k % GROUP == 0 and (c.k // GROUP) % c.sk == 0
    groups_total = c.k // GROUP
    groups_local = groups_total // c.sk
    assert groups_local >= 3

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm, wn = c.wm, c.wn
    a_turns = c.bm // 64
    a_m16_cnt = c.bm // 16
    b_n16_cnt = c.bn // 16
    b_n32_cnt = c.bn // 32
    # Each 16x64 subtile occupies 1024 B in MFMA lane order ([k16=4][mn16=16][16B]).
    # Per stage (BK=128 = 2 k_subs): A = BM*128 B, B = BN*128 B.
    a_stage_bytes = c.bm * _BLOCK_K
    b_stage_bytes = c.bn * _BLOCK_K
    stage_bytes = a_stage_bytes + b_stage_bytes
    smem_bytes = 2 * stage_bytes

    # B load geometry across 8 symmetric waves (WG0: waves 0..3, WG1: waves 4..7):
    #   BN=64:  8 waves x 1 v2i32 (8 B)  -> unpack -> 1 ds_write_b128 (16 B)
    #   BN=128: 8 waves x 1 v4i32 (16 B) -> unpack -> 2 ds_write_b128 (32 B)
    #   BN=256: 8 waves x 2 v4i32 (32 B) -> unpack -> 4 ds_write_b128 (64 B)
    b_use_v2 = c.bn == 64
    b_loads = 1 if c.bn <= 128 else 2

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    mut_tag = ""
    if inject_race:
        mut_tag += "_race"
    if wrong_offset:
        mut_tag += "_badOff"
    name = f"glimmer_mi355x_int4_highm_i8_gemm_{c.tag}{mut_tag}"

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_group = f.uniform_i32(
            wave.shrui(i32(2))
        )  # 0 (waves 0..3) or 1 (waves 4..7)
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))

        lane_col = lane & i32(15)
        lane_half = lane.shrui(i32(4))  # 0..3
        lane_r32 = lane & i32(31)
        lane_k16_bit = lane.shrui(i32(5))  # 0 or 1
        lane_half16 = (lane.shrui(i32(4))) & i32(1)  # 0 or 1

        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)

        if const_expr(c.swizzle):
            slot = f.uniform_i32(wg // i32(_XCDS))
            m_block = f.uniform_i32(slot % m_blocks)
            n_block = f.uniform_i32(
                (slot // m_blocks) * i32(_XCDS) + (wg & i32(_XCDS - 1))
            )
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        if n_block < n_blocks:
            row0 = f.uniform_i32(m_block * i32(c.bm))
            col0 = f.uniform_i32(n_block * i32(c.bn))
            rem_m = f.uniform_i32(m_rows - row0)
            tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
            g_base = (
                f.uniform_i32(split_id * i32(groups_local))
                if const_expr(c.sk > 1)
                else i32(0)
            )

            # 64-bit row-base buffer resources (zero 32-bit offset overflow for any M).
            a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total * 4),
                tile_m_live * i32(groups_total * 4),
            )
            b_n32_base = f.uniform_i32(n_block * i32(b_n32_cnt))
            b_buf = f.make_rsrc(
                p_qw + i64(b_n32_base) * i64(16 * c.k),
                i32(b_n32_cnt * 16 * c.k),
            )
            ws_buf = f.make_rsrc(
                p_ws + i64(b_n32_base) * i64(groups_total * 128),
                i32(b_n32_cnt * groups_total * 128),
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            oob = i32(_OOB_SENTINEL)

            # --- Precompute loop-invariant A load & 0-bank LDS write offsets ---
            # Fold `t`-dependent LDS write offset (`t * 4096`) into constant immediate
            # `offset:` on `ds_write_b128` -> saves `a_turns - 1` VGPRs!
            a32_w = f.uniform_i32(wave.shrui(i32(2)))
            k32_w = f.uniform_i32(wave & i32(3))
            a_ksub_w = f.uniform_i32(k32_w.shrui(i32(1)))
            a_k16_base_w = f.uniform_i32((k32_w & i32(1)) * i32(2))
            a_k16_in_panel = a_ksub_w * i32(4) + a_k16_base_w + lane_k16_bit
            a_k16_in_sub = a_k16_base_w + lane_k16_bit

            a_ld_voffs = []
            a_tile_counts = []
            for t in range_constexpr(a_turns):
                s32 = f.uniform_i32(i32(t * 2) + a32_w)
                sub_rem = f.uniform_i32(rem_m - s32 * i32(32))
                sub_valid = sub_rem > i32(0)
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (lane_r32 < cnt).select(lane_r32, cnt - i32(1))
                voff = s32 * i32(32 * c.k) + (a_k16_in_panel * cnt + own) * i32(16)
                a_ld_voffs.append(sub_valid.select(voff, oob))
                a_tile_counts.append(cnt)

            a_wr_base = (
                a_ksub_w * i32(a_m16_cnt) + a32_w * i32(2) + lane_half16
            ) * i32(1024) + (a_k16_in_sub * i32(16) + lane_col) * i32(16)

            # --- Precompute loop-invariant B load & 0-bank LDS write offsets ---
            lane_x16 = lane * i32(16)
            b_u0_lane_off = lane_half16 * i32(1024) + (
                lane_k16_bit * i32(16) + lane_col
            ) * i32(16)
            b_ld_voff_list = []
            b_ld_base_soffs = []
            b_wr_offs_u0 = []
            if const_expr(b_use_v2):
                t_idx = f.uniform_i32(wave.shrui(i32(1)))
                h_idx = f.uniform_i32(wave & i32(1))
                b_n32_w = f.uniform_i32(t_idx.shrui(i32(1)))
                b_ks_w = f.uniform_i32(t_idx & i32(1))
                b_ld_voff_list.append(lane_x16 + h_idx * i32(8))
                b_ld_base_soffs.append(
                    f.uniform_i32(b_n32_w * i32(16 * c.k) + b_ks_w * i32(1024))
                )
                b_wr_offs_u0.append(
                    i32(a_stage_bytes)
                    + (b_ks_w * i32(b_n16_cnt) + b_n32_w * i32(2)) * i32(1024)
                    + b_u0_lane_off
                    + h_idx * i32(512)
                )
            else:
                for bl in range_constexpr(b_loads):
                    t_idx = f.uniform_i32(wave + i32(bl * 8))
                    b_n32_w = f.uniform_i32(t_idx.shrui(i32(1)))
                    b_ks_w = f.uniform_i32(t_idx & i32(1))
                    b_ld_voff_list.append(lane_x16)
                    b_ld_base_soffs.append(
                        f.uniform_i32(b_n32_w * i32(16 * c.k) + b_ks_w * i32(1024))
                    )
                    b_wr_offs_u0.append(
                        i32(a_stage_bytes)
                        + (b_ks_w * i32(b_n16_cnt) + b_n32_w * i32(2)) * i32(1024)
                        + b_u0_lane_off
                    )

            # --- Single base VGPR each for A & B LDS reads (immediate offset:) ---
            a_rd_base = f.uniform_i32(wave_m * i32(wm * 1024)) + lane_x16
            b_rd_base = (
                f.uniform_i32(i32(a_stage_bytes) + wave_n * i32(wn * 1024)) + lane_x16
            )

            # --- Compact `sx` counts (SGPRs) + on-the-fly `ws_voff` (saves VGPRs) ---
            sx_counts = []
            sx_voffs = []
            for mi in range_constexpr(wm):
                m16 = f.uniform_i32(wave_m * i32(wm) + i32(mi))
                s32 = f.uniform_i32(m16.shrui(i32(1)))
                h16 = f.uniform_i32(m16 & i32(1))
                sub_rem = f.uniform_i32(rem_m - s32 * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                intra = h16 * i32(16) + lane_half * i32(4)
                valid = (sub_rem > i32(0)) & (intra < cnt)
                voff = (s32 * i32(32 * groups_total) + intra) * i32(4)
                sx_voffs.append(valid.select(voff, oob))
                sx_counts.append(cnt)

            lane_col_x4 = lane_col * i32(4)

            def load_ab(panel):
                va = []
                for t in range_constexpr(a_turns):
                    a_soff = f.uniform_i32(panel * a_tile_counts[t] * i32(128))
                    va.append(f.buf_load_v4i32(a_buf, a_ld_voffs[t], a_soff, 0))
                vb = []
                p_off = f.uniform_i32(panel * i32(2048))
                for bl in range_constexpr(b_loads):
                    b_soff = f.uniform_i32(b_ld_base_soffs[bl] + p_off)
                    if const_expr(b_use_v2):
                        vb.append(
                            f.buf_load_v2i32(
                                b_buf, b_ld_voff_list[bl], b_soff, c.weight_cache
                            )
                        )
                    else:
                        vb.append(
                            f.buf_load_v4i32(
                                b_buf, b_ld_voff_list[bl], b_soff, c.weight_cache
                            )
                        )
                return va, vb

            def load_meta(g_abs):
                sx_list = []
                for mi in range_constexpr(wm):
                    s_soff = f.uniform_i32(g_abs * sx_counts[mi] * i32(4))
                    sx_list.append(f.buf_load_v4i32(sx_buf, sx_voffs[mi], s_soff, 0))
                ws_list = []
                w_base = f.uniform_i32(g_abs * i32(128))
                for ni in range_constexpr(wn):
                    n16 = f.uniform_i32(wave_n * i32(wn) + i32(ni))
                    b32 = f.uniform_i32(n16.shrui(i32(1)))
                    bh16 = f.uniform_i32(n16 & i32(1))
                    w_soff = f.uniform_i32(
                        w_base + b32 * i32(groups_total * 128) + bh16 * i32(64)
                    )
                    ws_list.append(f.buf_load_i32(ws_buf, lane_col_x4, w_soff, 0))
                return sx_list, ws_list

            def store_ab_lds(stage_idx: int, va, vb):
                s_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
                for t in range_constexpr(a_turns):
                    f.lds_store_v4i32(va[t], s_base + a_wr_base, i32(t * 4 * 1024))
                for bl in range_constexpr(b_loads):
                    if const_expr(b_use_v2):
                        v2 = Vec(vb[bl])
                        u0 = f.unpack_u4_pair(v2[0], v2[1])
                        f.lds_store_v4i32(u0, s_base, b_wr_offs_u0[bl])
                    else:
                        v4 = Vec(vb[bl])
                        u0 = f.unpack_u4_pair(v4[0], v4[1])
                        u1 = f.unpack_u4_pair(v4[2], v4[3])
                        f.lds_store_v4i32(u0, s_base, b_wr_offs_u0[bl])
                        f.lds_store_v4i32(u1, s_base + b_wr_offs_u0[bl], i32(512))

            def read_ab_lds(stage_idx: int):
                s_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
                a_p = s_base + a_rd_base
                b_p = s_base + b_rd_base
                ra = [
                    [
                        f.lds_load_v4i32(a_p, i32((ks * a_m16_cnt + mi) * 1024))
                        for mi in range_constexpr(wm)
                    ]
                    for ks in range_constexpr(2)
                ]
                rb = [
                    [
                        f.lds_load_v4i32(b_p, i32((ks * b_n16_cnt + ni) * 1024))
                        for ni in range_constexpr(wn)
                    ]
                    for ks in range_constexpr(2)
                ]
                return ra, rb

            n_acc = wm * wn
            bias_v4 = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
            unbias2 = Vec.filled(2, -12582912.0, f32)
            zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))

            # Chunked per-panel MFMA + immediate FP32 dequantize:
            # Keeps peak `dot` VGPRs <= 4..16 VGPRs (0 spills on 128x256 / 256x128!).
            m_step = 1 if n_acc >= 16 else (2 if wm >= 4 else wm)
            n_step = 1 if n_acc >= 16 else (2 if wn >= 4 else wn)

            def panel_mfma_dequant(ra, rb, sx_list, ws_list, acc, add_offset: bool):
                out_acc = list(acc)
                for n0 in range_constexpr(0, wn, n_step):
                    n1 = min(n0 + n_step, wn)
                    ws_blk = []
                    for ni in range_constexpr(n0, n1):
                        w_sc, w_of = f.unpack_f16_pair(ws_list[ni])
                        if const_expr(wrong_offset):
                            w_of = f32(0.0)
                        ws_blk.append((f.pair_f32(w_sc, w_sc), f.pair_f32(w_of, w_of)))
                    for m0 in range_constexpr(0, wm, m_step):
                        m1 = min(m0 + m_step, wm)
                        dots = {}
                        for mi in range_constexpr(m0, m1):
                            for ni in range_constexpr(n0, n1):
                                dots[(mi, ni)] = bias_v4
                        for ks in range_constexpr(2):
                            for mi in range_constexpr(m0, m1):
                                a_op = ra[ks][mi]
                                for ni in range_constexpr(n0, n1):
                                    dots[(mi, ni)] = f.mfma_i8(
                                        a_op, rb[ks][ni], dots[(mi, ni)]
                                    )
                        for mi in range_constexpr(m0, m1):
                            if const_expr(add_offset):
                                sv = Vec(sx_list[mi])
                                sp0 = f.pair_f32(
                                    i32(sv[0]).bitcast(f32), i32(sv[1]).bitcast(f32)
                                )
                                sp1 = f.pair_f32(
                                    i32(sv[2]).bitcast(f32), i32(sv[3]).bitcast(f32)
                                )
                            for ni in range_constexpr(n0, n1):
                                idx = mi * wn + ni
                                w_sc2, w_of2 = ws_blk[ni - n0]
                                dv = Vec(dots[(mi, ni)])
                                av = Vec(out_acc[idx])
                                p0 = (
                                    Vec(
                                        f.pair_f32(
                                            i32(dv[0]).bitcast(f32),
                                            i32(dv[1]).bitcast(f32),
                                        )
                                    )
                                    + unbias2
                                )
                                p1 = (
                                    Vec(
                                        f.pair_f32(
                                            i32(dv[2]).bitcast(f32),
                                            i32(dv[3]).bitcast(f32),
                                        )
                                    )
                                    + unbias2
                                )
                                if const_expr(add_offset):
                                    t0 = f.fma2(w_of2, sp0, p0)
                                    t1 = f.fma2(w_of2, sp1, p1)
                                else:
                                    t0, t1 = p0, p1
                                n0_v = Vec(f.fma2(w_sc2, t0, f.pair_f32(av[0], av[1])))
                                n1_v = Vec(f.fma2(w_sc2, t1, f.pair_f32(av[2], av[3])))
                                out_acc[idx] = fx.as_ir_value(
                                    Vec.from_elements(
                                        [
                                            f32(n0_v[0]),
                                            f32(n0_v[1]),
                                            f32(n1_v[0]),
                                            f32(n1_v[1]),
                                        ],
                                        f32,
                                    )
                                )
                return out_acc

            def group_step(g_abs, has_next: bool, acc, va1, vb1):
                p_cur = f.uniform_i32(g_abs << i32(1))
                # --- Half 0: cur=LDS[0], prefetch meta(g)+panel 2g+2, write 2g+1 ---
                sx_cur, ws_cur = load_meta(g_abs)
                if const_expr(has_next):
                    va_n0, vb_n0 = load_ab(f.uniform_i32(p_cur + i32(2)))
                else:
                    va_n0, vb_n0 = va1, vb1

                fx.rocdl.sched_barrier(0)
                store_ab_lds(1, va1, vb1)
                ra0, rb0 = read_ab_lds(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                acc = panel_mfma_dequant(ra0, rb0, sx_cur, ws_cur, acc, True)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # --- Half 1: cur=LDS[1], prefetch 2g+3, write 2g+2 -> LDS[0] ---
                if const_expr(has_next):
                    va_n1, vb_n1 = load_ab(f.uniform_i32(p_cur + i32(3)))
                else:
                    va_n1, vb_n1 = va1, vb1

                fx.rocdl.sched_barrier(0)
                if const_expr(has_next):
                    store_ab_lds(0, va_n0, vb_n0)
                ra1, rb1 = read_ab_lds(1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                acc = panel_mfma_dequant(ra1, rb1, sx_cur, ws_cur, acc, False)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                return acc, va_n1, vb_n1

            # --- Prologue: load panel 0 & panel 1, stage panel 0 -> LDS[0] ---
            p0 = f.uniform_i32(g_base << i32(1))
            va0, vb0 = load_ab(p0)
            va1, vb1 = load_ab(f.uniform_i32(p0 + i32(1)))
            fx.rocdl.sched_barrier(0)
            store_ab_lds(0, va0, vb0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
                if wave_group == i32(1):
                    fx.rocdl.s_barrier()  # True 8-wave Ping-Pong stagger!

            def _pack(acc_l, va_l, vb_l):
                return [fx.as_ir_value(v) for v in (*acc_l, *va_l, *vb_l)]

            def _unpack(vals):
                off = 0
                acc_l = vals[off : off + n_acc]
                off += n_acc
                va_l = vals[off : off + a_turns]
                off += a_turns
                vb_l = vals[off : off + b_loads]
                return acc_l, va_l, vb_l

            idx_ty = f.IndexType.get()
            init_vals = _pack([zero_v4f] * n_acc, va1, vb1)
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, groups_local - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                init_vals,
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(
                    arith.IndexCastOp(T.i32, loop.induction_variable).result
                )
                c_acc, c_va, c_vb = _unpack(list(loop.inner_iter_args))
                c_acc, c_va, c_vb = group_step(
                    f.uniform_i32(g_base + iv), True, c_acc, c_va, c_vb
                )
                scf.YieldOp(_pack(c_acc, c_va, c_vb))

            c_acc, c_va, c_vb = _unpack(list(loop.results))

            # --- Drain final group cleanly ---
            c_acc, _, _ = group_step(
                f.uniform_i32(g_base + i32(groups_local - 1)), False, c_acc, c_va, c_vb
            )
            if const_expr(not inject_race):  # noqa: SIM102
                if wave_group == i32(0):
                    fx.rocdl.s_barrier()  # Balance stagger barrier cleanly

            # --- Epilogue ---
            if const_expr(c.sk == 1):
                xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
                y_buf = f.make_rsrc(
                    p_y + i64(row0) * i64(n_cols) * i64(2),
                    tile_m_live * n_cols * i32(2),
                )
                is_even_col = (lane_col & i32(1)) == i32(0)
                for mi in range_constexpr(wm):
                    m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(16))
                    # Load 4 row scales `xs` (coalesced via lane_half*4 + 0..3)
                    sc_v = Vec(
                        f.buf_load_v4i32(
                            xs_buf, (m_base + lane_half * i32(4)) * i32(4), 0, 0
                        )
                    )
                    row_scales = [i32(sc_v[j]).bitcast(f32) for j in range_constexpr(4)]
                    for ni in range_constexpr(wn):
                        n_abs = col0 + (wave_n * i32(wn) + i32(ni)) * i32(16) + lane_col
                        av = Vec(c_acc[mi * wn + ni])
                        for j in range_constexpr(4):
                            r_loc = m_base + lane_half * i32(4) + i32(j)
                            val = f32(av[j]) * row_scales[j]
                            # Pack even/odd cols via 1-cycle DPP quad_perm:[1,0,3,2]
                            # so even lanes issue coalesced 32-bit `buffer_store_dword`!
                            val_peer = f.dpp_f32(val, 0xB1)
                            word = f.pk_bf16(val, val_peer)
                            if is_even_col & (r_loc < tile_m_live) & (n_abs < n_cols):
                                f.buf_store_i32(
                                    word, y_buf, (r_loc * n_cols + n_abs) * i32(2)
                                )
            else:
                # Split-K > 1: store FP32 partial [sk, M, N]
                split_base = (
                    i64(split_id) * i64(m_rows) * i64(n_cols) + i64(row0) * i64(n_cols)
                ) * i64(4)
                part_buf = f.make_rsrc(p_y + split_base, tile_m_live * n_cols * i32(4))
                for mi in range_constexpr(wm):
                    m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(16))
                    for ni in range_constexpr(wn):
                        n_abs = col0 + (wave_n * i32(wn) + i32(ni)) * i32(16) + lane_col
                        av = Vec(c_acc[mi * wn + ni])
                        for j in range_constexpr(4):
                            r_loc = m_base + lane_half * i32(4) + i32(j)
                            if (r_loc < tile_m_live) & (n_abs < n_cols):
                                f.buf_store_f32(
                                    f32(av[j]),
                                    part_buf,
                                    (r_loc * n_cols + n_abs) * i32(4),
                                )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_y=p_y,
        ).launch(grid=(grid_x, c.sk, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@functools.cache
def build_reduce_scale_bf16(sk: int, *, preload: bool = False):
    """0-LDS, 0-barrier native FlyDSL FP32 split-K reduce + `xs[row]` scale -> BF16."""
    assert sk in (2, 3, 4, 6)
    f = _fly()
    fx, Vec = f.fx, f.Vec
    range_constexpr = f.range_constexpr

    threads = 256
    name = f"glimmer_mi355x_int4_highm_i8_reduce_sk{sk}"

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first("p_part", "p_xs", "p_y", "m_rows", "n_cols", force=preload)
    def kernel(
        p_part: fx.Int64,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        row = f.uniform_i32(fx.block_idx.y)
        col = (fx.block_idx.x * i32(threads) + tid) * i32(4)

        plane_bytes = i64(m_rows) * i64(n_cols) * i64(4)
        row_part_off = i64(row) * i64(n_cols) * i64(4)
        xs_buf = f.make_rsrc(p_xs, m_rows * i32(4))
        scale = f.buf_load_f32(xs_buf, row * i32(4), 0, 0)

        y_buf = f.make_rsrc(p_y + i64(row) * i64(n_cols) * i64(2), n_cols * i32(2))
        acc = [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
        for s in range_constexpr(sk):
            pb = f.make_rsrc(
                p_part + i64(s) * plane_bytes + row_part_off, n_cols * i32(4)
            )
            v = Vec(f.buf_load_v4i32(pb, col * i32(4), 0, 0))
            for j in range_constexpr(4):
                fv = i32(v[j]).bitcast(f32)
                acc[j] = fv if s == 0 else acc[j] + fv

        if col < n_cols:
            w0 = f.pk_bf16(acc[0] * scale, acc[1] * scale)
            w1 = f.pk_bf16(acc[2] * scale, acc[3] * scale)
            f.buf_store_v2i32(Vec.from_elements([w0, w1], i32), y_buf, col * i32(2))

    @f.flyc.jit
    def launch(
        p_part: fx.Int64,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(p_part=p_part, p_xs=p_xs, p_y=p_y, m_rows=m_rows, n_cols=n_cols).launch(
            grid=(grid_x, m_rows, 1), block=(threads, 1, 1), stream=stream
        )

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Family 1B: Fused `gate_up + SiLU*up + Peaks` + 0-LDS `peak_quant_highm`
# ---------------------------------------------------------------------------


@functools.cache
def build_int4_highm_i8_fused_swiglu(
    c: Int4HighMSwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """Build 8-wave Ping-Pong fused `gate_up + SiLU*up + per-32-col peaks` kernel.

    * Shares `A` across paired `(gate, up)` N-tiles (`2x` fewer `A` reads).
    * Evaluates exact `silu_bf16_table(bf16(gate)) * bf16(up) -> bf16` in registers,
      stores `h [M, N_half]` (half the HBM traffic of `[M, 2*N_half]`) and exact
      per-32-col `peaks [M, N_half // 32]` via 0-LDS 16-lane DPP max.
    """
    assert c.mw * c.nw == 8
    assert c.bm % 64 == 0 and c.bn_half in (64, 128)
    assert c.bn_half // c.nw == 32  # guarantees peaks width == N_half // 32
    assert c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 3

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm, wn_h = c.wm, c.wn_half  # wn_h == 2 always (32 cols/wave)
    a_turns = c.bm // 64
    a_m16_cnt = c.bm // 16
    b_n16_half = c.bn_half // 16
    b_n32_half = c.bn_half // 32
    # WG0 (waves 0..3) loads all B_gate tiles; WG1 (waves 4..7) loads all B_up tiles.
    # For bn_half=64:  4 x (32x64) per half -> 1 v4i32 per wave!
    # For bn_half=128: 8 x (32x64) per half -> 2 v4i32 per wave!
    b_loads = (b_n32_half * 2) // 4  # 1 or 2

    a_stage_bytes = c.bm * _BLOCK_K
    b_half_stage_bytes = c.bn_half * _BLOCK_K
    stage_bytes = a_stage_bytes + 2 * b_half_stage_bytes
    smem_bytes = 2 * stage_bytes

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    mut_tag = ""
    if inject_race:
        mut_tag += "_race"
    if drop_silu:
        mut_tag += "_dropsilu"
    name = f"glimmer_mi355x_int4_highm_i8_swiglu_{c.tag}{mut_tag}"

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_half",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_group = f.uniform_i32(wave.shrui(i32(2)))  # 0=gate loader, 1=up loader
        wave_in_grp = f.uniform_i32(wave & i32(3))
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))

        lane_col = lane & i32(15)
        lane_half = lane.shrui(i32(4))
        lane_r32 = lane & i32(31)
        lane_k16_bit = lane.shrui(i32(5))
        lane_half16 = (lane.shrui(i32(4))) & i32(1)
        lane_x16 = lane * i32(16)

        wg = f.uniform_i32(fx.block_idx.x)
        if const_expr(c.swizzle):
            slot = f.uniform_i32(wg // i32(_XCDS))
            m_block = f.uniform_i32(slot % m_blocks)
            n_block = f.uniform_i32(
                (slot // m_blocks) * i32(_XCDS) + (wg & i32(_XCDS - 1))
            )
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        if n_block < n_blocks:
            row0 = f.uniform_i32(m_block * i32(c.bm))
            col0 = f.uniform_i32(n_block * i32(c.bn_half))
            rem_m = f.uniform_i32(m_rows - row0)
            tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
            half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
            b_n32_base = f.uniform_i32(n_block * i32(b_n32_half))

            a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total * 4),
                tile_m_live * i32(groups_total * 4),
            )
            # Cooperative B loader resource: WG0 -> gate, WG1 -> up (1 descriptor/wave!)
            b_half_n32 = f.uniform_i32(b_n32_base + wave_group * half_n32_total)
            b_buf = f.make_rsrc(
                p_qw + i64(b_half_n32) * i64(16 * c.k),
                i32(b_n32_half * 16 * c.k),
            )
            ws_g_buf = f.make_rsrc(
                p_ws + i64(b_n32_base) * i64(groups_total * 128),
                i32(b_n32_half * groups_total * 128),
            )
            ws_u_buf = f.make_rsrc(
                p_ws + i64(b_n32_base + half_n32_total) * i64(groups_total * 128),
                i32(b_n32_half * groups_total * 128),
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            oob = i32(_OOB_SENTINEL)

            # --- A load & 0-bank LDS write offsets (single base VGPR + imm offset) ---
            a32_w = f.uniform_i32(wave.shrui(i32(2)))
            k32_w = f.uniform_i32(wave & i32(3))
            a_ksub_w = f.uniform_i32(k32_w.shrui(i32(1)))
            a_k16_base_w = f.uniform_i32((k32_w & i32(1)) * i32(2))
            a_k16_in_panel = a_ksub_w * i32(4) + a_k16_base_w + lane_k16_bit
            a_k16_in_sub = a_k16_base_w + lane_k16_bit

            a_ld_voffs = []
            a_tile_counts = []
            for t in range_constexpr(a_turns):
                s32 = f.uniform_i32(i32(t * 2) + a32_w)
                sub_rem = f.uniform_i32(rem_m - s32 * i32(32))
                sub_valid = sub_rem > i32(0)
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (lane_r32 < cnt).select(lane_r32, cnt - i32(1))
                voff = s32 * i32(32 * c.k) + (a_k16_in_panel * cnt + own) * i32(16)
                a_ld_voffs.append(sub_valid.select(voff, oob))
                a_tile_counts.append(cnt)

            a_wr_base = (
                a_ksub_w * i32(a_m16_cnt) + a32_w * i32(2) + lane_half16
            ) * i32(1024) + (a_k16_in_sub * i32(16) + lane_col) * i32(16)

            # --- B cooperative load & 0-bank LDS write offsets ---
            b_u0_lane_off = lane_half16 * i32(1024) + (
                lane_k16_bit * i32(16) + lane_col
            ) * i32(16)
            b_half_lds_off = f.uniform_i32(
                i32(a_stage_bytes) + wave_group * i32(b_half_stage_bytes)
            )
            b_ld_base_soffs = []
            b_wr_offs_u0 = []
            for bl in range_constexpr(b_loads):
                t_idx = f.uniform_i32(wave_in_grp + i32(bl * 4))
                b_n32_w = f.uniform_i32(t_idx.shrui(i32(1)))
                b_ks_w = f.uniform_i32(t_idx & i32(1))
                b_ld_base_soffs.append(
                    f.uniform_i32(b_n32_w * i32(16 * c.k) + b_ks_w * i32(1024))
                )
                b_wr_offs_u0.append(
                    b_half_lds_off
                    + (b_ks_w * i32(b_n16_half) + b_n32_w * i32(2)) * i32(1024)
                    + b_u0_lane_off
                )

            # --- Single base VGPR each for A, B_gate, B_up LDS reads ---
            a_rd_base = f.uniform_i32(wave_m * i32(wm * 1024)) + lane_x16
            bg_rd_base = (
                f.uniform_i32(i32(a_stage_bytes) + wave_n * i32(wn_h * 1024)) + lane_x16
            )

            # --- `sx` and `ws` (gate + up) offsets ---
            sx_voffs = []
            sx_counts = []
            for mi in range_constexpr(wm):
                m16 = f.uniform_i32(wave_m * i32(wm) + i32(mi))
                s32 = f.uniform_i32(m16.shrui(i32(1)))
                h16 = f.uniform_i32(m16 & i32(1))
                sub_rem = f.uniform_i32(rem_m - s32 * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                intra = h16 * i32(16) + lane_half * i32(4)
                valid = (sub_rem > i32(0)) & (intra < cnt)
                voff = (s32 * i32(32 * groups_total) + intra) * i32(4)
                sx_voffs.append(valid.select(voff, oob))
                sx_counts.append(cnt)

            ws_voffs = []
            for ni in range_constexpr(wn_h):
                n16 = f.uniform_i32(wave_n * i32(wn_h) + i32(ni))
                b32 = f.uniform_i32(n16.shrui(i32(1)))
                bh16 = f.uniform_i32(n16 & i32(1))
                ws_voffs.append(
                    b32 * i32(groups_total * 128) + (bh16 * i32(16) + lane_col) * i32(4)
                )

            def load_ab(panel):
                va = []
                for t in range_constexpr(a_turns):
                    a_soff = f.uniform_i32(panel * a_tile_counts[t] * i32(128))
                    va.append(f.buf_load_v4i32(a_buf, a_ld_voffs[t], a_soff, 0))
                vb = []
                p_off = f.uniform_i32(panel * i32(2048))
                for bl in range_constexpr(b_loads):
                    b_soff = f.uniform_i32(b_ld_base_soffs[bl] + p_off)
                    vb.append(f.buf_load_v4i32(b_buf, lane_x16, b_soff, c.weight_cache))
                return va, vb

            def load_meta(g_abs):
                sx_l = [
                    f.buf_load_v4i32(
                        sx_buf,
                        sx_voffs[mi],
                        f.uniform_i32(g_abs * sx_counts[mi] * i32(4)),
                        0,
                    )
                    for mi in range_constexpr(wm)
                ]
                w_soff = f.uniform_i32(g_abs * i32(128))
                wsg = [
                    f.buf_load_i32(ws_g_buf, ws_voffs[ni], w_soff, 0)
                    for ni in range_constexpr(wn_h)
                ]
                wsu = [
                    f.buf_load_i32(ws_u_buf, ws_voffs[ni], w_soff, 0)
                    for ni in range_constexpr(wn_h)
                ]
                return sx_l, wsg, wsu

            def store_ab_lds(stage_idx: int, va, vb):
                s_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
                for t in range_constexpr(a_turns):
                    f.lds_store_v4i32(va[t], s_base + a_wr_base, i32(t * 4 * 1024))
                for bl in range_constexpr(b_loads):
                    v4 = Vec(vb[bl])
                    u0 = f.unpack_u4_pair(v4[0], v4[1])
                    u1 = f.unpack_u4_pair(v4[2], v4[3])
                    f.lds_store_v4i32(u0, s_base, b_wr_offs_u0[bl])
                    f.lds_store_v4i32(u1, s_base + b_wr_offs_u0[bl], i32(512))

            def read_ab_lds(stage_idx: int):
                s_base = f.uniform_i32(smem + i32(stage_idx * stage_bytes))
                a_p = s_base + a_rd_base
                bg_p = s_base + bg_rd_base
                bu_p = bg_p + i32(b_half_stage_bytes)
                ra = [
                    [
                        f.lds_load_v4i32(a_p, i32((ks * a_m16_cnt + mi) * 1024))
                        for mi in range_constexpr(wm)
                    ]
                    for ks in range_constexpr(2)
                ]
                rbg = [
                    [
                        f.lds_load_v4i32(bg_p, i32((ks * b_n16_half + ni) * 1024))
                        for ni in range_constexpr(wn_h)
                    ]
                    for ks in range_constexpr(2)
                ]
                rbu = [
                    [
                        f.lds_load_v4i32(bu_p, i32((ks * b_n16_half + ni) * 1024))
                        for ni in range_constexpr(wn_h)
                    ]
                    for ks in range_constexpr(2)
                ]
                return ra, rbg, rbu

            n_acc = wm * wn_h
            bias_v4 = fx.as_ir_value(Vec.filled(4, 0x4B400000, i32))
            unbias2 = Vec.filled(2, -12582912.0, f32)
            zero_v4f = fx.as_ir_value(Vec.filled(4, 0.0, f32))
            m_step = 2 if wm >= 4 else wm

            def panel_half_mfma_dequant(
                ra, rb, sx_list, ws_list, acc, add_offset: bool
            ):
                out_acc = list(acc)
                ws_pairs = []
                for ni in range_constexpr(wn_h):
                    w_sc, w_of = f.unpack_f16_pair(ws_list[ni])
                    ws_pairs.append((f.pair_f32(w_sc, w_sc), f.pair_f32(w_of, w_of)))
                for m0 in range_constexpr(0, wm, m_step):
                    m1 = min(m0 + m_step, wm)
                    dots = {}
                    for mi in range_constexpr(m0, m1):
                        for ni in range_constexpr(wn_h):
                            dots[(mi, ni)] = bias_v4
                    for ks in range_constexpr(2):
                        for mi in range_constexpr(m0, m1):
                            a_op = ra[ks][mi]
                            for ni in range_constexpr(wn_h):
                                dots[(mi, ni)] = f.mfma_i8(
                                    a_op, rb[ks][ni], dots[(mi, ni)]
                                )
                    for mi in range_constexpr(m0, m1):
                        if const_expr(add_offset):
                            sv = Vec(sx_list[mi])
                            sp0 = f.pair_f32(
                                i32(sv[0]).bitcast(f32), i32(sv[1]).bitcast(f32)
                            )
                            sp1 = f.pair_f32(
                                i32(sv[2]).bitcast(f32), i32(sv[3]).bitcast(f32)
                            )
                        for ni in range_constexpr(wn_h):
                            idx = mi * wn_h + ni
                            w_sc2, w_of2 = ws_pairs[ni]
                            dv = Vec(dots[(mi, ni)])
                            av = Vec(out_acc[idx])
                            p0 = (
                                Vec(
                                    f.pair_f32(
                                        i32(dv[0]).bitcast(f32),
                                        i32(dv[1]).bitcast(f32),
                                    )
                                )
                                + unbias2
                            )
                            p1 = (
                                Vec(
                                    f.pair_f32(
                                        i32(dv[2]).bitcast(f32),
                                        i32(dv[3]).bitcast(f32),
                                    )
                                )
                                + unbias2
                            )
                            if const_expr(add_offset):
                                t0 = f.fma2(w_of2, sp0, p0)
                                t1 = f.fma2(w_of2, sp1, p1)
                            else:
                                t0, t1 = p0, p1
                            n0_v = Vec(f.fma2(w_sc2, t0, f.pair_f32(av[0], av[1])))
                            n1_v = Vec(f.fma2(w_sc2, t1, f.pair_f32(av[2], av[3])))
                            out_acc[idx] = fx.as_ir_value(
                                Vec.from_elements(
                                    [
                                        f32(n0_v[0]),
                                        f32(n0_v[1]),
                                        f32(n1_v[0]),
                                        f32(n1_v[1]),
                                    ],
                                    f32,
                                )
                            )
                return out_acc

            def group_step(g_abs, has_next: bool, ag, au, va1, vb1):
                p_cur = f.uniform_i32(g_abs << i32(1))
                sx_c, wsg_c, wsu_c = load_meta(g_abs)
                if const_expr(has_next):
                    va_n0, vb_n0 = load_ab(f.uniform_i32(p_cur + i32(2)))
                else:
                    va_n0, vb_n0 = va1, vb1

                fx.rocdl.sched_barrier(0)
                store_ab_lds(1, va1, vb1)
                ra0, rbg0, rbu0 = read_ab_lds(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                ag = panel_half_mfma_dequant(ra0, rbg0, sx_c, wsg_c, ag, True)
                au = panel_half_mfma_dequant(ra0, rbu0, sx_c, wsu_c, au, True)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                if const_expr(has_next):
                    va_n1, vb_n1 = load_ab(f.uniform_i32(p_cur + i32(3)))
                else:
                    va_n1, vb_n1 = va1, vb1

                fx.rocdl.sched_barrier(0)
                if const_expr(has_next):
                    store_ab_lds(0, va_n0, vb_n0)
                ra1, rbg1, rbu1 = read_ab_lds(1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                ag = panel_half_mfma_dequant(ra1, rbg1, sx_c, wsg_c, ag, False)
                au = panel_half_mfma_dequant(ra1, rbu1, sx_c, wsu_c, au, False)
                fx.rocdl.s_setprio(0)
                fx.rocdl.sched_barrier(0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                return ag, au, va_n1, vb_n1

            # Prologue
            va0, vb0 = load_ab(i32(0))
            va1, vb1 = load_ab(i32(1))
            fx.rocdl.sched_barrier(0)
            store_ab_lds(0, va0, vb0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
                if wave_group == i32(1):
                    fx.rocdl.s_barrier()

            def _pack(ag_l, au_l, va_l, vb_l):
                return [fx.as_ir_value(v) for v in (*ag_l, *au_l, *va_l, *vb_l)]

            def _unpack(vals):
                off = 0
                ag_l = vals[off : off + n_acc]
                off += n_acc
                au_l = vals[off : off + n_acc]
                off += n_acc
                va_l = vals[off : off + a_turns]
                off += a_turns
                vb_l = vals[off : off + b_loads]
                return ag_l, au_l, va_l, vb_l

            idx_ty = f.IndexType.get()
            init_vals = _pack([zero_v4f] * n_acc, [zero_v4f] * n_acc, va1, vb1)
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.ConstantOp(idx_ty, groups_total - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                init_vals,
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(
                    arith.IndexCastOp(T.i32, loop.induction_variable).result
                )
                cag, cau, cva, cvb = _unpack(list(loop.inner_iter_args))
                cag, cau, cva, cvb = group_step(iv, True, cag, cau, cva, cvb)
                scf.YieldOp(_pack(cag, cau, cva, cvb))

            cag, cau, cva, cvb = _unpack(list(loop.results))
            cag, cau, _, _ = group_step(
                i32(groups_total - 1), False, cag, cau, cva, cvb
            )
            if const_expr(not inject_race):  # noqa: SIM102
                if wave_group == i32(0):
                    fx.rocdl.s_barrier()

            # --- Epilogue: BF16 SiLU*up + coalesced 32-bit h store + 0-LDS peak ---
            xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
            lut_buf = f.make_rsrc(p_lut, i32(2 * 65536))
            h_buf = f.make_rsrc(
                p_h + i64(row0) * i64(n_half) * i64(2),
                tile_m_live * n_half * i32(2),
            )
            n_peaks = f.uniform_i32(n_half.shrui(i32(5)))  # N_half // 32
            peak_col = f.uniform_i32(n_block * i32(c.nw) + wave_n)
            peaks_buf = f.make_rsrc(
                p_peaks + i64(row0) * i64(n_peaks) * i64(4),
                tile_m_live * n_peaks * i32(4),
            )
            is_even_col = (lane_col & i32(1)) == i32(0)

            for mi in range_constexpr(wm):
                m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(16))
                sc_v = Vec(
                    f.buf_load_v4i32(
                        xs_buf, (m_base + lane_half * i32(4)) * i32(4), 0, 0
                    )
                )
                row_scales = [i32(sc_v[j]).bitcast(f32) for j in range_constexpr(4)]
                row_peaks = [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
                for ni in range_constexpr(wn_h):
                    n_abs = col0 + (wave_n * i32(wn_h) + i32(ni)) * i32(16) + lane_col
                    gv = Vec(cag[mi * wn_h + ni])
                    uv = Vec(cau[mi * wn_h + ni])
                    for j in range_constexpr(4):
                        r_loc = m_base + lane_half * i32(4) + i32(j)
                        g_f32 = f32(gv[j]) * row_scales[j]
                        u_f32 = f32(uv[j]) * row_scales[j]
                        # Exact double-BF16 rounding: silu_bf16_table(bf16(g))*bf16(u)
                        gu_pk = f.pk_bf16(g_f32, u_f32)
                        g_code = gu_pk & i32(0xFFFF)
                        u_bf16_f32 = (gu_pk & i32(-65536)).bitcast(f32)
                        if const_expr(drop_silu):
                            silu_f32 = (g_code << i32(16)).bitcast(f32)
                        else:
                            lut_w = f.buf_load_i32(
                                lut_buf, (g_code & i32(-2)) * i32(2), 0, 0
                            )
                            silu_bits = ((g_code & i32(1)) == i32(0)).select(
                                lut_w << i32(16), lut_w & i32(-65536)
                            )
                            silu_f32 = silu_bits.bitcast(f32)
                        h_f32 = silu_f32 * u_bf16_f32
                        # Round h to BF16 and pack (even, odd) cols via 1-cycle DPP!
                        h_peer = f.dpp_f32(h_f32, 0xB1)
                        h_word = f.pk_bf16(h_f32, h_peer)
                        h_self_f32 = (h_word << i32(16)).bitcast(f32)
                        row_peaks[j] = f.maxnum_f32(
                            row_peaks[j], f.fabs_f32(h_self_f32)
                        )
                        if is_even_col & (r_loc < tile_m_live) & (n_abs < n_half):
                            f.buf_store_i32(
                                h_word, h_buf, (r_loc * n_half + n_abs) * i32(2)
                            )
                # Reduce row_peaks across 16 lanes (0 LDS/bpermute) & store 1 f32/row
                for j in range_constexpr(4):
                    r_loc = m_base + lane_half * i32(4) + i32(j)
                    pk = f.reduce16_max_dpp(row_peaks[j])
                    if (lane_col == i32(0)) & (r_loc < tile_m_live):
                        f.buf_store_f32(
                            pk, peaks_buf, (r_loc * n_peaks + peak_col) * i32(4)
                        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_half=n_half,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_lut=p_lut,
            p_h=p_h,
            p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@functools.cache
def build_peak_quant_highm(k: int, peak_tiles: int, *, preload: bool = False):
    """0-LDS, 0-barrier, 0-`ds_bpermute` Wave64 INT8 quantizer from `h` + `peaks`.

    Each 64-lane wavefront handles 512 columns (`2` groups of 256: lanes 0..31 = g0,
    lanes 32..63 = g1), reducing `peaks` via 64-lane DPP + permlane16 + permlane32 and
    group sums via 32-lane DPP + permlane16. Emits exact tiled `(qx, xs, sx)` matching
    `int4_gfx950.act_quant` bit-for-bit!
    """
    assert k % GROUP == 0
    f = _fly()
    fx, Vec = f.fx, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    groups = k // GROUP
    n_qblocks = -(-k // 512)
    vec4_peaks = peak_tiles % 4 == 0
    peak_iters = -(-(peak_tiles // 4) // 64) if vec4_peaks else -(-peak_tiles // 64)
    name = f"glimmer_mi355x_int4_highm_i8_peak_quant_k{k}_t{peak_tiles}"

    @f.flyc.kernel(name=name, known_block_size=[64, 1, 1])
    @kernargs_first("p_h", "p_peaks", "p_qx", "p_xs", "p_sx", "m_rows", force=preload)
    def kernel(
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        lane = fx.thread_idx.x
        row = f.uniform_i32(fx.block_idx.x)
        block = f.uniform_i32(fx.block_idx.y)
        is_upper16 = (lane & i32(16)) != i32(0)
        is_upper32 = lane >= i32(32)

        peaks_row = f.make_rsrc(
            p_peaks + i64(row) * i64(peak_tiles * 4), i32(peak_tiles * 4)
        )
        h_row = f.make_rsrc(p_h + i64(row) * i64(2 * k), i32(2 * k))

        tile = f.uniform_i32(row.shrui(i32(5)))
        left = f.uniform_i32(m_rows - tile * i32(32))
        rows = f.uniform_i32((left < i32(32)).select(left, i32(32)))
        r = f.uniform_i32(row & i32(31))

        qx_tile = f.make_rsrc(p_qx + i64(tile) * i64(32 * k), rows * i32(k))
        sx_tile = f.make_rsrc(
            p_sx + i64(tile) * i64(32 * groups * 4), rows * i32(groups * 4)
        )
        xs_buf = f.make_rsrc(p_xs, m_rows * i32(4))

        peak = f32(0.0)
        if const_expr(vec4_peaks):
            for it in range_constexpr(peak_iters):
                v = Vec(
                    f.buf_load_v4i32(peaks_row, (i32(it * 64) + lane) * i32(16), 0, 0)
                )
                for j in range_constexpr(4):
                    peak = f.maxnum_f32(peak, i32(v[j]).bitcast(f32))
        else:
            for it in range_constexpr(peak_iters):
                w = f.buf_load_f32(peaks_row, (i32(it * 64) + lane) * i32(4), 0, 0)
                peak = f.maxnum_f32(peak, w)

        peak = f.reduce64_max_dpp(peak, is_upper16, is_upper32)
        scale = f.maxnum_f32(peak / f32(127.0), f32(2.0**-24))
        scale = f32(fx.Float16(scale))
        inv = f32(1.0) / scale

        col = block * i32(512) + lane * i32(8)
        h_words = Vec(f.buf_load_v4i32(h_row, col * i32(2), 0, 0))
        vals = []
        for j in range_constexpr(4):
            w = i32(h_words[j])
            vals.append((w << i32(16)).bitcast(f32))
            vals.append((w & i32(-65536)).bitcast(f32))

        words = []
        total = i32(0)
        for d in range_constexpr(2):
            word = i32(0)
            for j in range_constexpr(4):
                v = vals[4 * d + j]
                # Exact IEEE-754 correctly rounded `v / scale` via 1-step FMA refinement
                q = v * inv
                q = f.fma_f32(f.fma_f32(-q, scale, v), inv, q)
                q = f.roundeven_f32(q)
                q = f.minnum_f32(q, f32(127.0))
                qi = i32(f.maxnum_f32(q, f32(-127.0)))
                total = total + qi
                byte = qi if j == 3 else (qi & i32(255))
                word = word | (byte << i32(8 * j))
            words.append(word)

        if col < i32(k):
            unit = col.shrui(i32(4))
            sub = (lane & i32(1)) * i32(8)
            at = (unit * rows + r) * i32(16) + sub
            f.buf_store_v2i32(Vec.from_elements(words, i32), qx_tile, at)

        total = f.reduce32_sum_i32_dpp(total, is_upper16)
        group = block * i32(2) + lane.shrui(i32(5))
        if ((lane & i32(31)) == i32(0)) & (group < i32(groups)):
            f.buf_store_f32(f32(total), sx_tile, (group * rows + r) * i32(4))
        if (block == i32(0)) & (lane == i32(0)):
            f.buf_store_f32(scale, xs_buf, row * i32(4))

    @f.flyc.jit
    def launch(
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_h=p_h,
            p_peaks=p_peaks,
            p_qx=p_qx,
            p_xs=p_xs,
            p_sx=p_sx,
            m_rows=m_rows,
        ).launch(grid=(m_rows, n_qblocks, 1), block=(64, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Public Runtime Entrypoints & Warmup
# ---------------------------------------------------------------------------


def int4_highm_i8_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    y: torch.Tensor | None = None,
    *,
    tile_name: str | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    wrong_offset: bool = False,
) -> torch.Tensor:
    """Run Family 1A 8-wave Ping-Pong W4A8/I8 GEMM on `(qx, xs, sx)` + `(qw, ws)`."""
    m, k = qx.shape
    n = ws.shape[0]
    if y is None:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    tname = tile_name or select_gemm_tile(m, n, k)
    if tname is None:
        raise ValueError(f"No Int4HighM I8 GEMM tile for M={m}, N={n}, K={k}")
    bm, bn, mw, nw, sk, swizzle, wc = STANDALONE_TILES[tname]
    cfg = Int4HighMGemmConfig(
        k=k, bm=bm, bn=bn, mw=mw, nw=nw, sk=sk, swizzle=swizzle, weight_cache=wc
    )
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = n // bn
    grid_x = (-(-n_blocks // _XCDS) * _XCDS if swizzle else n_blocks) * m_blocks

    launcher = build_int4_highm_i8_gemm(
        cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
    )
    if sk == 1:
        _run(
            launcher,
            qx.data_ptr(),
            qw.data_ptr(),
            sx.data_ptr(),
            ws.data_ptr(),
            m,
            n,
            m_blocks,
            n_blocks,
            xs.data_ptr(),
            y.data_ptr(),
            grid_x,
            device=qx.device,
        )
    else:
        part = qx.new_empty((sk, m, n), dtype=torch.float32)
        _run(
            launcher,
            qx.data_ptr(),
            qw.data_ptr(),
            sx.data_ptr(),
            ws.data_ptr(),
            m,
            n,
            m_blocks,
            n_blocks,
            xs.data_ptr(),
            part.data_ptr(),
            grid_x,
            device=qx.device,
        )
        red_launcher = build_reduce_scale_bf16(sk, preload=use_pre)
        grid_r = -(-(n // 4) // 256)
        _run(
            red_launcher,
            part.data_ptr(),
            xs.data_ptr(),
            y.data_ptr(),
            m,
            n,
            grid_r,
            device=qx.device,
        )
    return y


def int4_highm_i8_fused_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    *,
    tile_name: str | None = None,
    preload: bool | None = None,
    inject_race: bool = False,
    drop_silu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Family 1B fused `gate_up + SiLU*up + INT8 Quant` -> `(qx, xs, sx)`."""
    from vllm.models.muse_glimmer.amd.int4_quant_fusion import silu_bf16_table

    m, k = qx.shape
    n = ws.shape[0]
    n_half = n // 2
    if m == 0:
        return (
            qx.new_empty((0, n_half), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, n_half // GROUP), dtype=torch.int32),
        )
    tname = tile_name or select_fused_swiglu_tile(m, n_half, k)
    if tname is None:
        raise ValueError(f"No Int4HighM I8 fused SwiGLU tile for M={m}, N={n}, K={k}")
    bm, bn_h, mw, nw, swizzle, wc = FUSED_SWIGLU_TILES[tname]
    cfg = Int4HighMSwigluConfig(
        k=k, bm=bm, bn_half=bn_h, mw=mw, nw=nw, swizzle=swizzle, weight_cache=wc
    )
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = n_half // bn_h
    grid_x = (-(-n_blocks // _XCDS) * _XCDS if swizzle else n_blocks) * m_blocks

    n_peaks = n_half // 32
    h = qx.new_empty((m, n_half), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, n_peaks), dtype=torch.float32)
    lut = silu_bf16_table(qx.device)

    sw_launcher = build_int4_highm_i8_fused_swiglu(
        cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
    )
    _run(
        sw_launcher,
        qx.data_ptr(),
        qw.data_ptr(),
        sx.data_ptr(),
        ws.data_ptr(),
        m,
        n_half,
        m_blocks,
        n_blocks,
        xs.data_ptr(),
        lut.data_ptr(),
        h.data_ptr(),
        peaks.data_ptr(),
        grid_x,
        device=qx.device,
    )

    out_qx = qx.new_empty((m, n_half), dtype=torch.int8)
    out_xs = qx.new_empty((m,), dtype=torch.float32)
    out_sx = qx.new_empty((m, n_half // GROUP), dtype=torch.int32)
    pq_launcher = build_peak_quant_highm(n_half, n_peaks, preload=use_pre)
    _run(
        pq_launcher,
        h.data_ptr(),
        peaks.data_ptr(),
        out_qx.data_ptr(),
        out_xs.data_ptr(),
        out_sx.data_ptr(),
        m,
        device=qx.device,
    )
    return out_qx, out_xs, out_sx


def warm_up_int4_highm_i8(
    device: torch.device,
    shapes: tuple[tuple[int, int], ...] = (
        (8704, 6656),
        (6656, 4096),
        (39936, 6656),
        (6656, 19968),
        (202048, 6656),
    ),
    m_buckets: tuple[int, ...] = (
        128,
        192,
        224,
        256,
        320,
        384,
        512,
        1024,
        2048,
        4096,
        8192,
    ),
) -> int:
    """Precompile reachable High-M INT4/I8 GEMM + fused SwiGLU kernels (0 late JIT)."""
    use_pre = preload_enabled()
    compiled_gemm: set[tuple[str, int]] = set()
    compiled_sw: set[tuple[str, int]] = set()
    compiled_red: set[int] = set()
    compiled_pq: set[int] = set()

    for n, k in shapes:
        if not supports_int4_highm_i8(n, k):
            continue
        for m in m_buckets:
            tname = select_gemm_tile(m, n, k)
            if tname is not None and (tname, k) not in compiled_gemm:
                bm, bn, mw, nw, sk, swizzle, wc = STANDALONE_TILES[tname]
                qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                xs = torch.ones((64,), dtype=torch.float32, device=device)
                sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                qw = torch.zeros((bn, k // 2), dtype=torch.uint8, device=device)
                ws = torch.zeros(
                    (bn, k // GROUP, 2), dtype=torch.float16, device=device
                )
                int4_highm_i8_w4a8(qx, xs, sx, qw, ws, tile_name=tname, preload=use_pre)
                compiled_gemm.add((tname, k))
                if sk > 1:
                    compiled_red.add(sk)
            if (n, k) in ((39936, 6656), (19968, 6656)):
                half_n = n // 2
                stname = select_fused_swiglu_tile(m, half_n, k)
                if stname is not None and (stname, k) not in compiled_sw:
                    bm, bn_h, mw, nw, swizzle, wc = FUSED_SWIGLU_TILES[stname]
                    dummy_h = max(bn_h, GROUP)
                    qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                    xs = torch.ones((64,), dtype=torch.float32, device=device)
                    sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                    qw = torch.zeros(
                        (2 * dummy_h, k // 2), dtype=torch.uint8, device=device
                    )
                    ws = torch.zeros(
                        (2 * dummy_h, k // GROUP, 2), dtype=torch.float16, device=device
                    )
                    int4_highm_i8_fused_swiglu_quant(
                        qx, xs, sx, qw, ws, tile_name=stname, preload=use_pre
                    )
                    compiled_sw.add((stname, k))
                if half_n not in compiled_pq and half_n % GROUP == 0:
                    peak_tiles = half_n // 32
                    h_buf = torch.zeros(
                        (4, half_n), dtype=torch.bfloat16, device=device
                    )
                    p_buf = torch.zeros(
                        (4, peak_tiles), dtype=torch.float32, device=device
                    )
                    o_qx = torch.empty((4, half_n), dtype=torch.int8, device=device)
                    o_xs = torch.empty((4,), dtype=torch.float32, device=device)
                    o_sx = torch.empty(
                        (4, half_n // GROUP), dtype=torch.int32, device=device
                    )
                    _run(
                        build_peak_quant_highm(half_n, peak_tiles, preload=use_pre),
                        h_buf.data_ptr(),
                        p_buf.data_ptr(),
                        o_qx.data_ptr(),
                        o_xs.data_ptr(),
                        o_sx.data_ptr(),
                        4,
                        device=device,
                    )
                    compiled_pq.add(half_n)
    return len(compiled_gemm) + len(compiled_sw) + len(compiled_red) + len(compiled_pq)
