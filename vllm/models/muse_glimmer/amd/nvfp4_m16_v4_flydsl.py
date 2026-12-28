# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) Ultra-BW 1-Pass NVFP4 W4A16
GEMM v4 for `1 <= M <= 32` (`dma == 0`, `sk == 1`, zero `_reduce` launches!).

Targets EVERY Muse Glimmer 1.5 30B (+ DFlash2) decode NVFP4 projection at
`c1` (`M = 1..16`) and `c4` (`M = 17..32`) with **zero weight repacking** and
**zero G2S DMA (`dma == 0` everywhere)**:

  - Eliminates ALL split-K `_reduce` launches (`reduce_sk5` on `QKV`: `52x`,
    `0.234 ms/step`; `reduce_sk7` on `draft_down`; `reduce_sk13` on `draft_fc`)
    by adding 1-pass `16x16` (`544` WGs on `QKV`, `416` WGs on `O/down/fc`,
    `384` WGs on `draft_qkv` — `0` K-loop `s_barrier`s!) and `16x32` (`272` WGs
    on `QKV`, `208` WGs on `O`, cooperative in-WG `kw`-wave reduction).
  - Unlocks `5.8+ TB/s` on `lm_head` (`202048x6656`, `16x32` / `16x64` /
    `16x128`) and `draft_gate_up` (`39936x6656`) via pure coalesced VGPR
    `buffer_load_dwordx4` (`dma == 0`), **true multi-block deep HBM3e lookahead
    (`la in {1, 2, 3, 4}`)**, `c0/c2` streaming cache hints, 64-bank XOR
    `ds_write_b128` / `ds_read_b128` (`0` bank conflicts), 8-XCD bijective WG
    swizzling, runtime `k_cols`, `kloop_vm0 == 0`, `KARG_PRELOAD == 14`, and
    mandatory `_run_compiled` dispatch (`retraces == 0`).
  - Supports per-shape / per-M-bucket silicon sweep pinning via
    `VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC` (e.g.
    `8704x6656@16=16x16_1x1x8_la2_c2;202048x6656@16=16x64_1x4x1_la3_c2`).
"""

from dataclasses import dataclass
from functools import cache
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
from vllm.platforms import current_platform

_BLOCK_K = 256  # 16 NVFP4 block-16 scale groups = 128 B packed weights/row
_XCDS = 8
# CDNA (gfx9xx) AMD buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
_OOB_SENTINEL = 0x7F000000

# All 7 distinct decode NVFP4 shapes + vision shape in Muse Glimmer 1.5 30B (+ DFlash2).
GLIMMER_NVFP4_SHAPES: tuple[tuple[int, int], ...] = (
    (8704, 6656),  # 52x target qkv_proj
    (6656, 4096),  # 52x target o_proj + 5x drafter o_proj
    (6144, 6656),  # 5x drafter qkv_proj
    (39936, 6656),  # 5x drafter gate_up_proj
    (6656, 19968),  # 5x drafter down_proj
    (6656, 33280),  # 1x drafter fc
    (202048, 6656),  # 1x target lm_head
    (8960, 1536),  # vision encoder
)

V4_WARMUP_ROWS: tuple[int, ...] = (1, 15, 16, 24, 28, 32)
V4_GATED_WARMUP_ROWS: tuple[int, ...] = (1, 4, 16, 24, 28, 32)


@dataclass(frozen=True)
class NvFp4M16V4Config:
    """One compiled 1-pass (`sk=1`, `dma=0`) FlyDSL gfx950 NVFP4 v4 kernel.

    Independent of runtime `(M, N, K)` — one compiled `.hsaco` serves any
    Glimmer projection with `K % 256 == 0` and `K // 256 >= kw`.
    """

    bm: int  # M tile rows per WG (16 or 32)
    bn: int  # N tile cols per WG (16, 32, 64, 128)
    mw: int  # waves along M per K-group (1 or 2)
    nw: int  # waves along N per K-group (1, 2, or 4)
    kw: int = 1  # in-WG K-split groups (1, 2, 4, 8; sk is always 1 -> 0 reduce!)
    la: int = 2  # HBM3e lookahead depth (1 = staggered half-A; 2/3/4 = deep ring)
    weight_cache: int = 2  # 2 = `nt` non-temporal streaming on W; 0 = L2 cached

    def __post_init__(self) -> None:
        gw = self.mw * self.nw
        assert self.bm in (16, 32)
        assert self.bn in (16, 32, 64, 128)
        assert self.bm % (self.mw * 16) == 0
        assert self.bn % (self.nw * 16) == 0
        assert (self.bm * 256) % (gw * 1024) == 0, (
            f"A half bytes {self.bm * 256} not div by gw*1024 ({gw * 1024})"
        )
        assert (self.bn * 128) % (gw * 1024) == 0, (
            f"W bytes {self.bn * 128} not div by gw*1024 ({gw * 1024})"
        )
        assert 1 <= self.kw <= 8 and gw * self.kw <= 8
        assert self.la in (1, 2, 3, 4)
        assert self.weight_cache in (0, 2)

    @property
    def group_waves(self) -> int:
        return self.mw * self.nw

    @property
    def waves(self) -> int:
        return self.mw * self.nw * self.kw

    @property
    def threads(self) -> int:
        return self.waves * 64

    @property
    def wm(self) -> int:
        return self.bm // (self.mw * 16)

    @property
    def wn(self) -> int:
        return self.bn // (self.nw * 16)

    @property
    def a_half_loads(self) -> int:
        return (self.bm * 256) // (self.group_waves * 1024)

    @property
    def w_loads(self) -> int:
        return (self.bn * 128) // (self.group_waves * 1024)

    @property
    def tag(self) -> str:
        return (
            f"{self.bm}x{self.bn}_{self.mw}x{self.nw}x{self.kw}"
            f"_la{self.la}_c{self.weight_cache}"
        )


# ---------------------------------------------------------------------------
# Named 1-pass (sk=1, dma=0) production & silicon-sweep configurations
# ---------------------------------------------------------------------------

# 16x16 family (544 WGs on QKV, 416 WGs on O/draft_down/draft_fc, 384 on draft_qkv):
# gw=1 -> ZERO K-loop s_barrier()s, ZERO _reduce launches!
CFG_16X16_1X1X4_LA1_C2 = NvFp4M16V4Config(16, 16, 1, 1, kw=4, la=1, weight_cache=2)
CFG_16X16_1X1X4_LA2_C2 = NvFp4M16V4Config(16, 16, 1, 1, kw=4, la=2, weight_cache=2)
CFG_16X16_1X1X4_LA2_C0 = NvFp4M16V4Config(16, 16, 1, 1, kw=4, la=2, weight_cache=0)
CFG_16X16_1X1X8_LA1_C2 = NvFp4M16V4Config(16, 16, 1, 1, kw=8, la=1, weight_cache=2)
CFG_16X16_1X1X8_LA2_C2 = NvFp4M16V4Config(16, 16, 1, 1, kw=8, la=2, weight_cache=2)
CFG_16X16_1X1X8_LA2_C0 = NvFp4M16V4Config(16, 16, 1, 1, kw=8, la=2, weight_cache=0)
CFG_16X16_1X1X2_LA2_C2 = NvFp4M16V4Config(16, 16, 1, 1, kw=2, la=2, weight_cache=2)

# 16x32 family (272 WGs on QKV, 208 WGs on O, 1248 on draft_gu, 6314 on lm_head):
CFG_16X32_1X2X4_LA1_C2 = NvFp4M16V4Config(16, 32, 1, 2, kw=4, la=1, weight_cache=2)
CFG_16X32_1X2X4_LA2_C2 = NvFp4M16V4Config(16, 32, 1, 2, kw=4, la=2, weight_cache=2)
CFG_16X32_1X2X4_LA2_C0 = NvFp4M16V4Config(16, 32, 1, 2, kw=4, la=2, weight_cache=0)
CFG_16X32_1X2X4_LA3_C2 = NvFp4M16V4Config(16, 32, 1, 2, kw=4, la=3, weight_cache=2)
CFG_16X32_1X2X2_LA2_C2 = NvFp4M16V4Config(16, 32, 1, 2, kw=2, la=2, weight_cache=2)
CFG_16X32_1X2X2_LA3_C2 = NvFp4M16V4Config(16, 32, 1, 2, kw=2, la=3, weight_cache=2)
CFG_16X32_1X2X2_LA4_C2 = NvFp4M16V4Config(16, 32, 1, 2, kw=2, la=4, weight_cache=2)
CFG_16X32_1X2X2_LA3_C0 = NvFp4M16V4Config(16, 32, 1, 2, kw=2, la=3, weight_cache=0)
CFG_16X32_1X1X4_LA1_C2 = NvFp4M16V4Config(16, 32, 1, 1, kw=4, la=1, weight_cache=2)
CFG_16X32_1X1X8_LA1_C2 = NvFp4M16V4Config(16, 32, 1, 1, kw=8, la=1, weight_cache=2)

# 16x64 & 16x128 ultra-BW streaming families (lm_head 202048x6656 & draft_gu
# 39936x6656):
CFG_16X64_1X4X1_LA2_C2 = NvFp4M16V4Config(16, 64, 1, 4, kw=1, la=2, weight_cache=2)
CFG_16X64_1X4X1_LA3_C2 = NvFp4M16V4Config(16, 64, 1, 4, kw=1, la=3, weight_cache=2)
CFG_16X64_1X4X1_LA4_C2 = NvFp4M16V4Config(16, 64, 1, 4, kw=1, la=4, weight_cache=2)
CFG_16X64_1X4X1_LA2_C0 = NvFp4M16V4Config(16, 64, 1, 4, kw=1, la=2, weight_cache=0)
CFG_16X64_1X4X1_LA3_C0 = NvFp4M16V4Config(16, 64, 1, 4, kw=1, la=3, weight_cache=0)
CFG_16X64_1X4X1_LA4_C0 = NvFp4M16V4Config(16, 64, 1, 4, kw=1, la=4, weight_cache=0)
CFG_16X64_1X4X2_LA2_C2 = NvFp4M16V4Config(16, 64, 1, 4, kw=2, la=2, weight_cache=2)
CFG_16X64_1X4X2_LA3_C2 = NvFp4M16V4Config(16, 64, 1, 4, kw=2, la=3, weight_cache=2)
CFG_16X64_1X4X2_LA3_C0 = NvFp4M16V4Config(16, 64, 1, 4, kw=2, la=3, weight_cache=0)
CFG_16X128_1X4X1_LA2_C2 = NvFp4M16V4Config(16, 128, 1, 4, kw=1, la=2, weight_cache=2)
CFG_16X128_1X4X1_LA3_C2 = NvFp4M16V4Config(16, 128, 1, 4, kw=1, la=3, weight_cache=2)
CFG_16X128_1X4X1_LA2_C0 = NvFp4M16V4Config(16, 128, 1, 4, kw=1, la=2, weight_cache=0)
CFG_16X128_1X4X1_LA3_C0 = NvFp4M16V4Config(16, 128, 1, 4, kw=1, la=3, weight_cache=0)

# M=17..32 (bm=32, c4) configs preserving exact same kw -> diff_bytes==0 row invariance!
CFG_32X16_2X1X4_LA1_C2 = NvFp4M16V4Config(32, 16, 2, 1, kw=4, la=1, weight_cache=2)
CFG_32X16_2X1X4_LA2_C2 = NvFp4M16V4Config(32, 16, 2, 1, kw=4, la=2, weight_cache=2)
CFG_32X32_2X2X2_LA1_C2 = NvFp4M16V4Config(32, 32, 2, 2, kw=2, la=1, weight_cache=2)
CFG_32X32_2X2X2_LA2_C2 = NvFp4M16V4Config(32, 32, 2, 2, kw=2, la=2, weight_cache=2)
CFG_32X32_1X2X4_LA1_C2 = NvFp4M16V4Config(32, 32, 1, 2, kw=4, la=1, weight_cache=2)
CFG_32X64_2X2X2_LA1_C2 = NvFp4M16V4Config(32, 64, 2, 2, kw=2, la=1, weight_cache=2)
CFG_32X64_1X4X2_LA1_C2 = NvFp4M16V4Config(32, 64, 1, 4, kw=2, la=1, weight_cache=2)
CFG_32X64_1X4X1_LA2_C2 = NvFp4M16V4Config(32, 64, 1, 4, kw=1, la=2, weight_cache=2)
CFG_32X64_1X4X1_LA3_C2 = NvFp4M16V4Config(32, 64, 1, 4, kw=1, la=3, weight_cache=2)
CFG_32X64_2X2X1_LA2_C2 = NvFp4M16V4Config(32, 64, 2, 2, kw=1, la=2, weight_cache=2)
CFG_32X64_1X4X2_LA2_C2 = NvFp4M16V4Config(32, 64, 1, 4, kw=2, la=2, weight_cache=2)
CFG_32X128_1X4X1_LA2_C2 = NvFp4M16V4Config(32, 128, 1, 4, kw=1, la=2, weight_cache=2)
CFG_32X128_2X4X1_LA2_C2 = NvFp4M16V4Config(32, 128, 2, 4, kw=1, la=2, weight_cache=2)
CFG_32X128_2X4X1_LA3_C2 = NvFp4M16V4Config(32, 128, 2, 4, kw=1, la=3, weight_cache=2)

ALL_PROD_CONFIGS: tuple[NvFp4M16V4Config, ...] = (
    CFG_16X16_1X1X4_LA2_C2,
    CFG_16X16_1X1X8_LA1_C2,
    CFG_16X16_1X1X8_LA2_C2,
    CFG_16X16_1X1X2_LA2_C2,
    CFG_16X32_1X2X4_LA2_C2,
    CFG_16X64_1X4X1_LA3_C2,
    CFG_16X64_1X4X2_LA2_C2,
    CFG_32X16_2X1X4_LA1_C2,
    CFG_32X32_1X2X4_LA1_C2,
    CFG_32X64_1X4X1_LA2_C2,
    CFG_32X64_1X4X2_LA2_C2,
)

ALL_SWEEP_CONFIGS: tuple[NvFp4M16V4Config, ...] = (
    *ALL_PROD_CONFIGS,
    CFG_16X16_1X1X4_LA1_C2,
    CFG_16X16_1X1X4_LA2_C0,
    CFG_16X16_1X1X8_LA2_C0,
    CFG_16X32_1X2X4_LA1_C2,
    CFG_16X32_1X2X4_LA2_C0,
    CFG_16X32_1X2X4_LA3_C2,
    CFG_16X32_1X2X2_LA2_C2,
    CFG_16X32_1X2X2_LA3_C2,
    CFG_16X32_1X2X2_LA4_C2,
    CFG_16X32_1X2X2_LA3_C0,
    CFG_16X32_1X1X4_LA1_C2,
    CFG_16X32_1X1X8_LA1_C2,
    CFG_16X64_1X4X1_LA2_C2,
    CFG_16X64_1X4X1_LA4_C2,
    CFG_16X64_1X4X1_LA2_C0,
    CFG_16X64_1X4X1_LA3_C0,
    CFG_16X64_1X4X1_LA4_C0,
    CFG_16X64_1X4X2_LA3_C2,
    CFG_16X64_1X4X2_LA3_C0,
    CFG_16X128_1X4X1_LA2_C2,
    CFG_16X128_1X4X1_LA3_C2,
    CFG_16X128_1X4X1_LA2_C0,
    CFG_16X128_1X4X1_LA3_C0,
    CFG_32X16_2X1X4_LA2_C2,
    CFG_32X32_2X2X2_LA1_C2,
    CFG_32X32_2X2X2_LA2_C2,
    CFG_32X64_2X2X2_LA1_C2,
    CFG_32X64_1X4X2_LA1_C2,
    CFG_32X64_1X4X1_LA3_C2,
    CFG_32X64_2X2X1_LA2_C2,
    CFG_32X128_1X4X1_LA2_C2,
    CFG_32X128_2X4X1_LA2_C2,
    CFG_32X128_2X4X1_LA3_C2,
)


def m_bucket_for(m: int) -> int:
    if m <= 1:
        return 1
    if m <= 16:
        return 16
    return 32


def parse_v4_config_tag(tag: str) -> NvFp4M16V4Config | None:
    """Parse `{bm}x{bn}_{mw}x{nw}x{kw}_la{la}_c{cache}` -> `NvFp4M16V4Config`."""
    parts = tag.strip().lower().split("_")
    if len(parts) != 4:
        return None
    try:
        bm_s, bn_s = parts[0].split("x", 1)
        mw_s, nw_s, kw_s = parts[1].split("x", 2)
        if not parts[2].startswith("la") or not parts[3].startswith("c"):
            return None
        return NvFp4M16V4Config(
            bm=int(bm_s),
            bn=int(bn_s),
            mw=int(mw_s),
            nw=int(nw_s),
            kw=int(kw_s),
            la=int(parts[2][2:]),
            weight_cache=int(parts[3][1:]),
        )
    except (ValueError, AssertionError):
        return None


_PINNED_SERVING_SPEC = (
    "6656x4096@2=16x32_1x1x8_la1_c2;6656x4096@4=16x32_1x1x8_la1_c2;6656x4096@24=3"
    "2x32_1x2x4_la1_c2;6656x4096@32=32x32_1x2x4_la1_c2;6144x6656@1=16x32_1x1x8_la"
    "1_c2;6144x6656@2=16x32_1x1x8_la1_c2;6144x6656@4=16x32_1x1x8_la1_c2;6144x6656"
    "@8=16x32_1x1x8_la1_c2;6144x6656@24=32x32_1x2x4_la1_c2;6144x6656@32=32x32_1x2"
    "x4_la1_c2;39936x6656@2=16x64_1x4x1_la3_c2;39936x6656@24=32x64_1x4x1_la3_c2;3"
    "9936x6656@32=32x64_1x4x1_la3_c2;6656x19968@24=32x32_1x2x4_la1_c2;6656x19968@"
    "32=32x32_1x2x4_la1_c2;202048x6656@2=16x64_1x4x1_la2_c2;202048x6656@12=16x128"
    "_1x4x1_la2_c2;202048x6656@16=16x128_1x4x1_la2_c2;202048x6656@24=32x64_1x4x1_"
    "la3_c2;202048x6656@32=32x64_1x4x1_la3_c2"
)

# Additive exact-M drafter lm_head pins (c1 K=15 -> M=15, c4 K=7 -> M=28),
# strictly gated behind VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28.
# Silicon-pinned on MI355X (gl15-mi-g7-83); sweepable via `+...` in M16_V4_SPEC.
_PINNED_DRAFTER_M28_M15_SPEC = (
    "202048x6656@15=16x64_1x4x1_la3_c2;202048x6656@28=32x128_1x4x1_la2_c2"
)


def _parse_spec_env(raw: str) -> dict[str, NvFp4M16V4Config | None]:
    """Parse `VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC`.

    Keys may be `{N}x{K}@{m_bucket}`, `{N}x{K}@*`, `{N}x{K}`, or `*@{m_bucket}`.
    Value is either a config tag (`16x16_1x1x8_la2_c2`) or `off`.
    """
    out: dict[str, NvFp4M16V4Config | None] = {}
    for item in raw.split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k_s, v_s = item.split("=", 1)
        k_s, v_s = k_s.strip().lower(), v_s.strip().lower()
        if v_s == "off":
            out[k_s] = None
        else:
            cfg = parse_v4_config_tag(v_s)
            if cfg is not None:
                out[k_s] = cfg
    return out


def _clamp_cfg_for_k(cfg: NvFp4M16V4Config, total_blocks: int) -> NvFp4M16V4Config:
    kw = max(1, min(cfg.kw, total_blocks))
    min_cnt = total_blocks // kw
    la = max(1, min(cfg.la, min_cnt))
    if kw == cfg.kw and la == cfg.la:
        return cfg
    return NvFp4M16V4Config(
        cfg.bm,
        cfg.bn,
        cfg.mw,
        cfg.nw,
        kw=kw,
        la=la,
        weight_cache=cfg.weight_cache,
    )


def supports_nvfp4_m16_v4(m: int, n: int, k: int) -> bool:
    """Return True if `(m, n, k)` is eligible for 1-pass NVFP4 v4 (`M=1..32`)."""
    if not (
        0 < m <= 32 and n >= 2 and n % 2 == 0 and k >= _BLOCK_K and k % _BLOCK_K == 0
    ):
        return False
    return pick_nvfp4_m16_v4_config(m, n, k) is not None


def pick_nvfp4_m16_v4_config(m: int, n: int, k: int) -> NvFp4M16V4Config | None:
    """Select the default 1-pass (`sk=1`, `dma=0`) CDNA4 tile for `(m, n, k)`.

    100% 1-pass (ZERO `_reduce` launches across ALL 7 Glimmer decode shapes):
      - `QKV (8704x6656)`: `16x16_1x1x8_la2_c2` (`544` WGs = `2.125/CU`, 0 K-bar!)
      - `O (6656x4096)`: `16x16_1x1x4_la2_c2` (`416` WGs = `1.625/CU`, 0 K-bar!)
      - `draft_qkv (6144x6656)`: `16x16_1x1x8_la2_c2` (`384` WGs = `1.5/CU`, 0 K-bar!)
      - `draft_down (6656x19968)` & `draft_fc (6656x33280)`: `16x16_1x1x8_la2_c2`
        (`416` WGs, **deletes `reduce_sk7` + `reduce_sk13`!**)
      - `draft_gate_up (39936x6656)`: `16x64_1x4x2_la2_c2` (`624` WGs, 8w/WG!)
      - `lm_head (202048x6656)`: `16x64_1x4x1_la3_c2` (`3,157` WGs, deep `la=3`!)
      - `M = 17..32`: matching `kw` (`bm=16` on `kw=8` or `bm=32` on `kw<=4`) so
        `diff_bytes == 0` row invariance holds across `M = 1..32`!
    """
    assert k > 0 and k % _BLOCK_K == 0
    total_blocks = k // _BLOCK_K
    bucket = m_bucket_for(m)

    base_pinned = (
        f"{_PINNED_SERVING_SPEC};{_PINNED_DRAFTER_M28_M15_SPEC}"
        if envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28
        else _PINNED_SERVING_SPEC
    )
    env_spec = envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC.strip()
    pinned_overlay = env_spec.startswith("+")
    spec_raw = (
        f"{base_pinned};{env_spec[1:]}"
        if pinned_overlay
        else (env_spec or base_pinned)
    )
    if spec_raw:
        table = _parse_spec_env(spec_raw)
        strict_pinned = pinned_overlay or (spec_raw == base_pinned)
        if strict_pinned and f"{n}x{k}@{m}" not in table:
            return None
        shape_s = f"{n}x{k}"
        for key in (
            f"{shape_s}@{m}",
            f"{shape_s}@{bucket}",
            f"{shape_s}@*",
            shape_s,
            f"*@{bucket}",
        ):
            if key in table:
                entry = table[key]
                return None if entry is None else _clamp_cfg_for_k(entry, total_blocks)

    if m <= 16:
        if n > 65536:
            return _clamp_cfg_for_k(CFG_16X64_1X4X1_LA3_C2, total_blocks)
        if n > 10240:
            return _clamp_cfg_for_k(CFG_16X64_1X4X2_LA2_C2, total_blocks)
        if total_blocks >= 24:
            # QKV (26 blk), draft_qkv (26 blk), draft_down (78 blk), draft_fc (130 blk)
            return _clamp_cfg_for_k(CFG_16X16_1X1X8_LA2_C2, total_blocks)
        if total_blocks >= 8:
            # O (16 blk)
            return _clamp_cfg_for_k(CFG_16X16_1X1X4_LA2_C2, total_blocks)
        return _clamp_cfg_for_k(CFG_16X16_1X1X2_LA2_C2, total_blocks)

    # 17 <= M <= 32: keep identical `kw` to M<=16 for strict row invariance!
    if n > 65536:
        return _clamp_cfg_for_k(CFG_32X64_1X4X1_LA2_C2, total_blocks)
    if n > 10240:
        return _clamp_cfg_for_k(CFG_32X64_1X4X2_LA2_C2, total_blocks)
    if total_blocks >= 24:
        # 2 M-blocks of 16x16_1x1x8 preserves kw=8 (exact diff_bytes==0 row inv!)
        return _clamp_cfg_for_k(CFG_16X16_1X1X8_LA2_C2, total_blocks)
    if total_blocks >= 8:
        return _clamp_cfg_for_k(CFG_32X16_2X1X4_LA1_C2, total_blocks)
    return _clamp_cfg_for_k(CFG_16X16_1X1X2_LA2_C2, total_blocks)


def sweep_nvfp4_m16_v4_configs(m: int, n: int, k: int) -> list[NvFp4M16V4Config]:
    """Return curated 1-pass dma==0 sweep candidates for MI355X silicon."""
    total_blocks = k // _BLOCK_K
    default_cfg = pick_nvfp4_m16_v4_config(m, n, k)
    raw: list[NvFp4M16V4Config] = []
    if default_cfg is not None:
        raw.append(default_cfg)

    if m <= 16:
        if n <= 10240:
            raw.extend(
                [
                    CFG_16X16_1X1X8_LA2_C2,
                    CFG_16X16_1X1X8_LA1_C2,
                    CFG_16X16_1X1X8_LA2_C0,
                    CFG_16X16_1X1X4_LA2_C2,
                    CFG_16X16_1X1X4_LA1_C2,
                    CFG_16X16_1X1X4_LA2_C0,
                    CFG_16X32_1X2X4_LA2_C2,
                    CFG_16X32_1X2X4_LA1_C2,
                    CFG_16X32_1X2X4_LA3_C2,
                    CFG_16X32_1X2X4_LA2_C0,
                    CFG_16X32_1X1X8_LA1_C2,
                    CFG_16X32_1X1X4_LA1_C2,
                    CFG_16X32_1X2X2_LA3_C2,
                ]
            )
        elif n <= 65536:
            # draft_gate_up (39936x6656)
            raw.extend(
                [
                    CFG_16X64_1X4X2_LA2_C2,
                    CFG_16X64_1X4X2_LA3_C2,
                    CFG_16X64_1X4X2_LA3_C0,
                    CFG_16X64_1X4X1_LA3_C2,
                    CFG_16X64_1X4X1_LA4_C2,
                    CFG_16X64_1X4X1_LA3_C0,
                    CFG_16X32_1X2X2_LA3_C2,
                    CFG_16X32_1X2X4_LA2_C2,
                    CFG_16X128_1X4X1_LA2_C2,
                    CFG_16X128_1X4X1_LA3_C2,
                ]
            )
        else:
            # lm_head (202048x6656): ultra-BW streaming sweep (la=2/3/4, c0/c2)!
            raw.extend(
                [
                    CFG_16X64_1X4X1_LA2_C2,
                    CFG_16X64_1X4X1_LA3_C2,
                    CFG_16X64_1X4X1_LA4_C2,
                    CFG_16X64_1X4X1_LA2_C0,
                    CFG_16X64_1X4X1_LA3_C0,
                    CFG_16X64_1X4X1_LA4_C0,
                    CFG_16X128_1X4X1_LA2_C2,
                    CFG_16X128_1X4X1_LA3_C2,
                    CFG_16X128_1X4X1_LA2_C0,
                    CFG_16X128_1X4X1_LA3_C0,
                    CFG_16X32_1X2X2_LA2_C2,
                    CFG_16X32_1X2X2_LA3_C2,
                    CFG_16X32_1X2X2_LA4_C2,
                    CFG_16X32_1X2X2_LA3_C0,
                ]
            )
    else:
        if n <= 10240:
            raw.extend(
                [
                    CFG_16X16_1X1X8_LA2_C2,
                    CFG_16X16_1X1X8_LA1_C2,
                    CFG_32X16_2X1X4_LA1_C2,
                    CFG_32X16_2X1X4_LA2_C2,
                    CFG_32X32_1X2X4_LA1_C2,
                    CFG_32X32_2X2X2_LA2_C2,
                    CFG_16X32_1X2X4_LA2_C2,
                ]
            )
        else:
            raw.extend(
                [
                    CFG_32X64_1X4X1_LA2_C2,
                    CFG_32X64_1X4X1_LA3_C2,
                    CFG_32X64_2X2X1_LA2_C2,
                    CFG_32X64_1X4X2_LA2_C2,
                    CFG_32X128_1X4X1_LA2_C2,
                    CFG_32X128_2X4X1_LA2_C2,
                    CFG_32X128_2X4X1_LA3_C2,
                    CFG_16X64_1X4X1_LA3_C2,
                ]
            )

    out: list[NvFp4M16V4Config] = []
    seen: set[NvFp4M16V4Config] = set()
    for c in raw:
        min_cnt = total_blocks // c.kw
        if total_blocks >= c.kw and min_cnt >= c.la and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def pick_nvfp4_m16_v4_gated_config(m: int, n: int, k: int) -> NvFp4M16V4Config | None:
    """Select the fused `apply_packed_gate` + NVFP4 v4 `o_proj` tile (`1 <= M <= 32`).

    Covers BOTH `c1` (`M=1..16`) and `c4` (`M=17..32`) while honoring explicit
    `VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC` entries for `(n, k)`.
    """
    if not (
        0 < m <= 32 and n >= 2 and n % 2 == 0 and k >= _BLOCK_K and k % _BLOCK_K == 0
    ):
        return None
    total_blocks = k // _BLOCK_K
    bucket = m_bucket_for(m)

    env_spec = envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC.strip()
    if env_spec:
        raw_spec = env_spec[1:] if env_spec.startswith("+") else env_spec
        table = _parse_spec_env(raw_spec)
        shape_s = f"{n}x{k}"
        for key in (
            f"{shape_s}@{m}",
            f"{shape_s}@{bucket}",
            f"{shape_s}@*",
            shape_s,
        ):
            if key in table:
                entry = table[key]
                return None if entry is None else _clamp_cfg_for_k(entry, total_blocks)

    if m <= 4:
        return _clamp_cfg_for_k(CFG_16X32_1X1X8_LA1_C2, total_blocks)
    if m <= 16:
        return _clamp_cfg_for_k(CFG_16X32_1X2X4_LA1_C2, total_blocks)
    return _clamp_cfg_for_k(CFG_32X32_1X2X4_LA1_C2, total_blocks)


def sweep_nvfp4_m16_v4_gated_configs(
    m: int, n: int, k: int
) -> list[NvFp4M16V4Config]:
    """Return curated fused-gate `o_proj` candidates for MI355X silicon sweep."""
    total_blocks = k // _BLOCK_K
    default_cfg = pick_nvfp4_m16_v4_gated_config(m, n, k)
    raw: list[NvFp4M16V4Config] = []
    if default_cfg is not None:
        raw.append(default_cfg)
    if m <= 16:
        raw.extend(
            [
                CFG_16X32_1X2X4_LA1_C2,
                CFG_16X32_1X2X4_LA2_C2,
                CFG_16X32_1X1X8_LA1_C2,
                CFG_16X32_1X1X4_LA1_C2,
                CFG_16X16_1X1X4_LA1_C2,
                CFG_16X16_1X1X4_LA2_C2,
                CFG_16X16_1X1X8_LA1_C2,
                CFG_16X32_1X2X2_LA2_C2,
            ]
        )
    else:
        raw.extend(
            [
                CFG_32X32_1X2X4_LA1_C2,
                CFG_32X32_2X2X2_LA1_C2,
                CFG_32X32_2X2X2_LA2_C2,
                CFG_32X16_2X1X4_LA1_C2,
                CFG_32X64_2X2X2_LA1_C2,
                CFG_32X64_1X4X2_LA1_C2,
                CFG_16X32_1X2X4_LA1_C2,
            ]
        )
    out: list[NvFp4M16V4Config] = []
    seen: set[NvFp4M16V4Config] = set()
    for c in raw:
        min_cnt = total_blocks // c.kw
        if total_blocks >= c.kw and min_cnt >= c.la and c not in seen:
            seen.add(c)
            out.append(c)
    return out
# ---------------------------------------------------------------------------


@cache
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

    def make_rsrc(addr_i64, num_records_i64):
        u_addr = uniform_i64(addr_i64)
        u_nrec = uniform_i64(num_records_i64)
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

    def lds_a3_ptr(base_i32, byte_off_i32):
        addr = fx.Int32(base_i32) + fx.Int32(byte_off_i32)
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def buf_load_v4i32(rsrc, voff_i32, soff_i32, aux_int=0):
        return rocdl.raw_ptr_buffer_load(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, aux_int),
        )

    def buf_load_i32(rsrc, voff_i32, soff_i32, aux_int=0):
        return fx.Int32(
            rocdl.raw_ptr_buffer_load(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_i32)),
                fx.as_ir_value(uniform_i32(soff_i32)),
                aux=ir.IntegerAttr.get(T.i32, aux_int),
            )
        )

    def buf_load_f32(rsrc, voff_i32, soff_i32, aux_int=0):
        return fx.Float32(
            rocdl.raw_ptr_buffer_load(
                T.f32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_i32)),
                fx.as_ir_value(uniform_i32(soff_i32)),
                aux=ir.IntegerAttr.get(T.i32, aux_int),
            )
        )

    def buf_store_v2i32(v2, rsrc, voff_i32, soff_i32):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(v2),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_i32(val_i32, rsrc, voff_i32, soff_i32):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Int32(val_i32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_i16(val_i16, rsrc, voff_i32, soff_i32):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(val_i16),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def ds_bpermute(addr_i32, val_i32):
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32,
                "llvm.amdgcn.ds.bpermute",
                [fx.as_ir_value(fx.Int32(addr_i32)), fx.as_ir_value(fx.Int32(val_i32))],
                [],
                [],
            )
        )

    def lds_write_v4i32(v4, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(v4), p, alignment=16)

    def lds_read_v4i32(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return llvm.LoadOp(T.vec(4, T.i32), p, alignment=16).result

    def lds_read_bf16x8(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return llvm.LoadOp(T.vec(8, T.bf16), p, alignment=16).result

    def lds_read_v4f32(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return llvm.LoadOp(T.vec(4, T.f32), p, alignment=16).result

    def lds_write_v4f32(v4, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(v4), p, alignment=16)

    def pk_bf16(a_f32, b_f32):
        return fx.Int32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(fx.Float32(a_f32)),
                fx.as_ir_value(fx.Float32(b_f32)),
            )
        )

    def bf16_i16(a_f32):
        b = llvm.fptrunc(T.bf16, fx.as_ir_value(fx.Float32(a_f32)))
        return llvm.bitcast(T.i16, b)

    def pair_f32(a_f32, b_f32):
        return fx.as_ir_value(
            Vec.from_elements([fx.Float32(a_f32), fx.Float32(b_f32)], fx.Float32)
        )

    def scalar_mul_neg_log2e(a_f32):
        return fx.Float32(
            llvm.InlineAsmOp(
                T.f32,
                [fx.as_ir_value(fx.Float32(a_f32))],
                "v_mul_f32 $0, 0xbfb8aa3b, $1",
                "=v,v",
                has_side_effects=False,
            ).res
        )

    def scalar_add_one(a_f32):
        return fx.Float32(
            llvm.InlineAsmOp(
                T.f32,
                [fx.as_ir_value(fx.Float32(a_f32))],
                "v_add_f32 $0, 1.0, $1",
                "=v,v",
                has_side_effects=False,
            ).res
        )

    def scalar_mul_f32(a_f32, b_f32):
        return fx.Float32(
            llvm.InlineAsmOp(
                T.f32,
                [
                    fx.as_ir_value(fx.Float32(a_f32)),
                    fx.as_ir_value(fx.Float32(b_f32)),
                ],
                "v_mul_f32 $0, $1, $2",
                "=v,v,v",
                has_side_effects=False,
            ).res
        )

    def mfma_bf16_16x16x32(a_v8, b_v8, c_v4):
        return rocdl.mfma_f32_16x16x32_bf16_(
            T.vec(4, T.f32),
            fx.as_ir_value(a_v8),
            fx.as_ir_value(b_v8),
            fx.as_ir_value(c_v4),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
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
        Type=Type,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        T=T,
        Vec=Vec,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_i32=buf_load_i32,
        buf_load_f32=buf_load_f32,
        buf_store_v2i32=buf_store_v2i32,
        buf_store_i32=buf_store_i32,
        buf_store_i16=buf_store_i16,
        ds_bpermute=ds_bpermute,
        lds_write_v4i32=lds_write_v4i32,
        lds_read_v4i32=lds_read_v4i32,
        lds_read_bf16x8=lds_read_bf16x8,
        lds_read_v4f32=lds_read_v4f32,
        lds_write_v4f32=lds_write_v4f32,
        pk_bf16=pk_bf16,
        bf16_i16=bf16_i16,
        pair_f32=pair_f32,
        scalar_mul_neg_log2e=scalar_mul_neg_log2e,
        scalar_add_one=scalar_add_one,
        scalar_mul_f32=scalar_mul_f32,
        mfma_bf16_16x16x32=mfma_bf16_16x16x32,
    )


def _swiz_col16(fx, row_i32, col16_i32):
    """Provably 0-bank-conflict 64-bank CDNA4 swizzle for W 128-byte rows."""
    return col16_i32 ^ ((row_i32.shrui(fx.Int32(1))) & fx.Int32(7))


def _swiz_a_col16(fx, row_i32, col16_i32):
    """Provably 0-bank-conflict 64-bank CDNA4 swizzle for A 128-byte panels.

    Preserves bit 2 disjointness across `part & 1` so CDNA4 16-lane `ds_read_b128`
    phases hit 64/64 distinct LDS banks (`0` extra cycles on `lds-banks`).
    """
    return col16_i32 ^ ((row_i32.shrui(fx.Int32(1))) & fx.Int32(3))


def _run(launch, *args, device: torch.device | None = None) -> None:
    """Mandatory `_run_compiled` dispatch (caches `launch._cf`, 0 MLIR re-traces)."""
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    stream = (
        torch.cuda.current_stream(device)
        if device is not None
        else torch.cuda.current_stream()
    )
    _run_compiled(launch, *args, stream)


@cache
def build_nvfp4_m16_v4_gemm(
    c: NvFp4M16V4Config,
    *,
    preload: bool = False,
    inject_race: int = 0,
    drop_scale: bool = False,
):
    """Build 100% native FlyDSL gfx950 1-pass `dma == 0` NVFP4 v4 GEMM kernel.

    `inject_race`:
      0 = clean production kernel (0 races, 0 wait hazards).
      1 = positive control: strip K-loop post-LDS-write sync (`s_barrier` when
          `gw > 1`, or `wave_barrier` when `gw == 1`).
      2 = positive control: strip `kw > 1` epilogue `s_barrier` (RAW LDS race).
    """
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    bm, bn = c.bm, c.bn
    nw, kw, la = c.nw, c.kw, c.la
    gw = c.group_waves
    threads = c.threads
    wm, wn = c.wm, c.wn
    a_half_loads = c.a_half_loads
    w_loads = c.w_loads
    s_loads = wn

    # Single-stage W_lds (`bn * 128 B`) + A_lds (`bm * 256 B` for la==1 half-reuse,
    # or `bm * 512 B` for deep la in {2,3,4} ring) — W/A prefetched in VGPRs (`dma=0`)!
    w_stage_bytes = bn * 128
    a_half_bytes = bm * 256
    a_stage_bytes = a_half_bytes if la == 1 else (2 * a_half_bytes)
    kgroup_kloop_bytes = w_stage_bytes + a_stage_bytes
    epi_wave_bytes = wm * wn * 1024
    kgroup_epi_bytes = gw * epi_wave_bytes
    kgroup_stride = max(kgroup_kloop_bytes, kgroup_epi_bytes)
    total_lds_bytes = kw * kgroup_stride
    assert total_lds_bytes <= 131072, f"LDS {total_lds_bytes} exceeds 128 KB for {c}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    mut_tag = ""
    if inject_race:
        mut_tag += f"_race{inject_race}"
    if drop_scale:
        mut_tag += "_dropscale"
    kname = f"glimmer_nvfp4_m16_v4_{c.tag}{mut_tag}"

    # Exactly 14 kernarg dwords -> 100% preloaded into CDNA4 user SGPRs (`preload=14`)!
    @f.flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_x",
        "p_w",
        "p_s",
        "p_g",
        "p_y",
        "m_rows",
        "n_cols",
        "k_cols",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_g: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        k_cols: fx.Int32,
        n_blocks: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))

        m_blocks = f.uniform_i32((m_rows + i32(bm - 1)) // i32(bm))

        # 8-XCD-aware bijective WG swizzling: keeps all m_blocks of an n_block
        # on the same XCD L2 and balances WGs evenly across all 8 XCDs.
        wg = f.uniform_i32(fx.block_idx.x)
        total_wgs = f.uniform_i32(m_blocks * n_blocks)
        xcd = wg % i32(_XCDS)
        intra = wg // i32(_XCDS)
        q_wgs = total_wgs // i32(_XCDS)
        r_wgs = total_wgs % i32(_XCDS)
        xcd_min = (xcd < r_wgs).select(xcd, r_wgs)
        remap = f.uniform_i32(xcd * q_wgs + xcd_min + intra)

        m_block = f.uniform_i32(remap % m_blocks)
        n_block = f.uniform_i32(remap // m_blocks)

        if n_block < n_blocks:
            if const_expr(kw > 1):
                k_wave = f.uniform_i32(wave // i32(gw))
                group_wave = f.uniform_i32(wave % i32(gw))
            else:
                k_wave = i32(0)
                group_wave = wave

            wave_m = f.uniform_i32(group_wave // i32(nw))
            wave_n = f.uniform_i32(group_wave % i32(nw))

            row0 = f.uniform_i32(m_block * i32(bm))
            col0 = f.uniform_i32(n_block * i32(bn))

            rem_m = m_rows - row0
            rem_m = (rem_m < i32(bm)).select(rem_m, i32(bm))
            rem_m = f.uniform_i32((rem_m > i32(0)).select(rem_m, i32(0)))
            rem_n = n_cols - col0
            rem_n = (rem_n < i32(bn)).select(rem_n, i32(bn))
            rem_n = f.uniform_i32((rem_n > i32(0)).select(rem_n, i32(0)))

            x_row_bytes = f.uniform_i32(k_cols << i32(1))
            w_row_bytes = f.uniform_i32(k_cols.shrui(i32(1)))
            s_row_bytes = f.uniform_i32(k_cols.shrui(i32(4)))

            # Strictly uniform 64-bit base descriptors -> 0 waterfalls, >4 GiB safe.
            rsrc_x = f.make_rsrc(
                p_x + i64(row0) * i64(x_row_bytes),
                i64(rem_m) * i64(x_row_bytes),
            )
            rsrc_w = f.make_rsrc(
                p_w + i64(col0) * i64(w_row_bytes),
                i64(rem_n) * i64(w_row_bytes),
            )
            rsrc_s = f.make_rsrc(
                p_s + i64(col0) * i64(s_row_bytes),
                i64(rem_n) * i64(s_row_bytes),
            )
            rsrc_g = f.make_rsrc(p_g, i64(4))
            rsrc_y = f.make_rsrc(
                p_y + i64(row0) * i64(n_cols) * i64(2),
                i64(rem_m) * i64(n_cols) * i64(2),
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem_base = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            lds_kgroup = f.uniform_i32(smem_base + k_wave * i32(kgroup_stride))
            lds_w_base = lds_kgroup
            lds_a_base = f.uniform_i32(lds_kgroup + i32(w_stage_bytes))

            oob = i32(_OOB_SENTINEL)
            ld_r8 = lane.shrui(i32(3))  # 0..7
            ld_c16 = lane & i32(7)  # 0..7

            # Loop-invariant LINEAR coalesced 128 B global voffsets + 64-bank
            # XOR-swizzled LDS write offsets for W (`dma == 0`!).
            w_voffs = []
            w_lds_wrs = []
            for t in range_constexpr(w_loads):
                r_loc = i32(t * gw * 8) + group_wave * i32(8) + ld_r8
                voff_raw = r_loc * w_row_bytes + ld_c16 * i32(16)
                w_voffs.append((r_loc < rem_n).select(voff_raw, oob))
                c_swz = _swiz_col16(fx, r_loc, ld_c16)
                w_lds_wrs.append(r_loc * i32(128) + c_swz * i32(16))

            # Loop-invariant LINEAR coalesced 128 B global voffsets + 64-bank
            # XOR-swizzled LDS write offsets for A (2 panels x bm rows x 128 B/half).
            a_voffs = []
            a_lds_wrs = []
            for t in range_constexpr(a_half_loads):
                u = (i32(t * gw) + group_wave) * i32(8) + ld_r8
                panel = u // i32(bm)
                r_loc = u % i32(bm)
                voff_raw = r_loc * x_row_bytes + panel * i32(128) + ld_c16 * i32(16)
                a_voffs.append((r_loc < rem_m).select(voff_raw, oob))
                c_swz = _swiz_a_col16(fx, r_loc, ld_c16)
                a_lds_wrs.append((panel * i32(bm) + r_loc) * i32(128) + c_swz * i32(16))

            # Loop-invariant coalesced L1-cached E4M3FN scale loads (NO nt!).
            s_r = lane.shrui(i32(2))  # 0..15
            s_dw = lane & i32(3)  # 0..3
            s_voffs = []
            for b in range_constexpr(wn):
                r_n = wave_n * i32(wn * 16) + i32(b * 16) + s_r
                voff_raw = r_n * s_row_bytes + s_dw * i32(4)
                s_voffs.append((r_n < rem_n).select(voff_raw, oob))

            col = lane & i32(15)
            part = lane.shrui(i32(4))
            s_bperm0 = (col * i32(4) + part.shrui(i32(1))) << i32(2)
            s_bperm1 = (col * i32(4) + i32(2) + part.shrui(i32(1))) << i32(2)
            s_shift = (part & i32(1)) << i32(4)

            # Loop-invariant 0-conflict 64-bank LDS read offsets for W (Half 0 & 1).
            w_rd_h0 = []
            w_rd_h1 = []
            for b in range_constexpr(wn):
                r_n = wave_n * i32(wn * 16) + i32(b * 16) + col
                c0 = _swiz_col16(fx, r_n, part)
                c1 = _swiz_col16(fx, r_n, part + i32(4))
                w_rd_h0.append(r_n * i32(128) + c0 * i32(16))
                w_rd_h1.append(r_n * i32(128) + c1 * i32(16))

            # Loop-invariant 0-conflict 64-bank LDS read offsets for A.
            a_panel = part.shrui(i32(1))
            a_cbase = (part & i32(1)) << i32(2)
            a_rd_offs = []
            for s_idx in range_constexpr(4):
                c_orig = a_cbase + i32(s_idx)
                sub = []
                for mi in range_constexpr(wm):
                    r_m = wave_m * i32(wm * 16) + i32(mi * 16) + col
                    c_swz = _swiz_a_col16(fx, r_m, c_orig)
                    sub.append((a_panel * i32(bm) + r_m) * i32(128) + c_swz * i32(16))
                a_rd_offs.append(sub)

            one_f32 = fx.as_ir_value(f32(1.0))

            def load_w_vgpr(blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(128))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                return [
                    f.buf_load_v4i32(
                        rsrc_w,
                        w_voffs[t] if valid is None else valid.select(w_voffs[t], oob),
                        soff_eff,
                        c.weight_cache,
                    )
                    for t in range_constexpr(w_loads)
                ]

            def load_s_vgpr(blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(16))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                return [
                    f.buf_load_i32(
                        rsrc_s,
                        s_voffs[b] if valid is None else valid.select(s_voffs[b], oob),
                        soff_eff,
                        0,
                    )
                    for b in range_constexpr(s_loads)
                ]

            def load_a_half_vgpr(ah: int, blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(512) + i32(ah * 256))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                return [
                    f.buf_load_v4i32(
                        rsrc_x,
                        a_voffs[t] if valid is None else valid.select(a_voffs[t], oob),
                        soff_eff,
                        0,
                    )
                    for t in range_constexpr(a_half_loads)
                ]

            def store_w_lds(w_regs):
                for t in range_constexpr(w_loads):
                    f.lds_write_v4i32(w_regs[t], lds_w_base, w_lds_wrs[t])

            def store_a_half_lds(a_regs, lds_slot: int):
                base_ah = f.uniform_i32(lds_a_base + i32(lds_slot * a_half_bytes))
                for t in range_constexpr(a_half_loads):
                    f.lds_write_v4i32(a_regs[t], base_ah, a_lds_wrs[t])

            def sync_kgroup():
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(inject_race != 1):
                    if const_expr(gw > 1):
                        fx.rocdl.s_barrier()
                    else:
                        fx.rocdl.wave_barrier()

            def decode_scales(s_regs):
                sc_h0, sc_h1 = [], []
                for b in range_constexpr(wn):
                    if const_expr(drop_scale):
                        one2 = f.pair_f32(f32(1.0), f32(1.0))
                        sc_h0.append(one2)
                        sc_h1.append(one2)
                    else:
                        sw0 = f.ds_bpermute(s_bperm0, s_regs[b]).shrui(s_shift)
                        sw1 = f.ds_bpermute(s_bperm1, s_regs[b]).shrui(s_shift)
                        sc_h0.append(
                            fx.rocdl.cvt_scalef32_pk_f32_fp8(
                                T.vec(2, T.f32), fx.as_ir_value(sw0), one_f32, False
                            )
                        )
                        sc_h1.append(
                            fx.rocdl.cvt_scalef32_pk_f32_fp8(
                                T.vec(2, T.f32), fx.as_ir_value(sw1), one_f32, False
                            )
                        )
                return sc_h0, sc_h1

            def read_w_half(half_idx: int):
                offs = w_rd_h0 if half_idx == 0 else w_rd_h1
                return [
                    f.lds_read_v4i32(lds_w_base, offs[b]) for b in range_constexpr(wn)
                ]

            def compute_half(lds_slot: int, w_h_regs, sc_h_list, accs):
                base_ah = f.uniform_i32(lds_a_base + i32(lds_slot * a_half_bytes))
                out = list(accs)
                for s_idx in range_constexpr(4):
                    a_bf = [
                        f.lds_read_bf16x8(base_ah, a_rd_offs[s_idx][mi])
                        for mi in range_constexpr(wm)
                    ]
                    sb_idx = s_idx // 2
                    b_bfs = []
                    for b in range_constexpr(wn):
                        word = fx.as_ir_value(i32(Vec(w_h_regs[b])[s_idx]))
                        sf = f32(Vec(sc_h_list[b])[sb_idx])
                        s2 = Vec(f.pair_f32(sf, sf))
                        bf_dwords = []
                        for sel in range_constexpr(4):
                            fp4_p = Vec(
                                fx.rocdl.cvt_scalef32_pk_f32_fp4(
                                    T.vec(2, T.f32), word, one_f32, sel
                                )
                            )
                            scaled = fp4_p * s2
                            bf_dwords.append(f.pk_bf16(scaled[0], scaled[1]))
                        b_bfs.append(
                            f.llvm.bitcast(
                                T.vec(8, T.bf16),
                                fx.as_ir_value(Vec.from_elements(bf_dwords, i32)),
                            )
                        )
                    fx.rocdl.s_setprio(1)
                    for mi in range_constexpr(wm):
                        for b in range_constexpr(wn):
                            idx = mi * wn + b
                            out[idx] = f.mfma_bf16_16x16x32(
                                b_bfs[b], a_bf[mi], out[idx]
                            )
                    fx.rocdl.s_setprio(0)
                return out

            # Deterministic uneven-safe block partition across kw K-waves.
            total_blocks = f.uniform_i32(k_cols.shrui(i32(8)))
            base_cnt = f.uniform_i32(total_blocks // i32(kw))
            rem_blk = f.uniform_i32(total_blocks % i32(kw))
            start_blk = f.uniform_i32(
                k_wave * base_cnt + (k_wave < rem_blk).select(k_wave, rem_blk)
            )
            cnt_blk = f.uniform_i32(
                base_cnt + (k_wave < rem_blk).select(i32(1), i32(0))
            )

            # Only when BOTH kw > 1 AND gw > 1 do K-loop barriers require all
            # k_waves to execute the same number of iterations (`wg_max_cnt`).
            # When gw == 1 (16x16!), each k_wave runs independently with 0 K-bars!
            need_wg_sync = (kw > 1) and (gw > 1)
            if const_expr(need_wg_sync):
                wg_max_cnt = f.uniform_i32(
                    base_cnt + (rem_blk > i32(0)).select(i32(1), i32(0))
                )
                has_last = cnt_blk == wg_max_cnt
            else:
                wg_max_cnt = cnt_blk
                has_last = None

            n_acc = wm * wn
            zero_acc = fx.as_ir_value(Vec.filled(4, 0.0, f32))
            init_accs = [zero_acc] * n_acc

            if const_expr(la == 1):
                # -----------------------------------------------------------
                # Mode A (`la == 1`): Ultra-low-VGPR Half-0/Half-1 Staggered
                # Pipeline (`dma == 0`, single W_lds + single A_half_lds!).
                # -----------------------------------------------------------
                def run_blk_la1(
                    blk_i32,
                    has_next: bool,
                    next_blk_i32,
                    cur_w,
                    cur_s,
                    cur_a0,
                    accs,
                    *,
                    valid_cur=None,
                    valid_next=None,
                ):
                    # 1. Issue A1[blk] BEFORE writing W/A0 -> vmcnt(a_half_loads) > 0!
                    a1_regs = load_a_half_vgpr(1, blk_i32, valid=valid_cur)
                    fx.rocdl.sched_barrier(0)
                    store_w_lds(cur_w)
                    store_a_half_lds(cur_a0, 0)
                    sync_kgroup()

                    w_h0 = read_w_half(0)
                    sc_h0, sc_h1 = decode_scales(cur_s)

                    # 2. Issue W[blk+1], S[blk+1] BEFORE all 8 MFMAs!
                    if const_expr(has_next):
                        nxt_w = load_w_vgpr(next_blk_i32, valid=valid_next)
                        nxt_s = load_s_vgpr(next_blk_i32, valid=valid_next)
                        fx.rocdl.sched_barrier(0)
                    else:
                        nxt_w, nxt_s = cur_w, cur_s

                    # 3. Half 0 compute (overlaps A1[blk], W[blk+1], S[blk+1]).
                    accs = compute_half(0, w_h0, sc_h0, accs)

                    # 4. Reuse A_lds[0] for A1[blk] -> waits at vmcnt(w_loads+s_loads) >
                    # 0!
                    sync_kgroup()
                    store_a_half_lds(a1_regs, 0)
                    sync_kgroup()

                    w_h1 = read_w_half(1)
                    if const_expr(has_next):
                        nxt_a0 = load_a_half_vgpr(0, next_blk_i32, valid=valid_next)
                        fx.rocdl.sched_barrier(0)
                    else:
                        nxt_a0 = cur_a0

                    # 5. Half 1 compute (overlaps W[blk+1], S[blk+1], A0[blk+1]).
                    accs = compute_half(0, w_h1, sc_h1, accs)
                    if const_expr(has_next):
                        sync_kgroup()
                    return accs, nxt_w, nxt_s, nxt_a0

                def _pack1(a_l, w_l, s_l, a0_l):
                    return [fx.as_ir_value(v) for v in (*a_l, *w_l, *s_l, *a0_l)]

                def _unpack1(vals):
                    off = 0
                    a_l = vals[off : off + n_acc]
                    off += n_acc
                    w_l = vals[off : off + w_loads]
                    off += w_loads
                    s_l = [i32(v) for v in vals[off : off + s_loads]]
                    off += s_loads
                    a0_l = vals[off : off + a_half_loads]
                    return a_l, w_l, s_l, a0_l

                w_p0 = load_w_vgpr(start_blk)
                s_p0 = load_s_vgpr(start_blk)
                a0_p0 = load_a_half_vgpr(0, start_blk)
                fx.rocdl.sched_barrier(0)

                raw_main = (
                    (wg_max_cnt - i32(2))
                    if const_expr(need_wg_sync)
                    else (wg_max_cnt - i32(1))
                )
                main_iters = f.uniform_i32((raw_main > i32(0)).select(raw_main, i32(0)))
                idx_ty = f.IndexType.get()
                lb = arith.ConstantOp(idx_ty, 0).result
                ub = arith.IndexCastOp(idx_ty, fx.as_ir_value(main_iters)).result
                step = arith.ConstantOp(idx_ty, 1).result
                loop = scf.ForOp(lb, ub, step, _pack1(init_accs, w_p0, s_p0, a0_p0))
                with f.InsertionPoint(loop.body):
                    iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                    b0 = f.uniform_i32(start_blk + iv)
                    c_acc, c_w, c_s, c_a0 = _unpack1(list(loop.inner_iter_args))
                    c_acc, c_w, c_s, c_a0 = run_blk_la1(
                        b0, True, b0 + i32(1), c_w, c_s, c_a0, c_acc
                    )
                    scf.YieldOp(_pack1(c_acc, c_w, c_s, c_a0))

                fin_acc, fin_w, fin_s, fin_a0 = _unpack1(list(loop.results))
                tail_blk = f.uniform_i32(start_blk + main_iters)
                if const_expr(not need_wg_sync):
                    fin_acc, _, _, _ = run_blk_la1(
                        tail_blk,
                        False,
                        tail_blk + i32(1),
                        fin_w,
                        fin_s,
                        fin_a0,
                        fin_acc,
                    )
                else:
                    rem_it = f.uniform_i32(wg_max_cnt - main_iters)
                    cond2 = rem_it == i32(2)
                    if2 = scf.IfOp(
                        fx.as_ir_value(cond2),
                        [fx.as_ir_value(v).type for v in fin_acc],
                        has_else=True,
                    )
                    with f.InsertionPoint(if2.then_block):
                        a1, w1, s1, a01 = run_blk_la1(
                            tail_blk,
                            True,
                            tail_blk + i32(1),
                            fin_w,
                            fin_s,
                            fin_a0,
                            fin_acc,
                            valid_next=has_last,
                        )
                        a2, _, _, _ = run_blk_la1(
                            tail_blk + i32(1),
                            False,
                            tail_blk + i32(2),
                            w1,
                            s1,
                            a01,
                            a1,
                            valid_cur=has_last,
                        )
                        scf.YieldOp([fx.as_ir_value(v) for v in a2])
                    with f.InsertionPoint(if2.else_block):
                        a1, _, _, _ = run_blk_la1(
                            tail_blk,
                            False,
                            tail_blk + i32(1),
                            fin_w,
                            fin_s,
                            fin_a0,
                            fin_acc,
                        )
                        scf.YieldOp([fx.as_ir_value(v) for v in a1])
                    fin_acc = list(if2.results)
            else:
                # -----------------------------------------------------------
                # Mode B (`la in {2, 3, 4}`): True Multi-Block Deep HBM3e
                # Lookahead Ring (`dma == 0`, 1 LDS write sync per BK=256!).
                # -----------------------------------------------------------
                def load_full_slot(blk_i32, valid=None):
                    # Issue A & S first, W (`nt` HBM3e) LAST -> deep streaming FIFO.
                    a0_r = load_a_half_vgpr(0, blk_i32, valid=valid)
                    a1_r = load_a_half_vgpr(1, blk_i32, valid=valid)
                    s_r_l = load_s_vgpr(blk_i32, valid=valid)
                    w_r = load_w_vgpr(blk_i32, valid=valid)
                    return w_r, s_r_l, a0_r, a1_r

                def compute_full_slot(sl, accs, need_post_sync: bool):
                    w_r, s_r_l, a0_r, a1_r = sl
                    store_w_lds(w_r)
                    store_a_half_lds(a0_r, 0)
                    store_a_half_lds(a1_r, 1)
                    sync_kgroup()

                    w_h0 = read_w_half(0)
                    w_h1 = read_w_half(1)
                    sc_h0, sc_h1 = decode_scales(s_r_l)
                    accs = compute_half(0, w_h0, sc_h0, accs)
                    accs = compute_half(1, w_h1, sc_h1, accs)
                    if const_expr(need_post_sync):
                        sync_kgroup()
                    return accs

                def _pack_slot(sl):
                    w_r, s_r_l, a0_r, a1_r = sl
                    return [fx.as_ir_value(v) for v in (*w_r, *s_r_l, *a0_r, *a1_r)]

                def _unpack_slot(vals, off):
                    w_r = vals[off : off + w_loads]
                    off += w_loads
                    s_r_l = [i32(v) for v in vals[off : off + s_loads]]
                    off += s_loads
                    a0_r = vals[off : off + a_half_loads]
                    off += a_half_loads
                    a1_r = vals[off : off + a_half_loads]
                    off += a_half_loads
                    return (w_r, s_r_l, a0_r, a1_r), off

                def _pack_ring(a_l, slots):
                    flat = [fx.as_ir_value(v) for v in a_l]
                    for sl in slots:
                        flat.extend(_pack_slot(sl))
                    return flat

                def _unpack_ring(vals):
                    a_l = vals[:n_acc]
                    off = n_acc
                    slots = []
                    for _ in range_constexpr(la):
                        sl, off = _unpack_slot(vals, off)
                        slots.append(sl)
                    return a_l, slots

                # Clamp helper only used when wg_max_cnt < la (never in hot loop).
                end_blk = f.uniform_i32(start_blk + cnt_blk)
                pro_slots = []
                for s_i in range_constexpr(la):
                    b_s = f.uniform_i32(start_blk + i32(s_i))
                    if const_expr(need_wg_sync):
                        v_s = b_s < end_blk
                        pro_slots.append(load_full_slot(b_s, valid=v_s))
                    else:
                        pro_slots.append(load_full_slot(b_s))
                    # Preserve strict FIFO slot ordering across prologue stages so
                    # slot 0 stays behind `(la - 1) * slot_loads` newer loads!
                    fx.rocdl.sched_barrier(0)

                # Hot rolled `scf.ForOp` unrolled by `la` -> ZERO phi copies,
                # ZERO masking, ZERO `vmcnt(0)` inside the entire K-loop!
                # Keep the last `la` blocks (+ 1 extra if need_wg_sync) outside loop.
                reserve_tail = (la + 1) if need_wg_sync else la
                raw_avail = wg_max_cnt - i32(reserve_tail)
                avail = f.uniform_i32((raw_avail > i32(0)).select(raw_avail, i32(0)))
                n_iters = f.uniform_i32(avail // i32(la))

                idx_ty = f.IndexType.get()
                lb = arith.ConstantOp(idx_ty, 0).result
                ub = arith.IndexCastOp(idx_ty, fx.as_ir_value(n_iters)).result
                step = arith.ConstantOp(idx_ty, 1).result
                loop = scf.ForOp(lb, ub, step, _pack_ring(init_accs, pro_slots))
                with f.InsertionPoint(loop.body):
                    iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                    b0 = f.uniform_i32(start_blk + iv * i32(la))
                    c_acc, c_slots = _unpack_ring(list(loop.inner_iter_args))
                    next_slots = []
                    # Compute slot `r` FIRST while the other `la - 1` prefetched
                    # slots stay in flight (`vmcnt((la - 1) * slot_loads) > 0`),
                    # then refill `slot[r]` directly into its now-dead registers!
                    # -> ZERO v_mov phi copies, ZERO kloop_vm0, ~25% lower VGPRs!
                    for r in range_constexpr(la):
                        c_acc = compute_full_slot(c_slots[r], c_acc, True)
                        fx.rocdl.sched_barrier(0)
                        nxt_sl = load_full_slot(f.uniform_i32(b0 + i32(la + r)))
                        fx.rocdl.sched_barrier(0)
                        next_slots.append(nxt_sl)
                    scf.YieldOp(_pack_ring(c_acc, next_slots))

                fin_acc, fin_slots = _unpack_ring(list(loop.results))

                # Peel remaining `rem_total = wg_max_cnt - n_iters * la` blocks:
                # `extra = rem_total - la` in `{0 .. la}` (max `la` when need_wg_sync).
                blk_tail = f.uniform_i32(start_blk + n_iters * i32(la))
                rem_total = f.uniform_i32(wg_max_cnt - n_iters * i32(la))
                extra_cnt = f.uniform_i32(rem_total - i32(la))

                # Handle `extra_cnt` prefetches (at most `la` steps) with clean
                # `scf.IfOp`.
                max_extra = la if need_wg_sync else (la - 1)
                ring_cur = list(fin_slots)
                for e_i in range_constexpr(max_extra):
                    cond_e = extra_cnt > i32(e_i)
                    state_in = _pack_ring(fin_acc, ring_cur)
                    res_tys = [v.type for v in state_in]
                    if_e = scf.IfOp(fx.as_ir_value(cond_e), res_tys, has_else=True)
                    with f.InsertionPoint(if_e.then_block):
                        acc_step = compute_full_slot(ring_cur[0], fin_acc, True)
                        fx.rocdl.sched_barrier(0)
                        b_new = f.uniform_i32(blk_tail + i32(la + e_i))
                        if const_expr(need_wg_sync):
                            v_new = b_new < end_blk
                            sl_new = load_full_slot(b_new, valid=v_new)
                        else:
                            sl_new = load_full_slot(b_new)
                        fx.rocdl.sched_barrier(0)
                        scf.YieldOp(_pack_ring(acc_step, [*ring_cur[1:], sl_new]))
                    with f.InsertionPoint(if_e.else_block):
                        scf.YieldOp(state_in)
                    fin_acc, ring_cur = _unpack_ring(list(if_e.results))

                # Drain the final `la` already-prefetched blocks in exact order!
                for d_i in range_constexpr(la):
                    fin_acc = compute_full_slot(ring_cur[d_i], fin_acc, d_i < (la - 1))

            # ---------------------------------------------------------------
            # Epilogue (100% 1-pass `sk == 1`, ZERO `_reduce` launch!):
            #   - `kw == 1`: ZERO LDS, ZERO barriers, direct `buffer_store_dwordx2`!
            #   - `kw > 1`:  reuse K-loop LDS with 0-conflict `ds_write_b128` /
            #                `ds_read_b128`, 1 barrier, deterministic order 0..kw-1!
            # ---------------------------------------------------------------
            def emit_stores(acc_list):
                g_scale = f.buf_load_f32(rsrc_g, i32(0), i32(0), 0)
                for mi in range_constexpr(wm):
                    m_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col
                    if m_loc < rem_m:
                        for b in range_constexpr(wn):
                            n_loc = wave_n * i32(wn * 16) + i32(b * 16) + part * i32(4)
                            vv = Vec(acc_list[mi * wn + b])
                            fv0, fv1, fv2, fv3 = (
                                f32(vv[0]),
                                f32(vv[1]),
                                f32(vv[2]),
                                f32(vv[3]),
                            )
                            bf_p0 = f.pk_bf16(fv0 * g_scale, fv1 * g_scale)
                            bf_p1 = f.pk_bf16(fv2 * g_scale, fv3 * g_scale)
                            st_off = (m_loc * n_cols + col0 + n_loc) * i32(2)
                            if n_loc + i32(4) <= rem_n:
                                v2w = Vec.from_elements([bf_p0, bf_p1], i32)
                                f.buf_store_v2i32(v2w, rsrc_y, st_off, i32(0))
                            elif n_loc + i32(2) <= rem_n:
                                f.buf_store_i32(bf_p0, rsrc_y, st_off, i32(0))
                                if n_loc + i32(3) <= rem_n:
                                    f.buf_store_i16(
                                        f.bf16_i16(fv2 * g_scale),
                                        rsrc_y,
                                        st_off + i32(4),
                                        i32(0),
                                    )
                            elif n_loc < rem_n:
                                f.buf_store_i16(
                                    f.bf16_i16(fv0 * g_scale),
                                    rsrc_y,
                                    st_off,
                                    i32(0),
                                )

            if const_expr(kw == 1):
                emit_stores(fin_acc)
            else:
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.s_barrier()
                lane16 = lane * i32(16)
                own_epi_base = f.uniform_i32(
                    lds_kgroup + group_wave * i32(epi_wave_bytes)
                )
                for idx in range_constexpr(n_acc):
                    f.lds_write_v4f32(
                        fin_acc[idx], own_epi_base + i32(idx * 1024), lane16
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(inject_race != 2):
                    fx.rocdl.s_barrier()

                if k_wave == i32(0):
                    red_accs = []
                    for idx in range_constexpr(n_acc):
                        acc_sum = fin_acc[idx]
                        for c_k in range_constexpr(1, kw):
                            src_base = f.uniform_i32(
                                smem_base
                                + i32(c_k * kgroup_stride)
                                + group_wave * i32(epi_wave_bytes)
                                + i32(idx * 1024)
                            )
                            other = f.lds_read_v4f32(src_base, lane16)
                            acc_sum = arith.AddFOp(acc_sum, other).result
                        red_accs.append(acc_sum)
                    emit_stores(red_accs)

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_g: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        k_cols: fx.Int32,
        n_blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x=p_x,
            p_w=p_w,
            p_s=p_s,
            p_g=p_g,
            p_y=p_y,
            m_rows=m_rows,
            n_cols=n_cols,
            k_cols=k_cols,
            n_blocks=n_blocks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@cache
def build_nvfp4_m16_v4_gated_gemm(
    c: NvFp4M16V4Config,
    *,
    preload: bool = False,
    inject_race: int = 0,
    drop_scale: bool = False,
    drop_gate: bool = False,
):
    """Build 100% native FlyDSL gfx950 1-pass `dma == 0` NVFP4 v4 GEMM with
    in-register fused `apply_packed_gate`: `Y = (X * sigmoid(gate).bf16) @ W^T`.

    Reads strided `gate` (`gate_row_bytes` = `gate.stride(0) * 2`) in parallel
    with `X` via `buffer_load_dwordx4` (L2-hot right after QKV + attention),
    computes `sigmoid(gate)` rounded to BF16 (`v_exp_f32` + `v_rcp_f32` +
    `v_cvt_pk_bf16_f32`) and multiplies `X * weight` in-register before writing
    `A_lds` — deleting all 52 standalone Triton `_apply_gate_kernel` launches!

    Kernarg preload: 14 preloaded dwords (`p_x, p_gate, p_w, p_s, p_g, m_rows,
    n_cols, k_cols, gate_row_bytes`) with `p_y` at dwords 14..15 (epilogue only).

    `inject_race`:
      0 = clean production kernel (0 races, 0 wait hazards).
      1 = positive control: strip K-loop post-LDS-write sync.
      2 = positive control: strip `kw > 1` epilogue `s_barrier`.
    """
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    bm, bn = c.bm, c.bn
    nw, kw, la = c.nw, c.kw, c.la
    gw = c.group_waves
    threads = c.threads
    wm, wn = c.wm, c.wn
    a_half_loads = c.a_half_loads
    w_loads = c.w_loads
    s_loads = wn

    w_stage_bytes = bn * 128
    a_half_bytes = bm * 256
    a_stage_bytes = a_half_bytes if la == 1 else (2 * a_half_bytes)
    kgroup_kloop_bytes = w_stage_bytes + a_stage_bytes
    epi_wave_bytes = wm * wn * 1024
    kgroup_epi_bytes = gw * epi_wave_bytes
    kgroup_stride = max(kgroup_kloop_bytes, kgroup_epi_bytes)
    total_lds_bytes = kw * kgroup_stride
    assert total_lds_bytes <= 131072, f"LDS {total_lds_bytes} exceeds 128 KB for {c}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    mut_tag = ""
    if inject_race:
        mut_tag += f"_race{inject_race}"
    if drop_scale:
        mut_tag += "_dropscale"
    if drop_gate:
        mut_tag += "_dropgate"
    kname = f"glimmer_nvfp4_m16_v4_gated_{c.tag}{mut_tag}"

    # 14 preloaded dwords (p_x, p_gate, p_w, p_s, p_g, m_rows, n_cols, k_cols,
    # gate_row_bytes); p_y sits at dwords 14..15 (only read in epilogue).
    @f.flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_x",
        "p_gate",
        "p_w",
        "p_s",
        "p_g",
        "m_rows",
        "n_cols",
        "k_cols",
        "gate_row_bytes",
        force=preload,
    )
    def kernel(
        p_x: fx.Int64,
        p_gate: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_g: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        k_cols: fx.Int32,
        gate_row_bytes: fx.Int32,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))

        m_blocks = f.uniform_i32((m_rows + i32(bm - 1)) // i32(bm))
        n_blocks = f.uniform_i32((n_cols + i32(bn - 1)) // i32(bn))

        wg = f.uniform_i32(fx.block_idx.x)
        total_wgs = f.uniform_i32(m_blocks * n_blocks)
        xcd = wg % i32(_XCDS)
        intra = wg // i32(_XCDS)
        q_wgs = total_wgs // i32(_XCDS)
        r_wgs = total_wgs % i32(_XCDS)
        xcd_min = (xcd < r_wgs).select(xcd, r_wgs)
        remap = f.uniform_i32(xcd * q_wgs + xcd_min + intra)

        m_block = f.uniform_i32(remap % m_blocks)
        n_block = f.uniform_i32(remap // m_blocks)

        if n_block < n_blocks:
            if const_expr(kw > 1):
                k_wave = f.uniform_i32(wave // i32(gw))
                group_wave = f.uniform_i32(wave % i32(gw))
            else:
                k_wave = i32(0)
                group_wave = wave

            wave_m = f.uniform_i32(group_wave // i32(nw))
            wave_n = f.uniform_i32(group_wave % i32(nw))

            row0 = f.uniform_i32(m_block * i32(bm))
            col0 = f.uniform_i32(n_block * i32(bn))

            rem_m = m_rows - row0
            rem_m = (rem_m < i32(bm)).select(rem_m, i32(bm))
            rem_m = f.uniform_i32((rem_m > i32(0)).select(rem_m, i32(0)))
            rem_n = n_cols - col0
            rem_n = (rem_n < i32(bn)).select(rem_n, i32(bn))
            rem_n = f.uniform_i32((rem_n > i32(0)).select(rem_n, i32(0)))

            x_row_bytes = f.uniform_i32(k_cols << i32(1))
            w_row_bytes = f.uniform_i32(k_cols.shrui(i32(1)))
            s_row_bytes = f.uniform_i32(k_cols.shrui(i32(4)))
            g_stride_b = f.uniform_i32(gate_row_bytes)

            # Exact tight byte extent for strided `gate` (never reads past row rem_m-1).
            gate_nrec = (rem_m > i32(0)).select(
                i64(rem_m - i32(1)) * i64(g_stride_b) + i64(x_row_bytes), i64(0)
            )
            rsrc_x = f.make_rsrc(
                p_x + i64(row0) * i64(x_row_bytes),
                i64(rem_m) * i64(x_row_bytes),
            )
            rsrc_gate = f.make_rsrc(
                p_gate + i64(row0) * i64(g_stride_b),
                gate_nrec,
            )
            rsrc_w = f.make_rsrc(
                p_w + i64(col0) * i64(w_row_bytes),
                i64(rem_n) * i64(w_row_bytes),
            )
            rsrc_s = f.make_rsrc(
                p_s + i64(col0) * i64(s_row_bytes),
                i64(rem_n) * i64(s_row_bytes),
            )
            rsrc_g = f.make_rsrc(p_g, i64(4))
            rsrc_y = f.make_rsrc(
                p_y + i64(row0) * i64(n_cols) * i64(2),
                i64(rem_m) * i64(n_cols) * i64(2),
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem_base = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            lds_kgroup = f.uniform_i32(smem_base + k_wave * i32(kgroup_stride))
            lds_w_base = lds_kgroup
            lds_a_base = f.uniform_i32(lds_kgroup + i32(w_stage_bytes))

            oob = i32(_OOB_SENTINEL)
            ld_r8 = lane.shrui(i32(3))
            ld_c16 = lane & i32(7)

            w_voffs = []
            w_lds_wrs = []
            for t in range_constexpr(w_loads):
                r_loc = i32(t * gw * 8) + group_wave * i32(8) + ld_r8
                voff_raw = r_loc * w_row_bytes + ld_c16 * i32(16)
                w_voffs.append((r_loc < rem_n).select(voff_raw, oob))
                c_swz = _swiz_col16(fx, r_loc, ld_c16)
                w_lds_wrs.append(r_loc * i32(128) + c_swz * i32(16))

            a_voffs = []
            g_voffs = []
            a_lds_wrs = []
            for t in range_constexpr(a_half_loads):
                u = (i32(t * gw) + group_wave) * i32(8) + ld_r8
                panel = u // i32(bm)
                r_loc = u % i32(bm)
                voff_a = r_loc * x_row_bytes + panel * i32(128) + ld_c16 * i32(16)
                voff_g = r_loc * g_stride_b + panel * i32(128) + ld_c16 * i32(16)
                a_voffs.append((r_loc < rem_m).select(voff_a, oob))
                g_voffs.append((r_loc < rem_m).select(voff_g, oob))
                c_swz = _swiz_a_col16(fx, r_loc, ld_c16)
                a_lds_wrs.append((panel * i32(bm) + r_loc) * i32(128) + c_swz * i32(16))

            s_r = lane.shrui(i32(2))
            s_dw = lane & i32(3)
            s_voffs = []
            for b in range_constexpr(wn):
                r_n = wave_n * i32(wn * 16) + i32(b * 16) + s_r
                voff_raw = r_n * s_row_bytes + s_dw * i32(4)
                s_voffs.append((r_n < rem_n).select(voff_raw, oob))

            col = lane & i32(15)
            part = lane.shrui(i32(4))
            s_bperm0 = (col * i32(4) + part.shrui(i32(1))) << i32(2)
            s_bperm1 = (col * i32(4) + i32(2) + part.shrui(i32(1))) << i32(2)
            s_shift = (part & i32(1)) << i32(4)

            w_rd_h0 = []
            w_rd_h1 = []
            for b in range_constexpr(wn):
                r_n = wave_n * i32(wn * 16) + i32(b * 16) + col
                c0 = _swiz_col16(fx, r_n, part)
                c1 = _swiz_col16(fx, r_n, part + i32(4))
                w_rd_h0.append(r_n * i32(128) + c0 * i32(16))
                w_rd_h1.append(r_n * i32(128) + c1 * i32(16))

            a_panel = part.shrui(i32(1))
            a_cbase = (part & i32(1)) << i32(2)
            a_rd_offs = []
            for s_idx in range_constexpr(4):
                c_orig = a_cbase + i32(s_idx)
                sub = []
                for mi in range_constexpr(wm):
                    r_m = wave_m * i32(wm * 16) + i32(mi * 16) + col
                    c_swz = _swiz_a_col16(fx, r_m, c_orig)
                    sub.append((a_panel * i32(bm) + r_m) * i32(128) + c_swz * i32(16))
                a_rd_offs.append(sub)

            one_f32 = fx.as_ir_value(f32(1.0))
            neg_log2e = f32(-1.4426950408889634)
            one_val = f32(1.0)
            mask_hi = i32(-65536)

            def load_w_vgpr(blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(128))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                return [
                    f.buf_load_v4i32(
                        rsrc_w,
                        w_voffs[t] if valid is None else valid.select(w_voffs[t], oob),
                        soff_eff,
                        c.weight_cache,
                    )
                    for t in range_constexpr(w_loads)
                ]

            def load_s_vgpr(blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(16))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                return [
                    f.buf_load_i32(
                        rsrc_s,
                        s_voffs[b] if valid is None else valid.select(s_voffs[b], oob),
                        soff_eff,
                        0,
                    )
                    for b in range_constexpr(s_loads)
                ]

            def load_a_half_vgpr(ah: int, blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(512) + i32(ah * 256))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                return [
                    f.buf_load_v4i32(
                        rsrc_x,
                        a_voffs[t] if valid is None else valid.select(a_voffs[t], oob),
                        soff_eff,
                        0,
                    )
                    for t in range_constexpr(a_half_loads)
                ]

            def load_gate_half_vgpr(ah: int, blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(512) + i32(ah * 256))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                return [
                    f.buf_load_v4i32(
                        rsrc_gate,
                        g_voffs[t] if valid is None else valid.select(g_voffs[t], oob),
                        soff_eff,
                        0,
                    )
                    for t in range_constexpr(a_half_loads)
                ]

            def apply_gate_half_vgpr(a_regs, g_regs):
                if const_expr(drop_gate):
                    return a_regs
                out = []
                for t in range_constexpr(a_half_loads):
                    av = Vec(a_regs[t])
                    gv = Vec(g_regs[t])
                    dwords = []
                    for d in range_constexpr(4):
                        ar = i32(av[d])
                        gr = i32(gv[d])
                        # Explicit scalar VOP2 `v_mul_f32` / `v_add_f32` so no
                        # LLVM version can pack gate ops into `v_pk_{mul,add}_f32`
                        # with SGPR/1.0 `op_sel_hi` or hit GFX950 MFMA+v_pk errata.
                        glo = f32(f.llvm.bitcast(T.f32, fx.as_ir_value(gr << i32(16))))
                        ghi = f32(
                            f.llvm.bitcast(T.f32, fx.as_ir_value(gr & mask_hi))
                        )
                        e0 = f32(
                            fx.rocdl.exp2(
                                T.f32, fx.as_ir_value(f.scalar_mul_neg_log2e(glo))
                            )
                        )
                        e1 = f32(
                            fx.rocdl.exp2(
                                T.f32, fx.as_ir_value(f.scalar_mul_neg_log2e(ghi))
                            )
                        )
                        w0 = f32(
                            f.llvm.call_intrinsic(
                                T.f32,
                                "llvm.amdgcn.rcp.f32",
                                [fx.as_ir_value(f.scalar_add_one(e0))],
                                [],
                                [],
                            )
                        )
                        w1 = f32(
                            f.llvm.call_intrinsic(
                                T.f32,
                                "llvm.amdgcn.rcp.f32",
                                [fx.as_ir_value(f.scalar_add_one(e1))],
                                [],
                                [],
                            )
                        )
                        # Match Triton apply_packed_gate: round sigmoid(gate) to BF16
                        # before BF16 multiplication with value.
                        wpk = f.pk_bf16(w0, w1)
                        w0_bf = f32(
                            f.llvm.bitcast(T.f32, fx.as_ir_value(wpk << i32(16)))
                        )
                        w1_bf = f32(
                            f.llvm.bitcast(T.f32, fx.as_ir_value(wpk & mask_hi))
                        )
                        x0 = f32(f.llvm.bitcast(T.f32, fx.as_ir_value(ar << i32(16))))
                        x1 = f32(
                            f.llvm.bitcast(T.f32, fx.as_ir_value(ar & mask_hi))
                        )
                        dwords.append(
                            f.pk_bf16(
                                f.scalar_mul_f32(x0, w0_bf),
                                f.scalar_mul_f32(x1, w1_bf),
                            )
                        )
                    out.append(fx.as_ir_value(Vec.from_elements(dwords, i32)))
                return out

            def store_w_lds(w_regs):
                for t in range_constexpr(w_loads):
                    f.lds_write_v4i32(w_regs[t], lds_w_base, w_lds_wrs[t])

            def store_a_half_lds(a_regs, lds_slot: int):
                base_ah = f.uniform_i32(lds_a_base + i32(lds_slot * a_half_bytes))
                for t in range_constexpr(a_half_loads):
                    f.lds_write_v4i32(a_regs[t], base_ah, a_lds_wrs[t])

            def sync_kgroup():
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(inject_race != 1):
                    if const_expr(gw > 1):
                        fx.rocdl.s_barrier()
                    else:
                        fx.rocdl.wave_barrier()

            def _decode_lo_f32(sw_i32):
                """Decode one E4M3FN scale byte strictly into LO slot 0 (`[0]`).

                Avoids extracting HI slot 1 (`[1]`) of `v_cvt_scalef32_pk_f32_fp8`,
                which triggers the GFX950 `v_pk_mul_f32 ..., op_sel:[0,1]`
                (`hasPkF32InvalidOpSel`) silicon erratum under unpatched LLVM 23.
                """
                v2 = Vec(
                    fx.rocdl.cvt_scalef32_pk_f32_fp8(
                        T.vec(2, T.f32), fx.as_ir_value(sw_i32), one_f32, False
                    )
                )
                return f32(v2[0])

            def decode_scales(s_regs):
                sc_h0, sc_h1 = [], []
                for b in range_constexpr(wn):
                    if const_expr(drop_scale):
                        sc_h0.append((f32(1.0), f32(1.0)))
                        sc_h1.append((f32(1.0), f32(1.0)))
                    else:
                        sw0 = f.ds_bpermute(s_bperm0, s_regs[b]).shrui(s_shift)
                        sw1 = f.ds_bpermute(s_bperm1, s_regs[b]).shrui(s_shift)
                        sc_h0.append(
                            (_decode_lo_f32(sw0), _decode_lo_f32(sw0.shrui(i32(8))))
                        )
                        sc_h1.append(
                            (_decode_lo_f32(sw1), _decode_lo_f32(sw1.shrui(i32(8))))
                        )
                return sc_h0, sc_h1

            def read_w_half(half_idx: int):
                offs = w_rd_h0 if half_idx == 0 else w_rd_h1
                return [
                    f.lds_read_v4i32(lds_w_base, offs[b]) for b in range_constexpr(wn)
                ]

            def compute_half(lds_slot: int, w_h_regs, sc_h_list, accs):
                base_ah = f.uniform_i32(lds_a_base + i32(lds_slot * a_half_bytes))
                out = list(accs)
                for s_idx in range_constexpr(4):
                    a_bf = [
                        f.lds_read_bf16x8(base_ah, a_rd_offs[s_idx][mi])
                        for mi in range_constexpr(wm)
                    ]
                    sb_idx = s_idx // 2
                    b_bfs = []
                    for b in range_constexpr(wn):
                        word = fx.as_ir_value(i32(Vec(w_h_regs[b])[s_idx]))
                        sf = sc_h_list[b][sb_idx]
                        s2 = Vec(f.pair_f32(sf, sf))
                        bf_dwords = []
                        for sel in range_constexpr(4):
                            fp4_p = Vec(
                                fx.rocdl.cvt_scalef32_pk_f32_fp4(
                                    T.vec(2, T.f32), word, one_f32, sel
                                )
                            )
                            # Place `s2` on LEFT (`src0`) + LO-only `sf` ->
                            # `op_sel:[0,0]` always (0 `hasPkF32InvalidOpSel`!).
                            scaled = s2 * fp4_p
                            bf_dwords.append(f.pk_bf16(scaled[0], scaled[1]))
                        b_bfs.append(
                            f.llvm.bitcast(
                                T.vec(8, T.bf16),
                                fx.as_ir_value(Vec.from_elements(bf_dwords, i32)),
                            )
                        )
                    fx.rocdl.s_setprio(1)
                    for mi in range_constexpr(wm):
                        for b in range_constexpr(wn):
                            idx = mi * wn + b
                            out[idx] = f.mfma_bf16_16x16x32(
                                b_bfs[b], a_bf[mi], out[idx]
                            )
                    fx.rocdl.s_setprio(0)
                return out

            total_blocks = f.uniform_i32(k_cols.shrui(i32(8)))
            base_cnt = f.uniform_i32(total_blocks // i32(kw))
            rem_blk = f.uniform_i32(total_blocks % i32(kw))
            start_blk = f.uniform_i32(
                k_wave * base_cnt + (k_wave < rem_blk).select(k_wave, rem_blk)
            )
            cnt_blk = f.uniform_i32(
                base_cnt + (k_wave < rem_blk).select(i32(1), i32(0))
            )

            need_wg_sync = (kw > 1) and (gw > 1)
            if const_expr(need_wg_sync):
                wg_max_cnt = f.uniform_i32(
                    base_cnt + (rem_blk > i32(0)).select(i32(1), i32(0))
                )
                has_last = cnt_blk == wg_max_cnt
            else:
                wg_max_cnt = cnt_blk
                has_last = None

            n_acc = wm * wn
            zero_acc = fx.as_ir_value(Vec.filled(4, 0.0, f32))
            init_accs = [zero_acc] * n_acc

            if const_expr(la == 1):
                def run_blk_la1(
                    blk_i32,
                    has_next: bool,
                    next_blk_i32,
                    cur_w,
                    cur_s,
                    cur_a0,
                    cur_g0,
                    accs,
                    *,
                    valid_cur=None,
                    valid_next=None,
                ):
                    a1_regs = load_a_half_vgpr(1, blk_i32, valid=valid_cur)
                    g1_regs = load_gate_half_vgpr(1, blk_i32, valid=valid_cur)
                    fx.rocdl.sched_barrier(0)
                    store_w_lds(cur_w)
                    store_a_half_lds(apply_gate_half_vgpr(cur_a0, cur_g0), 0)
                    sync_kgroup()

                    w_h0 = read_w_half(0)
                    sc_h0, sc_h1 = decode_scales(cur_s)

                    if const_expr(has_next):
                        nxt_w = load_w_vgpr(next_blk_i32, valid=valid_next)
                        nxt_s = load_s_vgpr(next_blk_i32, valid=valid_next)
                        fx.rocdl.sched_barrier(0)
                    else:
                        nxt_w, nxt_s = cur_w, cur_s

                    accs = compute_half(0, w_h0, sc_h0, accs)

                    sync_kgroup()
                    store_a_half_lds(apply_gate_half_vgpr(a1_regs, g1_regs), 0)
                    sync_kgroup()

                    w_h1 = read_w_half(1)
                    if const_expr(has_next):
                        nxt_a0 = load_a_half_vgpr(0, next_blk_i32, valid=valid_next)
                        nxt_g0 = load_gate_half_vgpr(0, next_blk_i32, valid=valid_next)
                        fx.rocdl.sched_barrier(0)
                    else:
                        nxt_a0, nxt_g0 = cur_a0, cur_g0

                    accs = compute_half(0, w_h1, sc_h1, accs)
                    if const_expr(has_next):
                        sync_kgroup()
                    return accs, nxt_w, nxt_s, nxt_a0, nxt_g0

                def _pack1(a_l, w_l, s_l, a0_l, g0_l):
                    return [
                        fx.as_ir_value(v) for v in (*a_l, *w_l, *s_l, *a0_l, *g0_l)
                    ]

                def _unpack1(vals):
                    off = 0
                    a_l = vals[off : off + n_acc]
                    off += n_acc
                    w_l = vals[off : off + w_loads]
                    off += w_loads
                    s_l = [i32(v) for v in vals[off : off + s_loads]]
                    off += s_loads
                    a0_l = vals[off : off + a_half_loads]
                    off += a_half_loads
                    g0_l = vals[off : off + a_half_loads]
                    return a_l, w_l, s_l, a0_l, g0_l

                w_p0 = load_w_vgpr(start_blk)
                s_p0 = load_s_vgpr(start_blk)
                a0_p0 = load_a_half_vgpr(0, start_blk)
                g0_p0 = load_gate_half_vgpr(0, start_blk)
                fx.rocdl.sched_barrier(0)

                raw_main = (
                    (wg_max_cnt - i32(2))
                    if const_expr(need_wg_sync)
                    else (wg_max_cnt - i32(1))
                )
                main_iters = f.uniform_i32((raw_main > i32(0)).select(raw_main, i32(0)))
                idx_ty = f.IndexType.get()
                lb = arith.ConstantOp(idx_ty, 0).result
                ub = arith.IndexCastOp(idx_ty, fx.as_ir_value(main_iters)).result
                step = arith.ConstantOp(idx_ty, 1).result
                loop = scf.ForOp(
                    lb, ub, step, _pack1(init_accs, w_p0, s_p0, a0_p0, g0_p0)
                )
                with f.InsertionPoint(loop.body):
                    iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                    b0 = f.uniform_i32(start_blk + iv)
                    c_acc, c_w, c_s, c_a0, c_g0 = _unpack1(list(loop.inner_iter_args))
                    c_acc, c_w, c_s, c_a0, c_g0 = run_blk_la1(
                        b0, True, b0 + i32(1), c_w, c_s, c_a0, c_g0, c_acc
                    )
                    scf.YieldOp(_pack1(c_acc, c_w, c_s, c_a0, c_g0))

                fin_acc, fin_w, fin_s, fin_a0, fin_g0 = _unpack1(list(loop.results))
                tail_blk = f.uniform_i32(start_blk + main_iters)
                if const_expr(not need_wg_sync):
                    fin_acc, _, _, _, _ = run_blk_la1(
                        tail_blk,
                        False,
                        tail_blk + i32(1),
                        fin_w,
                        fin_s,
                        fin_a0,
                        fin_g0,
                        fin_acc,
                    )
                else:
                    rem_it = f.uniform_i32(wg_max_cnt - main_iters)
                    cond2 = rem_it == i32(2)
                    if2 = scf.IfOp(
                        fx.as_ir_value(cond2),
                        [fx.as_ir_value(v).type for v in fin_acc],
                        has_else=True,
                    )
                    with f.InsertionPoint(if2.then_block):
                        a1, w1, s1, a01, g01 = run_blk_la1(
                            tail_blk,
                            True,
                            tail_blk + i32(1),
                            fin_w,
                            fin_s,
                            fin_a0,
                            fin_g0,
                            fin_acc,
                            valid_next=has_last,
                        )
                        a2, _, _, _, _ = run_blk_la1(
                            tail_blk + i32(1),
                            False,
                            tail_blk + i32(2),
                            w1,
                            s1,
                            a01,
                            g01,
                            a1,
                            valid_cur=has_last,
                        )
                        scf.YieldOp([fx.as_ir_value(v) for v in a2])
                    with f.InsertionPoint(if2.else_block):
                        a1, _, _, _, _ = run_blk_la1(
                            tail_blk,
                            False,
                            tail_blk + i32(1),
                            fin_w,
                            fin_s,
                            fin_a0,
                            fin_g0,
                            fin_acc,
                        )
                        scf.YieldOp([fx.as_ir_value(v) for v in a1])
                    fin_acc = list(if2.results)
            else:
                def load_full_slot(blk_i32, valid=None):
                    a0_r = load_a_half_vgpr(0, blk_i32, valid=valid)
                    g0_r = load_gate_half_vgpr(0, blk_i32, valid=valid)
                    a1_r = load_a_half_vgpr(1, blk_i32, valid=valid)
                    g1_r = load_gate_half_vgpr(1, blk_i32, valid=valid)
                    s_r_l = load_s_vgpr(blk_i32, valid=valid)
                    w_r = load_w_vgpr(blk_i32, valid=valid)
                    return w_r, s_r_l, a0_r, g0_r, a1_r, g1_r

                def compute_full_slot(sl, accs, need_post_sync: bool):
                    w_r, s_r_l, a0_r, g0_r, a1_r, g1_r = sl
                    store_w_lds(w_r)
                    store_a_half_lds(apply_gate_half_vgpr(a0_r, g0_r), 0)
                    store_a_half_lds(apply_gate_half_vgpr(a1_r, g1_r), 1)
                    sync_kgroup()

                    w_h0 = read_w_half(0)
                    w_h1 = read_w_half(1)
                    sc_h0, sc_h1 = decode_scales(s_r_l)
                    accs = compute_half(0, w_h0, sc_h0, accs)
                    accs = compute_half(1, w_h1, sc_h1, accs)
                    if const_expr(need_post_sync):
                        sync_kgroup()
                    return accs

                def _pack_slot(sl):
                    w_r, s_r_l, a0_r, g0_r, a1_r, g1_r = sl
                    return [
                        fx.as_ir_value(v)
                        for v in (*w_r, *s_r_l, *a0_r, *g0_r, *a1_r, *g1_r)
                    ]

                def _unpack_slot(vals, off):
                    w_r = vals[off : off + w_loads]
                    off += w_loads
                    s_r_l = [i32(v) for v in vals[off : off + s_loads]]
                    off += s_loads
                    a0_r = vals[off : off + a_half_loads]
                    off += a_half_loads
                    g0_r = vals[off : off + a_half_loads]
                    off += a_half_loads
                    a1_r = vals[off : off + a_half_loads]
                    off += a_half_loads
                    g1_r = vals[off : off + a_half_loads]
                    off += a_half_loads
                    return (w_r, s_r_l, a0_r, g0_r, a1_r, g1_r), off

                def _pack_ring(a_l, slots):
                    flat = [fx.as_ir_value(v) for v in a_l]
                    for sl in slots:
                        flat.extend(_pack_slot(sl))
                    return flat

                def _unpack_ring(vals):
                    a_l = vals[:n_acc]
                    off = n_acc
                    slots = []
                    for _ in range_constexpr(la):
                        sl, off = _unpack_slot(vals, off)
                        slots.append(sl)
                    return a_l, slots

                end_blk = f.uniform_i32(start_blk + cnt_blk)
                pro_slots = []
                for s_i in range_constexpr(la):
                    b_s = f.uniform_i32(start_blk + i32(s_i))
                    if const_expr(need_wg_sync):
                        v_s = b_s < end_blk
                        pro_slots.append(load_full_slot(b_s, valid=v_s))
                    else:
                        pro_slots.append(load_full_slot(b_s))
                    fx.rocdl.sched_barrier(0)

                reserve_tail = (la + 1) if need_wg_sync else la
                raw_avail = wg_max_cnt - i32(reserve_tail)
                avail = f.uniform_i32((raw_avail > i32(0)).select(raw_avail, i32(0)))
                n_iters = f.uniform_i32(avail // i32(la))

                idx_ty = f.IndexType.get()
                lb = arith.ConstantOp(idx_ty, 0).result
                ub = arith.IndexCastOp(idx_ty, fx.as_ir_value(n_iters)).result
                step = arith.ConstantOp(idx_ty, 1).result
                loop = scf.ForOp(lb, ub, step, _pack_ring(init_accs, pro_slots))
                with f.InsertionPoint(loop.body):
                    iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                    b0 = f.uniform_i32(start_blk + iv * i32(la))
                    c_acc, c_slots = _unpack_ring(list(loop.inner_iter_args))
                    next_slots = []
                    for r in range_constexpr(la):
                        c_acc = compute_full_slot(c_slots[r], c_acc, True)
                        fx.rocdl.sched_barrier(0)
                        nxt_sl = load_full_slot(f.uniform_i32(b0 + i32(la + r)))
                        fx.rocdl.sched_barrier(0)
                        next_slots.append(nxt_sl)
                    scf.YieldOp(_pack_ring(c_acc, next_slots))

                fin_acc, fin_slots = _unpack_ring(list(loop.results))

                blk_tail = f.uniform_i32(start_blk + n_iters * i32(la))
                rem_total = f.uniform_i32(wg_max_cnt - n_iters * i32(la))
                extra_cnt = f.uniform_i32(rem_total - i32(la))

                max_extra = la if need_wg_sync else (la - 1)
                ring_cur = list(fin_slots)
                for e_i in range_constexpr(max_extra):
                    cond_e = extra_cnt > i32(e_i)
                    state_in = _pack_ring(fin_acc, ring_cur)
                    res_tys = [v.type for v in state_in]
                    if_e = scf.IfOp(fx.as_ir_value(cond_e), res_tys, has_else=True)
                    with f.InsertionPoint(if_e.then_block):
                        acc_step = compute_full_slot(ring_cur[0], fin_acc, True)
                        fx.rocdl.sched_barrier(0)
                        b_new = f.uniform_i32(blk_tail + i32(la + e_i))
                        if const_expr(need_wg_sync):
                            v_new = b_new < end_blk
                            sl_new = load_full_slot(b_new, valid=v_new)
                        else:
                            sl_new = load_full_slot(b_new)
                        fx.rocdl.sched_barrier(0)
                        scf.YieldOp(_pack_ring(acc_step, [*ring_cur[1:], sl_new]))
                    with f.InsertionPoint(if_e.else_block):
                        scf.YieldOp(state_in)
                    fin_acc, ring_cur = _unpack_ring(list(if_e.results))

                for d_i in range_constexpr(la):
                    fin_acc = compute_full_slot(ring_cur[d_i], fin_acc, d_i < (la - 1))

            def emit_stores(acc_list):
                g_scale = f.buf_load_f32(rsrc_g, i32(0), i32(0), 0)
                for mi in range_constexpr(wm):
                    m_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col
                    if m_loc < rem_m:
                        for b in range_constexpr(wn):
                            n_loc = wave_n * i32(wn * 16) + i32(b * 16) + part * i32(4)
                            vv = Vec(acc_list[mi * wn + b])
                            fv0, fv1, fv2, fv3 = (
                                f32(vv[0]),
                                f32(vv[1]),
                                f32(vv[2]),
                                f32(vv[3]),
                            )
                            bf_p0 = f.pk_bf16(fv0 * g_scale, fv1 * g_scale)
                            bf_p1 = f.pk_bf16(fv2 * g_scale, fv3 * g_scale)
                            st_off = (m_loc * n_cols + col0 + n_loc) * i32(2)
                            if n_loc + i32(4) <= rem_n:
                                v2w = Vec.from_elements([bf_p0, bf_p1], i32)
                                f.buf_store_v2i32(v2w, rsrc_y, st_off, i32(0))
                            elif n_loc + i32(2) <= rem_n:
                                f.buf_store_i32(bf_p0, rsrc_y, st_off, i32(0))
                                if n_loc + i32(3) <= rem_n:
                                    f.buf_store_i16(
                                        f.bf16_i16(fv2 * g_scale),
                                        rsrc_y,
                                        st_off + i32(4),
                                        i32(0),
                                    )
                            elif n_loc < rem_n:
                                f.buf_store_i16(
                                    f.bf16_i16(fv0 * g_scale),
                                    rsrc_y,
                                    st_off,
                                    i32(0),
                                )

            if const_expr(kw == 1):
                emit_stores(fin_acc)
            else:
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.rocdl.s_barrier()
                lane16 = lane * i32(16)
                own_epi_base = f.uniform_i32(
                    lds_kgroup + group_wave * i32(epi_wave_bytes)
                )
                for idx in range_constexpr(n_acc):
                    f.lds_write_v4f32(
                        fin_acc[idx], own_epi_base + i32(idx * 1024), lane16
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(inject_race != 2):
                    fx.rocdl.s_barrier()

                if k_wave == i32(0):
                    red_accs = []
                    for idx in range_constexpr(n_acc):
                        acc_sum = fin_acc[idx]
                        for c_k in range_constexpr(1, kw):
                            src_base = f.uniform_i32(
                                smem_base
                                + i32(c_k * kgroup_stride)
                                + group_wave * i32(epi_wave_bytes)
                                + i32(idx * 1024)
                            )
                            other = f.lds_read_v4f32(src_base, lane16)
                            acc_sum = arith.AddFOp(acc_sum, other).result
                        red_accs.append(acc_sum)
                    emit_stores(red_accs)

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_gate: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_g: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        k_cols: fx.Int32,
        gate_row_bytes: fx.Int32,
        p_y: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x=p_x,
            p_gate=p_gate,
            p_w=p_w,
            p_s=p_s,
            p_g=p_g,
            m_rows=m_rows,
            n_cols=n_cols,
            k_cols=k_cols,
            gate_row_bytes=gate_row_bytes,
            p_y=p_y,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)
# ---------------------------------------------------------------------------


def nvfp4_w4a16_m16_v4(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    *,
    config: NvFp4M16V4Config | None = None,
    inject_race: int = 0,
    drop_scale: bool = False,
) -> torch.Tensor:
    """Execute 100% native 1-pass `dma == 0` FlyDSL gfx950 NVFP4 v4 GEMM (`M=1..32`)."""
    m, k = x.shape
    n = w.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0 or n == 0:
        return y
    assert 1 <= m <= 32, f"nvfp4_w4a16_m16_v4 supports 1 <= M <= 32, got M={m}"
    assert k % _BLOCK_K == 0 and n % 2 == 0
    if not x.is_contiguous() or x.data_ptr() % 16 != 0:
        x = x.contiguous()
        if x.data_ptr() % 16 != 0:
            x = x.clone()
    scales = s.view(torch.uint8)
    total_blocks = k // _BLOCK_K
    c = (
        _clamp_cfg_for_k(config, total_blocks)
        if config is not None
        else pick_nvfp4_m16_v4_config(m, n, k)
    )
    assert c is not None
    m_blocks = -(-m // c.bm)
    n_blocks = -(-n // c.bn)
    grid = m_blocks * n_blocks

    _run(
        build_nvfp4_m16_v4_gemm(
            c,
            preload=preload_enabled(),
            inject_race=inject_race,
            drop_scale=drop_scale,
        ),
        x.data_ptr(),
        w.data_ptr(),
        scales.data_ptr(),
        g.data_ptr(),
        y.data_ptr(),
        m,
        n,
        k,
        n_blocks,
        grid,
        device=x.device,
    )
    return y


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def warm_up_all_glimmer_shapes(
    device: torch.device | str = "cuda",
    *,
    shapes: tuple[tuple[int, int], ...] = GLIMMER_NVFP4_SHAPES,
    rows: tuple[int, ...] = V4_WARMUP_ROWS,
    include_sweep: bool = False,
) -> int:
    """Precompile every distinct Deliverable 2A v4 kernel (0 late JIT)."""
    configs: dict[NvFp4M16V4Config, tuple[int, int]] = {}
    if include_sweep:
        for c in ALL_SWEEP_CONFIGS:
            k_min = max(_BLOCK_K, c.kw * c.la * _BLOCK_K)
            configs[c] = (c.bm, k_min)
    else:
        for n, k in shapes:
            if k % _BLOCK_K != 0 or n % 2 != 0:
                continue
            for m in rows:
                c = pick_nvfp4_m16_v4_config(m, n, k)
                if c is not None and c not in configs:
                    configs[c] = (m, k)

    for c, (m, k) in sorted(
        configs.items(),
        key=lambda kv: (
            kv[0].bm,
            kv[0].bn,
            kv[0].mw,
            kv[0].nw,
            kv[0].kw,
            kv[0].la,
            kv[0].weight_cache,
        ),
    ):
        n_dummy = c.bn
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        w = torch.zeros((n_dummy, k // 2), dtype=torch.uint8, device=device)
        s = torch.zeros((n_dummy, k // 16), dtype=torch.uint8, device=device)
        g = torch.ones((1,), dtype=torch.float32, device=device)
        nvfp4_w4a16_m16_v4(x, w, s, g, config=c)
    return len(configs)


def warm_up_nvfp4_m16_v4(model: torch.nn.Module) -> int:
    """Walk loaded model modules and precompile active Deliverable 2A NVFP4 layers."""
    if not envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4 or not _on_gfx950():
        return 0
    from vllm.models.muse_glimmer.amd.nvfp4 import _GlimmerNvFp4Kernel

    shapes: set[tuple[int, int]] = set()
    device: torch.device | None = None
    for mod in model.modules():
        kernel = getattr(getattr(mod, "quant_method", None), "kernel", None)
        if not isinstance(kernel, _GlimmerNvFp4Kernel):
            continue
        w = getattr(mod, "weight", None)
        if w is None or not w.is_cuda or w.ndim != 2:
            continue
        n, k_bytes = w.shape
        k = k_bytes * 2
        if k % _BLOCK_K != 0 or n % 2 != 0:
            continue
        shapes.add((n, k))
        device = w.device

    if not shapes or device is None:
        return 0
    return warm_up_all_glimmer_shapes(
        device,
        shapes=tuple(sorted(shapes)),
        rows=V4_WARMUP_ROWS,
    )


def nvfp4_w4a16_m16_v4_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    *,
    config: NvFp4M16V4Config | None = None,
    inject_race: int = 0,
    drop_scale: bool = False,
    drop_gate: bool = False,
) -> torch.Tensor:
    """Execute 1-pass `dma == 0` fused `apply_packed_gate` + NVFP4 v4 GEMM."""
    m, k = x.shape
    n = w.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0 or n == 0:
        return y
    assert 1 <= m <= 32, f"nvfp4_w4a16_m16_v4_gated supports 1 <= M <= 32, got M={m}"
    assert gate.shape == x.shape and gate.dtype == torch.bfloat16
    assert k % _BLOCK_K == 0 and n % 2 == 0
    if not x.is_contiguous() or x.data_ptr() % 16 != 0:
        x = x.contiguous()
        if x.data_ptr() % 16 != 0:
            x = x.clone()
    if (
        gate.stride(-1) != 1
        or gate.data_ptr() % 16 != 0
        or (gate.stride(0) * 2) % 16 != 0
    ):
        gate = gate.contiguous()
        if gate.data_ptr() % 16 != 0:
            gate = gate.clone()
    scales = s.view(torch.uint8)
    total_blocks = k // _BLOCK_K
    c = (
        _clamp_cfg_for_k(config, total_blocks)
        if config is not None
        else pick_nvfp4_m16_v4_gated_config(m, n, k)
    )
    assert c is not None
    m_blocks = -(-m // c.bm)
    n_blocks = -(-n // c.bn)
    grid = m_blocks * n_blocks

    _run(
        build_nvfp4_m16_v4_gated_gemm(
            c,
            preload=preload_enabled(),
            inject_race=inject_race,
            drop_scale=drop_scale,
            drop_gate=drop_gate,
        ),
        x.data_ptr(),
        gate.data_ptr(),
        w.data_ptr(),
        scales.data_ptr(),
        g.data_ptr(),
        m,
        n,
        k,
        gate.stride(0) * 2,
        y.data_ptr(),
        grid,
        device=x.device,
    )
    return y


def warm_up_nvfp4_m16_v4_gated(model: torch.nn.Module) -> int:
    """Precompile active fused-gate `o_proj` NVFP4 v4 kernels (0 late JIT)."""
    if not envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ or not _on_gfx950():
        return 0
    from vllm.models.muse_glimmer.amd.nvfp4 import _GlimmerNvFp4Kernel

    shapes: set[tuple[int, int]] = set()
    device: torch.device | None = None
    for mod in model.modules():
        o_proj = getattr(mod, "o_proj", None)
        if o_proj is None:
            continue
        kernel = getattr(getattr(o_proj, "quant_method", None), "kernel", None)
        if not isinstance(kernel, _GlimmerNvFp4Kernel):
            continue
        if not bool(getattr(o_proj, "is_w4a16_nvfp4", False)):
            continue
        w = getattr(o_proj, "weight", None)
        if w is None or not w.is_cuda or w.ndim != 2:
            continue
        n, k_bytes = w.shape
        k = k_bytes * 2
        if k % _BLOCK_K != 0 or n % 2 != 0:
            continue
        shapes.add((n, k))
        device = w.device

    if not shapes or device is None:
        return 0
    configs: dict[NvFp4M16V4Config, tuple[int, int]] = {}
    for n, k in sorted(shapes):
        for m in V4_GATED_WARMUP_ROWS:
            c = pick_nvfp4_m16_v4_gated_config(m, n, k)
            if c is not None and c not in configs:
                configs[c] = (m, k)
    for c, (m, k) in sorted(
        configs.items(),
        key=lambda kv: (
            kv[0].bm,
            kv[0].bn,
            kv[0].mw,
            kv[0].nw,
            kv[0].kw,
            kv[0].la,
            kv[0].weight_cache,
        ),
    ):
        n_dummy = c.bn
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        gate = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        w = torch.zeros((n_dummy, k // 2), dtype=torch.uint8, device=device)
        s = torch.zeros((n_dummy, k // 16), dtype=torch.uint8, device=device)
        g = torch.ones((1,), dtype=torch.float32, device=device)
        nvfp4_w4a16_m16_v4_gated(x, gate, w, s, g, config=c)
    return len(configs)
