# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950, MI355X) Direct-NVFP4 W4A16 Mid-M GEMM.

Targets the MI355X FP4 mid-batch regime (`M = 33..512`, especially `c4 K=12`
`M=52`, `c16` `M=128`, `c32 K=7` `M=256`, `c64 K=5` `M=384`, and `M=512`)
where `nvfp4_m16_v4` (`M <= 32`) falls back to cached-weight BF16 `rocBLAS`
(`Cijk_BBS` + `PostGSU4/8`), burning ~4.2 ms/step in target `QKV + O` plus
~3.2 ms/step in DFlash2 NVFP4 drafter linears.

Lossless NVFP4 W4A16 math:
  * Exact OCP E2M1 FP4 weights x exact OCP E4M3FN block-16 scales -> BF16 in
    registers -> `v_mfma_f32_16x16x32_bf16` -> FP32 global scale `g` applied
    once in epilogue before RNE BF16 cast. ZERO FP8 activation quantization,
    ZERO accuracy loss vs cached BF16 `torch.addmm`.

Two genuinely distinct structural CDNA4 (`gfx950`) kernel families:
  1. **Family A (`s2`, 4-wave `1x4w`):** Load-time MFMA-preshuffled NVFP4
     weights & packed block-16 scales (`0` W-LDS, `0` `ds_bpermute`, `0`
     `buffer_load_ushort`, 100%-coalesced 1024 B `W` + 256 B `S` streams) +
     2-stage Async-G2S DMA `A` ring (`raw_ptr_buffer_load_async_lds` +
     bracketed `s_waitcnt(vmcnt=0, lgkmcnt=0); s_barrier()` for CDNA4
     out-of-order multi-pipe VMEM safety; ONLY 1 `s_barrier` per `BK=128`
     half-step) + double-buffered `b_bf[0]/b_bf[1]` VALU/MFMA interleaving
     (`wm=4` and high-reuse `wm=8` `128x64` / `128x128` at 1.5 VALU ops/MFMA!).
  2. **Family B (`pp8`, 8-wave `2x4w`):** True CDNA4 disjoint-half ping-pong
     (`wave_m=0` vs `wave_m=1` own strictly disjoint 16/32 KiB `A` LDS halves,
     staggered by 1 `s_barrier` so `s_setprio(1)` interleaved MFMA+VALU bursts
     overlap 100% with peer VMEM/DMA/DS traffic; `64x128`, `128x128`,
     `128x256`).
  3. **Deterministic 0-LDS 64-bit Split-K Reduce (`sk in {2, 4}`):** Fixed-order
     `0..sk-1` FP32 sum + global scale `g` + RNE BF16 store (zero atomics ->
     20/20 bit-exact HIP-graph replay determinism).

Pointer-only FlyDSL 0.5.5 ABI:
  * ZERO `mark_shape_dynamic(0)`, mandatory `_run_compiled` dispatch
    (`0` retraces), 13 kernarg dwords (`<= 14` CDNA4 user SGPR preload limit).
  * Runtime `(M, N, K)` -> one compiled `.hsaco` per tile preset serves all
    Glimmer shapes with `K % 256 == 0` and `N >= 2`.
"""

from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace

import torch

from vllm import envs
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)
from vllm.platforms import current_platform

_BLOCK_K = 256  # 2 x 128-K halves = 16 block-16 scales (4 B/lane packed in s_shuf)
_XCDS = 8
# CDNA4 (gfx950) raw buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
# Guaranteed OOB byte offset (< 2^31) that never wraps when added to soffset.
_OOB_SENTINEL = 0x7F000000

DEFAULT_MIN_M = 64
DEFAULT_MAX_M = 512

# All Glimmer 1.5 30B + DFlash2 NVFP4 shapes (`K % 256 == 0`).
GLIMMER_MIDM_SHAPES: tuple[tuple[int, int], ...] = (
    (8704, 6656),  # 52x target qkv_proj
    (6656, 4096),  # 52x target o_proj + 5x drafter o_proj
    (6144, 6656),  # 5x drafter qkv_proj
    (39936, 6656),  # 5x drafter gate_up_proj
    (6656, 19968),  # 5x drafter down_proj
    (6656, 33280),  # 1x drafter fc
    (202048, 6656),  # 1x target+drafter lm_head
)

# Silicon-proven (`mi-g1-10`, MI355X GPU 1, commit `e07a58cd29`,
# 750-candidate cold-L2 HIP-graph sweep, 0 rejections, pkb=0 pko=0) winning
# `(m_bucket, N, K) -> preset` table (`v2a`). Non-listed cells fall straight
# through to cached BF16 / `hipBLASLt` so BOTH stack cleanly with zero regressions.
_SILICON_PINNED_TILES: dict[tuple[int, int, int], str] = {
    # M <= 48 (gated off by default MIN_M=64; reachable via MIN_M=40/48, -1.774 ms/rd):
    (48, 8704, 6656): "64x128_1x4w_s2_sk4",
    (48, 6656, 4096): "64x128_1x4w_s2_sk4",
    (48, 6144, 6656): "64x128_1x4w_s2_sk4",
    (48, 39936, 6656): "64x192_1x4w_s2",
    (48, 6656, 19968): "64x128_1x4w_s2_sk4",
    (48, 6656, 33280): "64x128_1x4w_s2_sk4_c2",
    (48, 202048, 6656): "64x128_1x4w_s2_c2",
    # 49 <= M <= 64 (-1.397 to -1.550 ms/rd):
    (64, 8704, 6656): "64x128_1x4w_s2_sk4",
    (64, 6656, 4096): "64x128_1x4w_s2_sk4",
    (64, 6144, 6656): "64x128_1x4w_s2_sk4",
    (64, 39936, 6656): "64x192_1x4w_s2",
    (64, 6656, 19968): "64x128_1x4w_s2_sk4",
    (64, 6656, 33280): "64x128_1x4w_s2_sk4_c2",
    (64, 202048, 6656): "64x128_1x4w_s2_c2",
    # 65 <= M <= 128 (`c16`, -0.949 ms/rd, +0.423 ms faster than v1e!):
    (128, 8704, 6656): "64x256_1x4w_s2_sk3",
    (128, 6656, 4096): "64x64_1x4w_s2",
    (128, 6144, 6656): "64x128_1x4w_s2_sk2",
    (128, 39936, 6656): "128x192_1x4w_s2",
    (128, 6656, 19968): "64x128_1x4w_s2_sk2",
    (128, 202048, 6656): "128x192_1x4w_s2",
    # 129 <= M <= 192 (`c32 K=6` drafter, ALL 7 shapes win, -0.993 ms/rd!):
    (192, 8704, 6656): "64x128_1x4w_s2",
    (192, 6656, 4096): "64x64_1x4w_s2",
    (192, 6144, 6656): "64x256_1x4w_s2_sk3",
    (192, 39936, 6656): "64x256_1x4w_s2",
    (192, 6656, 19968): "64x256_1x4w_s2_sk3",
    (192, 6656, 33280): "64x256_1x4w_s2_sk3",
    (192, 202048, 6656): "96x256_1x4w_s2",
    # 193 <= M <= 224 (`c32 K=6` target, -0.829 ms/rd, +0.42 ms faster than v1d!):
    # (lm_head M=224 left on BF16/hipBLASLt since 577.1 vs 575.5-580.4 is noise)
    (224, 8704, 6656): "112x256_1x4w_s2_sk3",
    (224, 6656, 4096): "64x128_1x4w_s2",
    (224, 6144, 6656): "128x128_1x4w_s2_sk2",
    (224, 39936, 6656): "112x192_1x4w_s2",
    (224, 6656, 19968): "112x256_1x4w_s2_sk4",
    (224, 6656, 33280): "112x256_1x4w_s2_sk4",
    # 225 <= M <= 256 (`c32 K=7` target, -0.747 ms/rd, +0.345 ms faster than v1e!):
    (256, 8704, 6656): "128x256_1x4w_s2_sk3",
    (256, 6656, 4096): "64x128_1x4w_s2",
    (256, 6144, 6656): "128x128_1x4w_s2_sk2",
    (256, 6656, 19968): "128x256_1x4w_s2_sk4",
    # 257 <= M <= 320 (`c64 K=5` drafter, -1.068 ms/rd!):
    (320, 8704, 6656): "64x192_1x4w_s2",
    (320, 6656, 4096): "112x192_1x4w_s2_sk2",
    (320, 6144, 6656): "64x128_1x4w_s2",
    (320, 6656, 19968): "112x256_1x4w_s2_sk3",
    # 321 <= M <= 384 (`c64 K=5` target, -0.859 ms/rd, +0.454 ms faster than v1e!):
    (384, 8704, 6656): "128x256_1x4w_s2_sk2",
    (384, 6656, 4096): "64x192_1x4w_s2",
    (384, 6144, 6656): "128x256_1x4w_s2_sk3",
    (384, 6656, 19968): "128x256_1x4w_s2_sk3",
    # 385 <= M <= 512 (`c128`, -0.831 ms/rd, +0.774 ms faster than v1e!):
    (512, 8704, 6656): "112x256_1x4w_s2_sk3",
    (512, 6656, 4096): "64x128_1x4w_s2",
    (512, 6144, 6656): "128x192_1x4w_s2_sk2",
    (512, 202048, 6656): "128x256_1x4w_s2",
}

_SILICON_PINNED_SHAPES: frozenset[tuple[int, int]] = frozenset(
    (n, k) for (_, n, k) in _SILICON_PINNED_TILES
)

MIDM_WARMUP_ROWS: tuple[int, ...] = (48, 64, 128, 192, 224, 256, 320, 384, 512)


def midm_enabled() -> bool:
    """Return True if NVFP4 Mid-M v1 is enabled via either env flag."""
    return bool(
        envs.VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1
        or envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM
    )


def _active_spec_str() -> str:
    return (
        envs.VLLM_ROCM_GLIMMER_NVFP4_MIDM_SPEC
        or envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM_SPEC
        or ""
    )


def _active_min_m() -> int:
    raw = envs.VLLM_ROCM_GLIMMER_NVFP4_MIDM_MIN_M
    if isinstance(raw, bool):
        return DEFAULT_MIN_M
    return max(1, int(raw))


def m_bucket_for(m: int) -> int:
    """Map runtime M in `1..512` to its canonical silicon-pinned bucket."""
    if m <= 48:
        return 48
    if m <= 64:
        return 64
    if m <= 128:
        return 128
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
    return 512

# HIP-graph capture-safe reusable FP32 split-K workspace keyed by device.
_SPLITK_WORKSPACE: dict[torch.device, torch.Tensor] = {}

# Lazy cache of preshuffled (w_shuf, s_shuf) keyed by (w.data_ptr, s.data_ptr, shape)
# for callers that do not go through _GlimmerNvFp4Kernel.process_weights_after_loading.
_PRESHUF_CACHE: dict[
    tuple[int, int, tuple[int, ...], tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
] = {}


@dataclass(frozen=True)
class NvFp4MidMConfig:
    """One compiled FlyDSL gfx950 Direct-NVFP4 Mid-M W4A16 GEMM kernel preset."""

    bm: int  # M tile rows per WG (64 or 128)
    bn: int  # N tile cols per WG (64, 128, or 256)
    mw: int  # waves along M (1 for s2, 2 for pp8)
    nw: int  # waves along N (4)
    sk: int = 1  # inter-WG split-K (1, 2, or 4)
    pingpong: bool = False  # False = 4-wave s2; True = 8-wave disjoint-half pp8
    weight_cache: int = 0  # 0 = L1/L2 cached; 2 = nt non-temporal streaming
    sched_hints: bool = False  # optional rocdl.sched_group_barrier hints (OFF default)
    use_dma: bool = True  # True = Async-G2S DMA A; False = pure VGPR-FIFO ds_write_b128

    def __post_init__(self) -> None:
        assert self.bm in (64, 96, 112, 128, 192, 224, 256), f"Unsupported bm={self.bm}"
        assert self.bn in (64, 128, 160, 192, 256), f"Unsupported bn={self.bn}"
        assert self.sk in (1, 2, 3, 4), f"Unsupported sk={self.sk}"
        if self.pingpong:
            assert (self.mw, self.nw) == (2, 4), f"pp8 requires 2x4w, got {self.mw}x{self.nw}"
        else:
            assert (self.mw, self.nw) in (
                (1, 4),
                (2, 2),
                (2, 4),
            ), f"s2 requires 1x4w/2x2w/2x4w, got {self.mw}x{self.nw}"
        assert self.bm % (self.mw * 16) == 0
        assert self.bn % (self.nw * 16) == 0

    @property
    def waves(self) -> int:
        return self.mw * self.nw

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
    def family(self) -> str:
        base = "pp8" if self.pingpong else "s2"
        return base if self.use_dma else f"{base}d0"

    @property
    def tag(self) -> str:
        sk_tag = f"_sk{self.sk}" if self.sk > 1 else ""
        c_tag = f"_c{self.weight_cache}" if self.weight_cache else ""
        h_tag = "_sh" if self.sched_hints else ""
        return (
            f"{self.bm}x{self.bn}_{self.mw}x{self.nw}w_{self.family}"
            f"{sk_tag}{c_tag}{h_tag}"
        )


# Named tile registry:
#   (bm, bn, mw, nw, sk, pingpong, weight_cache, sched_hints, use_dma)
_TILE_REGISTRY: dict[str, tuple[int, int, int, int, int, bool, int, bool, bool]] = {
    # Family A (dma=1): 4-wave s2 (1 barrier / BK=128 half-step, 32/64 KiB LDS)
    "64x64_1x4w_s2": (64, 64, 1, 4, 1, False, 0, False, True),
    "64x64_1x4w_s2_c2": (64, 64, 1, 4, 1, False, 2, False, True),
    "64x64_1x4w_s2_sk2": (64, 64, 1, 4, 2, False, 0, False, True),
    "64x64_1x4w_s2_sk2_c2": (64, 64, 1, 4, 2, False, 2, False, True),
    "64x128_1x4w_s2": (64, 128, 1, 4, 1, False, 0, False, True),
    "64x128_1x4w_s2_c2": (64, 128, 1, 4, 1, False, 2, False, True),
    "64x128_1x4w_s2_sk2": (64, 128, 1, 4, 2, False, 0, False, True),
    "64x128_1x4w_s2_sk2_c2": (64, 128, 1, 4, 2, False, 2, False, True),
    "64x128_1x4w_s2_sk4": (64, 128, 1, 4, 4, False, 0, False, True),
    "64x128_1x4w_s2_sk4_c2": (64, 128, 1, 4, 4, False, 2, False, True),
    "64x128_1x4w_s2_sk4_c2_sh": (64, 128, 1, 4, 4, False, 2, True, True),
    "64x256_1x4w_s2": (64, 256, 1, 4, 1, False, 0, False, True),
    "64x256_1x4w_s2_c2": (64, 256, 1, 4, 1, False, 2, False, True),
    "64x256_1x4w_s2_sk2": (64, 256, 1, 4, 2, False, 0, False, True),
    "64x256_1x4w_s2_sk3": (64, 256, 1, 4, 3, False, 0, False, True),
    "128x64_1x4w_s2": (128, 64, 1, 4, 1, False, 0, False, True),
    "128x64_1x4w_s2_sk2": (128, 64, 1, 4, 2, False, 0, False, True),
    "128x128_1x4w_s2": (128, 128, 1, 4, 1, False, 0, False, True),
    "128x128_1x4w_s2_sk2": (128, 128, 1, 4, 2, False, 0, False, True),
    # Ablation controls with explicit sched_group_barrier hints
    "64x128_1x4w_s2_sh": (64, 128, 1, 4, 1, False, 0, True, True),
    "128x64_1x4w_s2_sh": (128, 64, 1, 4, 1, False, 0, True, True),
    "128x128_1x4w_s2_sh": (128, 128, 1, 4, 1, False, 0, True, True),
    "128x128_1x4w_s2_sk2_sh": (128, 128, 1, 4, 2, False, 0, True, True),
    # v2 Family 2A: High-reuse 1x4w wide-N compute monsters (`wm in {6,7,8}, wn in {3,4}`,
    # breaking BOTH the wn<=2 LDS wall AND the wm<=4 VALU wall simultaneously!)
    "96x256_1x4w_s2": (96, 256, 1, 4, 1, False, 0, False, True),
    "96x256_1x4w_s2_sh": (96, 256, 1, 4, 1, False, 0, True, True),
    "96x256_1x4w_s2_sk2": (96, 256, 1, 4, 2, False, 0, False, True),
    "112x192_1x4w_s2": (112, 192, 1, 4, 1, False, 0, False, True),
    "112x192_1x4w_s2_sk2": (112, 192, 1, 4, 2, False, 0, False, True),
    "112x256_1x4w_s2": (112, 256, 1, 4, 1, False, 0, False, True),
    "112x256_1x4w_s2_sh": (112, 256, 1, 4, 1, False, 0, True, True),
    "112x256_1x4w_s2_sk3": (112, 256, 1, 4, 3, False, 0, False, True),
    "112x256_1x4w_s2_sk3_sh": (112, 256, 1, 4, 3, False, 0, True, True),
    "112x256_1x4w_s2_sk4": (112, 256, 1, 4, 4, False, 0, False, True),
    "128x192_1x4w_s2": (128, 192, 1, 4, 1, False, 0, False, True),
    "128x192_1x4w_s2_sh": (128, 192, 1, 4, 1, False, 0, True, True),
    "128x192_1x4w_s2_sk2": (128, 192, 1, 4, 2, False, 0, False, True),
    "128x256_1x4w_s2": (128, 256, 1, 4, 1, False, 0, False, True),
    "128x256_1x4w_s2_sh": (128, 256, 1, 4, 1, False, 0, True, True),
    "128x256_1x4w_s2_sk2": (128, 256, 1, 4, 2, False, 0, False, True),
    "128x256_1x4w_s2_sk2_sh": (128, 256, 1, 4, 2, False, 0, True, True),
    "128x256_1x4w_s2_sk3": (128, 256, 1, 4, 3, False, 0, False, True),
    "128x256_1x4w_s2_sk3_sh": (128, 256, 1, 4, 3, False, 0, True, True),
    "128x256_1x4w_s2_sk4": (128, 256, 1, 4, 4, False, 0, False, True),
    "64x192_1x4w_s2": (64, 192, 1, 4, 1, False, 0, False, True),
    "64x192_1x4w_s2_sk2": (64, 192, 1, 4, 2, False, 0, False, True),
    # v2 Family 2B: L1-weight-sharing 2x2w & 2x4w_s2 tall-M tiles (`mw=2, wn>=4`)
    "128x128_2x2w_s2": (128, 128, 2, 2, 1, False, 0, False, True),
    "128x128_2x2w_s2_sh": (128, 128, 2, 2, 1, False, 0, True, True),
    "128x128_2x2w_s2_sk2": (128, 128, 2, 2, 2, False, 0, False, True),
    "128x160_2x2w_s2": (128, 160, 2, 2, 1, False, 0, False, True),
    "128x160_2x2w_s2_sk2": (128, 160, 2, 2, 2, False, 0, False, True),
    "192x128_2x2w_s2": (192, 128, 2, 2, 1, False, 0, False, True),
    "192x128_2x2w_s2_sh": (192, 128, 2, 2, 1, False, 0, True, True),
    "192x128_2x2w_s2_sk2": (192, 128, 2, 2, 2, False, 0, False, True),
    "192x256_2x4w_s2": (192, 256, 2, 4, 1, False, 0, False, True),
    "224x256_2x4w_s2": (224, 256, 2, 4, 1, False, 0, False, True),
    "256x256_2x4w_s2": (256, 256, 2, 4, 1, False, 0, False, True),
    # Family A-d0 (dma=0): Pure VGPR-FIFO buffer_load_dwordx4 -> ds_write_b128
    # (ZERO m0, ZERO async_lds, ZERO k_rfl, nz_vm=0, 1 barrier/half-step!)
    "64x64_1x4w_s2d0": (64, 64, 1, 4, 1, False, 0, False, False),
    "64x128_1x4w_s2d0": (64, 128, 1, 4, 1, False, 0, False, False),
    "64x128_1x4w_s2d0_c2": (64, 128, 1, 4, 1, False, 2, False, False),
    "64x128_1x4w_s2d0_sk2": (64, 128, 1, 4, 2, False, 0, False, False),
    "64x128_1x4w_s2d0_sk2_c2": (64, 128, 1, 4, 2, False, 2, False, False),
    "64x128_1x4w_s2d0_sk4": (64, 128, 1, 4, 4, False, 0, False, False),
    "64x128_1x4w_s2d0_sk4_c2": (64, 128, 1, 4, 4, False, 2, False, False),
    "128x64_1x4w_s2d0": (128, 64, 1, 4, 1, False, 0, False, False),
    "128x128_1x4w_s2d0": (128, 128, 1, 4, 1, False, 0, False, False),
    # Family B (dma=1): 8-wave pp8 (disjoint-half ping-pong with s_setprio stagger)
    "64x128_2x4w_pp8": (64, 128, 2, 4, 1, True, 0, False, True),
    "64x128_2x4w_pp8_sk2_c2": (64, 128, 2, 4, 2, True, 2, False, True),
    "128x128_2x4w_pp8": (128, 128, 2, 4, 1, True, 0, False, True),
    "128x128_2x4w_pp8_sk2": (128, 128, 2, 4, 2, True, 0, False, True),
    "128x256_2x4w_pp8": (128, 256, 2, 4, 1, True, 0, False, True),
    # Family B-d0 (dma=0): 8-wave disjoint-half ping-pong with pure VGPR-FIFO A
    "64x128_2x4w_pp8d0": (64, 128, 2, 4, 1, True, 0, False, False),
    "128x128_2x4w_pp8d0": (128, 128, 2, 4, 1, True, 0, False, False),
    "128x128_2x4w_pp8d0_sk2": (128, 128, 2, 4, 2, True, 0, False, False),
    "128x256_2x4w_pp8d0": (128, 256, 2, 4, 1, True, 0, False, False),
}


def make_config_from_name(name: str) -> NvFp4MidMConfig:
    """Instantiate an `NvFp4MidMConfig` from its registered preset name."""
    key = name.strip()
    if key not in _TILE_REGISTRY:
        raise ValueError(
            f"Unknown NVFP4 Mid-M preset {key!r}; valid: {sorted(_TILE_REGISTRY)}"
        )
    bm, bn, mw, nw, sk, pp, wc, sh, ud = _TILE_REGISTRY[key]
    return NvFp4MidMConfig(
        bm=bm,
        bn=bn,
        mw=mw,
        nw=nw,
        sk=sk,
        pingpong=pp,
        weight_cache=wc,
        sched_hints=sh,
        use_dma=ud,
    )


def _clamp_sk(cfg: NvFp4MidMConfig, total_blk256: int) -> NvFp4MidMConfig:
    """Clamp split-K if `total_blk256 < cfg.sk`."""
    max_sk = max(1, total_blk256)
    if cfg.sk <= max_sk:
        return cfg
    sk = min(cfg.sk, max_sk)
    return NvFp4MidMConfig(
        bm=cfg.bm,
        bn=cfg.bn,
        mw=cfg.mw,
        nw=cfg.nw,
        sk=sk,
        pingpong=cfg.pingpong,
        weight_cache=cfg.weight_cache,
        sched_hints=cfg.sched_hints,
        use_dma=cfg.use_dma,
    )


@cache
def _parse_midm_spec(
    spec_str: str,
    default_min_m: int = DEFAULT_MIN_M,
) -> tuple[
    int,
    int,
    str,
    dict[tuple[int, int], str],
    dict[tuple[int, int, int], str],
    tuple[tuple[int, int, int, int, str], ...],
]:
    """Parse optional `VLLM_ROCM_GLIMMER_NVFP4_MIDM_SPEC`.

    Syntax (semicolon- or comma-separated `key=val` entries):
      - `min_m=40`, `max_m=512`
      - `default=pinned` (default: route ONLY silicon-proven winning cells)
      - `default=off` (disable unlisted shapes/ranges)
      - `default=on` (enable heuristic fallback on all eligible shapes)
      - `default=<preset_name>` (force a single tile across all eligible shapes)
      - `NxK=off|<preset_name>`
      - `MxNxK=off|<preset_name>`
      - `Mlo-Mhi:NxK=off|<preset_name>`
    """
    min_m = default_min_m
    max_m = DEFAULT_MAX_M
    default_mode = "pinned"
    by_nk: dict[tuple[int, int], str] = {}
    by_mnk: dict[tuple[int, int, int], str] = {}
    by_range: list[tuple[int, int, int, int, str]] = []

    raw = (spec_str or "").strip()
    if not raw:
        return min_m, max_m, default_mode, by_nk, by_mnk, ()

    for tok in raw.replace(",", ";").split(";"):
        tok = tok.strip()
        if not tok or "=" not in tok:
            continue
        lhs, rhs = (p.strip() for p in tok.split("=", 1))
        ll = lhs.lower()
        rl = rhs.lower()
        if ll == "min_m":
            min_m = int(rhs)
        elif ll == "max_m":
            max_m = int(rhs)
        elif ll == "default":
            if rl in ("off", "0", "false"):
                default_mode = "off"
            elif rl in ("on", "1", "true"):
                default_mode = "on"
            elif rl == "pinned":
                default_mode = "pinned"
            else:
                # Global default tile override (validates preset name eagerly).
                make_config_from_name(rhs)
                default_mode = "on"
                by_range.append((1, 1 << 30, -1, -1, rhs))
        elif ":" in lhs:
            m_part, nk_part = lhs.split(":", 1)
            if "-" in m_part:
                mlo, mhi = (int(x) for x in m_part.split("-", 1))
            else:
                mlo = mhi = int(m_part)
            n_v, k_v = (int(x) for x in nk_part.lower().split("x", 1))
            if rl != "off":
                make_config_from_name(rhs)
            by_range.append((mlo, mhi, n_v, k_v, "off" if rl == "off" else rhs))
        else:
            parts = ll.split("x")
            if len(parts) == 2:
                n_v, k_v = int(parts[0]), int(parts[1])
                if rl != "off":
                    make_config_from_name(rhs)
                by_nk[(n_v, k_v)] = "off" if rl == "off" else rhs
            elif len(parts) == 3:
                m_v, n_v, k_v = int(parts[0]), int(parts[1]), int(parts[2])
                if rl != "off":
                    make_config_from_name(rhs)
                by_mnk[(m_v, n_v, k_v)] = "off" if rl == "off" else rhs
    return min_m, max_m, default_mode, by_nk, by_mnk, tuple(by_range)


def _lookup_spec_override(m: int, n: int, k: int) -> tuple[bool, str | None]:
    """Return `(eligible, preset_name_or_None)` under current `_SPEC` & `_MIN_M`."""
    spec_str = _active_spec_str()
    min_m, max_m, default_mode, by_nk, by_mnk, by_range = _parse_midm_spec(
        spec_str, _active_min_m()
    )
    if not (min_m <= m <= max_m):
        return False, None
    val = by_mnk.get((m, n, k))
    if val is not None:
        return (val != "off"), (None if val == "off" else val)
    for mlo, mhi, n_r, k_r, v_r in by_range:
        if mlo <= m <= mhi and (n_r == -1 or (n_r == n and k_r == k)):
            return (v_r != "off"), (None if v_r == "off" else v_r)
    val = by_nk.get((n, k))
    if val is not None:
        return (val != "off"), (None if val == "off" else val)
    if default_mode == "off":
        return False, None
    if default_mode == "pinned":
        pinned = _SILICON_PINNED_TILES.get((m_bucket_for(m), n, k))
        return (pinned is not None), pinned
    return True, None


def supports_nvfp4_midm_shape(n: int, k: int) -> bool:
    """Return True if weight shape `(n, k)` can ever dispatch to NVFP4 Mid-M."""
    if not (n >= 2 and k >= _BLOCK_K and k % _BLOCK_K == 0):
        return False
    spec_str = _active_spec_str().strip()
    if not spec_str:
        return (n, k) in _SILICON_PINNED_SHAPES
    _, _, default_mode, by_nk, by_mnk, by_range = _parse_midm_spec(
        spec_str, _active_min_m()
    )
    if default_mode == "on":
        return True
    if default_mode == "pinned" and (n, k) in _SILICON_PINNED_SHAPES:
        return True
    if by_nk.get((n, k), "off") != "off":
        return True
    if any(
        n_v == n and k_v == k and v != "off"
        for (_, n_v, k_v), v in by_mnk.items()
    ):
        return True
    if any(
        (n_r == -1 or (n_r == n and k_r == k)) and v_r != "off"
        for _, _, n_r, k_r, v_r in by_range
    ):
        return True
    return False


def supports_nvfp4_midm(m: int, n: int, k: int) -> bool:
    """Return True if `(m, n, k)` should dispatch to Direct-NVFP4 Mid-M."""
    if not (m > 0 and n >= 2 and k >= _BLOCK_K and k % _BLOCK_K == 0):
        return False
    eligible, _ = _lookup_spec_override(m, n, k)
    return eligible


def pick_nvfp4_midm_config(m: int, n: int, k: int) -> NvFp4MidMConfig:
    """Select the CDNA4 (`gfx950`) tile preset for `(m, n, k)`.

    Uses `_SPEC` overrides first, then silicon-proven `_SILICON_PINNED_TILES`
    (`mi-g2-83`, MI355X GPU 2), and falls back to grid-priced
    heuristics for synthetic/unlisted shapes when forced via `_SPEC` or direct
    harness calls.
    """
    assert k >= _BLOCK_K and k % _BLOCK_K == 0
    total_blk256 = k // _BLOCK_K
    eligible, override = _lookup_spec_override(m, n, k)
    if eligible and override is not None:
        return _clamp_sk(make_config_from_name(override), total_blk256)
    pinned = _SILICON_PINNED_TILES.get((m_bucket_for(m), n, k))
    if pinned is not None:
        return _clamp_sk(make_config_from_name(pinned), total_blk256)

    if m <= 64:
        if n > 10240:
            cfg = make_config_from_name("64x128_1x4w_s2_c2")
        elif total_blk256 >= 12:
            cfg = make_config_from_name("64x128_1x4w_s2_sk4")
        else:
            cfg = make_config_from_name("64x128_1x4w_s2_sk2")
    elif m <= 160:
        if n > 10240:
            cfg = make_config_from_name("64x128_1x4w_s2")
        else:
            cfg = make_config_from_name("64x128_1x4w_s2_sk2")
    elif m <= 320:
        if n > 10240:
            cfg = make_config_from_name("128x128_1x4w_s2")
        else:
            cfg = make_config_from_name("64x128_1x4w_s2")
    else:
        if n > 10240:
            cfg = make_config_from_name("128x128_1x4w_s2")
        else:
            cfg = make_config_from_name("128x128_1x4w_s2_sk2")
    return _clamp_sk(cfg, total_blk256)


def sweep_nvfp4_midm_configs(
    m: int, n: int, k: int, *, v2: bool = False
) -> list[NvFp4MidMConfig]:
    """Curated silicon-sweep candidates covering v1 (`s2`/`pp8`) or v2 (`2A`+`2B`)."""
    total_blk256 = k // _BLOCK_K
    if v2:
        if m <= 64:
            names = (
                [
                    "64x128_1x4w_s2_sk4",
                    "64x128_1x4w_s2_sk4_c2",
                    "64x192_1x4w_s2_sk2",
                    "64x256_1x4w_s2_sk3",
                ]
                if n <= 10240
                else [
                    "64x128_1x4w_s2_c2",
                    "64x64_1x4w_s2_c2",
                    "64x192_1x4w_s2",
                    "64x256_1x4w_s2_c2",
                ]
            )
        elif m <= 160:
            names = (
                [
                    "64x128_1x4w_s2_sk2",
                    "64x64_1x4w_s2",
                    "64x192_1x4w_s2_sk2",
                    "64x256_1x4w_s2_sk3",
                    "128x192_1x4w_s2_sk2",
                    "128x256_1x4w_s2_sk3",
                    "128x256_1x4w_s2_sk4",
                    "128x128_2x2w_s2_sk2",
                    "128x160_2x2w_s2_sk2",
                ]
                if n <= 10240
                else [
                    "64x128_1x4w_s2",
                    "128x128_1x4w_s2",
                    "128x192_1x4w_s2",
                    "128x256_1x4w_s2",
                    "128x128_2x2w_s2",
                    "128x160_2x2w_s2",
                ]
            )
        elif m <= 256:
            names = (
                [
                    "64x128_1x4w_s2",
                    "64x64_1x4w_s2",
                    "128x128_1x4w_s2_sk2",
                    "64x256_1x4w_s2_sk2",
                    "64x256_1x4w_s2_sk3",
                    "96x256_1x4w_s2_sk2",
                    "112x192_1x4w_s2_sk2",
                    "112x256_1x4w_s2_sk3",
                    "112x256_1x4w_s2_sk4",
                    "128x192_1x4w_s2_sk2",
                    "128x256_1x4w_s2_sk2",
                    "128x256_1x4w_s2_sk3",
                    "128x256_1x4w_s2_sk4",
                    "128x128_2x2w_s2_sk2",
                    "128x160_2x2w_s2_sk2",
                    "192x128_2x2w_s2_sk2",
                ]
                if n <= 10240
                else [
                    "128x128_1x4w_s2",
                    "64x256_1x4w_s2",
                    "96x256_1x4w_s2",
                    "112x192_1x4w_s2",
                    "112x256_1x4w_s2",
                    "128x192_1x4w_s2",
                    "128x256_1x4w_s2",
                    "128x128_2x2w_s2",
                    "128x160_2x2w_s2",
                    "192x128_2x2w_s2",
                    "192x256_2x4w_s2",
                    "224x256_2x4w_s2",
                    "256x256_2x4w_s2",
                ]
            )
        else:
            names = (
                [
                    "128x128_1x4w_s2_sk2",
                    "64x128_1x4w_s2",
                    "64x64_1x4w_s2",
                    "64x192_1x4w_s2",
                    "96x256_1x4w_s2_sk2",
                    "112x192_1x4w_s2_sk2",
                    "112x256_1x4w_s2_sk3",
                    "128x192_1x4w_s2_sk2",
                    "128x256_1x4w_s2_sk2",
                    "128x256_1x4w_s2_sk3",
                    "128x256_1x4w_s2_sk4",
                    "128x128_2x2w_s2",
                    "128x128_2x2w_s2_sk2",
                    "128x160_2x2w_s2_sk2",
                    "192x128_2x2w_s2_sk2",
                ]
                if n <= 10240
                else [
                    "128x128_1x4w_s2",
                    "64x256_1x4w_s2",
                    "96x256_1x4w_s2",
                    "112x256_1x4w_s2",
                    "128x192_1x4w_s2",
                    "128x256_1x4w_s2",
                    "128x128_2x2w_s2",
                    "128x160_2x2w_s2",
                    "192x128_2x2w_s2",
                    "192x256_2x4w_s2",
                    "256x256_2x4w_s2",
                ]
            )
        out: list[NvFp4MidMConfig] = []
        seen: set[NvFp4MidMConfig] = set()
        for nm in names:
            c = _clamp_sk(make_config_from_name(nm), total_blk256)
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out
    if m <= 64:
        names = (
            [
                "64x128_1x4w_s2_sk4_c2",
                "64x128_1x4w_s2_sk4",
                "64x128_1x4w_s2d0_sk4_c2",
                "64x128_1x4w_s2_sk2_c2",
                "64x128_1x4w_s2d0_sk2_c2",
                "64x64_1x4w_s2_sk2_c2",
                "64x128_1x4w_s2_c2",
                "64x128_2x4w_pp8_sk2_c2",
            ]
            if n <= 10240
            else [
                "64x128_1x4w_s2_c2",
                "64x128_1x4w_s2d0_c2",
                "64x256_1x4w_s2_c2",
                "64x64_1x4w_s2_c2",
                "64x128_2x4w_pp8",
            ]
        )
    elif m <= 160:
        names = (
            [
                "64x128_1x4w_s2_sk2",
                "64x128_1x4w_s2d0_sk2",
                "64x128_1x4w_s2",
                "64x128_1x4w_s2d0",
                "64x64_1x4w_s2",
                "128x64_1x4w_s2_sk2",
                "128x64_1x4w_s2",
                "128x64_1x4w_s2d0",
                "128x128_1x4w_s2_sk2",
                "128x128_2x4w_pp8_sk2",
                "128x128_2x4w_pp8d0_sk2",
            ]
            if n <= 10240
            else [
                "64x128_1x4w_s2",
                "64x128_1x4w_s2d0",
                "64x256_1x4w_s2",
                "128x128_1x4w_s2",
                "128x128_2x4w_pp8",
                "128x128_2x4w_pp8d0",
                "128x256_2x4w_pp8",
            ]
        )
    elif m <= 320:
        names = (
            [
                "128x64_1x4w_s2",
                "128x64_1x4w_s2d0",
                "128x64_1x4w_s2_sh",
                "64x128_1x4w_s2",
                "64x128_1x4w_s2d0",
                "128x128_1x4w_s2",
                "128x128_1x4w_s2d0",
                "128x128_1x4w_s2_sk2",
                "64x64_1x4w_s2",
                "128x128_2x4w_pp8",
                "128x128_2x4w_pp8d0",
                "128x128_2x4w_pp8_sk2",
                "64x128_2x4w_pp8",
            ]
            if n <= 10240
            else [
                "128x128_1x4w_s2",
                "128x128_1x4w_s2d0",
                "128x128_2x4w_pp8",
                "128x128_2x4w_pp8d0",
                "128x256_2x4w_pp8",
                "128x256_2x4w_pp8d0",
                "64x128_1x4w_s2",
                "64x256_1x4w_s2",
            ]
        )
    else:
        names = (
            [
                "128x128_1x4w_s2",
                "128x128_1x4w_s2d0",
                "128x128_2x4w_pp8",
                "128x128_2x4w_pp8d0",
                "128x64_1x4w_s2",
                "128x64_1x4w_s2d0",
                "64x128_1x4w_s2",
                "128x128_1x4w_s2_sk2",
                "128x128_2x4w_pp8_sk2",
                "128x256_2x4w_pp8",
            ]
            if n <= 10240
            else [
                "128x256_2x4w_pp8",
                "128x256_2x4w_pp8d0",
                "128x128_2x4w_pp8",
                "128x128_2x4w_pp8d0",
                "128x128_1x4w_s2",
                "64x256_1x4w_s2",
            ]
        )

    out: list[NvFp4MidMConfig] = []
    seen: set[NvFp4MidMConfig] = set()
    for nm in names:
        c = _clamp_sk(make_config_from_name(nm), total_blk256)
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# Load-Time 100%-Lossless MFMA Weight & Scale Preshuffle
# ---------------------------------------------------------------------------


def preshuffle_nvfp4_weights(
    w: torch.Tensor, s: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack on-disk NVFP4 `(w, s)` into 100%-coalesced CDNA4 MFMA layout.

    Input:
      - `w`: `[N, K // 2]` `uint8` contiguous (2 E2M1 nibbles per byte).
      - `s`: `[N, K // 16]` `float8_e4m3fn` or `uint8` contiguous.
    Output (100% exact permutation of identical bytes, zero precision change):
      - `w_shuf`: `[N_tiles, K // 128, 64, 16]` `uint8` (1,024 B per `(n_tile, k128)`).
        Lane `l = part * 16 + col` reads 16 contiguous bytes =
        `w[n_tile * 16 + col, k128 * 64 + part * 16 : +16]`.
      - `s_shuf`: `[N_tiles, K // 256, 64, 4]` `uint8` (256 B per `(n_tile, k256)`).
        Lane `l = part * 16 + col` reads 4 contiguous bytes =
        `(h0_sb0, h0_sb1, h1_sb0, h1_sb1)` covering both `BK = 128` halves of `k256`.
    """
    assert w.ndim == 2 and w.dtype == torch.uint8 and w.is_contiguous()
    assert s.ndim == 2 and s.is_contiguous()
    n, half_k = w.shape
    k = half_k * 2
    assert k >= _BLOCK_K and k % _BLOCK_K == 0, f"K={k} must be multiple of 256"
    assert s.shape == (n, k // 16), f"s.shape={s.shape} != ({n}, {k // 16})"

    s_u8 = s.view(torch.uint8)
    n_pad = ((n + 15) // 16) * 16
    if n_pad != n:
        w_pad = w.new_zeros((n_pad, half_k))
        w_pad[:n] = w
        s_pad = s_u8.new_zeros((n_pad, k // 16))
        s_pad[:n] = s_u8
    else:
        w_pad = w
        s_pad = s_u8

    n_tiles = n_pad // 16
    k128 = k // 128
    k256 = k // 256

    w_shuf = (
        w_pad.view(n_tiles, 16, k128, 4, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n_tiles, k128, 64, 16)
    )
    s_shuf = (
        s_pad.view(n_tiles, 16, k256, 2, 4, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .view(n_tiles, k256, 64, 4)
    )
    return w_shuf, s_shuf


def get_or_preshuffle_weights(
    w: torch.Tensor, s: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached `(w_shuf, s_shuf)` for `(w, s)` (used by standalone callers)."""
    key = (w.data_ptr(), s.data_ptr(), tuple(w.shape), tuple(s.shape))
    hit = _PRESHUF_CACHE.get(key)
    if hit is not None:
        return hit
    pair = preshuffle_nvfp4_weights(w, s)
    if not torch.cuda.is_current_stream_capturing():
        _PRESHUF_CACHE[key] = pair
    return pair


# ---------------------------------------------------------------------------
# Lazy FlyDSL Primitives (100% Pure MLIR/ROCDL, ZERO Inline ASM!)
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
        u_nrec = uniform_i32(fx.Int64(num_records_i64).to(fx.Int32))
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

    def lds_a3_ptr(byte_off_i32):
        return llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<3>"),
            fx.as_ir_value(fx.Int32(byte_off_i32)),
        ).result

    def dma_g2s_async_b128(
        rsrc, lds_off_uniform_i32, voff_bytes, soff_bytes, cache_modifier=0
    ):
        # Caller passes an already wave-uniform SGPR `lds_off_uniform_i32` &
        # `soff_bytes` so LLVM never spills SGPRs to VGPRs for `v_readfirstlane`!
        lds_ptr = lds_a3_ptr(lds_off_uniform_i32)
        aux = ir.IntegerAttr.get(T.i32, cache_modifier)
        rocdl.raw_ptr_buffer_load_async_lds(
            rsrc,
            lds_ptr,
            arith.ConstantOp(T.i32, 16).result,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            arith.ConstantOp(T.i32, 0).result,
            aux=aux,
        )

    def lds_read_bf16x8_off(vbase_i32, const_off: int):
        """Issue `ds_read_b128 v[..], vbase offset:const_off` (0 v_add_u32!)."""
        addr = vbase_i32 if const_off == 0 else (vbase_i32 + fx.Int32(const_off))
        ptr = lds_a3_ptr(addr)
        return llvm.LoadOp(T.vec(8, T.bf16), ptr, alignment=16).result

    def lds_write_v4i32_off(val_v4i32, vbase_i32, const_off: int):
        """Issue `ds_write_b128 vbase, v[..] offset:const_off` (0 v_add_u32!)."""
        addr = vbase_i32 if const_off == 0 else (vbase_i32 + fx.Int32(const_off))
        ptr = lds_a3_ptr(addr)
        llvm.StoreOp(fx.as_ir_value(val_v4i32), ptr, alignment=16)

    def buf_load_v4i32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_i32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return fx.Int32(
            rocdl.RawPtrBufferLoadOp(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_load_f32(rsrc, voff_bytes, soff_bytes, cache_modifier=0):
        aux = ir.IntegerAttr.get(T.i32, cache_modifier) if cache_modifier else None
        return fx.Float32(
            rocdl.RawPtrBufferLoadOp(
                T.f32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_store_v2i32(val, rsrc, voff_bytes, soff_bytes):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(val),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def buf_store_i32(val, rsrc, voff_bytes, soff_bytes):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(fx.Int32(val)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def buf_store_i16(val, rsrc, voff_bytes, soff_bytes):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(val),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def buf_store_v4f32(val, rsrc, voff_bytes, soff_bytes):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(val),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def buf_store_f32(val, rsrc, voff_bytes, soff_bytes):
        rocdl.RawPtrBufferStoreOp(
            fx.as_ir_value(fx.Float32(val)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
        )

    def gload_v4f32(ptr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(ptr_i64))
        ).result
        return llvm.LoadOp(T.vec(4, T.f32), p, alignment=16).result

    def gload_f32(ptr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(ptr_i64))
        ).result
        return fx.Float32(llvm.LoadOp(T.f32, p, alignment=4).result)

    def gstore_v2i32(val, ptr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(ptr_i64))
        ).result
        llvm.StoreOp(fx.as_ir_value(val), p, alignment=8)

    def gstore_i16(val, ptr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(ptr_i64))
        ).result
        llvm.StoreOp(fx.as_ir_value(val), p, alignment=2)

    def pk_bf16(lo_f32, hi_f32):
        v = fx.as_ir_value(
            Vec.from_elements(
                [fx.Float32(lo_f32), fx.Float32(hi_f32)], fx.Float32
            )
        )
        bf2 = arith.TruncFOp(T.vec(2, T.bf16), v).result
        return fx.Int32(llvm.BitcastOp(T.i32, bf2).result)

    def bf16_i16(val_f32):
        bf1 = arith.TruncFOp(T.bf16, fx.as_ir_value(fx.Float32(val_f32))).result
        return llvm.BitcastOp(T.i16, bf1).result

    def pair_f32(a_f32, b_f32):
        return fx.as_ir_value(
            Vec.from_elements([fx.Float32(a_f32), fx.Float32(b_f32)], fx.Float32)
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

    def sched_group(mask: int, size: int, gid: int):
        fx.rocdl.sched_group_barrier(mask, size, gid)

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
        dma_g2s_async_b128=dma_g2s_async_b128,
        lds_read_bf16x8_off=lds_read_bf16x8_off,
        lds_write_v4i32_off=lds_write_v4i32_off,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_i32=buf_load_i32,
        buf_load_f32=buf_load_f32,
        buf_store_v2i32=buf_store_v2i32,
        buf_store_i32=buf_store_i32,
        buf_store_i16=buf_store_i16,
        buf_store_v4f32=buf_store_v4f32,
        buf_store_f32=buf_store_f32,
        gload_v4f32=gload_v4f32,
        gload_f32=gload_f32,
        gstore_v2i32=gstore_v2i32,
        gstore_i16=gstore_i16,
        pk_bf16=pk_bf16,
        bf16_i16=bf16_i16,
        pair_f32=pair_f32,
        mfma_bf16_16x16x32=mfma_bf16_16x16x32,
        sched_group=sched_group,
    )


def _swiz_a_col16(fx, row_i32, col16_i32):
    """Provably 0-bank-conflict 64-bank CDNA4 XOR swizzle for 128B A panels."""
    return col16_i32 ^ ((row_i32.shrui(fx.Int32(1))) & fx.Int32(3))


def _xcd_swizzle_grid(f, fx, wg, m_blocks, n_blocks, sk: int):
    """Bijective 8-XCD-aware WG swizzle keeping all M-blocks & K-splits of an
    N-tile on the same XCD L2."""
    i32 = fx.Int32
    total_wgs = f.uniform_i32(m_blocks * n_blocks * i32(sk))
    xcd = wg % i32(_XCDS)
    intra = wg // i32(_XCDS)
    q_wgs = total_wgs // i32(_XCDS)
    r_wgs = total_wgs % i32(_XCDS)
    xcd_min = (xcd < r_wgs).select(xcd, r_wgs)
    remap = f.uniform_i32(xcd * q_wgs + xcd_min + intra)

    m_block = f.uniform_i32(remap % m_blocks)
    ns_slot = f.uniform_i32(remap // m_blocks)
    if f.const_expr(sk > 1):
        split_idx = f.uniform_i32(ns_slot % i32(sk))
        n_block = f.uniform_i32(ns_slot // i32(sk))
    else:
        split_idx = i32(0)
        n_block = ns_slot
    return split_idx, m_block, n_block


def _decode_sel_i32(f, fx, T, Vec, word_i32, s2_vec, one_f32, sel: int):
    """Decode 2 FP4 nibbles (`sel in 0..3`) x FP32 scale pair -> packed bf16x2 i32.

    3 VALU ops: `v_cvt_scalef32_pk_f32_fp4` + `v_pk_mul_f32` + `v_cvt_pk_bf16_f32`.
    """
    fp4_p = Vec(
        fx.rocdl.cvt_scalef32_pk_f32_fp4(
            T.vec(2, T.f32), fx.as_ir_value(word_i32), one_f32, sel
        )
    )
    # Place `s2_vec` on LEFT (`src0`) AND decode both `sf0`/`sf1` into LO slot 0
    # -> `op_sel:[0,0]` always, 100% immune to GFX950 `v_pk_mul_f32 op_sel:[0,1]`
    # (`hasPkF32InvalidOpSel`) silicon erratum under AMD LLVM 23!
    scaled = s2_vec * fp4_p
    return f.pk_bf16(scaled[0], scaled[1])


def _decode_one_scale_lo(
    f,
    fx,
    T,
    Vec,
    s_reg_i32,
    *,
    shift_bits: int,
    one_f32,
    drop_scale: bool,
):
    """Decode a single E4M3FN scale byte strictly into LO slot 0 (`[0]`)."""
    i32, f32 = fx.Int32, fx.Float32
    if f.const_expr(drop_scale):
        return Vec(f.pair_f32(f32(1.0), f32(1.0)))
    sw = (
        s_reg_i32.shrui(i32(shift_bits))
        if f.const_expr(shift_bits > 0)
        else s_reg_i32
    )
    v2 = Vec(
        fx.rocdl.cvt_scalef32_pk_f32_fp8(
            T.vec(2, T.f32), fx.as_ir_value(sw), one_f32, False
        )
    )
    sf = f32(v2[0])
    return Vec(f.pair_f32(sf, sf))


def _decode_scale_lo(
    f,
    fx,
    T,
    Vec,
    s_regs,
    *,
    wn: int,
    shift_bits: int,
    one_f32,
    drop_scale: bool,
):
    """Decode one E4M3FN scale byte per `wn` strictly into LO slot 0 (`[0]`).

    Avoids extracting HI slot 1 (`[1]`) of `v_cvt_scalef32_pk_f32_fp8`, which
    causes unpatched AMD LLVM 23 (lacking `isLegalPkF32OpSel`) to emit the
    illegal GFX950 silicon-erratum encoding `v_pk_mul_f32 ..., op_sel:[0,1]`.
    """
    return [
        _decode_one_scale_lo(
            f,
            fx,
            T,
            Vec,
            s_regs[b],
            shift_bits=shift_bits,
            one_f32=one_f32,
            drop_scale=drop_scale,
        )
        for b in f.range_constexpr(wn)
    ]


def _decode_word_bf16x8(f, fx, T, Vec, word_i32, s2_vec, one_f32):
    """Decode all 8 FP4 nibbles of `word_i32` -> `vec<8, bf16>` (12 VALU ops)."""
    dws = [
        _decode_sel_i32(f, fx, T, Vec, word_i32, s2_vec, one_f32, sel)
        for sel in f.range_constexpr(4)
    ]
    return f.llvm.bitcast(
        T.vec(8, T.bf16),
        fx.as_ir_value(Vec.from_elements(dws, fx.Int32)),
    )


def _compute_half_interleaved(
    f,
    fx,
    T,
    Vec,
    *,
    wm: int,
    wn: int,
    stage_const_off: int,
    a_rd_voffs,
    w_cur,
    s0_table,
    s_regs,
    hi: bool,
    drop_scale: bool,
    accs,
    one_f32,
    sched_hints: bool,
):
    """Compute one `BK = 128` half-step with double-buffered `b_bf` VALU/MFMA
    interleaving and 0-`v_add_u32` immediate-offset `ds_read_b128`.

    Processes all `4 * wn` `(s_idx, b)` B-tiles in sequence while overlapping:
      - Next B-tile's 12 dequant VALU ops (4 groups of 3 ops) directly inside
        the `wm` (2, 4, or 8) 16-cycle MFMAs of the current B-tile!
      - Next `s_idx`'s `wm` `ds_read_b128` ops inside the last `b = wn - 1`
        MFMAs of the current `s_idx`!
      - Lazy LO-slot decode of `s1_table` at `t == 2 * wn - 1` (exact moment
        `s0_table` dies -> +0 VGPRs, 0 `v_pk_mul_f32 op_sel:[0,1]`!).
    """
    i32 = fx.Int32
    range_constexpr = f.range_constexpr
    const_expr = f.const_expr
    out = list(accs)

    def read_a_s(s_idx: int):
        voff = a_rd_voffs[s_idx]
        return [
            f.lds_read_bf16x8_off(voff, stage_const_off + mi * 2048)
            for mi in range_constexpr(wm)
        ]

    t_total = 4 * wn
    s1_table = None
    # For large high-reuse tiles (`wm >= 7 and wn >= 4`, e.g. 128x256_1x4w),
    # decode 1 E4M3FN scale on-the-fly right before its 8-MFMA B-word decode
    # instead of holding 4-8 vec<2,f32> scale pairs live -> saves 10-14 VGPRs
    # so `128x256_1x4w_s2` fits <= 256 total VGPRs (`2` full WGs/CU = 8w/CU!).
    lazy_single_scale = (wm >= 7) and (wn >= 4)

    # Prime `t = 0`: issue `a_cur = read_a_s(0)` BEFORE decoding `b_cur` so
    # initial LDS latency is 100% hidden under the first 12 dequant VALU ops.
    a_cur = read_a_s(0)
    w0 = i32(Vec(w_cur[0])[0])
    s2_0 = (
        _decode_one_scale_lo(
            f,
            fx,
            T,
            Vec,
            s_regs[0],
            shift_bits=16 if hi else 0,
            one_f32=one_f32,
            drop_scale=drop_scale,
        )
        if const_expr(lazy_single_scale)
        else s0_table[0]
    )
    b_cur = _decode_word_bf16x8(f, fx, T, Vec, w0, s2_0, one_f32)

    for t in range_constexpr(t_total):
        s_idx = t // wn
        b = t % wn
        has_nxt = t + 1 < t_total
        need_a_nxt = (b == wn - 1) and (s_idx < 3)

        # In-place `a_cur[mi]` reuse: overwrite each `a_cur[mi]` with the next
        # `s_idx + 1` `ds_read_b128` immediately AFTER `a_cur[mi]` is consumed
        # by `b == wn - 1` MFMA -> cuts live A-VGPRs in HALF (`64 -> 32` for
        # `wm=8`), unlocking 0-spill `128x256_1x4w` & `256x256_2x4w` at 2 WGs/CU!
        if const_expr(has_nxt):
            ns = (t + 1) // wn
            nb = (t + 1) % wn
            if const_expr(lazy_single_scale):
                sh_bits = (24 if hi else 8) if const_expr(ns >= 2) else (16 if hi else 0)
                s2_nxt = _decode_one_scale_lo(
                    f,
                    fx,
                    T,
                    Vec,
                    s_regs[nb],
                    shift_bits=sh_bits,
                    one_f32=one_f32,
                    drop_scale=drop_scale,
                )
            else:
                if const_expr(t == 2 * wn - 1):
                    s1_table = _decode_scale_lo(
                        f,
                        fx,
                        T,
                        Vec,
                        s_regs,
                        wn=wn,
                        shift_bits=24 if hi else 8,
                        one_f32=one_f32,
                        drop_scale=drop_scale,
                    )
                s2_nxt = s0_table[nb] if const_expr(ns < 2) else s1_table[nb]
            w_nxt = i32(Vec(w_cur[nb])[ns])
            dws = []

            if const_expr(wm >= 4):
                # Spread 4 decode groups (3 VALU ops each) evenly across `wm`
                # MFMAs (`wm in {4, 6, 7, 8}`) with in-place `a_cur[mi]` refill.
                dec_map = (
                    {0: 0, 1: 1, 2: 2, 3: 3}
                    if const_expr(wm == 4)
                    else (
                        {0: 0, 1: 1, 3: 2, 4: 3}
                        if const_expr(wm == 6)
                        else (
                            {0: 0, 1: 1, 3: 2, 5: 3}
                            if const_expr(wm == 7)
                            else {1: 0, 3: 1, 5: 2, 7: 3}
                        )
                    )
                )
                for mi in range_constexpr(wm):
                    idx = mi * wn + b
                    out[idx] = f.mfma_bf16_16x16x32(b_cur, a_cur[mi], out[idx])
                    if const_expr(need_a_nxt):
                        a_cur[mi] = f.lds_read_bf16x8_off(
                            a_rd_voffs[s_idx + 1], stage_const_off + mi * 2048
                        )
                    if const_expr(mi in dec_map):
                        dws.append(
                            _decode_sel_i32(
                                f, fx, T, Vec, w_nxt, s2_nxt, one_f32, dec_map[mi]
                            )
                        )
                    if const_expr(sched_hints):
                        f.sched_group(0x008, 1, t)  # 1 MFMA
                        if const_expr(mi in dec_map):
                            f.sched_group(0x002, 3, t)  # 3 VALU dequant
                        if const_expr(need_a_nxt):
                            f.sched_group(0x100, 1, t)  # 1 ds_read_b128
            else:
                # wm == 2: 1 MFMA : 6 VALU (2 sel groups per MFMA)
                for mi in range_constexpr(wm):
                    idx = mi * wn + b
                    out[idx] = f.mfma_bf16_16x16x32(b_cur, a_cur[mi], out[idx])
                    if const_expr(need_a_nxt):
                        a_cur[mi] = f.lds_read_bf16x8_off(
                            a_rd_voffs[s_idx + 1], stage_const_off + mi * 2048
                        )
                    dws.append(
                        _decode_sel_i32(f, fx, T, Vec, w_nxt, s2_nxt, one_f32, mi * 2)
                    )
                    dws.append(
                        _decode_sel_i32(
                            f, fx, T, Vec, w_nxt, s2_nxt, one_f32, mi * 2 + 1
                        )
                    )
                    if const_expr(sched_hints):
                        f.sched_group(0x008, 1, t)
                        f.sched_group(0x002, 6, t)
                        if const_expr(need_a_nxt):
                            f.sched_group(0x100, 1, t)

            b_cur = f.llvm.bitcast(
                T.vec(8, T.bf16),
                fx.as_ir_value(Vec.from_elements(dws, i32)),
            )
        else:
            for mi in range_constexpr(wm):
                idx = mi * wn + b
                out[idx] = f.mfma_bf16_16x16x32(b_cur, a_cur[mi], out[idx])

    return out


def _emit_epilogue(
    f,
    fx,
    Vec,
    *,
    sk: int,
    wm: int,
    wn: int,
    wave_m,
    wave_n,
    row0,
    col0,
    rem_m,
    rem_n,
    m_rows,
    n_cols,
    split_id,
    p_g,
    p_y,
    col,
    part,
    accs,
):
    """Coalesced 0-LDS epilogue: direct BF16 store (`sk==1`) or FP32 partial (`sk>1`)."""
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    scf = f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    def _if_void(cond, fn):
        op = scf.IfOp(fx.as_ir_value(cond), [], has_else=False)
        with f.InsertionPoint(op.then_block):
            fn()
            scf.YieldOp([])

    def _if_else_void(cond, then_fn, else_fn):
        op = scf.IfOp(fx.as_ir_value(cond), [], has_else=True)
        with f.InsertionPoint(op.then_block):
            then_fn()
            scf.YieldOp([])
        with f.InsertionPoint(op.else_block):
            else_fn()
            scf.YieldOp([])

    if const_expr(sk == 1):
        rsrc_g = f.make_rsrc(p_g, i64(4))
        g_scale = f.buf_load_f32(rsrc_g, i32(0), i32(0), 0)
        rsrc_y = f.make_rsrc(
            p_y + i64(row0) * i64(n_cols) * i64(2),
            i64(rem_m) * i64(n_cols) * i64(2),
        )
        for mi in range_constexpr(wm):
            m_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col

            def _do_row(m_loc=m_loc, mi=mi):
                for b in range_constexpr(wn):
                    n_loc = wave_n * i32(wn * 16) + i32(b * 16) + part * i32(4)
                    vv = Vec(accs[mi * wn + b])
                    fv0, fv1, fv2, fv3 = (
                        f32(vv[0]),
                        f32(vv[1]),
                        f32(vv[2]),
                        f32(vv[3]),
                    )
                    bf_p0 = f.pk_bf16(fv0 * g_scale, fv1 * g_scale)
                    bf_p1 = f.pk_bf16(fv2 * g_scale, fv3 * g_scale)
                    st_off = (m_loc * n_cols + col0 + n_loc) * i32(2)

                    def _store4(bf_p0=bf_p0, bf_p1=bf_p1, st_off=st_off):
                        v2w = Vec.from_elements([bf_p0, bf_p1], i32)
                        f.buf_store_v2i32(v2w, rsrc_y, st_off, i32(0))

                    def _store_tail(
                        n_loc=n_loc, bf_p0=bf_p0, fv0=fv0, fv2=fv2, st_off=st_off
                    ):
                        def _store23():
                            f.buf_store_i32(bf_p0, rsrc_y, st_off, i32(0))
                            _if_void(
                                n_loc + i32(3) <= rem_n,
                                lambda: f.buf_store_i16(
                                    f.bf16_i16(fv2 * g_scale),
                                    rsrc_y,
                                    st_off + i32(4),
                                    i32(0),
                                ),
                            )

                        def _store1():
                            _if_void(
                                n_loc < rem_n,
                                lambda: f.buf_store_i16(
                                    f.bf16_i16(fv0 * g_scale),
                                    rsrc_y,
                                    st_off,
                                    i32(0),
                                ),
                            )

                        _if_else_void(n_loc + i32(2) <= rem_n, _store23, _store1)

                    _if_else_void(n_loc + i32(4) <= rem_n, _store4, _store_tail)

            _if_void(m_loc < rem_m, _do_row)
    else:
        slice_elems = i64(m_rows) * i64(n_cols)
        rsrc_y = f.make_rsrc(
            p_y + (i64(split_id) * slice_elems + i64(row0) * i64(n_cols)) * i64(4),
            i64(rem_m) * i64(n_cols) * i64(4),
        )
        for mi in range_constexpr(wm):
            m_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col

            def _do_row_sk(m_loc=m_loc, mi=mi):
                for b in range_constexpr(wn):
                    n_loc = wave_n * i32(wn * 16) + i32(b * 16) + part * i32(4)
                    st_off = (m_loc * n_cols + col0 + n_loc) * i32(4)
                    acc_val = accs[mi * wn + b]

                    def _st4(acc_val=acc_val, st_off=st_off):
                        f.buf_store_v4f32(acc_val, rsrc_y, st_off, i32(0))

                    def _st_tail(acc_val=acc_val, n_loc=n_loc, st_off=st_off):
                        vv = Vec(acc_val)
                        for j in range_constexpr(4):
                            _if_void(
                                n_loc + i32(j) < rem_n,
                                lambda j=j: f.buf_store_f32(
                                    f32(vv[j]),
                                    rsrc_y,
                                    st_off + i32(j * 4),
                                    i32(0),
                                ),
                            )

                    _if_else_void(n_loc + i32(4) <= rem_n, _st4, _st_tail)

            _if_void(m_loc < rem_m, _do_row_sk)


# ---------------------------------------------------------------------------
# Family A: 4-Wave Double-Buffered Async-G2S `A` + Preshuffled `W`/`S` (`s2`)
# ---------------------------------------------------------------------------


@cache
def _build_s2_gemm(
    c: NvFp4MidMConfig,
    *,
    preload: bool = False,
    inject_race: int = 0,
    drop_scale: bool = False,
):
    assert not c.pingpong and (c.mw, c.nw) in ((1, 4), (2, 2), (2, 4))
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    bm, bn, sk = c.bm, c.bn, c.sk
    mw, nw = c.mw, c.nw
    wm, wn = c.wm, c.wn
    waves = c.waves  # 4 or 8
    threads = c.threads  # 256 or 512
    w_cache = c.weight_cache
    sched_hints = c.sched_hints
    use_dma = c.use_dma

    # 2 stages of `bm_pad x 128` BF16 (`32..128 KiB <= 160 KiB` MI355X LDS).
    rows_per_chunk = 8 * waves  # 32 for 4-wave, 64 for 8-wave
    row_chunks = (bm + rows_per_chunk - 1) // rows_per_chunk
    bm_pad = row_chunks * rows_per_chunk
    chunk_bytes = rows_per_chunk * 128  # 4096 (4w) or 8192 (8w)
    a_panel_bytes = bm_pad * 128
    a_stage_bytes = 2 * a_panel_bytes
    total_lds_bytes = 2 * a_stage_bytes
    assert total_lds_bytes <= 163840
    # `ds_read_b128` immediate offset is 16-bit unsigned (`<= 65535`).
    s1_needs_vadd = (a_stage_bytes + (wm - 1) * 2048) > 65535

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    extra = f"_race{inject_race}" if inject_race else ""
    if drop_scale:
        extra += "_noscale"
    kname = f"glimmer_nvfp4_midm_{c.tag}{extra}"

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
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))  # 0..waves-1
        wave_m = (
            i32(0)
            if const_expr(mw == 1)
            else f.uniform_i32(wave.shrui(i32(1 if nw == 2 else 2)))
        )
        wave_n = (
            wave
            if const_expr(mw == 1)
            else f.uniform_i32(wave & i32(nw - 1))
        )
        col = lane & i32(15)
        part = lane.shrui(i32(4))

        m_blocks = f.uniform_i32((m_rows + i32(bm - 1)) // i32(bm))
        n_blocks = f.uniform_i32((n_cols + i32(bn - 1)) // i32(bn))
        split_id, m_block, n_block = _xcd_swizzle_grid(
            f, fx, f.uniform_i32(fx.block_idx.x), m_blocks, n_blocks, sk
        )

        if n_block < n_blocks:
            row0 = f.uniform_i32(m_block * i32(bm))
            col0 = f.uniform_i32(n_block * i32(bn))

            rem_m = m_rows - row0
            rem_m = (rem_m < i32(bm)).select(rem_m, i32(bm))
            rem_m = f.uniform_i32((rem_m > i32(0)).select(rem_m, i32(0)))
            rem_n = n_cols - col0
            rem_n = (rem_n < i32(bn)).select(rem_n, i32(bn))
            rem_n = f.uniform_i32((rem_n > i32(0)).select(rem_n, i32(0)))

            x_row_bytes = f.uniform_i32(k_cols << i32(1))
            rsrc_x = f.make_rsrc(
                p_x + i64(row0) * i64(x_row_bytes),
                i64(rem_m) * i64(x_row_bytes),
            )

            # Preshuffled W (`[n_tiles, k128, 64, 16]`) & S (`[n_tiles, k256, 64, 4]`):
            # 100%-coalesced 1024 B & 256 B streams with 1 shared voff VGPR each!
            n_tiles_tot = f.uniform_i32((n_cols + i32(15)).shrui(i32(4)))
            n_tile0 = f.uniform_i32(n_block * i32(bn // 16) + wave_n * i32(wn))
            rem_nt = n_tiles_tot - n_tile0
            rem_nt = (rem_nt > i32(0)).select(rem_nt, i32(0))
            tile_n16 = f.uniform_i32((rem_nt < i32(wn)).select(rem_nt, i32(wn)))

            w_tile_stride = f.uniform_i32(k_cols << i32(3))  # 8 * K bytes
            s_tile_stride = f.uniform_i32(k_cols)  # K bytes
            rsrc_w = f.make_rsrc(
                p_w + i64(n_tile0) * i64(w_tile_stride),
                i64(tile_n16) * i64(w_tile_stride),
            )
            rsrc_s = f.make_rsrc(
                p_s + i64(n_tile0) * i64(s_tile_stride),
                i64(tile_n16) * i64(s_tile_stride),
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))

            dma_r8 = lane.shrui(i32(3))
            dma_c16 = lane & i32(7)
            oob = i32(_OOB_SENTINEL)
            # Single wave-uniform SGPR base (ZERO SGPR->VGPR spills, ZERO k_rfl!).
            lds_dma_base = f.uniform_i32(smem + (wave << i32(10)))
            a_wr_voff = smem + ((wave * i32(64) + lane) << i32(4))

            # Slimmed `a_voffs` (`row_chunks` VGPRs only; panel 1 uses `soff + 128`!).
            a_voffs = []
            for t in range_constexpr(row_chunks):
                r_loc = i32(t * rows_per_chunk) + wave * i32(8) + dma_r8
                c_glob = _swiz_a_col16(fx, r_loc, dma_c16)
                voff_raw = r_loc * x_row_bytes + c_glob * i32(16)
                a_voffs.append((r_loc < rem_m).select(voff_raw, oob))

            # 4 base VGPRs shared across all `mi` & both stages -> 0 `v_add_u32`!
            a_panel = part.shrui(i32(1))
            a_cbase = (part & i32(1)) << i32(2)
            wm_row0 = i32(0) if const_expr(mw == 1) else (wave_m * i32(wm * 16))
            a_rd_voffs = [
                smem
                + (a_panel * i32(bm_pad) + wm_row0 + col) * i32(128)
                + _swiz_a_col16(fx, col, a_cbase + i32(s_idx)) * i32(16)
                for s_idx in range_constexpr(4)
            ]
            a_rd_voffs_s1 = (
                [v + i32(a_stage_bytes) for v in a_rd_voffs]
                if const_expr(s1_needs_vadd)
                else a_rd_voffs
            )
            s1_const_off = 0 if const_expr(s1_needs_vadd) else a_stage_bytes

            lane_x16 = lane << i32(4)
            lane_x4 = lane << i32(2)
            one_f32 = fx.as_ir_value(f32(1.0))

            def dma_a(stage: int, k128_idx):
                a_soff0 = f.uniform_i32(k128_idx << i32(8))
                a_soff1 = f.uniform_i32(a_soff0 + i32(128))
                st_off = stage * a_stage_bytes
                for p_idx in range_constexpr(2):
                    a_soff = a_soff0 if const_expr(p_idx == 0) else a_soff1
                    p_off = st_off + p_idx * a_panel_bytes
                    for t in range_constexpr(row_chunks):
                        f.dma_g2s_async_b128(
                            rsrc_x,
                            lds_dma_base + i32(p_off + t * chunk_bytes),
                            a_voffs[t],
                            a_soff,
                            0,
                        )

            def load_a_vgpr(k128_idx):
                a_soff0 = f.uniform_i32(k128_idx << i32(8))
                a_soff1 = f.uniform_i32(a_soff0 + i32(128))
                out_regs = []
                for p_idx in range_constexpr(2):
                    a_soff = a_soff0 if const_expr(p_idx == 0) else a_soff1
                    for t in range_constexpr(row_chunks):
                        out_regs.append(
                            f.buf_load_v4i32(
                                rsrc_x, a_voffs[t], a_soff, cache_modifier=0
                            )
                        )
                return out_regs

            def write_a_lds(stage: int, a_regs):
                st_off = stage * a_stage_bytes
                for p_idx in range_constexpr(2):
                    p_off = st_off + p_idx * a_panel_bytes
                    for t in range_constexpr(row_chunks):
                        f.lds_write_v4i32_off(
                            a_regs[p_idx * row_chunks + t],
                            a_wr_voff,
                            p_off + t * chunk_bytes,
                        )

            def load_w(k128_idx):
                w_soff = f.uniform_i32(k128_idx << i32(10))  # * 1024
                return [
                    f.buf_load_v4i32(
                        rsrc_w,
                        lane_x16,
                        f.uniform_i32(w_soff + i32(b) * w_tile_stride),
                        cache_modifier=w_cache,
                    )
                    for b in range_constexpr(wn)
                ]

            def load_s(k256_idx):
                s_soff = f.uniform_i32(k256_idx << i32(8))  # * 256
                return [
                    f.buf_load_i32(
                        rsrc_s,
                        lane_x4,
                        f.uniform_i32(s_soff + i32(b) * s_tile_stride),
                        cache_modifier=0,
                    )
                    for b in range_constexpr(wn)
                ]

            def decode_scales_lo(s_regs, *, hi: bool):
                if const_expr((wm >= 7) and (wn >= 4)):
                    return None
                return _decode_scale_lo(
                    f,
                    fx,
                    T,
                    Vec,
                    s_regs,
                    wn=wn,
                    shift_bits=16 if hi else 0,
                    one_f32=one_f32,
                    drop_scale=drop_scale,
                )

            def sync_stage():
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                if const_expr(inject_race != 1):
                    fx.rocdl.s_barrier()
                fx.rocdl.sched_barrier(0)

            def commit_a_and_sync(stage: int, a_regs):
                if const_expr(use_dma):
                    sync_stage()
                else:
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    write_a_lds(stage, a_regs)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    if const_expr(inject_race != 1):
                        fx.rocdl.s_barrier()
                    fx.rocdl.sched_barrier(0)

            # Deterministic uneven-safe BK=256 block partition across `sk` splits.
            total_blk256 = f.uniform_i32(k_cols.shrui(i32(8)))
            base_cnt = f.uniform_i32(total_blk256 // i32(sk))
            rem_blk = f.uniform_i32(total_blk256 % i32(sk))
            start_blk = f.uniform_i32(
                split_id * base_cnt
                + (split_id < rem_blk).select(split_id, rem_blk)
            )
            cnt_blk = f.uniform_i32(
                base_cnt + (split_id < rem_blk).select(i32(1), i32(0))
            )

            # Prologue: load A[h0] -> stage 0, prefetch W[h0] & S[blk0], full drain!
            k128_0 = f.uniform_i32(start_blk << i32(1))
            if const_expr(use_dma):
                dma_a(0, k128_0)
                a0_p = None
            else:
                a0_p = load_a_vgpr(k128_0)
            w0_p = load_w(k128_0)
            s0_p = load_s(start_blk)
            commit_a_and_sync(0, a0_p)

            n_acc = wm * wn
            init_acc = [
                fx.as_ir_value(Vec.filled(4, 0.0, f32))
                for _ in range_constexpr(n_acc)
            ]

            def _pack(p_acc, p_w, p_s):
                return [fx.as_ir_value(v) for v in (*p_acc, *p_w, *p_s)]

            def _unpack(vals):
                u_acc = vals[:n_acc]
                u_w = vals[n_acc : n_acc + wn]
                u_s = [i32(v) for v in vals[n_acc + wn : n_acc + 2 * wn]]
                return u_acc, u_w, u_s

            # Hot rolled loop over `cnt_blk - 1` full BK=256 blocks (2 stages/iter).
            main_iters = f.uniform_i32(
                ((cnt_blk - i32(1)) > i32(0)).select(cnt_blk - i32(1), i32(0))
            )
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.IndexCastOp(idx_ty, fx.as_ir_value(main_iters)).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pack(init_acc, w0_p, s0_p),
            )
            with f.InsertionPoint(loop.body):
                iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                k256 = f.uniform_i32(start_blk + iv)
                k128 = f.uniform_i32(k256 << i32(1))
                c_acc, c_w0, c_s = _unpack(list(loop.inner_iter_args))

                # Half 0: stage 0 active; refill dead stage 1 + prefetch W[h1].
                if const_expr(use_dma):
                    dma_a(1, k128 + i32(1))
                    a1_r = None
                else:
                    a1_r = load_a_vgpr(k128 + i32(1))
                w1 = load_w(k128 + i32(1))
                fx.rocdl.sched_barrier(0)
                sc0 = decode_scales_lo(c_s, hi=False)
                c_acc = _compute_half_interleaved(
                    f,
                    fx,
                    T,
                    Vec,
                    wm=wm,
                    wn=wn,
                    stage_const_off=0,
                    a_rd_voffs=a_rd_voffs,
                    w_cur=c_w0,
                    s0_table=sc0,
                    s_regs=c_s,
                    hi=False,
                    drop_scale=drop_scale,
                    accs=c_acc,
                    one_f32=one_f32,
                    sched_hints=sched_hints,
                )
                commit_a_and_sync(1, a1_r)

                # Half 1: stage 1 active; refill dead stage 0 + prefetch W[h0+1]/S[+1].
                if const_expr(use_dma):
                    dma_a(0, k128 + i32(2))
                    a0_nxt = None
                else:
                    a0_nxt = load_a_vgpr(k128 + i32(2))
                w0_nxt = load_w(k128 + i32(2))
                s_nxt = load_s(k256 + i32(1))
                fx.rocdl.sched_barrier(0)
                sc1 = decode_scales_lo(c_s, hi=True)
                c_acc = _compute_half_interleaved(
                    f,
                    fx,
                    T,
                    Vec,
                    wm=wm,
                    wn=wn,
                    stage_const_off=s1_const_off,
                    a_rd_voffs=a_rd_voffs_s1,
                    w_cur=w1,
                    s0_table=sc1,
                    s_regs=c_s,
                    hi=True,
                    drop_scale=drop_scale,
                    accs=c_acc,
                    one_f32=one_f32,
                    sched_hints=sched_hints,
                )
                commit_a_and_sync(0, a0_nxt)
                scf.YieldOp(_pack(c_acc, w0_nxt, s_nxt))

            fin_acc, fin_w0, fin_s = _unpack(list(loop.results))

            # Drain final BK=256 block (Half 0 -> sync -> Half 1).
            k256_last = f.uniform_i32(start_blk + main_iters)
            k128_last = f.uniform_i32(k256_last << i32(1))
            if const_expr(use_dma):
                dma_a(1, k128_last + i32(1))
                a1_last = None
            else:
                a1_last = load_a_vgpr(k128_last + i32(1))
            w1_last = load_w(k128_last + i32(1))
            fx.rocdl.sched_barrier(0)
            sc0_last = decode_scales_lo(fin_s, hi=False)
            fin_acc = _compute_half_interleaved(
                f,
                fx,
                T,
                Vec,
                wm=wm,
                wn=wn,
                stage_const_off=0,
                a_rd_voffs=a_rd_voffs,
                w_cur=fin_w0,
                s0_table=sc0_last,
                s_regs=fin_s,
                hi=False,
                drop_scale=drop_scale,
                accs=fin_acc,
                one_f32=one_f32,
                sched_hints=sched_hints,
            )
            commit_a_and_sync(1, a1_last)
            sc1_last = decode_scales_lo(fin_s, hi=True)
            fin_acc = _compute_half_interleaved(
                f,
                fx,
                T,
                Vec,
                wm=wm,
                wn=wn,
                stage_const_off=s1_const_off,
                a_rd_voffs=a_rd_voffs_s1,
                w_cur=w1_last,
                s0_table=sc1_last,
                s_regs=fin_s,
                hi=True,
                drop_scale=drop_scale,
                accs=fin_acc,
                one_f32=one_f32,
                sched_hints=sched_hints,
            )

            _emit_epilogue(
                f,
                fx,
                Vec,
                sk=sk,
                wm=wm,
                wn=wn,
                wave_m=wave_m,
                wave_n=wave_n,
                row0=row0,
                col0=col0,
                rem_m=rem_m,
                rem_n=rem_n,
                m_rows=m_rows,
                n_cols=n_cols,
                split_id=split_id,
                p_g=p_g,
                p_y=p_y,
                col=col,
                part=part,
                accs=fin_acc,
            )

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
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    if waves == 4 and total_lds_bytes <= 81920 and wm * wn >= 24:
        launch.compile_hints["waves_per_eu"] = 2
    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Family B: 8-Wave Disjoint-Half Ping-Pong Async-G2S `A` + Preshuffled `W`/`S`
# ---------------------------------------------------------------------------


@cache
def _build_pp8_gemm(
    c: NvFp4MidMConfig,
    *,
    preload: bool = False,
    inject_race: int = 0,
    drop_scale: bool = False,
):
    assert c.pingpong and c.mw == 2 and c.nw == 4
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    bm, bn, sk = c.bm, c.bn, c.sk
    wm, wn = c.wm, c.wn
    threads = c.threads  # 512
    w_cache = c.weight_cache
    sched_hints = c.sched_hints
    use_dma = c.use_dma

    half_m = bm // 2  # 32 or 64
    half_panel_bytes = half_m * 128
    half_stage_bytes = 2 * half_panel_bytes  # 8 KiB (bm=64) or 16 KiB (bm=128)
    wg_lds_stride = 2 * half_stage_bytes  # 2 stages per disjoint wavegroup
    total_lds_bytes = 2 * wg_lds_stride  # 32 KiB (bm=64) or 64 KiB (bm=128)
    row_chunks = half_m // 32  # 1 for bm=64, 2 for bm=128
    assert total_lds_bytes <= 65536

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    extra = f"_race{inject_race}" if inject_race else ""
    if drop_scale:
        extra += "_noscale"
    kname = f"glimmer_nvfp4_midm_{c.tag}{extra}"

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
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))  # 0..7
        wave_m = f.uniform_i32(wave.shrui(i32(2)))  # 0 or 1
        wave_n = f.uniform_i32(wave & i32(3))  # 0..3
        col = lane & i32(15)
        part = lane.shrui(i32(4))

        m_blocks = f.uniform_i32((m_rows + i32(bm - 1)) // i32(bm))
        n_blocks = f.uniform_i32((n_cols + i32(bn - 1)) // i32(bn))
        split_id, m_block, n_block = _xcd_swizzle_grid(
            f, fx, f.uniform_i32(fx.block_idx.x), m_blocks, n_blocks, sk
        )

        if n_block < n_blocks:
            row0 = f.uniform_i32(m_block * i32(bm))
            col0 = f.uniform_i32(n_block * i32(bn))

            rem_m = m_rows - row0
            rem_m = (rem_m < i32(bm)).select(rem_m, i32(bm))
            rem_m = f.uniform_i32((rem_m > i32(0)).select(rem_m, i32(0)))
            rem_n = n_cols - col0
            rem_n = (rem_n < i32(bn)).select(rem_n, i32(bn))
            rem_n = f.uniform_i32((rem_n > i32(0)).select(rem_n, i32(0)))

            x_row_bytes = f.uniform_i32(k_cols << i32(1))
            rsrc_x = f.make_rsrc(
                p_x + i64(row0) * i64(x_row_bytes),
                i64(rem_m) * i64(x_row_bytes),
            )

            n_tiles_tot = f.uniform_i32((n_cols + i32(15)).shrui(i32(4)))
            n_tile0 = f.uniform_i32(n_block * i32(bn // 16) + wave_n * i32(wn))
            rem_nt = n_tiles_tot - n_tile0
            rem_nt = (rem_nt > i32(0)).select(rem_nt, i32(0))
            tile_n16 = f.uniform_i32((rem_nt < i32(wn)).select(rem_nt, i32(wn)))

            w_tile_stride = f.uniform_i32(k_cols << i32(3))
            s_tile_stride = f.uniform_i32(k_cols)
            rsrc_w = f.make_rsrc(
                p_w + i64(n_tile0) * i64(w_tile_stride),
                i64(tile_n16) * i64(w_tile_stride),
            )
            rsrc_s = f.make_rsrc(
                p_s + i64(n_tile0) * i64(s_tile_stride),
                i64(tile_n16) * i64(s_tile_stride),
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            lds_my_half = f.uniform_i32(smem + wave_m * i32(wg_lds_stride))
            # Single wave-uniform SGPR base (ZERO SGPR->VGPR spills, ZERO k_rfl!).
            lds_dma_base = f.uniform_i32(lds_my_half + (wave_n << i32(10)))
            a_wr_voff = lds_my_half + ((wave_n * i32(64) + lane) << i32(4))

            dma_r8 = lane.shrui(i32(3))
            dma_c16 = lane & i32(7)
            oob = i32(_OOB_SENTINEL)

            a_voffs = []
            a_lds_const_offs = []
            for p_idx in range_constexpr(2):
                for t in range_constexpr(row_chunks):
                    r_in_half = i32(t * 32) + wave_n * i32(8) + dma_r8
                    r_glob = wave_m * i32(half_m) + r_in_half
                    c_glob = _swiz_a_col16(fx, r_in_half, dma_c16)
                    voff_raw = (
                        r_glob * x_row_bytes + i32(p_idx * 128) + c_glob * i32(16)
                    )
                    a_voffs.append((r_glob < rem_m).select(voff_raw, oob))
                    a_lds_const_offs.append(p_idx * half_panel_bytes + t * 4096)

            a_panel = part.shrui(i32(1))
            a_cbase = (part & i32(1)) << i32(2)
            a_rd_voffs = [
                lds_my_half
                + (a_panel * i32(half_m) + col) * i32(128)
                + _swiz_a_col16(fx, col, a_cbase + i32(s_idx)) * i32(16)
                for s_idx in range_constexpr(4)
            ]

            lane_x16 = lane << i32(4)
            lane_x4 = lane << i32(2)
            one_f32 = fx.as_ir_value(f32(1.0))

            def dma_a_half(stage: int, k128_idx):
                a_soff = k128_idx << i32(8)
                st_off = stage * half_stage_bytes
                for idx in range_constexpr(2 * row_chunks):
                    f.dma_g2s_async_b128(
                        rsrc_x,
                        lds_dma_base + i32(st_off + a_lds_const_offs[idx]),
                        a_voffs[idx],
                        a_soff,
                        0,
                    )

            def load_a_vgpr(k128_idx):
                a_soff = f.uniform_i32(k128_idx << i32(8))
                return [
                    f.buf_load_v4i32(rsrc_x, a_voffs[idx], a_soff, cache_modifier=0)
                    for idx in range_constexpr(2 * row_chunks)
                ]

            def write_a_lds(stage: int, a_regs):
                st_off = stage * half_stage_bytes
                for idx in range_constexpr(2 * row_chunks):
                    f.lds_write_v4i32_off(
                        a_regs[idx], a_wr_voff, st_off + a_lds_const_offs[idx]
                    )

            def load_w(k128_idx):
                w_soff = f.uniform_i32(k128_idx << i32(10))
                return [
                    f.buf_load_v4i32(
                        rsrc_w,
                        lane_x16,
                        f.uniform_i32(w_soff + i32(b) * w_tile_stride),
                        cache_modifier=w_cache,
                    )
                    for b in range_constexpr(wn)
                ]

            def load_s(k256_idx):
                s_soff = f.uniform_i32(k256_idx << i32(8))
                return [
                    f.buf_load_i32(
                        rsrc_s,
                        lane_x4,
                        f.uniform_i32(s_soff + i32(b) * s_tile_stride),
                        cache_modifier=0,
                    )
                    for b in range_constexpr(wn)
                ]

            def decode_scales_lo(s_regs, *, hi: bool):
                if const_expr((wm >= 7) and (wn >= 4)):
                    return None
                return _decode_scale_lo(
                    f,
                    fx,
                    T,
                    Vec,
                    s_regs,
                    wn=wn,
                    shift_bits=16 if hi else 0,
                    one_f32=one_f32,
                    drop_scale=drop_scale,
                )

            def pp_half(
                stage: int,
                *,
                has_nxt: bool,
                k128_nxt,
                has_nxt_s: bool,
                k256_s_nxt,
                w_cur,
                s0_table,
                s_regs,
                hi: bool,
                accs,
            ):
                # Phase A (prio=0, while peer wavegroup executes prio=1 MFMAs!):
                # Issue next A load/DMA into dead `(1 - stage)` + next W/S loads.
                if const_expr(has_nxt):
                    if const_expr(use_dma):
                        dma_a_half(1 - stage, k128_nxt)
                        a_nxt = None
                    else:
                        a_nxt = load_a_vgpr(k128_nxt)
                    w_nxt = load_w(k128_nxt)
                else:
                    a_nxt = None
                    w_nxt = w_cur
                if const_expr(has_nxt_s):
                    s_nxt = load_s(k256_s_nxt)
                else:
                    s_nxt = None
                fx.rocdl.sched_barrier(0)
                if const_expr(inject_race != 1):
                    fx.rocdl.s_barrier()  # Bar A: enter prio=1 compute slot!
                fx.rocdl.sched_barrier(0)

                # Phase B (prio=1 interleaved MFMA+VALU burst, peer is in Phase A!):
                fx.rocdl.s_setprio(1)
                out_acc = _compute_half_interleaved(
                    f,
                    fx,
                    T,
                    Vec,
                    wm=wm,
                    wn=wn,
                    stage_const_off=stage * half_stage_bytes,
                    a_rd_voffs=a_rd_voffs,
                    w_cur=w_cur,
                    s0_table=s0_table,
                    s_regs=s_regs,
                    hi=hi,
                    drop_scale=drop_scale,
                    accs=accs,
                    one_f32=one_f32,
                    sched_hints=sched_hints,
                )
                fx.rocdl.s_setprio(0)
                # Full bracketed drain before Bar B: `stage` is now DEAD AND
                # `(1 - stage)` A + `w_nxt` + `s_nxt` are ALL 100% LANDED!
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                if const_expr(not use_dma and has_nxt):
                    write_a_lds(1 - stage, a_nxt)
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(inject_race != 1):
                    fx.rocdl.s_barrier()  # Bar B: 2 barriers/half-step total!
                fx.rocdl.sched_barrier(0)
                return out_acc, w_nxt, s_nxt

            # Deterministic uneven-safe BK=256 partition (`cnt_blk >= 1`).
            total_blk256 = f.uniform_i32(k_cols.shrui(i32(8)))
            base_cnt = f.uniform_i32(total_blk256 // i32(sk))
            rem_blk = f.uniform_i32(total_blk256 % i32(sk))
            start_blk = f.uniform_i32(
                split_id * base_cnt
                + (split_id < rem_blk).select(split_id, rem_blk)
            )
            cnt_blk = f.uniform_i32(
                base_cnt + (split_id < rem_blk).select(i32(1), i32(0))
            )

            # Prologue: load stage 0 (A[0]) + W[0] + S[0], full drain, then
            # stagger wave_m == 1 by 1 barrier for true disjoint-half pp8!
            k128_0 = f.uniform_i32(start_blk << i32(1))
            if const_expr(use_dma):
                dma_a_half(0, k128_0)
                a0_p = None
            else:
                a0_p = load_a_vgpr(k128_0)
            w0_p = load_w(k128_0)
            s0_p = load_s(start_blk)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(not use_dma):
                write_a_lds(0, a0_p)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(inject_race != 1):
                fx.rocdl.s_barrier()
                if wave_m == i32(1):
                    fx.rocdl.s_barrier()
            fx.rocdl.sched_barrier(0)

            n_acc = wm * wn
            init_acc = [
                fx.as_ir_value(Vec.filled(4, 0.0, f32))
                for _ in range_constexpr(n_acc)
            ]

            def _pack(p_acc, p_w, p_s):
                return [fx.as_ir_value(v) for v in (*p_acc, *p_w, *p_s)]

            def _unpack(vals):
                u_acc = vals[:n_acc]
                u_w = vals[n_acc : n_acc + wn]
                u_s = [i32(v) for v in vals[n_acc + wn : n_acc + 2 * wn]]
                return u_acc, u_w, u_s

            # Hot loop over `cnt_blk - 1` full BK=256 blocks.
            main_iters = f.uniform_i32(
                ((cnt_blk - i32(1)) > i32(0)).select(cnt_blk - i32(1), i32(0))
            )
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 0).result,
                arith.IndexCastOp(idx_ty, fx.as_ir_value(main_iters)).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pack(init_acc, w0_p, s0_p),
            )
            with f.InsertionPoint(loop.body):
                iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                k256 = f.uniform_i32(start_blk + iv)
                k128 = f.uniform_i32(k256 << i32(1))
                c_acc, c_w0, c_s = _unpack(list(loop.inner_iter_args))

                sc0 = decode_scales_lo(c_s, hi=False)
                c_acc, w1, _ = pp_half(
                    0,
                    has_nxt=True,
                    k128_nxt=k128 + i32(1),
                    has_nxt_s=False,
                    k256_s_nxt=k256,
                    w_cur=c_w0,
                    s0_table=sc0,
                    s_regs=c_s,
                    hi=False,
                    accs=c_acc,
                )
                sc1 = decode_scales_lo(c_s, hi=True)
                c_acc, w0_nxt, s_nxt = pp_half(
                    1,
                    has_nxt=True,
                    k128_nxt=k128 + i32(2),
                    has_nxt_s=True,
                    k256_s_nxt=k256 + i32(1),
                    w_cur=w1,
                    s0_table=sc1,
                    s_regs=c_s,
                    hi=True,
                    accs=c_acc,
                )
                scf.YieldOp(_pack(c_acc, w0_nxt, s_nxt))

            fin_acc, fin_w0, fin_s = _unpack(list(loop.results))

            # Drain final BK=256 block.
            k256_last = f.uniform_i32(start_blk + main_iters)
            k128_last = f.uniform_i32(k256_last << i32(1))
            sc0_last = decode_scales_lo(fin_s, hi=False)
            fin_acc, w1_last, _ = pp_half(
                0,
                has_nxt=True,
                k128_nxt=k128_last + i32(1),
                has_nxt_s=False,
                k256_s_nxt=k256_last,
                w_cur=fin_w0,
                s0_table=sc0_last,
                s_regs=fin_s,
                hi=False,
                accs=fin_acc,
            )
            sc1_last = decode_scales_lo(fin_s, hi=True)
            fin_acc, _, _ = pp_half(
                1,
                has_nxt=False,
                k128_nxt=k128_last,
                has_nxt_s=False,
                k256_s_nxt=k256_last,
                w_cur=w1_last,
                s0_table=sc1_last,
                s_regs=fin_s,
                hi=True,
                accs=fin_acc,
            )

            # Balance prologue stagger so all 8 waves hit identical barrier count.
            if const_expr(inject_race != 1):  # noqa: SIM102
                if wave_m == i32(0):
                    fx.rocdl.s_barrier()

            _emit_epilogue(
                f,
                fx,
                Vec,
                sk=sk,
                wm=wm,
                wn=wn,
                wave_m=wave_m,
                wave_n=wave_n,
                row0=row0,
                col0=col0,
                rem_m=rem_m,
                rem_n=rem_n,
                m_rows=m_rows,
                n_cols=n_cols,
                split_id=split_id,
                p_g=p_g,
                p_y=p_y,
                col=col,
                part=part,
                accs=fin_acc,
            )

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
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Deterministic 0-LDS 64-Bit Split-K FP32 -> BF16 Reduce (`sk in {2, 4}`)
# ---------------------------------------------------------------------------


@cache
def build_nvfp4_midm_reduce(sk: int, *, preload: bool = False):
    """Build 0-LDS fixed-order FP32 split-K reduce + global scale + RNE BF16."""
    assert sk in (2, 3, 4), f"Unsupported sk={sk}"
    f = _fly()
    fx, Vec = f.fx, f.Vec
    arith = f.arith
    range_constexpr = f.range_constexpr
    threads = 256

    @f.flyc.kernel(
        name=f"glimmer_nvfp4_midm_reduce_sk{sk}",
        known_block_size=[threads, 1, 1],
    )
    @kernargs_first("p_tmp", "p_g", "p_y", "n_elems", force=preload)
    def kernel(
        p_tmp: fx.Int64,
        p_g: fx.Int64,
        p_y: fx.Int64,
        n_elems: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        gid = i64(fx.block_idx.x) * i64(threads) + i64(fx.thread_idx.x)
        base_elem = gid << i64(2)
        g_scale = f.gload_f32(p_g)
        slice_bytes = n_elems << i64(2)

        if base_elem + i64(4) <= n_elems:
            acc = f.gload_v4f32(p_tmp + (base_elem << i64(2)))
            for s_i in range_constexpr(1, sk):
                other = f.gload_v4f32(
                    p_tmp + i64(s_i) * slice_bytes + (base_elem << i64(2))
                )
                acc = arith.AddFOp(acc, other).result
            vv = Vec(acc)
            bf0 = f.pk_bf16(f32(vv[0]) * g_scale, f32(vv[1]) * g_scale)
            bf1 = f.pk_bf16(f32(vv[2]) * g_scale, f32(vv[3]) * g_scale)
            f.gstore_v2i32(
                Vec.from_elements([bf0, bf1], i32), p_y + (base_elem << i64(1))
            )
        elif base_elem < n_elems:
            for j in range_constexpr(4):
                e_idx = base_elem + i64(j)
                if e_idx < n_elems:
                    v_sum = f.gload_f32(p_tmp + (e_idx << i64(2)))
                    for s_i in range_constexpr(1, sk):
                        v_sum = v_sum + f.gload_f32(
                            p_tmp + i64(s_i) * slice_bytes + (e_idx << i64(2))
                        )
                    f.gstore_i16(f.bf16_i16(v_sum * g_scale), p_y + (e_idx << i64(1)))

    @f.flyc.jit
    def launch(
        p_tmp: fx.Int64,
        p_g: fx.Int64,
        p_y: fx.Int64,
        n_elems: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(p_tmp=p_tmp, p_g=p_g, p_y=p_y, n_elems=n_elems).launch(
            grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return preload_kernargs(launch, force=preload)


def build_nvfp4_midm_kernel(
    c: NvFp4MidMConfig,
    *,
    preload: bool = False,
    inject_race: int = 0,
    drop_scale: bool = False,
):
    """Build either Family A (`s2`) or Family B (`pp8`) kernel for config `c`."""
    if c.pingpong:
        return _build_pp8_gemm(
            c, preload=preload, inject_race=inject_race, drop_scale=drop_scale
        )
    return _build_s2_gemm(
        c, preload=preload, inject_race=inject_race, drop_scale=drop_scale
    )


# ---------------------------------------------------------------------------
# Public Runtime & Warmup Entrypoints
# ---------------------------------------------------------------------------


def _run(launch, *args, device: torch.device | None = None) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    stream = (
        torch.cuda.current_stream(device)
        if device is not None
        else torch.cuda.current_stream()
    )
    _run_compiled(launch, *args, stream)


def _get_splitk_workspace(x: torch.Tensor, num_elems: int) -> torch.Tensor:
    buf = _SPLITK_WORKSPACE.get(x.device)
    if buf is not None and buf.numel() >= num_elems:
        return buf[:num_elems]
    if torch.cuda.is_current_stream_capturing():
        return x.new_empty((num_elems,), dtype=torch.float32)
    alloc_elems = ((num_elems + 1048575) // 1048576) * 1048576
    buf = torch.empty((alloc_elems,), dtype=torch.float32, device=x.device)
    _SPLITK_WORKSPACE[x.device] = buf
    return buf[:num_elems]


def nvfp4_w4a16_midm_preshuffled(
    x: torch.Tensor,
    w_shuf: torch.Tensor,
    s_shuf: torch.Tensor,
    g: torch.Tensor,
    *,
    n_orig: int | None = None,
    config: NvFp4MidMConfig | None = None,
    inject_race: int = 0,
    drop_scale: bool = False,
) -> torch.Tensor:
    """Execute native FlyDSL gfx950 NVFP4 Mid-M GEMM on preshuffled `(w_shuf, s_shuf)`."""
    m, k = x.shape
    n_tiles = w_shuf.shape[0]
    n = n_orig if n_orig is not None else (n_tiles * 16)
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0 or n == 0:
        return y
    assert k >= _BLOCK_K and k % _BLOCK_K == 0
    if not x.is_contiguous() or x.data_ptr() % 16 != 0:
        x = x.contiguous()
        if x.data_ptr() % 16 != 0:
            x = x.clone()

    total_blk256 = k // _BLOCK_K
    c = (
        _clamp_sk(config, total_blk256)
        if config is not None
        else pick_nvfp4_midm_config(m, n, k)
    )
    m_blocks = -(-m // c.bm)
    n_blocks = -(-n // c.bn)
    grid = m_blocks * n_blocks * c.sk
    use_preload = preload_enabled()

    fn = build_nvfp4_midm_kernel(
        c, preload=use_preload, inject_race=inject_race, drop_scale=drop_scale
    )
    if c.sk == 1:
        _run(
            fn,
            x.data_ptr(),
            w_shuf.data_ptr(),
            s_shuf.data_ptr(),
            g.data_ptr(),
            y.data_ptr(),
            m,
            n,
            k,
            grid,
            device=x.device,
        )
    else:
        n_elems = m * n
        tmp = _get_splitk_workspace(x, c.sk * n_elems)
        _run(
            fn,
            x.data_ptr(),
            w_shuf.data_ptr(),
            s_shuf.data_ptr(),
            g.data_ptr(),
            tmp.data_ptr(),
            m,
            n,
            k,
            grid,
            device=x.device,
        )
        red_grid = (n_elems + 1023) // 1024
        _run(
            build_nvfp4_midm_reduce(c.sk, preload=use_preload),
            tmp.data_ptr(),
            g.data_ptr(),
            y.data_ptr(),
            n_elems,
            red_grid,
            device=x.device,
        )
    return y


def nvfp4_w4a16_midm(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    *,
    config: NvFp4MidMConfig | None = None,
    inject_race: int = 0,
    drop_scale: bool = False,
) -> torch.Tensor:
    """Convenience wrapper that preshuffles `(w, s)` lazily and executes Mid-M GEMM."""
    w_shuf, s_shuf = get_or_preshuffle_weights(w, s)
    return nvfp4_w4a16_midm_preshuffled(
        x,
        w_shuf,
        s_shuf,
        g,
        n_orig=w.shape[0],
        config=config,
        inject_race=inject_race,
        drop_scale=drop_scale,
    )


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def warm_up(
    w_shuf: torch.Tensor,
    s_shuf: torch.Tensor,
    g: torch.Tensor,
    *,
    n_orig: int,
    k: int,
    max_rows: int = DEFAULT_MAX_M,
) -> int:
    """Precompile every distinct Mid-M tile & reduce kernel reachable for `(n_orig, k)`.

    Also pre-grows `_SPLITK_WORKSPACE` to the maximum `sk * m * n_orig` across
    all eligible buckets so subsequent HIP-graph captures perform zero temp
    allocations and zero late JIT compilations.
    """
    if not _on_gfx950() or k < _BLOCK_K or k % _BLOCK_K != 0:
        return 0
    compiled: set[NvFp4MidMConfig] = set()
    max_sk_elems = 0
    seen_rows: set[int] = set()
    for rows in MIDM_WARMUP_ROWS:
        m = min(rows, max_rows)
        if m in seen_rows or m <= 0:
            continue
        seen_rows.add(m)
        if not supports_nvfp4_midm(m, n_orig, k):
            continue
        c = pick_nvfp4_midm_config(m, n_orig, k)
        if c.sk > 1:
            max_sk_elems = max(max_sk_elems, c.sk * m * n_orig)
        if c in compiled:
            continue
        compiled.add(c)
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=w_shuf.device)
        nvfp4_w4a16_midm_preshuffled(x, w_shuf, s_shuf, g, n_orig=n_orig, config=c)
    if max_sk_elems > 0:
        _get_splitk_workspace(w_shuf, max_sk_elems)
    return len(compiled)
