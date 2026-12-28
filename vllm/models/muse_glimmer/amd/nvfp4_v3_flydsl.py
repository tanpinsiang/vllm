# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950, MI355X) Direct NVFP4 W4A16 GEMM v3.

Targets BOTH:
  1. `c1` (`1 <= M <= 32`): beats Triton `_gemm + _reduce` on `target_qkv_proj`
     (`8704x6656`) AND beats `nvfp4_v2_flydsl` across all Glimmer decode shapes.
  2. `c4 / c16 / c32` (`33 <= M <= 192`): beats 4x-larger cached BF16 `rocBLAS
     addmm` by exploiting NVFP4's 3.56x HBM3e weight bandwidth advantage with
     high-reuse tiled MFMA compute.

Core CDNA4 (`gfx950`) architectural upgrades over `nvfp4_v2_flydsl.py`:
  - **100% Native FlyDSL MLIR/ROCDL** — zero HIP, zero Triton, zero inline asm,
    zero `aiter` dependency, and **zero weight repacking** (consumes on-disk
    `[N, K/2] uint8` E2M1 weights, `[N, K/16] float8_e4m3fn/uint8` block-16
    scales, and `[1] f32` global scale directly).
  - **Cooperative Shared-`A` Direct Async Global-to-LDS 128-bit DMA**
    (`rocdl.raw_ptr_buffer_load_async_lds`, `buffer_load_dwordx4 ... offen lds`):
      * Eliminates 100% of K-loop `ds_write` instructions and prefetch VGPRs.
      * Shares activations `A` across all `nw` N-waves in the workgroup,
        slashing `A` global L2 traffic and load instructions by `4x-8x` vs `v2`.
      * Streams `W` (`BK = 256` = 128 B/row = 1 full cache line) with `aux=2`
        (`nt` non-temporal streaming) at 100% cache-line utilization.
      * Loads `S` (`16 B/row`) L1-cached (NO `nt`, 87.5% L1 hit rate) +
        `ds_bpermute` (zero LDS for scales) + native CDNA4
        `v_cvt_scalef32_pk_f32_fp8` (bit-exact OCP E4M3FN).
  - **Provably 0-Bank-Conflict 64-Bank XOR Swizzle + Single-Op `ds_read_b128`:**
      * `swiz_col16(r, c) = c ^ ((r >> 1) & 7)` on 128-byte rows for BOTH `W`
        and both 128-byte half-panels of `A` -> 16-lane quarter-waves hit all
        64 distinct LDS banks (`0` extra cycles on `rocjitsu --plugin lds-banks`).
      * Cuts LDS read ops in half vs `v2`'s split-b64 reads.
  - **2-Stage Double-Buffered Rolled Pipeline (`0` K-loop `vmcnt(0)`):**
      * Runtime `k_cols` parameter -> one compiled `.hsaco` serves all `K % 256 == 0`
        Glimmer widths (`1536, 4096, 6656, 19968, 33280`) for fast warmup and
        zero late JIT.
      * Unrolled-by-2 rolled `scf.ForOp` overlaps `W[b+1]/S[b+1]` across ALL
        8 MFMA substeps and overlaps `A1[b]` / `A0[b+1]` across halves with
        strictly positive `vmcnt(NA)` / `vmcnt(NW+NS)` waits (`kloop_vm0 == 0`).
  - **Zero-LDS Coalesced Epilogue (`kw == 1`) & 0-Conflict `ds_b128` (`kw > 1`):**
      * Calls `v_mfma_f32_16x16x32_bf16(b_bf, a_bf, acc)` so every lane owns
        4 contiguous output columns `(n0..n0+3)` of the same row `m` ->
        direct FP32 `g_scale` + `v_cvt_pk_bf16_f32` + `buffer_store_dwordx2`!
  - **8-XCD-Aware Bijective WG Swizzling & `KARG_PRELOAD` (`13` dwords <= 14):**
      * Keeps all `m_blocks` and K-splits of an N-tile on the same XCD L2.
      * All 13 GEMM kernarg dwords (7 on `v3_reduce`) fit inside preloaded
        CDNA4 user SGPRs (`kernarg_preload_length == 13` / `7`).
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

_BLOCK_K = 256  # 16 NVFP4 block-16 scale groups = 128 B packed weights/row
_XCDS = 8
# CDNA (gfx9xx) AMD buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
# Guaranteed OOB offset (< 2^31) that never wraps when added to soffset <= 128 KB.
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

# Warmup row buckets covering c1 (1..32), c4 (48..64), c16 (96..128), c32 (192).
V3_WARMUP_ROWS: tuple[int, ...] = (1, 16, 32, 48, 64, 96, 128, 192)

# Reusable FP32 split-K workspace cache keyed by device (HIP-graph capture safe).
_SPLITK_WORKSPACE: dict[torch.device, torch.Tensor] = {}
# Persistent zero-initialized per-tile atomic counters for fused split-K reduce.
_SPLITK_COUNTERS: dict[torch.device, torch.Tensor] = {}


@dataclass(frozen=True)
class NvFp4V3Config:
    """One compiled FlyDSL gfx950 direct NVFP4 v3 W4A16 GEMM kernel variant.

    Independent of runtime `(M, N, K)` — one compiled `.hsaco` serves any
    Glimmer projection with `K % 256 == 0` and `K // 256 >= sk * kw`.
    """

    bm: int  # M tile rows per WG (16, 32, 64)
    bn: int  # N tile cols per WG (32, 64, 128)
    mw: int  # waves along M per K-group
    nw: int  # waves along N per K-group
    kw: int = 1  # in-WG K-split groups (1 = zero LDS epilogue)
    sk: int = 1  # inter-WG split-K (1 = 1-pass zero reduce; >1 = 2-pass)
    weight_cache: int = 2  # 2 = nt non-temporal streaming on 128B-coalesced W

    def __post_init__(self) -> None:
        gw = self.mw * self.nw
        assert self.bm % (self.mw * 16) == 0, f"bm={self.bm} not div by mw*16"
        assert self.bn % (self.nw * 16) == 0, f"bn={self.bn} not div by nw*16"
        assert (self.bm * 256) % (gw * 1024) == 0, (
            f"A half bytes {self.bm * 256} not div by gw*1024 ({gw * 1024})"
        )
        assert (self.bn * 128) % (gw * 1024) == 0, (
            f"W bytes {self.bn * 128} not div by gw*1024 ({gw * 1024})"
        )
        assert self.kw >= 1 and self.sk >= 1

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
    def a_dmas(self) -> int:
        return (self.bm * 256) // (self.group_waves * 1024)

    @property
    def w_dmas(self) -> int:
        return (self.bn * 128) // (self.group_waves * 1024)

    @property
    def tag(self) -> str:
        return (
            f"{self.bm}x{self.bn}_{self.mw}x{self.nw}x{self.kw}"
            f"_sk{self.sk}_c{self.weight_cache}"
        )


# ---------------------------------------------------------------------------
# Named production & silicon-sweep configurations (all LDS <= 64 KB)
# ---------------------------------------------------------------------------

# Small-M (1 <= M <= 16) configs (1 M-block -> nt weight streaming c=2):
CFG_16X32_1X2X4_SK1 = NvFp4V3Config(16, 32, 1, 2, kw=4, sk=1, weight_cache=2)
CFG_16X32_1X2X2_SK1 = NvFp4V3Config(16, 32, 1, 2, kw=2, sk=1, weight_cache=2)
CFG_16X64_1X4X2_SK1 = NvFp4V3Config(16, 64, 1, 4, kw=2, sk=1, weight_cache=2)
CFG_16X64_1X4X1_SK1 = NvFp4V3Config(16, 64, 1, 4, kw=1, sk=1, weight_cache=2)
CFG_16X64_1X4X1_SK2 = NvFp4V3Config(16, 64, 1, 4, kw=1, sk=2, weight_cache=2)
CFG_16X64_1X4X1_SK3 = NvFp4V3Config(16, 64, 1, 4, kw=1, sk=3, weight_cache=2)
CFG_16X64_1X4X1_SK4 = NvFp4V3Config(16, 64, 1, 4, kw=1, sk=4, weight_cache=2)
CFG_16X64_1X4X1_SK5 = NvFp4V3Config(16, 64, 1, 4, kw=1, sk=5, weight_cache=2)
CFG_16X64_1X4X1_SK7 = NvFp4V3Config(16, 64, 1, 4, kw=1, sk=7, weight_cache=2)
CFG_16X128_1X4X1_SK1 = NvFp4V3Config(16, 128, 1, 4, kw=1, sk=1, weight_cache=2)
CFG_16X128_1X4X1_SK3 = NvFp4V3Config(16, 128, 1, 4, kw=1, sk=3, weight_cache=2)
CFG_16X128_1X4X1_SK4 = NvFp4V3Config(16, 128, 1, 4, kw=1, sk=4, weight_cache=2)
CFG_16X128_1X4X1_SK6 = NvFp4V3Config(16, 128, 1, 4, kw=1, sk=6, weight_cache=2)
CFG_16X128_1X4X1_SK7 = NvFp4V3Config(16, 128, 1, 4, kw=1, sk=7, weight_cache=2)
CFG_16X128_1X4X1_SK13 = NvFp4V3Config(16, 128, 1, 4, kw=1, sk=13, weight_cache=2)

# Medium-small M (17 <= M <= 32, plus M=48/96 multi-M-block L2-cached c=0):
CFG_32X32_2X2X2_SK1 = NvFp4V3Config(32, 32, 2, 2, kw=2, sk=1, weight_cache=2)
CFG_32X64_1X4X1_SK1 = NvFp4V3Config(32, 64, 1, 4, kw=1, sk=1, weight_cache=2)
CFG_32X64_1X4X1_SK1_C0 = NvFp4V3Config(32, 64, 1, 4, kw=1, sk=1, weight_cache=0)
CFG_32X64_1X4X1_SK2 = NvFp4V3Config(32, 64, 1, 4, kw=1, sk=2, weight_cache=2)
CFG_32X64_1X4X1_SK3 = NvFp4V3Config(32, 64, 1, 4, kw=1, sk=3, weight_cache=2)
CFG_32X64_1X4X1_SK4 = NvFp4V3Config(32, 64, 1, 4, kw=1, sk=4, weight_cache=2)
CFG_32X64_2X2X1_SK1 = NvFp4V3Config(32, 64, 2, 2, kw=1, sk=1, weight_cache=2)
CFG_32X128_1X4X1_SK1 = NvFp4V3Config(32, 128, 1, 4, kw=1, sk=1, weight_cache=2)
CFG_32X128_1X4X1_SK1_C0 = NvFp4V3Config(32, 128, 1, 4, kw=1, sk=1, weight_cache=0)
CFG_32X128_1X4X1_SK3 = NvFp4V3Config(32, 128, 1, 4, kw=1, sk=3, weight_cache=2)
CFG_32X128_1X4X1_SK3_C0 = NvFp4V3Config(32, 128, 1, 4, kw=1, sk=3, weight_cache=0)
CFG_32X128_1X4X1_SK7 = NvFp4V3Config(32, 128, 1, 4, kw=1, sk=7, weight_cache=2)

# Medium M (33..192): c4 M=64 uses c=2; c16/c32 (M>64) reuse W in XCD L2 via c=0.
CFG_64X64_2X2X1_SK1 = NvFp4V3Config(64, 64, 2, 2, kw=1, sk=1, weight_cache=2)
CFG_64X64_2X2X1_SK1_C0 = NvFp4V3Config(64, 64, 2, 2, kw=1, sk=1, weight_cache=0)
CFG_64X64_2X2X1_SK2 = NvFp4V3Config(64, 64, 2, 2, kw=1, sk=2, weight_cache=2)
CFG_64X64_2X2X1_SK3 = NvFp4V3Config(64, 64, 2, 2, kw=1, sk=3, weight_cache=2)
CFG_64X128_2X4X1_SK1 = NvFp4V3Config(64, 128, 2, 4, kw=1, sk=1, weight_cache=2)
CFG_64X128_2X4X1_SK1_C0 = NvFp4V3Config(64, 128, 2, 4, kw=1, sk=1, weight_cache=0)
CFG_64X128_2X4X1_SK2 = NvFp4V3Config(64, 128, 2, 4, kw=1, sk=2, weight_cache=2)
CFG_64X128_2X4X1_SK2_C0 = NvFp4V3Config(64, 128, 2, 4, kw=1, sk=2, weight_cache=0)
CFG_64X128_2X4X1_SK3 = NvFp4V3Config(64, 128, 2, 4, kw=1, sk=3, weight_cache=2)
CFG_64X128_2X4X1_SK3_C0 = NvFp4V3Config(64, 128, 2, 4, kw=1, sk=3, weight_cache=0)
CFG_64X128_2X4X1_SK4 = NvFp4V3Config(64, 128, 2, 4, kw=1, sk=4, weight_cache=2)
CFG_64X128_1X4X1_SK1 = NvFp4V3Config(64, 128, 1, 4, kw=1, sk=1, weight_cache=2)
CFG_64X128_1X4X1_SK1_C0 = NvFp4V3Config(64, 128, 1, 4, kw=1, sk=1, weight_cache=0)
CFG_64X128_1X4X1_SK3 = NvFp4V3Config(64, 128, 1, 4, kw=1, sk=3, weight_cache=2)
CFG_64X128_1X4X1_SK3_C0 = NvFp4V3Config(64, 128, 1, 4, kw=1, sk=3, weight_cache=0)

# Optional silicon-pinned winner overrides: (m_bucket, N, K) -> NvFp4V3Config.
# Populated after running `test_mi355x_nvfp4_v3.py --mode silicon-bench --sweep`.
_SILICON_PINNED_TILES: dict[tuple[int, int, int], NvFp4V3Config] = {
    (1, 6656, 19968): NvFp4V3Config(16, 64, 1, 4, 1, 7, 2),
    (1, 6656, 33280): NvFp4V3Config(16, 128, 1, 4, 1, 13, 2),
    (16, 6144, 6656): NvFp4V3Config(16, 32, 1, 2, 4, 1, 2),
    (16, 6656, 4096): NvFp4V3Config(16, 32, 1, 2, 4, 1, 2),
    (16, 6656, 19968): NvFp4V3Config(16, 64, 1, 4, 1, 7, 2),
    (16, 6656, 33280): NvFp4V3Config(16, 128, 1, 4, 1, 13, 2),
    (16, 8704, 6656): NvFp4V3Config(16, 64, 1, 4, 1, 5, 2),
    (16, 39936, 6656): NvFp4V3Config(16, 64, 1, 4, 2, 1, 2),
    (16, 202048, 6656): NvFp4V3Config(16, 64, 1, 4, 1, 1, 2),
    (32, 6144, 6656): NvFp4V3Config(32, 64, 1, 4, 1, 2, 2),
    (32, 6656, 4096): NvFp4V3Config(16, 32, 1, 2, 4, 1, 2),
    (32, 6656, 33280): NvFp4V3Config(32, 64, 1, 4, 1, 4, 2),
    (32, 8704, 6656): NvFp4V3Config(32, 128, 1, 4, 1, 3, 2),
    (32, 202048, 6656): NvFp4V3Config(32, 64, 2, 2, 1, 1, 2),
    (48, 6144, 6656): NvFp4V3Config(32, 64, 1, 4, 1, 2, 2),
    (48, 6656, 4096): NvFp4V3Config(32, 64, 1, 4, 1, 1, 0),
    (48, 6656, 19968): NvFp4V3Config(64, 128, 1, 4, 1, 3, 2),
    (48, 6656, 33280): NvFp4V3Config(64, 128, 1, 4, 1, 3, 2),
    (48, 8704, 6656): NvFp4V3Config(64, 128, 1, 4, 1, 3, 2),
}

# Optional allowlist of winning (m_bucket, N, K) shapes when pinned after silicon sweep.
# Empty = dispatch all eligible shapes via `pick_nvfp4_v3_config`.
_SILICON_WINNING_BUCKETS = frozenset(_SILICON_PINNED_TILES)


def m_bucket_for(m: int) -> int:
    """Map runtime M in `1..192` to its canonical warmup / tuning bucket."""
    if m == 1:
        return 1
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 48:
        return 48
    if m <= 64:
        return 64
    if m <= 96:
        return 96
    if m <= 128:
        return 128
    return 192


def supports_nvfp4_v3(m: int, n: int, k: int) -> bool:
    """Return True if `(m, n, k)` is enabled for direct NVFP4 v3 dispatch."""
    if not (
        0 < m <= 192 and n >= 2 and n % 2 == 0 and k >= _BLOCK_K and k % _BLOCK_K == 0
    ):
        return False
    if _SILICON_WINNING_BUCKETS:
        return (m_bucket_for(m), n, k) in _SILICON_WINNING_BUCKETS
    return True


def _pick_sk_safe(cfg: NvFp4V3Config, total_blocks: int) -> NvFp4V3Config:
    """Clamp `(sk, kw)` if `total_blocks < sk * kw` (e.g. short-K tests)."""
    if total_blocks >= cfg.sk * cfg.kw:
        return cfg
    if cfg.sk > 1:
        sk = max(1, min(cfg.sk, total_blocks // cfg.kw))
        return NvFp4V3Config(
            cfg.bm,
            cfg.bn,
            cfg.mw,
            cfg.nw,
            kw=cfg.kw,
            sk=sk,
            weight_cache=cfg.weight_cache,
        )
    kw = max(1, min(cfg.kw, total_blocks))
    return NvFp4V3Config(
        cfg.bm, cfg.bn, cfg.mw, cfg.nw, kw=kw, sk=1, weight_cache=cfg.weight_cache
    )


def pick_nvfp4_v3_config(m: int, n: int, k: int) -> NvFp4V3Config:
    """Select the default CDNA4 (`gfx950`) NVFP4 v3 tile for `(m, n, k)`.

    Design goals for MI355X (256 CUs / 8 XCDs):
      - `1 <= M <= 16` (`c1` AR & K=15 draft verify):
          * `QKV (N=8704, K=6656)`: `16x128_1x4x1_sk7` (476 WGs = 93% of 2 WGs/CU,
            0 3rd-wave tail, shared `A` -> `A/W = 0.5x`, L2-resident 3.9 MB partials).
          * Narrow `N <= 10240` (`o_proj 6656`, `draft_qkv 6144`, `down/fc 6656`):
            `16x32_1x2x4_sk1` (192-208 WGs, 8w/WG, 0 `_reduce` launch, shared `A`).
            For short `K` (`1536`, 6 blocks), use `16x32_1x2x2_sk1`.
          * `draft_gateup (N=39936)`: `16x64_1x4x1_sk1` (624 WGs, 0 reduce).
          * `lm_head (N=202048)`: `16x128_1x4x1_sk1` (1,579 WGs, 0 reduce, `A/W=0.5x`).
      - `17 <= M <= 32` (`K=31` verify / `c2`):
          * `QKV (N=8704, K=6656)`: `32x128_1x4x1_sk7` (476 WGs, 2x dequant reuse,
            **exact same `sk=7, kw=1` as M<=16 -> `diff_bytes == 0` row invariance!**).
          * Narrow `N <= 10240`: `32x32_2x2x2_sk1` (192-208 WGs, 8w/WG, 0 reduce).
          * `draft_gateup (N=39936)`: `32x64_1x4x1_sk1` (624 WGs, 2x dequant reuse).
          * `lm_head (N=202048)`: `32x128_1x4x1_sk1` (1,579 WGs, 2x dequant reuse).
      - `33 <= M <= 192` (`c4 M=64`, `c16 M=128`, `c32 M=192` vs cached BF16 `addmm`):
          * `M = 33..48`: `32x64_1x4x1_sk1` / `32x128_1x4x1_sk1` (avoids 64-row waste).
          * `M = 49..64` (`c4`):
              - `QKV (8704)`: `64x128_2x4x1_sk3` (204 WGs, 8w/WG, 0 tail).
              - `O / Draft QKV / Down / FC`: `64x64_2x2x1_sk2` (192-208 WGs).
              - Wide `N >= 16384`: `64x128_2x4x1_sk1` (312 / 1,579 WGs, 1-pass!).
          * `M = 65..128` (`c16`):
              - `QKV (8704)`: `64x128_2x4x1_sk3` (408 WGs, 1.59/CU, 8w/WG).
              - `O / Draft QKV / Down / FC`: `64x64_2x2x1_sk1` (192-208 WGs, 1-pass!).
              - Wide `N >= 16384`: `64x128_2x4x1_sk1` (624 / 3,158 WGs, 1-pass!).
          * `M = 129..192` (`c32`):
              - All shapes 1-pass `sk=1` (`64x128_2x4x1` / `64x64_2x2x1`, `c=0` L2-hot).
    """
    assert k > 0 and k % _BLOCK_K == 0
    total_blocks = k // _BLOCK_K
    bucket = m_bucket_for(m)
    pinned = _SILICON_PINNED_TILES.get((bucket, n, k))
    if pinned is not None:
        return _pick_sk_safe(pinned, total_blocks)

    # 1 <= M <= 16
    if m <= 16:
        if n > 65536:
            return _pick_sk_safe(CFG_16X128_1X4X1_SK1, total_blocks)
        if n > 10240:
            return _pick_sk_safe(CFG_16X64_1X4X1_SK1, total_blocks)
        if n == 8704 and total_blocks >= 14:
            return _pick_sk_safe(CFG_16X128_1X4X1_SK7, total_blocks)
        if total_blocks >= 8:
            return _pick_sk_safe(CFG_16X32_1X2X4_SK1, total_blocks)
        return _pick_sk_safe(CFG_16X32_1X2X2_SK1, total_blocks)

    # 17 <= M <= 32
    if m <= 32:
        if n > 65536:
            return _pick_sk_safe(CFG_32X128_1X4X1_SK1, total_blocks)
        if n > 10240:
            return _pick_sk_safe(CFG_32X64_1X4X1_SK1, total_blocks)
        if n == 8704 and total_blocks >= 14:
            return _pick_sk_safe(CFG_32X128_1X4X1_SK7, total_blocks)
        return _pick_sk_safe(CFG_32X32_2X2X2_SK1, total_blocks)

    # 33 <= M <= 48 (2 BM=32 tiles -> c=0 keeps W hot in XCD L2 across M-blocks)
    if m <= 48:
        if n > 10240:
            return _pick_sk_safe(CFG_32X128_1X4X1_SK1_C0, total_blocks)
        if n == 8704 and total_blocks >= 6:
            return _pick_sk_safe(CFG_32X128_1X4X1_SK3_C0, total_blocks)
        return _pick_sk_safe(CFG_32X64_1X4X1_SK1_C0, total_blocks)

    # 49 <= M <= 64 (c4: 1 M-block of BM=64 -> nt streaming c=2!)
    if m <= 64:
        if n > 10240:
            return _pick_sk_safe(CFG_64X128_2X4X1_SK1, total_blocks)
        if n == 8704 and total_blocks >= 6:
            return _pick_sk_safe(CFG_64X128_2X4X1_SK3, total_blocks)
        if total_blocks >= 4:
            return _pick_sk_safe(CFG_64X64_2X2X1_SK2, total_blocks)
        return _pick_sk_safe(CFG_64X64_2X2X1_SK1, total_blocks)

    # 65 <= M <= 96 (multi-M-block -> L2-cached W c=0!)
    if m <= 96:
        if n > 10240:
            return _pick_sk_safe(CFG_64X128_2X4X1_SK1_C0, total_blocks)
        return _pick_sk_safe(CFG_32X64_1X4X1_SK1_C0, total_blocks)

    # 97 <= M <= 128 (c16: 2 M-blocks of BM=64 -> L2-cached W c=0!)
    if m <= 128:
        if n > 10240:
            return _pick_sk_safe(CFG_64X128_2X4X1_SK1_C0, total_blocks)
        if n == 8704 and total_blocks >= 6:
            return _pick_sk_safe(CFG_64X128_2X4X1_SK3_C0, total_blocks)
        return _pick_sk_safe(CFG_64X64_2X2X1_SK1_C0, total_blocks)

    # 129 <= M <= 192 (c32: 3 M-blocks of BM=64 -> 1-pass L2-cached W c=0!)
    if n >= 8704:
        return _pick_sk_safe(CFG_64X128_2X4X1_SK1_C0, total_blocks)
    return _pick_sk_safe(CFG_64X64_2X2X1_SK1_C0, total_blocks)


def sweep_configs_for(m: int, n: int, k: int) -> list[NvFp4V3Config]:
    """Return curated silicon-sweep candidates for `(m, n, k)`."""
    total_blocks = k // _BLOCK_K
    default_cfg = pick_nvfp4_v3_config(m, n, k)
    raw: list[NvFp4V3Config] = [default_cfg]

    if m <= 16:
        if n <= 10240:
            raw.extend(
                [
                    CFG_16X128_1X4X1_SK13,
                    CFG_16X128_1X4X1_SK7,
                    CFG_16X128_1X4X1_SK6,
                    CFG_16X128_1X4X1_SK4,
                    CFG_16X128_1X4X1_SK3,
                    CFG_16X64_1X4X1_SK7,
                    CFG_16X64_1X4X1_SK5,
                    CFG_16X64_1X4X1_SK4,
                    CFG_16X64_1X4X1_SK3,
                    CFG_16X64_1X4X1_SK2,
                    CFG_16X32_1X2X4_SK1,
                    CFG_16X32_1X2X2_SK1,
                    CFG_16X64_1X4X2_SK1,
                ]
            )
        else:
            raw.extend(
                [
                    CFG_16X128_1X4X1_SK1,
                    CFG_16X64_1X4X1_SK1,
                    CFG_16X64_1X4X2_SK1,
                    CFG_16X32_1X2X2_SK1,
                ]
            )
    elif m <= 32:
        if n <= 10240:
            raw.extend(
                [
                    CFG_32X128_1X4X1_SK7,
                    CFG_32X128_1X4X1_SK3,
                    CFG_32X64_1X4X1_SK4,
                    CFG_32X64_1X4X1_SK3,
                    CFG_32X64_1X4X1_SK2,
                    CFG_32X64_1X4X1_SK1,
                    CFG_32X64_2X2X1_SK1,
                    CFG_32X32_2X2X2_SK1,
                    CFG_16X32_1X2X4_SK1,
                    CFG_16X128_1X4X1_SK7,
                ]
            )
        else:
            raw.extend(
                [
                    CFG_32X128_1X4X1_SK1,
                    CFG_32X64_1X4X1_SK1,
                    CFG_32X64_2X2X1_SK1,
                    CFG_16X128_1X4X1_SK1,
                ]
            )
    elif m <= 64:
        if n <= 10240:
            raw.extend(
                [
                    CFG_64X128_2X4X1_SK4,
                    CFG_64X128_2X4X1_SK3,
                    CFG_64X128_1X4X1_SK3,
                    CFG_64X128_2X4X1_SK2,
                    CFG_64X128_2X4X1_SK1,
                    CFG_64X128_1X4X1_SK1,
                    CFG_64X64_2X2X1_SK3,
                    CFG_64X64_2X2X1_SK2,
                    CFG_64X64_2X2X1_SK1,
                    CFG_32X128_1X4X1_SK3_C0,
                    CFG_32X64_1X4X1_SK1_C0,
                    CFG_32X64_1X4X1_SK2,
                ]
            )
        else:
            raw.extend(
                [
                    CFG_64X128_2X4X1_SK1,
                    CFG_64X128_1X4X1_SK1,
                    CFG_64X64_2X2X1_SK1,
                    CFG_32X128_1X4X1_SK1_C0,
                    CFG_32X64_1X4X1_SK1_C0,
                ]
            )
    else:
        # 65 <= M <= 192 (M=96, 128, 192): sweep both L2-cached c=0 and nt c=2!
        if n <= 10240:
            raw.extend(
                [
                    CFG_64X128_2X4X1_SK1_C0,
                    CFG_64X128_1X4X1_SK1_C0,
                    CFG_64X128_2X4X1_SK2_C0,
                    CFG_64X128_2X4X1_SK3_C0,
                    CFG_64X128_1X4X1_SK3_C0,
                    CFG_64X64_2X2X1_SK1_C0,
                    CFG_64X128_2X4X1_SK1,
                    CFG_64X128_2X4X1_SK3,
                    CFG_64X64_2X2X1_SK1,
                    CFG_32X128_1X4X1_SK1_C0,
                    CFG_32X64_1X4X1_SK1_C0,
                ]
            )
        else:
            raw.extend(
                [
                    CFG_64X128_2X4X1_SK1_C0,
                    CFG_64X128_1X4X1_SK1_C0,
                    CFG_64X64_2X2X1_SK1_C0,
                    CFG_64X128_2X4X1_SK1,
                    CFG_64X128_1X4X1_SK1,
                ]
            )

    out: list[NvFp4V3Config] = []
    seen: set[NvFp4V3Config] = set()
    for c in raw:
        if total_blocks >= c.sk * c.kw and c not in seen:
            seen.add(c)
            out.append(c)
    return out


ALL_PROD_CONFIGS: tuple[NvFp4V3Config, ...] = (
    CFG_16X32_1X2X4_SK1,
    CFG_16X32_1X2X2_SK1,
    CFG_16X64_1X4X1_SK1,
    CFG_16X128_1X4X1_SK1,
    CFG_16X128_1X4X1_SK7,
    CFG_32X32_2X2X2_SK1,
    CFG_32X64_1X4X1_SK1,
    CFG_32X64_1X4X1_SK1_C0,
    CFG_32X128_1X4X1_SK1,
    CFG_32X128_1X4X1_SK1_C0,
    CFG_32X128_1X4X1_SK3_C0,
    CFG_32X128_1X4X1_SK7,
    CFG_64X64_2X2X1_SK1,
    CFG_64X64_2X2X1_SK1_C0,
    CFG_64X64_2X2X1_SK2,
    CFG_64X128_2X4X1_SK1,
    CFG_64X128_2X4X1_SK1_C0,
    CFG_64X128_2X4X1_SK3,
    CFG_64X128_2X4X1_SK3_C0,
)

ALL_SWEEP_CONFIGS: tuple[NvFp4V3Config, ...] = (
    *ALL_PROD_CONFIGS,
    CFG_16X64_1X4X2_SK1,
    CFG_16X64_1X4X1_SK2,
    CFG_16X64_1X4X1_SK3,
    CFG_16X64_1X4X1_SK4,
    CFG_16X64_1X4X1_SK5,
    CFG_16X64_1X4X1_SK7,
    CFG_16X128_1X4X1_SK3,
    CFG_16X128_1X4X1_SK4,
    CFG_16X128_1X4X1_SK6,
    CFG_16X128_1X4X1_SK13,
    CFG_32X64_1X4X1_SK2,
    CFG_32X64_1X4X1_SK3,
    CFG_32X64_1X4X1_SK4,
    CFG_32X64_2X2X1_SK1,
    CFG_32X128_1X4X1_SK3,
    CFG_64X64_2X2X1_SK3,
    CFG_64X128_2X4X1_SK2,
    CFG_64X128_2X4X1_SK2_C0,
    CFG_64X128_2X4X1_SK4,
    CFG_64X128_1X4X1_SK1,
    CFG_64X128_1X4X1_SK1_C0,
    CFG_64X128_1X4X1_SK3,
    CFG_64X128_1X4X1_SK3_C0,
)


# ---------------------------------------------------------------------------
# Pure-FlyDSL MLIR/ROCDL helpers (zero aiter dependency, zero inline asm)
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
        # Strictly wave-uniform SGPR descriptors -> 0 LLVM waterfall loops!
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

    def dma_g2s_b128(rsrc, lds_dst_uniform_i32, voff_i32, soff_i32, aux_int=0):
        # 100% native MLIR ROCDL async global-to-LDS 128-bit DMA: lowers to
        # `s_mov_b32 m0, sX; buffer_load_dwordx4 vY, s[..], sZ offen [nt] lds`
        # with ZERO inline asm, ZERO waterfalls, and ZERO spurious `vmcnt(0)`.
        lds_p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<3>"),
            fx.as_ir_value(uniform_i32(lds_dst_uniform_i32)),
        ).result
        size16 = arith.ConstantOp(T.i32, 16).result
        zero = arith.ConstantOp(T.i32, 0).result
        rocdl.raw_ptr_buffer_load_async_lds(
            rsrc,
            lds_p,
            size16,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            zero,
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

    def buf_load_v4f32(rsrc, voff_i32, soff_i32, aux_int=0):
        return rocdl.raw_ptr_buffer_load(
            T.vec(4, T.f32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, aux_int),
        )

    def buf_load_v2f32(rsrc, voff_i32, soff_i32, aux_int=0):
        return rocdl.raw_ptr_buffer_load(
            T.vec(2, T.f32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, aux_int),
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

    def buf_store_v4f32(v4, rsrc, voff_i32, soff_i32, aux_int=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(v4),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, aux_int),
        )

    def buf_store_f32(val_f32, rsrc, voff_i32, soff_i32, aux_int=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Float32(val_f32)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_i32)),
            fx.as_ir_value(uniform_i32(soff_i32)),
            aux=ir.IntegerAttr.get(T.i32, aux_int),
        )

    def lds_write_i32(val_i32, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(fx.Int32(val_i32)), p, alignment=4)

    def lds_read_i32(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return fx.Int32(llvm.LoadOp(T.i32, p, alignment=4).result)

    def atomic_add_mall(ptr_i64, val_i32):
        """Device-coherent `global_atomic_add ... sc0 sc1` with ZERO `buffer_wbl2`
        and ZERO `buffer_inv`."""
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(ptr_i64))
        ).result
        return fx.Int32(
            llvm.AtomicRMWOp(
                llvm.AtomicBinOp.add,
                p,
                fx.as_ir_value(fx.Int32(val_i32)),
                llvm.AtomicOrdering.monotonic,
            ).result
        )

    def atomic_xchg_mall(ptr_i64, val_i32):
        """Device-coherent `global_atomic_swap ... sc1` with ZERO `buffer_wbl2`."""
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(ptr_i64))
        ).result
        return fx.Int32(
            llvm.AtomicRMWOp(
                llvm.AtomicBinOp.xchg,
                p,
                fx.as_ir_value(fx.Int32(val_i32)),
                llvm.AtomicOrdering.monotonic,
            ).result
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
        dma_g2s_b128=dma_g2s_b128,
        buf_load_i32=buf_load_i32,
        buf_load_v4f32=buf_load_v4f32,
        buf_load_v2f32=buf_load_v2f32,
        buf_load_f32=buf_load_f32,
        buf_store_v2i32=buf_store_v2i32,
        buf_store_i32=buf_store_i32,
        buf_store_i16=buf_store_i16,
        buf_store_v4f32=buf_store_v4f32,
        buf_store_f32=buf_store_f32,
        ds_bpermute=ds_bpermute,
        lds_read_v4i32=lds_read_v4i32,
        lds_read_bf16x8=lds_read_bf16x8,
        lds_read_v4f32=lds_read_v4f32,
        lds_write_v4f32=lds_write_v4f32,
        lds_write_i32=lds_write_i32,
        lds_read_i32=lds_read_i32,
        atomic_add_mall=atomic_add_mall,
        atomic_xchg_mall=atomic_xchg_mall,
        pk_bf16=pk_bf16,
        bf16_i16=bf16_i16,
        pair_f32=pair_f32,
        mfma_bf16_16x16x32=mfma_bf16_16x16x32,
    )


def _swiz_col16(fx, row_i32, col16_i32):
    """Provably 0-bank-conflict 64-bank CDNA4 swizzle for W 128-byte rows."""
    return col16_i32 ^ ((row_i32.shrui(fx.Int32(1))) & fx.Int32(7))


def _swiz_a_col16(fx, row_i32, col16_i32):
    """Provably 0-bank-conflict 64-bank CDNA4 swizzle for A 128-byte panels.

    Because `part & 1` already separates `lanes 0..7` (bit2=0) from `lanes 24..31`
    (bit2=1) in CDNA4 `ds_read_b128` 16-lane phases, swizzling only bits `[1:0]`
    with `(row >> 1) & 3` preserves bit 2 disjointness and hits all 64 distinct
    LDS banks per phase (`0` extra cycles verified via `rocjitsu --plugin lds-banks`).
    """
    return col16_i32 ^ ((row_i32.shrui(fx.Int32(1))) & fx.Int32(3))


def _run(launch, *args, device: torch.device | None = None) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    stream = (
        torch.cuda.current_stream(device)
        if device is not None
        else torch.cuda.current_stream()
    )
    _run_compiled(launch, *args, stream)


def _get_splitk_workspace(x: torch.Tensor, num_elems: int) -> torch.Tensor:
    """HIP-graph capture-safe reusable FP32 workspace for `sk > 1` partials."""
    buf = _SPLITK_WORKSPACE.get(x.device)
    if buf is not None and buf.numel() >= num_elems:
        return buf[:num_elems]
    if torch.cuda.is_current_stream_capturing():
        return x.new_empty((num_elems,), dtype=torch.float32)
    alloc_elems = ((num_elems + 1048575) // 1048576) * 1048576
    buf = torch.empty((alloc_elems,), dtype=torch.float32, device=x.device)
    _SPLITK_WORKSPACE[x.device] = buf
    return buf[:num_elems]


def _get_splitk_counters(x: torch.Tensor, num_tiles: int) -> torch.Tensor:
    """HIP-graph capture-safe zero-initialized per-tile atomic counters.

    Each winning last-split-K WG resets its own counter back to `0` before
    retiring, so zero `memset` launches are ever required across graph replays.
    """
    buf = _SPLITK_COUNTERS.get(x.device)
    if buf is not None and buf.numel() >= num_tiles:
        return buf[:num_tiles]
    if torch.cuda.is_current_stream_capturing():
        return x.new_zeros((num_tiles,), dtype=torch.int32)
    alloc_tiles = max(4096, ((num_tiles + 1023) // 1024) * 1024)
    buf = torch.zeros((alloc_tiles,), dtype=torch.int32, device=x.device)
    _SPLITK_COUNTERS[x.device] = buf
    return buf[:num_tiles]


# ---------------------------------------------------------------------------
# Kernel 1: Unified Direct-G2S-DMA Shared-A Double-Buffered NVFP4 v3 GEMM
# ---------------------------------------------------------------------------


@cache
def build_nvfp4_v3_gemm(
    c: NvFp4V3Config,
    *,
    preload: bool = False,
    inject_race: int = 0,
):
    """Build 100% native FlyDSL gfx950 direct NVFP4 v3 W4A16 GEMM kernel.

    `inject_race`:
      0 = clean production kernel (0 races, 0 wait hazards).
      1 = positive control: strip K-loop post-DMA `s_barrier` (RAW LDS race).
      2 = positive control: strip `kw > 1` epilogue `s_barrier` (RAW LDS race).
    """
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    bm, bn = c.bm, c.bn
    nw, kw, sk = c.nw, c.kw, c.sk
    gw = c.group_waves
    threads = c.threads
    wm, wn = c.wm, c.wn
    a_dmas, w_dmas = c.a_dmas, c.w_dmas
    s_loads = wn
    total_splits = kw * sk

    # Per-k_wave double-buffered LDS slice:
    #   [W_stage0 (bn*128 B)] [W_stage1 (bn*128 B)]
    #   [A_half0 (bm*256 B)]  [A_half1 (bm*256 B)]
    w_stage_bytes = bn * 128
    a_half_bytes = bm * 256
    kgroup_kloop_bytes = 2 * w_stage_bytes + 2 * a_half_bytes
    # For kw > 1 epilogue: each wave stores (wm * wn) tiles of 64 lanes * 16 B = 1024 B.
    epi_wave_bytes = wm * wn * 1024
    kgroup_epi_bytes = gw * epi_wave_bytes
    kgroup_stride = max(kgroup_kloop_bytes, kgroup_epi_bytes)
    total_lds_bytes = kw * kgroup_stride
    assert total_lds_bytes <= 65536, f"LDS {total_lds_bytes} exceeds 64 KB for {c}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    race_tag = f"_race{inject_race}" if inject_race else ""
    kname = f"glimmer_nvfp4_v3_{c.tag}{race_tag}"

    # 13 kernarg dwords total (<= 14 CDNA4 user SGPR preload limit -> 100% preloaded!).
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
        lane = tid % i32(64)
        wave = f.uniform_i32(tid // i32(64))

        m_blocks = f.uniform_i32((m_rows + i32(bm - 1)) // i32(bm))
        n_blocks = f.uniform_i32((n_cols + i32(bn - 1)) // i32(bn))

        # 8-XCD-aware bijective WG swizzling: keeps all `m_blocks` and K-splits
        # of an `n_block` on the same XCD L2 so weights/partials stay L2-hot.
        wg = f.uniform_i32(fx.block_idx.x)
        total_wgs = f.uniform_i32(m_blocks * n_blocks * i32(sk))
        xcd = wg % i32(_XCDS)
        intra = wg // i32(_XCDS)
        q_wgs = total_wgs // i32(_XCDS)
        r_wgs = total_wgs % i32(_XCDS)
        xcd_min = (xcd < r_wgs).select(xcd, r_wgs)
        remap = f.uniform_i32(xcd * q_wgs + xcd_min + intra)

        m_block = f.uniform_i32(remap % m_blocks)
        ns_slot = f.uniform_i32(remap // m_blocks)
        if const_expr(sk > 1):
            split_idx = f.uniform_i32(ns_slot % i32(sk))
            n_block = f.uniform_i32(ns_slot // i32(sk))
        else:
            split_idx = i32(0)
            n_block = ns_slot

        if n_block < n_blocks:
            # Wave role within workgroup:
            #   k_wave in 0..kw-1, group_wave in 0..gw-1 -> (wave_m, wave_n)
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

            # 64-bit per-WG base advance -> immune to 2 GiB / 4 GiB descriptor overflow.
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
            if const_expr(sk == 1):
                rsrc_y = f.make_rsrc(
                    p_y + i64(row0) * i64(n_cols) * i64(2),
                    i64(rem_m) * i64(n_cols) * i64(2),
                )
            else:
                slice_elems = i64(m_rows) * i64(n_cols)
                rsrc_y = f.make_rsrc(
                    p_y
                    + (i64(split_idx) * slice_elems + i64(row0) * i64(n_cols)) * i64(4),
                    i64(rem_m) * i64(n_cols) * i64(4),
                )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem_base = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            lds_kgroup = f.uniform_i32(smem_base + k_wave * i32(kgroup_stride))
            lds_w_base = lds_kgroup
            lds_a_base = f.uniform_i32(lds_kgroup + i32(2 * w_stage_bytes))

            oob = i32(_OOB_SENTINEL)
            dma_r8 = lane.shrui(i32(3))  # 0..7
            dma_c16 = lane & i32(7)  # 0..7

            # Loop-invariant G2S DMA voffsets for W (BN rows x 128 B/row).
            w_voffs = []
            w_lds_dst_offs = []
            for t in range_constexpr(w_dmas):
                r_loc = i32(t * gw * 8) + group_wave * i32(8) + dma_r8
                c_glob = _swiz_col16(fx, r_loc, dma_c16)
                voff_raw = r_loc * w_row_bytes + c_glob * i32(16)
                w_voffs.append((r_loc < rem_n).select(voff_raw, oob))
                w_lds_dst_offs.append(
                    f.uniform_i32((i32(t * gw) + group_wave) * i32(1024))
                )

            # Loop-invariant G2S DMA voffsets for A half-K (2 panels x BM rows x 128 B).
            a_voffs = []
            a_lds_dst_offs = []
            for t in range_constexpr(a_dmas):
                u_base = (i32(t * gw) + group_wave) * i32(8)
                u = u_base + dma_r8
                panel = u // i32(bm)
                r_loc = u % i32(bm)
                c_glob = _swiz_a_col16(fx, r_loc, dma_c16)
                voff_raw = r_loc * x_row_bytes + panel * i32(128) + c_glob * i32(16)
                a_voffs.append((r_loc < rem_m).select(voff_raw, oob))
                a_lds_dst_offs.append(
                    f.uniform_i32((i32(t * gw) + group_wave) * i32(1024))
                )

            # Loop-invariant coalesced L1-cached scale loads for this wave's wn N-tiles.
            s_r = lane.shrui(i32(2))  # 0..15
            s_dw = lane & i32(3)  # 0..3
            s_voffs = []
            for b in range_constexpr(wn):
                r_n = wave_n * i32(wn * 16) + i32(b * 16) + s_r
                voff_raw = r_n * s_row_bytes + s_dw * i32(4)
                s_voffs.append((r_n < rem_n).select(voff_raw, oob))

            col = lane & i32(15)  # 0..15
            part = lane.shrui(i32(4))  # 0..3
            s_bperm0 = (col * i32(4) + part.shrui(i32(1))) << i32(2)
            s_bperm1 = (col * i32(4) + i32(2) + part.shrui(i32(1))) << i32(2)
            s_shift = (part & i32(1)) << i32(4)

            # Loop-invariant 0-bank-conflict LDS read offsets for W (Half 0 & Half 1).
            w_rd_h0 = []
            w_rd_h1 = []
            for b in range_constexpr(wn):
                r_n = wave_n * i32(wn * 16) + i32(b * 16) + col
                c0 = _swiz_col16(fx, r_n, part)
                c1 = _swiz_col16(fx, r_n, part + i32(4))
                w_rd_h0.append(r_n * i32(128) + c0 * i32(16))
                w_rd_h1.append(r_n * i32(128) + c1 * i32(16))

            # Loop-invariant 0-conflict LDS read offsets for A ([s=0..3][mi=0..wm-1]).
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

            def issue_w(st: int, blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(128))
                base_st = f.uniform_i32(lds_w_base + i32(st * w_stage_bytes))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                for t in range_constexpr(w_dmas):
                    voff_eff = (
                        w_voffs[t] if valid is None else valid.select(w_voffs[t], oob)
                    )
                    f.dma_g2s_b128(
                        rsrc_w,
                        base_st + w_lds_dst_offs[t],
                        voff_eff,
                        soff_eff,
                        c.weight_cache,
                    )

            def issue_s(blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(16))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                out = []
                for b in range_constexpr(s_loads):
                    voff_eff = (
                        s_voffs[b] if valid is None else valid.select(s_voffs[b], oob)
                    )
                    out.append(f.buf_load_i32(rsrc_s, voff_eff, soff_eff, 0))
                return out

            def issue_a(ah: int, blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(512) + i32(ah * 256))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                base_ah = f.uniform_i32(lds_a_base + i32(ah * a_half_bytes))
                for t in range_constexpr(a_dmas):
                    voff_eff = (
                        a_voffs[t] if valid is None else valid.select(a_voffs[t], oob)
                    )
                    f.dma_g2s_b128(
                        rsrc_x,
                        base_ah + a_lds_dst_offs[t],
                        voff_eff,
                        soff_eff,
                        0,
                    )

            def decode_scales(s_regs):
                sc_h0, sc_h1 = [], []
                for b in range_constexpr(wn):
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

            def read_w_half(st: int, half_idx: int):
                base_st = f.uniform_i32(lds_w_base + i32(st * w_stage_bytes))
                offs = w_rd_h0 if half_idx == 0 else w_rd_h1
                return [f.lds_read_v4i32(base_st, offs[b]) for b in range_constexpr(wn)]

            def compute_half(ah: int, w_h_regs, sc_h_list, accs):
                base_ah = f.uniform_i32(lds_a_base + i32(ah * a_half_bytes))
                out = list(accs)
                if const_expr(wm == 1 and wn == 1):
                    # Prefetch A[s+1] before MFMA[s] when wn==1 (12 decode < 20 LDS)
                    # while keeping wn>=2 at 62-80 VGPRs (6-8 waves/SIMD!).
                    a_cur = [
                        f.lds_read_bf16x8(base_ah, a_rd_offs[0][mi])
                        for mi in range_constexpr(wm)
                    ]
                    for s_idx in range_constexpr(4):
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
                        if const_expr(s_idx < 3):
                            a_nxt = [
                                f.lds_read_bf16x8(base_ah, a_rd_offs[s_idx + 1][mi])
                                for mi in range_constexpr(wm)
                            ]
                        fx.rocdl.s_setprio(1)
                        for mi in range_constexpr(wm):
                            for b in range_constexpr(wn):
                                idx = mi * wn + b
                                out[idx] = f.mfma_bf16_16x16x32(
                                    b_bfs[b], a_cur[mi], out[idx]
                                )
                        fx.rocdl.s_setprio(0)
                        if const_expr(s_idx < 3):
                            a_cur = a_nxt
                else:
                    for s_idx in range_constexpr(4):
                        # Issue A LDS reads BEFORE FP4->BF16 VALU decode so LDS latency
                        # overlaps completely with the 12 * wn VALU decode ops!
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

            def wait_dma(vm_cnt: int, *, also_lgkm: bool = False):
                if const_expr(also_lgkm):
                    fx.rocdl.s_waitcnt(vmcnt=vm_cnt, lgkmcnt=0)
                else:
                    fx.rocdl.s_waitcnt(vmcnt=vm_cnt)
                if const_expr(inject_race != 1):
                    fx.rocdl.s_barrier()

            def wait_lds_reuse():
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(inject_race != 1):
                    fx.rocdl.s_barrier()

            def run_block(
                blk_i32,
                st: int,
                has_next: bool,
                next_blk_i32,
                cur_s,
                accs,
                *,
                valid_cur=None,
                valid_next=None,
            ):
                # 1. Issue A1[blk] BEFORE waiting for W/S/A0 -> vmcnt(a_dmas) > 0!
                issue_a(1, blk_i32, valid=valid_cur)
                fx.rocdl.sched_barrier(0)
                wait_dma(a_dmas)

                # 2. Read W_h0 from W_lds[st] and decode S[blk] (overlaps A1[blk] DMA!).
                w_h0 = read_w_half(st, 0)
                sc_h0, sc_h1 = decode_scales(cur_s)

                # 3. Issue NEXT W[blk+1] -> W_lds[1-st] and S[blk+1] BEFORE all 8 MFMAs!
                if const_expr(has_next):
                    issue_w(1 - st, next_blk_i32, valid=valid_next)
                    nxt_s = issue_s(next_blk_i32, valid=valid_next)
                    fx.rocdl.sched_barrier(0)
                else:
                    nxt_s = cur_s

                # 4. Half 0 compute (overlaps W[blk+1], S[blk+1], A1[blk]).
                accs = compute_half(0, w_h0, sc_h0, accs)

                # 5. Wait for A1[blk] arrival AND A_lds[0] reads done:
                #    vmcnt(w_dmas + s_loads) > 0 when has_next (0 K-loop vmcnt(0)!).
                wait_dma(w_dmas + s_loads if has_next else 0, also_lgkm=True)

                # 6. Read W_h1 from W_lds[st], then issue NEXT A0[blk+1] -> A_lds[0]!
                w_h1 = read_w_half(st, 1)
                if const_expr(has_next):
                    issue_a(0, next_blk_i32, valid=valid_next)
                    fx.rocdl.sched_barrier(0)

                # 7. Half 1 compute (overlaps W[blk+1], S[blk+1], A0[blk+1]).
                accs = compute_half(1, w_h1, sc_h1, accs)

                # 8. Wait for all LDS reads of W_lds[st] & A_lds[1] before reuse.
                if const_expr(has_next):
                    wait_lds_reuse()
                return accs, nxt_s

            # Deterministic uneven-safe block partition across total_splits = sk * kw.
            total_blocks = f.uniform_i32(k_cols.shrui(i32(8)))  # k_cols // 256
            global_split = f.uniform_i32(split_idx * i32(kw) + k_wave)
            base_cnt = f.uniform_i32(total_blocks // i32(total_splits))
            rem_blk = f.uniform_i32(total_blocks % i32(total_splits))
            start_blk = f.uniform_i32(
                global_split * base_cnt
                + (global_split < rem_blk).select(global_split, rem_blk)
            )
            cnt_blk = f.uniform_i32(
                base_cnt + (global_split < rem_blk).select(i32(1), i32(0))
            )
            if const_expr(kw > 1):
                wg_max_cnt = f.uniform_i32(
                    base_cnt + ((split_idx * i32(kw)) < rem_blk).select(i32(1), i32(0))
                )
                has_last = cnt_blk == wg_max_cnt
            else:
                wg_max_cnt = cnt_blk
                has_last = None

            n_acc = wm * wn
            zero_acc = fx.as_ir_value(Vec.filled(4, 0.0, f32))
            init_accs = [zero_acc] * n_acc

            # Prologue: prefetch block 0 -> W_lds[0], s_p0, A_lds[0].
            issue_w(0, start_blk)
            s_p0 = issue_s(start_blk)
            issue_a(0, start_blk)
            fx.rocdl.sched_barrier(0)

            # Rolled 2-step pipelined loop: ZERO vmcnt(0), ZERO masking inside loop!
            if const_expr(kw > 1):
                # Keep the final block AND its prefetch outside the rolled loop so
                # uneven k_waves never need runtime masking inside the hot loop.
                raw_pairs = (wg_max_cnt - i32(2)) // i32(2)
                pairs = f.uniform_i32((raw_pairs > i32(0)).select(raw_pairs, i32(0)))
            else:
                pairs = f.uniform_i32((wg_max_cnt - i32(1)) // i32(2))

            idx_ty = f.IndexType.get()
            lb = f.arith.ConstantOp(idx_ty, 0).result
            ub = f.arith.IndexCastOp(idx_ty, fx.as_ir_value(pairs)).result
            step = f.arith.ConstantOp(idx_ty, 1).result
            loop = f.scf.ForOp(
                lb,
                ub,
                step,
                [fx.as_ir_value(v) for v in (*init_accs, *s_p0)],
            )
            with f.InsertionPoint(loop.body):
                p_iv = i32(f.arith.IndexCastOp(T.i32, loop.induction_variable).result)
                b0 = f.uniform_i32(start_blk + (p_iv << i32(1)))
                b1 = f.uniform_i32(b0 + i32(1))
                b2 = f.uniform_i32(b0 + i32(2))
                args = list(loop.inner_iter_args)
                cur_acc = args[:n_acc]
                cur_s = [i32(v) for v in args[n_acc:]]

                cur_acc, cur_s = run_block(b0, 0, True, b1, cur_s, cur_acc)
                cur_acc, cur_s = run_block(b1, 1, True, b2, cur_s, cur_acc)

                f.scf.YieldOp([fx.as_ir_value(v) for v in (*cur_acc, *cur_s)])

            res = list(loop.results)
            fin_acc = res[:n_acc]
            fin_s = [i32(v) for v in res[n_acc:]]

            # Peeled epilogue blocks (1 or 2 when kw==1; 1, 2, or 3 when kw>1).
            tail_blk = f.uniform_i32(start_blk + (pairs << i32(1)))
            rem_iters = f.uniform_i32(wg_max_cnt - (pairs << i32(1)))

            if const_expr(kw == 1):
                # rem_iters is strictly 1 (odd total) or 2 (even total).
                cond_two = rem_iters == i32(2)
                if_op = f.scf.IfOp(
                    fx.as_ir_value(cond_two),
                    [fx.as_ir_value(v).type for v in fin_acc],
                    has_else=True,
                )
                with f.InsertionPoint(if_op.then_block):
                    a_mid, s_mid = run_block(
                        tail_blk, 0, True, tail_blk + i32(1), fin_s, fin_acc
                    )
                    a_end, _ = run_block(
                        tail_blk + i32(1), 1, False, tail_blk + i32(2), s_mid, a_mid
                    )
                    f.scf.YieldOp([fx.as_ir_value(v) for v in a_end])
                with f.InsertionPoint(if_op.else_block):
                    a_end, _ = run_block(
                        tail_blk, 0, False, tail_blk + i32(1), fin_s, fin_acc
                    )
                    f.scf.YieldOp([fx.as_ir_value(v) for v in a_end])
                fin_acc = list(if_op.results)
            else:
                # rem_iters in {1,2,3}; only the very last block can have !has_last.
                cond_three = rem_iters == i32(3)
                if3 = f.scf.IfOp(
                    fx.as_ir_value(cond_three),
                    [fx.as_ir_value(v).type for v in fin_acc],
                    has_else=True,
                )
                with f.InsertionPoint(if3.then_block):
                    a1, s1 = run_block(
                        tail_blk, 0, True, tail_blk + i32(1), fin_s, fin_acc
                    )
                    a2, s2 = run_block(
                        tail_blk + i32(1),
                        1,
                        True,
                        tail_blk + i32(2),
                        s1,
                        a1,
                        valid_next=has_last,
                    )
                    a3, _ = run_block(
                        tail_blk + i32(2),
                        0,
                        False,
                        tail_blk + i32(3),
                        s2,
                        a2,
                        valid_cur=has_last,
                    )
                    f.scf.YieldOp([fx.as_ir_value(v) for v in a3])
                with f.InsertionPoint(if3.else_block):
                    cond_two = rem_iters == i32(2)
                    if2 = f.scf.IfOp(
                        fx.as_ir_value(cond_two),
                        [fx.as_ir_value(v).type for v in fin_acc],
                        has_else=True,
                    )
                    with f.InsertionPoint(if2.then_block):
                        a1, s1 = run_block(
                            tail_blk,
                            0,
                            True,
                            tail_blk + i32(1),
                            fin_s,
                            fin_acc,
                            valid_next=has_last,
                        )
                        a2, _ = run_block(
                            tail_blk + i32(1),
                            1,
                            False,
                            tail_blk + i32(2),
                            s1,
                            a1,
                            valid_cur=has_last,
                        )
                        f.scf.YieldOp([fx.as_ir_value(v) for v in a2])
                    with f.InsertionPoint(if2.else_block):
                        # wg_max_cnt == 1 => cnt_blk == 1 (always valid).
                        a1, _ = run_block(
                            tail_blk, 0, False, tail_blk + i32(1), fin_s, fin_acc
                        )
                        f.scf.YieldOp([fx.as_ir_value(v) for v in a1])
                    f.scf.YieldOp([fx.as_ir_value(v) for v in if2.results])
                fin_acc = list(if3.results)

            # ---------------------------------------------------------------
            # Epilogue:
            #   With mfma(b_bf, a_bf, acc), lane l owns 4 contiguous N-cols
            #   `n_loc = wave_n*wn*16 + b*16 + part*4 + (0..3)` of row
            #   `m_loc = wave_m*wm*16 + mi*16 + col`!
            #   - kw == 1: ZERO LDS, ZERO barriers, direct vectorized stores!
            #   - kw > 1:  reuse K-loop LDS with 0-conflict `ds_write_b128` /
            #              `ds_read_b128`, 1 barrier, deterministic order 0..kw-1!
            # ---------------------------------------------------------------
            def emit_stores(acc_list):
                if const_expr(sk == 1):
                    g_scale = f.buf_load_f32(rsrc_g, i32(0), i32(0), 0)
                for mi in range_constexpr(wm):
                    m_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col
                    if m_loc < rem_m:
                        for b in range_constexpr(wn):
                            n_loc = wave_n * i32(wn * 16) + i32(b * 16) + part * i32(4)
                            v = Vec(acc_list[mi * wn + b])
                            v0, v1, v2, v3 = f32(v[0]), f32(v[1]), f32(v[2]), f32(v[3])
                            if const_expr(sk == 1):
                                w0 = f.pk_bf16(v0 * g_scale, v1 * g_scale)
                                w1 = f.pk_bf16(v2 * g_scale, v3 * g_scale)
                                base_off = (m_loc * n_cols + col0 + n_loc) * i32(2)
                                if n_loc + i32(4) <= rem_n:
                                    v2w = Vec.from_elements([w0, w1], i32)
                                    f.buf_store_v2i32(v2w, rsrc_y, base_off, i32(0))
                                elif n_loc + i32(2) <= rem_n:
                                    f.buf_store_i32(w0, rsrc_y, base_off, i32(0))
                                    if n_loc + i32(3) <= rem_n:
                                        f.buf_store_i16(
                                            f.bf16_i16(v2 * g_scale),
                                            rsrc_y,
                                            base_off + i32(4),
                                            i32(0),
                                        )
                                elif n_loc < rem_n:
                                    f.buf_store_i16(
                                        f.bf16_i16(v0 * g_scale),
                                        rsrc_y,
                                        base_off,
                                        i32(0),
                                    )
                            else:
                                base_off = (m_loc * n_cols + col0 + n_loc) * i32(4)
                                if n_loc + i32(4) <= rem_n:
                                    f.buf_store_v4f32(
                                        acc_list[mi * wn + b], rsrc_y, base_off, i32(0)
                                    )
                                else:
                                    if n_loc < rem_n:
                                        f.buf_store_f32(v0, rsrc_y, base_off, i32(0))
                                    if n_loc + i32(1) < rem_n:
                                        f.buf_store_f32(
                                            v1, rsrc_y, base_off + i32(4), i32(0)
                                        )
                                    if n_loc + i32(2) < rem_n:
                                        f.buf_store_f32(
                                            v2, rsrc_y, base_off + i32(8), i32(0)
                                        )

            if const_expr(kw == 1):
                emit_stores(fin_acc)
            else:
                # Ensure all K-loop LDS reads finish before reusing LDS for epilogue.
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
                            acc_sum = f.arith.AddFOp(acc_sum, other).result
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


@cache
def build_nvfp4_v3_fused_sk_gemm(
    c: NvFp4V3Config,
    *,
    preload: bool = False,
    inject_race: int = 0,
    drop_final_scale: bool = False,
):
    """Build 1-launch FlyDSL gfx950 NVFP4 v3 GEMM with in-kernel deterministic
    last-split-K reduction epilogue (`sk > 1`, ZERO separate `_reduce` launch!).

    Keeps the G2S-DMA double-buffered K-loop 100% identical to
    `build_nvfp4_v3_gemm`, then replaces the 2nd kernel launch with:
      1. Device-coherent (`aux=17`, `sc0 sc1`) FP32 partial stores -> `vmcnt(0)`
         + `s_barrier()`.
      2. `tid == 0` `global_atomic_add ... sc0 sc1` (`monotonic`, ZERO
         `buffer_wbl2` / `buffer_inv`) on persistent zero-initialized
         `p_cnt[m_block * n_blocks + n_block]`, broadcast via 4B LDS + barrier.
      3. Winning WG (`prev == sk - 1`) cooperatively reduces all `sk` slices in
         strict deterministic `s = 0, 1, ..., sk - 1` order using `aux=17`
         (`sc0 sc1`) `buffer_load_dwordx4` -> `g_scale` -> `cvt_pk_bf16_f32` ->
         coalesced BF16 `Y` stores (literal `diff_bytes == 0` vs 2-pass!).
      4. `vmcnt(0)` + `s_barrier()`, then `tid == 0` self-resets
         `p_cnt[tile_id] = 0` via `global_atomic_swap ... sc1` + `vmcnt(0)`
         (0 `memset`, 100% HIP-graph replay safe!).

    `inject_race`:
      0 = clean production kernel.
      1 = strip K-loop post-DMA `s_barrier`.
      2 = strip `kw > 1` epilogue `s_barrier`.
      3 = strip post-`is_last` LDS broadcast `s_barrier` (RAW LDS race).
    """
    assert c.sk > 1, f"build_nvfp4_v3_fused_sk_gemm requires sk > 1, got {c}"
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    bm, bn = c.bm, c.bn
    nw, kw, sk = c.nw, c.kw, c.sk
    gw = c.group_waves
    threads = c.threads
    wm, wn = c.wm, c.wn
    a_dmas, w_dmas = c.a_dmas, c.w_dmas
    s_loads = wn
    total_splits = kw * sk

    w_stage_bytes = bn * 128
    a_half_bytes = bm * 256
    kgroup_kloop_bytes = 2 * w_stage_bytes + 2 * a_half_bytes
    epi_wave_bytes = wm * wn * 1024
    kgroup_epi_bytes = gw * epi_wave_bytes
    kgroup_stride = max(kgroup_kloop_bytes, kgroup_epi_bytes)
    total_lds_bytes = kw * kgroup_stride
    assert total_lds_bytes <= 65536, f"LDS {total_lds_bytes} exceeds 64 KB for {c}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    mut_tag = ""
    if inject_race:
        mut_tag += f"_race{inject_race}"
    if drop_final_scale:
        mut_tag += "_dropg"
    kname = f"glimmer_nvfp4_v3_fsk_{c.tag}{mut_tag}"

    # 13 preloaded dwords (<= 14 CDNA4 user SGPR preload limit); p_y and p_cnt
    # are epilogue-only at dwords 13..16 (zero K-loop stall).
    @f.flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_x",
        "p_w",
        "p_s",
        "p_g",
        "m_rows",
        "n_cols",
        "k_cols",
        "p_tmp",
        force=preload,
    )
    def kernel(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_g: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        k_cols: fx.Int32,
        p_tmp: fx.Int64,
        p_y: fx.Int64,
        p_cnt: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = f.uniform_i32(tid // i32(64))

        m_blocks = f.uniform_i32((m_rows + i32(bm - 1)) // i32(bm))
        n_blocks = f.uniform_i32((n_cols + i32(bn - 1)) // i32(bn))

        wg = f.uniform_i32(fx.block_idx.x)
        total_wgs = f.uniform_i32(m_blocks * n_blocks * i32(sk))
        xcd = wg % i32(_XCDS)
        intra = wg // i32(_XCDS)
        q_wgs = total_wgs // i32(_XCDS)
        r_wgs = total_wgs % i32(_XCDS)
        xcd_min = (xcd < r_wgs).select(xcd, r_wgs)
        remap = f.uniform_i32(xcd * q_wgs + xcd_min + intra)

        m_block = f.uniform_i32(remap % m_blocks)
        ns_slot = f.uniform_i32(remap // m_blocks)
        split_idx = f.uniform_i32(ns_slot % i32(sk))
        n_block = f.uniform_i32(ns_slot // i32(sk))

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
            slice_elems = i64(m_rows) * i64(n_cols)
            slice_bytes = slice_elems * i64(4)
            p_tmp_row = p_tmp + i64(row0) * i64(n_cols) * i64(4)
            tile_tmp_nrec = i64(rem_m) * i64(n_cols) * i64(4)
            rsrc_tmp_split = f.make_rsrc(
                p_tmp_row + i64(split_idx) * slice_bytes,
                tile_tmp_nrec,
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem_base = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            lds_kgroup = f.uniform_i32(smem_base + k_wave * i32(kgroup_stride))
            lds_w_base = lds_kgroup
            lds_a_base = f.uniform_i32(lds_kgroup + i32(2 * w_stage_bytes))

            oob = i32(_OOB_SENTINEL)
            dma_r8 = lane.shrui(i32(3))
            dma_c16 = lane & i32(7)

            w_voffs = []
            w_lds_dst_offs = []
            for t in range_constexpr(w_dmas):
                r_loc = i32(t * gw * 8) + group_wave * i32(8) + dma_r8
                c_glob = _swiz_col16(fx, r_loc, dma_c16)
                voff_raw = r_loc * w_row_bytes + c_glob * i32(16)
                w_voffs.append((r_loc < rem_n).select(voff_raw, oob))
                w_lds_dst_offs.append(
                    f.uniform_i32((i32(t * gw) + group_wave) * i32(1024))
                )

            a_voffs = []
            a_lds_dst_offs = []
            for t in range_constexpr(a_dmas):
                u_base = (i32(t * gw) + group_wave) * i32(8)
                u = u_base + dma_r8
                panel = u // i32(bm)
                r_loc = u % i32(bm)
                c_glob = _swiz_a_col16(fx, r_loc, dma_c16)
                voff_raw = r_loc * x_row_bytes + panel * i32(128) + c_glob * i32(16)
                a_voffs.append((r_loc < rem_m).select(voff_raw, oob))
                a_lds_dst_offs.append(
                    f.uniform_i32((i32(t * gw) + group_wave) * i32(1024))
                )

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

            def issue_w(st: int, blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(128))
                base_st = f.uniform_i32(lds_w_base + i32(st * w_stage_bytes))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                for t in range_constexpr(w_dmas):
                    voff_eff = (
                        w_voffs[t] if valid is None else valid.select(w_voffs[t], oob)
                    )
                    f.dma_g2s_b128(
                        rsrc_w,
                        base_st + w_lds_dst_offs[t],
                        voff_eff,
                        soff_eff,
                        c.weight_cache,
                    )

            def issue_s(blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(16))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                out = []
                for b in range_constexpr(s_loads):
                    voff_eff = (
                        s_voffs[b] if valid is None else valid.select(s_voffs[b], oob)
                    )
                    out.append(f.buf_load_i32(rsrc_s, voff_eff, soff_eff, 0))
                return out

            def issue_a(ah: int, blk_i32, valid=None):
                soff = f.uniform_i32(blk_i32 * i32(512) + i32(ah * 256))
                soff_eff = (
                    soff if valid is None else f.uniform_i32(valid.select(soff, i32(0)))
                )
                base_ah = f.uniform_i32(lds_a_base + i32(ah * a_half_bytes))
                for t in range_constexpr(a_dmas):
                    voff_eff = (
                        a_voffs[t] if valid is None else valid.select(a_voffs[t], oob)
                    )
                    f.dma_g2s_b128(
                        rsrc_x,
                        base_ah + a_lds_dst_offs[t],
                        voff_eff,
                        soff_eff,
                        0,
                    )

            def _decode_lo_f32(sw_i32):
                """Decode one E4M3FN scale byte strictly into LO slot 0 (`[0]`),
                avoiding GFX950 `v_pk_mul_f32 ..., op_sel:[0,1]` under LLVM 23."""
                v2 = Vec(
                    fx.rocdl.cvt_scalef32_pk_f32_fp8(
                        T.vec(2, T.f32), fx.as_ir_value(sw_i32), one_f32, False
                    )
                )
                return f32(v2[0])

            def decode_scales(s_regs):
                sc_h0, sc_h1 = [], []
                for b in range_constexpr(wn):
                    sw0 = f.ds_bpermute(s_bperm0, s_regs[b]).shrui(s_shift)
                    sw1 = f.ds_bpermute(s_bperm1, s_regs[b]).shrui(s_shift)
                    sc_h0.append(
                        (_decode_lo_f32(sw0), _decode_lo_f32(sw0.shrui(i32(8))))
                    )
                    sc_h1.append(
                        (_decode_lo_f32(sw1), _decode_lo_f32(sw1.shrui(i32(8))))
                    )
                return sc_h0, sc_h1

            def read_w_half(st: int, half_idx: int):
                base_st = f.uniform_i32(lds_w_base + i32(st * w_stage_bytes))
                offs = w_rd_h0 if half_idx == 0 else w_rd_h1
                return [f.lds_read_v4i32(base_st, offs[b]) for b in range_constexpr(wn)]

            def compute_half(ah: int, w_h_regs, sc_h_list, accs):
                base_ah = f.uniform_i32(lds_a_base + i32(ah * a_half_bytes))
                out = list(accs)
                if const_expr(wm == 1 and wn == 1):
                    a_cur = [
                        f.lds_read_bf16x8(base_ah, a_rd_offs[0][mi])
                        for mi in range_constexpr(wm)
                    ]
                    for s_idx in range_constexpr(4):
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
                                scaled = s2 * fp4_p
                                bf_dwords.append(f.pk_bf16(scaled[0], scaled[1]))
                            b_bfs.append(
                                f.llvm.bitcast(
                                    T.vec(8, T.bf16),
                                    fx.as_ir_value(Vec.from_elements(bf_dwords, i32)),
                                )
                            )
                        if const_expr(s_idx < 3):
                            a_nxt = [
                                f.lds_read_bf16x8(base_ah, a_rd_offs[s_idx + 1][mi])
                                for mi in range_constexpr(wm)
                            ]
                        fx.rocdl.s_setprio(1)
                        for mi in range_constexpr(wm):
                            for b in range_constexpr(wn):
                                idx = mi * wn + b
                                out[idx] = f.mfma_bf16_16x16x32(
                                    b_bfs[b], a_cur[mi], out[idx]
                                )
                        fx.rocdl.s_setprio(0)
                        if const_expr(s_idx < 3):
                            a_cur = a_nxt
                else:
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

            def wait_dma(vm_cnt: int, *, also_lgkm: bool = False):
                if const_expr(also_lgkm):
                    fx.rocdl.s_waitcnt(vmcnt=vm_cnt, lgkmcnt=0)
                else:
                    fx.rocdl.s_waitcnt(vmcnt=vm_cnt)
                if const_expr(inject_race != 1):
                    fx.rocdl.s_barrier()

            def wait_lds_reuse():
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(inject_race != 1):
                    fx.rocdl.s_barrier()

            def run_block(
                blk_i32,
                st: int,
                has_next: bool,
                next_blk_i32,
                cur_s,
                accs,
                *,
                valid_cur=None,
                valid_next=None,
            ):
                issue_a(1, blk_i32, valid=valid_cur)
                fx.rocdl.sched_barrier(0)
                wait_dma(a_dmas)

                w_h0 = read_w_half(st, 0)
                sc_h0, sc_h1 = decode_scales(cur_s)

                if const_expr(has_next):
                    issue_w(1 - st, next_blk_i32, valid=valid_next)
                    nxt_s = issue_s(next_blk_i32, valid=valid_next)
                    fx.rocdl.sched_barrier(0)
                else:
                    nxt_s = cur_s

                accs = compute_half(0, w_h0, sc_h0, accs)
                wait_dma(w_dmas + s_loads if has_next else 0, also_lgkm=True)

                w_h1 = read_w_half(st, 1)
                if const_expr(has_next):
                    issue_a(0, next_blk_i32, valid=valid_next)
                    fx.rocdl.sched_barrier(0)

                accs = compute_half(1, w_h1, sc_h1, accs)
                if const_expr(has_next):
                    wait_lds_reuse()
                return accs, nxt_s

            total_blocks = f.uniform_i32(k_cols.shrui(i32(8)))
            global_split = f.uniform_i32(split_idx * i32(kw) + k_wave)
            base_cnt = f.uniform_i32(total_blocks // i32(total_splits))
            rem_blk = f.uniform_i32(total_blocks % i32(total_splits))
            start_blk = f.uniform_i32(
                global_split * base_cnt
                + (global_split < rem_blk).select(global_split, rem_blk)
            )
            cnt_blk = f.uniform_i32(
                base_cnt + (global_split < rem_blk).select(i32(1), i32(0))
            )
            if const_expr(kw > 1):
                wg_max_cnt = f.uniform_i32(
                    base_cnt + ((split_idx * i32(kw)) < rem_blk).select(i32(1), i32(0))
                )
                has_last = cnt_blk == wg_max_cnt
            else:
                wg_max_cnt = cnt_blk
                has_last = None

            n_acc = wm * wn
            zero_acc = fx.as_ir_value(Vec.filled(4, 0.0, f32))
            init_accs = [zero_acc] * n_acc

            issue_w(0, start_blk)
            s_p0 = issue_s(start_blk)
            issue_a(0, start_blk)
            fx.rocdl.sched_barrier(0)

            if const_expr(kw > 1):
                raw_pairs = (wg_max_cnt - i32(2)) // i32(2)
                pairs = f.uniform_i32((raw_pairs > i32(0)).select(raw_pairs, i32(0)))
            else:
                pairs = f.uniform_i32((wg_max_cnt - i32(1)) // i32(2))

            idx_ty = f.IndexType.get()
            lb = f.arith.ConstantOp(idx_ty, 0).result
            ub = f.arith.IndexCastOp(idx_ty, fx.as_ir_value(pairs)).result
            step = f.arith.ConstantOp(idx_ty, 1).result
            loop = f.scf.ForOp(
                lb,
                ub,
                step,
                [fx.as_ir_value(v) for v in (*init_accs, *s_p0)],
            )
            with f.InsertionPoint(loop.body):
                p_iv = i32(f.arith.IndexCastOp(T.i32, loop.induction_variable).result)
                b0 = f.uniform_i32(start_blk + (p_iv << i32(1)))
                b1 = f.uniform_i32(b0 + i32(1))
                b2 = f.uniform_i32(b0 + i32(2))
                args = list(loop.inner_iter_args)
                cur_acc = args[:n_acc]
                cur_s = [i32(v) for v in args[n_acc:]]

                cur_acc, cur_s = run_block(b0, 0, True, b1, cur_s, cur_acc)
                cur_acc, cur_s = run_block(b1, 1, True, b2, cur_s, cur_acc)

                f.scf.YieldOp([fx.as_ir_value(v) for v in (*cur_acc, *cur_s)])

            res = list(loop.results)
            fin_acc = res[:n_acc]
            fin_s = [i32(v) for v in res[n_acc:]]

            tail_blk = f.uniform_i32(start_blk + (pairs << i32(1)))
            rem_iters = f.uniform_i32(wg_max_cnt - (pairs << i32(1)))

            if const_expr(kw == 1):
                cond_two = rem_iters == i32(2)
                if_op = f.scf.IfOp(
                    fx.as_ir_value(cond_two),
                    [fx.as_ir_value(v).type for v in fin_acc],
                    has_else=True,
                )
                with f.InsertionPoint(if_op.then_block):
                    a_mid, s_mid = run_block(
                        tail_blk, 0, True, tail_blk + i32(1), fin_s, fin_acc
                    )
                    a_end, _ = run_block(
                        tail_blk + i32(1), 1, False, tail_blk + i32(2), s_mid, a_mid
                    )
                    f.scf.YieldOp([fx.as_ir_value(v) for v in a_end])
                with f.InsertionPoint(if_op.else_block):
                    a_end, _ = run_block(
                        tail_blk, 0, False, tail_blk + i32(1), fin_s, fin_acc
                    )
                    f.scf.YieldOp([fx.as_ir_value(v) for v in a_end])
                fin_acc = list(if_op.results)
            else:
                cond_three = rem_iters == i32(3)
                if3 = f.scf.IfOp(
                    fx.as_ir_value(cond_three),
                    [fx.as_ir_value(v).type for v in fin_acc],
                    has_else=True,
                )
                with f.InsertionPoint(if3.then_block):
                    a1, s1 = run_block(
                        tail_blk, 0, True, tail_blk + i32(1), fin_s, fin_acc
                    )
                    a2, s2 = run_block(
                        tail_blk + i32(1),
                        1,
                        True,
                        tail_blk + i32(2),
                        s1,
                        a1,
                        valid_next=has_last,
                    )
                    a3, _ = run_block(
                        tail_blk + i32(2),
                        0,
                        False,
                        tail_blk + i32(3),
                        s2,
                        a2,
                        valid_cur=has_last,
                    )
                    f.scf.YieldOp([fx.as_ir_value(v) for v in a3])
                with f.InsertionPoint(if3.else_block):
                    cond_two = rem_iters == i32(2)
                    if2 = f.scf.IfOp(
                        fx.as_ir_value(cond_two),
                        [fx.as_ir_value(v).type for v in fin_acc],
                        has_else=True,
                    )
                    with f.InsertionPoint(if2.then_block):
                        a1, s1 = run_block(
                            tail_blk,
                            0,
                            True,
                            tail_blk + i32(1),
                            fin_s,
                            fin_acc,
                            valid_next=has_last,
                        )
                        a2, _ = run_block(
                            tail_blk + i32(1),
                            1,
                            False,
                            tail_blk + i32(2),
                            s1,
                            a1,
                            valid_cur=has_last,
                        )
                        f.scf.YieldOp([fx.as_ir_value(v) for v in a2])
                    with f.InsertionPoint(if2.else_block):
                        a1, _ = run_block(
                            tail_blk, 0, False, tail_blk + i32(1), fin_s, fin_acc
                        )
                        f.scf.YieldOp([fx.as_ir_value(v) for v in a1])
                    f.scf.YieldOp([fx.as_ir_value(v) for v in if2.results])
                fin_acc = list(if3.results)

            # 1. Coherent (`aux=17`, `sc0 sc1`) FP32 partial store to MALL workspace.
            def emit_partial_stores(acc_list):
                for mi in range_constexpr(wm):
                    m_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col
                    if m_loc < rem_m:
                        for b in range_constexpr(wn):
                            n_loc = wave_n * i32(wn * 16) + i32(b * 16) + part * i32(4)
                            base_off = (m_loc * n_cols + col0 + n_loc) * i32(4)
                            if n_loc + i32(4) <= rem_n:
                                f.buf_store_v4f32(
                                    acc_list[mi * wn + b],
                                    rsrc_tmp_split,
                                    base_off,
                                    i32(0),
                                    17,
                                )
                            else:
                                v = Vec(acc_list[mi * wn + b])
                                v0, v1, v2 = f32(v[0]), f32(v[1]), f32(v[2])
                                if n_loc < rem_n:
                                    f.buf_store_f32(
                                        v0, rsrc_tmp_split, base_off, i32(0), 17
                                    )
                                if n_loc + i32(1) < rem_n:
                                    f.buf_store_f32(
                                        v1,
                                        rsrc_tmp_split,
                                        base_off + i32(4),
                                        i32(0),
                                        17,
                                    )
                                if n_loc + i32(2) < rem_n:
                                    f.buf_store_f32(
                                        v2,
                                        rsrc_tmp_split,
                                        base_off + i32(8),
                                        i32(0),
                                        17,
                                    )

            if const_expr(kw == 1):
                emit_partial_stores(fin_acc)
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
                            acc_sum = f.arith.AddFOp(acc_sum, other).result
                        red_accs.append(acc_sum)
                    emit_partial_stores(red_accs)

            # 2. Wait for all waves' `sc0 sc1` partial stores + K-loop LDS reads,
            #    then atomically arrive on this tile's MALL counter (`sc0 sc1`).
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            fx.rocdl.s_barrier()

            tile_id = f.uniform_i32(m_block * n_blocks + n_block)
            cnt_ptr = p_cnt + i64(tile_id) * i64(4)
            if tid == i32(0):
                prev = f.atomic_add_mall(cnt_ptr, i32(1))
                is_last_w = (prev == i32(sk - 1)).select(i32(1), i32(0))
                f.lds_write_i32(is_last_w, smem_base, i32(0))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(inject_race != 3):
                fx.rocdl.s_barrier()
            is_last = f.uniform_i32(f.lds_read_i32(smem_base, i32(0)))

            # 3. Exactly one WG (the last split to arrive) performs deterministic
            #    ordered `s = 0..sk-1` reduction -> BF16 Y + counter reset to 0.
            if is_last != i32(0):
                if const_expr(drop_final_scale):
                    g_scale = f32(1.0)
                else:
                    g_scale = f.buf_load_f32(rsrc_g, i32(0), i32(0), 0)
                rsrc_y = f.make_rsrc(
                    p_y + i64(row0) * i64(n_cols) * i64(2),
                    i64(rem_m) * i64(n_cols) * i64(2),
                )
                if const_expr(sk <= 8):
                    tmp_rsrcs = [
                        f.make_rsrc(p_tmp_row + i64(s) * slice_bytes, tile_tmp_nrec)
                        for s in range_constexpr(sk)
                    ]
                vecs_per_row = bn // 4
                total_vecs = bm * vecs_per_row
                for step_idx in range_constexpr(0, total_vecs, threads):
                    v_idx = i32(step_idx) + tid
                    if v_idx < i32(total_vecs):
                        r_loc = v_idx // i32(vecs_per_row)
                        c_loc = (v_idx % i32(vecs_per_row)) * i32(4)
                        if r_loc < rem_m:
                            tmp_off = (r_loc * n_cols + col0 + c_loc) * i32(4)
                            y_off = (r_loc * n_cols + col0 + c_loc) * i32(2)
                            if c_loc + i32(4) <= rem_n:
                                if const_expr(sk <= 8):
                                    s_vals = [
                                        f.buf_load_v4f32(
                                            tmp_rsrcs[s], tmp_off, i32(0), 17
                                        )
                                        for s in range_constexpr(sk)
                                    ]
                                    acc_v = s_vals[0]
                                    for s in range_constexpr(1, sk):
                                        acc_v = f.arith.AddFOp(acc_v, s_vals[s]).result
                                else:
                                    r0 = f.make_rsrc(p_tmp_row, tile_tmp_nrec)
                                    acc_v = f.buf_load_v4f32(r0, tmp_off, i32(0), 17)
                                    for s in range_constexpr(1, sk):
                                        rs = f.make_rsrc(
                                            p_tmp_row + i64(s) * slice_bytes,
                                            tile_tmp_nrec,
                                        )
                                        nxt_v = f.buf_load_v4f32(
                                            rs, tmp_off, i32(0), 17
                                        )
                                        acc_v = f.arith.AddFOp(acc_v, nxt_v).result
                                vv = Vec(acc_v)
                                w0 = f.pk_bf16(
                                    f32(vv[0]) * g_scale, f32(vv[1]) * g_scale
                                )
                                w1 = f.pk_bf16(
                                    f32(vv[2]) * g_scale, f32(vv[3]) * g_scale
                                )
                                v2w = Vec.from_elements([w0, w1], i32)
                                f.buf_store_v2i32(v2w, rsrc_y, y_off, i32(0))
                            else:
                                for j in range_constexpr(3):
                                    c_j = c_loc + i32(j)
                                    if c_j < rem_n:
                                        toff_j = tmp_off + i32(j * 4)
                                        if const_expr(sk <= 8):
                                            acc_s = f.buf_load_f32(
                                                tmp_rsrcs[0], toff_j, i32(0), 17
                                            )
                                            for s in range_constexpr(1, sk):
                                                acc_s = acc_s + f.buf_load_f32(
                                                    tmp_rsrcs[s], toff_j, i32(0), 17
                                                )
                                        else:
                                            r0 = f.make_rsrc(p_tmp_row, tile_tmp_nrec)
                                            acc_s = f.buf_load_f32(
                                                r0, toff_j, i32(0), 17
                                            )
                                            for s in range_constexpr(1, sk):
                                                rs = f.make_rsrc(
                                                    p_tmp_row + i64(s) * slice_bytes,
                                                    tile_tmp_nrec,
                                                )
                                                acc_s = acc_s + f.buf_load_f32(
                                                    rs, toff_j, i32(0), 17
                                                )
                                        f.buf_store_i16(
                                            f.bf16_i16(acc_s * g_scale),
                                            rsrc_y,
                                            y_off + i32(j * 2),
                                            i32(0),
                                        )

                # Reset tile counter back to 0 in MALL after all waves finish.
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.rocdl.s_barrier()
                if tid == i32(0):
                    f.atomic_xchg_mall(cnt_ptr, i32(0))
                    fx.rocdl.s_waitcnt(vmcnt=0)

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_w: fx.Int64,
        p_s: fx.Int64,
        p_g: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        k_cols: fx.Int32,
        p_tmp: fx.Int64,
        p_y: fx.Int64,
        p_cnt: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_x=p_x,
            p_w=p_w,
            p_s=p_s,
            p_g=p_g,
            m_rows=m_rows,
            n_cols=n_cols,
            k_cols=k_cols,
            p_tmp=p_tmp,
            p_y=p_y,
            p_cnt=p_cnt,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)
# ---------------------------------------------------------------------------


@cache
def build_nvfp4_v3_reduce(sk: int, *, preload: bool = False):
    """Native FlyDSL KARG_PRELOAD split-K FP32->BF16 reduction (0 LDS, 0 barriers)."""
    assert sk >= 2
    f = _fly()
    fx, Vec = f.fx, f.Vec
    range_constexpr = f.range_constexpr

    threads = 128  # 2 waves/WG -> fills all 256 CUs even at M=16 (208-272 WGs)!
    kname = f"glimmer_nvfp4_v3_reduce_sk{sk}"

    @f.flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    @kernargs_first("p_tmp", "p_g", "p_y", "total_elems", force=preload)
    def kernel(
        p_tmp: fx.Int64,
        p_g: fx.Int64,
        p_y: fx.Int64,
        total_elems: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.block_idx.x * i32(threads) + fx.thread_idx.x
        elem0 = tid * i32(4)

        rsrc_g = f.make_rsrc(p_g, i64(4))
        g_scale = f.buf_load_f32(rsrc_g, i32(0), i32(0), 0)
        rsrc_y = f.make_rsrc(p_y, i64(total_elems) * i64(2))

        slice_bytes = i64(total_elems) * i64(4)
        s_rsrcs = [
            f.make_rsrc(p_tmp + i64(s) * slice_bytes, slice_bytes)
            for s in range_constexpr(sk)
        ]

        if elem0 + i32(4) <= total_elems:
            voff = elem0 * i32(4)
            acc = f.buf_load_v4f32(s_rsrcs[0], voff, i32(0), 0)
            for s in range_constexpr(1, sk):
                nxt = f.buf_load_v4f32(s_rsrcs[s], voff, i32(0), 0)
                acc = f.arith.AddFOp(acc, nxt).result
            v = Vec(acc)
            w0 = f.pk_bf16(f32(v[0]) * g_scale, f32(v[1]) * g_scale)
            w1 = f.pk_bf16(f32(v[2]) * g_scale, f32(v[3]) * g_scale)
            v2w = Vec.from_elements([w0, w1], i32)
            f.buf_store_v2i32(v2w, rsrc_y, elem0 * i32(2), i32(0))
        elif elem0 < total_elems:
            for j in range_constexpr(3):
                e = elem0 + i32(j)
                if e < total_elems:
                    voff = e * i32(4)
                    acc_s = f.buf_load_f32(s_rsrcs[0], voff, i32(0), 0)
                    for s in range_constexpr(1, sk):
                        acc_s = acc_s + f.buf_load_f32(s_rsrcs[s], voff, i32(0), 0)
                    f.buf_store_i16(
                        f.bf16_i16(acc_s * g_scale), rsrc_y, e * i32(2), i32(0)
                    )

    @f.flyc.jit
    def launch(
        p_tmp: fx.Int64,
        p_g: fx.Int64,
        p_y: fx.Int64,
        total_elems: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_tmp=p_tmp,
            p_g=p_g,
            p_y=p_y,
            total_elems=total_elems,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Public Runtime & Warmup Entrypoints
# ---------------------------------------------------------------------------


def _fused_sk_reduce_allowed(m: int, n: int, k: int) -> bool:
    """Restrict default fused split-K epilogue strictly to silicon-verified
    MI355X target QKV (`8704x6656`, `1 <= M <= 32`: `sk3` `-0.332 ms/rd` at
    `c4` and `sk5` `-0.351 ms/rd` at `c1`, both `diff_bytes == 0` and `200/200`
    HIP-graph PASS on `mi-g1-30`)."""
    return 1 <= m <= 32 and n == 8704 and k == 6656


def nvfp4_w4a16_v3(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    *,
    config: NvFp4V3Config | None = None,
    inject_race: int = 0,
    fused_sk_reduce: bool | None = None,
    drop_final_scale: bool = False,
) -> torch.Tensor:
    """Execute 100% native FlyDSL gfx950 direct NVFP4 v3 W4A16 GEMM."""
    m, k = x.shape
    n = w.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0 or n == 0:
        return y
    if not x.is_contiguous() or x.data_ptr() % 16 != 0:
        x = x.contiguous()
        if x.data_ptr() % 16 != 0:
            x = x.clone()
    scales = s.view(torch.uint8)
    c = (
        _pick_sk_safe(config, k // _BLOCK_K)
        if config is not None
        else pick_nvfp4_v3_config(m, n, k)
    )
    m_blocks = -(-m // c.bm)
    n_blocks = -(-n // c.bn)
    grid = m_blocks * n_blocks * c.sk
    preload = preload_enabled()

    if c.sk == 1:
        _run(
            build_nvfp4_v3_gemm(c, preload=preload, inject_race=inject_race),
            x.data_ptr(),
            w.data_ptr(),
            scales.data_ptr(),
            g.data_ptr(),
            y.data_ptr(),
            m,
            n,
            k,
            grid,
            device=x.device,
        )
        return y

    total_elems = m * n
    tmp = _get_splitk_workspace(x, c.sk * total_elems)
    use_fused = (
        bool(envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE)
        and _fused_sk_reduce_allowed(m, n, k)
        if fused_sk_reduce is None
        else bool(fused_sk_reduce)
    )
    if use_fused:
        cnt = _get_splitk_counters(x, m_blocks * n_blocks)
        _run(
            build_nvfp4_v3_fused_sk_gemm(
                c,
                preload=preload,
                inject_race=inject_race,
                drop_final_scale=drop_final_scale,
            ),
            x.data_ptr(),
            w.data_ptr(),
            scales.data_ptr(),
            g.data_ptr(),
            m,
            n,
            k,
            tmp.data_ptr(),
            y.data_ptr(),
            cnt.data_ptr(),
            grid,
            device=x.device,
        )
        return y

    _run(
        build_nvfp4_v3_gemm(c, preload=preload, inject_race=inject_race),
        x.data_ptr(),
        w.data_ptr(),
        scales.data_ptr(),
        g.data_ptr(),
        tmp.data_ptr(),
        m,
        n,
        k,
        grid,
        device=x.device,
    )
    red_grid = -(-total_elems // (128 * 4))
    _run(
        build_nvfp4_v3_reduce(c.sk, preload=preload),
        tmp.data_ptr(),
        g.data_ptr(),
        y.data_ptr(),
        total_elems,
        red_grid,
        device=x.device,
    )
    return y


def warm_up(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    *,
    rows: tuple[int, ...] = V3_WARMUP_ROWS,
    max_rows: int = 192,
) -> int:
    """Precompile all distinct v3 configs for one NVFP4 linear (0 late JIT)."""
    n = weight.shape[0]
    k = weight.shape[1] * 2
    if k % _BLOCK_K != 0 or n % 2 != 0:
        return 0
    seen: set[tuple[NvFp4V3Config, bool]] = set()
    max_ws_elems = 0
    max_tiles = 0
    fsk_env = bool(envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE)
    for r in rows:
        m = min(r, max_rows)
        if m <= 0 or not supports_nvfp4_v3(m, n, k):
            continue
        c = pick_nvfp4_v3_config(m, n, k)
        use_fused = c.sk > 1 and fsk_env and _fused_sk_reduce_allowed(m, n, k)
        if c.sk > 1:
            max_ws_elems = max(max_ws_elems, c.sk * m * n)
            if use_fused:
                max_tiles = max(max_tiles, -(-m // c.bm) * -(-n // c.bn))
        key = (c, use_fused)
        if key in seen:
            continue
        seen.add(key)
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=weight.device)
        nvfp4_w4a16_v3(
            x,
            weight,
            weight_scale,
            weight_global_scale,
            config=c,
            fused_sk_reduce=use_fused,
        )
    if max_ws_elems > 0:
        _get_splitk_workspace(weight, max_ws_elems)
    if max_tiles > 0:
        _get_splitk_counters(weight, max_tiles)
    return len(seen)


def warm_up_all_glimmer_shapes(
    device: torch.device | str = "cuda",
    *,
    rows: tuple[int, ...] = V3_WARMUP_ROWS,
    include_sweep: bool = False,
) -> int:
    """Precompile every distinct v3 kernel across all Glimmer NVFP4 linears."""
    configs: dict[tuple[NvFp4V3Config, bool], tuple[int, int]] = {}
    fsk_env = bool(envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE)
    if include_sweep:
        for c in ALL_SWEEP_CONFIGS:
            k_min = max(_BLOCK_K, c.sk * c.kw * _BLOCK_K)
            configs[(c, False)] = (c.bm, k_min)
    else:
        for n, k in GLIMMER_NVFP4_SHAPES:
            for m in rows:
                c = pick_nvfp4_v3_config(m, n, k)
                use_fused = c.sk > 1 and fsk_env and _fused_sk_reduce_allowed(m, n, k)
                if (c, use_fused) not in configs:
                    configs[(c, use_fused)] = (m, k)
    for (c, use_fused), (m, k) in sorted(
        configs.items(),
        key=lambda kv: (
            kv[0][0].bm,
            kv[0][0].bn,
            kv[0][0].mw,
            kv[0][0].nw,
            kv[0][0].kw,
            kv[0][0].sk,
            kv[0][1],
        ),
    ):
        n_dummy = c.bn
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        w = torch.zeros((n_dummy, k // 2), dtype=torch.uint8, device=device)
        s = torch.zeros((n_dummy, k // 16), dtype=torch.uint8, device=device)
        g = torch.ones((1,), dtype=torch.float32, device=device)
        nvfp4_w4a16_v3(x, w, s, g, config=c, fused_sk_reduce=use_fused)
    return len(configs)
