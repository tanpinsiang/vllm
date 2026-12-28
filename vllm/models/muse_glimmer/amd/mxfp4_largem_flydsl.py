# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) Mid/Large-M (33 <= M <= 2048+)
Hardware FP4 MFMA MXFP4 (E2M1 x E8M0 block-32) MLP GEMM.

Targets the #1 remaining MXFP4 MLP bottleneck on Muse Glimmer 1.5 30B across
`c4` (`M=64`), `c16` (`M=128..192`), `c32` (`M=192..256`), `c64` (`M=320`),
`c128` (`M=384`), and `8K/32K/128K` prefill (`M=512..2048`):

  - `gate_up_proj`: `N = 39936, K = 6656` (52 layers)
  - `down_proj`:    `N = 6656,  K = 19968` (52 layers)

Key CDNA4 (`gfx950`) architectural properties:
  * **100% Native FlyDSL MLIR/ROCDL — ZERO inline assembly (`llvm.inline_asm`),
    ZERO HIP, ZERO Triton, ZERO `aiter` import inside the compiler.**
  * **ZERO Weight Repacking:** Consumes AITER's exact existing `bpreshuffle`
    (`layout=(16, 16)`) FP4 weights `[N, K/2]` and `e8m0_shuffle` (`32x8`)
    weight scales `[N, K/32]` prepared by `AiterMxfp4LinearKernel`, plus
    activation outputs from `per_1x32_f4_quant_hip`, `dynamic_mxfp4_quant`, or
    Glimmer's fused `VLLM_ROCM_GLIMMER_FUSED_{SILU,SANDWICH}_MXFP4_QUANT=1`
    (supporting BOTH `a_scale_shuffled=True` and flat `a_scale_shuffled=False`,
    verified bit-exact `diff_bytes == 0`).
  * **Native CDNA4 Hardware FP4 MFMA (`rocdl.mfma_scale_f32_16x16x128_f8f6f4`,
    `cbsz=4, blgp=4`) + Native Async Global-to-LDS 128-bit DMA
    (`rocdl.raw_ptr_buffer_load_async_lds` + `asyncmark` / `wait_asyncmark`):**
      - `A` (`[M, K/2]` row-major) streams directly from global/L2 -> LDS via
        100%-coalesced 128 B async G2S DMA with provably 0-bank-conflict
        64-bank XOR swizzling (`c ^ ((r >> 1) & 7)`) — **0 `ds_write` ops,
        0 LDS bank conflicts, tiny 12-48 KB LDS**.
      - `B` (`bpreshuffle`) loads directly via 100%-coalesced 128 B/quarter-wave
        `buffer_load_dwordx4` straight into MFMA operand VGPRs — **0 `B` LDS,
        0 `B` barriers, 0 unpack VALU, 0% `B` duplication across waves for all
        `mw=1` tiles (`32x64`, `64x64`, `64x128`, `64x256`)**.
      - `B_scale` (`e8m0_shuffle`) and `A_scale` (`e8m0_shuffle` or flat with
        0-LDS `ds_bpermute`) load directly into MFMA scale VGPRs.
  * **Two Zero-`vmcnt(0)`-in-K-Loop Pipelines:**
      1. **Triple-Buffered Async-G2S Staged Pipeline (`STAGES = 3`, ONLY 1
         `s_barrier` per `BK = 256` step!):** 2 full K-blocks of `A` DMA in
         flight (`wait_asyncmark(1)`), `k_sub`-pipelined `B` loads overlapping
         `s_setprio(1)` MFMA bursts, 12-48 KB LDS for 2-6 WGs/CU occupancy.
      2. **True CDNA4 8-Wave Disjoint-Half Ping-Pong (`pp8`, `128x128` &
         `128x256`, 32 KB LDS):** `wave_m=0` and `wave_m=1` own strictly
         disjoint 16 KB LDS halves (`A_lo` vs `A_hi`), staggered by 1 barrier
         so `s_setprio(1)` 16/32-MFMA bursts overlap 100% with peer VMEM/DMA/DS.
  * **8-XCD-Aware Bijective WG Swizzling (`XCD = wg % 8`):** Keeps `split_id`
    outermost and `m_block` innermost so both `A` and `B` maximize 4 MB XCD L2
    reuse; activates deterministic 0-LDS FlyDSL `split_k in {2, 4}` when 1-pass
    grid underfills 256 CUs (`down_proj` at `M=33..128`), and 1-pass `sk=1` for
    `M >= 192` (`c32`/`c64`/`c128`/prefill) for zero reduce launches and strict
    `diff_bytes == 0` row invariance.
  * **Honors `VLLM_ROCM_GLIMMER_KARG_PRELOAD=1`:** All 14 GEMM argument dwords
    (5 reduce dwords) fit in preloaded user SGPRs (`priv=0, spills=0/0,
    wbl2=0, wf=0, kloop_vm0=0`).
"""

import functools
import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

_BLOCK_K = 256  # 8 MXFP4 block-32 groups = 128 packed bytes/row = 2 K=128 MFMAs
_XCDS = 8
# CDNA (gfx9xx) AMD buffer resource flags: DATA_FORMAT=7 (float), NUM_FORMAT=4 (32b).
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)

# Production Muse Glimmer 1.5 30B MXFP4 MLP shapes (N, K).
GLIMMER_MXFP4_LARGEM_SHAPES: tuple[tuple[int, int], ...] = (
    (39936, 6656),  # 52x gate_up_proj
    (6656, 19968),  # 52x down_proj
)

# Default runtime dispatch bounds (can be refined via LARGEM_SPEC env).
DEFAULT_MIN_M = 33
DEFAULT_MAX_M = 2048

# Reusable per-device FP32 split-K workspace (allocated lazily when sk > 1).
_SPLITK_WORKSPACE: dict[torch.device, torch.Tensor] = {}


@dataclass(frozen=True)
class MxFp4LargeMConfig:
    """One compiled FlyDSL gfx950 native MXFP4 Mid/Large-M GEMM variant."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    sk: int = 1
    pingpong: bool = False
    a_scale_shuffled: bool = True
    weight_cache: int = (
        0  # 0: L1/L2 cached (m_blocks >= 2); 2: `nt` streaming (m_blocks == 1)
    )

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
    def pipe_tag(self) -> str:
        return "pp8" if self.pingpong else "s3"

    @property
    def tag(self) -> str:
        sh = "sh1" if self.a_scale_shuffled else "sh0"
        sk_tag = f"_sk{self.sk}" if self.sk > 1 else ""
        wc_tag = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w"
            f"_{self.pipe_tag}_{sh}{sk_tag}{wc_tag}"
        )


# Named tile templates (k & a_scale_shuffled filled per shape).
_TILE_REGISTRY: dict[str, tuple[int, int, int, int, int, bool, int]] = {
    # name -> (bm, bn, mw, nw, sk, pingpong, weight_cache)
    "32x64_1x4w_s3_sk1": (32, 64, 1, 4, 1, False, 0),
    "32x64_1x4w_s3_sk2": (32, 64, 1, 4, 2, False, 0),
    "64x64_1x4w_s3_sk1": (64, 64, 1, 4, 1, False, 0),
    "64x64_1x4w_s3_sk2": (64, 64, 1, 4, 2, False, 0),
    "64x64_1x4w_s3_sk4": (64, 64, 1, 4, 4, False, 2),
    "64x64_2x2w_s3_sk1": (64, 64, 2, 2, 1, False, 0),
    "64x64_2x2w_s3_sk2": (64, 64, 2, 2, 2, False, 0),
    "64x64_2x2w_s3_sk4": (64, 64, 2, 2, 4, False, 2),
    "64x128_1x4w_s3_sk1": (64, 128, 1, 4, 1, False, 0),
    "64x128_1x4w_s3_sk1_c2": (64, 128, 1, 4, 1, False, 2),
    "64x128_1x4w_s3_sk2": (64, 128, 1, 4, 2, False, 0),
    "64x128_1x4w_s3_sk4": (64, 128, 1, 4, 4, False, 2),
    "64x128_2x2w_s3_sk1": (64, 128, 2, 2, 1, False, 0),
    "64x128_2x2w_s3_sk2": (64, 128, 2, 2, 2, False, 0),
    "64x256_1x4w_s3_sk1": (64, 256, 1, 4, 1, False, 0),
    "64x256_1x4w_s3_sk1_c2": (64, 256, 1, 4, 1, False, 2),
    "128x128_2x2w_s3_sk1": (128, 128, 2, 2, 1, False, 0),
    "128x128_2x2w_s3_sk2": (128, 128, 2, 2, 2, False, 0),
    "128x128_2x4w_s3_sk1": (128, 128, 2, 4, 1, False, 0),
    "128x128_2x4w_pp8_sk1": (128, 128, 2, 4, 1, True, 0),
    "128x128_2x4w_pp8_sk2": (128, 128, 2, 4, 2, True, 0),
    "128x256_2x4w_s3_sk1": (128, 256, 2, 4, 1, False, 0),
    "128x256_2x4w_pp8_sk1": (128, 256, 2, 4, 1, True, 0),
}


def make_config_from_name(
    name: str, k: int, *, a_scale_shuffled: bool = True
) -> MxFp4LargeMConfig:
    """Instantiate an `MxFp4LargeMConfig` from a registered tile preset name."""
    if name not in _TILE_REGISTRY:
        raise ValueError(
            f"Unknown MXFP4 Large-M tile {name!r}; known: {sorted(_TILE_REGISTRY)}"
        )
    bm, bn, mw, nw, sk, pp, wc = _TILE_REGISTRY[name]
    return MxFp4LargeMConfig(
        k=k,
        bm=bm,
        bn=bn,
        mw=mw,
        nw=nw,
        sk=sk,
        pingpong=pp,
        a_scale_shuffled=a_scale_shuffled,
        weight_cache=wc,
    )


@functools.cache
def _parse_spec(spec_str: str):
    """Parse optional `VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_LARGEM_SPEC` string.

    Syntax (semicolon- or comma-separated `key=val` entries):
      - `min_m=64`, `max_m=2048`
      - `NxK=off` or `NxK=<tile_name>` (e.g. `6656x19968=64x128_1x4w_s3_sk2`)
      - `MxNxK=off` or `MxNxK=<tile_name>` (e.g. `320x39936x6656=64x256_1x4w_s3_sk1`)
      - `Mlo-Mhi:NxK=<tile_name>` (e.g. `33-128:6656x19968=64x64_1x4w_s3_sk2`)
    """
    min_m = DEFAULT_MIN_M
    max_m = DEFAULT_MAX_M
    exact_mnk: dict[tuple[int, int, int], str] = {}
    range_mnk: list[tuple[int, int, int, int, str]] = []
    shape_nk: dict[tuple[int, int], str] = {}
    if not spec_str:
        return min_m, max_m, exact_mnk, tuple(range_mnk), shape_nk
    for raw in spec_str.replace(",", ";").split(";"):
        tok = raw.strip()
        if not tok or "=" not in tok:
            continue
        lhs, rhs = tok.split("=", 1)
        lhs = lhs.strip().lower()
        rhs = rhs.strip()
        if lhs == "min_m":
            min_m = int(rhs)
        elif lhs == "max_m":
            max_m = int(rhs)
        elif ":" in lhs:
            mr, nk = lhs.split(":", 1)
            mlo, mhi = (int(x) for x in mr.split("-", 1))
            n_v, k_v = (int(x) for x in nk.split("x", 1))
            range_mnk.append((mlo, mhi, n_v, k_v, rhs))
        else:
            parts = [int(x) for x in lhs.split("x")]
            if len(parts) == 3:
                exact_mnk[(parts[0], parts[1], parts[2])] = rhs
            elif len(parts) == 2:
                shape_nk[(parts[0], parts[1])] = rhs
    return min_m, max_m, exact_mnk, tuple(range_mnk), shape_nk


_SILICON_WINNING_SPEC = (
    "6656x19968=off;"
    "39936x6656=off;"
    "64x6656x19968=64x64_1x4w_s3_sk4;"
    "128x6656x19968=64x64_1x4w_s3_sk2;"
    "192x6656x19968=128x128_2x4w_pp8_sk2;"
    "64x39936x6656=64x256_1x4w_s3_sk1_c2"
)


def _active_spec_str() -> str:
    try:
        from vllm import envs

        val = getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_LARGEM_SPEC", None)
        if val:
            return str(val)
    except Exception:
        pass
    return os.environ.get(
        "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_LARGEM_SPEC", _SILICON_WINNING_SPEC
    )


def resolve_largem_policy(
    m: int,
    n: int,
    k: int,
    *,
    a_scale_shuffled: bool = True,
    spec_str: str | None = None,
) -> MxFp4LargeMConfig | None:
    """Return the active config for `(m, n, k)`, or `None` if gated OFF."""
    if n <= 0 or n % 32 != 0 or k < 2 * _BLOCK_K or k % _BLOCK_K != 0:
        return None
    spec = _active_spec_str() if spec_str is None else spec_str
    min_m, max_m, exact_mnk, range_mnk, shape_nk = _parse_spec(spec)
    if m < min_m or m > max_m:
        return None
    override = exact_mnk.get((m, n, k))
    if override is None:
        for mlo, mhi, nv, kv, val in range_mnk:
            if mlo <= m <= mhi and nv == n and kv == k:
                override = val
                break
    if override is None:
        override = shape_nk.get((n, k))
    if override is not None:
        if override.lower() in ("off", "none", "0", "aiter"):
            return None
        cfg = make_config_from_name(override, k, a_scale_shuffled=a_scale_shuffled)
        if (k // _BLOCK_K) >= 2 * cfg.sk:
            return cfg
        return None
    return pick_mxfp4_largem_config(m, n, k, a_scale_shuffled=a_scale_shuffled)


def pick_mxfp4_largem_config(
    m: int,
    n: int,
    k: int,
    *,
    a_scale_shuffled: bool = True,
) -> MxFp4LargeMConfig:
    """Select the default CDNA4 (`gfx950`) MXFP4 Mid/Large-M tile for `(m, n, k)`.

    Design goals on MI355X (256 CUs / 8 XCDs):
      - `down_proj (N=6656, K=19968)` (narrow N, deep K=78 blocks):
          * `33 <= M <= 64` (`c4`): `64x64_1x4w_s3_sk4` (416 WGs, `W` read ONCE
            with `nt`, 0% B dup, 4x A reuse) when `K >= 2048`, else `32x64_sk2`/`sk1`.
          * `65 <= M <= 128` (`c16`): `64x64_1x4w_s3_sk2` (416 WGs, 0% B dup).
          * `129 <= M <= 256` (`c32`): `64x64_1x4w_s3_sk1` (`M=192`: 312 WGs,
            `M=256`: 416 WGs — 1-pass, ZERO split-K, 0% B dup!).
          * `257 <= M <= 512` (`c64`/`c128`): `64x128_1x4w_s3_sk1` (`M=320`:
            260 WGs, `M=384`: 312 WGs, `M=512`: 416 WGs — 1-pass, ZERO split-K,
            0% M-row waste at `M=320`, 100% B_scale utilization!).
          * `513 <= M <= 1536` (`Prefill-M`): `128x128_2x4w_pp8_sk1` (8-wave
            ping-pong, 32 KB LDS, `M=1024`: 416 WGs, 2 WGs/CU!).
          * `M >= 1537` (`Prefill-L`): `128x256_2x4w_pp8_sk1` (`M=2048`: 416 WGs,
            256 MFMAs/WG, peak PFLOPS!).
      - `gate_up_proj (N=39936, K=6656)` (wide N, medium K=26 blocks):
          * `33 <= M <= 64` (`c4`): `64x128_1x4w_s3_sk1_c2` (312 WGs, 1-pass,
            `nt` streaming `B`, 0% B dup!).
          * `65 <= M <= 384` (`c16`/`c32`/`c64`/`c128`): `64x256_1x4w_s3_sk1`
            (`M=128`: 312 WGs, `M=192`: 468 WGs, `M=256`: 624 WGs, `M=320`:
            780 WGs = 3.05 WGs/CU, `M=384`: 936 WGs — 1-pass, 0% B dup, 4x A
            reuse, 32 MFMAs/wave, 24 KB LDS!).
          * `M >= 385` (`Prefill`): `128x256_2x4w_pp8_sk1` (`M=512`: 624 WGs,
            `M=1024`: 1,248 WGs, `M=2048`: 2,496 WGs — true 8-wave ping-pong,
            256 MFMAs/WG, 32 KB LDS!).
    """
    assert k >= 2 * _BLOCK_K and k % _BLOCK_K == 0, (
        f"K={k} must be >= 512 and a multiple of 256"
    )
    assert n > 0 and n % 32 == 0, f"N={n} must be a positive multiple of 32"
    total_blocks = k // _BLOCK_K

    if n <= 10240:
        if m <= 64:
            if total_blocks >= 8:
                return make_config_from_name(
                    "64x64_1x4w_s3_sk4", k, a_scale_shuffled=a_scale_shuffled
                )
            if total_blocks >= 4:
                return make_config_from_name(
                    "64x64_1x4w_s3_sk2", k, a_scale_shuffled=a_scale_shuffled
                )
            return make_config_from_name(
                "64x64_1x4w_s3_sk1", k, a_scale_shuffled=a_scale_shuffled
            )
        if m <= 128:
            if total_blocks >= 4:
                return make_config_from_name(
                    "64x64_1x4w_s3_sk2", k, a_scale_shuffled=a_scale_shuffled
                )
            return make_config_from_name(
                "64x64_1x4w_s3_sk1", k, a_scale_shuffled=a_scale_shuffled
            )
        if m <= 256:
            return make_config_from_name(
                "64x64_1x4w_s3_sk1", k, a_scale_shuffled=a_scale_shuffled
            )
        if m <= 512:
            return make_config_from_name(
                "64x128_1x4w_s3_sk1", k, a_scale_shuffled=a_scale_shuffled
            )
        if m <= 1536:
            return make_config_from_name(
                "128x128_2x4w_pp8_sk1", k, a_scale_shuffled=a_scale_shuffled
            )
        return make_config_from_name(
            "128x256_2x4w_pp8_sk1", k, a_scale_shuffled=a_scale_shuffled
        )

    # Wide N (`gate_up_proj`, N=39936, K=6656)
    if m <= 64:
        return make_config_from_name(
            "64x128_1x4w_s3_sk1_c2", k, a_scale_shuffled=a_scale_shuffled
        )
    if m <= 384:
        return make_config_from_name(
            "64x256_1x4w_s3_sk1", k, a_scale_shuffled=a_scale_shuffled
        )
    return make_config_from_name(
        "128x256_2x4w_pp8_sk1", k, a_scale_shuffled=a_scale_shuffled
    )


def sweep_mxfp4_largem_configs(
    m: int,
    n: int,
    k: int,
    *,
    a_scale_shuffled: bool = True,
) -> list[MxFp4LargeMConfig]:
    """Return curated candidate tiles per `(m, n, k)` for MI355X silicon sweep."""
    assert k >= 2 * _BLOCK_K and k % _BLOCK_K == 0 and n > 0 and n % 32 == 0
    total_blocks = k // _BLOCK_K
    default_cfg = pick_mxfp4_largem_config(m, n, k, a_scale_shuffled=a_scale_shuffled)

    if n <= 10240:
        if m <= 64:
            names = [
                "64x64_1x4w_s3_sk4",
                "64x64_2x2w_s3_sk4",
                "32x64_1x4w_s3_sk2",
                "64x64_1x4w_s3_sk2",
                "64x128_1x4w_s3_sk4",
                "64x128_1x4w_s3_sk2",
                "64x64_1x4w_s3_sk1",
            ]
        elif m <= 128:
            names = [
                "64x64_1x4w_s3_sk2",
                "64x64_2x2w_s3_sk2",
                "32x64_1x4w_s3_sk1",
                "64x128_1x4w_s3_sk2",
                "64x128_2x2w_s3_sk2",
                "64x64_1x4w_s3_sk1",
                "64x128_1x4w_s3_sk1",
            ]
        elif m <= 256:
            names = [
                "64x64_1x4w_s3_sk1",
                "64x64_2x2w_s3_sk1",
                "64x128_1x4w_s3_sk2",
                "64x128_1x4w_s3_sk1",
                "64x128_2x2w_s3_sk2",
                "128x128_2x4w_pp8_sk2",
                "128x128_2x2w_s3_sk2",
            ]
        elif m <= 512:
            names = [
                "64x128_1x4w_s3_sk1",
                "64x128_1x4w_s3_sk2",
                "64x128_2x2w_s3_sk1",
                "64x64_1x4w_s3_sk1",
                "128x128_2x4w_pp8_sk1",
                "128x128_2x4w_pp8_sk2",
                "128x128_2x2w_s3_sk1",
                "128x128_2x4w_s3_sk1",
                "64x256_1x4w_s3_sk1",
            ]
        else:
            names = [
                "128x128_2x4w_pp8_sk1",
                "128x256_2x4w_pp8_sk1",
                "128x128_2x2w_s3_sk1",
                "128x128_2x4w_s3_sk1",
                "128x256_2x4w_s3_sk1",
                "64x128_1x4w_s3_sk1",
                "64x256_1x4w_s3_sk1",
            ]
    else:
        if m <= 64:
            names = [
                "64x128_1x4w_s3_sk1_c2",
                "64x128_1x4w_s3_sk1",
                "64x256_1x4w_s3_sk1_c2",
                "64x256_1x4w_s3_sk1",
                "64x128_2x2w_s3_sk1",
                "64x64_1x4w_s3_sk1",
            ]
        elif m <= 384:
            names = [
                "64x256_1x4w_s3_sk1",
                "64x256_1x4w_s3_sk1_c2",
                "64x128_1x4w_s3_sk1",
                "128x256_2x4w_pp8_sk1",
                "128x256_2x4w_s3_sk1",
                "128x128_2x4w_pp8_sk1",
                "128x128_2x2w_s3_sk1",
            ]
        else:
            names = [
                "128x256_2x4w_pp8_sk1",
                "128x256_2x4w_s3_sk1",
                "128x128_2x4w_pp8_sk1",
                "128x128_2x4w_s3_sk1",
                "128x128_2x2w_s3_sk1",
                "64x256_1x4w_s3_sk1",
            ]

    out: list[MxFp4LargeMConfig] = [default_cfg]
    seen: set[MxFp4LargeMConfig] = {default_cfg}
    for name in names:
        cfg = make_config_from_name(name, k, a_scale_shuffled=a_scale_shuffled)
        if total_blocks < 2 * cfg.sk:
            continue
        if cfg not in seen:
            seen.add(cfg)
            out.append(cfg)
    return out


def _get_splitk_workspace(device: torch.device, num_elems: int) -> torch.Tensor:
    buf = _SPLITK_WORKSPACE.get(device)
    if buf is None or buf.numel() < num_elems:
        alloc_elems = ((num_elems + 1048575) // 1048576) * 1048576
        buf = torch.empty((alloc_elems,), dtype=torch.float32, device=device)
        _SPLITK_WORKSPACE[device] = buf
    return buf


# ---------------------------------------------------------------------------
# 100% Pure-FlyDSL MLIR/ROCDL Helpers (ZERO inline asm, ZERO aiter import)
# ---------------------------------------------------------------------------


@functools.cache
def _fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, rocdl, scf
    from flydsl._mlir.ir import IndexType, InsertionPoint, Type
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
        # Strictly wave-uniform SGPR buffer descriptor -> 0 waterfall loops.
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

    def lds_a3_ptr(base_i32, byte_off_i32=None):
        addr = (
            fx.Int32(base_i32)
            if byte_off_i32 is None
            else (fx.Int32(base_i32) + fx.Int32(byte_off_i32))
        )
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def dma_g2s_async_b128(
        rsrc, lds_off_uniform_i32, voff_bytes, soff_bytes, cache_modifier=0
    ):
        # 100% pure MLIR/ROCDL async 128-bit Global-to-LDS DMA (ZERO inline asm!).
        # Pair with `rocdl.asyncmark()` and `rocdl.wait_asyncmark(n)`.
        lds_ptr = lds_a3_ptr(uniform_i32(lds_off_uniform_i32))
        aux = ir.IntegerAttr.get(T.i32, cache_modifier)
        rocdl.raw_ptr_buffer_load_async_lds(
            rsrc,
            lds_ptr,
            arith.ConstantOp(T.i32, 16).result,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            arith.ConstantOp(T.i32, 0).result,
            aux=aux,
        )

    def lds_read_v4i32(base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        return llvm.LoadOp(T.vec(4, T.i32), p, alignment=16).result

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

    def buf_store_v2i32(v2, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(v2),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_v4f32(v4, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(v4),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def gload_v4f32(addr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(addr_i64))
        ).result
        return llvm.LoadOp(T.vec(4, T.f32), p, alignment=16).result

    def gload_v2f32(addr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(addr_i64))
        ).result
        return llvm.LoadOp(T.vec(2, T.f32), p, alignment=8).result

    def gstore_v2i32(v2, addr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(addr_i64))
        ).result
        llvm.StoreOp(fx.as_ir_value(v2), p, alignment=8)

    def gstore_i32(val_i32, addr_i64):
        p = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr<1>"), fx.as_ir_value(fx.Int64(addr_i64))
        ).result
        llvm.StoreOp(fx.as_ir_value(fx.Int32(val_i32)), p, alignment=4)

    def bpermute(lane_byte_idx, val_i32):
        return fx.Int32(
            llvm.call_intrinsic(
                T.i32,
                "llvm.amdgcn.ds.bpermute",
                [
                    fx.as_ir_value(fx.Int32(lane_byte_idx)),
                    fx.as_ir_value(fx.Int32(val_i32)),
                ],
                [],
                [],
            )
        )

    def pk_bf16(a_f32, b_f32):
        return fx.Int32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(fx.Float32(a_f32)),
                fx.as_ir_value(fx.Float32(b_f32)),
            )
        )

    def mfma_fp4(b_op, a_op, acc, opsel_b, sb_v, opsel_a, sa_v):
        return fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [b_op, a_op, acc, 4, 4, opsel_b, sb_v, opsel_a, sa_v],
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
        lds_a3_ptr=lds_a3_ptr,
        dma_g2s_async_b128=dma_g2s_async_b128,
        lds_read_v4i32=lds_read_v4i32,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_i32=buf_load_i32,
        buf_store_v2i32=buf_store_v2i32,
        buf_store_v4f32=buf_store_v4f32,
        gload_v4f32=gload_v4f32,
        gload_v2f32=gload_v2f32,
        gstore_v2i32=gstore_v2i32,
        gstore_i32=gstore_i32,
        bpermute=bpermute,
        pk_bf16=pk_bf16,
        mfma_fp4=mfma_fp4,
    )


def _swizzle_col16(fx, row_i32, col16_i32):
    """Provably 0-bank-conflict 64-bank CDNA4 XOR swizzle for 128-byte rows.

    Each `BK = 256` FP4 row is 128 bytes = 8 chunks of 16 bytes.
      - `(row & 1)` selects the lower/upper 128 B half of the 256 B (64-bank) cycle.
      - `(row >> 1) & 7` bijectively permutes the 8 16-byte chunks per half.
      - Every 16-lane `ds_read_b128` phase hits all 64 distinct LDS banks!
    """
    return col16_i32 ^ ((row_i32.shrui(fx.Int32(1))) & fx.Int32(7))


def _xcd_swizzle_grid(f, fx, wg, m_blocks, n_blocks, sk: int):
    """Bijective 8-XCD-aware WG mapping (`split_id` outermost, `m_block` innermost)."""
    i32 = fx.Int32
    mn_blocks = m_blocks * n_blocks
    total_wgs = mn_blocks * i32(sk)
    xcd = wg % i32(_XCDS)
    intra = wg // i32(_XCDS)
    base = total_wgs // i32(_XCDS)
    extra = total_wgs % i32(_XCDS)
    xcd_min = (xcd < extra).select(xcd, extra)
    remap = f.uniform_i32(xcd * base + xcd_min + intra)
    if sk > 1:
        split_id = f.uniform_i32(remap // mn_blocks)
        mn = f.uniform_i32(remap % mn_blocks)
    else:
        split_id = i32(0)
        mn = remap
    m_block = f.uniform_i32(mn % m_blocks)
    n_block = f.uniform_i32(mn // m_blocks)
    return split_id, m_block, n_block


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
    m_rows,
    n_cols,
    split_id,
    p_y,
    col,
    part,
    accs,
):
    """Zero-LDS coalesced BF16 (`sk==1`) or FP32 (`sk>1`) epilogue."""
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob_sentinel = i32(0x7FFFFFFF)

    if const_expr(sk == 1):
        y_base = p_y + i64(row0) * i64(n_cols) * i64(2)
        y_buf = f.make_rsrc(y_base, f.uniform_i32(rem_m * n_cols * i32(2)))
    else:
        split_off = i64(split_id) * i64(m_rows) * i64(n_cols)
        y_base = p_y + (split_off + i64(row0) * i64(n_cols)) * i64(4)
        y_buf = f.make_rsrc(y_base, f.uniform_i32(rem_m * n_cols * i32(4)))

    for mi in range_constexpr(wm):
        r_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col
        r_ok = r_loc < rem_m
        row_off = r_loc * n_cols
        for ni in range_constexpr(wn):
            n_col = col0 + wave_n * i32(wn * 16) + i32(ni * 16) + part * i32(4)
            valid = r_ok & (n_col < n_cols)
            acc_v = accs[mi * wn + ni]
            if const_expr(sk == 1):
                v = Vec(acc_v)
                pk0 = f.pk_bf16(f32(v[0]), f32(v[1]))
                pk1 = f.pk_bf16(f32(v[2]), f32(v[3]))
                v2 = Vec.from_elements([pk0, pk1], i32)
                voff = valid.select((row_off + n_col) * i32(2), oob_sentinel)
                f.buf_store_v2i32(v2, y_buf, voff, i32(0))
            else:
                voff = valid.select((row_off + n_col) * i32(4), oob_sentinel)
                f.buf_store_v4f32(acc_v, y_buf, voff, i32(0))


# ---------------------------------------------------------------------------
# Kernel Family 1: Triple-Buffered Async-G2S Staged Pipeline (STAGES = 3)
# ---------------------------------------------------------------------------


@functools.cache
def _build_staged_mxfp4_gemm(
    c: MxFp4LargeMConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
):
    """Build 3-stage async-G2S `A` + direct `bpreshuffle` `B` MXFP4 GEMM.

    Only ONE `s_barrier` per `BK = 256` K-step, ZERO `ds_write`, ZERO `B` LDS,
    ZERO `vmcnt(0)` in the K-loop, ZERO inline asm!
    """
    assert not c.pingpong
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    k, bm, bn = c.k, c.bm, c.bn
    mw, nw, sk = c.mw, c.nw, c.sk
    wm, wn = c.wm, c.wn
    waves, threads = c.waves, c.threads
    a_shuf = c.a_scale_shuffled
    w_cache = c.weight_cache
    bs_cache = 0 if (wn == 1 or mw > 1) else w_cache

    assert k >= 2 * _BLOCK_K and k % _BLOCK_K == 0
    assert wm % 2 == 0 and wm in (2, 4)
    assert wn in (1, 2, 4)
    total_blocks = k // _BLOCK_K
    assert total_blocks >= 2 * sk

    stages = 3
    row_bytes = 128  # BK=256 FP4 = 128 bytes/row
    a_stage_bytes = bm * row_bytes
    total_lds_bytes = stages * a_stage_bytes
    rows_per_dma = waves * 8
    assert bm % rows_per_dma == 0
    a_dmas = bm // rows_per_dma
    m_sb = wm // 2
    n_sb = 1 if wn <= 2 else (wn // 2)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    race_tag = "_race" if inject_race else ""
    kname = f"glimmer_mxfp4_largem_{c.tag}{race_tag}"

    @f.flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_a",
        "p_as",
        "p_b",
        "p_bs",
        "p_y",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = f.uniform_i32(tid // i32(64))
        wave_m = f.uniform_i32(wave // i32(nw))
        wave_n = f.uniform_i32(wave % i32(nw))
        col = lane % i32(16)
        part = lane // i32(16)

        split_id, m_block, n_block = _xcd_swizzle_grid(
            f, fx, fx.block_idx.x, m_blocks, n_blocks, sk
        )

        row0 = f.uniform_i32(m_block * i32(bm))
        col0 = f.uniform_i32(n_block * i32(bn))
        m_tile = f.uniform_i32(m_block * i32(bm // 16) + wave_m * i32(wm))
        n_tile = f.uniform_i32(n_block * i32(bn // 16) + wave_n * i32(wn))

        a_row_bytes = k // 2
        scale_cols = k // 32
        b_tile_stride = 8 * k

        rem_m = m_rows - row0
        rem_m = (rem_m < i32(bm)).select(rem_m, i32(bm))
        rem_m = f.uniform_i32((rem_m > i32(0)).select(rem_m, i32(0)))
        a_buf = f.make_rsrc(
            p_a + i64(row0) * i64(a_row_bytes),
            f.uniform_i32(rem_m * i32(a_row_bytes)),
        )

        m32_base = f.uniform_i32(m_tile.shrui(i32(1)))
        if const_expr(a_shuf):
            m32_total = (m_rows + i32(31)).shrui(i32(5))
            rem_m32 = m32_total - m32_base
            rem_m32 = (rem_m32 > i32(0)).select(rem_m32, i32(0))
            tile_m32 = f.uniform_i32((rem_m32 < i32(m_sb)).select(rem_m32, i32(m_sb)))
            as_buf = f.make_rsrc(
                p_as + i64(m32_base) * i64(k),
                f.uniform_i32(tile_m32 * i32(k)),
            )
        else:
            wave_row0 = f.uniform_i32(m_tile * i32(16))
            rem_mw = m_rows - wave_row0
            rem_mw = (rem_mw > i32(0)).select(rem_mw, i32(0))
            tile_mw = f.uniform_i32(
                (rem_mw < i32(wm * 16)).select(rem_mw, i32(wm * 16))
            )
            as_buf = f.make_rsrc(
                p_as + i64(wave_row0) * i64(scale_cols),
                f.uniform_i32(tile_mw * i32(scale_cols)),
            )

        rem_n16 = (n_cols.shrui(i32(4))) - n_tile
        rem_n16 = (rem_n16 > i32(0)).select(rem_n16, i32(0))
        tile_n16 = f.uniform_i32((rem_n16 < i32(wn)).select(rem_n16, i32(wn)))
        b_buf = f.make_rsrc(
            p_b + i64(n_tile) * i64(b_tile_stride),
            f.uniform_i32(tile_n16 * i32(b_tile_stride)),
        )

        n32_base = f.uniform_i32(n_tile.shrui(i32(1)))
        n_hi = f.uniform_i32(n_tile & i32(1))
        sb_shift = f.uniform_i32(n_hi * i32(8))
        rem_n32 = (n_cols.shrui(i32(5))) - n32_base
        rem_n32 = (rem_n32 > i32(0)).select(rem_n32, i32(0))
        tile_n32 = f.uniform_i32((rem_n32 < i32(n_sb)).select(rem_n32, i32(n_sb)))
        bs_buf = f.make_rsrc(
            p_bs + i64(n32_base) * i64(k),
            f.uniform_i32(tile_n32 * i32(k)),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))

        # Precompute loop-invariant async G2S DMA offsets for A (0 VALU in K-loop).
        dma_r8 = lane.shrui(i32(3))
        dma_c16 = lane & i32(7)
        wave_lds_off = f.uniform_i32(wave * i32(1024))
        oob_sentinel = i32(0x7FFFFF00)

        a_voffs = []
        for t in range_constexpr(a_dmas):
            r_loc = i32(t * rows_per_dma) + wave * i32(8) + dma_r8
            c_glob = _swizzle_col16(fx, r_loc, dma_c16)
            voff = r_loc * i32(a_row_bytes) + c_glob * i32(16)
            a_voffs.append((r_loc < rem_m).select(voff, oob_sentinel))

        # Precompute loop-invariant LDS read offsets for A (64-bank 0-conflict).
        a_rd_offs = []  # [k_sub][mi]
        for k_sub in range_constexpr(2):
            c16 = i32(k_sub * 4) + part
            sub = []
            for mi in range_constexpr(wm):
                r_loc = wave_m * i32(wm * 16) + i32(mi * 16) + col
                c_swz = _swizzle_col16(fx, r_loc, c16)
                sub.append(r_loc * i32(row_bytes) + c_swz * i32(16))
            a_rd_offs.append(sub)

        # Loop-invariant vector offsets: ALL B loads share ONE VGPR (`lane * 16`),
        # ALL shuffled B_scale / A_scale loads share ONE VGPR (`lane * 4`),
        # with tile/super-row strides folded into wave-uniform SGPR `soffset`!
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)

        if const_expr(a_shuf):
            as_voff = [lane_x4 for _ in range_constexpr(m_sb)]
            sa_bp_k0_m0 = i32(0)
            sa_bp_k1_m0 = i32(0)
            sa_bp_k0_m1 = i32(0)
            sa_bp_k1_m1 = i32(0)
            sa_byte_shift = i32(0)
        else:
            sr = lane.shrui(i32(1))
            sk_half = lane & i32(1)
            as_voff = [
                (i32(s * 32) + sr) * i32(scale_cols) + sk_half * i32(4)
                for s in range_constexpr(m_sb)
            ]
            sa_bp_k0_m0 = (col * i32(2)) << i32(2)
            sa_bp_k1_m0 = (col * i32(2) + i32(1)) << i32(2)
            sa_bp_k0_m1 = ((col + i32(16)) * i32(2)) << i32(2)
            sa_bp_k1_m1 = ((col + i32(16)) * i32(2) + i32(1)) << i32(2)
            sa_byte_shift = part * i32(8)

        lds_dma_base = f.uniform_i32(smem + wave_lds_off)

        def dma_a_stage(stage: int, blk):
            a_soff = f.uniform_i32(blk * i32(128))
            for t in range_constexpr(a_dmas):
                lds_off = f.uniform_i32(
                    lds_dma_base + i32(stage * a_stage_bytes + t * waves * 1024)
                )
                f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[t], a_soff, 0)
            rocdl.asyncmark()

        def load_b0(blk):
            w_soff = f.uniform_i32(blk * i32(2048))
            return [
                f.buf_load_v4i32(
                    b_buf,
                    lane_x16,
                    f.uniform_i32(w_soff + i32(ni * b_tile_stride)),
                    cache_modifier=w_cache,
                )
                for ni in range_constexpr(wn)
            ]

        def load_b1(blk):
            w_soff = f.uniform_i32(blk * i32(2048))
            return [
                f.buf_load_v4i32(
                    b_buf,
                    lane_x16,
                    f.uniform_i32(w_soff + i32(ni * b_tile_stride + 1024)),
                    cache_modifier=w_cache,
                )
                for ni in range_constexpr(wn)
            ]

        def load_sb(blk):
            bs_soff = f.uniform_i32(blk * i32(256))
            return [
                f.buf_load_i32(
                    bs_buf,
                    lane_x4,
                    f.uniform_i32(bs_soff + i32(s * k)),
                    cache_modifier=bs_cache,
                )
                for s in range_constexpr(n_sb)
            ]

        def load_sa(blk):
            if const_expr(a_shuf):
                as_soff = f.uniform_i32(blk * i32(256))
                return [
                    f.buf_load_i32(
                        as_buf,
                        lane_x4,
                        f.uniform_i32(as_soff + i32(s * k)),
                        cache_modifier=0,
                    )
                    for s in range_constexpr(m_sb)
                ]
            as_soff = f.uniform_i32(blk * i32(8))
            return [
                f.buf_load_i32(as_buf, as_voff[s], as_soff, cache_modifier=0)
                for s in range_constexpr(m_sb)
            ]

        def unpack_sa_list(sa_raw):
            if const_expr(a_shuf):
                return sa_raw
            out = []
            for s in range_constexpr(m_sb):
                r = sa_raw[s]
                b0 = (f.bpermute(sa_bp_k0_m0, r).shrui(sa_byte_shift)) & i32(0xFF)
                b1 = (f.bpermute(sa_bp_k0_m1, r).shrui(sa_byte_shift)) & i32(0xFF)
                b2 = (f.bpermute(sa_bp_k1_m0, r).shrui(sa_byte_shift)) & i32(0xFF)
                b3 = (f.bpermute(sa_bp_k1_m1, r).shrui(sa_byte_shift)) & i32(0xFF)
                out.append(b0 | (b1 << i32(8)) | (b2 << i32(16)) | (b3 << i32(24)))
            return out

        def read_a_sub(stage: int, k_sub: int):
            base = smem + i32(stage * a_stage_bytes)
            return [
                f.lds_read_v4i32(base, a_rd_offs[k_sub][mi])
                for mi in range_constexpr(wm)
            ]

        def sync_stage(wait_marks: int):
            rocdl.wait_asyncmark(wait_marks)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

        def step(
            read_stage: int,
            write_stage: int | None,
            wait_marks: int,
            blk_cur,
            has_next_b: bool,
            blk_nxt,
            blk_dma,
            accs,
            b0_cur,
            sb_cur,
            sa_cur,
        ):
            # Single barrier per K-step: ensures read_stage A DMA landed (0 RAW)
            # AND previous step's ds_read of write_stage finished (0 WAR).
            sync_stage(wait_marks)

            # Issue next A DMA 2 blocks ahead (into dead write_stage).
            if const_expr(write_stage is not None):
                dma_a_stage(write_stage, blk_dma)

            # Issue k_sub=0 LDS reads of A and prefetch k_sub=1 B loads.
            a_h0 = read_a_sub(read_stage, 0)
            b1_cur = load_b1(blk_cur)
            sa_eff = unpack_sa_list(sa_cur)
            if const_expr(wn == 1):  # noqa: SIM108
                sb_eff = [sb_cur[0].shrui(sb_shift)]
            else:
                sb_eff = sb_cur

            out_acc = list(accs)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            for ni in range_constexpr(wn):
                sb_v = sb_eff[0 if const_expr(wn <= 2) else (ni // 2)]
                opsel_b = 0 if const_expr(wn == 1) else (ni % 2)
                for mi in range_constexpr(wm):
                    sa_v = sa_eff[mi // 2]
                    opsel_a = mi % 2
                    idx = mi * wn + ni
                    out_acc[idx] = f.mfma_fp4(
                        b0_cur[ni], a_h0[mi], out_acc[idx], opsel_b, sb_v, opsel_a, sa_v
                    )
            fx.rocdl.s_setprio(0)

            # Issue k_sub=1 LDS reads of A and prefetch next block's B0 + scales.
            a_h1 = read_a_sub(read_stage, 1)
            if const_expr(has_next_b):
                b0_nxt = load_b0(blk_nxt)
                sb_nxt = load_sb(blk_nxt)
                sa_nxt = load_sa(blk_nxt)
            else:
                b0_nxt, sb_nxt, sa_nxt = b0_cur, sb_cur, sa_cur

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            for ni in range_constexpr(wn):
                sb_v = sb_eff[0 if const_expr(wn <= 2) else (ni // 2)]
                opsel_b = 2 if const_expr(wn == 1) else (2 + (ni % 2))
                for mi in range_constexpr(wm):
                    sa_v = sa_eff[mi // 2]
                    opsel_a = 2 + (mi % 2)
                    idx = mi * wn + ni
                    out_acc[idx] = f.mfma_fp4(
                        b1_cur[ni], a_h1[mi], out_acc[idx], opsel_b, sb_v, opsel_a, sa_v
                    )
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            return out_acc, b0_nxt, sb_nxt, sa_nxt

        # Deterministic block partition across sk splits (handles uneven K/256 % sk !=
        # 0).
        base_cnt = total_blocks // sk
        rem_blk = total_blocks % sk
        start_blk = f.uniform_i32(
            split_id * i32(base_cnt)
            + (split_id < i32(rem_blk)).select(split_id, i32(rem_blk))
        )
        cnt_blk = f.uniform_i32(
            i32(base_cnt) + (split_id < i32(rem_blk)).select(i32(1), i32(0))
        )

        # Prologue: prefetch 2 full A stages (blk 0 -> s0, blk 1 -> s1) + blk 0
        # B0/scales.
        dma_a_stage(0, start_blk)
        b0_p = load_b0(start_blk)
        sb_p = load_sb(start_blk)
        sa_p = load_sa(start_blk)
        dma_a_stage(1, start_blk + i32(1))
        fx.rocdl.sched_barrier(0)

        init_acc = [
            fx.as_ir_value(Vec.filled(4, 0.0, f32)) for _ in range_constexpr(wm * wn)
        ]
        n_acc = len(init_acc)
        n_b0 = len(b0_p)

        def _pack(s_acc, s_b0, s_sb, s_sa):
            return [fx.as_ir_value(v) for v in (*s_acc, *s_b0, *s_sb, *s_sa)]

        def _unpack(vals):
            off = 0
            s_acc = vals[off : off + n_acc]
            off += n_acc
            s_b0 = vals[off : off + n_b0]
            off += n_b0
            s_sb = [i32(v) for v in vals[off : off + n_sb]]
            off += n_sb
            s_sa = [i32(v) for v in vals[off : off + m_sb]]
            return s_acc, s_b0, s_sb, s_sa

        # 3-step unrolled K-loop (`s = 0, 1, 2`): compile-time stage indices,
        # ZERO `% 3`, ZERO `vmcnt(0)` inside the K-loop!
        main_iters = f.uniform_i32(cnt_blk - i32(2))
        loop3 = f.uniform_i32(main_iters // i32(3))
        rem3 = f.uniform_i32(main_iters % i32(3))

        idx_ty = f.IndexType.get()
        init_vals = _pack(init_acc, b0_p, sb_p, sa_p)
        loop = scf.ForOp(
            arith.ConstantOp(idx_ty, 0).result,
            arith.IndexCastOp(idx_ty, fx.as_ir_value(loop3)).result,
            arith.ConstantOp(idx_ty, 1).result,
            init_vals,
        )
        with f.InsertionPoint(loop.body):
            iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
            blk0 = f.uniform_i32(start_blk + iv * i32(3))
            c_acc, c_b0, c_sb, c_sa = _unpack(list(loop.inner_iter_args))
            c_acc, c_b0, c_sb, c_sa = step(
                0,
                2,
                1,
                blk0,
                True,
                blk0 + i32(1),
                blk0 + i32(2),
                c_acc,
                c_b0,
                c_sb,
                c_sa,
            )
            c_acc, c_b0, c_sb, c_sa = step(
                1,
                0,
                1,
                blk0 + i32(1),
                True,
                blk0 + i32(2),
                blk0 + i32(3),
                c_acc,
                c_b0,
                c_sb,
                c_sa,
            )
            c_acc, c_b0, c_sb, c_sa = step(
                2,
                1,
                1,
                blk0 + i32(2),
                True,
                blk0 + i32(3),
                blk0 + i32(4),
                c_acc,
                c_b0,
                c_sb,
                c_sa,
            )
            scf.YieldOp(_pack(c_acc, c_b0, c_sb, c_sa))

        after = list(loop.results)
        blk_rem = f.uniform_i32(start_blk + loop3 * i32(3))

        def drain_case(r_val: int, state_vals):
            d_acc, d_b0, d_sb, d_sa = _unpack(state_vals)
            if const_expr(r_val == 0):
                d_acc, d_b0, d_sb, d_sa = step(
                    0,
                    None,
                    1,
                    blk_rem,
                    True,
                    blk_rem + i32(1),
                    blk_rem,
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
                d_acc, d_b0, d_sb, d_sa = step(
                    1,
                    None,
                    0,
                    blk_rem + i32(1),
                    False,
                    blk_rem,
                    blk_rem,
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
            elif const_expr(r_val == 1):
                d_acc, d_b0, d_sb, d_sa = step(
                    0,
                    2,
                    1,
                    blk_rem,
                    True,
                    blk_rem + i32(1),
                    blk_rem + i32(2),
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
                d_acc, d_b0, d_sb, d_sa = step(
                    1,
                    None,
                    1,
                    blk_rem + i32(1),
                    True,
                    blk_rem + i32(2),
                    blk_rem,
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
                d_acc, d_b0, d_sb, d_sa = step(
                    2,
                    None,
                    0,
                    blk_rem + i32(2),
                    False,
                    blk_rem,
                    blk_rem,
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
            else:
                d_acc, d_b0, d_sb, d_sa = step(
                    0,
                    2,
                    1,
                    blk_rem,
                    True,
                    blk_rem + i32(1),
                    blk_rem + i32(2),
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
                d_acc, d_b0, d_sb, d_sa = step(
                    1,
                    0,
                    1,
                    blk_rem + i32(1),
                    True,
                    blk_rem + i32(2),
                    blk_rem + i32(3),
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
                d_acc, d_b0, d_sb, d_sa = step(
                    2,
                    None,
                    1,
                    blk_rem + i32(2),
                    True,
                    blk_rem + i32(3),
                    blk_rem,
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
                d_acc, d_b0, d_sb, d_sa = step(
                    0,
                    None,
                    0,
                    blk_rem + i32(3),
                    False,
                    blk_rem,
                    blk_rem,
                    d_acc,
                    d_b0,
                    d_sb,
                    d_sa,
                )
            return d_acc

        # Compile-time fold exact remainder whenever `total_blocks % sk == 0`.
        if const_expr(rem_blk == 0):
            fin_accs = drain_case((base_cnt - 2) % 3, after)
        else:
            acc_types = [T.vec(4, T.f32)] * n_acc
            if0 = scf.IfOp(fx.as_ir_value(rem3 == i32(0)), acc_types, has_else=True)
            with f.InsertionPoint(if0.then_block):
                scf.YieldOp([fx.as_ir_value(v) for v in drain_case(0, after)])
            with f.InsertionPoint(if0.else_block):
                if1 = scf.IfOp(fx.as_ir_value(rem3 == i32(1)), acc_types, has_else=True)
                with f.InsertionPoint(if1.then_block):
                    scf.YieldOp([fx.as_ir_value(v) for v in drain_case(1, after)])
                with f.InsertionPoint(if1.else_block):
                    scf.YieldOp([fx.as_ir_value(v) for v in drain_case(2, after)])
                scf.YieldOp(list(if1.results))
            fin_accs = list(if0.results)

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
            m_rows=m_rows,
            n_cols=n_cols,
            split_id=split_id,
            p_y=p_y,
            col=col,
            part=part,
            accs=fin_accs,
        )

    @f.flyc.jit
    def launch(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_a=p_a,
            p_as=p_as,
            p_b=p_b,
            p_bs=p_bs,
            p_y=p_y,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Kernel Family 2: True CDNA4 8-Wave Disjoint-Half Ping-Pong (BM=128, BN=128/256)
# ---------------------------------------------------------------------------


@functools.cache
def _build_pingpong8_mxfp4_gemm(
    c: MxFp4LargeMConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
):
    """Build true CDNA4 8-wave disjoint-half ping-pong MXFP4 GEMM (`128x128` /
    `128x256`).

    - Wavegroup 0 (`wave_m==0`, waves 0..3) owns `A_lo[0..1]` (rows 0..63, 16 KB).
    - Wavegroup 1 (`wave_m==1`, waves 4..7) owns `A_hi[0..1]` (rows 64..127, 16 KB).
    - Total LDS = 32 KB (zero cross-wavegroup LDS aliasing, 0 bank conflicts!).
    - Staggered by 1 barrier so `s_setprio(1)` 16/32-MFMA bursts overlap 100%
      with peer VMEM / async-G2S DMA / `ds_read_b128`.
    - 100% pure MLIR/ROCDL (ZERO inline asm, ZERO `ds_write`, ZERO K-loop `vmcnt(0)`).
    """
    assert c.pingpong and c.bm == 128 and c.mw == 2 and c.nw == 4 and c.bn in (128, 256)
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    k, bm, bn = c.k, c.bm, c.bn
    sk, wm, wn = c.sk, c.wm, c.wn
    waves, threads = 8, 512  # noqa: F841
    a_shuf = c.a_scale_shuffled
    w_cache = c.weight_cache
    bs_cache = 0  # mw == 2 shares B_scale in L1

    assert k >= 2 * _BLOCK_K and k % _BLOCK_K == 0
    total_blocks = k // _BLOCK_K
    assert total_blocks >= 2 * sk

    row_bytes = 128
    half_m = 64
    half_bytes = half_m * row_bytes  # 8,192 B = 2 async G2S DMAs across 4 waves
    wg_lds_stride = 2 * half_bytes  # 16,384 B per wavegroup (2 stages)
    total_lds_bytes = 2 * wg_lds_stride  # 32,768 B total
    m_sb = 2  # wm == 4 -> 2 super-rows of 32
    n_sb = wn // 2  # wn in {2, 4} -> 1 or 2 super-rows of 32

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, total_lds_bytes, 16]

    race_tag = "_race" if inject_race else ""
    kname = f"glimmer_mxfp4_largem_{c.tag}{race_tag}"

    @f.flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_a",
        "p_as",
        "p_b",
        "p_bs",
        "p_y",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = f.uniform_i32(tid // i32(64))
        wave_m = f.uniform_i32(wave // i32(4))  # 0 or 1
        wave_n = f.uniform_i32(wave % i32(4))  # 0..3
        col = lane % i32(16)
        part = lane // i32(16)

        split_id, m_block, n_block = _xcd_swizzle_grid(
            f, fx, fx.block_idx.x, m_blocks, n_blocks, sk
        )

        row0 = f.uniform_i32(m_block * i32(bm))
        col0 = f.uniform_i32(n_block * i32(bn))
        m_tile = f.uniform_i32(m_block * i32(8) + wave_m * i32(4))
        n_tile = f.uniform_i32(n_block * i32(bn // 16) + wave_n * i32(wn))

        a_row_bytes = k // 2
        scale_cols = k // 32
        b_tile_stride = 8 * k

        rem_m = m_rows - row0
        rem_m = (rem_m < i32(bm)).select(rem_m, i32(bm))
        rem_m = f.uniform_i32((rem_m > i32(0)).select(rem_m, i32(0)))
        a_buf = f.make_rsrc(
            p_a + i64(row0) * i64(a_row_bytes),
            f.uniform_i32(rem_m * i32(a_row_bytes)),
        )

        m32_base = f.uniform_i32(m_tile.shrui(i32(1)))
        if const_expr(a_shuf):
            m32_total = (m_rows + i32(31)).shrui(i32(5))
            rem_m32 = m32_total - m32_base
            rem_m32 = (rem_m32 > i32(0)).select(rem_m32, i32(0))
            tile_m32 = f.uniform_i32((rem_m32 < i32(m_sb)).select(rem_m32, i32(m_sb)))
            as_buf = f.make_rsrc(
                p_as + i64(m32_base) * i64(k),
                f.uniform_i32(tile_m32 * i32(k)),
            )
        else:
            wave_row0 = f.uniform_i32(m_tile * i32(16))
            rem_mw = m_rows - wave_row0
            rem_mw = (rem_mw > i32(0)).select(rem_mw, i32(0))
            tile_mw = f.uniform_i32((rem_mw < i32(64)).select(rem_mw, i32(64)))
            as_buf = f.make_rsrc(
                p_as + i64(wave_row0) * i64(scale_cols),
                f.uniform_i32(tile_mw * i32(scale_cols)),
            )

        rem_n16 = (n_cols.shrui(i32(4))) - n_tile
        rem_n16 = (rem_n16 > i32(0)).select(rem_n16, i32(0))
        tile_n16 = f.uniform_i32((rem_n16 < i32(wn)).select(rem_n16, i32(wn)))
        b_buf = f.make_rsrc(
            p_b + i64(n_tile) * i64(b_tile_stride),
            f.uniform_i32(tile_n16 * i32(b_tile_stride)),
        )

        n32_base = f.uniform_i32(n_tile.shrui(i32(1)))
        rem_n32 = (n_cols.shrui(i32(5))) - n32_base
        rem_n32 = (rem_n32 > i32(0)).select(rem_n32, i32(0))
        tile_n32 = f.uniform_i32((rem_n32 < i32(n_sb)).select(rem_n32, i32(n_sb)))
        bs_buf = f.make_rsrc(
            p_bs + i64(n32_base) * i64(k),
            f.uniform_i32(tile_n32 * i32(k)),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        # Disjoint 16 KB LDS region owned exclusively by this wavegroup (wave_m).
        lds_my_half = f.uniform_i32(smem + wave_m * i32(wg_lds_stride))
        wn_lds_off = f.uniform_i32(wave_n * i32(1024))

        dma_r8 = lane.shrui(i32(3))
        dma_c16 = lane & i32(7)
        oob_sentinel = i32(0x7FFFFF00)

        a_voffs = []
        for t in range_constexpr(2):
            r_in_half = i32(t * 32) + wave_n * i32(8) + dma_r8
            r_glob = wave_m * i32(half_m) + r_in_half
            c_glob = _swizzle_col16(fx, r_in_half, dma_c16)
            voff = r_glob * i32(a_row_bytes) + c_glob * i32(16)
            a_voffs.append((r_glob < rem_m).select(voff, oob_sentinel))

        a_rd_offs = []  # [k_sub][mi]
        for k_sub in range_constexpr(2):
            c16 = i32(k_sub * 4) + part
            sub = []
            for mi in range_constexpr(4):
                r_in_half = i32(mi * 16) + col
                c_swz = _swizzle_col16(fx, r_in_half, c16)
                sub.append(r_in_half * i32(row_bytes) + c_swz * i32(16))
            a_rd_offs.append(sub)

        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)

        if const_expr(a_shuf):
            as_voff = [lane_x4 for _ in range_constexpr(m_sb)]
            sa_bp_k0_m0 = i32(0)
            sa_bp_k1_m0 = i32(0)
            sa_bp_k0_m1 = i32(0)
            sa_bp_k1_m1 = i32(0)
            sa_byte_shift = i32(0)
        else:
            sr = lane.shrui(i32(1))
            sk_half = lane & i32(1)
            as_voff = [
                (i32(s * 32) + sr) * i32(scale_cols) + sk_half * i32(4)
                for s in range_constexpr(m_sb)
            ]
            sa_bp_k0_m0 = (col * i32(2)) << i32(2)
            sa_bp_k1_m0 = (col * i32(2) + i32(1)) << i32(2)
            sa_bp_k0_m1 = ((col + i32(16)) * i32(2)) << i32(2)
            sa_bp_k1_m1 = ((col + i32(16)) * i32(2) + i32(1)) << i32(2)
            sa_byte_shift = part * i32(8)

        lds_dma_half_base = f.uniform_i32(lds_my_half + wn_lds_off)

        def dma_a_half(stage: int, blk):
            a_soff = f.uniform_i32(blk * i32(128))
            for t in range_constexpr(2):
                lds_off = f.uniform_i32(
                    lds_dma_half_base + i32(stage * half_bytes + t * 4096)
                )
                f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[t], a_soff, 0)
            rocdl.asyncmark()

        def load_b0(blk):
            w_soff = f.uniform_i32(blk * i32(2048))
            return [
                f.buf_load_v4i32(
                    b_buf,
                    lane_x16,
                    f.uniform_i32(w_soff + i32(ni * b_tile_stride)),
                    cache_modifier=w_cache,
                )
                for ni in range_constexpr(wn)
            ]

        def load_b1(blk):
            w_soff = f.uniform_i32(blk * i32(2048))
            return [
                f.buf_load_v4i32(
                    b_buf,
                    lane_x16,
                    f.uniform_i32(w_soff + i32(ni * b_tile_stride + 1024)),
                    cache_modifier=w_cache,
                )
                for ni in range_constexpr(wn)
            ]

        def load_sb(blk):
            bs_soff = f.uniform_i32(blk * i32(256))
            return [
                f.buf_load_i32(
                    bs_buf,
                    lane_x4,
                    f.uniform_i32(bs_soff + i32(s * k)),
                    cache_modifier=bs_cache,
                )
                for s in range_constexpr(n_sb)
            ]

        def load_sa(blk):
            if const_expr(a_shuf):
                as_soff = f.uniform_i32(blk * i32(256))
                return [
                    f.buf_load_i32(
                        as_buf,
                        lane_x4,
                        f.uniform_i32(as_soff + i32(s * k)),
                        cache_modifier=0,
                    )
                    for s in range_constexpr(m_sb)
                ]
            as_soff = f.uniform_i32(blk * i32(8))
            return [
                f.buf_load_i32(as_buf, as_voff[s], as_soff, cache_modifier=0)
                for s in range_constexpr(m_sb)
            ]

        def unpack_sa_list(sa_raw):
            if const_expr(a_shuf):
                return sa_raw
            out = []
            for s in range_constexpr(m_sb):
                r = sa_raw[s]
                b0 = (f.bpermute(sa_bp_k0_m0, r).shrui(sa_byte_shift)) & i32(0xFF)
                b1 = (f.bpermute(sa_bp_k0_m1, r).shrui(sa_byte_shift)) & i32(0xFF)
                b2 = (f.bpermute(sa_bp_k1_m0, r).shrui(sa_byte_shift)) & i32(0xFF)
                b3 = (f.bpermute(sa_bp_k1_m1, r).shrui(sa_byte_shift)) & i32(0xFF)
                out.append(b0 | (b1 << i32(8)) | (b2 << i32(16)) | (b3 << i32(24)))
            return out

        def read_a_sub(stage: int, k_sub: int):
            base = lds_my_half + i32(stage * half_bytes)
            return [
                f.lds_read_v4i32(base, a_rd_offs[k_sub][mi])
                for mi in range_constexpr(4)
            ]

        def pp_step(
            cur: int,
            blk_cur,
            has_next_b: bool,
            blk_nxt,
            has_dma_a2: bool,
            blk_a2,
            wait_marks_end: int | None,
            accs,
            b0_cur,
            sb_cur,
            sa_cur,
        ):
            # Phase A (MEM + DS, prio=0; peer wavegroup is in Phase B MFMA burst!)
            b1_cur = load_b1(blk_cur)
            a_h0 = read_a_sub(cur, 0)
            a_h1 = read_a_sub(cur, 1)
            sa_eff = unpack_sa_list(sa_cur)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()  # Bar A: A_my[cur] is now DEAD across my 4 waves!

            # Phase B (MFMA burst, prio=1; peer wavegroup is in Phase A MEM+DS!)
            if const_expr(has_dma_a2):
                dma_a_half(cur, blk_a2)  # Reuses dead A_my[cur] (0 WAR race!)

            out_acc = list(accs)
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            for ni in range_constexpr(wn):
                sb_v = sb_cur[0 if const_expr(wn == 2) else (ni // 2)]
                opsel_b = ni % 2
                for mi in range_constexpr(4):
                    sa_v = sa_eff[mi // 2]
                    opsel_a = mi % 2
                    idx = mi * wn + ni
                    out_acc[idx] = f.mfma_fp4(
                        b0_cur[ni], a_h0[mi], out_acc[idx], opsel_b, sb_v, opsel_a, sa_v
                    )
            fx.rocdl.s_setprio(0)

            # b0_cur is now DEAD -> b0_nxt reuses its VGPRs while hiding behind k_sub=1!
            if const_expr(has_next_b):
                b0_nxt = load_b0(blk_nxt)
                sb_nxt = load_sb(blk_nxt)
                sa_nxt = load_sa(blk_nxt)
            else:
                b0_nxt, sb_nxt, sa_nxt = b0_cur, sb_cur, sa_cur

            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            for ni in range_constexpr(wn):
                sb_v = sb_cur[0 if const_expr(wn == 2) else (ni // 2)]
                opsel_b = 2 + (ni % 2)
                for mi in range_constexpr(4):
                    sa_v = sa_eff[mi // 2]
                    opsel_a = 2 + (mi % 2)
                    idx = mi * wn + ni
                    out_acc[idx] = f.mfma_fp4(
                        b1_cur[ni], a_h1[mi], out_acc[idx], opsel_b, sb_v, opsel_a, sa_v
                    )
            fx.rocdl.s_setprio(0)

            if const_expr(wait_marks_end is not None):
                rocdl.wait_asyncmark(wait_marks_end)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()  # Bar B: A_my[nxt] is now READY across my 4 waves!
            return out_acc, b0_nxt, sb_nxt, sa_nxt

        base_cnt = total_blocks // sk
        rem_blk = total_blocks % sk
        start_blk = f.uniform_i32(
            split_id * i32(base_cnt)
            + (split_id < i32(rem_blk)).select(split_id, i32(rem_blk))
        )
        cnt_blk = f.uniform_i32(
            i32(base_cnt) + (split_id < i32(rem_blk)).select(i32(1), i32(0))
        )

        # Prologue: prefetch stage 0 & stage 1 into my disjoint LDS half, sync P0,
        # stagger WG1.
        dma_a_half(0, start_blk)
        b0_p = load_b0(start_blk)
        sb_p = load_sb(start_blk)
        sa_p = load_sa(start_blk)
        dma_a_half(1, start_blk + i32(1))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()  # Bar P0: stage 0 ready for both wavegroups!
            if wave_m == i32(1):
                fx.rocdl.s_barrier()  # Stagger WG1 by 1 barrier for true ping-pong!

        init_acc = [
            fx.as_ir_value(Vec.filled(4, 0.0, f32)) for _ in range_constexpr(wm * wn)
        ]
        n_acc = len(init_acc)
        n_b0 = len(b0_p)

        def _pack(s_acc, s_b0, s_sb, s_sa):
            return [fx.as_ir_value(v) for v in (*s_acc, *s_b0, *s_sb, *s_sa)]

        def _unpack(vals):
            off = 0
            s_acc = vals[off : off + n_acc]
            off += n_acc
            s_b0 = vals[off : off + n_b0]
            off += n_b0
            s_sb = [i32(v) for v in vals[off : off + n_sb]]
            off += n_sb
            s_sa = [i32(v) for v in vals[off : off + m_sb]]
            return s_acc, s_b0, s_sb, s_sa

        # 2-step unrolled hot loop (`cur=0` -> `cur=1`), ZERO `vmcnt(0)` in K-loop!
        main_iters = f.uniform_i32(cnt_blk - i32(2))
        pairs = f.uniform_i32(main_iters.shrui(i32(1)))
        has_odd = (main_iters & i32(1)) != i32(0)

        idx_ty = f.IndexType.get()
        init_vals = _pack(init_acc, b0_p, sb_p, sa_p)
        loop = scf.ForOp(
            arith.ConstantOp(idx_ty, 0).result,
            arith.IndexCastOp(idx_ty, fx.as_ir_value(pairs)).result,
            arith.ConstantOp(idx_ty, 1).result,
            init_vals,
        )
        with f.InsertionPoint(loop.body):
            iv = i32(arith.IndexCastOp(T.i32, loop.induction_variable).result)
            blk0 = f.uniform_i32(start_blk + (iv << i32(1)))
            c_acc, c_b0, c_sb, c_sa = _unpack(list(loop.inner_iter_args))
            c_acc, c_b0, c_sb, c_sa = pp_step(
                0,
                blk0,
                True,
                blk0 + i32(1),
                True,
                blk0 + i32(2),
                1,
                c_acc,
                c_b0,
                c_sb,
                c_sa,
            )
            c_acc, c_b0, c_sb, c_sa = pp_step(
                1,
                blk0 + i32(1),
                True,
                blk0 + i32(2),
                True,
                blk0 + i32(3),
                1,
                c_acc,
                c_b0,
                c_sb,
                c_sa,
            )
            scf.YieldOp(_pack(c_acc, c_b0, c_sb, c_sa))

        after = list(loop.results)
        blk_rem = f.uniform_i32(start_blk + (pairs << i32(1)))

        def drain_even(state_vals):
            d_acc, d_b0, d_sb, d_sa = _unpack(state_vals)
            d_acc, d_b0, d_sb, d_sa = pp_step(
                0,
                blk_rem,
                True,
                blk_rem + i32(1),
                False,
                blk_rem,
                0,
                d_acc,
                d_b0,
                d_sb,
                d_sa,
            )
            d_acc, d_b0, d_sb, d_sa = pp_step(
                1,
                blk_rem + i32(1),
                False,
                blk_rem,
                False,
                blk_rem,
                None,
                d_acc,
                d_b0,
                d_sb,
                d_sa,
            )
            return d_acc

        def drain_odd(state_vals):
            d_acc, d_b0, d_sb, d_sa = _unpack(state_vals)
            d_acc, d_b0, d_sb, d_sa = pp_step(
                0,
                blk_rem,
                True,
                blk_rem + i32(1),
                True,
                blk_rem + i32(2),
                1,
                d_acc,
                d_b0,
                d_sb,
                d_sa,
            )
            d_acc, d_b0, d_sb, d_sa = pp_step(
                1,
                blk_rem + i32(1),
                True,
                blk_rem + i32(2),
                False,
                blk_rem,
                0,
                d_acc,
                d_b0,
                d_sb,
                d_sa,
            )
            d_acc, d_b0, d_sb, d_sa = pp_step(
                0,
                blk_rem + i32(2),
                False,
                blk_rem,
                False,
                blk_rem,
                None,
                d_acc,
                d_b0,
                d_sb,
                d_sa,
            )
            return d_acc

        if const_expr(rem_blk == 0):
            if const_expr(((base_cnt - 2) & 1) == 0):
                fin_accs = drain_even(after)
            else:
                fin_accs = drain_odd(after)
        else:
            acc_types = [T.vec(4, T.f32)] * n_acc
            if_odd = scf.IfOp(fx.as_ir_value(has_odd), acc_types, has_else=True)
            with f.InsertionPoint(if_odd.then_block):
                scf.YieldOp([fx.as_ir_value(v) for v in drain_odd(after)])
            with f.InsertionPoint(if_odd.else_block):
                scf.YieldOp([fx.as_ir_value(v) for v in drain_even(after)])
            fin_accs = list(if_odd.results)

        # Balance prologue stagger (`if wave_m == 1: s_barrier()`) so all 8 waves
        # hit the exact same barrier count (`2 * cnt_blk + 2`).
        if const_expr(not inject_race):  # noqa: SIM102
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
            m_rows=m_rows,
            n_cols=n_cols,
            split_id=split_id,
            p_y=p_y,
            col=col,
            part=part,
            accs=fin_accs,
        )

    @f.flyc.jit
    def launch(
        p_a: fx.Int64,
        p_as: fx.Int64,
        p_b: fx.Int64,
        p_bs: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_a=p_a,
            p_as=p_as,
            p_b=p_b,
            p_bs=p_bs,
            p_y=p_y,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Kernel Family 3: Native FlyDSL 0-LDS Split-K FP32 -> BF16 Reduce (64-bit safe)
# ---------------------------------------------------------------------------


@functools.cache
def build_mxfp4_largem_reduce(sk: int, *, preload: bool = False):
    """0-LDS, 0-barrier deterministic split-K FP32->BF16 reduce (64-bit safe)."""
    assert sk >= 2
    f = _fly()
    fx, Vec = f.fx, f.Vec
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    name = f"glimmer_mxfp4_largem_reduce_sk{sk}"

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first("p_tmp", "p_y", "total_elems", force=preload)
    def kernel(
        p_tmp: fx.Int64,
        p_y: fx.Int64,
        total_elems: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        gid = i64(fx.block_idx.x) * i64(threads) + i64(fx.thread_idx.x)
        elem0 = gid * i64(4)

        if elem0 + i64(4) <= total_elems:
            a0, a1, a2, a3 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
            for s in range_constexpr(sk):
                addr = p_tmp + (i64(s) * total_elems + elem0) * i64(4)
                v = Vec(f.gload_v4f32(addr))
                v0, v1, v2, v3 = f32(v[0]), f32(v[1]), f32(v[2]), f32(v[3])
                if const_expr(s == 0):
                    a0, a1, a2, a3 = v0, v1, v2, v3
                else:
                    a0, a1, a2, a3 = a0 + v0, a1 + v1, a2 + v2, a3 + v3
            w0 = f.pk_bf16(a0, a1)
            w1 = f.pk_bf16(a2, a3)
            v2 = Vec.from_elements([w0, w1], i32)
            f.gstore_v2i32(v2, p_y + elem0 * i64(2))
        elif elem0 + i64(2) <= total_elems:
            a0, a1 = f32(0.0), f32(0.0)
            for s in range_constexpr(sk):
                addr = p_tmp + (i64(s) * total_elems + elem0) * i64(4)
                v = Vec(f.gload_v2f32(addr))
                v0, v1 = f32(v[0]), f32(v[1])
                if const_expr(s == 0):
                    a0, a1 = v0, v1
                else:
                    a0, a1 = a0 + v0, a1 + v1
            f.gstore_i32(f.pk_bf16(a0, a1), p_y + elem0 * i64(2))

    @f.flyc.jit
    def launch(
        p_tmp: fx.Int64,
        p_y: fx.Int64,
        total_elems: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_tmp=p_tmp,
            p_y=p_y,
            total_elems=total_elems,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def build_mxfp4_largem_kernel(
    c: MxFp4LargeMConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
):
    """Build or retrieve cached native FlyDSL MXFP4 Large-M kernel."""
    if c.pingpong:
        return _build_pingpong8_mxfp4_gemm(c, preload=preload, inject_race=inject_race)
    return _build_staged_mxfp4_gemm(c, preload=preload, inject_race=inject_race)


def _run(launch, *args, device: torch.device | None = None) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    stream = (
        torch.cuda.current_stream(device)
        if device is not None
        else torch.cuda.current_stream()
    )
    _run_compiled(launch, *args, stream)


def mxfp4_gemm_largem_flydsl(
    x_q: torch.Tensor,
    weight: torch.Tensor,
    x_scales: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    a_scale_shuffled: bool = True,
    config: MxFp4LargeMConfig | None = None,
    inject_race: bool = False,
) -> torch.Tensor:
    """Execute native FlyDSL gfx950 Mid/Large-M MXFP4 GEMM
    with zero weight repacking.
    """
    a_u8 = x_q.view(torch.uint8)
    b_u8 = weight.view(torch.uint8)
    as_u8 = x_scales.view(torch.uint8)
    bs_u8 = weight_scale.view(torch.uint8)

    m, k_bytes = a_u8.shape
    n, wk_bytes = b_u8.shape
    assert wk_bytes == k_bytes, f"K mismatch: A has {k_bytes}B, B has {wk_bytes}B"
    k = k_bytes * 2
    scale_cols = k // 32

    y = a_u8.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0 or n == 0:
        return y
    assert n % 32 == 0 and k >= 2 * _BLOCK_K and k % _BLOCK_K == 0

    if not a_u8.is_contiguous() or a_u8.data_ptr() % 16 != 0:
        a_u8 = a_u8.contiguous()
        if a_u8.data_ptr() % 16 != 0:
            a_u8 = a_u8.clone()
    if a_scale_shuffled:
        if not as_u8.is_contiguous():
            as_u8 = as_u8.contiguous()
    else:
        if (
            as_u8.shape[0] != m
            or as_u8.shape[1] != scale_cols
            or not as_u8.is_contiguous()
        ):
            as_u8 = as_u8[:m, :scale_cols].contiguous()

    c = config or pick_mxfp4_largem_config(m, n, k, a_scale_shuffled=a_scale_shuffled)
    assert c.k == k and c.a_scale_shuffled == a_scale_shuffled

    m_blocks = -(-m // c.bm)
    n_blocks = -(-n // c.bn)
    grid = m_blocks * n_blocks * c.sk

    preload = preload_enabled()
    if c.sk == 1:
        _run(
            build_mxfp4_largem_kernel(c, preload=preload, inject_race=inject_race),
            a_u8.data_ptr(),
            as_u8.data_ptr(),
            b_u8.data_ptr(),
            bs_u8.data_ptr(),
            y.data_ptr(),
            m,
            n,
            m_blocks,
            n_blocks,
            grid,
            device=a_u8.device,
        )
        return y

    total_elems = m * n
    tmp = _get_splitk_workspace(a_u8.device, c.sk * total_elems)
    _run(
        build_mxfp4_largem_kernel(c, preload=preload, inject_race=inject_race),
        a_u8.data_ptr(),
        as_u8.data_ptr(),
        b_u8.data_ptr(),
        bs_u8.data_ptr(),
        tmp.data_ptr(),
        m,
        n,
        m_blocks,
        n_blocks,
        grid,
        device=a_u8.device,
    )
    red_grid = -(-total_elems // (256 * 4))
    _run(
        build_mxfp4_largem_reduce(c.sk, preload=preload),
        tmp.data_ptr(),
        y.data_ptr(),
        total_elems,
        red_grid,
        device=a_u8.device,
    )
    return y


def warm_up_all_glimmer_largem_shapes(
    device: torch.device | str = "cuda",
    *,
    shapes: tuple[tuple[int, int], ...] = GLIMMER_MXFP4_LARGEM_SHAPES,
    rows: tuple[int, ...] = (64, 128, 192, 256, 320, 384, 512, 1024, 2048),
    shuffle_modes: tuple[bool, ...] = (True,),
    spec_str: str | None = None,
) -> int:
    """Precompile every distinct active Mid/Large-M MXFP4
    kernel & reduce (0 late JIT).
    """
    configs: dict[MxFp4LargeMConfig, int] = {}
    spec = _active_spec_str() if spec_str is None else spec_str
    _, _, exact_mnk, range_mnk, _ = _parse_spec(spec)
    extra_rows = set(rows)
    for m_v, _, _ in exact_mnk:
        extra_rows.add(m_v)
    for mlo, mhi, _, _, _ in range_mnk:
        extra_rows.add(mlo)
        extra_rows.add(mhi)

    for n, k in shapes:
        if n % 32 != 0 or k < 2 * _BLOCK_K or k % _BLOCK_K != 0:
            continue
        for sh in shuffle_modes:
            for m in sorted(extra_rows):
                c = resolve_largem_policy(m, n, k, a_scale_shuffled=sh, spec_str=spec)
                if c is not None and c not in configs:
                    configs[c] = m

    for c, m in sorted(
        configs.items(),
        key=lambda kv: (
            kv[0].k,
            kv[0].bm,
            kv[0].bn,
            kv[0].mw,
            kv[0].nw,
            kv[0].sk,
            kv[0].pingpong,
            kv[0].a_scale_shuffled,
            kv[0].weight_cache,
        ),
    ):
        m_dummy = min(m, c.bm)
        n_dummy = max(32, c.bn)
        a_q = torch.zeros((m_dummy, c.k // 2), dtype=torch.uint8, device=device)
        b_q = torch.zeros((n_dummy, c.k // 2), dtype=torch.uint8, device=device)
        a_s_rows = ((m_dummy + 255) // 256) * 256 if c.a_scale_shuffled else m_dummy
        a_s = torch.zeros((a_s_rows, c.k // 32), dtype=torch.uint8, device=device)
        b_s = torch.zeros((n_dummy, c.k // 32), dtype=torch.uint8, device=device)
        mxfp4_gemm_largem_flydsl(
            a_q,
            b_q,
            a_s,
            b_s,
            a_scale_shuffled=c.a_scale_shuffled,
            config=c,
        )
    return len(configs)


def warm_up_mxfp4_largem(model: torch.nn.Module) -> int:
    """Walk loaded model modules and precompile every active
    MXFP4 Mid/Large-M linear.
    """
    from vllm.model_executor.kernels.linear.mxfp4.aiter import (
        AiterMxfp4LinearKernel,
    )

    shapes: set[tuple[int, int]] = set()
    device: torch.device | None = None

    for mod in model.modules():
        qm = getattr(mod, "quant_method", None)
        kernel = getattr(qm, "kernel", None)
        if not isinstance(kernel, AiterMxfp4LinearKernel):
            continue
        if not getattr(kernel, "use_asm_gemm", False):
            continue
        w = getattr(mod, "weight", None)
        if w is None or not w.is_cuda or w.ndim != 2:
            continue
        n, k_bytes = w.shape
        k = k_bytes * 2
        if n % 32 != 0 or k < 2 * _BLOCK_K or k % _BLOCK_K != 0:
            continue
        shapes.add((n, k))
        device = w.device

    if not shapes or device is None:
        return 0
    return warm_up_all_glimmer_largem_shapes(
        device,
        shapes=tuple(sorted(shapes)),
        shuffle_modes=(True,),
    )
