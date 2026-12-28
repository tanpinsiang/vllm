# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native INT4-weight GEMMs for RDNA 3 and RDNA 3.5 (fractional_q4, W4A8).

The checkpoint stores uint4 codes with an F16 scale and an F16 fractional
offset per 256 input columns. Activations are symmetric per-token INT8. For
each output the kernels compute

    y[m, n] = xs[m] * sum_g ws[n, g] * (D[m, n, g] + off[n, g] * sx[m, g])

where D is the exact INT32 dot product of one 256-column group. Only the sum
over groups runs in FP32.

`pack` re-tiles the same values once at load:
  codes  [N / 32, K / 32, 32 outputs, 16 bytes]; in each 32-bit word the low
         nibbles hold K = 0..3 and the high nibbles K = 4..7
  scales [N / 32, G, 32 outputs], and the same for the offsets
A wave32 lane owns one output column, so each 512-byte load per wave is
contiguous and the dot products need no reduction across lanes.
"""

from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

from vllm import envs
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    model_parallel_is_initialized,
)
from vllm.models.muse_glimmer.amd.int4 import Int4Kernels
from vllm.platforms.rocm import on_gfx1100, on_gfx1151

GROUP = 256
_PREFILL_MIN_ROWS = 512
_TUNED_PREFILL = {
    (8704, 6656): ((3, 8, 2), (2, 4, 2), (2, 8, 2), (3, 4, 2)),
    (6656, 4096): ((3, 8, 2), (3, 8, 2), (3, 8, 2), (3, 4, 2)),
    (39936, 6656): ((4, 8, 2), (4, 8, 2), (4, 4, 2), (3, 8, 3)),
    (6656, 19968): ((2, 4, 2), (3, 8, 2), (2, 4, 2), (4, 4, 2)),
}

# Entries are (row tiles, column waves, K stage). K splits stay fixed.
_STRIX_TARGET_32 = {
    (8704, 6656): (2, 1, 64),
    (6656, 4096): (2, 2, 32),
    (6656, 19968): (2, 1, 32),
}
_STRIX_TARGET_64 = {
    (39936, 6656): (4, 8, 64),
    (202048, 6656): (4, 2, 32),
}
_STRIX_DRAFT_32 = {
    (6144, 6656): (2, 2, 32),
    (6656, 4096): (2, 1, 64),
    (39936, 6656): (2, 8, 64),
    (6656, 19968): (2, 2, 32),
    (6656, 33280): (2, 2, 32),
}
_STRIX_DRAFT_64 = {
    (39936, 6656): (4, 8, 32),
}
_STRIX_DRAFT_PREFILL = {
    (6144, 6656): ((2, 1, 32), (2, 2, 32)),
    (6656, 4096): ((2, 2, 32), (2, 2, 32)),
    (6656, 19968): ((2, 2, 32), None),
    (6656, 33280): ((2, 2, 32), None),
}
# IU4 uses (row tiles, column waves, prefetch lead), by 512/1024 bucket.
_STRIX_TARGET_PREFILL_WAVES = {
    (8704, 6656): (8, 8),
    (6656, 4096): (4, 8),
    (39936, 6656): (4, 4),
    (6656, 19968): (4, 8),
    (202048, 6656): (4, 4),
}


@cache
def _has_flydsl() -> bool:
    try:
        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False


def supports(op, n, k):
    return _has_flydsl() and n % 32 == 0 and k % GROUP == 0


def pack(op, qw, ws, off):
    """Re-tile codes, scales and offsets. The values do not change."""
    n, half = qw.shape
    if op == "w4a16":
        # Bit 3 becomes the sign of code - 7.5 and bits 0-2 its magnitude.
        low, high = qw & 8, qw & 128
        qw = qw ^ torch.where(low != 0, 8, 15).to(torch.uint8)
        qw = qw ^ torch.where(high != 0, 128, 240).to(torch.uint8)
    b0, b1, b2, b3 = qw.reshape(n, -1, 4).unbind(-1)
    words = torch.stack(
        (
            (b0 & 15) | (b2 << 4),
            (b0 >> 4) | (b2 & 240),
            (b1 & 15) | (b3 << 4),
            (b1 >> 4) | (b3 & 240),
        ),
        dim=-1,
    )
    codes = words.view(n // 32, 32, half // 16, 16).transpose(1, 2)

    def tile(t):
        return t.reshape(n // 32, 32, -1).transpose(1, 2).reshape(n, -1).contiguous()

    if qw.is_cuda:
        _compile(op, n, 2 * half, qw.device)
    return codes.reshape(n, half).contiguous(), tile(ws), tile(off)


def _split(n):
    """Waves that share K. It fixes the FP32 order of the sum over groups, so it
    depends on the layer only: every row count gives the same bits."""
    return 1 if n > 16384 else 4


def act_quant(x):
    from . import int4_rdna3_kernels as kernels

    return kernels.act_quant(x)


def _wmma_shape(m, n):
    """(row tiles, K split, column tiles per workgroup) of the WMMA kernel."""
    split = _split(n)
    if m == 32:
        return 1, split, 1
    if m == 64:
        return 2, split, 1
    tiles_m = 1 if m <= 16 else 2 if m <= 128 else 4
    return tiles_m, split, (4 if m <= 16 else 8) // split


# The split count remains constant for a given projection, preserving FP32 order.
_WMMA_GFX1100 = {
    (False, 16, 8704, 6656): (1, 4, 2, 32),
    (False, 16, 6656, 4096): (1, 4, 1, 128),
    (True, 16, 6144, 6656): (1, 4, 2, 32),
    (True, 16, 6656, 4096): (1, 4, 2, 32),
}


def _wmma_schedule(a16, m, n, k):
    if envs.VLLM_ROCM_GLIMMER_GFX1100_TUNED_WMMA:
        tuned = _WMMA_GFX1100.get((a16, m, n, k))
        if tuned is not None and on_gfx1100():
            return tuned
    return (*_wmma_shape(m, n), 64)


@dataclass(frozen=True)
class StrixPrefetchConfig:
    """Schedule for Strix Halo (gfx1151) software-pipelined W4A8 prefetch."""

    mode: str  # "lds_x" | "reg_split" | "lds_w"
    tiles_m: int  # 1 (M<=16) or 2 (M<=32); ignored for lds_w (fixed M=32)
    waves_n: int  # 16-col tiles per workgroup (BN = 16 * waves_n)
    split: int = 1  # K-split waves (reg_split only: 1, 2, or 4)
    lead: int = 1  # groups prefetched ahead (lds_x only: 1 or 2)
    w_hint: int = 0  # buffer_load aux cache hint (0=default, 2=SLC streaming)
    lds_cap_kb: int = 0  # optional CU residency cap in KiB (0=off, 16/32/64)

    @property
    def bn(self) -> int:
        return 16 * self.waves_n

    @property
    def bm(self) -> int:
        return 32 if self.mode == "lds_w" else 16 * self.tiles_m

    @property
    def waves(self) -> int:
        if self.mode == "lds_w":
            return 2 * self.waves_n
        if self.mode == "reg_split":
            return self.waves_n * self.split
        return self.waves_n


# Curated sweep variants for Strix Halo (40 CUs / 20 WGPs, LPDDR5X).
# Covers BN in {32, 64, 112, 128, 192}, wave counts {4, 7, 8, 12},
# reg-double-buffered vs activation-LDS vs weight-only-LDS, LEAD 1 vs 2, SLC hint.
STRIX_PREFETCH_M16_SWEEP: tuple[tuple[str, StrixPrefetchConfig], ...] = (
    ("ldsx_bn128_8w_l1_h0", StrixPrefetchConfig("lds_x", 1, 8, 1, 1, 0)),
    ("ldsx_bn128_8w_l1_h2", StrixPrefetchConfig("lds_x", 1, 8, 1, 1, 2)),
    ("ldsx_bn128_8w_l2_h0", StrixPrefetchConfig("lds_x", 1, 8, 1, 2, 0)),
    ("ldsx_bn112_7w_l1_h0", StrixPrefetchConfig("lds_x", 1, 7, 1, 1, 0)),
    ("ldsx_bn64_4w_l1_h0", StrixPrefetchConfig("lds_x", 1, 4, 1, 1, 0)),
    ("ldsx_bn192_12w_l1_h0", StrixPrefetchConfig("lds_x", 1, 12, 1, 1, 0)),
    ("reg_bn32_sp4_8w_h0", StrixPrefetchConfig("reg_split", 1, 2, 4, 1, 0)),
    ("reg_bn32_sp2_4w_h0", StrixPrefetchConfig("reg_split", 1, 2, 2, 1, 0)),
    ("reg_bn64_sp1_4w_h0", StrixPrefetchConfig("reg_split", 1, 4, 1, 1, 0)),
)

STRIX_PREFETCH_M32_SWEEP: tuple[tuple[str, StrixPrefetchConfig], ...] = (
    ("ldsx_m32_bn128_8w_l1_h0", StrixPrefetchConfig("lds_x", 2, 8, 1, 1, 0)),
    ("ldsx_m32_bn112_7w_l1_h0", StrixPrefetchConfig("lds_x", 2, 7, 1, 1, 0)),
    ("ldsx_m32_bn64_4w_l1_h0", StrixPrefetchConfig("lds_x", 2, 4, 1, 1, 0)),
    ("ldsw_m32_bn64_8w_h0", StrixPrefetchConfig("lds_w", 2, 4, 1, 1, 0)),
    ("ldsw_m32_bn32_4w_h0", StrixPrefetchConfig("lds_w", 2, 2, 1, 1, 0)),
    ("reg_m32_bn32_sp4_8w_h0", StrixPrefetchConfig("reg_split", 2, 2, 4, 1, 0)),
)


def pick_strix_prefetch(m: int, n: int, k: int) -> StrixPrefetchConfig | None:
    """Default Strix Halo (gfx1151) prefetch schedule for M in {1..32}."""
    if m < 1 or m > 32:
        return None
    if m <= 16:
        if n > 16384:
            # gate_up (312 WGs) / lm_head (1579 WGs): 8-wave BN=128 activation-LDS
            # with full-group weight prefetch (1 uint4 qx load per thread).
            return StrixPrefetchConfig("lds_x", 1, 8, 1, 1, 0)
        if k >= 19968:
            # down_proj (N=6656, K=19968, G=78): barrier-free SPLIT=4 BN=32
            # gives 208 WGs (5.2/CU) with 19-20 groups/wave and zero wave-tail.
            return StrixPrefetchConfig("reg_split", 1, 2, 4, 1, 0)
        # qkv (78 WGs ~= 2x40 CUs) & o (60 WGs = 3x20 WGPs): CU-matched BN=112.
        return StrixPrefetchConfig("lds_x", 1, 7, 1, 1, 0)
    # 17 <= M <= 32 (Tree-32 verify):
    if n > 16384:
        return StrixPrefetchConfig("lds_x", 2, 8, 1, 1, 0)
    return StrixPrefetchConfig("lds_w", 2, 4, 1, 1, 0)


# Selected by exactness checks and cold A/B/A timing on gfx1151.
# Keys are (N, K, M); unlisted shapes use the stx-07 static-LDS route.
_STRIX_K2_WINNERS = {
    (8704, 6656, 16): StrixPrefetchConfig(
        mode='lds_x', tiles_m=1, waves_n=7, split=1, lead=1, w_hint=0, lds_cap_kb=48,
    ),
    (8704, 6656, 32): StrixPrefetchConfig(
        mode='lds_x', tiles_m=2, waves_n=7, split=1, lead=1, w_hint=0, lds_cap_kb=16,
    ),
    (6656, 4096, 16): StrixPrefetchConfig(
        mode='lds_x', tiles_m=1, waves_n=4, split=1, lead=1, w_hint=0, lds_cap_kb=0,
    ),
    (6656, 4096, 32): StrixPrefetchConfig(
        mode='lds_w', tiles_m=2, waves_n=2, split=1, lead=1, w_hint=0, lds_cap_kb=0,
    ),
    (39936, 6656, 1): StrixPrefetchConfig(
        mode='lds_x', tiles_m=1, waves_n=4, split=1, lead=1, w_hint=0, lds_cap_kb=48,
    ),
    (39936, 6656, 16): StrixPrefetchConfig(
        mode='lds_x', tiles_m=1, waves_n=4, split=1, lead=1, w_hint=0, lds_cap_kb=48,
    ),
    (39936, 6656, 32): StrixPrefetchConfig(
        mode='lds_x', tiles_m=2, waves_n=8, split=1, lead=1, w_hint=0, lds_cap_kb=48,
    ),
    (6656, 19968, 16): StrixPrefetchConfig(
        mode='lds_x', tiles_m=1, waves_n=7, split=1, lead=1, w_hint=0, lds_cap_kb=0,
    ),
    (6656, 19968, 32): StrixPrefetchConfig(
        mode='lds_x', tiles_m=2, waves_n=7, split=1, lead=1, w_hint=0, lds_cap_kb=32,
    ),
    (202048, 6656, 1): StrixPrefetchConfig(
        mode='lds_x', tiles_m=1, waves_n=8, split=1, lead=1, w_hint=0, lds_cap_kb=48,
    ),
    (202048, 6656, 16): StrixPrefetchConfig(
        mode='lds_x', tiles_m=1, waves_n=8, split=1, lead=1, w_hint=2, lds_cap_kb=48,
    ),
    (202048, 6656, 32): StrixPrefetchConfig(
        mode='lds_x', tiles_m=2, waves_n=8, split=1, lead=1, w_hint=0, lds_cap_kb=48,
    ),
}

# Cold-ring winners, in KiB, for the deployed Strix prefill tiles.
_STRIX_LM_HEAD_M16_ROWS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)


_STRIX_PREFILL_LDS_CAPS = {
    (39936, 6656): 32,
    (6656, 19968): 48,
}


_STRIX_V2_D1_WINNERS = {
    (1, 6144, 6656): ('dw16_m16_wn4_h2', 0),
    (1, 6656, 4096): ('dw16_m16_wn7_h2', 16),
    (1, 6656, 19968): ('dw16_m16_wn7_h2', 32),
    (1, 6656, 33280): ('dw16_m16_wn7_h2', 32),
    (1, 10240, 6656): ('dw16_m16_wn4_h2', 32),
    (1, 39936, 6656): ('dw16_m16_wn4_h2', 32),
    (8, 6144, 6656): ('dw16_m16_wn4_h2', 16),
    (8, 6656, 4096): ('dw16_m16_wn7_h2', 16),
    (8, 6656, 19968): ('dw16_m16_wn7_h2', 32),
    (8, 6656, 33280): ('dw16_m16_wn7_h2', 0),
    (8, 10240, 6656): ('dw16_m16_wn8_h0', 16),
    (8, 39936, 6656): ('dw16_m16_wn4_h2', 32),
    (12, 6144, 6656): ('dw16_m16_wn4_h2', 16),
    (12, 6656, 4096): ('dw16_m16_wn7_h0', 16),
    (12, 6656, 19968): ('dw16_m16_wn7_h2', 32),
    (12, 6656, 33280): ('dw16_m16_wn7_h2', 16),
    (12, 10240, 6656): ('dw16_m16_wn4_h2', 32),
    (12, 39936, 6656): ('dw16_m16_wn4_h2', 32),
    (16, 6144, 6656): ('dw16_m16_wn4_h2', 0),
    (16, 6656, 4096): ('dw16_m16_wn7_h0', 0),
    (16, 6656, 19968): ('dw16_m16_wn7_h2', 32),
    (16, 6656, 33280): ('dw16_m16_wn7_h0', 0),
    (16, 10240, 6656): ('dw16_m16_wn4_h2', 32),
    (16, 39936, 6656): ('dw16_m16_wn4_h2', 32),
    (32, 6144, 6656): ('dw16_m32_wn4_h2', 0),
    (32, 6656, 4096): ('dw16_m32_wn4_h2', 0),
    (32, 6656, 33280): ('dw16_m32_wn4_h2', 0),
    (32, 10240, 6656): ('dw16_m32_wn8_h0', 0),
    (32, 39936, 6656): ('dw16_m32_wn4_h2', 0),
}


_STRIX_V2_D2_WINNERS = {
    (64, 6656, 4096): ('w4a8_tm2_tn2_w2x2_l2_h0', 16),
    (64, 6656, 19968): ('w4a8_tm2_tn2_w2x2_l2_h0', 0),
    (64, 8704, 6656): ('w4a8_tm2_tn2_w2x2_l2_h0', 16),
    (64, 202048, 6656): (None, None),
    (128, 6656, 4096): ('w4a8_tm2_tn2_w2x2_l2_h0', 32),
    (128, 6656, 19968): ('w4a8_tm2_tn2_w2x2_l2_h0', 16),
    (128, 8704, 6656): ('w4a8_tm2_tn2_w1x2_l2_h0', 0),
    (128, 202048, 6656): ('w4a8_tm4_tn2_w1x4_l1_h2', 16),
    (256, 6656, 4096): ('w4a8_tm2_tn2_w2x4_l2_h0', 32),
    (256, 6656, 19968): ('w4a8_tm4_tn2_w1x4_l1_h0', 16),
    (256, 8704, 6656): ('w4a8_tm2_tn2_w2x4_l2_h0', 32),
    (256, 202048, 6656): ('w4a8_tm4_tn2_w1x2_l1_h0', 0),
    (512, 6656, 19968): ('w4a8_tm4_tn2_w1x4_l1_h2', 16),
    (1024, 6656, 4096): ('w4a8_tm4_tn2_w1x2_l1_h0', 0),
    (1024, 8704, 6656): ('w4a8_tm2_tn2_w1x4_l1_h0', 16),
    (2048, 6656, 19968): (None, None),
}


def _xtx_dp2_enabled() -> bool:
    return (
        envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2
        and not envs.VLLM_ROCM_GLIMMER_INT4_TP
        and on_gfx1100()
        and (
            not model_parallel_is_initialized()
            or get_tensor_model_parallel_world_size() == 1
        )
    )


def xtx_dp2_tile(kind, m, n, k):
    if m in (32, 64) and _xtx_dp2_enabled():
        from .int4_xtx_dp2_midm_v2 import parse_spec

        pins = parse_spec(envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2_SPEC)
        return pins.get((kind, m, n, k))
    return None


def w4a8(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    config=None,
    lds_cap_kb: int | None = None,
):
    from . import int4_rdna3_kernels as kernels

    (m, k), n = qx.shape, ws.shape[0]
    if config is None and (tile := xtx_dp2_tile("w4a8", m, n, k)):
        from .int4_xtx_dp2_midm_v2 import target

        return target(tile, qx, xs, sx, qw, ws, off)
    if (
        lds_cap_kb is None
        and m >= 512
        and envs.VLLM_ROCM_GLIMMER_INT4_PREFILL
        and envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_LDS
        and on_gfx1151()
    ):
        lds_cap_kb = _STRIX_PREFILL_LDS_CAPS.get((n, k))
    if (
        config is None
        and envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1
        and on_gfx1151()
        and m >= 512
    ):
        from . import int4_strix_prefill_w4a8_v1_flydsl as strix_pf

        pf_cfg = strix_pf.pick_strix_prefill_w4a8(m, n, k)
        if pf_cfg is not None:
            return strix_pf.strix_prefill_w4a8(qx, xs, sx, qw, ws, off, config=pf_cfg)
    if (
        config is None
        and (
            envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
            or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
        )
        and on_gfx1151()
        and 32 <= m < 512
    ):
        from . import int4_strix_midm_iu8_v2_flydsl as strix_midm_v2

        midm_v2_cfg = strix_midm_v2.pick_midm_config(m, n, k)
        if midm_v2_cfg is not None:
            return strix_midm_v2.strix_midm_iu8_v2_w4a8(
                qx, xs, sx, qw, ws, off, config=midm_v2_cfg, lds_cap_kb=lds_cap_kb
            )
    if (
        config is None
        and envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1
        and on_gfx1151()
        and 32 <= m <= 256
    ):
        from . import int4_strix_midm_flydsl as strix_midm

        midm_cfg = strix_midm.pick_strix_midm_w4a8(m, n, k)
        if midm_cfg is not None:
            return strix_midm.strix_midm_w4a8(
                qx, xs, sx, qw, ws, off, config=midm_cfg, lds_cap_kb=lds_cap_kb
            )
    if (
        config is None
        and envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD
        and on_gfx1151()
        and m >= 32
    ):
        from . import int4_strix_m64_single_load_flydsl as strix_sl

        sl_cfg = strix_sl.pick_strix_m64_w4a8(m, n, k)
        if sl_cfg is not None:
            return strix_sl.strix_m64_w4a8(
                qx, xs, sx, qw, ws, off, config=sl_cfg, lds_cap_kb=lds_cap_kb
            )
    if (
        config is None
        and envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4
        and (on_gfx1151() or on_gfx1100())
    ):
        from . import int4_gfx11_mlp_v4_flydsl as mlp_v4

        if mlp_v4.should_dispatch_v4_w4a8(m, n, k):
            return mlp_v4.gfx11_mlp_v4_w4a8(
                qx, xs, sx, qw, ws, off, lds_cap_kb=lds_cap_kb
            )
    if (
        config is None
        and envs.VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2
        and on_gfx1100()
        and k == 6656
    ):
        from . import lmhead_w4a8_rdna_v2_flydsl as lmhead_v2

        lm_config = lmhead_v2.pick_gfx1100_lmhead_v2(n, m)
        if lm_config is not None:
            return lmhead_v2.lmhead_w4a8_v2(
                qx, xs, sx, qw, ws, off, config=lm_config
            )
    if (
        config is None
        and envs.VLLM_ROCM_GLIMMER_XTX_M16_V4
        and on_gfx1100()
        and 1 <= m <= 16
    ):
        from . import int4_xtx_m16_v4_flydsl as xtx_m16_v4

        m16_cfg = xtx_m16_v4.pick_xtx_m16_v4_w4a8(m, n, k)
        if m16_cfg is not None:
            return xtx_m16_v4.xtx_m16_v4_w4a8(qx, xs, sx, qw, ws, off, config=m16_cfg)
    if config is None and envs.VLLM_ROCM_GLIMMER_GFX11_W4A8_V3 and on_gfx1100():
        from . import int4_gfx11_v3_flydsl as gfx11_v3

        winner = gfx11_v3.pick_gfx1100_v3("w4a8", m, n, k)
        if winner is not None:
            return gfx11_v3.gfx11_v3_w4a8(
                qx, xs, sx, qw, ws, off, config=winner, lds_cap_kb=lds_cap_kb
            )
    if config is None and envs.VLLM_ROCM_GLIMMER_XTX_W4A8_V2 and on_gfx1100():
        from . import int4_xtx_v2_flydsl as xtx_v2

        v2 = xtx_v2.pick_xtx_w4a8_v2(m, n, k)
        if v2 is not None:
            return xtx_v2.xtx_w4a8_v2(qx, xs, sx, qw, ws, off, config=v2)
    if config is None and envs.VLLM_ROCM_GLIMMER_GFX11_W4A8_V3 and on_gfx1151():
        from . import int4_gfx11_v3_flydsl as gfx11_v3

        winner = gfx11_v3._GFX1151_W4A8_WINNERS.get((m, n, k))
        if winner is not None:
            return gfx11_v3.gfx11_v3_w4a8(
                qx, xs, sx, qw, ws, off,
                config=gfx11_v3.gfx1151_winner_config(winner, m),
                lds_cap_kb=lds_cap_kb,
            )
    if envs.VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2 and on_gfx1151():
        winner = _STRIX_V2_D2_WINNERS.get((m, n, k))
        if winner is not None:
            from . import int4_strix_drafter_w4a8_v2_flydsl as strix_v2

            name, cap = winner
            config = None
            if name is not None:
                configs = strix_v2.STRIX_LARGEM_W4A8_SWEEP
                config = dict(configs)[name]
            return strix_v2.w4a8_largem_v2(
                qx, xs, sx, qw, ws, off, config=config,
                lds_cap_kb=cap if lds_cap_kb is None else lds_cap_kb,
            )
    cap_kb = lds_cap_kb
    if config is not None:
        if isinstance(config, StrixPrefetchConfig):
            eff_cap = config.lds_cap_kb if config.lds_cap_kb > 0 else (cap_kb or 0)
            return kernels.strix_prefetch(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                mode=config.mode,
                tiles_m=config.tiles_m,
                waves_n=config.waves_n,
                split=config.split,
                lead=config.lead,
                w_hint=config.w_hint,
                lds_cap_kb=eff_cap,
            )
        from . import int4_gfx11_v3_flydsl as gfx11_v3

        if isinstance(
            config, (gfx11_v3.Gfx11V3StreamConfig, gfx11_v3.Gfx11V3AbIu4Config)
        ):
            return gfx11_v3.gfx11_v3_w4a8(
                qx, xs, sx, qw, ws, off, config=config, lds_cap_kb=cap_kb
            )
        from . import int4_xtx_pipelined_flydsl as xtx_k2

        if isinstance(config, xtx_k2.XtxPrefillConfig):
            return xtx_k2.xtx_prefill_w4a8(qx, xs, sx, qw, ws, off, config=config)
        return xtx_k2.xtx_pipelined_w4a8(qx, xs, sx, qw, ws, off, config=config)
    if (
        m == 16
        and envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_W4A8
        and on_gfx1100()
    ):
        from . import int4_xtx_pipelined_flydsl as xtx_k2

        return xtx_k2.xtx_pipelined_w4a8(qx, xs, sx, qw, ws, off)
    if (
        m >= 256
        and envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_W4A8
        and on_gfx1100()
    ):
        from . import int4_xtx_pipelined_flydsl as xtx_k2

        return xtx_k2.xtx_prefill_w4a8(qx, xs, sx, qw, ws, off)
    if envs.VLLM_ROCM_GLIMMER_STRIX_PREFETCH_M16 and on_gfx1151():
        cfg = _STRIX_K2_WINNERS.get((n, k, m))
        if cfg is None and (n, k) == (202048, 6656) and m in _STRIX_LM_HEAD_M16_ROWS:
            cfg = _STRIX_K2_WINNERS[n, k, 16]
        if cfg is not None:
            eff_cap = cfg.lds_cap_kb if cap_kb is None else cap_kb
            return kernels.strix_prefetch(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                mode=cfg.mode,
                tiles_m=cfg.tiles_m,
                waves_n=cfg.waves_n,
                split=cfg.split,
                lead=cfg.lead,
                w_hint=cfg.w_hint,
                lds_cap_kb=eff_cap,
            )
    path = envs.VLLM_ROCM_GLIMMER_GFX1100_LDS_W4A8
    use_lds = (m == 64 and (n, k) in ((8704, 6656), (6656, 4096))) or (
        envs.VLLM_ROCM_GLIMMER_GFX1100_LDS_GATE_UP and (m, n, k) == (16, 39936, 6656)
    )
    if path and use_lds and on_gfx1100():
        from .int4_gfx1100_hip import wmma as lds_wmma

        return lds_wmma(qx, xs, sx, qw, ws, off, path=path, tile=4)
    strix_tiles = envs.VLLM_ROCM_GLIMMER_STRIX_TILES and on_gfx1151()
    tuned = envs.VLLM_ROCM_GLIMMER_INT4_TUNED_TILES
    schedules = _TUNED_PREFILL.get((n, k)) if tuned else None
    if envs.VLLM_ROCM_GLIMMER_INT4_PREFILL and (
        m >= _PREFILL_MIN_ROWS or (schedules is not None and m >= 256)
    ):
        from . import int4_prefill_kernels as prefill

        waves = _STRIX_TARGET_PREFILL_WAVES.get((n, k)) if strix_tiles else None
        if waves is not None and m >= _PREFILL_MIN_ROWS:
            # Match the single FP32 accumulation chain of large-M IU8 on Strix.
            return prefill.w4a8(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                ends=(k // GROUP - 1,),
                tiles_m=4,
                waves_n=waves[m >= 1024],
                lead=1,
                extra_smem=(cap_kb or 0) * 1024,
            )
        # Use the same partial-sum boundaries as the IU8 decode kernel.
        if schedules is not None:
            bucket = int(m >= 512) + int(m >= 1024) + int(m >= 2048)
            tiles_m, waves_n, lead = schedules[bucket]
            return prefill.w4a8(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                tiles_m=tiles_m,
                waves_n=waves_n,
                lead=lead,
                extra_smem=(cap_kb or 0) * 1024,
            )
        return prefill.w4a8(
            qx, xs, sx, qw, ws, off, extra_smem=(cap_kb or 0) * 1024
        )
    if strix_tiles:
        if 4 < m <= 8 and (n, k) == (39936, 6656):
            return kernels.dot(qx, xs, sx, qw, ws, off, 8, _split(n), lds_cap_kb=cap_kb)
        if 8 < m <= 16 and (n, k) == (6656, 4096):
            return kernels.dot(
                qx, xs, sx, qw, ws, off, 16, _split(n), lds_cap_kb=cap_kb
            )
        schedule = None
        if m == 32:
            schedule = _STRIX_TARGET_32.get((n, k))
        elif m == 64:
            schedule = _STRIX_TARGET_64.get((n, k))
        if schedule is not None:
            rows, cols, stage = schedule
            return kernels.wmma(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                rows,
                _split(n),
                cols,
                stage,
                lds_cap_kb=cap_kb,
            )
    if m <= 4:
        rows = 1 if m == 1 else 4
        return kernels.dot(qx, xs, sx, qw, ws, off, rows, _split(n), lds_cap_kb=cap_kb)
    return kernels.wmma(
        qx, xs, sx, qw, ws, off, *_wmma_schedule(False, m, n, k), lds_cap_kb=cap_kb
    )


def _swiglu_wmma_shape(m, n):
    """(row tiles, K split, waves per WG) of the fused SwiGLU WMMA kernel."""
    split = _split(n)
    waves_n = 4 if split == 1 else 1
    tiles_m = 1 if m <= 16 else 2
    return tiles_m, split, waves_n


def w4a8_swiglu_peaks(qx, xs, sx, qw, ws, off, single_round=False):
    """Phase 1 of fused SwiGLU: W4A8 gate+up + BF16 SwiGLU -> (h_out, tile_peaks)."""
    from . import int4_rdna3_kernels as kernels

    m, n = qx.shape[0], ws.shape[0]
    if m <= 4:
        return kernels.dot_swiglu(
            qx, xs, sx, qw, ws, off, 4, _split(n), single_round=single_round
        )
    tiles_m, split, waves_n = _swiglu_wmma_shape(m, n)
    return kernels.wmma_swiglu(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        tiles_m,
        split,
        waves_n,
        single_round=single_round,
    )


def reduce_row_peaks(tile_peaks):
    """Reduce compact `[M, T]` tile peaks into `[M, 1]` local row maxima."""
    from . import int4_rdna3_kernels as kernels

    return kernels.reduce_row_peaks(tile_peaks)


def peak_act_quant(h_out, peaks, groups_per_wg=None):
    """Phase 2 of fused SwiGLU: multi-WG exact INT8 quantization using peaks."""
    from . import int4_rdna3_kernels as kernels

    return kernels.peak_act_quant(h_out, peaks, groups_per_wg=groups_per_wg)


def w4a8_swiglu_quant(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    single_round=False,
    parallel=False,
    peak_gather=None,
):
    """Fused W4A8 gate+up matmul + BF16 SwiGLU + multi-WG INT8 quantization.

    When `parallel=True` (TP2), reduces tile peaks to `[M, 1]`, gathers global
    row peaks `[M, 2]` across both ranks via `tensor_model_parallel_all_gather`
    (or injected `peak_gather` for off-GPU verification), and quantizes with
    the exact global shared row scale.
    """
    m, n = qx.shape[0], ws.shape[0]
    if (
        not parallel
        and not single_round
        and (tile := xtx_dp2_tile("sw", m, n, qx.shape[1]))
    ):
        from .int4_xtx_dp2_midm_v2 import target

        return target(tile, qx, xs, sx, qw, ws, off)
    if (
        envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1
        and on_gfx1151()
        and not parallel
        and m >= 512
        and n % (2 * GROUP) == 0
    ):
        from . import int4_strix_prefill_w4a8_v1_flydsl as strix_pf

        pf_cfg = strix_pf.pick_strix_prefill_swiglu(m, n, qx.shape[1])
        if pf_cfg is not None:
            return strix_pf.strix_prefill_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=single_round, config=pf_cfg
            )
    if (
        (
            envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
            or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
        )
        and on_gfx1151()
        and not parallel
        and 32 <= m < 512
        and n % (2 * GROUP) == 0
    ):
        from . import int4_strix_midm_iu8_v2_flydsl as strix_midm_v2

        midm_v2_sw = strix_midm_v2.pick_midm_config(m, n, qx.shape[1], swiglu=True)
        if midm_v2_sw is not None:
            return strix_midm_v2.strix_midm_iu8_v2_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=single_round, config=midm_v2_sw
            )
    if (
        envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1
        and on_gfx1151()
        and not parallel
        and 32 <= m <= 256
        and n % (2 * GROUP) == 0
    ):
        from . import int4_strix_midm_flydsl as strix_midm

        midm_sw = strix_midm.pick_strix_midm_swiglu(m, n, qx.shape[1])
        if midm_sw is not None:
            return strix_midm.strix_midm_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=single_round, config=midm_sw
            )
    if (
        envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD
        and on_gfx1151()
        and not parallel
        and m >= 32
        and n % (2 * GROUP) == 0
    ):
        from . import int4_strix_m64_single_load_flydsl as strix_sl

        sl_cfg = strix_sl.pick_strix_m64_swiglu(m, n, qx.shape[1])
        if sl_cfg is not None:
            return strix_sl.strix_m64_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=single_round, config=sl_cfg
            )
    if (
        envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4
        and (on_gfx1151() or on_gfx1100())
        and n % (2 * GROUP) == 0
    ):
        from . import int4_gfx11_mlp_v4_flydsl as mlp_v4

        if mlp_v4.should_dispatch_v4_swiglu(m, n, qx.shape[1]):
            return mlp_v4.gfx11_mlp_v4_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
            )
    if (
        envs.VLLM_ROCM_GLIMMER_XTX_M16_V4
        and on_gfx1100()
        and 1 <= m <= 16
        and n % (2 * GROUP) == 0
    ):
        from . import int4_xtx_m16_v4_flydsl as xtx_m16_v4

        m16_sw = xtx_m16_v4.pick_xtx_m16_v4_swiglu(m, n, qx.shape[1])
        if m16_sw is not None:
            return xtx_m16_v4.xtx_m16_v4_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
                config=m16_sw,
            )
    if (
        envs.VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3
        and on_gfx1100()
        and n % (2 * GROUP) == 0
    ):
        from . import int4_gfx11_v3_flydsl as gfx11_v3

        winner = gfx11_v3.pick_gfx1100_v3("swiglu", m, n, qx.shape[1])
        if winner is not None:
            return gfx11_v3.gfx11_v3_w4a8_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                config=winner,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
            )
    if envs.VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2 and on_gfx1100():
        from . import int4_xtx_v2_flydsl as xtx_v2

        v2 = xtx_v2.pick_xtx_swiglu_v2(m, n, qx.shape[1])
        if v2 is not None:
            return xtx_v2.xtx_v2_w4a8_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                config=v2,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
            )
    if envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU and on_gfx1100():
        from . import int4_xtx_pipelined_flydsl as xtx_k2

        return xtx_k2.xtx_w4a8_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=single_round,
            parallel=parallel,
            peak_gather=peak_gather,
        )
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    if m < 2 or m > 32 or n % (2 * GROUP) != 0:
        from .fuse_mlp import fused_silu_and_mul_int8_quant

        gate_up = w4a8(qx, xs, sx, qw, ws, off)
        return tuple(
            fused_silu_and_mul_int8_quant(
                gate_up, "flydsl", parallel=parallel, single_round=single_round
            )
        )
    h_out, tile_peaks = w4a8_swiglu_peaks(
        qx, xs, sx, qw, ws, off, single_round=single_round
    )
    if parallel:
        local_peaks = reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"Glimmer TP2 fused SwiGLU requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return peak_act_quant(h_out, global_peaks)
    return peak_act_quant(h_out, tile_peaks)


def warm_up_swiglu(qw, ws, off, *, parallel=False, single_round=False):
    """Precompile all M in [2, 32] fused SwiGLU + peak_quant specializations."""
    if envs.VLLM_ROCM_GLIMMER_XTX_M16_V4 and on_gfx1100():
        from . import int4_xtx_m16_v4_flydsl as xtx_m16_v4

        xtx_m16_v4.warm_up_xtx_m16_v4_swiglu(
            qw, ws, off, parallel=parallel, single_round=single_round
        )
    if (
        envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1
        and on_gfx1151()
        and not parallel
    ):
        from . import int4_strix_prefill_w4a8_v1_flydsl as strix_pf

        strix_pf.warm_up_strix_prefill_swiglu(
            qw, ws, off, warm_single_round=True
        )
    if (
        (
            envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
            or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
        )
        and on_gfx1151()
        and not parallel
    ):
        from . import int4_strix_midm_iu8_v2_flydsl as strix_midm_v2

        strix_midm_v2.warm_up_strix_midm_iu8_v2_swiglu(qw, ws, off)
    if (
        envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1
        and on_gfx1151()
        and not parallel
    ):
        from . import int4_strix_midm_flydsl as strix_midm

        strix_midm.warm_up_strix_midm_swiglu(qw, ws, off)
    if (
        envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD
        and on_gfx1151()
        and not parallel
    ):
        from . import int4_strix_m64_single_load_flydsl as strix_sl

        strix_sl.warm_up_strix_m64_swiglu(
            qw, ws, off, warm_single_round=True
        )
    if envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4 and (on_gfx1151() or on_gfx1100()):
        from . import int4_gfx11_mlp_v4_flydsl as mlp_v4

        mlp_v4.warm_up_gfx11_mlp_v4_swiglu(
            qw, ws, off, parallel=parallel, single_round=single_round
        )
    if envs.VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3 and (on_gfx1151() or on_gfx1100()):
        from . import int4_gfx11_v3_flydsl as gfx11_v3

        gfx11_v3.warm_up_gfx11_v3_swiglu(
            qw, ws, off, parallel=parallel, single_round=single_round
        )
        if not (
            envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SWIGLU
            or envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SWIGLU
            or envs.VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2
            or envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU
        ):
            return
    if on_gfx1100() and envs.VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2:
        from . import int4_xtx_v2_flydsl as xtx_v2

        xtx_v2.warm_up_swiglu_v2(qw, ws, off, single_rounds=(single_round,))
    if on_gfx1100() and envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU:
        from . import int4_xtx_pipelined_flydsl as xtx_k2

        xtx_k2.warm_up_xtx_swiglu(qw, ws, off)
        if not (
            envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SWIGLU
            or envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SWIGLU
        ):
            return
    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    device = qw.device
    for m in (2, 16, 32):
        x = torch.zeros((m, k), dtype=torch.bfloat16).to(device)
        qx, xs, sx = act_quant(x)
        h_out, tile_peaks = w4a8_swiglu_peaks(
            qx, xs, sx, qw, ws, off, single_round=single_round
        )
        peak_act_quant(h_out, tile_peaks)
        if parallel:
            reduce_row_peaks(tile_peaks)
            dummy_global = torch.zeros((m, 2), dtype=torch.float32).to(device)
            peak_act_quant(h_out, dummy_global)


_GFX1151_DRAFTER_V3_WINNERS = {
    (32, 6656, 33280): 'm32_bn128_w8_d2_h0',
    (48, 10240, 6656): 'midm_64x128_w2x4_h0',
    (64, 10240, 6656): 'default',
    (128, 39936, 6656): 'midm_64x128_w2x4_h0',
}


def w4a16(x, qw, ws, off, *, lds_cap_kb: int | None = None):
    (m, k), n = x.shape, ws.shape[0]
    if tile := xtx_dp2_tile("w4a16", m, n, k):
        from .int4_xtx_dp2_midm_v2 import draft

        return draft(tile, x, qw, ws, off)
    if envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3 and m > 0:
        from . import int4_rdna_drafter_w4a16_v3_flydsl as w4a16_v3

        if on_gfx1151():
            winner = _GFX1151_DRAFTER_V3_WINNERS.get((m, n, k))
            if winner is not None:
                config = None
                if winner != "default":
                    options = (
                        w4a16_v3.DRAFTER_V3_SMALLM_SWEEP
                        if m <= 32
                        else w4a16_v3.DRAFTER_V3_MIDM_SWEEP
                    )
                    config = dict(options)[winner]
                return w4a16_v3.w4a16_drafter_v3(
                    x,
                    qw,
                    ws,
                    off,
                    is_gfx12=False,
                    centered=True,
                    is_strix=True,
                    config=config,
                    lds_cap_kb=lds_cap_kb,
                )
        elif on_gfx1100():
            config = w4a16_v3.pick_gfx1100_drafter_w4a16_v3(m, n, k)
            if config is not None:
                return w4a16_v3.w4a16_drafter_v3(
                    x,
                    qw,
                    ws,
                    off,
                    is_gfx12=False,
                    centered=True,
                    is_strix=False,
                    config=config,
                    lds_cap_kb=lds_cap_kb,
                )
    if envs.VLLM_ROCM_GLIMMER_STRIX_DRAFTER_W4A16_V2 and on_gfx1151():
        winner = _STRIX_V2_D1_WINNERS.get((m, n, k))
        if winner is not None:
            from . import int4_strix_drafter_w4a8_v2_flydsl as strix_v2

            name, cap = winner
            config = None
            if name is not None:
                configs = (
                    strix_v2.STRIX_DRAFTER_W4A16_M16_SWEEP
                    if m <= 16
                    else strix_v2.STRIX_DRAFTER_W4A16_M32_SWEEP
                )
                config = dict(configs)[name]
            return strix_v2.w4a16_drafter_v2(
                x, qw, ws, off, config=config, lds_cap_kb=cap
            )
    if envs.VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16 and 0 < m <= 32:
        from . import int4_rdna_w4a16_flydsl as w4a16_fly

        return w4a16_fly.w4a16_onepass(
            x,
            qw,
            ws,
            off,
            is_gfx12=False,
            centered=True,
            is_strix=on_gfx1151(),
            lds_cap_kb=lds_cap_kb,
        )
    from . import int4_rdna3_kernels as kernels

    # K is the row stride: PyTorch leaves it arbitrary for a single row.
    x = x.as_strided((m, k), (k, 1))
    sx = kernels.group_sums(x)
    path = envs.VLLM_ROCM_GLIMMER_GFX1100_LDS_W4A8
    if (
        path
        and envs.VLLM_ROCM_GLIMMER_GFX1100_LDS_GATE_UP
        and (m, n, k) == (16, 39936, 6656)
        and on_gfx1100()
    ):
        from .int4_gfx1100_hip import wmma as lds_wmma

        return lds_wmma(x, sx, sx, qw, ws, off, path=path, tile=4, a16=True)
    if envs.VLLM_ROCM_GLIMMER_DRAFTER_LARGEM and on_gfx1151():
        schedule = None
        if 16 < m <= 32:
            schedule = _STRIX_DRAFT_32.get((n, k))
        elif 32 < m <= 64:
            schedule = _STRIX_DRAFT_64.get((n, k))
        elif m >= 512:
            prefill = _STRIX_DRAFT_PREFILL.get((n, k))
            if prefill is not None:
                schedule = prefill[m >= 1024]
        if schedule is not None:
            rows, cols, stage = schedule
            return kernels.wmma(x, sx, sx, qw, ws, off, rows, _split(n), cols, stage)
    return kernels.wmma(x, sx, sx, qw, ws, off, *_wmma_schedule(True, m, n, k))


@cache
def _compile(op, n, k, device):
    """Compile every row-count variant of a layer shape while weights load."""
    qw = torch.zeros((n, k // 2), dtype=torch.uint8, device=device)
    factor = torch.zeros((n, k // GROUP), dtype=torch.float16, device=device)
    if (
        op == "w4a16"
        and envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3
        and not on_gfx1151()
    ):
        from . import int4_rdna_drafter_w4a16_v3_flydsl as w4a16_v3

        w4a16_v3.warm_up_drafter_w4a16_v3(
            qw, factor, factor, is_gfx12=False, centered=True, is_strix=on_gfx1151()
        )
        return
    rows = (1, 4, 16, 32, 33, 64, 129)
    if (
        op == "w4a8"
        and on_gfx1100()
        and envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_W4A8
    ):
        rows += (256,)
    if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_STRIX_PREFETCH_M16 and on_gfx1151():
        rows += (2, 8, 15, 17, 24)
    if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_INT4_PREFILL:
        rows += (_PREFILL_MIN_ROWS,)
        if envs.VLLM_ROCM_GLIMMER_INT4_TUNED_TILES and (n, k) in _TUNED_PREFILL:
            rows += (256, 1024, 2048)
        if envs.VLLM_ROCM_GLIMMER_STRIX_TILES and on_gfx1151():
            rows += (8, 1024)
    if op == "w4a16" and envs.VLLM_ROCM_GLIMMER_DRAFTER_LARGEM and on_gfx1151():
        rows += (512, 1024)
    if on_gfx1151():
        if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1:
            # Partial specs can route M=129 to the bridge but later rows to WMMA.
            rows += (161, 193, 257, 321, 385)
        winners = _STRIX_V2_D1_WINNERS if op == "w4a16" else _STRIX_V2_D2_WINNERS
        rows = tuple(
            dict.fromkeys((*rows, *(m for m, wn, wk in winners if (wn, wk) == (n, k))))
        )
    if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_GFX11_W4A8_V3 and on_gfx1151():
        from .int4_gfx11_v3_flydsl import _GFX1151_W4A8_WINNERS

        rows = tuple(
            dict.fromkeys(
                (
                    *rows,
                    *(m for m, wn, wk in _GFX1151_W4A8_WINNERS if (wn, wk) == (n, k)),
                )
            )
        )
    if op == "w4a16" and envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3 and on_gfx1151():
        rows = tuple(
            dict.fromkeys(
                (
                    *rows,
                    *(
                        m
                        for m, wn, wk in _GFX1151_DRAFTER_V3_WINNERS
                        if (wn, wk) == (n, k)
                    ),
                )
            )
        )
    if op == "w4a8" and (n, k) == (202048, 6656) and on_gfx1151():
        rows = tuple(dict.fromkeys((*rows, *_STRIX_LM_HEAD_M16_ROWS)))
    for m in rows:
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        if op == "w4a16":
            w4a16(x, qw, factor, factor)
        else:
            w4a8(*act_quant(x), qw, factor, factor)


def w4a16_swiglu(x, qw, ws, off, *, lds_cap_kb: int | None = None):
    """Fused W4A16 gate+up + BF16 SwiGLU for RDNA 3 / 3.5."""
    if tile := xtx_dp2_tile("draft_sw", x.shape[0], ws.shape[0], x.shape[1]):
        from .int4_xtx_dp2_midm_v2 import draft

        return draft(tile, x, qw, ws, off)

    from . import int4_rdna_w4a16_flydsl as w4a16_fly

    return w4a16_fly.w4a16_swiglu(
        x,
        qw,
        ws,
        off,
        is_gfx12=False,
        centered=True,
        is_strix=on_gfx1151(),
        lds_cap_kb=lds_cap_kb,
    )


def warm_up(op: str, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile reachable row-count kernels for (op, N, K) to guarantee 0 late JIT."""
    if _xtx_dp2_enabled():
        from . import int4_xtx_dp2_midm_v2 as dp2

        dp2.warm_up(envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2_SPEC, op, qw, ws, off)
    if (
        op == "w4a16"
        and envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3
        and not on_gfx1151()
    ):
        from . import int4_rdna_drafter_w4a16_v3_flydsl as w4a16_v3

        w4a16_v3.warm_up_drafter_w4a16_v3(
            qw, ws, off, is_gfx12=False, centered=True, is_strix=False
        )
        if not on_gfx1100():
            return
    if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2 and on_gfx1100():
        from . import lmhead_w4a8_rdna_v2_flydsl as lmhead_v2

        lmhead_v2.warm_up_lmhead_w4a8_v2(qw, ws, off)
    if op == "w4a16" and envs.VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16:
        from . import int4_rdna_w4a16_flydsl as w4a16_fly

        w4a16_fly.warm_up_w4a16(
            qw, ws, off, is_gfx12=False, centered=True, is_strix=on_gfx1151()
        )
        return
    if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_XTX_M16_V4 and on_gfx1100():
        from . import int4_xtx_m16_v4_flydsl as xtx_m16_v4

        xtx_m16_v4.warm_up_xtx_m16_v4_w4a8(qw, ws, off)
    if (
        op == "w4a8"
        and envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1
        and on_gfx1151()
    ):
        from . import int4_strix_midm_flydsl as strix_midm

        strix_midm.warm_up_strix_midm_w4a8(qw, ws, off)
    if (
        op == "w4a8"
        and envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD
        and on_gfx1151()
    ):
        from . import int4_strix_m64_single_load_flydsl as strix_sl

        strix_sl.warm_up_strix_m64_w4a8(qw, ws, off)
    if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4 and (
        on_gfx1151() or on_gfx1100()
    ):
        from . import int4_gfx11_mlp_v4_flydsl as mlp_v4

        mlp_v4.warm_up_gfx11_mlp_v4_w4a8(qw, ws, off)
    if op == "w4a8" and envs.VLLM_ROCM_GLIMMER_GFX11_W4A8_V3 and (
        on_gfx1151() or on_gfx1100()
    ):
        from . import int4_gfx11_v3_flydsl as gfx11_v3

        if on_gfx1100():
            gfx11_v3.warm_up_gfx11_v3(qw, ws, off)
        if on_gfx1151():
            # Also warm baseline M=17..31 fallback shape cleanly (0 late JIT).
            n, groups = ws.shape
            _compile(op, n, groups * GROUP, qw.device)
            return
    if op == "w4a8" and on_gfx1100():
        if envs.VLLM_ROCM_GLIMMER_XTX_W4A8_V2:
            from . import int4_xtx_v2_flydsl as xtx_v2

            xtx_v2.warm_up_w4a8_v2(qw, ws, off)
        small = envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_W4A8
        prefill = envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_W4A8
        if small or prefill:
            from . import int4_xtx_pipelined_flydsl as xtx_k2

            xtx_k2.warm_up_xtx(
                qw, ws, off, pipelined_small=small, pipelined_prefill=prefill
            )
            return
    n, groups = ws.shape
    _compile(op, n, groups * GROUP, qw.device)


def warm_up_w4a16_swiglu(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Compile RDNA 3/3.5 fused W4A16 drafter SwiGLU variants before serving."""
    from . import int4_rdna_w4a16_flydsl as w4a16_fly

    w4a16_fly.warm_up_w4a16_swiglu(
        qw, ws, off, is_gfx12=False, centered=True, is_strix=on_gfx1151()
    )


KERNELS = Int4Kernels(
    act_quant=act_quant,
    w4a8=w4a8,
    w4a16=w4a16,
    supports=supports,
    pack=pack,
    warm_up=warm_up,
    w4a8_swiglu_quant=w4a8_swiglu_quant,
    warm_up_swiglu=warm_up_swiglu,
    w4a16_swiglu=w4a16_swiglu,
    warm_up_w4a16_swiglu=warm_up_w4a16_swiglu,
)
