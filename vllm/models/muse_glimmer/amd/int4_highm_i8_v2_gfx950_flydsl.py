# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""100% Native FlyDSL CDNA4 (gfx950 / MI355X) 5.0-POPS W4A8/INT8 High-M V2
GEMM & Fused SwiGLU Suite (Design 1 `d1` + Design 2A `pp8` + Design 2B `s2`).

Key structural breakthroughs over V1 (`int4_highm_i8_gfx950_flydsl.py`):

  1. **Native `v_mfma_i32_32x32x32_i8` B-First (`src0=B, src1=A`) + Zero B LDS:**
     `int4_gfx950.pack()` (`qw [N, K/2]`) is ALREADY pre-shuffled in exact
     `v_mfma_i32_32x32x32_i8` lane order (`[n32][k64][half2][r32][step2][8B]`).
     Each 64-lane wave loads `32 x 64` packed uint4 weights in ONE coalesced
     16-byte `buffer_load_dwordx4` straight into VGPRs and unpacks `uint4 -> int8`
     in registers inside the 32-cycle MFMA VALU shadow:
       - ZERO B LDS bytes (cuts LDS from 64-96 KiB -> 16-32 KiB!)
       - ZERO B `ds_write` / `ds_read` traffic
       - Unlocks **2 to 4 resident WGs/CU** (2x-4x V1 occupancy!)

  2. **Full-256-Group INT32 Accumulation (Dequant ONCE per 256 cols, 0 `s_nop`
     stalls):**
     Holds all `(wm x wn)` INT32 MFMA accumulators live across all 8 `K=32` steps
     of a 256-column `fractional_q4` group (`|D| <= 487,680 < 2^22`, exact with
     the `0x4B400000` bias trick). Unbias + `off*sx` + `ws` scaling executes ONCE
     per 256 columns instead of twice, cutting dequant VALU in half and eliminating
     the ~160+ cycles of MFMA->VALU `s_nop 6/7` stalls per group in V1.

  3. **1-Group-Ahead Scale/Offset Prefetch + B-First `sx`/`ws` Register Diet:**
     With B-first output mapping (`row = l32`, `col = quad*8 + h*4 + 0..3`), each
     lane owns ONE row per `m32` tile: `sx` drops to `wm` single `buf_load_f32`
     VGPRs (vs 16*wm in A-first), and `ws` is `wn` single `buf_load_i32` VGPRs
     prefetched at the start of the 256-column group (512-1024 MFMA cycles before
     consumption -> ZERO VMEM scale stalls!).

  4. **2 Barriers per 256 Columns (vs 4 in V1) + Per-Wave CShuffle 16B Stores:**
     2-stage `BK=128` A-LDS ring needs only 2 `s_barrier`s per 256-column group
     (100% `dma == 0`, `kloop_vm0 == 0`). Epilogue reuses freed `A_lds` with zero
     extra barriers to emit 16-byte coalesced `buffer_store_dwordx4` stores, and
     fused `gate_up + SiLU*up + peaks` reduces each 32-col row peak in ONE
     `permlane32_swap` + `maxnum_f32`.

  5. **Full Coverage & W4A8 Compliance (`M = 128..65536`):**
     Covers `M = 256` (`c64 K=3`), `M = 384` (`c128 K=2`), `M = 2048..16384+`
     prefill, INCLUDING `QKV M >= 2048` and `lm_head` (`N = 202048 = 3157*64`)
     directly on native 5.0-POPS INT8 MFMA (zero BF16 fallback).

Gated behind `VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2=0` (OFF by default).
All `@flyc.jit` launchers dispatch strictly through
`vllm.v1.attention.ops.flydsl_kernels._run_compiled` (0 MLIR re-traces, 0 late JIT).
"""

import functools
import math
import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch

import vllm.envs as envs
from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
    build_peak_quant_highm,
    build_reduce_scale_bf16,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

GROUP = 256
_BLOCK_K = 128  # 2 panels of 128 cols = 1 exact 256-col fractional_q4 group
_XCDS = 8
_OOB_SENTINEL = 0x7FFFFFF0
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)

DEFAULT_MIN_M = 128
DEFAULT_MAX_M = 65536


@dataclass(frozen=True)
class V2GemmConfig:
    """One compiled Direct-B + A-LDS W4A8/I8 standalone GEMM specialization."""

    k: int
    bm: int
    bn: int
    mw: int
    nw: int
    sk: int = 1
    swizzle: bool = True
    weight_cache: int = 0
    pipe: str = "d1"

    @property
    def wm(self) -> int:
        return self.bm // (self.mw * 32)

    @property
    def wn(self) -> int:
        return self.bn // (self.nw * 32)

    @property
    def tag(self) -> str:
        sk_s = f"_sk{self.sk}" if self.sk > 1 else ""
        sw_s = "_sw1" if self.swizzle else "_sw0"
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn}_{self.mw}x{self.nw}w_"
            f"{self.pipe}{sk_s}{sw_s}{wc_s}"
        )


@dataclass(frozen=True)
class V2SwigluConfig:
    """Compiled Direct-B + A-LDS fused `gate_up + SiLU*up + peaks` config."""

    k: int
    bm: int
    bn_half: int
    mw: int
    nw: int
    swizzle: bool = True
    weight_cache: int = 0
    pipe: str = "d1"

    @property
    def wm(self) -> int:
        return self.bm // (self.mw * 32)

    @property
    def wn_half(self) -> int:
        return self.bn_half // (self.nw * 32)

    @property
    def tag(self) -> str:
        sw_s = "_sw1" if self.swizzle else "_sw0"
        wc_s = f"_c{self.weight_cache}" if self.weight_cache else ""
        return (
            f"k{self.k}_{self.bm}x{self.bn_half}h_{self.mw}x{self.nw}w_"
            f"{self.pipe}{sw_s}{wc_s}"
        )


# Named tile templates for Standalone Direct-B W4A8/I8 GEMM:
#   name -> (bm, bn, mw, nw, sk, swizzle, weight_cache, pipe)
#   pipe == "d1":  Design 1  4-wave VGPR-buffered A-LDS ring (mi-g2-68b verified)
#   pipe == "s2":  Design 2B 4-wave async-G2S 2-stage ring + 2D XCD swizzle (3-4 WGs/CU)
#   pipe == "pp8": Design 2A 8-wave disjoint-half async-G2S ping-pong + 2D XCD swizzle
V2_STANDALONE_TILES: dict[str, tuple[int, int, int, int, int, bool, int, str]] = {
    # --- Design 1 (`d1`) ---
    "64x64_2x2w_sk1": (64, 64, 2, 2, 1, True, 0, "d1"),
    "64x64_2x2w_sk2": (64, 64, 2, 2, 2, True, 0, "d1"),
    "128x64_2x2w_sk1": (128, 64, 2, 2, 1, True, 0, "d1"),
    "128x64_2x2w_sk2": (128, 64, 2, 2, 2, True, 0, "d1"),
    "64x128_1x4w_sk1": (64, 128, 1, 4, 1, True, 0, "d1"),
    "64x128_1x4w_sk2": (64, 128, 1, 4, 2, True, 0, "d1"),
    "64x128_1x4w_sk3": (64, 128, 1, 4, 3, True, 0, "d1"),
    "64x128_1x4w_sk4": (64, 128, 1, 4, 4, True, 0, "d1"),
    "96x128_1x4w_sk1": (96, 128, 1, 4, 1, True, 0, "d1"),
    "96x128_1x4w_sk2": (96, 128, 1, 4, 2, True, 0, "d1"),
    "128x128_1x4w_sk1": (128, 128, 1, 4, 1, True, 0, "d1"),
    "128x128_1x4w_sk2": (128, 128, 1, 4, 2, True, 0, "d1"),
    "128x128_1x4w_sk3": (128, 128, 1, 4, 3, True, 0, "d1"),
    "64x256_1x4w_sk1": (64, 256, 1, 4, 1, True, 0, "d1"),
    "64x256_1x4w_sk2": (64, 256, 1, 4, 2, True, 0, "d1"),
    # --- Design 2B (`s2`: 4-wave async-G2S 2-stage ring + 2D XCD swizzle) ---
    "64x64_2x2w_s2_sk1": (64, 64, 2, 2, 1, True, 0, "s2"),
    "64x64_2x2w_s2_sk2": (64, 64, 2, 2, 2, True, 0, "s2"),
    "128x64_2x2w_s2_sk1": (128, 64, 2, 2, 1, True, 0, "s2"),
    "128x64_2x2w_s2_sk2": (128, 64, 2, 2, 2, True, 0, "s2"),
    "64x128_1x4w_s2_sk1": (64, 128, 1, 4, 1, True, 0, "s2"),
    "64x128_1x4w_s2_sk2": (64, 128, 1, 4, 2, True, 0, "s2"),
    "64x128_1x4w_s2_sk3": (64, 128, 1, 4, 3, True, 0, "s2"),
    "64x128_1x4w_s2_sk4": (64, 128, 1, 4, 4, True, 0, "s2"),
    "96x128_1x4w_s2_sk1": (96, 128, 1, 4, 1, True, 0, "s2"),
    "96x128_1x4w_s2_sk2": (96, 128, 1, 4, 2, True, 0, "s2"),
    "128x128_1x4w_s2_sk1": (128, 128, 1, 4, 1, True, 0, "s2"),
    "128x128_1x4w_s2_sk2": (128, 128, 1, 4, 2, True, 0, "s2"),
    "128x128_1x4w_s2_sk3": (128, 128, 1, 4, 3, True, 0, "s2"),
    "64x256_1x4w_s2_sk1": (64, 256, 1, 4, 1, True, 0, "s2"),
    "64x256_1x4w_s2_sk2": (64, 256, 1, 4, 2, True, 0, "s2"),
    # --- Design 2A (`pp8`: 8-wave disjoint-half async-G2S ping-pong + 2D XCD swizzle)
    # ---
    "128x128_2x4w_pp8_sk1": (128, 128, 2, 4, 1, True, 0, "pp8"),
    "128x128_2x4w_pp8_sk2": (128, 128, 2, 4, 2, True, 0, "pp8"),
    "128x128_2x4w_pp8_sk3": (128, 128, 2, 4, 3, True, 0, "pp8"),
    "128x256_2x4w_pp8_sk1": (128, 256, 2, 4, 1, True, 0, "pp8"),
    "128x256_2x4w_pp8_sk2": (128, 256, 2, 4, 2, True, 0, "pp8"),
    "256x128_2x4w_pp8_sk1": (256, 128, 2, 4, 1, True, 0, "pp8"),
    "256x128_2x4w_pp8_sk2": (256, 128, 2, 4, 2, True, 0, "pp8"),
    # --- Design 3 (`s3`: 4-wave 16x16x64_i8 + AGPR + ExecuTorch FP32 C) ---
    "128x256_2x2w_s3i8_lds_sk1": (128, 256, 2, 2, 1, True, 0, "s3i8_lds"),
    "128x256_2x2w_s3i8_dir_sk1": (128, 256, 2, 2, 1, True, 0, "s3i8_dir"),
    "256x128_2x2w_s3i8_lds_sk1": (256, 128, 2, 2, 1, True, 0, "s3i8_lds"),
    "256x128_2x2w_s3i8_dir_sk1": (256, 128, 2, 2, 1, True, 0, "s3i8_dir"),
    "128x128_2x2w_s3i8_lds_sk1": (128, 128, 2, 2, 1, True, 0, "s3i8_lds"),
    "128x128_2x2w_s3i8_dir_sk1": (128, 128, 2, 2, 1, True, 0, "s3i8_dir"),
    "128x128_2x2w_s3i8_dir_sk2": (128, 128, 2, 2, 2, True, 0, "s3i8_dir"),
    "128x128_2x2w_s3i8_dir_sk3": (128, 128, 2, 2, 3, True, 0, "s3i8_dir"),
    "64x256_1x4w_s3i8_lds_sk1": (64, 256, 1, 4, 1, True, 0, "s3i8_lds"),
    "64x256_1x4w_s3i8_dir_sk1": (64, 256, 1, 4, 1, True, 0, "s3i8_dir"),
    "64x128_1x4w_s3i8_dir_sk1": (64, 128, 1, 4, 1, True, 0, "s3i8_dir"),
    "64x128_1x4w_s3i8_dir_sk2": (64, 128, 1, 4, 2, True, 0, "s3i8_dir"),
    "64x128_1x4w_s3i8_dir_sk3": (64, 128, 1, 4, 3, True, 0, "s3i8_dir"),
    "128x64_2x2w_s3i8_dir_sk1": (128, 64, 2, 2, 1, True, 0, "s3i8_dir"),
    "128x256_2x2w_s3u4_sk1": (128, 256, 2, 2, 1, True, 0, "s3u4"),
    "256x128_2x2w_s3u4_sk1": (256, 128, 2, 2, 1, True, 0, "s3u4"),
    "128x128_2x2w_s3u4_sk1": (128, 128, 2, 2, 1, True, 0, "s3u4"),
    "128x128_2x2w_s3u4_sk2": (128, 128, 2, 2, 2, True, 0, "s3u4"),
    "128x128_2x2w_s3u4_sk3": (128, 128, 2, 2, 3, True, 0, "s3u4"),
    "64x256_1x4w_s3u4_sk1": (64, 256, 1, 4, 1, True, 0, "s3u4"),
    "64x128_1x4w_s3u4_sk1": (64, 128, 1, 4, 1, True, 0, "s3u4"),
    "64x128_1x4w_s3u4_sk2": (64, 128, 1, 4, 2, True, 0, "s3u4"),
    "64x128_1x4w_s3u4_sk3": (64, 128, 1, 4, 3, True, 0, "s3u4"),
    "128x64_2x2w_s3u4_sk1": (128, 64, 2, 2, 1, True, 0, "s3u4"),
    # --- Design 4 (`d4`: 8-wave 180°-staggered ping-pong + BF16x2 offset + single-M
    # decode) ---
    "128x256_2x4w_d4i8_lds_sk1": (128, 256, 2, 4, 1, True, 0, "d4i8_lds"),
    "256x128_4x2w_d4i8_lds_sk1": (256, 128, 4, 2, 1, True, 0, "d4i8_lds"),
    "128x256_2x4w_d4i8_dir_sk1": (128, 256, 2, 4, 1, True, 0, "d4i8_dir"),
    "256x128_4x2w_d4i8_dir_sk1": (256, 128, 4, 2, 1, True, 0, "d4i8_dir"),
    "256x256_2x4w_d4i8_bk256_dir_sk1": (256, 256, 2, 4, 1, True, 0, "d4i8_dir"),
    "128x128_2x4w_d4i8_lds_sk1": (128, 128, 2, 4, 1, True, 0, "d4i8_lds"),
    "128x128_2x4w_d4i8_dir_sk1": (128, 128, 2, 4, 1, True, 0, "d4i8_dir"),
    "256x64_4x2w_d4i8_lds_sk1": (256, 64, 4, 2, 1, True, 0, "d4i8_lds"),
    "192x64_4x2w_d4i8_dir_sk1": (192, 64, 4, 2, 1, True, 0, "d4i8_dir"),
    "128x128_2x2w_d4i8_lds_sk1": (128, 128, 2, 2, 1, True, 0, "d4i8_lds"),
    "64x256_1x4w_d4i8_dir_sk1": (64, 256, 1, 4, 1, True, 0, "d4i8_dir"),
    "256x64_4x2w_d4u4_sk1": (256, 64, 4, 2, 1, True, 0, "d4u4"),
    "256x64_4x2w_d4u4_sk2": (256, 64, 4, 2, 2, True, 0, "d4u4"),
    "256x64_4x2w_d4u4_sk3": (256, 64, 4, 2, 3, True, 0, "d4u4"),
    "256x64_4x2w_d4u4_sk4": (256, 64, 4, 2, 4, True, 0, "d4u4"),
    "256x64_4x2w_d4u4_sk6": (256, 64, 4, 2, 6, True, 0, "d4u4"),
    "256x128_4x2w_d4u4_sk1": (256, 128, 4, 2, 1, True, 0, "d4u4"),
    "256x128_4x2w_d4u4_sk3": (256, 128, 4, 2, 3, True, 0, "d4u4"),
    "256x128_4x2w_d4u4_sk6": (256, 128, 4, 2, 6, True, 0, "d4u4"),
    "192x64_4x2w_d4u4_sk1": (192, 64, 4, 2, 1, True, 0, "d4u4"),
    "192x64_4x2w_d4u4_sk2": (192, 64, 4, 2, 2, True, 0, "d4u4"),
    "192x64_4x2w_d4u4_sk3": (192, 64, 4, 2, 3, True, 0, "d4u4"),
    "192x128_4x2w_d4u4_sk1": (192, 128, 4, 2, 1, True, 0, "d4u4"),
    "192x128_4x2w_d4u4_sk2": (192, 128, 4, 2, 2, True, 0, "d4u4"),
    "192x128_4x2w_d4u4_sk3": (192, 128, 4, 2, 3, True, 0, "d4u4"),
    "128x128_2x4w_d4u4_sk1": (128, 128, 2, 4, 1, True, 0, "d4u4"),
    "128x128_2x4w_d4u4_sk2": (128, 128, 2, 4, 2, True, 0, "d4u4"),
    "128x128_2x4w_d4u4_sk3": (128, 128, 2, 4, 3, True, 0, "d4u4"),
    # --- Design 11 (`d11`: 4-barrier `32-MFMA` Super-Burst + 4w `2-WG/CU` + clean
    # 3-prefetch `160x256`) ---
    "128x256_2x4w_d11i8_lds_sk1": (128, 256, 2, 4, 1, True, 0, "d11i8_lds"),
    "128x256_2x4w_d11i8_lds_sk2": (128, 256, 2, 4, 2, True, 0, "d11i8_lds"),
    "128x256_2x4w_d11i8_lds_gm4_sk1": (128, 256, 2, 4, 1, True, 0, "d11i8_lds"),
    "128x256_2x4w_d11s2i8_lds_sk1": (128, 256, 2, 4, 1, True, 0, "d11i8_lds"),
    "256x128_4x2w_d11i8_lds_sk1": (256, 128, 4, 2, 1, True, 0, "d11i8_lds"),
    "128x128_2x2w_d11i8_lds_sk1": (128, 128, 2, 2, 1, True, 0, "d11i8_lds"),
    "128x128_2x2w_d11i8_lds_gm4_sk1": (128, 128, 2, 2, 1, True, 0, "d11i8_lds"),
    "128x128_2x2w_d11i8_lds_sk2": (128, 128, 2, 2, 2, True, 0, "d11i8_lds"),
    "160x256_2x4w_d11i8_lds_sk1": (160, 256, 2, 4, 1, True, 0, "d11i8_lds"),
    # --- Design 12A (`d12a`: 8w A-first zero-LDS-ws + burst40 + V2 DPP/LDS-sx epilogue)
    # ---
    "128x256_2x4w_d12ai8_lds_sk1": (128, 256, 2, 4, 1, True, 0, "d12i8_lds"),
    "128x256_2x4w_d12ai8_lds_gm16_sk1": (128, 256, 2, 4, 1, True, 0, "d12i8_lds"),
    "256x128_4x2w_d12ai8_lds_sk1": (256, 128, 4, 2, 1, True, 0, "d12i8_lds"),
    "160x256_2x4w_d12a_b40i8_lds_sk1": (160, 256, 2, 4, 1, True, 0, "d12i8_lds"),
    "160x256_2x4w_d12a_b40i8_lds_gm16_sk1": (160, 256, 2, 4, 1, True, 0, "d12i8_lds"),
    "160x256_2x4w_d12ai8_lds_sk1": (160, 256, 2, 4, 1, True, 0, "d12i8_lds"),
}

# Named tile templates for Fused Direct-B `gate_up + SiLU*up + peaks`:
# Every template satisfies `bn_half % 32 == 0` -> `peaks [M, N_half // 32]` (624 cols)!
#   name -> (bm, bn_half, mw, nw, swizzle, weight_cache, pipe)
V2_FUSED_SWIGLU_TILES: dict[str, tuple[int, int, int, int, bool, int, str]] = {
    "64x128h_1x4w": (64, 128, 1, 4, True, 0, "d1"),
    "128x64h_2x2w": (128, 64, 2, 2, True, 0, "d1"),
    "64x128h_1x4w_s2": (64, 128, 1, 4, True, 0, "s2"),
    "128x64h_2x2w_s2": (128, 64, 2, 2, True, 0, "s2"),
    "128x128h_2x4w_pp8": (128, 128, 2, 4, True, 0, "pp8"),
    "128x128h_2x2w_s3i8_lds": (128, 128, 2, 2, True, 0, "s3i8_lds"),
    "128x128h_2x2w_s3i8_dir": (128, 128, 2, 2, True, 0, "s3i8_dir"),
    "128x64h_2x2w_s3i8_lds": (128, 64, 2, 2, True, 0, "s3i8_lds"),
    "64x128h_1x4w_s3i8_dir": (64, 128, 1, 4, True, 0, "s3i8_dir"),
    "128x128h_2x2w_s3u4": (128, 128, 2, 2, True, 0, "s3u4"),
    "64x128h_1x4w_s3u4": (64, 128, 1, 4, True, 0, "s3u4"),
    "128x128h_2x4w_d4i8_lds": (128, 128, 2, 4, True, 0, "d4i8_lds"),
    "128x128h_2x4w_d4i8_dir": (128, 128, 2, 4, True, 0, "d4i8_dir"),
    "256x64h_4x2w_d4i8_lds": (256, 64, 4, 2, True, 0, "d4i8_lds"),
    "256x64h_4x2w_d4u4": (256, 64, 4, 2, True, 0, "d4u4"),
    "192x64h_4x2w_d4i8_dir": (192, 64, 4, 2, True, 0, "d4i8_dir"),
    "192x64h_4x2w_d4u4": (192, 64, 4, 2, True, 0, "d4u4"),
    "128x128h_2x4w_d4u4": (128, 128, 2, 4, True, 0, "d4u4"),
    # --- Design 11 (`d11`: 4-barrier `burst32` + 4w `2-WG/CU` `128x64h` + clean
    # 3-prefetch `160x128h`) ---
    "128x128h_2x4w_d11i8_lds": (128, 128, 2, 4, True, 0, "d11i8_lds"),
    "128x128h_2x4w_d11i8_lds_gm4": (128, 128, 2, 4, True, 0, "d11i8_lds"),
    "128x128h_2x4w_d11s2i8_lds": (128, 128, 2, 4, True, 0, "d11i8_lds"),
    "256x64h_4x2w_d11i8_lds": (256, 64, 4, 2, True, 0, "d11i8_lds"),
    "128x64h_2x2w_d11i8_lds": (128, 64, 2, 2, True, 0, "d11i8_lds"),
    "128x64h_2x2w_d11i8_lds_gm4": (128, 64, 2, 2, True, 0, "d11i8_lds"),
    "160x128h_2x4w_d11i8_lds": (160, 128, 2, 4, True, 0, "d11i8_lds"),
    # --- Design 12A (`d12a`: 8w A-first zero-LDS-ws + burst40 + V2 DPP/LDS-sx epilogue)
    # ---
    "128x128h_2x4w_d12ai8_lds": (128, 128, 2, 4, True, 0, "d12i8_lds"),
    "128x128h_2x4w_d12ai8_lds_gm16": (128, 128, 2, 4, True, 0, "d12i8_lds"),
    "256x64h_4x2w_d12ai8_lds": (256, 64, 4, 2, True, 0, "d12i8_lds"),
    "160x128h_2x4w_d12a_b40i8_lds": (160, 128, 2, 4, True, 0, "d12i8_lds"),
    "160x128h_2x4w_d12a_b40i8_lds_gm16": (160, 128, 2, 4, True, 0, "d12i8_lds"),
    "160x128h_2x4w_d12ai8_lds": (160, 128, 2, 4, True, 0, "d12i8_lds"),
}


def tile_pipe(tname: str) -> str:
    if tname in V2_STANDALONE_TILES:
        return V2_STANDALONE_TILES[tname][7]
    if tname in V2_FUSED_SWIGLU_TILES:
        return V2_FUSED_SWIGLU_TILES[tname][6]
    return "d1"


# Default V2 spec: pinned to silicon-verified `mi-g2-69` winners across ALL 5
# projections (M=128..65536, including M=256, QKV M>=2048, and lm_head N=202048).
_DEFAULT_V2_SPEC = (
    "min_m=128;"
    "max_m=65536;"
    "head=on;"
    # QKV (8704 x 6656, 68x128 tiles, G=26) - INCLUDING M>=2048!
    "qkv:192=96x128_1x4w_s2_sk2;"
    "qkv:256=96x128_1x4w_s2_sk2;"
    "qkv:320=64x128_1x4w_s2_sk1;"
    "qkv:384=64x128_1x4w_s2_sk1;"
    "qkv:512=64x128_1x4w_s2_sk1;"
    "qkv:1024=96x128_1x4w_s2_sk1;"
    "qkv:2048=96x128_1x4w_s2_sk1;"
    "qkv:8192=64x256_1x4w_s2_sk1;"
    # O (6656 x 4096, 52x128 tiles, G=16)
    "o:192=64x64_2x2w_sk1;"
    "o:256=64x64_2x2w_sk1;"
    "o:320=96x128_1x4w_s2_sk2;"
    "o:384=96x128_1x4w_s2_sk2;"
    "o:512=64x128_1x4w_s2_sk1;"
    "o:1024=64x128_1x4w_s2_sk1;"
    "o:2048=64x128_1x4w_s2_sk1;"
    "o:8192=96x128_1x4w_s2_sk1;"
    # Down (6656 x 19968, 52x128 tiles, G=78)
    "dn:192=64x128_1x4w_s2_sk3;"
    "dn:256=64x128_1x4w_s2_sk3;"
    "dn:320=128x128_1x4w_s2_sk3;"
    "dn:384=128x128_1x4w_s2_sk3;"
    "dn:512=64x128_1x4w_s2_sk1;"
    "dn:1024=64x128_1x4w_s2_sk1;"
    "dn:2048=64x128_1x4w_s2_sk1;"
    "dn:8192=128x128_1x4w_s2_sk1;"
    # Fused gate+up SwiGLU (N_half=19968, K=6656, 156x128h tiles, G=26)
    "gu:192=64x128h_1x4w_s2;"
    "gu:256=64x128h_1x4w_s2;"
    "gu:320=64x128h_1x4w_s2;"
    "gu:384=64x128h_1x4w_s2;"
    "gu:512=64x128h_1x4w_s2;"
    "gu:1024=64x128h_1x4w_s2;"
    "gu:2048=64x128h_1x4w_s2;"
    "gu:8192=64x128h_1x4w_s2;"
    # LM head (202048 x 6656, 3157x64 tiles, G=26)
    "head:192=128x64_2x2w_s2_sk1;"
    "head:256=128x64_2x2w_s2_sk1;"
    "head:384=128x64_2x2w_s2_sk1;"
    "head:512=128x64_2x2w_s2_sk1;"
    "head:1024=128x64_2x2w_s2_sk1;"
    "head:2048=128x64_2x2w_s2_sk1;"
    "head:8192=128x64_2x2w_s2_sk1"
)

_PROJ_SHAPES = {
    (8704, 6656): "qkv",
    (6656, 4096): "o",
    (39936, 6656): "gu",
    (6656, 19968): "dn",
    (202048, 6656): "head",
}


# Opt-in Design 3 (`s3`) preset specs (strictly OFF by default unless
# `VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3` is set to `i8` or `u4`).
_DEFAULT_S3_U4_SPEC = (
    "min_m=128;max_m=65536;head=on;"
    "qkv:192=64x128_1x4w_s3u4_sk2;qkv:256=64x128_1x4w_s3u4_sk2;"
    "qkv:320=64x128_1x4w_s3u4_sk1;qkv:384=64x128_1x4w_s3u4_sk1;"
    "qkv:512=128x128_2x2w_s3u4_sk1;qkv:1024=128x128_2x2w_s3u4_sk1;"
    "qkv:2048=128x256_2x2w_s3u4_sk1;qkv:8192=128x256_2x2w_s3u4_sk1;"
    "o:192=128x64_2x2w_s3u4_sk1;o:256=64x128_1x4w_s3u4_sk2;"
    "o:320=64x128_1x4w_s3u4_sk2;o:384=64x128_1x4w_s3u4_sk2;"
    "o:512=64x128_1x4w_s3u4_sk1;o:1024=128x128_2x2w_s3u4_sk1;"
    "o:2048=128x128_2x2w_s3u4_sk1;o:8192=128x256_2x2w_s3u4_sk1;"
    "dn:192=64x128_1x4w_s3u4_sk3;dn:256=64x128_1x4w_s3u4_sk3;"
    "dn:320=128x128_2x2w_s3u4_sk3;dn:384=128x128_2x2w_s3u4_sk3;"
    "dn:512=128x128_2x2w_s3u4_sk1;dn:1024=128x128_2x2w_s3u4_sk1;"
    "dn:2048=128x256_2x2w_s3u4_sk1;dn:8192=128x256_2x2w_s3u4_sk1;"
    "gu:192=64x128h_1x4w_s3u4;gu:256=64x128h_1x4w_s3u4;"
    "gu:320=64x128h_1x4w_s3u4;gu:384=64x128h_1x4w_s3u4;"
    "gu:512=128x128h_2x2w_s3u4;gu:1024=128x128h_2x2w_s3u4;"
    "gu:2048=128x128h_2x2w_s3u4;gu:8192=128x128h_2x2w_s3u4;"
    "head:192=128x64_2x2w_s3u4_sk1;head:256=128x64_2x2w_s3u4_sk1;"
    "head:384=128x64_2x2w_s3u4_sk1;head:512=128x64_2x2w_s3u4_sk1;"
    "head:1024=128x64_2x2w_s3u4_sk1;head:2048=128x64_2x2w_s3u4_sk1;"
    "head:8192=128x64_2x2w_s3u4_sk1"
)

_DEFAULT_S3_I8_SPEC = (
    "min_m=128;max_m=65536;head=on;"
    "qkv:192=64x128_1x4w_s3i8_dir_sk2;qkv:256=64x128_1x4w_s3i8_dir_sk2;"
    "qkv:320=64x128_1x4w_s3i8_dir_sk1;qkv:384=64x128_1x4w_s3i8_dir_sk1;"
    "qkv:512=128x128_2x2w_s3i8_lds_sk1;qkv:1024=128x128_2x2w_s3i8_lds_sk1;"
    "qkv:2048=128x256_2x2w_s3i8_lds_sk1;qkv:8192=128x256_2x2w_s3i8_lds_sk1;"
    "o:192=128x64_2x2w_s3i8_dir_sk1;o:256=64x128_1x4w_s3i8_dir_sk2;"
    "o:320=64x128_1x4w_s3i8_dir_sk2;o:384=64x128_1x4w_s3i8_dir_sk2;"
    "o:512=64x128_1x4w_s3i8_dir_sk1;o:1024=128x128_2x2w_s3i8_lds_sk1;"
    "o:2048=128x128_2x2w_s3i8_lds_sk1;o:8192=128x256_2x2w_s3i8_lds_sk1;"
    "dn:192=64x128_1x4w_s3i8_dir_sk3;dn:256=64x128_1x4w_s3i8_dir_sk3;"
    "dn:320=128x128_2x2w_s3i8_dir_sk3;dn:384=128x128_2x2w_s3i8_dir_sk3;"
    "dn:512=128x128_2x2w_s3i8_lds_sk1;dn:1024=128x128_2x2w_s3i8_lds_sk1;"
    "dn:2048=128x256_2x2w_s3i8_lds_sk1;dn:8192=128x256_2x2w_s3i8_lds_sk1;"
    "gu:192=64x128h_1x4w_s3i8_dir;gu:256=64x128h_1x4w_s3i8_dir;"
    "gu:320=64x128h_1x4w_s3i8_dir;gu:384=64x128h_1x4w_s3i8_dir;"
    "gu:512=128x128h_2x2w_s3i8_lds;gu:1024=128x128h_2x2w_s3i8_lds;"
    "gu:2048=128x128h_2x2w_s3i8_lds;gu:8192=128x128h_2x2w_s3i8_lds;"
    "head:192=128x64_2x2w_s3i8_dir_sk1;head:256=128x64_2x2w_s3i8_dir_sk1;"
    "head:384=128x64_2x2w_s3i8_dir_sk1;head:512=128x64_2x2w_s3i8_dir_sk1;"
    "head:1024=128x64_2x2w_s3i8_dir_sk1;head:2048=128x64_2x2w_s3i8_dir_sk1;"
    "head:8192=128x64_2x2w_s3i8_dir_sk1"
)

# Silicon-verified `mi-g2-74e` hybrid preset (`+7.7%` at M=8192, `s2` at M<4096 & head,
# single-layout pre-bound sidecar ~28 GB VRAM -> 0 ms cold-prefill expansion!).
_DEFAULT_S3_I8_HYBRID_SPEC = (
    "min_m=128;max_m=65536;head=on;"
    "qkv:192=96x128_1x4w_s2_sk2;qkv:256=96x128_1x4w_s2_sk2;"
    "qkv:320=64x128_1x4w_s2_sk1;qkv:384=64x128_1x4w_s2_sk1;"
    "qkv:512=64x128_1x4w_s2_sk1;qkv:1024=96x128_1x4w_s2_sk1;"
    "qkv:2048=128x128_2x2w_s3i8_lds_sk1;qkv:8192=128x128_2x2w_s3i8_lds_sk1;"
    "o:192=64x64_2x2w_sk1;o:256=64x64_2x2w_sk1;"
    "o:320=96x128_1x4w_s2_sk2;o:384=96x128_1x4w_s2_sk2;"
    "o:512=64x128_1x4w_s2_sk1;o:1024=64x128_1x4w_s2_sk1;"
    "o:2048=128x128_2x2w_s3i8_lds_sk1;o:8192=128x128_2x2w_s3i8_lds_sk1;"
    "dn:192=64x128_1x4w_s2_sk3;dn:256=64x128_1x4w_s2_sk3;"
    "dn:320=128x128_1x4w_s2_sk3;dn:384=128x128_1x4w_s2_sk3;"
    "dn:512=64x128_1x4w_s2_sk1;dn:1024=64x128_1x4w_s2_sk1;"
    "dn:2048=64x128_1x4w_s2_sk1;dn:8192=64x256_1x4w_s3i8_dir_sk1;"
    "gu:192=64x128h_1x4w_s2;gu:256=64x128h_1x4w_s2;"
    "gu:320=64x128h_1x4w_s2;gu:384=64x128h_1x4w_s2;"
    "gu:512=64x128h_1x4w_s2;gu:1024=64x128h_1x4w_s2;"
    "gu:2048=64x128h_1x4w_s2;gu:8192=128x128h_2x2w_s3i8_lds;"
    "head:192=128x64_2x2w_s2_sk1;head:256=128x64_2x2w_s2_sk1;"
    "head:384=128x64_2x2w_s2_sk1;head:512=128x64_2x2w_s2_sk1;"
    "head:1024=128x64_2x2w_s2_sk1;head:2048=128x64_2x2w_s2_sk1;"
    "head:8192=128x64_2x2w_s2_sk1"
)

# Opt-in Design 4 (`d4`) hybrid preset (8-wave ping-pong `d4i8` for prefill M>=2048,
# single-M-block `d4u4` for decode M=256/384, coalesced `peak_quant_highm_v2` for `gu`).
_DEFAULT_D4_I8_HYBRID_SPEC = (
    "min_m=128;max_m=65536;head=on;"
    "qkv:192=256x64_4x2w_d4u4_sk2;qkv:256=256x64_4x2w_d4u4_sk2;"
    "qkv:320=192x64_4x2w_d4u4_sk1;qkv:384=192x64_4x2w_d4u4_sk1;"
    "qkv:512=128x128_2x4w_d4i8_lds_sk1;qkv:1024=128x256_2x4w_d4i8_lds_sk1;"
    "qkv:2048=128x256_2x4w_d4i8_lds_sk1;qkv:8192=128x256_2x4w_d4i8_lds_sk1;"
    "o:192=256x64_4x2w_d4u4_sk2;o:256=256x64_4x2w_d4u4_sk2;"
    "o:320=192x64_4x2w_d4u4_sk2;o:384=192x64_4x2w_d4u4_sk2;"
    "o:512=128x128_2x4w_d4i8_lds_sk1;o:1024=128x256_2x4w_d4i8_lds_sk1;"
    "o:2048=128x256_2x4w_d4i8_lds_sk1;o:8192=128x256_2x4w_d4i8_lds_sk1;"
    "dn:192=256x64_4x2w_d4u4_sk3;dn:256=256x64_4x2w_d4u4_sk3;"
    "dn:320=192x128_4x2w_d4u4_sk3;dn:384=192x128_4x2w_d4u4_sk3;"
    "dn:512=128x128_2x4w_d4i8_lds_sk1;dn:1024=128x256_2x4w_d4i8_lds_sk1;"
    "dn:2048=128x256_2x4w_d4i8_lds_sk1;dn:8192=128x256_2x4w_d4i8_lds_sk1;"
    "gu:192=256x64h_4x2w_d4u4;gu:256=256x64h_4x2w_d4u4;"
    "gu:320=192x64h_4x2w_d4u4;gu:384=192x64h_4x2w_d4u4;"
    "gu:512=128x128h_2x4w_d4i8_lds;gu:1024=128x128h_2x4w_d4i8_lds;"
    "gu:2048=128x128h_2x4w_d4i8_lds;gu:8192=128x128h_2x4w_d4i8_lds;"
    "head:192=128x64_2x2w_s2_sk1;head:256=256x64_4x2w_d4u4_sk1;"
    "head:384=192x64_4x2w_d4u4_sk1;head:512=256x64_4x2w_d4u4_sk1;"
    "head:1024=256x64_4x2w_d4u4_sk1;head:2048=256x64_4x2w_d4u4_sk1;"
    "head:8192=256x64_4x2w_d4u4_sk1"
)

_DEFAULT_D4_U4_SPEC = (
    "min_m=128;max_m=65536;head=on;"
    "qkv:192=256x64_4x2w_d4u4_sk2;qkv:256=256x64_4x2w_d4u4_sk2;"
    "qkv:320=192x64_4x2w_d4u4_sk1;qkv:384=192x64_4x2w_d4u4_sk1;"
    "qkv:512=128x128_2x4w_d4u4_sk1;qkv:1024=256x128_4x2w_d4u4_sk1;"
    "qkv:2048=256x128_4x2w_d4u4_sk1;qkv:8192=256x128_4x2w_d4u4_sk1;"
    "o:192=256x64_4x2w_d4u4_sk2;o:256=256x64_4x2w_d4u4_sk2;"
    "o:320=192x64_4x2w_d4u4_sk2;o:384=192x64_4x2w_d4u4_sk2;"
    "o:512=128x128_2x4w_d4u4_sk1;o:1024=256x128_4x2w_d4u4_sk1;"
    "o:2048=256x128_4x2w_d4u4_sk1;o:8192=256x128_4x2w_d4u4_sk1;"
    "dn:192=256x64_4x2w_d4u4_sk3;dn:256=256x64_4x2w_d4u4_sk3;"
    "dn:320=192x128_4x2w_d4u4_sk3;dn:384=192x128_4x2w_d4u4_sk3;"
    "dn:512=128x128_2x4w_d4u4_sk1;dn:1024=256x128_4x2w_d4u4_sk1;"
    "dn:2048=256x128_4x2w_d4u4_sk1;dn:8192=256x128_4x2w_d4u4_sk1;"
    "gu:192=256x64h_4x2w_d4u4;gu:256=256x64h_4x2w_d4u4;"
    "gu:320=192x64h_4x2w_d4u4;gu:384=192x64h_4x2w_d4u4;"
    "gu:512=128x128h_2x4w_d4u4;gu:1024=128x128h_2x4w_d4u4;"
    "gu:2048=128x128h_2x4w_d4u4;gu:8192=128x128h_2x4w_d4u4;"
    "head:192=128x64_2x2w_s2_sk1;head:256=256x64_4x2w_d4u4_sk1;"
    "head:384=192x64_4x2w_d4u4_sk1;head:512=256x64_4x2w_d4u4_sk1;"
    "head:1024=256x64_4x2w_d4u4_sk1;head:2048=256x64_4x2w_d4u4_sk1;"
    "head:8192=256x64_4x2w_d4u4_sk1"
)

# Opt-in Design 11 (`d11`) preset — pinned to `mi-g1-25`/`mi-g1-27` silicon winners
# (`+18.28 ms` @ M=8192, `+25.36 ms` @ M=16384, `+7.02 ms` @ M=2048 vs D4 prod;
# strictly OFF by default!).
_DEFAULT_D11_I8_HYBRID_SPEC = (
    "min_m=128;max_m=65536;head=on;"
    "qkv:192=96x128_1x4w_s2_sk2;qkv:256=96x128_1x4w_s2_sk2;"
    "qkv:320=128x128_2x4w_d4i8_lds_sk1;qkv:384=128x128_2x4w_d4i8_lds_sk1;"
    "qkv:512=64x128_1x4w_s2_sk1;qkv:1024=160x256_2x4w_d11i8_lds_sk1;"
    "qkv:2048=160x256_2x4w_d11i8_lds_sk1;qkv:8192=160x256_2x4w_d11i8_lds_sk1;"
    "o:192=64x64_2x2w_sk1;o:256=64x64_2x2w_sk1;"
    "o:320=96x128_1x4w_s2_sk2;o:384=96x128_1x4w_s2_sk2;"
    "o:512=64x128_1x4w_s2_sk1;o:1024=64x128_1x4w_s2_sk1;"
    "o:2048=64x128_1x4w_s2_sk1;o:8192=160x256_2x4w_d11i8_lds_sk1;"
    "dn:192=64x128_1x4w_s2_sk3;dn:256=64x128_1x4w_s2_sk3;"
    "dn:320=128x128_1x4w_s2_sk3;dn:384=128x128_1x4w_s2_sk3;"
    "dn:512=128x128_2x2w_d11i8_lds_sk2;dn:1024=256x128_4x2w_d11i8_lds_sk1;"
    "dn:2048=256x128_4x2w_d11i8_lds_sk1;dn:8192=128x256_2x4w_d11i8_lds_sk1;"
    "gu:192=64x128h_1x4w_s2;gu:256=64x128h_1x4w_s2;"
    "gu:320=64x128h_1x4w_s2;gu:384=64x128h_1x4w_s2;"
    "gu:512=256x64h_4x2w_d11i8_lds;gu:1024=160x128h_2x4w_d11i8_lds;"
    "gu:2048=160x128h_2x4w_d11i8_lds;gu:8192=160x128h_2x4w_d11i8_lds;"
    "head:192=128x64_2x2w_s2_sk1;head:256=128x64_2x2w_s2_sk1;"
    "head:384=128x64_2x2w_s2_sk1;head:512=128x64_2x2w_s2_sk1;"
    "head:1024=128x64_2x2w_s2_sk1;head:2048=128x64_2x2w_s2_sk1;"
    "head:8192=128x64_2x2w_s2_sk1"
)


# Opt-in Design 12A (`d12a`) preset — strictly OFF by default unless
# `VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3` is set to `d12` / `d12a`.
# Pinned to `mi-g1-36` silicon winners (updated with `burst40` `160x128h` / `160x256`).
_DEFAULT_D12A_I8_HYBRID_SPEC = (
    "min_m=128;max_m=65536;head=on;"
    "qkv:192=96x128_1x4w_s2_sk2;qkv:256=96x128_1x4w_s2_sk2;"
    "qkv:320=128x128_2x4w_d4i8_lds_sk1;qkv:384=128x128_2x4w_d4i8_lds_sk1;"
    "qkv:512=64x128_1x4w_s2_sk1;qkv:1024=160x256_2x4w_d12a_b40i8_lds_sk1;"
    "qkv:2048=160x256_2x4w_d12a_b40i8_lds_sk1;qkv:8192=160x256_2x4w_d12a_b40i8_lds_sk1;"
    "o:192=64x64_2x2w_sk1;o:256=64x64_2x2w_sk1;"
    "o:320=96x128_1x4w_s2_sk2;o:384=96x128_1x4w_s2_sk2;"
    "o:512=64x128_1x4w_s2_sk1;o:1024=256x128_4x2w_d12ai8_lds_sk1;"
    "o:2048=256x128_4x2w_d12ai8_lds_sk1;o:8192=128x256_2x4w_d12ai8_lds_sk1;"
    "dn:192=64x128_1x4w_s2_sk3;dn:256=64x128_1x4w_s2_sk3;"
    "dn:320=128x128_1x4w_s2_sk3;dn:384=128x128_1x4w_s2_sk3;"
    "dn:512=128x128_2x2w_d11i8_lds_sk2;dn:1024=128x256_2x4w_d12ai8_lds_sk1;"
    "dn:2048=256x128_4x2w_d12ai8_lds_sk1;dn:8192=128x256_2x4w_d12ai8_lds_sk1;"
    "gu:192=64x128h_1x4w_s2;gu:256=64x128h_1x4w_s2;"
    "gu:320=64x128h_1x4w_s2;gu:384=64x128h_1x4w_s2;"
    "gu:512=256x64h_4x2w_d12ai8_lds;gu:1024=256x64h_4x2w_d12ai8_lds;"
    "gu:2048=160x128h_2x4w_d12a_b40i8_lds;gu:8192=160x128h_2x4w_d12a_b40i8_lds;"
    "head:192=128x64_2x2w_s2_sk1;head:256=128x64_2x2w_s2_sk1;"
    "head:384=128x64_2x2w_s2_sk1;head:512=128x64_2x2w_s2_sk1;"
    "head:1024=128x64_2x2w_s2_sk1;head:2048=128x64_2x2w_s2_sk1;"
    "head:8192=128x64_2x2w_s2_sk1"
)


def _spec_str() -> str:
    explicit = os.getenv(
        "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC", ""
    ) or getattr(envs, "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC", "")
    if explicit:
        return explicit
    s3_mode = (
        os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3", "0").strip().lower()
    )
    if s3_mode in ("1", "u4", "s3u4"):
        return _DEFAULT_S3_U4_SPEC
    if s3_mode in ("i8", "s3i8"):
        return _DEFAULT_S3_I8_SPEC
    if s3_mode in ("s3i8_hybrid", "hybrid"):
        return _DEFAULT_S3_I8_HYBRID_SPEC
    if s3_mode in ("d4", "d4i8", "d4i8_hybrid"):
        return _DEFAULT_D4_I8_HYBRID_SPEC
    if s3_mode in ("d11", "d11i8", "d11i8_hybrid"):
        return _DEFAULT_D11_I8_HYBRID_SPEC
    if s3_mode in ("d12", "d12a", "d12i8", "d12i8_hybrid"):
        return _DEFAULT_D12A_I8_HYBRID_SPEC
    if s3_mode in ("d4u4",):
        return _DEFAULT_D4_U4_SPEC
    return _DEFAULT_V2_SPEC


@functools.cache
def _parse_spec(spec: str):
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


def _m_bucket(m: int) -> int:
    if m <= 192:
        return 192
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
    if m <= 4096:
        return 2048
    return 8192


def supports_v2_int4_highm_i8(n: int, k: int) -> bool:
    if n <= 0 or k < 2 * GROUP or k % GROUP != 0 or n % 64 != 0:
        return False
    proj = _PROJ_SHAPES.get((n, k))
    if proj is not None:
        _, _, enabled, _, _ = _parse_spec(_spec_str())
        if not enabled.get(proj, True):
            return False
    return True


def select_v2_gemm_tile(m: int, n: int, k: int) -> str | None:
    min_m, max_m, enabled, by_proj_m, exact_mnk = _parse_spec(_spec_str())
    if m < min_m or m > max_m:
        return None
    if n <= 0 or k < 2 * GROUP or k % GROUP != 0 or n % 64 != 0:
        return None
    groups = k // GROUP
    proj = _PROJ_SHAPES.get((n, k), "other")
    if proj in enabled and not enabled[proj]:
        return None

    def _valid(tname: str) -> str | None:
        if tname.lower() == "off":
            return None
        spec = V2_STANDALONE_TILES.get(tname)
        if spec is None:
            return None
        _, bn, _, _, sk, _, _, _ = spec
        if n % bn != 0 or groups % sk != 0 or (groups // sk) < 2:
            return None
        return tname

    if (m, n, k) in exact_mnk:
        return _valid(exact_mnk[(m, n, k)])
    if (proj, m) in by_proj_m:
        return _valid(by_proj_m[(proj, m)])
    if enabled["pinned_only"]:
        return None
    bkt = _m_bucket(m)
    if (proj, bkt) in by_proj_m:
        return _valid(by_proj_m[(proj, bkt)])
    # If explicit partial V2_SPEC pinned this projection at nearby Ms (e.g.
    # 256,384,2048,8192 without 512/640), snap to nearest pinned M in log-space.
    proj_ms = [pm for (p, pm) in by_proj_m if p == proj]
    if proj_ms:
        near_m = min(proj_ms, key=lambda pm: (abs(pm - m) / float(max(pm, m)), pm))
        return _valid(by_proj_m[(proj, near_m)])

    can_bn128 = n % 128 == 0
    can_sk2 = groups % 2 == 0 and (groups // 2) >= 2
    if not can_bn128:
        return "128x64_2x2w_s2_sk1" if m >= 192 else "64x64_2x2w_s2_sk1"
    if m <= 256:
        return "64x128_1x4w_s2_sk2" if can_sk2 else "64x128_1x4w_s2_sk1"
    if m <= 384:
        return "96x128_1x4w_s2_sk2" if can_sk2 else "64x128_1x4w_s2_sk1"
    return "128x128_1x4w_s2_sk1"


def select_v2_fused_swiglu_tile(m: int, n_half: int, k: int) -> str | None:
    min_m, max_m, enabled, by_proj_m, exact_mnk = _parse_spec(_spec_str())
    if not enabled.get("swiglu", True) or not enabled.get("gu", True):
        return None
    if m < min_m or m > max_m:
        return None
    if k < 2 * GROUP or k % GROUP != 0 or n_half % 64 != 0 or n_half % GROUP != 0:
        return None

    def _valid(tname: str) -> str | None:
        if tname.lower() == "off":
            return None
        spec = V2_FUSED_SWIGLU_TILES.get(tname)
        if spec is None:
            return None
        _, bn_h, _, _, _, _, _ = spec
        if n_half % bn_h != 0:
            return None
        return tname

    if (m, 2 * n_half, k) in exact_mnk:
        return _valid(exact_mnk[(m, 2 * n_half, k)])
    if ("gu", m) in by_proj_m:
        return _valid(by_proj_m[("gu", m)])
    if enabled["pinned_only"]:
        return None
    bkt = _m_bucket(m)
    if ("gu", bkt) in by_proj_m:
        return _valid(by_proj_m[("gu", bkt)])
    gu_ms = [pm for (p, pm) in by_proj_m if p == "gu"]
    if gu_ms:
        near_m = min(gu_ms, key=lambda pm: (abs(pm - m) / float(max(pm, m)), pm))
        return _valid(by_proj_m[("gu", near_m)])
    return "64x128h_1x4w_s2" if n_half % 128 == 0 else "128x64h_2x2w_s2"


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

    def buf_store_v4i32(val, rsrc, voff_bytes, soff_bytes=0, cache_modifier=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(val),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(fx.Int32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, cache_modifier),
        )

    def buf_store_f32(val_f32, rsrc, voff_bytes, soff_bytes=0):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Float32(val_f32)),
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

    def lds_store_v2i32(val, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(val), p, alignment=8)

    def lds_store_i32(val_i32, base_i32, byte_off_i32):
        p = lds_a3_ptr(base_i32, byte_off_i32)
        llvm.StoreOp(fx.as_ir_value(fx.Int32(val_i32)), p, alignment=4)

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

    def mfma32_i8(src0_v4i32, src1_v4i32, acc_v16i32):
        return rocdl.mfma_i32_32x32x32_i8_(
            T.vec(16, T.i32),
            fx.as_ir_value(src0_v4i32),
            fx.as_ir_value(src1_v4i32),
            fx.as_ir_value(acc_v16i32),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
        )

    def i32_to_f32(val):
        return fx.Float32(arith.SIToFPOp(T.f32, fx.as_ir_value(fx.Int32(val))).result)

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
        buf_load_i32=buf_load_i32,
        buf_load_f32=buf_load_f32,
        buf_store_v4i32=buf_store_v4i32,
        buf_store_f32=buf_store_f32,
        lds_store_v4i32=lds_store_v4i32,
        lds_store_v2i32=lds_store_v2i32,
        lds_store_i32=lds_store_i32,
        lds_load_v4i32=lds_load_v4i32,
        fma2=fma2,
        fabs_f32=fabs_f32,
        maxnum_f32=maxnum_f32,
        unpack_f16_pair=unpack_f16_pair,
        pair_f32=pair_f32,
        pk_bf16=pk_bf16,
        permlane32_swap_i32=permlane32_swap_i32,
        mfma32_i8=mfma32_i8,
        i32_to_f32=i32_to_f32,
        unpack_u4_pair=unpack_u4_pair,
    )


def _run(launch, *args, device: torch.device) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    _run_compiled(launch, *args, torch.cuda.current_stream(device))


# ---------------------------------------------------------------------------
# Family V2-1A: 4-Wave Direct-B + A-LDS Full-256-Group W4A8/I8 GEMM (Design 1)
# ---------------------------------------------------------------------------


@functools.cache
def build_v2_gemm_4w(
    c: V2GemmConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    """Build 4-wave B-first Direct-B + A-LDS Full-256-Group W4A8/I8 GEMM.

    * `A` (`qx`) goes through a 2-stage `BK=128` LDS ring (16-32 KiB total, 0 bank
      conflicts); `B` (`qw`) skips LDS completely and streams directly from
      `int4_gfx950.pack()` -> VGPRs (`buffer_load_dwordx4`) in native
      `v_mfma_i32_32x32x32_i8` lane order!
    * Keeps INT32 `dots` across all 8 `K=32` substeps of each 256-col group,
      dequantizing ONCE per group with 1-group-ahead `sx`/`ws` prefetch.
    * Epilogue reuses freed `A_lds` (0 extra barriers!) for coalesced 16-byte
      `buffer_store_dwordx4` stores (BF16 for `sk == 1`, FP32 partial for `sk > 1`).
    """
    assert c.mw * c.nw == 4
    assert c.bm % (c.mw * 32) == 0 and c.bn % (c.nw * 32) == 0
    assert c.k % GROUP == 0 and (c.k // GROUP) % c.sk == 0
    groups_total = c.k // GROUP
    groups_local = groups_total // c.sk
    assert groups_local >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm, wn = c.wm, c.wn
    m32_cnt = c.bm // 32
    b_n32_cnt = c.bn // 32
    n_acc = wm * wn

    # 2-stage A-only LDS ring (BK=128 = 4 k32 slices x m32_cnt x 1024 B)
    # + 1024 B disjoint per-wave ws staging (256 B/wave, branchless 64-lane write, 0
    # barriers!).
    a_stage_bytes = c.bm * _BLOCK_K  # 8192 (bm=64), 12288 (bm=96), 16384 (bm=128)
    ws_scratch_off = 2 * a_stage_bytes
    ws_scratch_bytes = 4 * 256  # 1024 B (lanes 0..31 -> [0..127], 32..63 -> [128..255])
    # Epilogue CShuffle reuses A_lds[0..2*a_stage_bytes):
    #   sk==1 BF16 needs 4 * 2048 = 8192 B (always <= 16384 B!)
    #   sk>1  FP32 needs 4 * 4096 = 16384 B (always <= 16384 B!)
    smem_bytes = ws_scratch_off + ws_scratch_bytes

    mut_tag = ""
    if inject_race:
        mut_tag += "_race"
    if wrong_offset:
        mut_tag += "_badOff"
    name = f"glimmer_mi355x_int4_v2_gemm_{c.tag}{mut_tag}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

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
        wave = f.uniform_i32(tid.shrui(i32(6)))  # 0..3
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))  # 0 or 1
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)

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

            # Per-tile 64-bit rebased buffer resources (0 overflow for any M, N)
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
            lds_ws_wave = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(256))
            oob = i32(_OOB_SENTINEL)

            # --- Precompute loop-invariant A cooperative load & LDS offsets ---
            # Wave `w` (0..3) loads k32 slice `w` across all `m32_cnt` 32-row blocks!
            a_ld_voffs = []
            a_tile_counts = []
            for m32 in range_constexpr(m32_cnt):
                sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
                sub_valid = sub_rem > i32(0)
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
                a_ld_voffs.append(sub_valid.select(voff, oob))
                a_tile_counts.append(cnt)

            a_wr_base = f.uniform_i32(wave * i32(m32_cnt * 1024)) + lane_x16
            a_rd_base = f.uniform_i32(wave_m * i32(wm * 1024)) + lane_x16

            # --- Precompute B direct-load base soffsets (SGPRs) ---
            b_base_soffs = [
                f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(16 * c.k))
                for ni in range_constexpr(wn)
            ]
            ws_base_soffs = [
                f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(groups_total * 128))
                for ni in range_constexpr(wn)
            ]

            # --- Precompute B-first `sx` offsets (ONLY 1 VGPR per `mi`!) ---
            sx_voffs = []
            sx_counts = []
            for mi in range_constexpr(wm):
                m32 = f.uniform_i32(wave_m * i32(wm) + i32(mi))
                sub_rem = f.uniform_i32(rem_m - m32 * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                valid = (sub_rem > i32(0)) & (l32 < cnt)
                voff = (m32 * i32(32 * groups_total) + l32) * i32(4)
                sx_voffs.append(valid.select(voff, oob))
                sx_counts.append(cnt)

            def load_a(panel):
                return [
                    f.buf_load_v4i32(
                        a_buf,
                        a_ld_voffs[m32],
                        f.uniform_i32(panel * a_tile_counts[m32] * i32(128)),
                        0,
                    )
                    for m32 in range_constexpr(m32_cnt)
                ]

            def load_b(k64_abs):
                k_off = f.uniform_i32(k64_abs * i32(1024))
                return [
                    f.buf_load_v4i32(
                        b_buf,
                        lane_x16,
                        f.uniform_i32(b_base_soffs[ni] + k_off),
                        c.weight_cache,
                    )
                    for ni in range_constexpr(wn)
                ]

            def load_meta(g_abs):
                sx_l = [
                    f.buf_load_f32(
                        sx_buf,
                        sx_voffs[mi],
                        f.uniform_i32(g_abs * sx_counts[mi] * i32(4)),
                        0,
                    )
                    for mi in range_constexpr(wm)
                ]
                g_w_off = f.uniform_i32(g_abs * i32(128))
                ws_l = [
                    f.buf_load_i32(
                        ws_buf,
                        l32_x4,
                        f.uniform_i32(ws_base_soffs[ni] + g_w_off),
                        0,
                    )
                    for ni in range_constexpr(wn)
                ]
                return sx_l, ws_l

            def store_a_lds(stage_idx: int, va):
                s_base = f.uniform_i32(smem + i32(stage_idx * a_stage_bytes))
                wr_p = s_base + a_wr_base
                for m32 in range_constexpr(m32_cnt):
                    f.lds_store_v4i32(va[m32], wr_p, i32(m32 * 1024))

            zero_v16i = fx.as_ir_value(Vec.filled(16, 0, i32))
            zero_v16f = fx.as_ir_value(Vec.filled(16, 0.0, f32))

            def mfma_k64(stage_idx: int, k64_in_panel: int, vb, dots, is_first: bool):
                """Run 2 k32 steps (= 64 K cols) of B-first `v_mfma_i32_32x32x32_i8`.

                Streams `A` from `A_lds[stage_idx]` 1 `mi` ahead when `wn == 1` to
                keep operand VGPRs <= 8 while hiding LDS latency under 32-cycle MFMAs.
                """
                s_base = f.uniform_i32(smem + i32(stage_idx * a_stage_bytes))
                a_p = s_base + a_rd_base
                out_dots = list(dots)
                for step in range_constexpr(2):
                    k32 = k64_in_panel * 2 + step
                    first_k = is_first and (step == 0)
                    if const_expr(wn == 1):
                        v4 = Vec(vb[0])
                        b_op = f.unpack_u4_pair(v4[2 * step], v4[2 * step + 1])
                        a_cur = f.lds_load_v4i32(a_p, i32(k32 * m32_cnt * 1024))
                        for mi in range_constexpr(wm):
                            if const_expr(mi + 1 < wm):
                                a_nxt = f.lds_load_v4i32(
                                    a_p, i32((k32 * m32_cnt + mi + 1) * 1024)
                                )
                            c_in = zero_v16i if const_expr(first_k) else out_dots[mi]
                            out_dots[mi] = f.mfma32_i8(b_op, a_cur, c_in)
                            if const_expr(mi + 1 < wm):
                                a_cur = a_nxt
                    else:
                        v4_0 = Vec(vb[0])
                        b_ops = [f.unpack_u4_pair(v4_0[2 * step], v4_0[2 * step + 1])]
                        a_ops = [
                            f.lds_load_v4i32(a_p, i32((k32 * m32_cnt + mi) * 1024))
                            for mi in range_constexpr(wm)
                        ]
                        for ni in range_constexpr(1, wn):
                            v4_n = Vec(vb[ni])
                            b_ops.append(
                                f.unpack_u4_pair(v4_n[2 * step], v4_n[2 * step + 1])
                            )
                        for ni in range_constexpr(wn):
                            b_op = b_ops[ni]
                            for mi in range_constexpr(wm):
                                idx = mi * wn + ni
                                c_in = (
                                    zero_v16i if const_expr(first_k) else out_dots[idx]
                                )
                                out_dots[idx] = f.mfma32_i8(b_op, a_ops[mi], c_in)
                return out_dots

            def dequant_group(dots, sx_l, ws_l, acc):
                """Dequantize full 256-col `dots` ONCE -> FP32 `acc` (branchless, 0
                barriers!).
                """
                out_acc = list(acc)
                sx_pairs = [
                    f.pair_f32(sx_l[mi], sx_l[mi]) for mi in range_constexpr(wm)
                ]
                h_x16 = h * i32(16)
                for ni in range_constexpr(wn):
                    # Branchless 64-lane write: lanes 0..31 -> [0..127], 32..63 ->
                    # [128..255]
                    f.lds_store_i32(ws_l[ni], lds_ws_wave, lane_x4)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    # Process each of the 4 quads (4 adjacent columns per quad)
                    w_quads = [
                        Vec(f.lds_load_v4i32(lds_ws_wave, i32(q * 32) + h_x16))
                        for q in range_constexpr(4)
                    ]
                    ws_sc01, ws_sc23, ws_of01, ws_of23 = [], [], [], []
                    for q in range_constexpr(4):
                        wq = w_quads[q]
                        sc0, of0 = f.unpack_f16_pair(wq[0])
                        sc1, of1 = f.unpack_f16_pair(wq[1])
                        sc2, of2 = f.unpack_f16_pair(wq[2])
                        sc3, of3 = f.unpack_f16_pair(wq[3])
                        if const_expr(wrong_offset):
                            of0 = of1 = of2 = of3 = f32(0.0)
                        ws_sc01.append(f.pair_f32(sc0, sc1))
                        ws_sc23.append(f.pair_f32(sc2, sc3))
                        ws_of01.append(f.pair_f32(of0, of1))
                        ws_of23.append(f.pair_f32(of2, of3))

                    for mi in range_constexpr(wm):
                        idx = mi * wn + ni
                        dv = Vec(dots[idx])
                        av = Vec(out_acc[idx])
                        sx2 = sx_pairs[mi]
                        elems = []
                        for q in range_constexpr(4):
                            base = q * 4
                            p0 = f.pair_f32(
                                f.i32_to_f32(dv[base + 0]),
                                f.i32_to_f32(dv[base + 1]),
                            )
                            p1 = f.pair_f32(
                                f.i32_to_f32(dv[base + 2]),
                                f.i32_to_f32(dv[base + 3]),
                            )
                            t0 = f.fma2(ws_of01[q], sx2, p0)
                            t1 = f.fma2(ws_of23[q], sx2, p1)
                            n0 = Vec(
                                f.fma2(
                                    ws_sc01[q],
                                    t0,
                                    f.pair_f32(av[base + 0], av[base + 1]),
                                )
                            )
                            n1 = Vec(
                                f.fma2(
                                    ws_sc23[q],
                                    t1,
                                    f.pair_f32(av[base + 2], av[base + 3]),
                                )
                            )
                            elems.extend(
                                [f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])]
                            )
                        out_acc[idx] = fx.as_ir_value(Vec.from_elements(elems, f32))
                return out_acc

            def group_step(g_abs, has_next: bool, acc, va1, vb0, vb1):
                p_cur = f.uniform_i32(g_abs << i32(1))
                k64_cur = f.uniform_i32(g_abs << i32(2))

                # --- Panel 0 (k=0..127): read A_lds[0], write A_lds[1] ---
                sx_cur, ws_cur = load_meta(g_abs)
                vb2 = load_b(f.uniform_i32(k64_cur + i32(2)))
                if const_expr(has_next):
                    va_n0 = load_a(f.uniform_i32(p_cur + i32(2)))
                else:
                    va_n0 = va1

                fx.rocdl.sched_barrier(0)
                store_a_lds(1, va1)
                dots = mfma_k64(0, 0, vb0, [zero_v16i] * n_acc, True)
                vb3 = load_b(f.uniform_i32(k64_cur + i32(3)))
                fx.rocdl.sched_barrier(0)
                dots = mfma_k64(0, 1, vb1, dots, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # --- Panel 1 (k=128..255): read A_lds[1], write A_lds[0] ---
                if const_expr(has_next):
                    vb_n0 = load_b(f.uniform_i32(k64_cur + i32(4)))
                    va_n1 = load_a(f.uniform_i32(p_cur + i32(3)))
                else:
                    vb_n0, va_n1 = vb0, va1

                fx.rocdl.sched_barrier(0)
                if const_expr(has_next):
                    store_a_lds(0, va_n0)
                dots = mfma_k64(1, 0, vb2, dots, False)
                if const_expr(has_next):
                    vb_n1 = load_b(f.uniform_i32(k64_cur + i32(5)))
                else:
                    vb_n1 = vb1
                fx.rocdl.sched_barrier(0)
                dots = mfma_k64(1, 1, vb3, dots, False)
                fx.rocdl.sched_barrier(0)

                # Full-256-group dequantize ONCE (sx_cur & ws_cur issued 4 k64 steps
                # ago!)
                acc = dequant_group(dots, sx_cur, ws_cur, acc)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                return acc, va_n1, vb_n0, vb_n1

            # --- Prologue: load panel 0, panel 1, k64 0 & 1; stage panel 0 -> A_lds[0]
            # ---
            p0 = f.uniform_i32(g_base << i32(1))
            k64_0 = f.uniform_i32(g_base << i32(2))
            va0 = load_a(p0)
            vb0 = load_b(k64_0)
            va1 = load_a(f.uniform_i32(p0 + i32(1)))
            vb1 = load_b(f.uniform_i32(k64_0 + i32(1)))
            fx.rocdl.sched_barrier(0)
            store_a_lds(0, va0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            def _pack(acc_l, va_l, vb0_l, vb1_l):
                return [fx.as_ir_value(v) for v in (*acc_l, *va_l, *vb0_l, *vb1_l)]

            def _unpack(vals):
                off = 0
                acc_l = vals[off : off + n_acc]
                off += n_acc
                va_l = vals[off : off + m32_cnt]
                off += m32_cnt
                vb0_l = vals[off : off + wn]
                off += wn
                vb1_l = vals[off : off + wn]
                return acc_l, va_l, vb0_l, vb1_l

            idx_ty = f.IndexType.get()
            init_vals = _pack([zero_v16f] * n_acc, va1, vb0, vb1)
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
                c_acc, c_va, c_vb0, c_vb1 = _unpack(list(loop.inner_iter_args))
                c_acc, c_va, c_vb0, c_vb1 = group_step(
                    f.uniform_i32(g_base + iv), True, c_acc, c_va, c_vb0, c_vb1
                )
                scf.YieldOp(_pack(c_acc, c_va, c_vb0, c_vb1))

            c_acc, c_va, c_vb0, c_vb1 = _unpack(list(loop.results))
            # Final group drain (ends with s_barrier so all A_lds is free for CShuffle!)
            c_acc, _, _, _ = group_step(
                f.uniform_i32(g_base + i32(groups_local - 1)),
                False,
                c_acc,
                c_va,
                c_vb0,
                c_vb1,
            )

            # --- Epilogue: Per-wave LDS CShuffle (reuses freed A_lds, 0 extra barriers)
            #     -> 16-byte coalesced `buffer_store_dwordx4`! ---
            if const_expr(c.sk == 1):
                xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
                y_buf = f.make_rsrc(
                    p_y + i64(row0) * i64(n_cols) * i64(2),
                    tile_m_live * n_cols * i32(2),
                )
                lds_c = f.uniform_i32(smem + wave * i32(2048))
                c_r16 = lane.shrui(i32(2))  # 0..15
                c_q = lane & i32(3)  # 0..3 (8 BF16 cols = 16 B)
                l32_mod4 = l32 & i32(3)
                h_x8 = h * i32(8)
                l32_x64 = l32 * i32(64)

                for mi in range_constexpr(wm):
                    m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
                    row_scale = f.buf_load_f32(xs_buf, (m_base + l32) * i32(4), 0, 0)
                    for ni in range_constexpr(wn):
                        n_base = f.uniform_i32(
                            col0 + (wave_n * i32(wn) + i32(ni)) * i32(32)
                        )
                        av = Vec(c_acc[mi * wn + ni])
                        for q in range_constexpr(4):
                            base = q * 4
                            w0 = f.pk_bf16(
                                f32(av[base + 0]) * row_scale,
                                f32(av[base + 1]) * row_scale,
                            )
                            w1 = f.pk_bf16(
                                f32(av[base + 2]) * row_scale,
                                f32(av[base + 3]) * row_scale,
                            )
                            q_swz = i32(q) ^ l32_mod4
                            f.lds_store_v2i32(
                                Vec.from_elements([w0, w1], i32),
                                lds_c,
                                l32_x64 + q_swz * i32(16) + h_x8,
                            )
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        for rh in range_constexpr(2):
                            r_in32 = i32(rh * 16) + c_r16
                            r_loc = m_base + r_in32
                            q_swz_r = c_q ^ (r_in32 & i32(3))
                            v4 = f.lds_load_v4i32(
                                lds_c, r_in32 * i32(64) + q_swz_r * i32(16)
                            )
                            col_abs = n_base + c_q * i32(8)
                            if (r_loc < tile_m_live) & (col_abs < n_cols):
                                f.buf_store_v4i32(
                                    v4, y_buf, (r_loc * n_cols + col_abs) * i32(2)
                                )
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
            else:
                # Split-K > 1: FP32 partials [sk, M, N], 4 KiB/wave CShuffle -> 16B
                # stores!
                split_base = (
                    i64(split_id) * i64(m_rows) * i64(n_cols) + i64(row0) * i64(n_cols)
                ) * i64(4)
                part_buf = f.make_rsrc(p_y + split_base, tile_m_live * n_cols * i32(4))
                lds_c = f.uniform_i32(smem + wave * i32(4096))
                c_r8 = lane.shrui(i32(3))  # 0..7
                c_c8 = lane & i32(7)  # 0..7 (4 FP32 cols = 16 B)
                l32_mod8 = l32 & i32(7)
                l32_x128 = l32 * i32(128)

                for mi in range_constexpr(wm):
                    m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
                    for ni in range_constexpr(wn):
                        n_base = f.uniform_i32(
                            col0 + (wave_n * i32(wn) + i32(ni)) * i32(32)
                        )
                        av = Vec(c_acc[mi * wn + ni])
                        for q in range_constexpr(4):
                            base = q * 4
                            v4 = Vec.from_elements(
                                [
                                    f32(av[base + 0]).bitcast(i32),
                                    f32(av[base + 1]).bitcast(i32),
                                    f32(av[base + 2]).bitcast(i32),
                                    f32(av[base + 3]).bitcast(i32),
                                ],
                                i32,
                            )
                            c8_swz = (i32(q * 2) + h) ^ l32_mod8
                            f.lds_store_v4i32(v4, lds_c, l32_x128 + c8_swz * i32(16))
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        for rh in range_constexpr(4):
                            r_in32 = i32(rh * 8) + c_r8
                            r_loc = m_base + r_in32
                            c8_swz_r = c_c8 ^ (r_in32 & i32(7))
                            v4 = f.lds_load_v4i32(
                                lds_c, r_in32 * i32(128) + c8_swz_r * i32(16)
                            )
                            col_abs = n_base + c_c8 * i32(4)
                            if (r_loc < tile_m_live) & (col_abs < n_cols):
                                f.buf_store_v4i32(
                                    v4, part_buf, (r_loc * n_cols + col_abs) * i32(4)
                                )
                        fx.rocdl.s_waitcnt(lgkmcnt=0)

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


# ---------------------------------------------------------------------------
# Family V2-1B: 4-Wave Direct-B + A-LDS Fused `gate_up + SiLU*up + Peaks`
# ---------------------------------------------------------------------------


@functools.cache
def build_v2_fused_swiglu_4w(
    c: V2SwigluConfig,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    """Build 4-wave B-first Direct-B + A-LDS fused `gate_up + SiLU*up + peaks`.

    * `A` is reused 8x (4 waves x gate/up) through a tiny 16-32 KiB 2-stage LDS
      ring (vs 96 KiB in V1 -> 2 WGs/CU!).
    * `B_gate` and `B_up` stream directly global -> VGPRs (0 B LDS!).
    * Full-256-group INT32 accumulation for BOTH gate and up (dequant ONCE/256 cols).
    * B-first epilogue: ONE `permlane32_swap` + `maxnum_f32` per `m32` tile for
      exact 32-col row peaks, and per-wave CShuffle -> 16B coalesced `h` stores!
    """
    assert c.mw * c.nw == 4
    assert c.bm % (c.mw * 32) == 0 and c.bn_half // c.nw == 32
    assert c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, scf = f.arith, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm = c.wm  # wn_half == 1 always (32 gate cols + 32 up cols per wave)
    m32_cnt = c.bm // 32
    b_n32_half = c.bn_half // 32

    a_stage_bytes = c.bm * _BLOCK_K
    ws_scratch_off = 2 * a_stage_bytes
    ws_scratch_bytes = (
        4 * 256
    )  # 1024 B (256 B/wave, branchless 64-lane write, reused for gate/up)
    smem_bytes = ws_scratch_off + ws_scratch_bytes

    mut_tag = ""
    if inject_race:
        mut_tag += "_race"
    if drop_silu:
        mut_tag += "_dropsilu"
    name = f"glimmer_mi355x_int4_v2_swiglu_{c.tag}{mut_tag}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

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
        wave = f.uniform_i32(tid.shrui(i32(6)))  # 0..3
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))  # 0 or 1
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)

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
            wave_n32_g = f.uniform_i32(b_n32_base + wave_n)
            wave_n32_u = f.uniform_i32(wave_n32_g + half_n32_total)

            a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
            sx_buf = f.make_rsrc(
                p_sx + i64(row0) * i64(groups_total * 4),
                tile_m_live * i32(groups_total * 4),
            )
            # Wave-rebased B_gate & B_up descriptors (each wave owns 1 n32 slice!)
            bg_buf = f.make_rsrc(p_qw + i64(wave_n32_g) * i64(16 * c.k), i32(16 * c.k))
            bu_buf = f.make_rsrc(p_qw + i64(wave_n32_u) * i64(16 * c.k), i32(16 * c.k))
            wsg_buf = f.make_rsrc(
                p_ws + i64(wave_n32_g) * i64(groups_total * 128),
                i32(groups_total * 128),
            )
            wsu_buf = f.make_rsrc(
                p_ws + i64(wave_n32_u) * i64(groups_total * 128),
                i32(groups_total * 128),
            )

            smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
            lds_ws_wave = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(256))
            oob = i32(_OOB_SENTINEL)

            a_ld_voffs = []
            a_tile_counts = []
            for m32 in range_constexpr(m32_cnt):
                sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
                sub_valid = sub_rem > i32(0)
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
                a_ld_voffs.append(sub_valid.select(voff, oob))
                a_tile_counts.append(cnt)

            a_wr_base = f.uniform_i32(wave * i32(m32_cnt * 1024)) + lane_x16
            a_rd_base = f.uniform_i32(wave_m * i32(wm * 1024)) + lane_x16

            sx_voffs = []
            sx_counts = []
            for mi in range_constexpr(wm):
                m32 = f.uniform_i32(wave_m * i32(wm) + i32(mi))
                sub_rem = f.uniform_i32(rem_m - m32 * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                valid = (sub_rem > i32(0)) & (l32 < cnt)
                voff = (m32 * i32(32 * groups_total) + l32) * i32(4)
                sx_voffs.append(valid.select(voff, oob))
                sx_counts.append(cnt)

            def load_a(panel):
                return [
                    f.buf_load_v4i32(
                        a_buf,
                        a_ld_voffs[m32],
                        f.uniform_i32(panel * a_tile_counts[m32] * i32(128)),
                        0,
                    )
                    for m32 in range_constexpr(m32_cnt)
                ]

            def load_b_pair(k64_abs):
                k_off = f.uniform_i32(k64_abs * i32(1024))
                return (
                    f.buf_load_v4i32(bg_buf, lane_x16, k_off, c.weight_cache),
                    f.buf_load_v4i32(bu_buf, lane_x16, k_off, c.weight_cache),
                )

            def load_meta(g_abs):
                sx_l = [
                    f.buf_load_f32(
                        sx_buf,
                        sx_voffs[mi],
                        f.uniform_i32(g_abs * sx_counts[mi] * i32(4)),
                        0,
                    )
                    for mi in range_constexpr(wm)
                ]
                g_off = f.uniform_i32(g_abs * i32(128))
                wsg = f.buf_load_i32(wsg_buf, l32_x4, g_off, 0)
                wsu = f.buf_load_i32(wsu_buf, l32_x4, g_off, 0)
                return sx_l, wsg, wsu

            def store_a_lds(stage_idx: int, va):
                s_base = f.uniform_i32(smem + i32(stage_idx * a_stage_bytes))
                wr_p = s_base + a_wr_base
                for m32 in range_constexpr(m32_cnt):
                    f.lds_store_v4i32(va[m32], wr_p, i32(m32 * 1024))

            zero_v16i = fx.as_ir_value(Vec.filled(16, 0, i32))
            zero_v16f = fx.as_ir_value(Vec.filled(16, 0.0, f32))

            def mfma_k64_pair(
                stage_idx: int, k64_in_panel: int, vbg, vbu, dg, du, is_first: bool
            ):
                s_base = f.uniform_i32(smem + i32(stage_idx * a_stage_bytes))
                a_p = s_base + a_rd_base
                out_dg = list(dg)
                out_du = list(du)
                vg = Vec(vbg)
                vu = Vec(vbu)
                for step in range_constexpr(2):
                    k32 = k64_in_panel * 2 + step
                    first_k = is_first and (step == 0)
                    bg_op = f.unpack_u4_pair(vg[2 * step], vg[2 * step + 1])
                    a_ops = [
                        f.lds_load_v4i32(a_p, i32((k32 * m32_cnt + mi) * 1024))
                        for mi in range_constexpr(wm)
                    ]
                    bu_op = f.unpack_u4_pair(vu[2 * step], vu[2 * step + 1])
                    for mi in range_constexpr(wm):
                        c_in = zero_v16i if const_expr(first_k) else out_dg[mi]
                        out_dg[mi] = f.mfma32_i8(bg_op, a_ops[mi], c_in)
                    for mi in range_constexpr(wm):
                        c_in = zero_v16i if const_expr(first_k) else out_du[mi]
                        out_du[mi] = f.mfma32_i8(bu_op, a_ops[mi], c_in)
                return out_dg, out_du

            def dequant_half(dots, sx_pairs, ws_word, acc):
                out_acc = list(acc)
                h_x16 = h * i32(16)
                f.lds_store_i32(ws_word, lds_ws_wave, lane_x4)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                w_quads = [
                    Vec(f.lds_load_v4i32(lds_ws_wave, i32(q * 32) + h_x16))
                    for q in range_constexpr(4)
                ]
                ws_sc01, ws_sc23, ws_of01, ws_of23 = [], [], [], []
                for q in range_constexpr(4):
                    wq = w_quads[q]
                    sc0, of0 = f.unpack_f16_pair(wq[0])
                    sc1, of1 = f.unpack_f16_pair(wq[1])
                    sc2, of2 = f.unpack_f16_pair(wq[2])
                    sc3, of3 = f.unpack_f16_pair(wq[3])
                    ws_sc01.append(f.pair_f32(sc0, sc1))
                    ws_sc23.append(f.pair_f32(sc2, sc3))
                    ws_of01.append(f.pair_f32(of0, of1))
                    ws_of23.append(f.pair_f32(of2, of3))

                for mi in range_constexpr(wm):
                    dv = Vec(dots[mi])
                    av = Vec(out_acc[mi])
                    sx2 = sx_pairs[mi]
                    elems = []
                    for q in range_constexpr(4):
                        base = q * 4
                        p0 = f.pair_f32(
                            f.i32_to_f32(dv[base + 0]),
                            f.i32_to_f32(dv[base + 1]),
                        )
                        p1 = f.pair_f32(
                            f.i32_to_f32(dv[base + 2]),
                            f.i32_to_f32(dv[base + 3]),
                        )
                        t0 = f.fma2(ws_of01[q], sx2, p0)
                        t1 = f.fma2(ws_of23[q], sx2, p1)
                        n0 = Vec(
                            f.fma2(
                                ws_sc01[q], t0, f.pair_f32(av[base + 0], av[base + 1])
                            )
                        )
                        n1 = Vec(
                            f.fma2(
                                ws_sc23[q], t1, f.pair_f32(av[base + 2], av[base + 3])
                            )
                        )
                        elems.extend([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])])
                    out_acc[mi] = fx.as_ir_value(Vec.from_elements(elems, f32))
                return out_acc

            def group_step(g_abs, has_next: bool, ag, au, va1, vbg0, vbu0, vbg1, vbu1):
                p_cur = f.uniform_i32(g_abs << i32(1))
                k64_cur = f.uniform_i32(g_abs << i32(2))

                # --- Panel 0 (k=0..127) ---
                sx_cur, wsg_cur, wsu_cur = load_meta(g_abs)
                vbg2, vbu2 = load_b_pair(f.uniform_i32(k64_cur + i32(2)))
                if const_expr(has_next):
                    va_n0 = load_a(f.uniform_i32(p_cur + i32(2)))
                else:
                    va_n0 = va1

                fx.rocdl.sched_barrier(0)
                store_a_lds(1, va1)
                dg, du = mfma_k64_pair(
                    0, 0, vbg0, vbu0, [zero_v16i] * wm, [zero_v16i] * wm, True
                )
                vbg3, vbu3 = load_b_pair(f.uniform_i32(k64_cur + i32(3)))
                fx.rocdl.sched_barrier(0)
                dg, du = mfma_k64_pair(0, 1, vbg1, vbu1, dg, du, False)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # --- Panel 1 (k=128..255) ---
                if const_expr(has_next):
                    vbg_n0, vbu_n0 = load_b_pair(f.uniform_i32(k64_cur + i32(4)))
                    va_n1 = load_a(f.uniform_i32(p_cur + i32(3)))
                else:
                    vbg_n0, vbu_n0, va_n1 = vbg0, vbu0, va1

                fx.rocdl.sched_barrier(0)
                if const_expr(has_next):
                    store_a_lds(0, va_n0)
                dg, du = mfma_k64_pair(1, 0, vbg2, vbu2, dg, du, False)
                if const_expr(has_next):
                    vbg_n1, vbu_n1 = load_b_pair(f.uniform_i32(k64_cur + i32(5)))
                else:
                    vbg_n1, vbu_n1 = vbg1, vbu1
                fx.rocdl.sched_barrier(0)
                dg, du = mfma_k64_pair(1, 1, vbg3, vbu3, dg, du, False)
                fx.rocdl.sched_barrier(0)

                sx_pairs = [
                    f.pair_f32(sx_cur[mi], sx_cur[mi]) for mi in range_constexpr(wm)
                ]
                ag = dequant_half(dg, sx_pairs, wsg_cur, ag)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                au = dequant_half(du, sx_pairs, wsu_cur, au)
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                return ag, au, va_n1, vbg_n0, vbu_n0, vbg_n1, vbu_n1

            # --- Prologue ---
            va0 = load_a(i32(0))
            vbg0, vbu0 = load_b_pair(i32(0))
            va1 = load_a(i32(1))
            vbg1, vbu1 = load_b_pair(i32(1))
            fx.rocdl.sched_barrier(0)
            store_a_lds(0, va0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            def _pack(ag_l, au_l, va_l, g0, u0, g1, u1):
                return [
                    fx.as_ir_value(v) for v in (*ag_l, *au_l, *va_l, g0, u0, g1, u1)
                ]

            def _unpack(vals):
                off = 0
                ag_l = vals[off : off + wm]
                off += wm
                au_l = vals[off : off + wm]
                off += wm
                va_l = vals[off : off + m32_cnt]
                off += m32_cnt
                return (
                    ag_l,
                    au_l,
                    va_l,
                    vals[off],
                    vals[off + 1],
                    vals[off + 2],
                    vals[off + 3],
                )

            idx_ty = f.IndexType.get()
            init_vals = _pack(
                [zero_v16f] * wm, [zero_v16f] * wm, va1, vbg0, vbu0, vbg1, vbu1
            )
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
                cag, cau, cva, cg0, cu0, cg1, cu1 = _unpack(list(loop.inner_iter_args))
                cag, cau, cva, cg0, cu0, cg1, cu1 = group_step(
                    iv, True, cag, cau, cva, cg0, cu0, cg1, cu1
                )
                scf.YieldOp(_pack(cag, cau, cva, cg0, cu0, cg1, cu1))

            cag, cau, cva, cg0, cu0, cg1, cu1 = _unpack(list(loop.results))
            cag, cau, _, _, _, _, _ = group_step(
                i32(groups_total - 1), False, cag, cau, cva, cg0, cu0, cg1, cu1
            )

            # --- Epilogue: Exact BF16 SiLU*up + 1-op permlane32 peak + CShuffle 16B h
            # ---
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
            lds_c = f.uniform_i32(smem + wave * i32(2048))
            n_base = f.uniform_i32(col0 + wave_n * i32(32))
            c_r16 = lane.shrui(i32(2))
            c_q = lane & i32(3)
            l32_mod4 = l32 & i32(3)
            h_x8 = h * i32(8)
            l32_x64 = l32 * i32(64)
            is_upper32 = lane >= i32(32)
            is_lo32 = h == i32(0)

            for mi in range_constexpr(wm):
                m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
                row_scale = f.buf_load_f32(xs_buf, (m_base + l32) * i32(4), 0, 0)
                gv = Vec(cag[mi])
                uv = Vec(cau[mi])
                row_peak = f32(0.0)

                for q in range_constexpr(4):
                    base = q * 4
                    h_vals = []
                    for e in range_constexpr(4):
                        g_f32 = f32(gv[base + e]) * row_scale
                        u_f32 = f32(uv[base + e]) * row_scale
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
                        h_vals.append(silu_f32 * u_bf16_f32)
                    w0 = f.pk_bf16(h_vals[0], h_vals[1])
                    w1 = f.pk_bf16(h_vals[2], h_vals[3])
                    # Exact peak from BF16-rounded h values (matches unfused
                    # bit-for-bit!)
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
                    q_swz = i32(q) ^ l32_mod4
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        lds_c,
                        l32_x64 + q_swz * i32(16) + h_x8,
                    )

                # Reduce peak across h=0 & h=1 (all 32 cols of row l32) in ONE op!
                pk_other = f.permlane32_swap_i32(
                    row_peak.bitcast(i32), is_upper32
                ).bitcast(f32)
                pk_full = f.maxnum_f32(row_peak, pk_other)
                r_row = m_base + l32
                if is_lo32 & (r_row < tile_m_live):
                    f.buf_store_f32(
                        pk_full, peaks_buf, (r_row * n_peaks + peak_col) * i32(4)
                    )

                fx.rocdl.s_waitcnt(lgkmcnt=0)
                for rh in range_constexpr(2):
                    r_in32 = i32(rh * 16) + c_r16
                    r_loc = m_base + r_in32
                    q_swz_r = c_q ^ (r_in32 & i32(3))
                    v4 = f.lds_load_v4i32(lds_c, r_in32 * i32(64) + q_swz_r * i32(16))
                    col_abs = n_base + c_q * i32(8)
                    if (r_loc < tile_m_live) & (col_abs < n_half):
                        f.buf_store_v4i32(
                            v4, h_buf, (r_loc * n_half + col_abs) * i32(2)
                        )
                fx.rocdl.s_waitcnt(lgkmcnt=0)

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


# ---------------------------------------------------------------------------
# Public Runtime Entrypoints & Warmup
# ---------------------------------------------------------------------------


def int4_highm_i8_v2_w4a8(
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
    """Run Family V2-1A 4-wave Direct-B + A-LDS W4A8/I8 GEMM."""
    m, k = qx.shape
    n = ws.shape[0]
    if y is None:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    tname = tile_name or select_v2_gemm_tile(m, n, k)
    if tname is None:
        raise ValueError(f"No Int4HighM I8 V2 GEMM tile for M={m}, N={n}, K={k}")
    bm, bn, mw, nw, sk, swizzle, wc, pipe = V2_STANDALONE_TILES[tname]
    if pipe.startswith("s3"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_s3_gfx950_flydsl import (
            int4_highm_i8_s3_w4a8,
        )

        return int4_highm_i8_s3_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws,
            y=y,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            wrong_offset=wrong_offset,
        )
    if pipe.startswith("d4"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            int4_highm_i8_d4_w4a8,
        )

        return int4_highm_i8_d4_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws,
            y=y,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            wrong_offset=wrong_offset,
        )
    if pipe.startswith("d11"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d11_gfx950_flydsl import (
            int4_highm_i8_d11_w4a8,
        )

        return int4_highm_i8_d11_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws,
            y=y,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            wrong_offset=wrong_offset,
        )
    if pipe.startswith("d12"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d12_gfx950_flydsl import (
            int4_highm_i8_d12_w4a8,
        )

        return int4_highm_i8_d12_w4a8(
            qx,
            xs,
            sx,
            qw,
            ws,
            y=y,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            wrong_offset=wrong_offset,
        )
    cfg = V2GemmConfig(
        k=k,
        bm=bm,
        bn=bn,
        mw=mw,
        nw=nw,
        sk=sk,
        swizzle=swizzle,
        weight_cache=wc,
        pipe=pipe,
    )
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = n // bn
    if pipe == "d1":
        grid_x = (-(-n_blocks // _XCDS) * _XCDS if swizzle else n_blocks) * m_blocks
        launcher = build_v2_gemm_4w(
            cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
        )
    elif pipe == "pp8":
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d2_gfx950_flydsl import (
            build_v2_d2_gemm_pp8,
        )

        grid_x = m_blocks * n_blocks
        launcher = build_v2_d2_gemm_pp8(
            cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
        )
    elif pipe == "s2":
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d2_gfx950_flydsl import (
            build_v2_d2_gemm_s2,
        )

        grid_x = m_blocks * n_blocks
        launcher = build_v2_d2_gemm_s2(
            cfg, preload=use_pre, inject_race=inject_race, wrong_offset=wrong_offset
        )
    else:
        raise ValueError(f"Unknown V2 GEMM pipe={pipe!r} for tile={tname!r}")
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


def int4_highm_i8_v2_fused_swiglu_quant(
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
    """Run Family V2-1B 4-wave Direct-B fused `gate_up + SiLU*up + INT8 Quant`."""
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
    tname = tile_name or select_v2_fused_swiglu_tile(m, n_half, k)
    if tname is None:
        raise ValueError(
            f"No Int4HighM I8 V2 fused SwiGLU tile for M={m}, N={n}, K={k}"
        )
    bm, bn_h, mw, nw, swizzle, wc, pipe = V2_FUSED_SWIGLU_TILES[tname]
    if pipe.startswith("s3"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_s3_gfx950_flydsl import (
            int4_highm_i8_s3_fused_swiglu_quant,
        )

        return int4_highm_i8_s3_fused_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            drop_silu=drop_silu,
        )
    if pipe.startswith("d4"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            int4_highm_i8_d4_fused_swiglu_quant,
        )

        return int4_highm_i8_d4_fused_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            drop_silu=drop_silu,
        )
    if pipe.startswith("d11"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d11_gfx950_flydsl import (
            int4_highm_i8_d11_fused_swiglu_quant,
        )

        return int4_highm_i8_d11_fused_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            drop_silu=drop_silu,
        )
    if pipe.startswith("d12"):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d12_gfx950_flydsl import (
            int4_highm_i8_d12_fused_swiglu_quant,
        )

        return int4_highm_i8_d12_fused_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            tile_name=tname,
            preload=preload,
            inject_race=inject_race,
            drop_silu=drop_silu,
        )
    cfg = V2SwigluConfig(
        k=k,
        bm=bm,
        bn_half=bn_h,
        mw=mw,
        nw=nw,
        swizzle=swizzle,
        weight_cache=wc,
        pipe=pipe,
    )
    use_pre = preload_enabled() if preload is None else preload
    m_blocks = -(-m // bm)
    n_blocks = n_half // bn_h

    n_peaks = n_half // 32
    h = qx.new_empty((m, n_half), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, n_peaks), dtype=torch.float32)
    lut = silu_bf16_table(qx.device)

    if pipe == "d1":
        grid_x = (-(-n_blocks // _XCDS) * _XCDS if swizzle else n_blocks) * m_blocks
        sw_launcher = build_v2_fused_swiglu_4w(
            cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
        )
    elif pipe == "pp8":
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d2_gfx950_flydsl import (
            build_v2_d2_fused_swiglu_pp8,
        )

        grid_x = m_blocks * n_blocks
        sw_launcher = build_v2_d2_fused_swiglu_pp8(
            cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
        )
    elif pipe == "s2":
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d2_gfx950_flydsl import (
            build_v2_d2_fused_swiglu_s2,
        )

        grid_x = m_blocks * n_blocks
        sw_launcher = build_v2_d2_fused_swiglu_s2(
            cfg, preload=use_pre, inject_race=inject_race, drop_silu=drop_silu
        )
    else:
        raise ValueError(f"Unknown V2 SwiGLU pipe={pipe!r} for tile={tname!r}")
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

    if (
        m >= 1024
        and os.getenv("VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ", "0") == "1"
    ):
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            peak_quant_highm_v2,
        )

        return peak_quant_highm_v2(h, peaks, preload=use_pre)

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


def prebind_v2_sidecars(qw: torch.Tensor, ws: torch.Tensor, n: int, k: int) -> None:
    """Pre-expand only the single-layout INT8 / BF16x2 `C` sidecars needed by
    the active V2 spec for shape `(n, k)` at weight-load time (0 ms on first
    prefill, ~0 bytes when default `s2` / `d4u4` is active!)."""
    if not supports_v2_int4_highm_i8(n, k):
        return
    pipes: set[str] = set()
    for m in (192, 256, 320, 384, 512, 1024, 2048, 8192):
        t = select_v2_gemm_tile(m, n, k)
        if t is not None:
            pipes.add(tile_pipe(t))
        if (n, k) in ((39936, 6656), (19968, 6656)):
            st = select_v2_fused_swiglu_tile(m, n // 2, k)
            if st is not None:
                pipes.add(tile_pipe(st))
    need_lds = any(
        p in ("s3i8_lds", "d4i8_lds", "d11i8_lds", "d12i8_lds") for p in pipes
    )
    need_dir = any(p in ("s3i8_dir", "d4i8_dir") for p in pipes)
    need_c = any(p.startswith(("d4", "d11", "d12")) for p in pipes)
    if not (need_lds or need_dir or need_c):
        return
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
        get_c_bf16x2,
        get_centered_i8_single,
    )

    if need_lds:
        get_centered_i8_single(qw, b_lds=True)
    if need_dir:
        get_centered_i8_single(qw, b_lds=False)
    if need_c:
        get_c_bf16x2(ws)


def warm_up_int4_highm_i8_v2(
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
    """Precompile reachable High-M INT4/I8 V2 GEMM + fused SwiGLU kernels."""
    use_pre = preload_enabled()
    compiled_gemm: set[tuple[str, int]] = set()
    compiled_sw: set[tuple[str, int]] = set()
    compiled_red: set[int] = set()
    compiled_pq: set[int] = set()

    for n, k in shapes:
        if not supports_v2_int4_highm_i8(n, k):
            continue
        for m in m_buckets:
            tname = select_v2_gemm_tile(m, n, k)
            if tname is not None and (tname, k) not in compiled_gemm:
                bm, bn, mw, nw, sk, swizzle, wc, _ = V2_STANDALONE_TILES[tname]
                qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                xs = torch.ones((64,), dtype=torch.float32, device=device)
                sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                qw = torch.zeros((bn, k // 2), dtype=torch.uint8, device=device)
                ws = torch.zeros(
                    (bn, k // GROUP, 2), dtype=torch.float16, device=device
                )
                int4_highm_i8_v2_w4a8(
                    qx, xs, sx, qw, ws, tile_name=tname, preload=use_pre
                )
                compiled_gemm.add((tname, k))
                if sk > 1:
                    compiled_red.add(sk)
            if (n, k) in ((39936, 6656), (19968, 6656)):
                half_n = n // 2
                stname = select_v2_fused_swiglu_tile(m, half_n, k)
                if stname is not None and (stname, k) not in compiled_sw:
                    bm, bn_h, mw, nw, swizzle, wc, _ = V2_FUSED_SWIGLU_TILES[stname]
                    dummy_h = math.lcm(bn_h, GROUP)
                    qx = torch.zeros((64, k), dtype=torch.int8, device=device)
                    xs = torch.ones((64,), dtype=torch.float32, device=device)
                    sx = torch.zeros((64, k // GROUP), dtype=torch.int32, device=device)
                    qw = torch.zeros(
                        (2 * dummy_h, k // 2), dtype=torch.uint8, device=device
                    )
                    ws = torch.zeros(
                        (2 * dummy_h, k // GROUP, 2), dtype=torch.float16, device=device
                    )
                    int4_highm_i8_v2_fused_swiglu_quant(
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
                    need_v2_pq = os.getenv(
                        "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ", "0"
                    ) == "1" or any(
                        tile_pipe(st).startswith(("d4", "d11", "d12"))
                        for st, _ in compiled_sw
                    )
                    if need_v2_pq:
                        from . import int4_highm_i8_v2_d4_gfx950_flydsl as d4

                        seen_kc: set[int] = set()
                        for mb in m_buckets:
                            kc = d4.select_peak_quant_v2_chunks(mb, half_n // GROUP)
                            if kc not in seen_kc:
                                d4.peak_quant_highm_v2(
                                    h_buf, p_buf, k_chunks=kc, preload=use_pre
                                )
                                seen_kc.add(kc)
                    compiled_pq.add(half_n)
    return len(compiled_gemm) + len(compiled_sw) + len(compiled_red) + len(compiled_pq)
