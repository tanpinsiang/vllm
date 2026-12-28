# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verified single-switch preset resolver for Muse Glimmer 1.5 ROCm stacks.

Setting `VLLM_ROCM_GLIMMER_PRESET=<name>` fills *only* unset environment
variables with the campaign-verified winning stack for that chip and weight
class. Any environment variable explicitly set by the caller always takes
precedence over the preset. When `VLLM_ROCM_GLIMMER_PRESET` is empty or
unset, behavior is 100% unchanged (all Glimmer/RDNA switches stay default-OFF).

Zero-exception policy (Train 3):
  * FP8 / MXFP8 attention and drafter paths are strictly excluded
    (`mi355x_fp4` is MLP-only MXFP4 with BF16 attention and drafter).
  * Dead / losing experimental switches are never enabled by any preset.
  * This module intentionally imports only the Python standard library so
    `vllm.envs` can load it cleanly at startup with zero circular imports.
"""

from __future__ import annotations

import logging
import os
from collections.abc import MutableMapping
from pathlib import Path

logger = logging.getLogger(__name__)

_AMD_DIR = Path(__file__).resolve().parent
_BUNDLED_A4W4_CSV = _AMD_DIR / "a4w4_glimmer_tuned_v4.csv"
_BUNDLED_BF16_CSV = _AMD_DIR / "glimmer_bf16_v3_plus_2rows.csv"
_BUNDLED_FP4_BF16_CSV = _AMD_DIR / "bf16_glimmer_tuned_conv1664.csv"


def _mi355x_fp4_preset() -> dict[str, str]:
    preset: dict[str, str] = {
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1",
        "HIP_FORCE_DEV_KERNARG": "1",
        "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME": "1",
        "VLLM_GLIMMER_SAMPLED_TREE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE": "ze",
        "VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA": "0.25",
        "VLLM_GLIMMER_TREE_DRAFT": "1",
        "VLLM_GLIMMER_TREE_DRAFT_SINGLETON": "1",
        "VLLM_ROCM_AITER_MXFP4_ASM_ONLY": "1",
        "VLLM_ROCM_GLIMMER_BATCHED_COMPACT": "1",
        "VLLM_ROCM_GLIMMER_BATCH_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_CDNA_DRAFTER_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_AITER_TOPK": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_FUSED_KV_ONLY": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_TRITON_3D_ATTN": "1",
        "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FUSED_SILU_MXFP4_QUANT": "1",
        "VLLM_ROCM_GLIMMER_FUSE_QK_CACHE": "1",
        "VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_ATTN": "1",
        "VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_MIN_BATCH": "96",
        "VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_MIN_SEQ": "32768",
        "VLLM_ROCM_GLIMMER_KARG_PRELOAD": "1",
        "VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE": "1",
        "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH": "0",
        "VLLM_ROCM_GLIMMER_MI355X_DOWN_M16_V2": "1",
        "VLLM_ROCM_GLIMMER_MI355X_EXACT_TOPK16": "1",
        "VLLM_ROCM_GLIMMER_MI355X_FP4_DECODE_NORM": "1",
        "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_LARGEM_SPEC": (
            "6656x19968=off;39936x6656=off;"
            "33-64:6656x19968=64x64_1x4w_s3_sk4"
        ),
        "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_M16": "1",
        "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V2": "1",
        "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3": "1",
        "VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16": "1",
        "VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC": (
            "+32=nh32_w1x2_la_c2"
        ),
        "VLLM_ROCM_GLIMMER_MI355X_FUSED_SANDWICH_MXFP4_V2": "1",
        "VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4": "1",
        "VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM": "1",
        "VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28": "1",
        "VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE": "1",
        "VLLM_ROCM_GLIMMER_NVFP4_BF16_CACHE": "1",
        "VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M": "65",
        "VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM": "1",
        "VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_MODE": "cold",
        "VLLM_ROCM_GLIMMER_NVFP4_MIDM_SPEC": (
            "min_m=64;max_m=256;256x6656x4096=64x64_1x4w_s2"
        ),
        "VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1": "1",
        "VLLM_ROCM_GLIMMER_ROWWISE_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_ROW_ATTN": "1",
        "VLLM_ROCM_GLIMMER_ROW_ATTN_FUSED_GATE": "1",
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV": "1",
        "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_32K": "256",
        "VLLM_ROCM_GLIMMER_WARMUP_MIXED": "1",
        "VLLM_ROCM_USE_AITER": "1",
        "VLLM_ROCM_USE_AITER_RMSNORM": "0",
    }
    if _BUNDLED_A4W4_CSV.is_file():
        preset["AITER_CONFIG_GEMM_A4W4"] = str(_BUNDLED_A4W4_CSV)
    if _BUNDLED_FP4_BF16_CSV.is_file():
        preset["AITER_CONFIG_GEMM_BF16"] = str(_BUNDLED_FP4_BF16_CSV)
    return preset


def _mi355x_bf16_preset() -> dict[str, str]:
    preset: dict[str, str] = {
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1",
        "HIP_FORCE_DEV_KERNARG": "1",
        "VLLM_GLIMMER_SAMPLED_TREE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE": "ze",
        "VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA": "0.25",
        "VLLM_GLIMMER_TREE_DRAFT": "1",
        "VLLM_GLIMMER_TREE_DRAFT_SINGLETON": "1",
        "VLLM_ROCM_GLIMMER_BATCHED_COMPACT": "1",
        "VLLM_ROCM_GLIMMER_BATCH_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_BF16_AITER_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_BF16_MATCH_VERIFY_ROWS": "1",
        "VLLM_ROCM_GLIMMER_CDNA_DRAFTER_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_AITER_TOPK": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR": "1",
        "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FUSE_QK_CACHE": "1",
        "VLLM_ROCM_GLIMMER_KARG_PRELOAD": "1",
        "VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE": "1",
        "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH": "48",
        "VLLM_ROCM_GLIMMER_ROWWISE_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_ROW_ATTN": "1",
        "VLLM_ROCM_GLIMMER_SKINNY_LONG_K": "1",
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV": "1",
        "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_WARMUP_MIXED": "1",
        "VLLM_ROCM_USE_AITER": "1",
        "VLLM_ROCM_USE_AITER_RMSNORM": "1",
    }
    if _BUNDLED_BF16_CSV.is_file():
        preset["AITER_CONFIG_GEMM_BF16"] = str(_BUNDLED_BF16_CSV)
    return preset


_XTX_COMMON_PRESET: dict[str, str] = {
    "VLLM_GLIMMER_SAMPLED_TREE": "1",
    "VLLM_GLIMMER_TREE_DRAFT": "1",
    "VLLM_GLIMMER_WARMUP_THINKING_BUDGET": "1",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0",
    "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS": "1",
    "VLLM_ROCM_GLIMMER_FAST_NORMS": "1",
    "VLLM_ROCM_GLIMMER_FUSE_MLP": "1",
    "VLLM_ROCM_GLIMMER_GFX1100_LDS_GATE_UP": "1",
    "VLLM_ROCM_GLIMMER_GFX1100_TUNED_WMMA": "1",
    "VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3": "1",
    "VLLM_ROCM_GLIMMER_GFX11_W4A8_V3": "1",
    "VLLM_ROCM_GLIMMER_INT4_KERNELS": "1",
    "VLLM_ROCM_GLIMMER_INT4_PREFILL": "1",
    "VLLM_ROCM_GLIMMER_INT4_TUNED_TILES": "1",
    "VLLM_ROCM_GLIMMER_JOIN_NATIVE": "1",
    "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FAST_CONV_NORM": "1",
    "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_QKNORM_ROPE_KV": "1",
    "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_SWIGLU": "1",
    "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3": "1",
    "VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16": "1",
    "VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV": "1",
    "VLLM_ROCM_GLIMMER_ROWWISE_VERIFY": "1",
    "VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2": "1",
    "VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2": "1",
    "VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU": "1",
    "VLLM_ROCM_GLIMMER_XTX_PIPELINED_W4A8": "1",
    "VLLM_ROCM_GLIMMER_XTX_W4A8_V2": "1",
    "VLLM_ROCM_RDNA_ATTN_GLIMMER": "1",
    "VLLM_ROCM_RDNA_ATTN_GLIMMER_PREFILL": "1",
    "VLLM_ROCM_RDNA_FAST_SAMPLER": "1",
    "VLLM_ROCM_USE_SKINNY_GEMM": "0",
}

_XTX_TP1_PRESET: dict[str, str] = {
    **_XTX_COMMON_PRESET,
    "VLLM_ROCM_GLIMMER_XTX_DECODE_ATTN_V3": "2",
    "VLLM_ROCM_GLIMMER_XTX_DECODE_ATTN_V3_SWA": "0",
    "VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2": "1",
    "VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2_SPEC": (
        "gu:32=lds,down:32=lds,qkv:32=lds,o:32=local4,lm_head:32=lds,"
        "gu:64=lds,down:64=lds,qkv:64=lds,o:64=lds,lm_head:64=lds,draft_gu:64=wide"
    ),
    "VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2": "1",
}

_XTX_TP2_PRESET: dict[str, str] = {
    **_XTX_COMMON_PRESET,
    "HIP_FORCE_DEV_KERNARG": "0",
    "VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE": "1",
    "VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE": "ze",
    "VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA": "0.25",
    "VLLM_GLIMMER_TREE_DRAFT_TP": "1",
    "VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR": "1",
    "VLLM_ROCM_GLIMMER_INT4_TP": "1",
    "VLLM_ROCM_GLIMMER_LAST_LAYER_MLP_LOGITS_ONLY": "1",
    "VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT": "1",
    "VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2": "1",
    "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2": "1",
    "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3": "1",
    "VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR": "1",
    "VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SWIGLU": "1",
    "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV": "1",
    "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP": "1",
    "VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS": "1",
    "VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2": "0",
    "VLLM_ROCM_RDNA_ALLREDUCE": "p2p",
    "VLLM_ROCM_RDNA_ALLREDUCE_FP32": "0",
    "VLLM_ROCM_RDNA_ALLREDUCE_LARGE": "1",
    "VLLM_ROCM_RDNA_AR_MID_MIN_BYTES": "65536",
    "VLLM_ROCM_RDNA_FAST_GATHER": "1",
    "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP": "2",
    "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS": "12",
    "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M": "1024",
    "VLLM_ROCM_RDNA_TP2_P2P_BROADCAST": "0",
}


GLIMMER_PRESETS: dict[str, dict[str, str]] = {
    # MI355X Section 1B — FP4 MLP-only (cb3994fcb8 + mi-g0-09/10 cold hipBLASLt
    # + mi-g6-30 warmup-once + mi-g2-78/80 ZE beta=0.25).
    # Zero MXFP8 attention or drafter; pairs with FULL CUDA graph grid.
    "mi355x_fp4": _mi355x_fp4_preset(),
    # MI355X Section 1A — Official INT4 (mi-g1-27 Design 11b prefill + PQ v2
    # + mi-g6-45/46 HIP_FORCE_DEV_KERNARG=1 + mi-g5-53/54/55 Mid-M V3/V2 decode
    # spec pins + mi-g3-09 MIN_M=999999 + mi-g0-24/25/26 mbt=32768/bs=64
    # + mi-g6-28 warmup-once + ZE 0.25).
    "mi355x_int4": {
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1",
        "HIP_FORCE_DEV_KERNARG": "1",
        "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME": "1",
        "VLLM_GLIMMER_SAMPLED_TREE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE": "ze",
        "VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA": "0.25",
        "VLLM_GLIMMER_TREE_DRAFT": "1",
        "VLLM_GLIMMER_TREE_DRAFT_SINGLETON": "1",
        "VLLM_ROCM_GLIMMER_BATCHED_COMPACT": "1",
        "VLLM_ROCM_GLIMMER_BATCH_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_CDNA_DRAFTER_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_AITER_TOPK": "1",
        "VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR": "1",
        "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FUSED_GATE_UP_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_FUSE_QK_CACHE": "1",
        "VLLM_ROCM_GLIMMER_INT4_BF16_A8_ACT": "1",
        "VLLM_ROCM_GLIMMER_INT4_BF16_HEAD": "0",
        "VLLM_ROCM_GLIMMER_INT4_BF16_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_INT4_BF16_MIN_M": "999999",
        "VLLM_ROCM_GLIMMER_INT4_FUSE_QUANT": "1",
        "VLLM_ROCM_GLIMMER_INT4_GATE_QUANT": "flydsl",
        "VLLM_ROCM_GLIMMER_INT4_KERNELS": "1",
        "VLLM_ROCM_GLIMMER_INT4_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_INT4_SILU_TILES": "flydsl",
        "VLLM_ROCM_GLIMMER_INT4_TUNE_M16": "1",
        "VLLM_ROCM_GLIMMER_KARG_PRELOAD": "1",
        "VLLM_ROCM_GLIMMER_MEDIUM_INT4_TILES": "1",
        "VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE": "1",
        "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH": "16",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_FLYDSL": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_SPEC": (
            "16:off;32:off;64:off;192:off;255:off;256:mw4_r1;384:mw4_r2;512:mw4_r2;"
            "640:mw2_r4;2048:mw2_r4;8192:mw1_r8_nt"
        ),
        "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_S3": "d12",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_PQ": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2_SPEC": (
            "min_m=128;max_m=65536;head=on;qkv:192=96x128_1x4w_s2_sk2;"
            "qkv:256=96x128_1x4w_sk2;qkv:320=64x128_1x4w_sk2;"
            "qkv:384=64x128_1x4w_s2_sk1;qkv:512=64x128_1x4w_s2_sk1;"
            "qkv:1024=160x256_2x4w_d12a_b40i8_lds_sk1;"
            "qkv:2048=160x256_2x4w_d12a_b40i8_lds_gm16_sk1;"
            "qkv:8192=160x256_2x4w_d12a_b40i8_lds_sk1;o:192=64x64_2x2w_sk1;"
            "o:256=64x64_2x2w_sk1;o:320=96x128_1x4w_s2_sk2;o:384=64x128_1x4w_s2_sk1;"
            "o:512=64x128_1x4w_s2_sk1;o:1024=256x128_4x2w_d12ai8_lds_sk1;"
            "o:2048=256x128_4x2w_d12ai8_lds_sk1;"
            "o:8192=160x256_2x4w_d12a_b40i8_lds_gm16_sk1;dn:192=64x128_1x4w_s2_sk3;"
            "dn:256=64x128_1x4w_s2_sk3;dn:320=64x128_1x4w_s2_sk3;"
            "dn:384=128x128_1x4w_s2_sk3;dn:512=64x128_1x4w_s2_sk1;"
            "dn:1024=128x256_2x4w_d12ai8_lds_gm16_sk1;"
            "dn:2048=256x128_4x2w_d12ai8_lds_sk1;dn:8192=256x128_4x2w_d12ai8_lds_sk1;"
            "head:192=128x64_2x2w_s2_sk1;head:256=128x64_2x2w_s2_sk1;"
            "head:320=128x64_2x2w_s2_sk1;head:384=128x64_2x2w_s2_sk1;"
            "head:512=128x64_2x2w_s2_sk1;head:1024=128x64_2x2w_s2_sk1;"
            "head:2048=128x64_2x2w_s2_sk1;head:8192=128x64_2x2w_s2_sk1;"
            "gu:192=64x128h_1x4w_s2;gu:256=64x128h_1x4w_s2;gu:320=64x128h_1x4w;"
            "gu:384=64x128h_1x4w_s2;gu:512=64x128h_1x4w_s2;"
            "gu:1024=256x64h_4x2w_d12ai8_lds;gu:2048=256x64h_4x2w_d12ai8_lds;"
            "gu:8192=128x128h_2x4w_d12ai8_lds;qkv:640=64x128_1x4w_s2_sk1"
        ),
        "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3_SPEC": (
            "min_m=192;max_m=768;head=on;"
            "gu:224=96x128h_1x4w_u4;gu:256=96x128h_1x4w_u4;"
            "gu:384=64x128h_1x4w_u4;gu:512=64x128h_1x4w_u4;"
            "gu:640=96x128h_1x4w_u4;"
            "dn:224=64x128_1x4w_u4_sk3;dn:256=off;"
            "dn:384=off;dn:512=128x128_1x4w_u4_sk2;dn:640=64x128_1x4w_u4_sk3;"
            "qkv:224=64x128_1x4w_u4_sk2;qkv:256=off;"
            "qkv:384=off;qkv:512=64x128_1x4w_u4_sk1;qkv:640=off;"
            "o:224=64x128_1x4w_u4_sk1;o:256=off;"
            "o:384=off;o:512=off;o:640=64x128_1x4w_u4_sk1;"
            "head:224=128x128_1x4w_u4_sk1;head:256=64x128_1x4w_u4_sk1;"
            "head:384=64x128_1x4w_u4_sk1;head:512=64x128_1x4w_u4_sk1;"
            "head:640=128x128_1x4w_u4_sk1;"
            "gu:320=off;dn:320=off;qkv:320=off;o:320=off;"
            "head:320=64x128_1x4w_u4_sk1"
        ),
        "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5_SPEC": (
            "min_m=192;max_m=640;head=off;"
            "gu:256=off;gu:384=128x128h_2x4w_v5i8;"
            "gu:512=128x64h_2x2w_v5i8;gu:640=160x128h_2x4w_v5i8;"
            "dn:256=off;dn:384=128x256_2x4w_v5i8_sk3;"
            "dn:512=256x128_4x2w_v5i8_sk2;dn:640=160x256_2x4w_v5i8_sk2;"
            "qkv:256=off;qkv:384=128x256_2x4w_v5i8_sk2;"
            "qkv:512=off;qkv:640=off;"
            "o:256=64x128_2x2w_v5i8_sk1;o:384=64x128_2x2w_v5i8_sk1;"
            "o:512=off;o:640=off"
        ),
        "VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3_SPEC": (
            "16:off;32:off;64:off;192:off;255:off;256:r8_c26;384:r8_c13;512:r8_c13_nt;"
            "640:r8_c13;2048:r8_c3_nt;8192:r32_c3;9137:r8_c13"
        ),
        "VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_FLYDSL": "1",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_SPEC": (
            "16:off;32:off;64:off;192:off;255:off;256:mw4_r1;384:mw4_r1;512:off;"
            "640:mw4_r1;2048:mw2_r4_nt;8192:mw2_r4_nt"
        ),
        "VLLM_ROCM_GLIMMER_ROWWISE_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_ROW_ATTN": "1",
        "VLLM_ROCM_GLIMMER_SKINNY_LONG_K": "1",
        "VLLM_ROCM_GLIMMER_SKINNY_W4A16": "1",
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV": "1",
        "VLLM_ROCM_GLIMMER_SMALL_INT4_TILES": "1",
        "VLLM_ROCM_GLIMMER_STREAM_W4A8": "1",
        "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_32K": "256",
        "VLLM_ROCM_GLIMMER_WARMUP_MIXED": "1",
        "VLLM_ROCM_USE_AITER": "1",
    },
    # MI355X Part II — Lossless BF16 (mi-g7-51 + mi-g0-14/mi-g1-15/16
    # v3_plus_2rows CSV + large-BF16 AITER SwiGLU + AITER RMSNorm + ZE 0.25).
    # Keeps VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME unset/OFF (mi-g6-30).
    "mi355x_bf16": _mi355x_bf16_preset(),
    # 1x Radeon AI PRO R9700 (gfx1201 TP1, r97-g1-34/66d/72b/77/84/85/86/87).
    # Enables R9700_LARGEM_V6=1, R9700_MIDM_V1=1 (r97-g1-85 B2 TP1 pins),
    # RDNA4_PREFILL_ATTN_V2=1, DFLASH_NARROW_SELECTOR=1, and
    # HIP_FORCE_DEV_KERNARG=1; explicitly keeps ZE/RNG_COUPLE=0 (r97-g0-32).
    "r9700_tp1": {
        "HIP_FORCE_DEV_KERNARG": "1",
        "VLLM_GLIMMER_SAMPLED_TREE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE": "0",
        "VLLM_GLIMMER_TREE_DRAFT": "1",
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0",
        "VLLM_ROCM_GLIMMER_DFLASH_NARROW_SELECTOR": "1",
        "VLLM_ROCM_GLIMMER_DRAFTER_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FAST_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FUSE_MLP": "1",
        "VLLM_ROCM_GLIMMER_FUSE_MLP_BACKEND": "flydsl",
        "VLLM_ROCM_GLIMMER_GATE_QUANT": "1",
        "VLLM_ROCM_GLIMMER_INT4_KERNELS": "1",
        "VLLM_ROCM_GLIMMER_INT4_RDNA4_HIP_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_INT4_RDNA4_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1": "1",
        "VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC": (
            "tp1_gu:m52=off,tp1_down:m52=off,tp1_qkv:m52=off,tp1_o:m52=off,"
            "tp1_lmhead:m52=off,tp1_draft_gu:m52=off,"
            "tp1_gu:m56=off,tp1_down:m56=off,tp1_qkv:m56=off,tp1_o:m56=off,"
            "tp1_lmhead:m56=off,tp1_draft_gu:m56=off,"
            "tp1_gu:m60=off,tp1_down:m60=off,tp1_qkv:m60=off,tp1_o:m60=off,"
            "tp1_lmhead:m60=off,tp1_draft_gu:m60=off,"
            "tp1_gu:32=ldsx_sw_32x32_m2n2_h0,tp1_down:32=ldsx_32x32_m2n2_d3_h1,"
            "tp1_qkv:32=ldsx_32x64_m2n4_d2_h0,tp1_o:32=ldsx_32x32_m2n2_d2_h1,"
            "tp1_lmhead:28=ldsx_32x128_m2n8_d2_h0,tp1_lmhead:32=ldsx_32x128_m2n8_d2_h0,"
            "tp1_gu:m48=off,tp1_down:m48=off,tp1_qkv:m48=off,tp1_o:m48=off,"
            "tp1_lmhead:m48=off,tp1_draft_gu:m48=off,"
            "tp1_gu:m64=off,tp1_down:m64=off,tp1_qkv:m64=off,tp1_o:m64=off,"
            "tp1_lmhead:m64=off,tp1_draft_gu:m64=off"
        ),
        "VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4": "1",
        "VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4_SPEC": (
            "fc=off,qkv=off,o=off,gu=off,down=off,"
            "tp1_fc:m32=reg,tp1_qkv:m32=reg,tp1_o:m32=reg,tp1_gu:m32=reg,"
            "tp1_down:m32=reg,tp1_fc:m96=lds,tp1_qkv:m96=lds,tp1_o:m96=lds,"
            "tp1_gu:m96=lds,tp1_down:m96=lds"
        ),
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6": "1",
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B": "1",
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC": (
            "tp1_gu:256=pipe_gu_32x128_u2_sxc_gn4,tp1_gu:512=pipe_gu_64x128_u1_sxc_gn4,"
            "tp1_gu:1024=pipe_gu_64x128_u2_sxc_gn4,tp1_gu:2048=off,tp1_down:256=off,"
            "tp1_down:512=occ2_lin_48x256_u2_sxc_gn4,"
            "tp1_down:1024=pipe_lin_64x256_u1_sxc_gn4,"
            "tp1_down:2048=pipe_lin_64x256_u2_sxc_gn4,"
            "tp1_qkv:256=pipe_lin_32x256_u2_sxc_gn4,"
            "tp1_qkv:512=pipe_lin_64x256_u2_sxc_gn4,"
            "tp1_qkv:1024=pipe_lin_64x256_u1_sxc_gn4,"
            "tp1_qkv:2048=pipe_lin_64x256_u1_sxc_gn4,tp1_o:256=off,"
            "tp1_o:512=pipe_lin_64x256_u2_sxc_gn4,tp1_o:1024=pipe_lin_64x256_u1_sxc_gn4,"
            "tp1_o:2048=pipe_lin_64x256_u1_sxc_gn4"
        ),
        "VLLM_ROCM_GLIMMER_R9700_MIDM_V1": "1",
        "VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC": (
            "tp1_gu:52=alds_sw_32x128_w8_gn4,"
            "tp1_down:52=alds_32x256_w8_p2_gn4,"
            "tp1_qkv:52=alds_32x128_w8_p1_gn4,"
            "tp1_o:52=alds_32x256_w8_p2_gn4,"
            "tp1_gu:56=alds_sw_32x128_w8_gn4,"
            "tp1_down:56=alds_32x256_w8_p2_gn4,"
            "tp1_qkv:56=alds_32x128_w8_p1_gn4,"
            "tp1_o:56=alds_32x256_w8_p2_gn4,"
            "tp1_gu:60=alds_sw_32x128_w8_gn4,"
            "tp1_down:60=alds_32x256_w8_p2_gn4,"
            "tp1_qkv:60=alds_32x128_w8_p1_gn4,"
            "tp1_o:60=alds_32x256_w8_p2_gn4,"
            "tp1_gu:32=off,tp1_down:32=off,tp1_qkv:32=off,tp1_o:32=off,"
            "tp1_gu:48=alds_sw_32x128_w8_gn4,"
            "tp1_down:48=qp_32x64_w4_p1_gn4,"
            "tp1_qkv:48=alds_32x128_w8_p1_gn4,"
            "tp1_o:48=alds_48x128_w8_p1_gn4,"
            "tp1_gu:64=alds_sw_32x128_w8_gn4,"
            "tp1_down:64=alds_32x256_w8_p2_gn4,"
            "tp1_qkv:64=alds_32x128_w8_p1_gn4,"
            "tp1_o:64=alds_32x256_w8_p2_gn4,"
            "tp1_gu:96=qp_sw_32x64_w4_gn4,"
            "tp1_down:96=qp_32x128_w4_p2_gn4,"
            "tp1_qkv:96=qp_32x64_w4_p1_gn4,"
            "tp1_o:96=alds_32x128_w8_p1_gn4,"
            "tp1_gu:128=off,tp1_down:128=off,"
            "tp1_qkv:128=qp_32x128_w8_p1_gn4,"
            "tp1_o:128=qp_32x64_w4_p1_gn4,"
            "tp1_gu:192=off,tp1_down:192=off,tp1_qkv:192=off,tp1_o:192=off"
        ),
        "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU": "1",
        "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC": (
            "tp1_gu:32=off,tp1_gu:48=off,tp1_gu:64=swg_64x64_f4m1n4_d1_h0"
        ),
        "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2": "1",
        "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC": (
            "tp1_gu:52=pwg2_64x128_f2m2n8_d1_gn1_h0,"
            "tp1_gu:56=pwg2_64x128_f2m2n8_d1_gn1_h0,"
            "tp1_gu:60=pwg2_64x128_f2m2n8_d1_gn1_h0,"
            "tp1_gu:64=pwg2_64x128_f2m2n8_d1_gn1_h0,tp1_gu=off"
        ),
        "VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE": "auto",
        "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_W4A8_M16_V4": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_W4A8_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FAST_CONV_NORM": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16": "1",
        "VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT": "1",
        "VLLM_ROCM_GLIMMER_RDNA_FUSED_SANDWICH_QUANT_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA_FUSED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ": "32768",
        "VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX": "1",
        "VLLM_ROCM_GLIMMER_ROWWISE_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV": "1",
        "VLLM_ROCM_RDNA_ATTN_GLIMMER": "1",
        "VLLM_ROCM_RDNA_ATTN_SCRATCH_MB": "128",
        "VLLM_ROCM_RDNA_FAST_SAMPLER": "1",
    },
    # 2x Radeon AI PRO R9700 (gfx1201 TP2, cr97-g0-27/54/58/60/61/65/67/68/74/75).
    # Enables R9700_LARGEM_V6=1, R9700_MIDM_V1=1 (24 pinned tp2_* tiles),
    # TP2_LOCAL_TOPK_LOGITS=1, RDNA4_PREFILL_ATTN_V2=1, P2P, and ZE beta=0.25;
    # HIP_FORCE_DEV_KERNARG=0 (cr97-g0-74/75); LM-head v2 and R9700 v5 OFF.
    "r9700_tp2": {
        "HIP_FORCE_DEV_KERNARG": "0",
        "VLLM_GLIMMER_SAMPLED_TREE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE": "1",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE": "ze",
        "VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA": "0.25",
        "VLLM_GLIMMER_TREE_DRAFT": "1",
        "VLLM_GLIMMER_TREE_DRAFT_TP": "1",
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0",
        "VLLM_ROCM_GLIMMER_DRAFTER_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FAST_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FUSE_MLP": "1",
        "VLLM_ROCM_GLIMMER_FUSE_MLP_BACKEND": "flydsl",
        "VLLM_ROCM_GLIMMER_GATE_QUANT": "1",
        "VLLM_ROCM_GLIMMER_INT4_KERNELS": "1",
        "VLLM_ROCM_GLIMMER_INT4_RDNA4_HIP_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_INT4_TP": "1",
        "VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4": "1",
        "VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4_SPEC": (
            "fc=off,qkv=off,o=off,gu=off,down=off,"
            "tp2_fc:m96=lds,tp2_qkv:m96=lds,tp2_o:m96=lds,tp2_gu:m96=lds,"
            "tp2_down:m96=lds"
        ),
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6": "1",
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B": "1",
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC": (
            "tp2_gu:256=off,tp2_gu:512=off,tp2_gu:1024=pipe_gu_64x128_u2_sxc_gn8,"
            "tp2_gu:2048=pipe_gu_64x128_u2_sxc_gn4,tp2_down:256=off,"
            "tp2_down:512=pipe_lin_64x256_u2_sxc_gn4,"
            "tp2_down:1024=pipe_lin_64x256_u1_sxc_gn4,"
            "tp2_down:2048=pipe_lin_64x256_u1_sxc_gn4,tp2_qkv:256=off,"
            "tp2_qkv:512=occ2_lin_48x256_u1_sxc_gn4,"
            "tp2_qkv:1024=pipe_lin_64x256_u1_sxc_gn4,"
            "tp2_qkv:2048=pipe_lin_64x256_u1_sxc_gn4,"
            "tp2_o:256=pipe_lin_64x256_u1_row_gn4,tp2_o:512=pipe_lin_64x256_u1_sxc_gn4,"
            "tp2_o:1024=pipe_lin_64x256_u1_sxc_gn4,"
            "tp2_o:2048=pipe_lin_64x256_u2_sxc_gn8"
        ),
        "VLLM_ROCM_GLIMMER_R9700_MIDM_V1": "1",
        "VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC": (
            "tp2_gu:32=alds_sw_32x128_w8_gn4,"
            "tp2_down:32=alds_32x64_w4_p1_gn4,"
            "tp2_qkv:32=alds_32x128_w8_p1_gn4,"
            "tp2_o:32=alds_32x256_w8_p2_gn4,"
            "tp2_gu:48=qp_sw_32x64_w4_gn4,"
            "tp2_down:48=alds_48x128_w8_p1_gn4,"
            "tp2_qkv:48=alds_32x128_w8_p1_gn4,"
            "tp2_o:48=alds_32x128_w8_p1_gn4,"
            "tp2_gu:64=qp_sw_32x64_w4_gn4,"
            "tp2_down:64=alds_32x128_w8_p1_gn4,"
            "tp2_qkv:64=alds_32x128_w8_p1_gn4,"
            "tp2_o:64=alds_32x128_w8_p1_gn4,"
            "tp2_gu:96=qp_sw_32x64_w4_gn4,"
            "tp2_down:96=qp_32x128_w8_p1_gn4,"
            "tp2_qkv:96=alds_32x256_w8_p2_gn4,"
            "tp2_o:96=alds_48x128_w8_p1_gn4,"
            "tp2_gu:128=qp_sw_32x128_w8_gn8,"
            "tp2_down:128=qp_32x64_w4_p1_gn4,"
            "tp2_qkv:128=qp_32x128_w8_p1_gn4,"
            "tp2_o:128=alds_32x128_w8_p1_gn4,"
            "tp2_gu:192=qp_sw_32x64_w4_gn4,"
            "tp2_down:192=qp_64x128_w8_p1_gn4,"
            "tp2_qkv:192=qp_32x64_w4_p1_gn4,"
            "tp2_o:192=alds_32x256_w8_p2_gn4"
        ),
        "VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_FAST_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_K3_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_M16": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE": "auto",
        "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_W4A8_M16_V4": "1",
        "VLLM_ROCM_GLIMMER_RDNA4_W4A8_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA_AR_SANDWICH_QUANT": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FAST_CONV_NORM": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16": "1",
        "VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ": "32768",
        "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR": "1",
        "VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX": "1",
        "VLLM_ROCM_GLIMMER_ROWWISE_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV": "1",
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP": "1",
        "VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS": "1",
        "VLLM_ROCM_RDNA_ALLREDUCE": "p2p",
        "VLLM_ROCM_RDNA_ALLREDUCE_LARGE": "1",
        "VLLM_ROCM_RDNA_ATTN_GLIMMER": "1",
        "VLLM_ROCM_RDNA_FAST_GATHER": "1",
        "VLLM_ROCM_RDNA_FAST_SAMPLER": "1",
        "VLLM_ROCM_RDNA_TP2_P2P_BROADCAST": "1",
    },
    # 1x Radeon RX 7900 XTX (gfx1100 TP1, xtx-g1-41 + xtx-g1-72/73 attn v2).
    # Enables XTX_LONG_DECODE_ATTN_V2 and XTX_PREFILL_ATTN_V2; ZE stays OFF.
    "xtx_tp1": _XTX_TP1_PRESET,
    # 2x Radeon RX 7900 XTX (gfx1100 TP2, xtx-g1-41/67c/72/73/92/95/97).
    # Enables XTX_LONG_DECODE_ATTN_V2, ZE beta=0.25, DFLASH_NARROW_SELECTOR=1
    # (xtx-g1-95), and TP2_LOCAL_TOPK_LOGITS=1 (xtx-g1-97); explicitly sets
    # HIP_FORCE_DEV_KERNARG=0 and XTX_PREFILL_ATTN_V2=0 (xtx-g1-92).
    "xtx_tp2": _XTX_TP2_PRESET,
    # Ryzen AI Max+ 395 Strix Halo (gfx1151, stx-28/44c/46/52/53/57/70).
    # Enables STRIX_MIDM_IU8_V2 (stx-70), STRIX_PREFILL_ATTN_V2,
    # STRIX_LONG_DECODE_ATTN_V2, STRIX_SWA_DECODE_V2, PROMPT_LOOKUP, and
    # SKIP_SINGLE_TOKEN_DRAFT_KV; pins STRIX_MIDM_V1=0 and M64_SINGLE_LOAD=0.
    "strix": {
        "VLLM_GLIMMER_TREE_DRAFT": "1",
        "VLLM_ROCM_GLIMMER_DRAFTER_LARGEM": "1",
        "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FAST_NORMS": "1",
        "VLLM_ROCM_GLIMMER_FUSE_MLP": "1",
        "VLLM_ROCM_GLIMMER_GFX11_MLP_V4": "1",
        "VLLM_ROCM_GLIMMER_GFX11_W4A8_V3": "1",
        "VLLM_ROCM_GLIMMER_INT4_KERNELS": "1",
        "VLLM_ROCM_GLIMMER_INT4_PREFILL": "1",
        "VLLM_ROCM_GLIMMER_PROMPT_LOOKUP": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FAST_CONV_NORM": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3": "1",
        "VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_MIN_SEQ": "8192",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2": "1",
        "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ": "4096",
        "VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV": "1",
        "VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV_MAX_M": "128",
        "VLLM_ROCM_GLIMMER_ROWWISE_VERIFY": "1",
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV": "1",
        "VLLM_ROCM_GLIMMER_STRIX_DRAFTER_W4A16_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU": "1",
        "VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB": "48",
        "VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD": "0",
        "VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1": "1",
        "VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1_SPEC": (
            "gu:64=off,gu:128=off,gu:160=db80,gu:192=w192,"
            "gu:256=w128,gu:320=db80,gu:384=w192,gu:448=db64,"
            "down:64=off,down:128=sk4_128,down:160=db80,down:192=db64,"
            "down:256=db64,down:320=db64,down:384=db128,down:448=db64,"
            "qkv:64=off,qkv:128=off,qkv:160=db80,qkv:192=db96,"
            "qkv:256=db64,qkv:320=db80,qkv:384=db96,qkv:448=db64,"
            "o:64=off,o:128=off,o:160=db80,o:192=db64,"
            "o:256=db64,o:320=db64,o:384=db128,o:448=db64,"
            "head:64=off,head:128=off,head:160=db80,head:192=db96,"
            "head:256=db128,head:320=db80,head:384=db128,head:448=db112"
        ),
        "VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC": (
            "gu:64=iu8_sw_64x64_1x8_tm4_tn1_k128_h2,"
            "gu:48=iu8_sw_48x32_1x4_tm3_tn1_k64,"
            "gu:96=iu8_sw_96x64_2x4_tm3_tn2_k128,"
            "gu:128=iu8_sw_128x64_2x4_tm4_tn2_k128,"
            "gu:32=off,"
            "down:64=iu8_64x32_2x2_tm2_tn1_k64,"
            "down:48=iu8_48x64_1x2_tm3_tn2_k64,"
            "down:96=iu8_48x128_1x4_tm3_tn2_k128_sk4,"
            "down:128=iu8_128x128_2x4_tm4_tn2_k128,"
            "down:32=iu8_32x32_1x2_tm2_tn1_k64,"
            "qkv:64=iu8_64x64_1x4_tm4_tn1_k64_h2,"
            "qkv:48=iu8_48x64_1x2_tm3_tn2_k64,"
            "qkv:96=iu8_48x128_1x4_tm3_tn2_k128_sk4,"
            "qkv:128=iu8_64x32_1x2_tm4_tn1_k64,"
            "qkv:32=iu8_32x32_1x2_tm2_tn1_k64,"
            "o:64=iu8_64x32_2x2_tm2_tn1_k64,"
            "o:48=iu8_48x64_1x2_tm3_tn2_k64,"
            "o:96=iu8_96x128_2x4_tm3_tn2_k64,"
            "o:128=iu8_64x64_1x4_tm4_tn1_k64_h2,"
            "o:32=iu8_32x32_1x2_tm2_tn1_k64,"
            "head:64=iu8_64x128_1x4_tm4_tn2_k64,"
            "head:48=iu8_48x64_1x2_tm3_tn2_k64,"
            "head:96=iu8_96x128_2x4_tm3_tn2_k64,"
            "head:128=iu8_128x128_2x4_tm4_tn2_k128,"
            "head:32=off,"
            "gu:160=off,gu:192=off,gu:256=off,"
            "down:160=off,down:192=off,down:256=off,"
            "qkv:160=off,qkv:192=off,qkv:256=off,"
            "o:160=off,o:192=off,o:256=off,"
            "head:160=off,head:192=off,head:256=off"
        ),
        "VLLM_ROCM_GLIMMER_STRIX_MIDM_V1": "0",
        "VLLM_ROCM_GLIMMER_STRIX_PAGE64": "1",
        "VLLM_ROCM_GLIMMER_STRIX_PREFETCH_M16": "1",
        "VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_PREFILL_LDS": "1",
        "VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1": "1",
        "VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC": (
            "gu:512=iu8_sw_128x64_2x4_tm4_tn2_k64_db,"
            "gu:1024=wlds_sw_128x64_2x4_tm4_tp1_k128_h2,"
            "gu:1377=iu8_sw_128x64_2x4_tm4_tn2_k64_db_h2,"
            "gu:2048=wlds_sw_128x64_2x4_tm4_tp1_k128,"
            "down:512=iu8_128x128_2x4_tm4_tn2_k128_db_h2,"
            "down:1024=iu8_128x128_2x4_tm4_tn2_k128_db,"
            "down:1377=iu8_128x64_2x2_tm4_tn2_k64_db,"
            "down:2048=iu8_128x128_2x4_tm4_tn2_k128_db_h2,"
            "qkv:512=wlds_128x64_2x2_tm4_tn2_k128,"
            "qkv:1024=iu8_128x128_2x4_tm4_tn2_k128_db,"
            "qkv:1377=iu8_128x128_2x4_tm4_tn2_k128_db,"
            "qkv:2048=iu8_128x128_2x4_tm4_tn2_k128_db,"
            "o:512=iu8_128x64_2x2_tm4_tn2_k64_db,"
            "o:1024=iu8_128x128_2x4_tm4_tn2_k128_db,"
            "o:1377=iu8_128x128_2x4_tm4_tn2_k128_db,"
            "o:2048=iu8_128x128_2x4_tm4_tn2_k128_db"
        ),
        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2": "1",
        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_SPLITS": "8",
        "VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_VARIANT": "rg2_db_bc32_qpin",
        "VLLM_ROCM_GLIMMER_STRIX_TILES": "1",
        "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY": "0",
        "VLLM_ROCM_RDNA_ATTN_GLIMMER": "1",
        "VLLM_ROCM_RDNA_FAST_SAMPLER": "1",
    },
}

PRESET_NAMES: tuple[str, ...] = tuple(GLIMMER_PRESETS.keys())
PRESET_ALIASES: dict[str, str] = {
    "r9700": "r9700_tp1",
}

# Verified serving CLI recommendations paired with each preset (informational).
RECOMMENDED_SERVE_ARGS: dict[str, dict[str, str]] = {
    "mi355x_fp4": {
        "attention_backend": "ROCM_AITER_FA",
        "block_size": "32",
        "max_num_batched_tokens": "16384",
        "quantization_config": '{"targets":{"model.layers.*.mlp.*":"mxfp4"}}',
        "kernel_config": '{"linear_backend_per_quant":{"mxfp4":"aiter"}}',
        "compilation_config": (
            '{"max_decode_cudagraph_capture_tokens":8192,'
            '"max_prefill_cudagraph_capture_tokens":8192,'
            '"max_decode_cudagraph_capture_requests":256}'
        ),
        "num_speculative_tokens_per_batch_size": (
            "[[1,1,15],[2,4,7],[5,32,7],[33,64,5],[65,96,3],[97,128,4]]"
        ),
        "narrow_dflash_draft_block": "true",
        "notes": (
            "--block-size 32 (mi-g3-33: 3/3 sealed across all 6 workloads: "
            "32K +2.72%, c4 +1.38% ms/rd, c32 +1.14%, c64 +0.96%, c1 +0.95%) "
            "+ FP4 K2+K3 (mi-g1-33: NVFP4_V3_FUSED_SK_REDUCE=1 + M=32 GU "
            "nh32_w1x2_la_c2 overlay, c4 -1.97% ms/rd, c32 -0.098 ms, 24/24 "
            "parity, 97/100 c4 GSM8K; FUSED_GATE_O_PROJ stays OFF) + "
            "HIP_FORCE_DEV_KERNARG=1 (mi-g7-68/mi-g1-29/mi-g5-58: 3/3 sealed, "
            "c64 10,263.6 > 10,199.5, 12/12 cells won, 24/24 parity), FULL "
            "graph grid (mi-g2-40: 0/0 JIT, zero MXFP8 attention/drafter), "
            "NVFP4_MIDM capped at min_m=64;max_m=256 (mi-g6-36: c32 +2.54%, "
            "98/100 GSM8K, 0/0 JIT), cold-selected hipBLASLt mid-M BF16 cache "
            "for M>256 (mi-g0-09/10), warmup-once (mi-g6-30), ZE beta=0.25 "
            "(mi-g2-78/80), and dynamic SD schedule (mi-g2-71 c4 K=7 + "
            "mi-g6-41/42 c32 K=7 [97/100 GSM8K] + mi-g2-47 c64 K=5 / "
            "65..96 K=3 / 97..128 K=4; keep BATCHED_COMPACT=1 and mbt=16384)."
        ),
    },
    "mi355x_int4": {
        "attention_backend": "ROCM_AITER_FA",
        "block_size": "64",
        "max_num_batched_tokens": "32768",
        "compilation_config": (
            '{"max_decode_cudagraph_capture_requests":128,'
            '"max_decode_cudagraph_capture_tokens":512}'
        ),
        "num_speculative_tokens_per_batch_size": (
            "[[1,1,15],[2,4,12],[5,32,7],[33,64,5],[65,128,3]]"
        ),
        "narrow_dflash_draft_block": "true",
        "notes": (
            "Design 12a HIGHM_I8_S3=d12 (mi-g1-37: 3/3 sealed 8K 32,664 "
            "+1.32%, 32K 31,312 +2.27%, 128K 24,479 +1.89%, 8/8 parity; "
            "mi-g5-64: 98/100 GSM8K; M>=1024 d12a tiles merged into "
            "HIGHM_I8_V2_SPEC) + INT4 MIDM_V5 (mi-g5-60: 3/3 sealed c64 "
            "+1.74%, c128 +1.33%, 98/100 c128 GSM8K, 0/0 JIT) + "
            "HIP_FORCE_DEV_KERNARG=1 (mi-g6-45/46: 3/3 sealed) + dense graph "
            "grid + mbt=32768 + --block-size 64 + verbatim mi-g5-53/54/55 "
            "INT4_MIDM_V3 & M=192..640 V2 decode pins + INT4_BF16_MIN_M="
            "999999 (mi-g3-09) + warmup-once (mi-g6-28) + ZE beta=0.25 "
            "(mi-g2-80). Enables drafter QK norm, RoPE and KV fusion, fast "
            "boundary norms, and fused merge-prefix gating (mi-g3-40)."
        ),
    },
    "mi355x_bf16": {
        "attention_backend": "ROCM_AITER_FA",
        "block_size": "64",
        "dtype": "bfloat16",
        "max_num_batched_tokens": "32768",
        "compilation_config": (
            '{"max_decode_cudagraph_capture_requests":256,'
            '"max_decode_cudagraph_capture_tokens":1024,'
            '"cudagraph_mode":"FULL_DECODE_ONLY","mode":0,'
            '"max_prefill_cudagraph_capture_tokens":0,'
            '"decode_cudagraph_capture_request_sizes":[1,4,8,16,32,64,128,256]}'
        ),
        "num_speculative_tokens_per_batch_size": (
            "[[1,1,15],[2,4,12],[5,16,8],[17,32,6],[33,64,5],[65,128,3],[129,256,2]]"
        ),
        "narrow_dflash_draft_block": "true",
        "notes": (
            "Enables HIP_FORCE_DEV_KERNARG=1 + --block-size 64 (mi-g3-25: 3/3 "
            "sealed, 8K 26,196.5 > 26K, 32K 25,851.3 > 25K, c256 -1.49% ms/rd) "
            "+ c256 FULL graph capture (256 reqs / 1024 tok, mi-g7-64/65: "
            "11/11 BF16 targets beaten, 24/24 parity, 0/0 JIT/forbid). Bundles "
            "glimmer_bf16_v3_plus_2rows.csv (mi-g0-14 / mi-g1-15/16) + "
            "large-BF16 AITER SwiGLU (M>=8192) + AITER RMSNorm + "
            "FUSE_QK_CACHE=1 + ZE beta=0.25 at mbt=32768; keeps "
            "WARMUP_ONCE_PER_REGIME unset/OFF (mi-g6-30). Enables drafter QK "
            "norm, RoPE and KV fusion, fast boundary norms, and fused "
            "merge-prefix gating (mi-g4-94). Override "
            "BATCHED_COMPACT=0 for peak c128 throughput."
        ),
    },
    "r9700_tp1": {
        "attention_backend": "ROCM_RDNA_ATTN",
        "block_size": "16 (with DFlash2 -> effective target page 64; 64 for AR)",
        "max_num_batched_tokens": "2048",
        "gpu_memory_utilization": "0.89",
        "compilation_config": '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "num_speculative_tokens_per_batch_size": (
            "[[1,1,15],[2,4,7],[5,8,7],[9,16,3]]"
        ),
        "narrow_dflash_draft_block": "true",
        "notes": (
            "Use --max-num-seqs 1 for 1u full-graph tree verification "
            "(r97-g0-23: singleton tree on --max-num-seqs > 1 is gfx950-only). "
            "Use --max-num-batched-tokens 2048, --gpu-memory-utilization 0.89, "
            "and narrow_dflash_draft_block=true (r97-g1-84/85 B2: c16 K=3 "
            "1,149.58 > 1,149, c8 K=7 651.24 > 650; r97-g1-86/87: c2..4 K=7 "
            "+5.40% on c4, 98/100 GSM8K; r97-g1-79/r97-g0-29: mbt=2048 "
            "beats 4/4 prefill targets). Schedule: c1 K=15, c2..4 K=7, "
            "c5..8 K=7, c9..16 K=3. Enables R9700_LARGEM_V6=1, R9700_MIDM_V1=1, "
            "HIP_FORCE_DEV_KERNARG=1, DFLASH_NARROW_SELECTOR=1, and "
            "RDNA4_PREFILL_ATTN_V2=1, and RDNA4_PREFILL_SWA_V2=1 (cr97-g0-83); "
            "explicitly keeps RNG_COUPLE/ZE=0 (r97-g0-18/32). Uses r97-g0-55 "
            "Arm B bandwidth Mid-M pins and drafter QK norm, RoPE and KV fusion."
        ),
    },
    "r9700_tp2": {
        "attention_backend": "ROCM_RDNA_ATTN",
        "tensor_parallel_size": "2",
        "block_size": "16 (with DFlash2 -> effective target page 64; 64 for AR)",
        "max_num_batched_tokens": "2048",
        "compilation_config": '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "num_speculative_tokens_per_batch_size": (
            "[[1,1,15],[2,4,7],[5,8,7],[9,16,5]]"
        ),
        "narrow_dflash_draft_block": "true",
        "notes": (
            "Use --max-num-batched-tokens 2048 + HIP_FORCE_DEV_KERNARG=0 + "
            "RDNA4_PREFILL_ATTN_V2=1 (auto) + RDNA4_PREFILL_SWA_V2=1 "
            "(cr97-g0-83) + SKIP_SINGLE_TOKEN_DRAFT_KV_TP=1 (cr97-g0-84: 3/3 "
            "sealed +0.88..+1.18%, 24/24 parity) + RDNA_TP2_P2P_BROADCAST=1 "
            "(r97-g0-40: +10.01% chat / +9.35% BB OFF, 0 ncclBroadcast) + P2P "
            "(cr97-g0-74/75: 4/4 prefill > target). Schedule "
            "c1 K=15, c2..4 K=7, c5..8 K=7, c9..16 K=5 (cr97-g0-78 + "
            "r97-g0-35: 99/100 GSM8K vs 97/100 K=0, c8=1,459, c16=1,984, "
            "32u DP=2=1,626). Enables R9700_LARGEM_V6=1 (cr97-g0-60), "
            "R9700_MIDM_V1=1 (cr97-g0-67/68), TP2_LOCAL_TOPK_LOGITS=1 "
            "(cr97-g0-65), FUSED_SCALE_AR + AR_V3 (cr97-g0-54), and ZE "
            "beta=0.25. Pass VLLM_ROCM_RDNA_ATTN_EXT if using an external "
            "rdna1201.so."
        ),
    },
    "xtx_tp1": {
        "attention_backend": "ROCM_RDNA_ATTN",
        "compilation_config": '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "notes": (
            "Enables XTX_LONG_DECODE_ATTN_V2 and XTX_PREFILL_ATTN_V2 "
            "(xtx-g1-72/73). GFX11_MLP_V4, Shared-KV v2, and ZE stay OFF."
        ),
    },
    "xtx_tp2": {
        "attention_backend": "ROCM_RDNA_ATTN",
        "tensor_parallel_size": "2",
        "max_num_batched_tokens": "2048",
        "compilation_config": '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "notes": (
            "Use --max-num-batched-tokens 2048 + HIP_FORCE_DEV_KERNARG=0 + "
            "XTX_PREFILL_ATTN_V2=0 (xtx-g1-92) + SKIP_SINGLE_TOKEN_DRAFT_KV=1 "
            "+ SKIP_SINGLE_TOKEN_DRAFT_KV_TP=1 (cr97-g0-84); explicitly keeps "
            "RDNA_TP2_P2P_BROADCAST=0 (xtx-g1-98: -1.18% on RX 7900 XTX). Enables "
            "TP2_LOCAL_TOPK_LOGITS=1 (xtx-g1-97: 3/3 sealed chat +1.52% "
            "399.8->405.8, BB ON +1.26%, 24/24 parity, 0/0/0/0), ZE "
            "beta=0.25 + DFLASH_NARROW_SELECTOR=1 (xtx-g1-95: 3/3 sealed), "
            "XTX_LONG_DECODE_ATTN_V2, FUSED_SCALE_AR + AR_V3 (M<=32), TP2 AR "
            "v2 (M<=16), and LM-head v2 (101024, M=15/16). "
            "xtx-g1-120 used LARGE_AR_OVERLAP=2, BLOCKS=12, MIN_M=1024 and "
            "saved up to 8.9% in prompt TTFT. Prefill reached 3,128 tok/s "
            "at 8K, 2,938 at 32K, and 2,748 at 64K. 1080p image TTFT was 1.501 s."
        ),
    },
    "strix": {
        "attention_backend": "ROCM_RDNA_ATTN",
        "block_size": "16 (with DFlash2 -> effective target page 64; 64 for AR)",
        "compilation_config": '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE"}',
        "narrow_dflash_draft_block": "true",
        "notes": (
            "Enables STRIX_MIDM_IU8_V2=1 with stx-70 40-entry spec (stx-70: "
            "3/3 sealed, 24/24 exact c1 parity, 99/100 c32 GSM8K vs 98/100 "
            "K=0, 0/0 JIT/forbid; pins STRIX_MIDM_V1=0 and M64_SINGLE_LOAD=0), "
            "STRIX_PREFILL_ATTN_V2, STRIX_LONG_DECODE_ATTN_V2 (sp=20), "
            "STRIX_SWA_DECODE_V2 (rg2_db_bc32_qpin, sp=8, stx-57), "
            "PROMPT_LOOKUP (0-JIT warmup, stx-53), SKIP_SINGLE_TOKEN_DRAFT_KV "
            "(stx-46), Shared-KV v2 >=4096 (stx-44c), and 4 gfx1151 MLP v4 "
            "pins (M=48/96). Enables STRIX_MIDM_BRIDGE_V1 with 31 active pins "
            "(stx-90/92). ZE and LM-head v2 stay OFF. Opt-in "
            "VLLM_ROCM_RDNA_ATTN_SCRATCH_MB=128 unlocks native HIP c64 decode."
        ),
    },
}


def resolve_preset(name: str) -> dict[str, str]:
    """Return a copy of the environment defaults for `name`.

    Empty/whitespace returns `{}`. Raises `ValueError` for unknown names.
    """
    key = name.strip().lower()
    if not key:
        return {}
    key = PRESET_ALIASES.get(key, key)
    if key not in GLIMMER_PRESETS:
        supported = ", ".join(PRESET_NAMES)
        raise ValueError(
            f"Unknown VLLM_ROCM_GLIMMER_PRESET={name!r}. "
            f"Supported presets: {supported}"
        )
    return dict(GLIMMER_PRESETS[key])


def apply_glimmer_preset(
    preset: str | None = None,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Populate unset environment defaults for a Glimmer preset.

    Explicit environment variables already present in `environ` are NEVER
    overwritten. When the preset name is empty, this is a no-op returning `{}`.
    """
    env = os.environ if environ is None else environ
    raw = env.get("VLLM_ROCM_GLIMMER_PRESET", "") if preset is None else preset
    name = raw.strip()
    if not name:
        return {}
    defaults = resolve_preset(name)
    applied: dict[str, str] = {}
    for k, v in defaults.items():
        if k not in env:
            env[k] = v
            applied[k] = v
    if applied:
        logger.info(
            "Applied VLLM_ROCM_GLIMMER_PRESET=%s (%d defaults set, %d overridden)",
            name.lower(),
            len(applied),
            len(defaults) - len(applied),
        )
    return applied
