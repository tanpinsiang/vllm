# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch for full-width gfx1151 MXFP4 WMMA experts."""

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available

from .flydsl_moe_wmma1151_v3 import flydsl_wmma1151_v3_experts


def _single_request() -> bool:
    # A short prompt can have as many rows as a batch of verify requests.
    if not is_forward_context_available():
        return False
    from .sparse_mqa import SparseMQAMetadata

    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, dict):
        for layer in metadata.values():
            if isinstance(layer, SparseMQAMetadata):
                return layer.query_start_loc.numel() == 2
    return False


def supports_gfx1151_batch_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
) -> bool:
    """Return True iff the call qualifies for the gfx1151 5 <= M <= 48 WMMA path."""
    tokens, hidden = x.shape
    if not (5 <= tokens <= 48):
        return False
    if not clamp_scale > 0:
        return False
    if (
        x.dtype != torch.bfloat16
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
    ):
        return False
    if not all(t.dtype == torch.uint8 and t.is_contiguous() for t in (w1, s1, w2, s2)):
        return False
    return (
        topk_ids.shape == topk_weights.shape == (tokens, 10)
        and hidden == 768
        and w1.shape == (512, 4096, 384)
        and s1.shape == (512, 4096, 24)
        and w2.shape == (512, 768, 2048)
        and s2.shape == (512, 768, 128)
        and not _single_request()
    )


def rdna_mxfp4_experts_gfx1151_batch(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    tokens = x.shape[0]
    if tokens <= 16:
        w1_waves = 4
        max_mt = 1
    else:
        w1_waves = 8
        max_mt = 3
    return flydsl_wmma1151_v3_experts(
        x,
        w1,
        s1,
        w2,
        s2,
        topk_ids,
        topk_weights,
        clamp_scale,
        output=output,
        w1_waves=w1_waves,
        max_mt=max_mt,
    )
