# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-chip ROCm Glimmer warmup dispatcher.

Eliminates shared merge conflicts in `vllm/v1/worker/gpu/warmup.py` by
routing each AMD GPU architecture to its own dedicated warmup module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm import envs

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def warmup_glimmer_graph_kernels(model_runner: GPUModelRunner) -> None:
    """Warm Glimmer kernels needed by both profiling and serving captures."""
    if torch.version.hip is None:
        return
    from vllm import envs

    if envs.VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS and not envs.VLLM_BATCH_INVARIANT:
        from vllm.models.muse_glimmer.common.model import MuseGlimmerModel

        for module in model_runner.model.modules():
            if isinstance(module, MuseGlimmerModel):
                module.warmup_boundary_norms()
    if envs.VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE:
        from vllm.models.muse_glimmer.amd.warmup_mi355x import (
            warmup_glimmer_aiter_unified_verify,
        )

        warmup_glimmer_aiter_unified_verify(model_runner, batched_only=True)
    if envs.VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV:
        from vllm.models.muse_glimmer.amd.warmup_rdna_common import (
            warmup_rdna_target_qk_cache,
        )

        warmup_rdna_target_qk_cache(model_runner)


def warmup_glimmer_kernels(model_runner: GPUModelRunner) -> None:
    """Dispatch chip-specific ROCm/Glimmer warmup routines."""
    if torch.version.hip is None:
        return
    from vllm.platforms.rocm import (
        on_gfx950,
        on_gfx1100,
        on_gfx1151,
        on_gfx1201,
    )

    warmup_glimmer_graph_kernels(model_runner)

    if on_gfx950():
        from vllm.models.muse_glimmer.amd.warmup_mi355x import (
            warmup as warmup_mi355x,
        )

        warmup_mi355x(model_runner)
    elif on_gfx1201():
        from vllm.models.muse_glimmer.amd.warmup_rdna4 import (
            warmup as warmup_rdna4,
        )

        warmup_rdna4(model_runner)
    elif on_gfx1100():
        from vllm.models.muse_glimmer.amd.warmup_rdna3 import (
            warmup as warmup_rdna3,
        )

        warmup_rdna3(model_runner)
    elif on_gfx1151():
        from vllm.models.muse_glimmer.amd.warmup_strix import (
            warmup as warmup_strix,
        )

        warmup_strix(model_runner)

    if (
        envs.VLLM_ROCM_GLIMMER_LAST_LAYER_MLP_LOGITS_ONLY
        and model_runner.model_config.hf_config.model_type == "muse_glimmer"
        and model_runner.model_config.dtype == torch.bfloat16
        and model_runner.lora_config is None
    ):
        from vllm.models.muse_glimmer.amd.last_layer import warmup_logits_rows
        from vllm.models.muse_glimmer.common.model import MuseGlimmerModel

        for module in model_runner.model.modules():
            if isinstance(module, MuseGlimmerModel):
                warmup_logits_rows(module, model_runner.max_num_tokens)


def warmup_glimmer_aiter_unified_verify(model_runner: GPUModelRunner) -> None:
    """Delegate gfx950 AITER unified verify warmup to warmup_mi355x."""
    if torch.version.hip is None:
        return
    from vllm.models.muse_glimmer.amd.warmup_mi355x import (
        warmup_glimmer_aiter_unified_verify as _mi355x_aiter_verify,
    )

    _mi355x_aiter_verify(model_runner)


def should_keep_rdna_grammar_warmup() -> bool:
    """Keep grammar warmup on RDNA when RDNA_TREE_GRAPH_FIX pre-warms Tree kernels."""
    if not envs.VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX or torch.version.hip is None:
        return False
    from vllm.platforms.rocm import _ON_GFX950

    return not _ON_GFX950
