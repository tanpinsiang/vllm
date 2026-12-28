# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strix Halo (gfx1151) Glimmer kernel warmup routines."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.models.muse_glimmer.amd.warmup_rdna_common import warmup_rdna_common

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _warmup_glimmer_gfx11_mlp_v4(model_runner: GPUModelRunner) -> None:
    if not envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4 or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return
    from vllm.models.muse_glimmer.amd.int4_gfx11_mlp_v4_flydsl import (
        warm_up_gfx11_mlp_v4_model,
    )

    warm_up_gfx11_mlp_v4_model(model_runner.model)


def warmup(model_runner: GPUModelRunner) -> None:
    """Run all Strix Halo (gfx1151) Glimmer pre-capture warmup routines."""
    warmup_rdna_common(model_runner)
    _warmup_glimmer_gfx11_mlp_v4(model_runner)
