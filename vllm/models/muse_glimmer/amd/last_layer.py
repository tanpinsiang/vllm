# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager prefill row selection for the final Glimmer feed-forward block."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.models.muse_glimmer.common.model import MuseGlimmerModel
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

logger = init_logger(__name__)
_LOGITS_ROWS = "glimmer_last_layer_logits_rows"


def prepare_last_layer_mlp(runner: GPUModelRunner, batch: InputBatch) -> None:
    """Publish the global (before TP sampler sharding) rows for this forward."""
    if (
        not batch.has_prefill
        or batch.decode_graph_eligible
        or not runner.is_last_pp_rank
        or runner.is_pooling_model
        or runner.aux_output_connector is not None
        or runner.pcp_manager is not None
        or runner.use_dcp
        or runner.lora_config is not None
        or runner.fast_prefill is not None
        or (runner.adaptive_verification is not None and batch.num_draft_tokens)
    ):
        return
    if runner.speculator is not None and not (
        runner.use_aux_hidden_state_outputs
        and getattr(runner.speculator, "_speculator_name", None) == "DFlash2"
    ):
        return
    publish_logits_rows(
        batch, runner.prompt_logprobs_worker, runner.speculator is not None
    )


def publish_logits_rows(
    batch: InputBatch, scoring: PromptLogprobsWorker | None, needs_aux: bool
) -> None:
    # Both prompt scorers can consume rows outside batch.logits_indices.
    if (
        scoring is not None
        and not scoring.uses_prompt_logprobs[batch.idx_mapping_np].any()
        and not scoring.token_id_scores
    ):
        get_forward_context().additional_kwargs[_LOGITS_ROWS] = (
            batch.logits_indices,
            needs_aux,
        )


_CANDIDATE_KS = (1, 2, 4, 8, 16)


def logits_rows(
    model: MuseGlimmerModel, rows: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        rows <= 64
        or not is_forward_context_available()
        or not get_pp_group().is_last_rank
        or model.end_layer - 1 in model.aux_hidden_state_layers
        or model.end_layer in model.aux_hidden_state_layers
    ):
        return None
    ctx = get_forward_context()
    if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return None
    selection = ctx.additional_kwargs.get(_LOGITS_ROWS)
    if selection is None:
        return None
    indices, needs_aux = selection
    if needs_aux and not any(
        0 <= i < model.end_layer for i in model.aux_hidden_state_layers
    ):
        return None
    k = indices.numel()
    if k >= rows:
        return None
    if indices.is_cuda and torch.cuda.is_current_stream_capturing():
        return None
    if k == 0 or (rows, k) in model.logits_only_shapes:
        exec_indices = indices
    else:
        padded_k = next(
            (
                cand
                for cand in _CANDIDATE_KS
                if cand > k and (rows, cand) in model.logits_only_shapes
            ),
            None,
        )
        if padded_k is None or padded_k >= rows:
            return None
        pad = torch.zeros(padded_k - k, dtype=indices.dtype, device=indices.device)
        exec_indices = torch.cat((indices, pad))
    logger.info_once(
        "Glimmer last-layer MLP selecting %d of %d rows (exec=%d).",
        k,
        rows,
        exec_indices.numel(),
    )
    return indices, exec_indices


@torch.inference_mode()
def warmup_logits_rows(model: MuseGlimmerModel, max_rows: int) -> None:
    """Check the actual loaded weights and kernel dispatch before enabling a shape."""
    if (
        not get_pp_group().is_last_rank
        or max_rows <= 64
        or model.start_layer == model.end_layer
    ):
        return
    layer = model.layers[model.end_layer - 1]
    device = model.norm.weight.device
    generator = torch.Generator(device=device).manual_seed(0)
    fuse = model.fuse_across_layers and model.end_layer - model.start_layer > 1
    boundary = (
        fuse
        and envs.VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS
        and current_platform.is_rocm()
        and not envs.VLLM_BATCH_INVARIANT
    )

    def run(x, residual):
        h, norm_out = layer.post_attention(
            x,
            residual,
            fuse=fuse,
            next_input_norm=model.norm if boundary else None,
        )
        out = norm_out if boundary else model.norm(h)
        return out.view(torch.uint8)

    # Different M can change GEMM reductions or select a different quantizer.
    # Compare several distinct rows per size without advancing the sampling RNG.
    shapes = []
    checks = []
    for m in sorted({max_rows, 1024, 2048, 4096, 8192, 16384}):
        if m > max_rows:
            continue
        x, residual = torch.randn(
            (2, m, model.config.hidden_size),
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        reference = run(x, residual)[-16:].clone()
        for k in _CANDIDATE_KS:
            parts = [
                run(x[i : i + k], residual[i : i + k]) for i in range(m - 16, m, k)
            ]
            shapes.append((m, k))
            checks.append((torch.cat(parts) == reference).all())
    # Agree once at startup. Never inspect device values on the serving path.
    passed = torch.stack(checks).to(device="cpu", dtype=torch.int32)
    tp = get_tp_group()
    if tp.world_size > 1:
        dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    model.logits_only_shapes = {
        shape for shape, ok in zip(shapes, passed.tolist()) if ok
    }
    logger.info(
        "Glimmer last-layer MLP byte-matched (M, K): %s",
        sorted(model.logits_only_shapes),
    )
