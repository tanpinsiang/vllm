# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from typing import NamedTuple

import torch


class GlimmerInt8Input(NamedTuple):
    codes: torch.Tensor
    scale: torch.Tensor
    sums: torch.Tensor


@cache
def _sigmoid_table(device: torch.device) -> torch.Tensor:
    from vllm.models.muse_glimmer.common.kernels import apply_packed_gate

    bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    gate = bits.view(torch.bfloat16).reshape(16, 4096)
    return apply_packed_gate(torch.ones_like(gate), gate).flatten()


def _run(
    x,
    width,
    mode,
    backend,
    eps=0.0,
    weight=None,
    residual=None,
    post=None,
    post_eps=0.0,
    gate=None,
    parallel=False,
):
    m = x.shape[0]
    quant = GlimmerInt8Input(
        x.new_empty((m, width), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m, width // 256), dtype=torch.int32),
    )
    residual_out = x.new_empty((m, width)) if residual is not None else None
    if m:
        peaks = None
        if parallel:
            from vllm.distributed import tensor_model_parallel_all_gather

            from .fuse_mlp_triton import row_peaks

            # Both K shards use the original per-token activation scale.
            # The quantizers read the rank peaks as adjacent values per row.
            peaks = tensor_model_parallel_all_gather(
                row_peaks(x, gate, mode)
            ).contiguous()
            if peaks.shape != (m, 2):
                raise ValueError(
                    "Glimmer shared INT4 activation quantization requires TP2"
                )
        options = {"peaks": peaks}
        if backend == "flydsl":
            from .fuse_mlp_flydsl import run

            if gate is not None:
                options["sigmoid_table"] = _sigmoid_table(x.device)
        else:
            from .fuse_mlp_triton import run
        other = gate if gate is not None else residual
        run(
            x,
            x if other is None else other,
            x if weight is None else weight,
            x if post is None else post,
            *quant,
            x if residual_out is None else residual_out,
            mode,
            eps,
            post_eps,
            **options,
        )
    return quant, residual_out


def fused_rms_norm_int8_quant(
    x, weight, eps, backend, residual=None, post_weight=None, post_eps=0.0
):
    mode = 3 if post_weight is not None else 2 if residual is not None else 0
    return _run(
        x, x.shape[1], mode, backend, eps, weight, residual, post_weight, post_eps
    )


def fused_silu_and_mul_int8_quant(x, backend, parallel=False, single_round=False):
    mode = 6 if single_round else 1
    return _run(x, x.shape[1] // 2, mode, backend, parallel=parallel)[0]


def fused_gate_int8_quant(x, gate, backend, parallel=False):
    return _run(x, x.shape[1], 4, backend, gate=gate, parallel=parallel)[0]


def tp_int8_quant(x):
    return _run(x, x.shape[1], 5, "triton", parallel=True)[0]
