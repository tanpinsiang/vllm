# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5's non-gated dense and shared feed-forward layers on ROCm."""

import math

import torch
from torch import nn

from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
    _FP8_MAX,
    _TINY,
    _quant_mxfp8_tile,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX950
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice


@triton.jit
def _relu2_mxfp8(
    X,
    Q,
    S,
    count,
    clamp: tl.constexpr,
    MAX: tl.constexpr,
    TINY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < count, other=0.0).to(tl.float32)
    y = tl.maximum(clamp * libdevice.tanh(x / clamp), 0.0)
    q, s = _quant_mxfp8_tile((y * y).to(tl.bfloat16)[None, :], MAX, TINY)
    blocks = tl.program_id(0) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(Q + offsets, tl.reshape(q, (BLOCK,)), offsets < count)
    tl.store(S + blocks, tl.reshape(s, (BLOCK // 32,)), blocks < count // 32)


def _quantized_relu2(x: torch.Tensor, clamp: float) -> QuantizedActivation:
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = x.new_empty((x.shape[0], x.shape[1] // 32), dtype=torch.uint8)
    block = 2048
    _relu2_mxfp8[(triton.cdiv(x.numel(), block),)](
        x, q, scale, x.numel(), clamp, _FP8_MAX, _TINY, block, num_warps=4
    )
    return QuantizedActivation(q, scale, x.dtype, x.shape, kMxfp8Dynamic)


def clamped_relu2(
    x: torch.Tensor, clamp_scale: float, *, round_clamp: bool = False
) -> torch.Tensor:
    """Apply the tanh clamp, then ReLU squared (not a hard clamp or gated op)."""
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_clamp:
        # Routed experts have a BF16 rounding point before the square.
        clamped = clamped.to(x.dtype).float()
    return clamped.relu().square().to(x.dtype)


class ClampedReLU2FeedForward(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(clamp_scale) or clamp_scale <= 0:
            raise ValueError("Mistral Large 5 requires a positive finite tanh clamp")
        self.clamp_scale = clamp_scale
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w1",
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w2",
            reduce_results=reduce_results,
        )
        # Tag ClampedReLU2 down projections (dense FFNs, shared experts, MTP
        # shared expert) so gfx1151 sparse-down repacking skips non-ReLU^2
        # projections of the same shape (such as SparseMQA o_proj).
        self.w2._rdna_relu2_down = True

    def forward(
        self, hidden_states: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        x, _ = self.w1(hidden_states)
        activation: torch.Tensor | QuantizedActivation
        if (
            GFX950
            and get_input_quant_key(self.w2) == kMxfp8Dynamic
            and x.ndim == 2
            and x.shape[1] % 128 == 0
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        ):
            activation = _quantized_relu2(x, self.clamp_scale)
        else:
            activation = clamped_relu2(x, self.clamp_scale)
        x, _ = self.w2(activation)
        return x
