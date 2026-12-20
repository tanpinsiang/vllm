# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NemoChonk's wide residual stream operations on ROCm."""

import torch
from torch import nn

from vllm import envs
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX950
from vllm.triton_utils import tl, triton

FUSED_WIDE = (
    GFX950
    and envs.VLLM_MISTRAL_WIDE_RES_FLYDSL
    and envs.VLLM_ROCM_USE_AITER
    and envs.VLLM_ROCM_USE_AITER_RMSNORM
    and not envs.VLLM_BATCH_INVARIANT
)
if FUSED_WIDE:
    try:
        from . import wide_residual_flydsl_gfx950  # noqa: F401
    except ImportError:
        FUSED_WIDE = False


def quantized_input(q: torch.Tensor, scale: torch.Tensor) -> QuantizedActivation:
    return QuantizedActivation(q, scale, torch.bfloat16, q.shape, kMxfp8Dynamic)


@triton.jit
def _dual_read_norm(X, G0, G1, W0, W1, Out, eps: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    logits = tl.where(branch == 0, G0, G1)
    weight = tl.where(branch == 0, W0, W1)
    col = tl.arange(0, 4096)
    mixed = tl.full((4096,), 0.0, tl.float32)
    for i in tl.static_range(3):
        gate = tl.sigmoid(tl.load(logits + i)).to(tl.bfloat16)
        val = tl.load(X + (row * 3 + i) * H + col, col < H, 0)
        mixed += val.to(tl.float32) * gate.to(tl.float32)
    # Keep the rounding point between the residual read and RMSNorm.
    mixed = mixed.to(tl.bfloat16).to(tl.float32)
    normalized = mixed * tl.rsqrt(tl.sum(mixed * mixed, 0) / H + eps)
    out = normalized * tl.load(weight + col, col < H, 0).to(tl.float32)
    tl.store(Out + (branch * tl.num_programs(0) + row) * H + col, out, col < H)


class WideResidualReadout(nn.Module):
    """Mix the residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float()).to(residuals.dtype)
        return torch.matmul(factors, residuals)

    def read_normed(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(self.read(hidden_states).to(norm.weight.dtype))

    def read_normed_pair(
        self,
        hidden_states: torch.Tensor,
        norm: RMSNorm,
        shortcut: "WideResidualReadout",
        shortcut_norm: RMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            GFX950
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
            and self.num_residuals == shortcut.num_residuals == 3
            and hidden_states.shape[1] == 3 * 3072
            and hidden_states.is_contiguous()
            and hidden_states.dtype == norm.weight.dtype == torch.bfloat16
            and shortcut_norm.weight.dtype == torch.bfloat16
            and norm.variance_epsilon == shortcut_norm.variance_epsilon
        ):
            rows = hidden_states.shape[0]
            out = hidden_states.new_empty((2, rows, 3072))
            _dual_read_norm[(rows, 2)](
                hidden_states,
                self.read_logit,
                shortcut.read_logit,
                norm.weight,
                shortcut_norm.weight,
                out,
                norm.variance_epsilon,
                3072,
                num_warps=4,
            )
            return out[0], out[1]
        return (
            self.read_normed(hidden_states, norm),
            shortcut.read_normed(hidden_states, shortcut_norm),
        )


class WideResidualConnection(WideResidualReadout):
    """Write a sublayer update back to the residual streams."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.empty(num_residuals, dtype=torch.float32)
        )

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = 2 * torch.sigmoid(self.write_logit.float())
        write = write.to(residuals.dtype).view(shape)
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        retention = retention.to(residuals.dtype).view(shape)
        return torch.addcmul(
            residuals * retention,
            update.to(residuals.dtype).unsqueeze(-2),
            write,
        ).flatten(-2)

    def write_read_norm(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        extra: torch.Tensor | None,
        reader: WideResidualReadout,
        norm: RMSNorm,
        *,
        shortcut: WideResidualReadout | None = None,
        shortcut_norm: RMSNorm | None = None,
        consumer: nn.Module | None = None,
        ffn: bool = False,
        final: bool = False,
    ):
        quant = consumer is not None and get_input_quant_key(consumer) == kMxfp8Dynamic
        outputs = torch.ops.vllm.ml5_write_read_norm(
            streams,
            update,
            extra,
            self.write_logit,
            self.retention_logit,
            reader.read_logit,
            norm.weight,
            self.max_forget,
            norm.variance_epsilon,
            shortcut.read_logit if shortcut is not None else None,
            shortcut_norm.weight if shortcut_norm is not None else None,
            quant,
            ffn,
            final,
        )
        activation = quantized_input(*outputs[-2:]) if quant else outputs[1]
        return (
            outputs[0],
            activation,
            outputs[1] if shortcut is not None else None,
            outputs[2] if shortcut is not None else None,
        )
