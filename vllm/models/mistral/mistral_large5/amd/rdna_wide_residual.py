# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compiled RDNA prefill for the three-stream BF16 decoder."""

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.mistral.mistral_large5.amd.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.amd.model import MistralLarge5Model
from vllm.models.mistral.mistral_large5.amd.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1201
from vllm.models.mistral.mistral_large5.amd.wide_residual import (
    WideResidualConnection,
    WideResidualReadout,
)
from vllm.utils.torch_utils import direct_register_custom_op

if GFX1201:
    from .wide_residual_flydsl_gfx1201 import wide_residual_step
else:
    from .wide_residual_flydsl import wide_residual_step


def _gfx1151_wide_residual_step_fake(
    streams: torch.Tensor,
    u1: torch.Tensor | None,
    wl1: torch.Tensor | None,
    retl1: torch.Tensor | None,
    u2: torch.Tensor | None,
    u2_extra: torch.Tensor | None,
    wl2: torch.Tensor | None,
    retl2: torch.Tensor | None,
    rl0: torch.Tensor,
    w0: torch.Tensor,
    rl1: torch.Tensor | None,
    w1: torch.Tensor | None,
    write_mode: int,
    store_streams: bool,
    round_s_bf16: bool,
    max_forget: float,
    eps0: float,
    eps1: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = streams.shape[0]
    new_streams = (
        streams.new_empty(streams.shape) if store_streams else streams.new_empty((0,))
    )
    out0 = streams.new_empty((rows, 3072))
    out1 = (
        streams.new_empty((rows, 3072)) if rl1 is not None else streams.new_empty((0,))
    )
    return new_streams, out0, out1


direct_register_custom_op(
    op_name="mistral_large5_amd_gfx1151_wide_residual_step",
    op_func=wide_residual_step,
    fake_impl=_gfx1151_wide_residual_step_fake,
)


PendingWideResidualWrite = tuple[
    WideResidualConnection,
    torch.Tensor,
    WideResidualConnection | None,
    torch.Tensor | None,
    torch.Tensor | None,
]


def _step(
    streams: torch.Tensor,
    *,
    pending: PendingWideResidualWrite | None,
    read0: WideResidualReadout,
    norm0: RMSNorm,
    read1: WideResidualReadout | None = None,
    norm1: RMSNorm | None = None,
    store_streams: bool = False,
    round_streams_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Apply pending writes before mixing and normalizing one or two inputs."""
    if pending is None:
        write_mode = 0
        u1 = wl1 = retl1 = u2 = u2_extra = wl2 = retl2 = None
        max_forget = 0.0
    else:
        conn1, u1, conn2, u2, u2_extra = pending
        wl1 = conn1.write_logit
        retl1 = conn1.retention_logit
        max_forget = float(conn1.max_forget)
        if conn2 is None:
            write_mode = 1
            u2 = u2_extra = wl2 = retl2 = None
        else:
            assert u2 is not None
            assert conn2.max_forget == conn1.max_forget, (
                "Chained wide-residual write requires matching max_forget"
            )
            write_mode = 2
            wl2 = conn2.write_logit
            retl2 = conn2.retention_logit

    rl1 = read1.read_logit if read1 is not None else None
    w1 = norm1.weight if norm1 is not None else None
    eps1 = float(norm1.variance_epsilon) if norm1 is not None else 0.0

    new_streams, out0, out1 = (
        torch.ops.vllm.mistral_large5_amd_gfx1151_wide_residual_step(
            streams,
            u1,
            wl1,
            retl1,
            u2,
            u2_extra,
            wl2,
            retl2,
            read0.read_logit,
            norm0.weight,
            rl1,
            w1,
            write_mode,
            store_streams,
            round_streams_bf16,
            max_forget,
            float(norm0.variance_epsilon),
            eps1,
        )
    )
    return (
        new_streams if store_streams else streams,
        out0,
        out1 if read1 is not None else None,
    )


@support_torch_compile
class WideResidualPrefill(nn.Module):
    """Keep the fused prefill graph separate from the decode graph."""

    def __init__(
        self, *, vllm_config: VllmConfig, model: MistralLarge5Model, prefix: str = ""
    ) -> None:
        super().__init__()
        # Do not register the trunk a second time in the state dict.
        self._trunk = (model,)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        model = self._trunk[0]
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = model.embed_input_ids(input_ids)
        residual_streams = inputs_embeds.repeat(1, model.num_residual_streams)

        # Materialize the streams only at layer boundaries. The FFN reads
        # the attention update directly, before the chained residual write.
        pending: PendingWideResidualWrite | None = None
        for idx in range(model.start_layer, model.end_layer):
            layer = model.layers[idx]
            shortcut = local = None
            if isinstance(layer.mlp, MistralLatentMoE):
                assert layer.mlp.shortcut_wide_residual is not None
                assert layer.mlp.shortcut_norm is not None
                residual_streams, normed, shortcut = _step(
                    residual_streams,
                    pending=pending,
                    read0=layer.attention_wide_residual,
                    norm0=layer.input_layernorm,
                    read1=layer.mlp.shortcut_wide_residual,
                    norm1=layer.mlp.shortcut_norm,
                    store_streams=(pending is not None),
                )
                assert shortcut is not None
                if layer.mlp.overlap:
                    local = layer.mlp.fork(shortcut)
            else:
                residual_streams, normed, _ = _step(
                    residual_streams,
                    pending=pending,
                    read0=layer.attention_wide_residual,
                    norm0=layer.input_layernorm,
                    store_streams=(pending is not None),
                )

            if isinstance(layer.self_attn, MistralGDPAttention):
                attn_update = layer.self_attn(positions, normed)
            else:
                attn_update = layer.self_attn(normed, normed_hidden_states=normed)

            if layer.mlp is None:
                pending = (layer.attention_wide_residual, attn_update, None, None, None)
                continue

            assert layer.ffn_wide_residual is not None
            assert layer.post_attention_layernorm is not None
            _, ffn_input, _ = _step(
                residual_streams,
                pending=(layer.attention_wide_residual, attn_update, None, None, None),
                read0=layer.ffn_wide_residual,
                norm0=layer.post_attention_layernorm,
                store_streams=False,
                round_streams_bf16=False,
            )
            if isinstance(layer.mlp, MistralLatentMoE):
                assert shortcut is not None
                routed, shared = layer.mlp(ffn_input, shortcut, shortcut, local)
                pending = (
                    layer.attention_wide_residual,
                    attn_update,
                    layer.ffn_wide_residual,
                    routed,
                    shared,
                )
            else:
                ffn_update = layer.mlp(ffn_input)
                pending = (
                    layer.attention_wide_residual,
                    attn_update,
                    layer.ffn_wide_residual,
                    ffn_update,
                    None,
                )

        _, normed_out, _ = _step(
            residual_streams,
            pending=pending,
            read0=model.wide_residual_readout,
            norm0=model.norm,
            store_streams=False,
            round_streams_bf16=(pending is not None),
        )
        return normed_out
