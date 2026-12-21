# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the routed latent norm and up projection on the gfx950 TP1 side stream.

At TP1 the routed latent needs no reduction, so the side stream can finish
the routed branch (RMSNorm + BF16 768->3072) before it records its done
event. The main stream then joins on a model-width result and skips the two
post-join kernels. Every kernel, shape and input is the same as on the
default path, only the stream changes.
"""

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.models.mistral.mistral_large5.amd import rdna_decode
from vllm.models.mistral.mistral_large5.amd.moe import (
    MistralLatentMoE,
    _use_side_stream,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)


def _eligible(vllm_config: VllmConfig) -> bool:
    parallel = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    return (
        envs.VLLM_ROCM_ML5_TP1_ROUTE_UP
        and rdna_decode.GFX950
        and parallel.tensor_parallel_size == 1
        and parallel.world_size_across_dp == 1
        and parallel.prefill_context_parallel_size == 1
        and spec is not None
        and spec.method == "mtp"
        and spec.num_speculative_tokens == 3
    )


def latent_moe_class(vllm_config: VllmConfig) -> type[MistralLatentMoE]:
    """Target decoder MoE class; the draft keeps MistralLatentMoE."""
    return MistralLatentMoERouteUp if _eligible(vllm_config) else MistralLatentMoE


def _fork_up(shortcut: torch.Tensor, hidden: int, name: LayerNameType) -> torch.Tensor:
    moe = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    if not _use_side_stream(shortcut.shape[0], moe.overlap_max_rows):
        # Same kernels and inputs as the default path, on the main stream.
        return moe.route_up(shortcut)

    # Same start/done/record_stream protocol as moe._fork; ml5_join_inplace
    # waits on moe.done and keeps the result live on the main stream.
    moe.start.record()
    with torch.cuda.stream(moe.side):
        moe.start.wait()
        result = moe.route_up(shortcut)
        moe.done.record()
    shortcut.record_stream(moe.side)
    return result


def _fork_up_fake(
    shortcut: torch.Tensor, hidden: int, name: LayerNameType
) -> torch.Tensor:
    return shortcut.new_empty((shortcut.shape[0], hidden))


direct_register_custom_op(
    op_name="ml5_fork_route_up", op_func=_fork_up, fake_impl=_fork_up_fake
)


class MistralLatentMoERouteUp(MistralLatentMoE):
    """TP1 target MoE whose side stream returns the projected routed update."""

    def __init__(self, *, vllm_config: VllmConfig, **kwargs) -> None:
        super().__init__(vllm_config=vllm_config, **kwargs)
        self.route_up_active = (
            self.overlap
            and _eligible(vllm_config)
            and not self.merge_reductions
            and not self.prefill_overlap
            and not self.tp2_router
            and self.shortcut_norm is not None
            and (self.hidden_size, self.latent_size) == (3072, 768)
        )

    def route_up(self, shortcut: torch.Tensor) -> torch.Tensor:
        routed = self.local_route(shortcut, shortcut)
        routed, _ = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        return routed

    def fork(self, shortcut: torch.Tensor) -> torch.Tensor:
        if not self.route_up_active:
            return super().fork(shortcut)
        return torch.ops.vllm.ml5_fork_route_up(
            shortcut, self.hidden_size, _encode_layer_name(self.name)
        )

    def forward(
        self,
        ffn_input,
        router_input: torch.Tensor,
        down_proj_input,
        local: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if local is None or not self.route_up_active:
            return super().forward(ffn_input, router_input, down_proj_input, local)
        shared = self.shared_experts(ffn_input)
        torch.ops.vllm.ml5_join_inplace(
            local, shared, router_input, _encode_layer_name(self.name)
        )
        # TP1: the default path's routed all-reduce is the identity.
        return local, shared
