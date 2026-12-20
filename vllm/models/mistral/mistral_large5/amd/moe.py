# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5's routed latent shortcut and shared MLP for ROCm."""

from collections.abc import Callable
from functools import partial
from typing import Literal

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import envs
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, RoutedScaleMode
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.base_config import resolve_quant_method
from vllm.models.mistral.mistral_large5.amd import rdna_decode
from vllm.models.mistral.mistral_large5.amd.mlp import (
    ClampedReLU2FeedForward,
    clamped_relu2,
)
from vllm.models.mistral.mistral_large5.amd.wide_residual import WideResidualReadout
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    aux_stream,
    direct_register_custom_op,
)

RouterBiasSpace = Literal["logit", "score"]


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bias selects experts; unbiased sigmoid scores determine their weights."""
    del hidden_states
    if not renormalize:
        raise ValueError("ML5 sigmoid routing requires renormalization")
    if bias_space not in ("logit", "score"):
        raise ValueError(f"Unknown ML5 router bias space: {bias_space}")

    logits = gating_output.float()
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if (
        rdna_decode.USE_FUSED_DECODE
        and logits.is_cuda
        and bias_space == "score"
        and topk == 10
        and logits.shape[1] == 512
        and logits.shape[0] > 0
        and (rdna_decode.INVARIANT or logits.shape[0] <= rdna_decode.MAX_DECODE_TOKENS)
        and router_biases is not None
        and router_biases.shape == (512,)
        and router_biases.is_contiguous()
        and (is_padding is None or is_padding.is_contiguous())
    ):
        if rdna_decode.GFX950 and logits.dtype == router_biases.dtype == torch.float32:
            # Sigmoid inside the routing kernel, bit-exact with torch.sigmoid.
            return rdna_decode.route(
                logits.contiguous(),
                router_biases,
                is_padding,
                routed_scale,
                sigmoid=True,
            )
        return rdna_decode.route(
            logits.sigmoid().contiguous(), router_biases, is_padding, routed_scale
        )
    if (
        rdna_decode.GFX950
        and logits.is_cuda
        and bias_space == "score"
        and topk == 10
        and logits.dim() == 2
        and logits.shape[1] == 512
        and router_biases is not None
        and router_biases.shape == (512,)
        and logits.dtype == router_biases.dtype == torch.float32
    ):
        # One kernel for sigmoid + bias + stable top-10 + gather (bit-exact);
        # the weight normalization below stays on the torch ops.
        weights, ids = rdna_decode.route(
            logits.contiguous(),
            router_biases.contiguous(),
            None,
            routed_scale,
            sigmoid=True,
            normalize=False,
        )
        weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
        if is_padding is not None:
            weights = weights.masked_fill(is_padding[:, None], 0.0)
            ids = ids.masked_fill(is_padding[:, None], -1)
        return weights.contiguous(), ids.contiguous()
    scores = logits.sigmoid()
    if router_biases is None:
        keys = scores
    elif bias_space == "logit":
        keys = logits + router_biases.float()
    else:
        keys = scores + router_biases.float()
    # Match the checkpoint router's lower-expert-ID tie break.
    ids = torch.argsort(keys, dim=-1, descending=True, stable=True)[:, :topk]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
    ids = ids.to(torch.int32)
    if is_padding is not None:
        weights = weights.masked_fill(is_padding[:, None], 0.0)
        ids = ids.masked_fill(is_padding[:, None], -1)
    return weights.contiguous(), ids.contiguous()


def _tp2_route(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    gate: GateLinear,
    route: Callable,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the gate inside the MoE op, where the row count is concrete.

    local_route passes the replicated gate input here instead of logits.
    Only the gate and sigmoid selection are sharded. Every rank still runs
    its own expert projection on the full batch in original token order.
    """
    x = gating_output
    rows = x.shape[0]
    # Above 4096 the replicated gate uses a different reduction tree.
    if not (512 <= rows <= 4096 and x.dtype == torch.bfloat16):
        logits, _ = gate(x)
        return route(hidden_states, logits, topk, renormalize)

    count = (rows + 1) // 2
    start = get_tensor_model_parallel_rank() * count
    shard = slice(start, start + count)
    mask = get_moe_padding_mask(rows)
    logits, _ = gate(x[shard])
    weights, ids = route(
        hidden_states[shard],
        logits,
        topk,
        renormalize,
        is_padding=None if mask is None else mask[shard],
    )
    # Bitcast, never quantize. At 4096 tokens each rank sends 160 KiB.
    packed = torch.cat((weights.view(torch.int32), ids), dim=1)
    if packed.shape[0] < count:
        packed = torch.nn.functional.pad(packed, (0, 0, 0, 1))
    full = tensor_model_parallel_all_gather(packed, dim=0)[:rows]
    return full[:, :topk].contiguous().view(torch.float32), full[:, topk:].contiguous()


class ClampedReLU2TritonExperts(TritonExperts):
    """BF16 routed experts when the model is loaded without MXFP4."""

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            or TritonExperts._supports_activation(activation)
        )

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs,
    ) -> None:
        if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
            clamp = self.moe_config.activation_clamped_relu2_limit
            assert clamp is not None
            output.copy_(clamped_relu2(input, clamp, round_clamp=True))
        else:
            super().activation(activation, output, input, **kwargs)


class ClampedReLU2UnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    def __init__(self, moe: FusedMoEConfig) -> None:
        cls = ClampedReLU2TritonExperts
        supported, reason = cls.is_supported_config(
            cls, moe, None, None, moe.activation_format
        )
        if not supported or moe.moe_backend not in ("auto", "triton"):
            raise NotImplementedError(
                f"ROCm ML5 BF16 experts require Triton: {reason or moe.moe_backend}"
            )
        FusedMoEMethodBase.__init__(self, moe)
        self.unquantized_backend = UnquantizedMoeBackend.TRITON
        self.experts_cls = cls
        self.supports_pre_processed_weights = True


class ClampedReLU2RoutedExperts(RoutedExperts):
    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        method = (
            resolve_quant_method(quant_config, self, prefix)
            if quant_config is not None
            else None
        )
        if method is None or isinstance(method, UnquantizedFusedMoEMethod):
            return ClampedReLU2UnquantizedFusedMoEMethod(moe_config)
        assert isinstance(method, FusedMoEMethodBase)
        return method


def _use_side_stream(rows: int, max_rows: int) -> bool:
    # Warm up in eager mode. A fork must never cross a piecewise graph boundary.
    return (
        rows <= max_rows
        and not BreakableCUDAGraphCapture.is_active()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    )


def _use_prefill_late_fork(moe: "MistralLatentMoE", rows: int) -> bool:
    # At width 3072, 16384 BF16 rows reach the 96 MiB collective limit.
    return (
        moe.prefill_overlap
        and 4096 <= rows <= 16384
        and not BreakableCUDAGraphCapture.is_active()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    )


def _fork(shortcut: torch.Tensor, latent: int, name: LayerNameType) -> torch.Tensor:
    ctx = get_forward_context()
    moe = ctx.no_compile_layers[_resolve_layer_name(name)]
    rows = shortcut.shape[0]
    if _use_prefill_late_fork(moe, rows):
        # The join fills this buffer after the shared reduction is enqueued.
        return shortcut.new_empty((rows, latent))
    if not _use_side_stream(rows, moe.overlap_max_rows):
        return moe.local_route(shortcut, shortcut)

    # The join keeps this input live until the side stream finishes.
    moe.start.record()
    with torch.cuda.stream(moe.side):
        moe.start.wait()
        result = moe.local_route(shortcut, shortcut)
        moe.done.record()
    shortcut.record_stream(moe.side)
    return result


def _fork_fake(
    shortcut: torch.Tensor, latent: int, name: LayerNameType
) -> torch.Tensor:
    return shortcut.new_empty((shortcut.shape[0], latent))


def _prefill_shared_reduce(shared: torch.Tensor, name: LayerNameType) -> torch.Tensor:
    moe = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    if not _use_prefill_late_fork(moe, shared.shape[0]):
        return tensor_model_parallel_all_reduce(shared)

    from vllm.distributed.device_communicators.mi355x_large_ar import (
        overlap_shared_reduction,
    )

    # Let the side stream wait for the shared GEMMs without waiting for their sum.
    moe.start.record()
    with overlap_shared_reduction(shared):
        return tensor_model_parallel_all_reduce(shared)


def _join_inplace(
    local: torch.Tensor,
    shared: torch.Tensor,
    shortcut: torch.Tensor,
    name: LayerNameType,
) -> None:
    # Declare local mutated to order its consumers after the side-stream wait.
    ctx = get_forward_context()
    moe = ctx.no_compile_layers[_resolve_layer_name(name)]
    rows = local.shape[0]
    if _use_prefill_late_fork(moe, rows):
        with torch.cuda.stream(moe.side):
            moe.start.wait()
            local.copy_(moe.local_route(shortcut, shortcut))
            moe.done.record()
        shortcut.record_stream(moe.side)
        local.record_stream(moe.side)
    elif not _use_side_stream(rows, moe.overlap_max_rows):
        return
    moe.done.wait()
    local.record_stream(torch.cuda.current_stream())


direct_register_custom_op(op_name="ml5_fork", op_func=_fork, fake_impl=_fork_fake)
direct_register_custom_op(
    op_name="ml5_prefill_shared_reduce",
    op_func=_prefill_shared_reduce,
    fake_impl=lambda shared, name: torch.empty_like(shared),
)
direct_register_custom_op(
    op_name="ml5_join_inplace",
    op_func=_join_inplace,
    mutates_args=["local"],
    fake_impl=lambda local, shared, shortcut, name: None,
)


class MistralLatentMoE(nn.Module):
    """The routed and shared paths return separate, model-width updates."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        clamp_scale = config.activation_tanh_clamp_scale
        self.latent_size = latent_size
        self.hidden_size = hidden_size

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )
        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.router_biases = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space = getattr(config, "router_bias_space", "logit")
        if scoring == "sigmoid":
            score_bias = None
            custom_router = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
        else:
            if bias_space != "score":
                raise ValueError(f"{bias_space=} requires sigmoid routing")
            score_bias, custom_router = self.router_biases, None

        self.overlap = (
            rdna_decode.GFX950
            and uses_wide_residual
            and has_shortcut
            and not vllm_config.parallel_config.use_ubatching
            and vllm_config.parallel_config.data_parallel_size == 1
            and not vllm_config.parallel_config.enable_expert_parallel
        )
        parallel = vllm_config.parallel_config
        self.merge_reductions = (
            rdna_decode.GFX1201
            and reduce_results
            and parallel.tensor_parallel_size == 2
            and not parallel.enable_expert_parallel
            and parallel.data_parallel_size == 1
        )
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=custom_router,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            routed_experts_cls=ClampedReLU2RoutedExperts,
            # The latent norm is nonlinear; it must see the sum of all TP shards.
            reduce_results=not (self.overlap or self.merge_reductions),
        )
        self.overlap = self.overlap and self.experts.moe_config.skip_final_all_reduce
        self.merge_reductions = (
            self.merge_reductions and self.experts.moe_config.skip_final_all_reduce
        )
        self.tp2_router = (
            self.merge_reductions
            and hidden_size == 3072
            and num_experts == 512
            and config.num_experts_per_tok == 10
            and custom_router is not None
            and parallel.prefill_context_parallel_size == 1
            and not self.experts.routed_experts.quant_method.is_monolithic
            and isinstance(self.experts.router, CustomRoutingRouter)
        )
        if self.tp2_router:
            self.experts.router.custom_routing_function = partial(
                _tp2_route, gate=self.gate, route=custom_router
            )
        self.prefill_overlap = (
            self.overlap
            and envs.VLLM_ROCM_ML5_PREFILL_OVERLAP
            and envs.VLLM_ROCM_GFX950_LARGE_AR
            and envs.VLLM_MISTRAL_GFX950_MOE_PREFILL == "flydsl"
            and (hidden_size, latent_size, num_experts) == (3072, 768, 512)
            and config.num_experts_per_tok == 10
            and config.moe_intermediate_size == 4096
            and clamp_scale == 16.0
            and reduce_results
            and parallel.tensor_parallel_size == 2
            and parallel.world_size_across_dp == 2
            and parallel.prefill_context_parallel_size == 1
        )
        if self.overlap:
            self.overlap_max_rows = (
                64
                if parallel.world_size_across_dp == 1 and envs.VLLM_ROCM_ML5_OVERLAP_64
                else 32
            )
            if (
                envs.VLLM_ROCM_ML5_OVERLAP_128
                and parallel.world_size_across_dp == 1
                and vllm_config.speculative_config is not None
                and vllm_config.speculative_config.method == "mtp"
                and vllm_config.num_scheduled_spec_tokens == 1
            ):
                self.overlap_max_rows = 128
            self.name = prefix
            layers = vllm_config.compilation_config.static_forward_context
            if prefix in layers:
                raise ValueError(f"Duplicate layer name: {prefix}")
            layers[prefix] = self
            self.side = aux_stream()
            self.start = torch.cuda.Event()
            self.done = torch.cuda.Event()
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results
            and not (self.merge_reductions or self.prefill_overlap),
        )

    def local_route(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        if self.tp2_router:
            # Defer the dynamic shard decision to the custom routing callback.
            gate_input = router_input
        else:
            gate_input, _ = self.gate(router_input)
        x, _ = self.routed_expert_down_proj(down_proj_input)
        return self.experts(x, gate_input)

    def fork(self, shortcut: torch.Tensor) -> torch.Tensor:
        return torch.ops.vllm.ml5_fork(
            shortcut, self.latent_size, _encode_layer_name(self.name)
        )

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        local: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if local is not None:
            shared = self.shared_experts(ffn_input)
            if self.prefill_overlap:
                shared = torch.ops.vllm.ml5_prefill_shared_reduce(
                    shared, _encode_layer_name(self.name)
                )
            torch.ops.vllm.ml5_join_inplace(
                local, shared, router_input, _encode_layer_name(self.name)
            )
            routed = local
        else:
            routed = self.local_route(router_input, down_proj_input)
        if self.merge_reductions:
            shared = self.shared_experts(ffn_input)
            pair = torch.cat((routed.flatten(), shared.flatten()))
            merged = tensor_model_parallel_all_reduce(pair)
            split = routed.numel()
            routed = merged[:split].view_as(routed)
            shared = merged[split:].view_as(shared)
        elif self.overlap:
            routed = tensor_model_parallel_all_reduce(routed)
        routed, _ = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        if local is None and not self.merge_reductions:
            shared = self.shared_experts(ffn_input)
            if self.prefill_overlap:
                shared = tensor_model_parallel_all_reduce(shared)
        return routed, shared
