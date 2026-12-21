# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 Gated DeltaProduct on ROCm."""

import functools

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, VllmConfig
from vllm.config.model import ModelDType
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    create_conv_temporal_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.utils import gfx950_exact_bf16
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.mistral.mistral_large5.amd import rdna_decode
from vllm.models.mistral.mistral_large5.amd.gdp_chunk_o import gdp_chunk_fwd_o
from vllm.models.mistral.mistral_large5.amd.gdp_conv_prep import (
    gdp_conv_prep,
    gdp_conv_prep_supported,
)
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    async_tensor_h2d,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.kv_cache_interface import MambaSpec


def compute_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    g = -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())
    return g if lower_bound is None else g.clamp_min(lower_bound)


def _expand_gates(
    g: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads, updates = beta.shape
    expanded = g.new_zeros(tokens, updates, heads)
    expanded[:, 0] = g
    return (
        expanded.view(1, tokens * updates, heads),
        beta.transpose(1, 2).reshape(1, tokens * updates, heads),
    )


def _expand_householder_updates(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translate GDP into GDN steps: decay at the first, read at the last."""
    updates = k.size(2)
    if updates == 1:
        return (
            q.unsqueeze(0),
            k.squeeze(2).unsqueeze(0),
            v.squeeze(2).unsqueeze(0),
            g.unsqueeze(0),
            beta.squeeze(2).unsqueeze(0),
        )
    expanded_q = q.new_zeros(q.size(0), updates, *q.shape[1:])
    expanded_q[:, -1] = q
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        *_expand_gates(g, beta),
    )


@tensor_cache
def _prefill_chunks(
    cu_seqlens: torch.Tensor, updates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # FLA infers sequence IDs from nonempty chunks; supply explicit IDs to
    # preserve them even if a packed batch has an empty sequence.
    with gpu_sync_allowed():
        lengths = cu_seqlens.diff().tolist()
    indices = [
        (seq, chunk)
        for seq, length in enumerate(lengths)
        for chunk in range(cdiv(length * updates, FLA_CHUNK_SIZE))
    ]
    chunks = torch.tensor(indices, dtype=cu_seqlens.dtype, device="cpu").reshape(-1, 2)
    return cu_seqlens * updates, async_tensor_h2d(chunks, device=cu_seqlens.device)


@functools.cache
def _flydsl_pack_qkv():
    try:
        from vllm.models.mistral.mistral_large5.amd.rdna_gdp_prefill import pack_qkv
    except ImportError:
        return None
    return pack_qkv


@functools.cache
def _gfx1201_flydsl_chunk():
    try:
        from .gfx1201_gdp import gdp_prefill_flydsl
    except ImportError:
        return None
    return gdp_prefill_flydsl


@functools.cache
def _gfx1201_flydsl_fused():
    try:
        from .gfx1201_gdp_fused import (
            gdp_conv_norm_prefill_flydsl,
            gdp_conv_norm_prefill_supported,
        )
    except ImportError:
        return None
    return gdp_conv_norm_prefill_flydsl, gdp_conv_norm_prefill_supported


@functools.cache
def _gfx950_flydsl_fused():
    try:
        from .gfx950_gdp_fused import (
            gdp_prefill_fused_gfx950,
            gdp_prefill_fused_gfx950_supported,
        )

        if envs.VLLM_ROCM_ML5_TP1_H24_PIPELINE:
            from .gfx950_gdp_h24_pipeline import (
                gdp_prefill_h24_pipeline as gdp_prefill_fused_gfx950,
            )
    except ImportError:
        return None
    return gdp_prefill_fused_gfx950, gdp_prefill_fused_gfx950_supported


@functools.cache
def _flydsl_chunk():
    try:
        from .rdna_gdp_chunk import gdp_prefill_flydsl
    except ImportError:
        return None
    return gdp_prefill_flydsl


@functools.cache
def _flydsl_conv_prefill():
    try:
        from .rdna_gdp_chunk import try_gdp_conv_prefill
    except ImportError:
        return None
    return try_gdp_conv_prefill


def _can_chunk(q, k, v, g, beta, initial_state, cu_seqlens):
    tokens, heads = v.shape[:2]
    if (
        q.shape != (tokens, heads, 128)
        or k.shape != (tokens, heads, 3, 128)
        or v.shape[2:] != (3, 64)
        or g.shape != (tokens, heads)
        or beta.shape != (tokens, heads, 3)
        or not heads
        or cu_seqlens.numel() < 2
        or initial_state.shape != (cu_seqlens.numel() - 1, heads, 64, 128)
    ):
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        return False
    if k.stride(2) != 128 or v.stride(2) != 64:
        return False
    # FlyDSL raw buffer operations use signed 32-bit byte offsets.
    for i, x in enumerate((q, k, v, g, beta, initial_state)):
        if x.stride(-1) != 1:
            return False
        size = 2 if i < 3 else 4
        span = 1 + sum((n - 1) * s for n, s in zip(x.shape, x.stride()))
        if max(span, x.numel()) * size >= 1 << 31:
            return False
    return True


def gated_delta_net_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return packed token outputs and FP32 final states in [seq, head, V, K].

    Q is [token, qk_head, K]; K and V are [token, head, update, dim].
    Log decay and beta are [token, v_head] and [token, v_head, update].
    """
    tokens, heads, updates, value_dim = v.shape
    if not tokens:
        return q.new_empty(0, heads, value_dim), initial_state.float()
    if (
        rdna_decode.GFX1201
        and heads == 12
        and cu_seqlens.ndim == 1
        and _can_chunk(q, k, v, g, beta, initial_state, cu_seqlens)
    ):
        chunk = _gfx1201_flydsl_chunk()
        if chunk is not None:
            return chunk(q, k, v, g, beta, initial_state, cu_seqlens)
    if rdna_decode.GFX1151 and _can_chunk(q, k, v, g, beta, initial_state, cu_seqlens):
        chunk = _flydsl_chunk()
        if chunk is not None:
            return chunk(q, k, v, g, beta, initial_state, cu_seqlens)
    packed = None
    # Below 512 tokens launch overhead offsets the saving from fused packing.
    if rdna_decode.GFX1151 and tokens >= 512 and updates == 3:
        pack = _flydsl_pack_qkv()
        if pack is not None:
            packed = pack(q, k, v)
    if packed is None:
        q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    else:
        q, k, v = packed
        g, beta = _expand_gates(g, beta)
    step_starts, chunk_indices = _prefill_chunks(cu_seqlens, updates)
    output, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=step_starts,
        chunk_indices=chunk_indices,
        use_qk_l2norm_in_kernel=packed is None,
    )
    assert final_state is not None
    return output[0, updates - 1 :: updates], final_state


def gated_delta_net_prefill_compact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    updates: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """gated_delta_net_prefill for normalized operands from gdp_conv_prep:
    q [token, qk_head, K] (one row per token), k/v already expanded to GDN
    steps. Writes the token outputs into `out` [token, head, V] and returns
    the FP32 final states. Same FLA stages as chunk_gated_delta_rule, with
    the output stage evaluated only at the read (last) step of each token."""
    g, beta = _expand_gates(g, beta)
    step_starts, chunk_indices = _prefill_chunks(cu_seqlens, updates)
    chunks = dict(cu_seqlens=step_starts, chunk_indices=chunk_indices)
    g = chunk_local_cumsum(g, chunk_size=FLA_CHUNK_SIZE, **chunks)
    A = chunk_scaled_dot_kkt_fwd(
        k=k, beta=beta, g=g, output_dtype=torch.float32, **chunks
    )
    A = solve_tril(A=A, interleave=True, output_dtype=k.dtype, **chunks)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=g, **chunks)
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=True,
        tune_gfx950=True,
        **chunks,
    )
    assert final_state is not None and v_new is not None
    gdp_chunk_fwd_o(
        q, k, v_new, h, g, k.shape[-1] ** -0.5, step_starts, chunk_indices, out, updates
    )
    return final_state


def gated_delta_net_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Process ragged decode windows and store each token's state in its slot.

    Each window starts at slot `num_accepted_tokens - 1` (or slot zero in its
    block table when not speculating). Rows beyond the packed offsets are zero.
    """
    tokens, heads, updates, value_dim = v.shape
    if not tokens or not state_indices.size(0):
        return q.new_zeros(tokens, heads, value_dim)
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    # Reuse the token's slot for each step; the last update leaves its snapshot.
    # The recurrent op supports padded pool strides and must update the original.
    output, _ = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=query_start_loc * updates,
        ssm_state_indices=state_indices.repeat_interleave(updates, dim=1),
        num_accepted_tokens=(
            None if num_accepted_tokens is None else num_accepted_tokens * updates
        ),
        use_qk_l2norm_in_kernel=True,
    )
    output = output[0, updates - 1 :: updates]
    live = torch.arange(tokens, device=q.device) < query_start_loc[-1]
    return output.masked_fill(~live[:, None, None], 0)


def _gdp_projections(
    x: torch.Tensor, qkv: torch.Tensor, decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    module = gfx950_exact_bf16()
    if module is not None and (pair := module.try_gdp(x, qkv, decay)) is not None:
        return pair
    return rocm_unquantized_gemm_impl(x, qkv), rocm_unquantized_gemm_impl(x, decay)


def _gdp_projections_fake(x, qkv, decay):
    return x.new_empty((x.shape[0], qkv.shape[0])), x.new_empty(
        (x.shape[0], decay.shape[0])
    )


if rdna_decode.GFX950 and envs.VLLM_MISTRAL_BF16_FLYDSL:
    direct_register_custom_op(
        "ml5_gdp_projections", _gdp_projections, fake_impl=_gdp_projections_fake
    )


class MistralGDPAttention(GatedDeltaNetAttention):
    """Gated DeltaProduct with the same weights and cache ABI as Mistral 5."""

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str, reduce_results: bool = True
    ) -> None:
        config = vllm_config.model_config.hf_text_config
        super().__init__(config, vllm_config, prefix)
        self.config = config
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        num_key_heads = config.linear_num_key_heads
        # AITER's gated RMSNorm fusion discovers this global head count
        # through GatedDeltaNetAttention layers in the static forward context.
        self.num_v_heads = config.linear_num_value_heads
        self.local_k_heads = num_key_heads // self.tp_size
        self.local_v_heads = self.num_v_heads // self.tp_size

        self.q_dim = num_key_heads * self.head_k_dim
        self.k_dim = self.q_dim * self.num_householder
        self.output_dim = self.num_v_heads * self.head_v_dim
        self.v_dim = self.output_dim * self.num_householder
        qkv_dims = [self.q_dim, self.k_dim, self.v_dim]
        self.wqkv_gate = MergedColumnParallelLinear(
            self.hidden_size,
            [*qkv_dims, self.output_dim],
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.wqkv_gate",
        )
        self.w_decay_beta = MergedColumnParallelLinear(
            self.hidden_size,
            [self.num_v_heads, self.num_v_heads * self.num_householder],
            bias=False,
            prefix=f"{prefix}.w_decay_beta",
        )
        self.fuse_gdp_projections = (
            rdna_decode.GFX950
            and envs.VLLM_MISTRAL_BF16_FLYDSL
            and envs.VLLM_ROCM_USE_SKINNY_GEMM
            and rocm_aiter_ops.is_tgemm_enabled()
            and not envs.VLLM_BATCH_INVARIANT
            and num_compute_units() == 256
            and vllm_config.lora_config is None
            and isinstance(self.wqkv_gate.quant_method, UnquantizedLinearMethod)
            and isinstance(self.w_decay_beta.quant_method, UnquantizedLinearMethod)
            and gfx950_exact_bf16() is not None
            and self.wqkv_gate.bias is self.w_decay_beta.bias is None
        )
        self.o_proj = RowParallelLinear(
            self.output_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.conv1d = MergedColumnParallelLinear(
            self.conv_kernel_size, qkv_dims, bias=False, prefix=f"{prefix}.conv1d"
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=torch.float32)
        )
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        self.fuse_gfx1201_prefill = (
            rdna_decode.GFX1201
            and envs.VLLM_ROCM_ML5_GFX1201_GDP_PREFILL
            and not rdna_decode.INVARIANT
            and not envs.VLLM_BATCH_INVARIANT
            and self.local_k_heads == self.local_v_heads == 12
            and _gfx1201_flydsl_fused() is not None
        )
        self.o_norm = RMSNormGated(
            self.output_dim // self.tp_size,
            eps=config.rms_norm_eps,
            group_size=self.head_v_dim,
            norm_before_gate=False,
            activation="silu",
        )
        for parameter in (self.dt_bias, self.A_log, self.o_norm.weight):
            set_weight_attrs(parameter, {"weight_loader": sharded_weight_loader(0)})

        static_context = vllm_config.compilation_config.static_forward_context
        if prefix in static_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        static_context[prefix] = self

    @classmethod
    def state_shape(
        cls, config: PreTrainedConfig, tp_size: int, num_spec: int
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = (
            key_dim + config.linear_num_householder * (key_dim + value_dim)
        ) // tp_size
        conv_len = config.linear_conv_kernel_dim - 1 + num_spec
        conv_shape = (
            (conv_dim, conv_len) if is_conv_state_dim_first() else (conv_len, conv_dim)
        )
        return conv_shape, (
            config.linear_num_value_heads // tp_size,
            config.linear_value_head_dim,
            config.linear_key_head_dim,
        )

    @classmethod
    def state_dtype(
        cls, model_dtype: ModelDType | torch.dtype, cache_config: CacheConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        ssm_dtype = cache_config.mamba_ssm_cache_dtype
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            model_dtype,
            cache_config.mamba_cache_dtype,
            "float32" if ssm_dtype == "auto" else ssm_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.state_shape(self.config, self.tp_size, self.num_spec)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self.state_dtype(self.model_config.dtype, self.cache_config)

    def get_prefill_chunk_alignment(self) -> int:
        # A split inside the 16-token GDP tile changes the recurrent state.
        if rdna_decode.INVARIANT and self.local_v_heads == 12:
            return 16
        return super().get_prefill_chunk_alignment()

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        # The GDN base assumes equally sized Q and K and no repeated V.
        spec = MambaBase.get_kv_cache_spec(self, vllm_config)
        return create_conv_temporal_state_spec(
            spec,
            {
                "q": self.q_dim // self.tp_size,
                "k": self.k_dim // self.tp_size,
                "v": self.v_dim // self.tp_size,
            },
        )

    def _split_qkv(
        self, mixed_qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = mixed_qkv.split(
            [dim // self.tp_size for dim in (self.q_dim, self.k_dim, self.v_dim)],
            dim=-1,
        )
        return (
            q.unflatten(-1, (self.local_k_heads, self.head_k_dim)),
            k.unflatten(
                -1, (self.local_k_heads, self.num_householder, self.head_k_dim)
            ),
            v.unflatten(
                -1, (self.local_v_heads, self.num_householder, self.head_v_dim)
            ),
        )

    def _gates(self, gate_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        decay, beta = gate_logits.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        g = compute_log_decay(self.A_log, decay, self.dt_bias, self.decay_lower_bound)
        # Sigmoid on BF16 would round large update strengths up to one.
        beta = beta.unflatten(-1, (self.local_v_heads, self.num_householder))
        return g, beta.float().sigmoid()

    def _conv_state_and_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        weight = self.conv1d.weight
        assert isinstance(weight, torch.Tensor)
        return conv_state, weight

    def _decode(
        self,
        mixed_qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        slots: torch.Tensor,
        starts: torch.Tensor,
        accepted: torch.Tensor | None = None,
        *,
        convolve: bool = True,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if convolve:
            conv_state, conv_weight = self._conv_state_and_weight()
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weight,
                activation="silu",
                conv_state_indices=slots[:, 0],
                num_accepted_tokens=accepted,
                query_start_loc=starts,
                max_query_len=slots.size(1),
                out=torch.empty_like(mixed_qkv),
            )
        if out is None and rdna_decode.INVARIANT:
            out = mixed_qkv.new_empty(
                mixed_qkv.shape[0], self.local_v_heads, self.head_v_dim
            )
        max_tokens = rdna_decode.MAX_DECODE_TOKENS
        if accepted is not None and rdna_decode.GFX1151:
            max_tokens = 80
        if (
            rdna_decode.USE_FUSED_DECODE
            and out is not None
            and 0 < mixed_qkv.shape[0] <= max_tokens
            and (
                (accepted is None and slots.shape == (mixed_qkv.shape[0], 1))
                or (accepted is not None and rdna_decode.GFX950)
                or (
                    accepted is not None
                    and (rdna_decode.GFX1201 or rdna_decode.GFX1151)
                    and slots.stride(1) == 1
                )
            )
            and self.local_k_heads == self.local_v_heads
            and (self.head_k_dim, self.head_v_dim, self.num_householder) == (128, 64, 3)
            and self.decay_lower_bound is None
        ):
            rdna_decode.gdp_step(
                mixed_qkv,
                gate_logits,
                self.A_log,
                self.dt_bias,
                self.kv_cache[1],
                slots,
                out,
                starts,
                accepted,
            )
            return out
        q, k, v = self._split_qkv(mixed_qkv)
        g, beta = self._gates(gate_logits)
        result = gated_delta_net_decode(
            q, k, v, g, beta, self.kv_cache[1], slots, starts, accepted
        )
        return result if out is None else out.copy_(result)

    def _forward_non_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        slots = metadata.non_spec_state_indices_tensor
        starts = metadata.non_spec_query_start_loc
        assert slots is not None and starts is not None
        if not metadata.num_prefills:
            self._decode(mixed_qkv, gate_logits, slots[:, None], starts, out=output)
            return

        prefill_slots = metadata.prefill_state_indices
        prefill_starts = metadata.prefill_query_start_loc
        has_state = metadata.prefill_has_initial_state
        assert prefill_slots is not None and prefill_starts is not None
        assert has_state is not None

        conv_state, conv_weight = self._conv_state_and_weight()
        num_decodes = metadata.num_decode_tokens
        if (
            rdna_decode.GFX1151
            and envs.VLLM_ROCM_ML5_GDP_PREFILL
            and not num_decodes
            and not metadata.num_spec_decodes
            and 256 <= metadata.num_prefill_tokens <= 8192
            and (self.head_k_dim, self.head_v_dim, self.num_householder) == (128, 64, 3)
            and self.local_k_heads == self.local_v_heads == 24
            and (prefill := _flydsl_conv_prefill()) is not None
        ):
            n = metadata.num_prefills
            end = metadata.num_prefill_tokens
            g, beta = self._gates(gate_logits[:end])
            if prefill(
                mixed_qkv[:end],
                conv_weight,
                conv_state,
                g,
                beta,
                self.kv_cache[1],
                prefill_slots[:n],
                has_state[:n],
                prefill_starts[: n + 1],
                output[:end],
            ):
                output[end:].zero_()
                return
        if (
            rdna_decode.GFX950
            and not num_decodes
            and (self.head_k_dim, self.head_v_dim, self.num_householder) == (128, 64, 3)
            and self.local_k_heads == self.local_v_heads
            and mixed_qkv.dtype == torch.bfloat16
            and output.is_contiguous()
            and FLA_CHUNK_SIZE == 64
            and gdp_conv_prep_supported(mixed_qkv, conv_weight, conv_state)
        ):
            self._prefill_fused(
                metadata, mixed_qkv, gate_logits, output, conv_state, conv_weight
            )
            return
        separate_conv = metadata.convolve_decodes_separately
        first_conv = num_decodes if separate_conv else 0
        mixed_conv = causal_conv1d_fn(
            mixed_qkv[first_conv:].transpose(0, 1),
            conv_weight,
            bias=None,
            activation="silu",
            conv_states=conv_state,
            has_initial_state=(
                has_state if separate_conv else metadata.has_initial_state
            ),
            cache_indices=prefill_slots if separate_conv else slots,
            query_start_loc=prefill_starts if separate_conv else starts,
            metadata=metadata,
        ).transpose(0, 1)
        if num_decodes:
            decode_qkv = mixed_qkv if separate_conv else mixed_conv
            output[:num_decodes] = self._decode(
                decode_qkv[:num_decodes],
                gate_logits[:num_decodes],
                slots[:num_decodes, None],
                starts[: num_decodes + 1],
                convolve=separate_conv,
            )

        # Trailing zero-length graph padding owns no state pool slot.
        if prefill_slots.size(0) != metadata.num_prefills:
            prefill_slots = prefill_slots[: metadata.num_prefills]
            prefill_starts = prefill_starts[: metadata.num_prefills + 1]
            has_state = has_state[: metadata.num_prefills]
        ssm_state = self.kv_cache[1]
        initial_state = ssm_state[prefill_slots]
        initial_state.masked_fill_(~has_state[:, None, None, None], 0)
        prefill_end = num_decodes + metadata.num_prefill_tokens
        q, k, v = self._split_qkv(
            mixed_conv[num_decodes - first_conv : prefill_end - first_conv]
        )
        g, beta = self._gates(gate_logits[num_decodes:prefill_end])
        result, final_state = gated_delta_net_prefill(
            q, k, v, g, beta, initial_state, prefill_starts
        )
        output[num_decodes:prefill_end] = result
        ssm_state[prefill_slots] = final_state.to(ssm_state.dtype)
        output[prefill_end:].zero_()

    def _prefill_fused(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        output: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
    ) -> None:
        """Prefill-only batch: conv1d, GDN-step expansion and the QK L2 norm in
        one pass (gdp_conv_prep), then the chunked GDN with the output stage
        at the read steps only. Same results, bit for bit, as the conv1d +
        gated_delta_net_prefill path."""
        prefill_slots = metadata.prefill_state_indices
        prefill_starts = metadata.prefill_query_start_loc
        has_state = metadata.prefill_has_initial_state
        assert prefill_slots is not None and prefill_starts is not None
        assert has_state is not None
        # Trailing zero-length graph padding owns no state pool slot.
        if prefill_slots.size(0) != metadata.num_prefills:
            prefill_slots = prefill_slots[: metadata.num_prefills]
            prefill_starts = prefill_starts[: metadata.num_prefills + 1]
            has_state = has_state[: metadata.num_prefills]
        prefill_end = metadata.num_prefill_tokens
        if (
            rdna_decode.GFX950
            and envs.VLLM_ROCM_ML5_GFX950_GDP_PREFILL
            and not envs.VLLM_BATCH_INVARIANT
            and not rdna_decode.INVARIANT
            and prefill_end >= 256
            and (fused := _gfx950_flydsl_fused()) is not None
        ):
            run_fused, is_supported = fused
            ssm_state = self.kv_cache[1]
            g, beta = self._gates(gate_logits[:prefill_end])
            if is_supported(
                mixed_qkv[:prefill_end],
                conv_weight,
                conv_state,
                g,
                beta,
                ssm_state,
                output[:prefill_end],
                heads=self.local_v_heads,
            ):
                from vllm.third_party.flash_linear_attention.ops.index import (
                    prepare_chunk_offsets,
                )

                step_starts, chunk_indices = _prefill_chunks(
                    prefill_starts, self.num_householder
                )
                chunk_offsets = prepare_chunk_offsets(step_starts, FLA_CHUNK_SIZE).to(
                    torch.int32
                )
                run_fused(
                    mixed_qkv[:prefill_end],
                    conv_weight,
                    conv_state,
                    g,
                    beta,
                    ssm_state,
                    prefill_slots,
                    has_state,
                    prefill_starts,
                    output[:prefill_end],
                    step_starts,
                    chunk_indices,
                    chunk_offsets,
                )
                output[prefill_end:].zero_()
                return
        q, k, v = gdp_conv_prep(
            mixed_qkv[:prefill_end],
            conv_weight,
            conv_state,
            prefill_slots,
            has_state,
            prefill_starts,
            num_k_heads=self.local_k_heads,
            num_v_heads=self.local_v_heads,
            updates=self.num_householder,
            k_dim=self.head_k_dim,
            v_dim=self.head_v_dim,
        )
        ssm_state = self.kv_cache[1]
        initial_state = ssm_state[prefill_slots]
        initial_state.masked_fill_(~has_state[:, None, None, None], 0)
        g, beta = self._gates(gate_logits[:prefill_end])
        final_state = gated_delta_net_prefill_compact(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            prefill_starts,
            self.num_householder,
            out=output[:prefill_end],
        )
        ssm_state[prefill_slots] = final_state.to(ssm_state.dtype)
        output[prefill_end:].zero_()

    def _forward_core(
        self, mixed_qkv: torch.Tensor, gate_logits: torch.Tensor, output: torch.Tensor
    ) -> None:
        metadata_map = get_forward_context().attn_metadata
        if metadata_map is None:
            output.zero_()
            return
        assert isinstance(metadata_map, dict)
        metadata = metadata_map.get(self.prefix)
        if metadata is None:
            output.zero_()
            return
        assert isinstance(metadata, GDNAttentionMetadata)
        output = output.unflatten(-1, (self.local_v_heads, self.head_v_dim))

        has_non_spec = bool(metadata.num_prefills or metadata.num_decodes)
        if not metadata.num_spec_decodes:
            if has_non_spec:
                self._forward_non_spec(metadata, mixed_qkv, gate_logits, output)
            else:
                output.zero_()
            return

        slots = metadata.spec_state_indices_tensor
        starts = metadata.spec_query_start_loc
        accepted = metadata.num_accepted_tokens
        assert slots is not None and starts is not None and accepted is not None
        if not has_non_spec:
            # Keep full padded shapes for graph replay; offsets bound real work.
            self._decode(mixed_qkv, gate_logits, slots, starts, accepted, out=output)
            return

        spec_rows = metadata.spec_token_indx
        non_spec_rows = metadata.non_spec_token_indx
        assert spec_rows is not None and non_spec_rows is not None
        output[spec_rows] = self._decode(
            mixed_qkv[spec_rows], gate_logits[spec_rows], slots, starts, accepted
        )
        non_spec_output = output.new_empty(
            len(non_spec_rows), self.local_v_heads, self.head_v_dim
        )
        self._forward_non_spec(
            metadata,
            mixed_qkv[non_spec_rows],
            gate_logits[non_spec_rows],
            non_spec_output,
        )
        output[non_spec_rows] = non_spec_output
        output[len(spec_rows) + len(non_spec_rows) :].zero_()

    def _forward_core_fused(
        self,
        mixed_qkv: torch.Tensor,
        gate_logits: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Fuse conv, GDP and gated RMSNorm only for pure gfx1201 prefill."""
        metadata_map = get_forward_context().attn_metadata
        metadata = (
            metadata_map.get(self.prefix) if isinstance(metadata_map, dict) else None
        )
        if (
            isinstance(metadata, GDNAttentionMetadata)
            and metadata.num_prefills > 0
            and not metadata.num_decode_tokens
            and not metadata.num_spec_decodes
            and metadata.num_prefill_tokens >= 512
            and self.local_k_heads == self.local_v_heads == 12
            and (self.head_k_dim, self.head_v_dim, self.num_householder) == (128, 64, 3)
            and not self.o_norm.norm_before_gate
            and self.o_norm.activation in ("silu", "swish")
            and self.o_norm.group_size == self.head_v_dim
            and (fused := _gfx1201_flydsl_fused()) is not None
        ):
            prefill_slots = metadata.prefill_state_indices
            prefill_starts = metadata.prefill_query_start_loc
            has_state = metadata.prefill_has_initial_state
            assert prefill_slots is not None and prefill_starts is not None
            assert has_state is not None
            n = metadata.num_prefills
            prefill_slots = prefill_slots[:n]
            prefill_starts = prefill_starts[: n + 1]
            has_state = has_state[:n]
            end = metadata.num_prefill_tokens
            conv_state, conv_weight = self._conv_state_and_weight()
            g, beta = self._gates(gate_logits[:end])
            run_fused, is_supported = fused
            if is_supported(
                mixed_qkv[:end],
                conv_weight,
                conv_state,
                gate[:end],
                self.o_norm.weight,
                g,
                beta,
                self.kv_cache[1],
                output[:end],
                prefill_starts,
                heads=self.local_v_heads,
                min_tokens=512,
            ):
                run_fused(
                    mixed_qkv[:end],
                    conv_weight,
                    conv_state,
                    gate[:end],
                    self.o_norm.weight,
                    g,
                    beta,
                    self.kv_cache[1],
                    prefill_slots,
                    has_state,
                    prefill_starts,
                    output[:end],
                    rms_norm_eps=self.o_norm.eps,
                )
                output[end:].zero_()
                return
        self._forward_core(mixed_qkv, gate_logits, output)
        output.copy_(self.o_norm(output, gate))

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation | None = None,
    ) -> torch.Tensor:
        del positions
        if (
            self.fuse_gdp_projections
            and qkv_gate_input is None
            and hidden_states.is_cuda
        ):
            qkv_gate, gate_logits = torch.ops.vllm.ml5_gdp_projections(
                hidden_states, self.wqkv_gate.weight, self.w_decay_beta.weight
            )
        else:
            if qkv_gate_input is None:
                qkv_gate_input = hidden_states
            qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
            gate_logits = None
        output_dim = self.output_dim // self.tp_size
        mixed_qkv, gate = qkv_gate.split(
            [(self.q_dim + self.k_dim + self.v_dim) // self.tp_size, output_dim], dim=-1
        )
        if gate_logits is None:
            gate_logits, _ = self.w_decay_beta(hidden_states)
        output = hidden_states.new_empty(hidden_states.size(0), output_dim)
        if self.fuse_gfx1201_prefill and hidden_states.shape[0] >= 512:
            torch.ops.vllm.mistral_large5_amd_gdp_attention(
                mixed_qkv,
                gate_logits,
                output,
                layer_name=_encode_layer_name(self.prefix),
                gate=gate,
            )
            output, _ = self.o_proj(output)
            return output
        torch.ops.vllm.mistral_large5_amd_gdp_attention(
            mixed_qkv,
            gate_logits,
            output,
            layer_name=_encode_layer_name(self.prefix),
        )
        output, _ = self.o_proj(self.o_norm(output, gate))
        return output


@eager_break_during_capture
def mistral_large5_amd_gdp_attention(
    mixed_qkv: torch.Tensor,
    gate_logits: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
    gate: torch.Tensor | None = None,
) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    if gate is not None and layer.fuse_gfx1201_prefill:
        layer._forward_core_fused(mixed_qkv, gate_logits, gate, output)
    else:
        layer._forward_core(mixed_qkv, gate_logits, output)


direct_register_custom_op(
    op_name="mistral_large5_amd_gdp_attention",
    op_func=mistral_large5_amd_gdp_attention,
    mutates_args=["output"],
)
