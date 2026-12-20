# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 sparse MQA layer and paged attention backend for ROCm."""

import functools
from copy import copy
from dataclasses import dataclass, replace
from typing import ClassVar, Protocol, cast

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheConfig, CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.models.mistral.mistral_large5.amd import rdna_decode, verify_device
from vllm.models.mistral.mistral_large5.amd.indexer import MistralLarge5Indexer
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    HEAD_SIZE,
    write_bf16_rows,
    write_fp8_rows,
)
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_octave import (
    OCTAVE_FORMATS,
    octave_fp8_layers,
    octave_sparse_mqa,
    write_k4v4_rows,
)
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.registry import register_backend
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.dcp import MLADCPManager
from vllm.v1.attention.ops.rocm_octave import sign_bits
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout


@functools.cache
def _flydsl_prefill():
    try:
        from .rdna_sparse_mqa_prefill import flydsl_sparse_mqa_fp8_fwd
    except ImportError:
        return None
    return flydsl_sparse_mqa_fp8_fwd


def rdna_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use WMMA for the power-of-two FP8 cache written by this backend."""
    if GFX1151 and q.shape[0] >= 16 and attn_sink is None and num_splits in (None, 1):
        prefill = _flydsl_prefill()
        if prefill is not None:
            if out is None:
                out = q.new_empty(q.shape)
            if out.shape == q.shape and out.stride(-1) == 1:
                result = prefill(q, kv, indices, sm_scale, topk_length, out, num_splits)
                if result is not None:
                    return result
    return triton_sparse_mqa_fp8_fwd(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
    )


@functools.cache
def _gfx1201_flydsl_prefill():
    try:
        from .gfx1201_sparse_prefill import flydsl_sparse_mqa_fp8_fwd
    except ImportError:
        return None
    return flydsl_sparse_mqa_fp8_fwd


def gfx1201_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use WMMA for the power-of-two FP8 cache written by this backend."""
    if (
        rdna_decode.GFX1201
        and (rdna_decode.INVARIANT or q.shape[0] >= 32)
        and q.shape[1] == 8
        and attn_sink is None
        and num_splits in (None, 1)
    ):
        prefill = _gfx1201_flydsl_prefill()
        if prefill is not None:
            if out is None:
                out = q.new_empty(q.shape)
            if out.shape == q.shape and out.stride(-1) == 1:
                result = prefill(q, kv, indices, sm_scale, topk_length, out, num_splits)
                if result is not None:
                    return result
    return triton_sparse_mqa_fp8_fwd(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
    )


@functools.cache
def _gfx950_bf16_flydsl_prefill():
    try:
        from .sparse_mqa_bf16_prefill_gfx950 import (
            can_use_gfx950_bf16_prefill,
            flydsl_sparse_mqa_bf16_prefill_fwd,
        )
    except ImportError:
        return None
    return can_use_gfx950_bf16_prefill, flydsl_sparse_mqa_bf16_prefill_fwd


def gfx950_sparse_mqa_bf16_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact gfx950 FlyDSL BF16 sparse-MQA prefill (SPLITS=1 only)."""
    if attn_sink is None:
        entry = _gfx950_bf16_flydsl_prefill()
        if entry is not None:
            can_use, prefill = entry
            from vllm.utils.platform_utils import num_compute_units

            if can_use(
                q,
                kv,
                indices,
                topk_length,
                out,
                num_splits,
                num_cus=num_compute_units(q.device.index),
            ):
                return prefill(
                    q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
                )
    return triton_sparse_mqa_fwd(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
    )


@functools.cache
def _gfx950_fp8_flydsl_prefill():
    try:
        from .sparse_mqa_fp8_prefill_gfx950 import (
            can_use_gfx950_fp8_prefill,
            flydsl_sparse_mqa_fp8_prefill_fwd,
        )
    except ImportError:
        return None
    return can_use_gfx950_fp8_prefill, flydsl_sparse_mqa_fp8_prefill_fwd


def gfx950_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact gfx950 FlyDSL FP8-KV sparse-MQA prefill (SPLITS=1 only)."""
    if attn_sink is None:
        entry = _gfx950_fp8_flydsl_prefill()
        if entry is not None:
            can_use, prefill = entry
            from vllm.utils.platform_utils import num_compute_units

            if can_use(
                q,
                kv,
                indices,
                topk_length,
                out,
                num_splits,
                num_cus=num_compute_units(q.device.index),
            ):
                return prefill(
                    q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
                )
    return triton_sparse_mqa_fp8_fwd(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
    )


class MistralSparseMQABackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "octave_k3v3_compact",
        "octave_k4v4",
        "octave_k3v4",
    ]
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (
            KVCacheLayout.BLHNC,
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.BLNHC,
            KVCacheLayout.BHLNC,
            KVCacheLayout.LHBNC,
        )

    @staticmethod
    def get_name() -> str:
        return "MISTRAL_SPARSE_MQA_AMD"

    @staticmethod
    def get_impl_cls() -> type["SparseMQAImpl"]:
        return SparseMQAImpl

    @staticmethod
    def get_builder_cls() -> type["SparseMQAMetadataBuilder"]:
        return SparseMQAMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(64)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [HEAD_SIZE]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.kv_quant_mode.is_octave:
            fmt = OCTAVE_FORMATS[spec.kv_quant_mode.name.lower()]
            return replace(spec, state_content_bytes=fmt.slot_bytes)
        if spec.dtype == torch.uint8:
            spec = replace(spec, state_content_bytes=FP8_ROW_BYTES)
        return align_blocks_to_rows(spec)

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        return head_size_v == HEAD_SIZE

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return current_platform.is_rocm() and (capability.major, capability.minor) in (
            (9, 5),
            (11, 0),
            (11, 5),
            (12, 0),
        )

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True


register_backend("MISTRAL_SPARSE_MQA_AMD")(MistralSparseMQABackend)


@dataclass
class SparseMQAMetadata(AttentionMetadata):
    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    num_decode_tokens: int = 0


class SparseMQAMetadataBuilder(AttentionMetadataBuilder[SparseMQAMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.max_decode_len = max_decode_query_len(vllm_config)
        if kv_cache_spec.kv_quant_mode.is_octave:
            self._init_reorder_batch_threshold(supports_spec_as_decode=True)
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SparseMQAMetadata:
        cm = common_attn_metadata
        assert self.dcp_size == 1 or cm.dcp_local_seq_lens is not None
        num_decode_tokens = 0
        if self.reorder_batch_threshold is not None:
            _, _, num_decode_tokens, _ = split_decodes_and_prefills(
                cm, decode_threshold=self.reorder_batch_threshold
            )
        elif cm.max_query_len <= self.max_decode_len:
            num_decode_tokens = cm.num_actual_tokens
        return SparseMQAMetadata(
            cm.num_actual_tokens,
            cm.block_table_tensor,
            cm.slot_mapping,
            cm.token_to_req_indices(self.token_to_req_buffer),
            cm.seq_lens,
            cm.query_start_loc,
            num_decode_tokens,
        )

    def update_block_table(
        self,
        metadata: SparseMQAMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> SparseMQAMetadata:
        return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)


class _SparseMQAAttentionLayer(AttentionLayer, Protocol):
    topk_indices_buffer: torch.Tensor


class SparseMQAImpl(AttentionImpl[SparseMQAMetadata]):
    supports_dcp: bool = True
    can_return_lse_for_decode: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        verify_device()
        if alibi_slopes is not None or sliding_window is not None or logits_soft_cap:
            raise NotImplementedError("AMD sparse MQA requires unmodified logits")
        if attn_type != AttentionType.DECODER or self.pcp_world_size > 1:
            raise NotImplementedError(
                "AMD sparse MQA requires decoder attention without PCP"
            )
        if num_kv_heads != 1 or head_size != HEAD_SIZE:
            raise NotImplementedError("AMD sparse MQA requires one KV head of size 256")
        if kv_cache_dtype not in MistralSparseMQABackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                f"Unsupported AMD sparse MQA cache: {kv_cache_dtype}"
            )

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.is_fp8 = kv_cache_dtype == "fp8_ds_mla"
        self.octave_signs = None
        self.octave_fmt = OCTAVE_FORMATS.get(kv_cache_dtype)
        if self.octave_fmt is not None:
            if self.dcp_world_size > 1:
                raise NotImplementedError("Octave sparse MQA does not support DCP")
            with torch.device("cpu"):
                self.octave_signs = sign_bits(HEAD_SIZE).cuda()
        self.kernel = (
            triton_sparse_mqa_fp8_fwd if self.is_fp8 else triton_sparse_mqa_fwd
        )
        if self.is_fp8 and GFX1151:
            self.kernel = rdna_sparse_mqa_fp8_fwd
        self.decode_kernel = self.kernel
        if (
            rdna_decode.GFX1201
            and self.is_fp8
            and num_heads == 8
            and self.dcp_world_size == 1
        ):
            self.kernel = gfx1201_sparse_mqa_fp8_fwd
            if rdna_decode.INVARIANT:
                self.decode_kernel = self.kernel
        if self.is_fp8 and self.dcp_world_size == 1 and num_heads == 16:
            from vllm.platforms.rocm import on_gfx950

            if on_gfx950():
                from .sparse_mqa_gfx950 import hip_sparse_mqa_fp8_fwd, load_gfx950_mqa

                if load_gfx950_mqa() is not None:
                    self.decode_kernel = hip_sparse_mqa_fp8_fwd
        if (
            rdna_decode.GFX950
            and not self.is_fp8
            and self.octave_fmt is None
            and self.dcp_world_size == 1
            and 1 <= num_heads <= 16
            and envs.VLLM_MISTRAL_GFX950_BF16_MQA_PREFILL
            and _gfx950_bf16_flydsl_prefill() is not None
        ):
            self.kernel = gfx950_sparse_mqa_bf16_fwd
        vllm_config = get_current_vllm_config()
        if (
            rdna_decode.GFX950
            and self.is_fp8
            and self.octave_fmt is None
            and self.dcp_world_size == 1
            and num_heads == 16
            and envs.VLLM_MISTRAL_GFX950_FP8_MQA_PREFILL
            and vllm_config.parallel_config.tensor_parallel_size == 1
            and _gfx950_fp8_flydsl_prefill() is not None
        ):
            self.kernel = gfx950_sparse_mqa_fp8_fwd
        if self.is_fp8:
            config = vllm_config.model_config.hf_text_config
            self.fp8_kv_cache_scale_floor = float(
                getattr(config, "dsa_fp8_kv_cache_scale_floor", 0.0)
            )
        if self.dcp_world_size > 1:
            self.cp_kv_cache_interleave_size = (
                vllm_config.parallel_config.cp_kv_cache_interleave_size
            )
            self.dcp_manager = MLADCPManager(
                vllm_config=vllm_config,
                device=get_dcp_group().device,
                num_heads=num_heads,
                query_head_dim=head_size,
                output_head_dim=head_size,
                query_dtype=torch.bfloat16,
                output_dtype=torch.bfloat16,
                padded_num_heads=None,
                is_lse_base_on_e=True,
                use_pcp=False,
            )

    def do_kv_cache_update(
        self,
        layer: nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.octave_fmt is not None:
            assert self.octave_signs is not None
            if self.kv_cache_dtype == "octave_k4v4":
                write_k4v4_rows(key, value, kv_cache, slot_mapping, self.octave_signs)
                return
            torch.ops._C.octave_cache_store(
                key,
                value,
                kv_cache,
                slot_mapping,
                self.octave_signs,
                self.octave_signs,
                self.octave_fmt.kernel_code,
            )
        elif self.is_fp8:
            write_fp8_rows(
                key,
                value,
                kv_cache[:, 0],
                slot_mapping,
                scale_floor=self.fp8_kv_cache_scale_floor,
            )
        else:
            write_bf16_rows(key, value, kv_cache[:, 0], slot_mapping)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: SparseMQAMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "AMD sparse MQA does not fuse output quantization"
            )
        if attn_metadata is None:
            return output.zero_()
        tokens = attn_metadata.num_actual_tokens
        query, output = query[:tokens], output[:tokens]
        topk = cast(_SparseMQAAttentionLayer, layer).topk_indices_buffer[:tokens]
        token_to_req = attn_metadata.token_to_req[:tokens]
        if query.shape[0] < tokens and hasattr(layer, "mtp_prefill_rows"):
            selected = cast(torch.Tensor, layer.mtp_prefill_rows)[: query.shape[0]]
            topk = topk.index_select(0, selected)
            token_to_req = token_to_req.index_select(0, selected)
        if self.octave_fmt is not None:
            assert self.octave_signs is not None
            return octave_sparse_mqa(
                query,
                kv_cache,
                attn_metadata.block_table,
                token_to_req,
                topk,
                attn_metadata.num_decode_tokens,
                self.octave_signs,
                self.octave_fmt,
                self.scale,
                output,
            )
        page_size = kv_cache.shape[2]
        rows, block_stride = flat_kv_row_view(kv_cache[:, 0], page_size)
        args = (
            token_to_req,
            attn_metadata.block_table,
            topk,
        )
        if self.dcp_world_size > 1:
            indices, counts = triton_filter_and_convert_dcp_index(
                *args,
                dcp_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=self.cp_kv_cache_interleave_size,
                BLOCK_SIZE=page_size,
                BLOCK_STRIDE_ROWS=block_stride,
                NUM_TOPK_TOKENS=topk.shape[1],
                return_valid_counts=True,
            )
            assert self.dcp_manager.query_gather is not None
            query = self.dcp_manager.query_gather(query.contiguous())
            partial, _, lse = self.kernel(
                query,
                rows.unsqueeze(1),
                indices.unsqueeze(1),
                self.scale,
                topk_length=counts,
            )
            output.copy_(
                self.dcp_manager.combine(
                    partial,
                    lse,
                    seq_lens=attn_metadata.seq_lens,
                    query_start_loc=attn_metadata.query_start_loc,
                )
            )
        else:
            indices, counts = triton_convert_req_index_to_global_index(
                *args,
                BLOCK_SIZE=page_size,
                BLOCK_STRIDE_ROWS=block_stride,
                NUM_TOPK_TOKENS=topk.shape[1],
                return_valid_counts=True,
            )
            kernel = (
                self.decode_kernel
                if attn_metadata.num_decode_tokens == tokens
                else self.kernel
            )
            kernel(
                query,
                rows.unsqueeze(1),
                indices.unsqueeze(1),
                self.scale,
                topk_length=counts,
                out=output,
            )
        return output


def sparse_mqa_cache_config(
    vllm_config: VllmConfig, config: PreTrainedConfig, layer_idx: int | None
) -> CacheConfig:
    cache = vllm_config.cache_config
    if layer_idx is not None and layer_idx in octave_fp8_layers(vllm_config, config):
        cache = copy(cache)
        cache.cache_dtype = "fp8_ds_mla"
    return cache


class MistralSparseMQAAttention(nn.Module):
    """NoPE sparse MQA with TP-sharded Q and a replicated KV head."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        has_indexer: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
        layer_idx: int | None = None,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        total_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // total_heads)
        self.v_head_dim = getattr(config, "v_head_dim", None) or self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            total_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.qkv_proj",
            v_head_size=self.v_head_dim,
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.v_size = self.num_kv_heads * self.v_head_dim
        self.scaling = self.head_dim**-0.5
        self.o_proj = RowParallelLinear(
            total_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.skip_topk = False
        self.indexer = (
            MistralLarge5Indexer(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                prefix=f"{prefix}.indexer",
            )
            if has_indexer
            else None
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=sparse_mqa_cache_config(vllm_config, config, layer_idx),
            quant_config=vllm_config.quant_config,
            head_size_v=self.v_head_dim,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
            attn_backend=MistralSparseMQABackend,
        )
        self.attn.register_buffer(
            "topk_indices_buffer", topk_indices_buffer, persistent=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
        query_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            query_rows is not None
            and hasattr(self.qkv_proj, "weight_scale")
            and self.qkv_proj.weight_scale.dtype == torch.uint8
            and self.qkv_proj.weight.dtype == torch.float8_e4m3fn
        ):
            assert isinstance(hidden_states, torch.Tensor)
            w, s = self.qkv_proj.weight, self.qkv_proj.weight_scale
            q = torch.ops.vllm.rdna_mxfp8_linear(
                hidden_states.index_select(0, query_rows),
                w[: self.q_size],
                s[: self.q_size],
                None,
            )
            kv = torch.ops.vllm.rdna_mxfp8_linear(
                hidden_states, w[self.q_size :], s[self.q_size :], None
            )
            k, v = kv.split([self.kv_size, self.v_size], dim=-1)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
            if query_rows is not None:
                q = q.index_select(0, query_rows)
        if self.indexer is not None and not self.skip_topk:
            indexer_input = (
                hidden_states if normed_hidden_states is None else normed_hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output
