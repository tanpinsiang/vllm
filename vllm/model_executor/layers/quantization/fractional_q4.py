# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fractional_q4: packed uint4 weights with a fractional zero point per group.

A weight is `(q + weight_offset) * weight_scale`, with q in 0..15 and one FP16
scale and offset per output row and 256 input columns. The Muse Glimmer 1.5
INT4 target was trained with INT8 activations on every linear layer (W4A8), its
DFlash2 assistant with BF16 activations (W4A16).

The functions `act_quant`, `w4a8` and `w4a16` here are the reference. They set
the numerics, not the speed: platform kernels are checked against them.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from vllm import envs
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

GROUP_SIZE = 256
_VISION_GROUP_SIZE = 32
_ACT_MIN_SCALE = 2.0**-24
# Bounds the reference's scratch memory: elements of one [groups, M, N] tile.
_REF_TILE = 1 << 23
_REF_ROWS = 4096


def unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    """[N, K / 2] bytes -> [N, K] codes. The low nibble is the even column."""
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def dequantize(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    """The BF16 weights the checkpoint was trained with."""
    q = unpack_uint4(packed).unflatten(-1, (scale.shape[-1], -1)).float()
    weight = (q + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)
    return weight.flatten(-2).to(torch.bfloat16)


def act_quant(
    x: torch.Tensor, group_size: int = GROUP_SIZE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric INT8 per token: x [M, K] -> codes [M, K] int8, scales [M]
    float32 (each an FP16 value), code sums per group [M, K / group] int32."""
    x = x.float()
    scale = (x.abs().amax(-1, keepdim=True) / 127.0).clamp(min=_ACT_MIN_SCALE)
    scale = scale.to(torch.float16).float()
    codes = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    sums = codes.unflatten(-1, (-1, group_size)).sum(-1, dtype=torch.int32)
    return codes, scale.squeeze(-1), sums


def _quantize_act_for_bf16_linear(
    flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-token symmetric INT8 activation quantization for cached BF16
    fallback: returns (qx_bf16 [M, K], xs [M, 1] float32).

    Every integer in [-127, 127] is represented without rounding error in BF16,
    so multiplying qx_bf16 by cached BF16 weights and post-scaling by FP32 xs
    enforces the W4A8 activation contract without extra BF16 scale truncation.
    """
    x_f = flat.float()
    xs = (x_f.abs().amax(-1, keepdim=True) / 127.0).clamp(min=_ACT_MIN_SCALE)
    xs = xs.to(torch.float16).float()
    qx_bf16 = torch.round(x_f / xs).clamp(-127.0, 127.0).to(torch.bfloat16)
    return qx_bf16, xs


def w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """The product `xs * sum_g ws * (sum_k qx * qw + off * sx)`, [M, N] in BF16.

    The dot product of a group is an integer below 2**19, so FP32 holds it and
    every partial sum exactly. Only the sum over groups rounds, in FP64.
    """
    m, (n, groups) = qx.shape[0], ws.shape
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    step_m = max(1, _REF_TILE // (groups * min(n, _REF_ROWS)))
    for j in range(0, n, _REF_ROWS):
        rows = slice(j, j + _REF_ROWS)
        # [G, group, N]
        w = unpack_uint4(qw[rows]).unflatten(-1, (groups, -1)).permute(1, 2, 0)
        w = w.float()
        scale = ws[rows].t().double().unsqueeze(1)
        offset = off[rows].t().double().unsqueeze(1)
        for i in range(0, m, step_m):
            toks = slice(i, i + step_m)
            x = qx[toks].unflatten(-1, (groups, -1)).transpose(0, 1).float()
            dot = torch.bmm(x, w).double()
            acc = (dot + offset * sx[toks].t().unsqueeze(-1)) * scale
            y[toks, rows] = (acc.sum(0) * xs[toks].double().unsqueeze(-1)).to(y.dtype)
    return y


def w4a16(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    """Multiply x by the dequantized weight: [M, N] in BF16, accumulated in FP32."""
    x = x.float()
    chunks = [
        F.linear(x, dequantize(q, s, o).float()).to(torch.bfloat16)
        for q, s, o in zip(
            qw.split(_REF_ROWS), ws.split(_REF_ROWS), off.split(_REF_ROWS), strict=True
        )
    ]
    return torch.cat(chunks, dim=-1)


def _is_dflash_draft(hf_config: Any) -> bool:
    architectures = getattr(hf_config, "architectures", None) or ()
    return any(name.startswith("DFlash") for name in architectures)


class FractionalQ4Config(QuantizationConfig):
    """Config of the Muse Glimmer 1.5 INT4 target and assistant checkpoints.

    `config.json` does not say how activations are quantized. The recipe files
    do: INT8 per token for the target, none for the DFlash2 assistant. An
    explicit `activation_bits` (8 or 16) in the quantization config wins.
    """

    def __init__(
        self,
        group_size: int = GROUP_SIZE,
        activation_bits: int | None = None,
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self._explicit_activation_bits = activation_bits is not None
        self.activation_bits = activation_bits or 8

    def get_name(self) -> QuantizationMethods:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        bits = int(config.get("bits", 4))
        group_size = int(config.get("group_size", GROUP_SIZE))
        layout = config.get("format", "packed")
        activation_bits = config.get("activation_bits")
        if bits != 4 or group_size != GROUP_SIZE or layout != "packed":
            raise ValueError(
                "fractional_q4 supports packed 4-bit weights in groups of "
                f"{GROUP_SIZE}, got bits={bits}, group_size={group_size}, "
                f"format={layout!r}"
            )
        if activation_bits not in (None, 8, 16):
            raise ValueError(f"activation_bits must be 8 or 16, got {activation_bits}")
        return cls(group_size, activation_bits)

    def maybe_update_config(self, model_name, hf_config=None, revision=None) -> None:
        if not self._explicit_activation_bits and _is_dflash_draft(hf_config):
            self.activation_bits = 16

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, VocabParallelEmbedding) and not isinstance(
            layer, ParallelLMHead
        ):
            return FractionalQ4EmbeddingMethod(self)
        if not isinstance(layer, (LinearBase, ParallelLMHead)):
            return None
        if "vision_encoder." in prefix:
            return FractionalQ4VisionMethod(self)
        if prefix.endswith("_conv.kernel_projection"):
            # The assistant's convolution projections ship in BF16.
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            return UnquantizedLinearMethod()
        return FractionalQ4LinearMethod(self)


def _register(
    layer: torch.nn.Module, name: str, shape: tuple[int, int], dtype, attrs
) -> None:
    param = Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    set_weight_attrs(param, {"input_dim": 1, "output_dim": 0, **attrs})
    layer.register_parameter(name, param)


class FractionalQ4LinearMethod(LinearMethodBase):
    """Packed uint4 weights; W4A8 or W4A16 by the config's activation bits."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.group_size
        self.quantize_activations = quant_config.activation_bits == 8

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n, k = sum(output_partition_sizes), input_size_per_partition
        if k % self.group_size:
            raise ValueError(
                f"fractional_q4 needs input sizes in multiples of {self.group_size}, "
                f"got {k}"
            )
        sharded_activations = (
            self.quantize_activations
            and isinstance(layer, RowParallelLinear)
            and k != input_size
        )
        if sharded_activations and not (
            current_platform.is_rocm()
            and envs.VLLM_ROCM_GLIMMER_INT4_TP
            and layer.tp_size == 2
        ):
            raise NotImplementedError(
                "Row-parallel fractional_q4 INT8 activations require ROCm TP2 "
                "and VLLM_ROCM_GLIMMER_INT4_TP=1"
            )
        layer.fractional_q4_tp_activations = sharded_activations
        if params_dtype != torch.bfloat16:
            raise ValueError(f"fractional_q4 runs in bfloat16, got {params_dtype}")
        groups = k // self.group_size
        attrs = extra_weight_attrs
        _register(layer, "weight_packed", (n, k // 2), torch.uint8, attrs)
        _register(layer, "weight_scale", (n, groups), torch.float16, attrs)
        _register(layer, "weight_offset", (n, groups), torch.float16, attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.fractional_q4_ops = (act_quant, w4a8, w4a16)
        if current_platform.is_rocm():
            from vllm.models.muse_glimmer.amd.int4 import bind_int4_kernels

            bind_int4_kernels(layer, "w4a8" if self.quantize_activations else "w4a16")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # One token can arrive as a strided view (a transposed column), which
        # reshape keeps as it is. Kernels read K consecutive elements.
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        weights = (layer.weight_packed, layer.weight_scale, layer.weight_offset)
        quantize, multiply_int8, multiply_bf16 = layer.fractional_q4_ops
        if flat.shape[0] == 0:
            y = flat.new_empty((0, layer.weight_scale.shape[0]))
        elif self.quantize_activations:
            from vllm.models.muse_glimmer.amd.int4 import has_cached_bf16_route

            if has_cached_bf16_route(layer, flat.shape[0]):
                enforce_a8 = (
                    envs.VLLM_ROCM_GLIMMER_INT4_BF16_A8_ACT
                    or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2
                    or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3
                )
                act_in = flat
                act_scale = None
                if enforce_a8:
                    act_in, act_scale = _quantize_act_for_bf16_linear(flat)
                plans = getattr(layer, "glimmer_bf16_tuned_plans", None)
                if plans and (plan := plans.get(flat.shape[0])) is not None:
                    from vllm.models.muse_glimmer.amd.bf16_tuned import linear

                    y = linear(
                        act_in,
                        layer.glimmer_bf16_shuffled
                        if plan.preshuffle
                        else layer.glimmer_bf16_weight,
                        plan,
                    )
                else:
                    y = F.linear(act_in, layer.glimmer_bf16_weight)
                if act_scale is not None:
                    y = (y.float() * act_scale).to(y.dtype)
            elif getattr(layer, "fractional_q4_tp_activations", False):
                from vllm.models.muse_glimmer.amd.fuse_mlp_serving import tp_input

                y = multiply_int8(*tp_input(flat), *weights)
            else:
                y = multiply_int8(*quantize(flat), *weights)
        else:
            y = multiply_bf16(flat, *weights)
        if bias is not None:
            y = y + bias
        return y.view(*x.shape[:-1], y.shape[-1])


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Dequantizes the packed rows of the looked-up tokens."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.group_size = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n, k = sum(output_partition_sizes), input_size_per_partition
        groups = k // self.group_size
        attrs = extra_weight_attrs
        _register(layer, "weight_packed", (n, k // 2), torch.uint8, attrs)
        _register(layer, "weight_scale", (n, groups), torch.float16, attrs)
        _register(layer, "weight_offset", (n, groups), torch.float16, attrs)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return dequantize(
            F.embedding(input_, layer.weight_packed),
            F.embedding(input_, layer.weight_scale),
            F.embedding(input_, layer.weight_offset),
        )

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError("This method only looks up embeddings.")


class FractionalQ4VisionMethod(LinearMethodBase):
    """Vision encoder layers, dequantized to BF16 once after loading.

    q, k, the attention output and fc1 are uint4 with an FP16 scale and minimum
    per 32 columns; v and fc2 are INT8 with an FP16 scale. Activations are BF16.
    """

    group_size = _VISION_GROUP_SIZE

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n, k = sum(output_partition_sizes), input_size_per_partition
        is_qkv = isinstance(layer, QKVParallelLinear)
        # `weight` is the INT8 tensor of v and fc2, and the uint4 bytes of the
        # other layers have half its width, so load each kind on its own.
        n_int8 = output_partition_sizes[-1] if is_qkv else n
        has_int8 = is_qkv or layer.prefix.endswith(".c_proj")
        n_uint4 = n - n_int8 if has_int8 else n
        layer.vision_uint4_rows = n_uint4
        attrs = extra_weight_attrs
        loader = attrs.get("weight_loader")

        def load_v(param, loaded_weight, shard_id=None):
            # The INT8 rows are a block of their own, not at v's qkv offset.
            assert shard_id == "v"
            rank = layer.tp_rank // layer.num_kv_head_replicas
            param.data.copy_(loaded_weight.narrow(0, rank * n_int8, n_int8))

        groups = k // self.group_size
        _register(layer, "weight_scale", (n, groups), torch.float16, attrs)
        if n_uint4:
            _register(layer, "weight_packed", (n_uint4, k // 2), torch.uint8, attrs)
            _register(layer, "weight_min", (n_uint4, groups), torch.float16, attrs)
        if has_int8:
            int8_attrs = {**attrs, "weight_loader": load_v if is_qkv else loader}
            _register(layer, "weight", (n_int8, k), torch.int8, int8_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        rows = layer.vision_uint4_rows
        scale = layer.weight_scale.data.float().unsqueeze(-1)
        parts = []
        if rows:
            q = unpack_uint4(layer.weight_packed.data).float()
            q = q.unflatten(-1, (-1, self.group_size))
            low = layer.weight_min.data.float().unsqueeze(-1)
            parts.append((q * scale[:rows] + low).flatten(-2).to(torch.bfloat16))
        if rows < scale.shape[0]:
            q = layer.weight.data.float().unflatten(-1, (-1, self.group_size))
            parts.append((q * scale[rows:]).flatten(-2).to(torch.bfloat16))
        for name in ("weight_packed", "weight_min", "weight_scale", "weight"):
            if hasattr(layer, name):
                delattr(layer, name)
        layer.register_parameter(
            "weight", Parameter(torch.cat(parts), requires_grad=False)
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)
