# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache

import torch

from vllm import envs
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4LinearMethod,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .fuse_mlp import (
    GlimmerInt8Input,
    fused_gate_int8_quant,
    fused_rms_norm_int8_quant,
    fused_silu_and_mul_int8_quant,
    tp_int8_quant,
)

logger = init_logger(__name__)


def backend_for(
    layer: torch.nn.Module, x: torch.Tensor, width: int, *, gate: bool = False
) -> str | None:
    enabled = (
        envs.VLLM_ROCM_GLIMMER_GATE_QUANT if gate else envs.VLLM_ROCM_GLIMMER_FUSE_MLP
    )
    tp_size = getattr(layer, "tp_size", 1)
    if (
        not enabled
        or not envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
        or not current_platform.is_rocm()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != width
        or not x.is_contiguous()
        or (tp_size != 1 and not envs.VLLM_ROCM_GLIMMER_INT4_TP)
        or (
            isinstance(layer, RowParallelLinear)
            and layer.tp_size > 1
            and not layer.input_is_parallel
        )
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "requires_unquantized_input", False)
        or not isinstance(layer.quant_method, FractionalQ4LinearMethod)
        or not layer.quant_method.quantize_activations
        or not getattr(layer, "glimmer_native_int4", False)
    ):
        return None

    from vllm.models.muse_glimmer.amd.int4_rdna3 import _has_flydsl
    from vllm.platforms.rocm import on_gfx1100, on_gfx1151, on_gfx1201

    if _has_flydsl():
        if on_gfx1100() or on_gfx1151():
            return envs.VLLM_ROCM_GLIMMER_FUSE_MLP_BACKEND
        if on_gfx1201():
            if getattr(layer, "tp_size", 1) > 1:
                return "triton"
            return envs.VLLM_ROCM_GLIMMER_FUSE_MLP_BACKEND
    return None


def _producer(
    x: torch.Tensor,
    width: int,
    mode: int,
    backend: str,
    eps: float,
    weight: torch.Tensor | None,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    post_eps: float,
    gate: torch.Tensor | None = None,
    parallel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if mode in (1, 6):
        return (
            *fused_silu_and_mul_int8_quant(x, backend, parallel, mode == 6),
            x.new_empty(0),
        )
    if mode == 4:
        assert gate is not None
        return *fused_gate_int8_quant(x, gate, backend, parallel), x.new_empty(0)
    if mode == 5:
        return *tp_int8_quant(x), x.new_empty(0)
    assert weight is not None
    inputs, r = fused_rms_norm_int8_quant(
        x, weight, eps, backend, residual, post, post_eps
    )
    return *inputs, x.new_empty(0) if r is None else r


def _producer_fake(
    x: torch.Tensor,
    width: int,
    mode: int,
    backend: str,
    eps: float,
    weight: torch.Tensor | None,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    post_eps: float,
    gate: torch.Tensor | None = None,
    parallel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    return (
        x.new_empty((m, width), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m, width // 256), dtype=torch.int32),
        x.new_empty((0,) if residual is None else (m, width)),
    )


direct_register_custom_op(
    "glimmer_fused_int4_input", _producer, fake_impl=_producer_fake
)
_produce = eager_bypass_custom_op("glimmer_fused_int4_input", _producer)


def rms_input(x, pre, backend, residual=None, post=None):
    mode = 3 if post is not None else 2 if residual is not None else 0
    q, s, sums, r = _produce(
        x,
        x.shape[1],
        mode,
        backend,
        pre.variance_epsilon,
        pre.weight,
        residual,
        post.weight if post is not None else None,
        post.variance_epsilon if post is not None else 0.0,
    )
    return GlimmerInt8Input(q, s, sums), r


def silu_input(x, backend, parallel=False, *, single_round=False):
    mode = 6 if single_round else 1
    q, s, sums, _ = _produce(
        x, x.shape[1] // 2, mode, backend, 0.0, None, None, None, 0.0, None, parallel
    )
    return GlimmerInt8Input(q, s, sums)


def packed_gate_input(x, gate, backend, parallel=False):
    q, s, sums, _ = _produce(
        x, x.shape[1], 4, backend, 0.0, None, None, None, 0.0, gate, parallel
    )
    return GlimmerInt8Input(q, s, sums)


def tp_input(x):
    q, s, sums, _ = _produce(x, x.shape[1], 5, "triton", 0.0, None, None, None, 0.0)
    return GlimmerInt8Input(q, s, sums)


def gate_backend_for(layer, x, gate):
    width = layer.input_size_per_partition
    sharded = layer.tp_size > 1 and envs.VLLM_ROCM_GLIMMER_INT4_TP
    if (
        not envs.VLLM_ROCM_GLIMMER_FUSE_GATE_QUANT
        or x.ndim != 2
        or (width, sharded) not in ((4096, False), (2048, True))
        or (not sharded and x.shape[0] > 16)
        or gate.shape != x.shape
        or gate.dtype != x.dtype
        or gate.stride(-1) != 1
    ):
        return None
    from vllm.platforms.rocm import on_gfx1100, on_rdna4

    if on_gfx1100() or (sharded and on_rdna4()):
        return backend_for(layer, x, width)
    return None


@cache
def _gate_sigmoid_table(device):
    from vllm.models.muse_glimmer.common.kernels import apply_packed_gate

    # Preserve the unfused GPU sigmoid's BF16 rounding for every gate code.
    bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    gate = bits.view(torch.bfloat16).reshape(-1, 4096)
    return apply_packed_gate(torch.ones_like(gate), gate).flatten()


def _gate_fake(x, gate, backend, parallel: bool = False):
    m, width = x.shape
    return (
        x.new_empty((m, width), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m, width // 256), dtype=torch.int32),
    )


def _gate_producer(
    x: torch.Tensor, gate: torch.Tensor, backend: str, parallel: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return _gate_fake(x, gate, backend, parallel)
    logger.info_once("Glimmer attention gate uses fused INT4 input (%s).", backend)
    sigmoid = _gate_sigmoid_table(x.device)
    if parallel:
        from vllm.distributed import tensor_model_parallel_all_gather
        from vllm.platforms.rocm import on_gfx1100

        from .fuse_mlp_triton import gate_quant

        m = x.shape[0]
        truncate = on_gfx1100()
        outputs = _gate_fake(x, gate, backend, parallel)
        local_peaks = x.new_empty((m, 1), dtype=torch.float32)
        gate_quant(
            x,
            gate,
            sigmoid,
            outputs[0],
            local_peaks,
            outputs[2],
            truncate=truncate,
            peak_only=True,
        )
        peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        if peaks.shape != (m, 2):
            raise ValueError(
                "Glimmer shared INT4 gate activation quantization requires TP2"
            )
        gate_quant(x, gate, sigmoid, *outputs, truncate=truncate, peaks=peaks)
        return outputs
    if backend == "flydsl":
        from .int4_rdna3_kernels import act_quant

        return act_quant(x, gate, sigmoid)
    from vllm.platforms.rocm import on_gfx1100

    from .fuse_mlp_triton import gate_quant

    outputs = _gate_fake(x, gate, backend, parallel)
    gate_quant(x, gate, sigmoid, *outputs, truncate=on_gfx1100())
    return outputs


direct_register_custom_op(
    "glimmer_fused_gate_int4_input", _gate_producer, fake_impl=_gate_fake
)
_produce_gate = eager_bypass_custom_op("glimmer_fused_gate_int4_input", _gate_producer)


def gate_input(x, gate, backend, *, parallel: bool = False):
    return GlimmerInt8Input(*_produce_gate(x, gate, backend, parallel))


def apply_int4_input(
    layer, x: GlimmerInt8Input, *, reduce_results: bool = True
):
    _, multiply, _ = layer.fractional_q4_ops
    y = multiply(*x, layer.weight_packed, layer.weight_scale, layer.weight_offset)
    if (
        reduce_results
        and isinstance(layer, RowParallelLinear)
        and layer.reduce_results
        and layer.tp_size > 1
    ):
        y = tensor_model_parallel_all_reduce(y)
    return y


def _get_active_rdna_comm():
    try:
        dev_comm = get_tp_group().device_communicator
    except Exception:
        return None
    return getattr(dev_comm, "rdna_comm", None)


def ar_sandwich_quant_enabled(
    row_layer: torch.nn.Module,
    next_layer: torch.nn.Module,
    residual: torch.Tensor | None,
    rows: int,
) -> bool:
    """True when TP2 post-AR partial sum + sandwich norm + INT8 quant is active."""
    v3_on = envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3 and 1 <= rows <= 32
    v2_on = envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2 and 1 <= rows <= 64
    v1_on = (
        envs.VLLM_ROCM_GLIMMER_RDNA_AR_SANDWICH_QUANT
        and envs.VLLM_ROCM_GLIMMER_FUSE_MLP
        and 1 <= rows <= 32
    )
    if not (
        (v3_on or v2_on or v1_on)
        and envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
        and current_platform.is_rocm()
        and isinstance(row_layer, RowParallelLinear)
        and row_layer.tp_size == 2
        and row_layer.reduce_results
        and getattr(row_layer, "bias", None) is None
        and getattr(next_layer, "glimmer_native_int4", False)
        and getattr(next_layer, "bias", None) is None
        and not getattr(next_layer, "requires_unquantized_input", False)
        and residual is not None
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape[1] == 6656
        and residual.is_contiguous()
    ):
        return False
    from vllm.platforms.rocm import on_gfx1100, on_gfx1201

    from .int4 import has_cached_bf16_route
    from .int4_rdna3 import _has_flydsl

    if (
        has_cached_bf16_route(row_layer, rows)
        or has_cached_bf16_route(next_layer, rows)
        or not _has_flydsl()
        or not (on_gfx1100() or on_gfx1201())
    ):
        return False
    rdna_comm = _get_active_rdna_comm()
    if rdna_comm is None:
        return False
    if v3_on and rdna_comm.ar_v3_supports_rows(rows, fused=True):
        return True
    if v2_on and rdna_comm.ar_v2_supports_rows(rows, fused=True):
        return True
    return v1_on


_warmed_ar_sandwich: set[tuple] = set()


def _ar_sandwich_producer(
    local_partial: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    post: torch.Tensor,
    eps: float,
    post_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, width = local_partial.shape
    q = local_partial.new_empty((m, width), dtype=torch.int8)
    scale = local_partial.new_empty((m,), dtype=torch.float32)
    sums = local_partial.new_empty((m, width // 256), dtype=torch.int32)
    residual_out = local_partial.new_empty((m, width), dtype=torch.bfloat16)
    if m == 0:
        return q, scale, sums, residual_out

    rdna_comm = _get_active_rdna_comm()
    if (
        envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3
        and rdna_comm is not None
        and width == 6656
        and rdna_comm.ar_v3_supports_rows(m, fused=True)
    ):
        bufs = rdna_comm.ar_v3_buffers()
        if bufs is not None:
            from .rdna_tp2_ar_v3_flydsl import rdna_ar_v3_sandwich_quant

            my_rx, peer_tx, my_flags, peer_flags, local_seq, rank, arch = bufs
            rdna_comm._record_call("ar_v3_sandwich_quant")
            gi, r_out = rdna_ar_v3_sandwich_quant(
                local_partial,
                my_rx,
                peer_tx,
                my_flags,
                peer_flags,
                local_seq,
                residual,
                post,
                weight,
                post_eps,
                eps,
                rank=rank,
                arch=arch,
            )
            return gi.codes, gi.scale, gi.sums, r_out

    if (
        envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2
        and rdna_comm is not None
        and width == 6656
        and rdna_comm.ar_v2_supports_rows(m, fused=True)
    ):
        bufs = rdna_comm.ar_v2_buffers()
        if bufs is not None:
            from .rdna_tp2_ar_v2_flydsl import rdna_ar_v2_sandwich_quant

            my_rx, peer_tx, my_flags, peer_flags, local_seq, rank, arch = bufs
            gi, r_out = rdna_ar_v2_sandwich_quant(
                local_partial,
                my_rx,
                peer_tx,
                my_flags,
                peer_flags,
                local_seq,
                residual,
                post,
                weight,
                post_eps,
                eps,
                rank=rank,
                arch=arch,
            )
            return gi.codes, gi.scale, gi.sums, r_out

    handle = rdna_comm.push_sync(local_partial) if rdna_comm is not None else None
    if handle is not None:
        from .fuse_mlp_flydsl import run_ar_sandwich_quant

        rx_ring, slot_seq, ring_mask, slot_stride_bytes, rank = handle
        run_ar_sandwich_quant(
            local_partial,
            rx_ring,
            residual,
            weight,
            post,
            q,
            scale,
            sums,
            residual_out,
            eps,
            post_eps,
            slot_seq=slot_seq,
            ring_mask=ring_mask,
            slot_stride_bytes=slot_stride_bytes,
            rank=rank,
        )
        return q, scale, sums, residual_out

    reduced = tensor_model_parallel_all_reduce(local_partial)
    inputs, r_out = fused_rms_norm_int8_quant(
        reduced, weight, eps, "flydsl", residual, post, post_eps
    )
    assert r_out is not None
    return (*inputs, r_out)


def _ar_sandwich_fake(
    local_partial: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    post: torch.Tensor,
    eps: float,
    post_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, width = local_partial.shape
    return (
        local_partial.new_empty((m, width), dtype=torch.int8),
        local_partial.new_empty((m,), dtype=torch.float32),
        local_partial.new_empty((m, width // 256), dtype=torch.int32),
        local_partial.new_empty((m, width), dtype=torch.bfloat16),
    )


direct_register_custom_op(
    "glimmer_rdna_ar_sandwich_quant",
    _ar_sandwich_producer,
    fake_impl=_ar_sandwich_fake,
)
_produce_ar_sandwich = eager_bypass_custom_op(
    "glimmer_rdna_ar_sandwich_quant", _ar_sandwich_producer
)


def rdna_ar_sandwich_input(
    local_partial: torch.Tensor,
    pre: torch.nn.Module,
    residual: torch.Tensor,
    post: torch.nn.Module,
) -> tuple[GlimmerInt8Input, torch.Tensor]:
    key = (
        local_partial.device,
        local_partial.shape[1],
        pre.variance_epsilon,
        post.variance_epsilon,
        pre.weight.dtype,
        post.weight.dtype,
    )
    if key not in _warmed_ar_sandwich and not torch.cuda.is_current_stream_capturing():
        rdna_comm = _get_active_rdna_comm()
        if rdna_comm is not None:
            if envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3 and getattr(
                rdna_comm, "ar_v3_enabled", False
            ):
                from .rdna_tp2_ar_v3_flydsl import warm_up_rdna_tp2_ar_v3

                warm_up_rdna_tp2_ar_v3(
                    local_partial.device,
                    width=local_partial.shape[1],
                    rank=rdna_comm.rank,
                    weight_dtype=pre.weight.dtype,
                    post_dtype=post.weight.dtype,
                    eps_post=post.variance_epsilon,
                    eps_pre=pre.variance_epsilon,
                    arch=rdna_comm.arch,
                )
            if envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2 and getattr(
                rdna_comm, "ar_v2_enabled", False
            ):
                from .rdna_tp2_ar_v2_flydsl import warm_up_rdna_tp2_ar_v2

                warm_up_rdna_tp2_ar_v2(
                    local_partial.device,
                    width=local_partial.shape[1],
                    rank=rdna_comm.rank,
                    weight_dtype=pre.weight.dtype,
                    post_dtype=post.weight.dtype,
                    eps_post=post.variance_epsilon,
                    eps_pre=pre.variance_epsilon,
                    arch=rdna_comm.arch,
                )
            from .fuse_mlp_flydsl import warm_up_ar_sandwich_quant

            warm_up_ar_sandwich_quant(
                local_partial.device,
                width=local_partial.shape[1],
                eps=pre.variance_epsilon,
                post_eps=post.variance_epsilon,
                weight_dtype=pre.weight.dtype,
                post_dtype=post.weight.dtype,
                rank=rdna_comm.rank,
                slot_stride_bytes=rdna_comm.slot_stride_bytes,
            )
            _warmed_ar_sandwich.add(key)
    q, s, sums, r_out = _produce_ar_sandwich(
        local_partial,
        residual,
        pre.weight,
        post.weight,
        pre.variance_epsilon,
        post.variance_epsilon,
    )
    return GlimmerInt8Input(q, s, sums), r_out
