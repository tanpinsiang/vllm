# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch of Muse Glimmer's INT4 linear layers to kernels for AMD GPUs.

Each GPU family has one module, named in `_KERNEL_MODULES`, that defines
`KERNELS = Int4Kernels(...)`. An operation it leaves out runs the reference in
`vllm.model_executor.layers.quantization.fractional_q4`, which also states the
exact math. `VLLM_ROCM_GLIMMER_INT4_KERNELS=1` turns the kernels on.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.util import find_spec

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import fractional_q4 as reference
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import replace_parameter
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

logger = init_logger(__name__)

_KERNEL_MODULES = {
    "gfx950": "int4_gfx950",
    "gfx1100": "int4_rdna3",
    "gfx1151": "int4_rdna3",
    "gfx1200": "int4_rdna4",
    "gfx1201": "int4_rdna4",
}


@dataclass(frozen=True)
class Int4Kernels:
    """Kernels of one GPU family. None runs the reference.

    x is contiguous BF16 [M, K] with M >= 1. For M = 1 its row stride is
    arbitrary, so use K. It can start at an odd element.
    """

    # x -> codes int8 [M, K], scales float32 [M], group sums int32 [M, K / 256]
    act_quant: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = (
        None
    )
    # codes, scales, sums, packed, weight_scale, weight_offset -> BF16 [M, N]
    w4a8: Callable[..., torch.Tensor] | None = None
    # x, packed, weight_scale, weight_offset -> BF16 [M, N]
    w4a16: Callable[..., torch.Tensor] | None = None
    # ("w4a8" | "w4a16", N, K) -> whether the kernel takes this layer
    supports: Callable[[str, int, int], bool] = lambda op, n, k: True
    # (op, packed, weight_scale, weight_offset) -> the same three values in the
    # kernel's own layout, once after loading. weight_scale keeps N first.
    pack: (
        Callable[
            [str, torch.Tensor, torch.Tensor, torch.Tensor],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ]
        | None
    ) = None
    warm_up: Callable[[str, torch.Tensor, torch.Tensor, torch.Tensor], None] | None = (
        None
    )
    # Fused gate+up W4A8 + BF16 SwiGLU + tiled INT8 act_quant for down_proj.
    w4a8_swiglu_quant: (
        Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None
    ) = None
    warm_up_swiglu: (
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None] | None
    ) = None
    # Fused gate+up W4A16 + BF16 SwiGLU for lossless DFlash-2 drafter MLPs.
    w4a16_swiglu: Callable[..., torch.Tensor] | None = None
    warm_up_w4a16_swiglu: (
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None] | None
    ) = None


def _load_kernels(arch: str) -> Int4Kernels:
    module = _KERNEL_MODULES.get(arch)
    if module is None or find_spec(f"{__package__}.{module}") is None:
        return Int4Kernels()
    return import_module(f"{__package__}.{module}").KERNELS


@cache
def int4_kernels() -> Int4Kernels:
    """The kernels of this GPU, or none with the switch off."""
    if not envs.VLLM_ROCM_GLIMMER_INT4_KERNELS:
        return Int4Kernels()
    from vllm.platforms.rocm import _GCN_ARCH

    return _load_kernels(_GCN_ARCH.split(":")[0])


@cache
def _select(op: str, n: int, k: int) -> tuple[Callable, bool]:
    """The function that runs `op` for a layer shape, and whether it is a kernel."""
    kernels = int4_kernels()
    kernel = getattr(kernels, op)
    if kernel is not None and kernels.supports(op, n, k):
        return kernel, True
    return getattr(reference, op), False


def rdna4_int4_tp_enabled(tp_size: int) -> bool:
    if not (
        tp_size == 2
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
        and envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
    ):
        return False
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1100, on_gfx1201

    return on_gfx1201() or on_gfx1100()


def _act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (int4_kernels().act_quant or reference.act_quant)(x)


def _act_quant_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    return (
        x.new_empty((m, k), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m, k // reference.GROUP_SIZE), dtype=torch.int32),
    )


def _w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    run, _ = _select("w4a8", ws.shape[0], qx.shape[1])
    return run(qx, xs, sx, qw, ws, off)


def _w4a8_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    return qx.new_empty((qx.shape[0], ws.shape[0]), dtype=torch.bfloat16)


def _w4a16(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    run, _ = _select("w4a16", ws.shape[0], x.shape[1])
    return run(x, qw, ws, off)


def _w4a16_fake(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], ws.shape[0]))


def _register(name: str, impl: Callable, fake: Callable) -> Callable:
    """A custom op keeps the kernel, or the reference's loops over the batch, out
    of torch.compile graphs; eager calls skip the dispatcher."""
    direct_register_custom_op(f"glimmer_int4_{name}", impl, fake_impl=fake)
    return eager_bypass_custom_op(f"glimmer_int4_{name}", impl)


_OPS = (
    _register("act_quant", _act_quant, _act_quant_fake),
    _register("w4a8", _w4a8, _w4a8_fake),
    _register("w4a16", _w4a16, _w4a16_fake),
)
QuantizedRows = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _gate_quant(x: torch.Tensor, gate: torch.Tensor, mode: str) -> QuantizedRows:
    if (
        envs.VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_FLYDSL
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.shape[1] == 4096
    ):
        from .int4_quant_gfx950_flydsl import (
            gate_quant_gfx950,
            select_gate_quant_name,
        )

        gq_name = select_gate_quant_name(x.shape[0])
        if gq_name is not None:
            return gate_quant_gfx950(x, gate, config_name=gq_name)
    if mode == "flydsl":
        from .int4_gfx950 import act_quant

        if gate.data_ptr() % 4 or gate.stride(0) % 2:
            gate = gate.clone(memory_format=torch.contiguous_format)
        return act_quant(x, gate)
    from .int4_quant_fusion import gate_int4_act_quant

    return gate_int4_act_quant(x, gate)


def _gate_quant_fake(x: torch.Tensor, gate: torch.Tensor, mode: str) -> QuantizedRows:
    return _act_quant_fake(x)


fused_gate_quant = _register("gate_quant", _gate_quant, _gate_quant_fake)


def _silu_quant(x: torch.Tensor) -> QuantizedRows:
    from .int4_quant_fusion import silu_and_mul_int4_act_quant

    x = x.contiguous()
    mode = envs.VLLM_ROCM_GLIMMER_INT4_SILU_TILES
    if 0 < x.shape[0] <= 32 and x.shape[1] == 39936 and mode != "off":
        if mode == "flydsl":
            from .int4_gfx950 import silu_tiled_act_quant

            return silu_tiled_act_quant(x)
        from .int4_quant_fusion import silu_tiled_act_quant

        return silu_tiled_act_quant(x)
    return silu_and_mul_int4_act_quant(x, tiled=True)


def _silu_quant_fake(x: torch.Tensor) -> QuantizedRows:
    return _act_quant_fake(x[:, : x.shape[1] // 2])


def _sandwich_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        envs.VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_FLYDSL
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and post.dtype in (torch.bfloat16, torch.float32)
        and pre.dtype in (torch.bfloat16, torch.float32)
        and x.shape[1] == 6656
    ):
        from .int4_quant_gfx950_flydsl import (
            sandwich_quant_gfx950,
            select_sandwich_quant_name,
        )

        sw_name = select_sandwich_quant_name(x.shape[0])
        if sw_name is not None:
            rows, hidden = sandwich_quant_gfx950(
                x, residual, post, pre, post_eps, pre_eps, config_name=sw_name
            )
            return (*rows, hidden)
    from .int4_quant_fusion import sandwich_int4_act_quant

    rows, hidden = sandwich_int4_act_quant(
        x, residual, post, pre, post_eps, pre_eps, tiled=True
    )
    return (*rows, hidden)


def _sandwich_quant_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (*_act_quant_fake(x), x.new_empty(x.shape))


def _w4a8_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> QuantizedRows:
    kernels = int4_kernels()
    if kernels.w4a8_swiglu_quant is not None:
        return kernels.w4a8_swiglu_quant(qx, xs, sx, qw, ws, off)
    return _silu_quant(_w4a8(qx, xs, sx, qw, ws, off))


def _w4a8_swiglu_quant_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> QuantizedRows:
    m = qx.shape[0]
    k_out = ws.shape[0] // 2
    return (
        qx.new_empty((m, k_out), dtype=torch.int8),
        qx.new_empty((m,), dtype=torch.float32),
        qx.new_empty((m, k_out // reference.GROUP_SIZE), dtype=torch.int32),
    )
def _rdna_w4a8_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    kernels = int4_kernels()
    if kernels.w4a8_swiglu_quant is not None:
        return kernels.w4a8_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=single_round,
            parallel=parallel,
        )
    from .fuse_mlp import fused_silu_and_mul_int8_quant

    gate_up = _w4a8(qx, xs, sx, qw, ws, off)
    return tuple(
        fused_silu_and_mul_int8_quant(
            gate_up, "flydsl", parallel=parallel, single_round=single_round
        )
    )


def _rdna_w4a8_swiglu_quant_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    m = qx.shape[0]
    k_out = ws.shape[0] // 2
    return (
        qx.new_empty((m, k_out), dtype=torch.int8),
        qx.new_empty((m,), dtype=torch.float32),
        qx.new_empty((m, k_out // reference.GROUP_SIZE), dtype=torch.int32),
    )


def _rdna4_c16_prefill_v4_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    from . import int4_rdna4_c16_prefill_v4_flydsl

    return int4_rdna4_c16_prefill_v4_flydsl.w4a8_swiglu_quant_v4(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        parallel=parallel,
    )


def _rdna4_c16_prefill_v4_swiglu_quant_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return _w4a8_swiglu_quant_fake(qx, xs, sx, qw, ws, off)


def _r9700_bw_midm_v1_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    from . import int4_r9700_bw_midm_flydsl

    return int4_r9700_bw_midm_flydsl.r9700_bw_midm_swiglu_quant(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        parallel=parallel,
    )


def _r9700_bw_midm_v1_swiglu_quant_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return _w4a8_swiglu_quant_fake(qx, xs, sx, qw, ws, off)


def _r9700_midm_v1_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    from . import int4_r9700_midm_flydsl

    return int4_r9700_midm_flydsl.r9700_midm_swiglu_quant(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        parallel=parallel,
    )


def _r9700_midm_v1_swiglu_quant_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return _w4a8_swiglu_quant_fake(qx, xs, sx, qw, ws, off)


def _r9700_w4a8_swiglu_quant_v5(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    from . import int4_r9700_swiglu_quant_v5_flydsl

    return int4_r9700_swiglu_quant_v5_flydsl.w4a8_swiglu_quant_v5(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        parallel=parallel,
    )


def _r9700_w4a8_swiglu_quant_v5_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    m = qx.shape[0]
    k_out = ws.shape[0] // 2
    return (
        qx.new_empty((m, k_out), dtype=torch.int8),
        qx.new_empty((m,), dtype=torch.float32),
        qx.new_empty((m, k_out // reference.GROUP_SIZE), dtype=torch.int32),
    )


def _w4a16_swiglu(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    kernels = int4_kernels()
    if kernels.w4a16_swiglu is not None:
        return kernels.w4a16_swiglu(x, qw, ws, off)
    gate_up = _w4a16(x, qw, ws, off)
    d = gate_up.shape[-1] // 2
    return torch.nn.functional.silu(gate_up[..., :d]) * gate_up[..., d:]


def _w4a16_swiglu_fake(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], ws.shape[0] // 2), dtype=torch.bfloat16)


fused_silu_quant = _register("silu_quant", _silu_quant, _silu_quant_fake)
fused_sandwich_quant = _register(
    "sandwich_quant", _sandwich_quant, _sandwich_quant_fake
)
fused_w4a8_swiglu_quant = _register(
    "w4a8_swiglu_quant", _w4a8_swiglu_quant, _w4a8_swiglu_quant_fake
)
fused_rdna_w4a8_swiglu_quant = _register(
    "rdna_w4a8_swiglu_quant",
    _rdna_w4a8_swiglu_quant,
    _rdna_w4a8_swiglu_quant_fake,
)
fused_rdna4_c16_prefill_v4_swiglu_quant = _register(
    "rdna4_c16_prefill_v4_swiglu_quant",
    _rdna4_c16_prefill_v4_swiglu_quant,
    _rdna4_c16_prefill_v4_swiglu_quant_fake,
)
fused_r9700_bw_midm_v1_swiglu_quant = _register(
    "r9700_bw_midm_v1_swiglu_quant",
    _r9700_bw_midm_v1_swiglu_quant,
    _r9700_bw_midm_v1_swiglu_quant_fake,
)
fused_r9700_midm_v1_swiglu_quant = _register(
    "r9700_midm_v1_swiglu_quant",
    _r9700_midm_v1_swiglu_quant,
    _r9700_midm_v1_swiglu_quant_fake,
)
fused_r9700_w4a8_swiglu_quant_v5 = _register(
    "r9700_w4a8_swiglu_quant_v5",
    _r9700_w4a8_swiglu_quant_v5,
    _r9700_w4a8_swiglu_quant_v5_fake,
)
fused_w4a16_swiglu = _register(
    "w4a16_swiglu", _w4a16_swiglu, _w4a16_swiglu_fake
)


def has_cached_bf16_route(layer: torch.nn.Module, rows: int) -> bool:
    minimum = getattr(layer, "glimmer_bf16_min_rows", 0)
    if minimum <= 0 or rows < minimum:
        return False
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
        from .int4_mi355x_midm_i8_v3_flydsl import select_v3_gemm_tile

        n, half_k = layer.weight_packed.shape
        if select_v3_gemm_tile(rows, n, 2 * half_k) is not None:
            return False
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
        from .int4_highm_i8_v2_gfx950_flydsl import select_v2_gemm_tile

        n, half_k = layer.weight_packed.shape
        if select_v2_gemm_tile(rows, n, 2 * half_k) is not None:
            return False
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8:
        from .int4_highm_i8_gfx950_flydsl import select_gemm_tile

        n, half_k = layer.weight_packed.shape
        if select_gemm_tile(rows, n, 2 * half_k) is not None:
            return False
    return True


def fused_input_enabled(layer: torch.nn.Module, rows: int) -> bool:
    return getattr(layer, "glimmer_int4_fuse_quant", False) and not (
        has_cached_bf16_route(layer, rows)
    )


def fused_gate_up_swiglu_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    gate_cached = has_cached_bf16_route(gate_up_proj, rows)
    if gate_cached and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
        from .int4_mi355x_midm_i8_v3_flydsl import select_v3_fused_swiglu_tile

        n, half_k = gate_up_proj.weight_packed.shape
        gate_cached = select_v3_fused_swiglu_tile(rows, n // 2, 2 * half_k) is None
    if gate_cached and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
        from .int4_highm_i8_v2_gfx950_flydsl import select_v2_fused_swiglu_tile

        n, half_k = gate_up_proj.weight_packed.shape
        gate_cached = select_v2_fused_swiglu_tile(rows, n // 2, 2 * half_k) is None
    if gate_cached and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8:
        from .int4_highm_i8_gfx950_flydsl import select_fused_swiglu_tile

        n, half_k = gate_up_proj.weight_packed.shape
        gate_cached = select_fused_swiglu_tile(rows, n // 2, 2 * half_k) is None
    return (
        rows >= 2
        and getattr(gate_up_proj, "glimmer_int4_fused_swiglu", False)
        and getattr(down_proj, "glimmer_int4_native_w4a8", False)
        and not gate_cached
        and not has_cached_bf16_route(down_proj, rows)
    )


def rdna_fused_swiglu_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    if not getattr(down_proj, "glimmer_native_int4", False):
        return False
    from vllm.platforms.rocm import on_gfx1201

    bridge = (
        64 <= rows < 512
        and envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
        and getattr(gate_up_proj, "glimmer_strix_v2_ready", False)
    )
    # On gfx1201 (R9700), unfused w4a8 uses the LDS-staged kernel above M=16;
    # keep fused SwiGLU strictly capped at 2 <= M <= 16 on gfx1201 and
    # 2 <= M <= 32 on gfx1100 (where wmma_swiglu uses single-pass TILES_M=2).
    max_rows = 16 if on_gfx1201() else 32
    if not (
        (2 <= rows <= max_rows or bridge)
        and getattr(down_proj, "bias", None) is None
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    ):
        return False
    tp_size = getattr(down_proj, "tp_size", 1)
    if bridge:
        from .int4_strix_midm_iu8_v2_flydsl import pick_bridge_config

        return (
            tp_size == 1
            and not getattr(down_proj, "requires_unquantized_input", False)
            and pick_bridge_config(rows, 39936, 6656, swiglu=True) is not None
        )
    if tp_size == 1:
        return bool(getattr(gate_up_proj, "glimmer_rdna_fused_swiglu", False))
    if tp_size == 2:
        return bool(getattr(gate_up_proj, "glimmer_rdna_tp2_fused_swiglu", False))
    return False


def gfx11_mlp_v4_swiglu_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    if not getattr(gate_up_proj, "glimmer_gfx11_mlp_v4_swiglu", False):
        return False
    from .int4_gfx11_mlp_v4_flydsl import should_dispatch_v4_swiglu

    n, groups = gate_up_proj.weight_scale.shape
    if not should_dispatch_v4_swiglu(rows, n, groups * reference.GROUP_SIZE):
        return False
    return (
        getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not getattr(down_proj, "requires_unquantized_input", False)
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    )


def _xtx_fused_rows(layer: torch.nn.Module, rows: int) -> bool:
    if envs.VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2 and getattr(
        layer, "glimmer_xtx_pipelined_swiglu", False
    ):
        from .int4_xtx_v2_flydsl import pick_xtx_swiglu_v2

        n, groups = layer.weight_scale.shape
        if pick_xtx_swiglu_v2(rows, n, groups * reference.GROUP_SIZE) is not None:
            return True
    return envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU and 2 <= rows <= 32


def xtx_pipelined_swiglu_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    return (
        _xtx_fused_rows(gate_up_proj, rows)
        and getattr(gate_up_proj, "glimmer_xtx_pipelined_swiglu", False)
        and getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    )


def gfx11_swiglu_v3_enabled(
    gate_up_proj: torch.nn.Module,
    down_proj: torch.nn.Module,
    rows: int,
    *,
    single_round: bool = False,
) -> bool:
    del single_round

    if not getattr(gate_up_proj, "glimmer_gfx11_swiglu_v3", False):
        return False
    from vllm.platforms.rocm import on_gfx1100

    if on_gfx1100():
        from .int4_gfx11_v3_flydsl import pick_gfx1100_v3

        n, groups = gate_up_proj.weight_scale.shape
        if pick_gfx1100_v3("swiglu", rows, n, groups * reference.GROUP_SIZE) is None:
            return False
    return (
        (1 <= rows <= 16 or rows >= 32)
        and getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not getattr(down_proj, "requires_unquantized_input", False)
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    )


def r9700_bw_midm_w4a16_swiglu_enabled(
    gate_up_proj: torch.nn.Module, rows: int
) -> bool:
    if not 17 <= rows <= 96 or not getattr(
        gate_up_proj, "glimmer_r9700_bw_midm_w4a16_swiglu", False
    ):
        return False
    n, groups = gate_up_proj.weight_scale.shape
    if envs.VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4:
        from . import int4_rdna_drafter_w4a16_v4_flydsl as v4

        if v4.select(rows, n, groups * reference.GROUP_SIZE, fused=True):
            return True
    if not envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1 or rows > 64:
        return False
    from .int4_r9700_bw_midm_flydsl import pick_r9700_bw_midm_w4a16_swiglu

    return (
        pick_r9700_bw_midm_w4a16_swiglu(rows, n, groups * reference.GROUP_SIZE)
        is not None
    )


def r9700_bw_midm_v1_swiglu_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    if (
        rows < 17
        or rows > 64
        or not getattr(gate_up_proj, "glimmer_r9700_bw_midm_v1_swiglu", False)
    ):
        return False
    tp_size = getattr(down_proj, "tp_size", 1)
    if tp_size not in (1, 2):
        return False
    if tp_size == 2 and (
        not envs.VLLM_ROCM_GLIMMER_INT4_TP
        or not getattr(down_proj, "input_is_parallel", True)
    ):
        return False
    if not (
        getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not getattr(down_proj, "requires_unquantized_input", False)
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    ):
        return False
    from .int4_r9700_bw_midm_flydsl import pick_r9700_bw_midm_swiglu

    n, groups = gate_up_proj.weight_scale.shape
    return pick_r9700_bw_midm_swiglu(rows, n, groups * reference.GROUP_SIZE) is not None


def r9700_midm_v1_swiglu_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    if (
        rows < 17
        or rows > 255
        or not getattr(gate_up_proj, "glimmer_r9700_midm_v1_swiglu", False)
    ):
        return False
    tp_size = getattr(down_proj, "tp_size", 1)
    if tp_size not in (1, 2):
        return False
    if tp_size == 2 and (
        not envs.VLLM_ROCM_GLIMMER_INT4_TP
        or not getattr(down_proj, "input_is_parallel", True)
    ):
        return False
    if not (
        getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not getattr(down_proj, "requires_unquantized_input", False)
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    ):
        return False
    from .int4_r9700_midm_flydsl import pick_r9700_midm_swiglu

    n, groups = gate_up_proj.weight_scale.shape
    return pick_r9700_midm_swiglu(rows, n, groups * reference.GROUP_SIZE) is not None


def r9700_swiglu_quant_v5_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    if rows <= 0 or not getattr(gate_up_proj, "glimmer_r9700_swiglu_quant_v5", False):
        return False
    tp_size = getattr(down_proj, "tp_size", 1)
    if tp_size not in (1, 2):
        return False
    if tp_size == 2 and (
        not envs.VLLM_ROCM_GLIMMER_INT4_TP
        or not getattr(down_proj, "input_is_parallel", True)
    ):
        return False
    if not (
        getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not getattr(down_proj, "requires_unquantized_input", False)
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    ):
        return False
    from .int4_r9700_swiglu_quant_v5_flydsl import pick_swiglu_quant_v5_config

    n, groups = gate_up_proj.weight_scale.shape
    return (
        pick_swiglu_quant_v5_config(rows, n, groups * reference.GROUP_SIZE) is not None
    )


def rdna4_swiglu_v2_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    if not getattr(gate_up_proj, "glimmer_rdna4_swiglu_v2", False):
        return False
    tp_size = getattr(down_proj, "tp_size", 1)
    if tp_size not in (1, 2):
        return False
    if tp_size == 2 and (
        not envs.VLLM_ROCM_GLIMMER_INT4_TP
        or not getattr(down_proj, "input_is_parallel", True)
    ):
        return False
    from .int4_rdna4 import use_swiglu_v2

    n, groups = gate_up_proj.weight_scale.shape
    if not use_swiglu_v2(rows, n, groups * reference.GROUP_SIZE, tp_size=tp_size):
        return False
    return (
        getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not getattr(down_proj, "requires_unquantized_input", False)
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    )


def rdna4_c16_prefill_v4_swiglu_enabled(
    gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module, rows: int
) -> bool:
    if rows < 33 or not getattr(
        gate_up_proj, "glimmer_rdna4_c16_prefill_v4_swiglu", False
    ):
        return False
    tp_size = getattr(down_proj, "tp_size", 1)
    if tp_size not in (1, 2):
        return False
    if tp_size == 2 and (
        not envs.VLLM_ROCM_GLIMMER_INT4_TP
        or not getattr(down_proj, "input_is_parallel", True)
    ):
        return False
    from .int4_rdna4_c16_prefill_v4_flydsl import pick_swiglu_v4_config

    n, groups = gate_up_proj.weight_scale.shape
    if pick_swiglu_v4_config(rows, n, groups * reference.GROUP_SIZE) is None:
        return False
    return (
        getattr(down_proj, "glimmer_native_int4", False)
        and getattr(down_proj, "bias", None) is None
        and not getattr(down_proj, "requires_unquantized_input", False)
        and not has_cached_bf16_route(gate_up_proj, rows)
        and not has_cached_bf16_route(down_proj, rows)
    )


def int4_act_quant(x: torch.Tensor) -> QuantizedRows:
    return _OPS[0](x)


def int4_fused_linear(layer: torch.nn.Module, rows: QuantizedRows) -> torch.Tensor:
    return _OPS[1](*rows, layer.weight_packed, layer.weight_scale, layer.weight_offset)


def int4_fused_gate_up_swiglu_quant(
    layer: torch.nn.Module, rows: QuantizedRows
) -> QuantizedRows:
    return fused_w4a8_swiglu_quant(
        *rows, layer.weight_packed, layer.weight_scale, layer.weight_offset
    )


def int4_rdna_fused_swiglu_quant(
    layer: torch.nn.Module,
    rows: QuantizedRows,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return fused_rdna_w4a8_swiglu_quant(
        *rows,
        layer.weight_packed,
        layer.weight_scale,
        layer.weight_offset,
        single_round,
        parallel,
    )


def int4_rdna4_c16_prefill_v4_swiglu_quant(
    layer: torch.nn.Module,
    rows: QuantizedRows,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return fused_rdna4_c16_prefill_v4_swiglu_quant(
        *rows,
        layer.weight_packed,
        layer.weight_scale,
        layer.weight_offset,
        single_round,
        parallel,
    )


def int4_r9700_bw_midm_v1_swiglu_quant(
    layer: torch.nn.Module,
    rows: QuantizedRows,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return fused_r9700_bw_midm_v1_swiglu_quant(
        *rows,
        layer.weight_packed,
        layer.weight_scale,
        layer.weight_offset,
        single_round,
        parallel,
    )


def int4_r9700_midm_v1_swiglu_quant(
    layer: torch.nn.Module,
    rows: QuantizedRows,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return fused_r9700_midm_v1_swiglu_quant(
        *rows,
        layer.weight_packed,
        layer.weight_scale,
        layer.weight_offset,
        single_round,
        parallel,
    )


def int4_r9700_swiglu_quant_v5(
    layer: torch.nn.Module,
    rows: QuantizedRows,
    single_round: bool = False,
    parallel: bool = False,
) -> QuantizedRows:
    return fused_r9700_w4a8_swiglu_quant_v5(
        *rows,
        layer.weight_packed,
        layer.weight_scale,
        layer.weight_offset,
        single_round,
        parallel,
    )


def int4_fused_w4a16_gate_up_swiglu(
    layer: torch.nn.Module, x: torch.Tensor
) -> torch.Tensor:
    flat = x.reshape(-1, x.shape[-1])
    y = fused_w4a16_swiglu(
        flat, layer.weight_packed, layer.weight_scale, layer.weight_offset
    )
    return y.view(*x.shape[:-1], y.shape[-1])


def _strix_pinned_swiglu(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .int4_strix_swiglu_v2_flydsl import pinned_swiglu_quant

    return pinned_swiglu_quant(qx, xs, sx, qw, ws, off)


def _strix_pinned_swiglu_fake(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, width = qx.shape[0], ws.shape[0] // 2
    return (
        qx.new_empty((rows, width)),
        xs.new_empty((rows,)),
        sx.new_empty((rows, width // 256)),
    )


strix_pinned_swiglu = _register(
    "strix_pinned_swiglu", _strix_pinned_swiglu, _strix_pinned_swiglu_fake
)
_strix_pinned_warmed: set[torch.device] = set()
_warmed_shapes: set[tuple[torch.device, str, int, int]] = set()
_warmed_swiglu_shapes: set[tuple[torch.device, str, int, int, bool]] = set()
_warmed_w4a16_swiglu_shapes: set[tuple[torch.device, str, int, int]] = set()


def bind_int4_kernels(layer: torch.nn.Module, op: str) -> None:
    """Route a loaded layer through this module and re-tile it for its kernel."""
    n, groups = layer.weight_scale.shape
    k = groups * reference.GROUP_SIZE
    _, is_kernel = _select(op, n, k)
    logger.info_once(
        "Glimmer INT4 %s N=%d K=%d: %s",
        op,
        n,
        k,
        "kernel" if is_kernel else "reference (slow)",
    )
    kernels = int4_kernels()
    pack = kernels.pack
    native_w4a8 = (
        is_kernel
        and op == "w4a8"
        and kernels.w4a8 is not None
        and kernels.w4a8.__module__.endswith(".int4_gfx950")
    )
    if (
        native_w4a8
        and envs.VLLM_ROCM_GLIMMER_INT4_BF16_LARGEM
        and (
            envs.VLLM_ROCM_GLIMMER_INT4_BF16_HEAD
            or not isinstance(layer, ParallelLMHead)
        )
    ):
        qw, ws, off = layer.weight_packed, layer.weight_scale, layer.weight_offset
        from .int4_gfx950_triton import dequant_bf16_cache

        weight = dequant_bf16_cache(qw, ws, off)
        layer.register_buffer("glimmer_bf16_weight", weight, persistent=False)
        layer.glimmer_bf16_min_rows = envs.VLLM_ROCM_GLIMMER_INT4_BF16_MIN_M
        if envs.VLLM_ROCM_GLIMMER_INT4_BF16_TUNED:
            from .bf16_tuned import bind

            bind(layer, weight)
        logger.info_once(
            "Glimmer BF16 cache N=%d K=%d threshold=%d bytes=%d",
            n, k, layer.glimmer_bf16_min_rows, weight.nbytes,
        )
    is_gate_up = getattr(layer, "prefix", "").endswith(".gate_up_proj")
    tp_size = getattr(layer, "tp_size", 1)
    fused_swiglu = (
        (
            envs.VLLM_ROCM_GLIMMER_FUSED_GATE_UP_SWIGLU
            or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8
            or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2
            or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3
            or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4
            or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5
        )
        and native_w4a8
        and is_gate_up
        and kernels.w4a8_swiglu_quant is not None
        and n % (2 * reference.GROUP_SIZE) == 0
    )
    is_rdna_w4a8 = (
        is_kernel
        and op == "w4a8"
        and not native_w4a8
        and kernels.w4a8_swiglu_quant is not None
        and getattr(layer, "bias", None) is None
        and n % (2 * reference.GROUP_SIZE) == 0
    )
    rdna_fused_swiglu = (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SWIGLU
        and is_rdna_w4a8
        and is_gate_up
        and tp_size == 1
    )
    rdna_tp2_fused_swiglu = (
        envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SWIGLU
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
        and is_rdna_w4a8
        and is_gate_up
        and tp_size == 2
    )
    fused_w4a16_swiglu_en = (
        envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_SWIGLU
        and is_kernel
        and op == "w4a16"
        and is_gate_up
        and kernels.w4a16_swiglu is not None
        and n % 64 == 0
        and getattr(layer, "bias", None) is None
    )
    from vllm.platforms.rocm import on_gfx1100, on_gfx1151, on_gfx1201

    r9700_bw_midm_w4a16_swiglu = (
        (
            envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1
            or (envs.VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4 and fused_w4a16_swiglu_en)
        )
        and on_gfx1201()
        and is_kernel
        and op == "w4a16"
        and is_gate_up
        and kernels.w4a16_swiglu is not None
        and n % 64 == 0
        and getattr(layer, "bias", None) is None
    )
    fused_w4a16_swiglu_en = fused_w4a16_swiglu_en or r9700_bw_midm_w4a16_swiglu

    is_rdna4_w4a8 = (
        is_kernel
        and op == "w4a8"
        and on_gfx1201()
        and kernels.w4a8 is not None
        and kernels.w4a8.__module__.endswith(".int4_rdna4")
    )
    rdna4_swiglu_v2 = (
        (
            envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B
            or envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6
            or envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6
            or envs.VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3
            or envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
            or envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU
        )
        and is_rdna4_w4a8
        and is_gate_up
        and kernels.w4a8_swiglu_quant is not None
        and getattr(layer, "bias", None) is None
        and n % (2 * reference.GROUP_SIZE) == 0
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    rdna4_c16_prefill_v4_swiglu = (
        envs.VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4
        and is_rdna4_w4a8
        and is_gate_up
        and getattr(layer, "bias", None) is None
        and n % (2 * reference.GROUP_SIZE) == 0
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    r9700_bw_midm_v1_swiglu = (
        envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1
        and is_rdna4_w4a8
        and is_gate_up
        and getattr(layer, "bias", None) is None
        and n % (2 * reference.GROUP_SIZE) == 0
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    r9700_midm_v1_swiglu = (
        envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1
        and is_rdna4_w4a8
        and is_gate_up
        and getattr(layer, "bias", None) is None
        and n % (2 * reference.GROUP_SIZE) == 0
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    r9700_swiglu_quant_v5 = (
        envs.VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5
        and is_rdna4_w4a8
        and is_gate_up
        and getattr(layer, "bias", None) is None
        and n % (2 * reference.GROUP_SIZE) == 0
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    xtx_pipelined_swiglu = (
        (
            envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU
            or envs.VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2
        )
        and on_gfx1100()
        and is_rdna_w4a8
        and is_gate_up
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    gfx11_swiglu_v3 = (
        envs.VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3
        and on_gfx1100()
        and is_rdna_w4a8
        and is_gate_up
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    gfx11_mlp_v4_swiglu = (
        envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4
        and (on_gfx1151() or on_gfx1100())
        and is_rdna_w4a8
        and is_gate_up
        and (tp_size == 1 or (tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP))
    )
    if is_kernel and pack is not None:
        names = ("weight_packed", "weight_scale", "weight_offset")
        tensors = pack(op, *(getattr(layer, name).data for name in names))
        for name, tensor in zip(names, tensors, strict=True):
            replace_parameter(layer, name, tensor)
        if is_rdna4_w4a8 and (
            envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B
            or envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6
            or envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6
        ):
            # Build lightweight FP32 factor sidecar AT MODEL LOAD TIME (BEFORE
            # vLLM KV-cache memory profiling!) -> 0 post-profile OOM risk!
            from .int4_r9700_largem_gu_v6_flydsl import prepack_layer_v6

            prepack_layer_v6(*tensors, is_gate_up=is_gate_up)
        key = (tensors[0].device, op, n, k)
        if kernels.warm_up is not None and key not in _warmed_shapes:
            kernels.warm_up(op, *tensors)
            _warmed_shapes.add(key)
        if native_w4a8 and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
            from .int4_highm_i8_v2_gfx950_flydsl import prebind_v2_sidecars

            prebind_v2_sidecars(tensors[0], tensors[1], n, k)
        if native_w4a8 and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
            from .int4_mi355x_midm_i8_v3_flydsl import prebind_v3_sidecars

            prebind_v3_sidecars(tensors[0], tensors[1], n, k)
        if native_w4a8 and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4:
            from .int4_mi355x_midm_v4_flydsl import prebind_v4_sidecars

            prebind_v4_sidecars(tensors[0], tensors[1], n, k)
        if native_w4a8 and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5:
            from .int4_mi355x_midm_v5_flydsl import prebind_v5_sidecars

            prebind_v5_sidecars(tensors[0], tensors[1], n, k)
        sw_key = (tensors[0].device, op, n, k, rdna_tp2_fused_swiglu)
        if (
            fused_swiglu
            and kernels.warm_up_swiglu is not None
            and sw_key not in _warmed_swiglu_shapes
        ):
            kernels.warm_up_swiglu(*tensors)
            _warmed_swiglu_shapes.add(sw_key)
            logger.info_once(
                "Glimmer INT4 fused gate_up SwiGLU N=%d K=%d: enabled (M<=32)",
                n,
                k,
            )
        elif (
            (
                rdna_fused_swiglu
                or rdna_tp2_fused_swiglu
                or rdna4_swiglu_v2
                or rdna4_c16_prefill_v4_swiglu
                or r9700_bw_midm_v1_swiglu
                or xtx_pipelined_swiglu
                or gfx11_swiglu_v3
                or gfx11_mlp_v4_swiglu
            )
            and kernels.warm_up_swiglu is not None
            and sw_key not in _warmed_swiglu_shapes
        ):
            par_warm = tp_size == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP
            kernels.warm_up_swiglu(*tensors, parallel=par_warm)
            if par_warm:
                kernels.warm_up_swiglu(*tensors, parallel=False)
            if (
                rdna_tp2_fused_swiglu
                or rdna4_swiglu_v2
                or rdna4_c16_prefill_v4_swiglu
                or r9700_bw_midm_v1_swiglu
                or xtx_pipelined_swiglu
                or gfx11_swiglu_v3
                or gfx11_mlp_v4_swiglu
            ):
                kernels.warm_up_swiglu(
                    *tensors, parallel=par_warm, single_round=True
                )
            _warmed_swiglu_shapes.add(sw_key)
            logger.info_once(
                "Glimmer RDNA INT4 fused gate_up SwiGLU N=%d K=%d tp=%d: "
                "enabled",
                n,
                k,
                tp_size,
            )
        if (
            fused_w4a16_swiglu_en
            and kernels.warm_up_w4a16_swiglu is not None
            and key not in _warmed_w4a16_swiglu_shapes
        ):
            kernels.warm_up_w4a16_swiglu(*tensors)
            _warmed_w4a16_swiglu_shapes.add(key)
            logger.info_once(
                "Glimmer INT4 RDNA fused W4A16 drafter gate_up SwiGLU "
                "N=%d K=%d: enabled (M<=32)",
                n,
                k,
            )
    if (
        (
            envs.VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2
            or envs.VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU
            or envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD
            or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
            or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
            or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1
            or envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1
        )
        and is_kernel
        and op == "w4a8"
        and (n, k) == (39936, 6656)
        and getattr(layer, "tp_size", 1) == 1
        and getattr(layer, "bias", None) is None
        and on_gfx1151()
    ):
        from .int4_strix_swiglu_v2_flydsl import (
            _STRIX_V2_PINNED,
            pinned_swiglu_enabled,
        )

        layer.glimmer_strix_v2_ready = True
        device = layer.weight_packed.device
        if device not in _strix_pinned_warmed:
            weights = (layer.weight_packed, layer.weight_scale, layer.weight_offset)
            for rows in _STRIX_V2_PINNED:
                if pinned_swiglu_enabled(rows):
                    x = torch.zeros((rows, k), dtype=torch.bfloat16, device=device)
                    strix_pinned_swiglu(*_OPS[0](x), *weights)
                    logger.info("Glimmer Strix SwiGLU v2 pinned M=%d", rows)
            _strix_pinned_warmed.add(device)
    layer.fractional_q4_ops = _OPS
    layer.glimmer_native_int4 = is_kernel
    layer.glimmer_int4_native_w4a8 = native_w4a8
    layer.glimmer_int4_fused_swiglu = fused_swiglu
    layer.glimmer_rdna_fused_swiglu = rdna_fused_swiglu
    layer.glimmer_rdna_tp2_fused_swiglu = rdna_tp2_fused_swiglu
    if (
        envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2
        and fused_w4a16_swiglu_en
        and tp_size == 1
        and on_gfx1100()
    ):
        from .int4_rdna3 import xtx_dp2_tile

        layer.glimmer_xtx_dp2_w4a16_swiglu = bool(xtx_dp2_tile("draft_sw", 64, n, k))
    layer.glimmer_int4_w4a16_fused_swiglu = fused_w4a16_swiglu_en
    layer.glimmer_r9700_bw_midm_w4a16_swiglu = r9700_bw_midm_w4a16_swiglu
    layer.glimmer_rdna4_native_w4a8 = is_rdna4_w4a8
    layer.glimmer_rdna4_swiglu_v2 = rdna4_swiglu_v2
    layer.glimmer_rdna4_c16_prefill_v4_swiglu = rdna4_c16_prefill_v4_swiglu
    layer.glimmer_r9700_bw_midm_v1_swiglu = r9700_bw_midm_v1_swiglu
    layer.glimmer_r9700_midm_v1_swiglu = r9700_midm_v1_swiglu
    layer.glimmer_r9700_swiglu_quant_v5 = r9700_swiglu_quant_v5
    layer.glimmer_xtx_pipelined_swiglu = xtx_pipelined_swiglu
    layer.glimmer_gfx11_swiglu_v3 = gfx11_swiglu_v3
    layer.glimmer_gfx11_mlp_v4_swiglu = gfx11_mlp_v4_swiglu
    layer.glimmer_int4_fuse_quant = (
        native_w4a8 and envs.VLLM_ROCM_GLIMMER_INT4_FUSE_QUANT
        and getattr(layer, "tp_size", 1) == 1
    )
    layer.glimmer_int4_gate_quant = (
        envs.VLLM_ROCM_GLIMMER_INT4_GATE_QUANT
        if native_w4a8 and getattr(layer, "tp_size", 1) == 1
        else "off"
    )
