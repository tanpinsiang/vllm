# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's mixed NVFP4 checkpoint and W4A16 assistant on CDNA4."""

from collections.abc import Iterable
from copy import copy

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import _get_linear_backend
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
)
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.modelopt import (
    ACT,
    WEIGHT,
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4Config,
    Shapes,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _dot_pair(weight, x, acc, sel: tl.constexpr):
    # CDNA4's scaled conversion takes an exponent. Keep the full E4M3
    # significand by converting at unity and applying the scale separately.
    pair = tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_bf16_fp4 $0, $1, 1.0 op_sel:" + sel,
        constraints="=v,v",
        args=[weight],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return tl.inline_asm_elementwise(
        "v_dot2_f32_bf16 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[pair, tl.broadcast_to(x[None, :], weight.shape), acc],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gemv(X, W, S, G, Y, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN, BK // 8), tl.float32)
    # Each 32-bit word contains eight weights or two BF16 activations.
    for i in range(tl.cdiv(K, BK)):
        k = i * (BK // 8) + tl.arange(0, BK // 8)
        w = tl.load(W + row[:, None] * (K // 8) + k[None, :], k[None, :] < K // 8, 0)
        g = i * (BK // 16) + tl.arange(0, BK // 16)
        s = tl.load(S + row[:, None] * (K // 16) + g[None, :], g[None, :] < K // 16, 0)
        s = s.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        x0 = tl.load(X + 4 * k, k < K // 8, 0)
        x1 = tl.load(X + 4 * k + 1, k < K // 8, 0)
        x2 = tl.load(X + 4 * k + 2, k < K // 8, 0)
        x3 = tl.load(X + 4 * k + 3, k < K // 8, 0)
        dot = tl.full(w.shape, 0, tl.float32)
        dot = _dot_pair(w, x0, dot, "[0,0,0]")
        dot = _dot_pair(w, x1, dot, "[1,0,0]")
        dot = _dot_pair(w, x2, dot, "[0,1,0]")
        dot = _dot_pair(w, x3, dot, "[1,1,0]")
        scales = tl.broadcast_to(s[:, :, None], (BN, BK // 16, 2))
        acc += dot * scales.reshape(BN, BK // 8)
    tl.store(Y + row, tl.sum(acc, axis=1) * tl.load(G))


@triton.jit
def _decode_pair(w, sel: tl.constexpr):
    return tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp4 $0, $1, 1.0 op_sel:" + sel,
        constraints="=v,v",
        args=[w],
        dtype=tl.uint64,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _decode(w):
    a = _decode_pair(w, "[0,0,0]")
    b = _decode_pair(w, "[1,0,0]")
    c = _decode_pair(w, "[0,1,0]")
    d = _decode_pair(w, "[1,1,0]")
    pairs = tl.interleave(tl.interleave(a, c), tl.interleave(b, d))
    return tl.interleave(
        pairs.to(tl.uint32).to(tl.float32, bitcast=True),
        (pairs >> 32).to(tl.uint32).to(tl.float32, bitcast=True),
    )


@triton.jit
def _unpack(W, S, Y, size: tl.constexpr, T: tl.constexpr):
    start = tl.program_id(0).to(tl.int64)
    t = start * (T // 8) + tl.arange(0, T // 8)
    b = start * (T // 16) + tl.arange(0, T // 16)
    w = tl.load(W + t, t < size // 8, 0)
    scale = tl.load(S + b, b < size // 16, 0)
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    vals = _decode(w[None, :]).reshape(T // 16, 16) * scale[:, None]
    dst = start * T + tl.arange(0, T)
    tl.store(Y + dst, vals.reshape(T), dst < size)


@triton.jit(do_not_specialize=["M"])
def _gemm(
    X,
    W,
    S,
    G,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    split = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK * SK)):
        offset = (split + i * SK) * BK
        word = offset // 8 + tl.arange(0, BK // 8)
        block = offset // 16 + tl.arange(0, BK // 16)
        k = offset + tl.arange(0, BK)
        w = tl.load(
            W + n[:, None] * (K // 8) + word[None, :],
            (n[:, None] < N) & (word[None, :] < K // 8),
            0,
        )
        s = tl.load(
            S + n[:, None] * (K // 16) + block[None, :],
            (n[:, None] < N) & (block[None, :] < K // 16),
            0,
        )
        a = tl.load(
            X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0.0
        )
        # E2M1 times E4M3 is exact in BF16. Keep the tensor scale
        # outside the reduction, as in a block-scaled matrix product.
        scale = s.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        b = _decode(w).reshape(BN, BK // 16, 16) * scale[:, :, None]
        b = b.to(tl.bfloat16).reshape(BN, BK)
        acc = tl.dot(a, tl.trans(b), acc)
    if SK == 1:
        acc *= tl.load(G)
    tl.store(
        Y + (m[:, None] + split * M) * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit(do_not_specialize=["size"])
def _reduce(T, Y, G, size, SK: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(SK):
        acc += tl.load(T + j + i * size, j < size, 0.0)
    tl.store(Y + j, acc * tl.load(G), j < size)


def _linear(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    *,
    config_n: int | None = None,
) -> torch.Tensor:
    n = w.size(0)
    # A row slice must keep the original projection's K reduction order.
    config_n = config_n or n
    m, k = x.shape
    if not m or not n:
        return x.new_empty((m, n))
    assert w.shape == (n, k // 2) and k % 16 == 0
    assert s.shape == (n, k // 16) and g.numel() == 1
    if w.storage_offset() % 4:
        weight = dequantize_to_dtype(w, s, g, x.dtype, swizzle=False)
        return F.linear(x, weight)
    scales = s.view(torch.uint8)
    if (
        envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4
        and 0 < m <= 32
        and n % 2 == 0
        and k % 256 == 0
        and w.data_ptr() % 4 == 0
        and scales.data_ptr() % 4 == 0
    ):
        from vllm.platforms.rocm import on_gfx950

        if on_gfx950():
            from vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl import (
                nvfp4_w4a16_m16_v4,
                pick_nvfp4_m16_v4_config,
            )

            v4_cfg = pick_nvfp4_m16_v4_config(m, config_n, k)
            if v4_cfg is not None:
                return nvfp4_w4a16_m16_v4(x, w, scales, g, config=v4_cfg)
    if (
        envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3
        and 0 < m <= 192
        and n % 2 == 0
        and k % 256 == 0
        and w.data_ptr() % 16 == 0
        and scales.data_ptr() % 4 == 0
    ):
        from vllm.models.muse_glimmer.amd.nvfp4_v3_flydsl import (
            nvfp4_w4a16_v3,
            pick_nvfp4_v3_config,
            supports_nvfp4_v3,
        )

        if supports_nvfp4_v3(m, config_n, k):
            if config_n == n:
                return nvfp4_w4a16_v3(x, w, scales, g)
            cfg = pick_nvfp4_v3_config(m, config_n, k)
            return nvfp4_w4a16_v3(x, w, scales, g, config=cfg)
    if (
        envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V2
        and 0 < m <= 32
        and n % 2 == 0
        and k % 256 == 0
        and w.data_ptr() % 4 == 0
        and scales.data_ptr() % 4 == 0
    ):
        from vllm.models.muse_glimmer.amd.nvfp4_v2_flydsl import (
            SERVING_NVFP4_V2_SHAPES,
            nvfp4_w4a16_v2,
            pick_nvfp4_v2_config,
        )

        if (config_n, k) in SERVING_NVFP4_V2_SHAPES:
            if config_n == n:
                return nvfp4_w4a16_v2(x, w, scales, g)
            cfg = pick_nvfp4_v2_config(m, config_n, k)
            return nvfp4_w4a16_v2(x, w, scales, g, config=cfg)
    y = x.new_empty((m, n))
    if m > 512 or (config_n <= 8192 and m > 384):
        weight = x.new_empty((n, k))
        _unpack[(triton.cdiv(n * k, 2048),)](
            w.view(torch.int32), scales, weight, n * k, 2048, num_warps=2
        )
        accum = torch.mm(x, weight.T, out_dtype=torch.float32)
        _reduce[(triton.cdiv(m * n, 1024),)](accum, y, g, m * n, 1, 1024)
        return y
    if m == 1 and n % 16 == 0 and not x.storage_offset() % 2:
        # Match the tile to the long side of the matrix. The down projection
        # has a wide contraction, the gate/up and vocabulary projections do not.
        bn, bk, warps = 8, 2048, 4
        if config_n >= 16384:
            bn, bk, warps = 16, 1024, 2
        elif k >= 16384:
            bn, bk, warps = 16, 4096, 8
        _gemv[(n // bn,)](
            x.view(torch.int32),
            w.view(torch.int32),
            scales,
            g,
            y,
            k,
            bn,
            bk,
            num_warps=warps,
            num_stages=2,
        )
        return y

    bm = min(128, max(16, triton.next_power_of_2(m)))
    bn, bk = (128, 64) if bm == 128 else (64, 128)
    sk, warps, stages = 1, 4, 2
    instr = 16 if bm in (32, 128) else 0
    if config_n == 8704 and k == 6656:
        # The merged Q/K/V and output gate has 52 K tiles of 128 elements.
        # Split into 13 groups of four to fill the device for short drafts.
        if m <= 32:
            sk, instr, stages = 13, 16, 1
        elif m <= 64:
            sk, instr = 4, 16
        else:
            sk = 4 if m <= 384 else 2
    elif config_n > 8192:
        if bm == 16 and config_n <= 65536:
            bn, warps = 32, 2
        elif m >= 256 and config_n > 65536:
            bm, bn = 256, 64
    else:
        # Narrow outputs need more independent tiles to fill the device.
        sk = 4
        if m <= 32:
            sk = 16 if k >= 16384 else 8
            instr, stages = 16, 1
            if k < 16384 and (bm == 16 or 4096 < config_n < 6000):
                bn, warps = 32, 2
        elif 64 < m <= 128:
            if config_n < 6000:
                bm, bn, bk, instr = 64, 64, 128, 0
            else:
                bk, warps, instr = 128, 8, 32
        elif m == 256 and config_n >= 6000:
            bm, warps = 256, 8
            if k >= 16384:
                instr = 32
    tmp = x.new_empty((sk, m, n), dtype=torch.float32) if sk > 1 else y
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), sk)
    _gemm[grid](
        x,
        w.view(torch.int32),
        scales,
        g,
        tmp,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        sk,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=instr,
    )
    if sk > 1:
        _reduce[(triton.cdiv(m * n, 512),)](tmp, y, g, m * n, sk, 512)
    return y


def try_fused_gate_o_proj(
    layer: torch.nn.Module,
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    *,
    reduce_results: bool = True,
) -> torch.Tensor | None:
    """Fused `apply_packed_gate` + NVFP4 W4A16 `o_proj` on gfx950 (`1 <= M <= 32`).

    Returns `None` to fall back cleanly to `apply_packed_gate` + `o_proj`
    whenever the flag is off or any alignment / dtype / shape / W4A16 guard
    does not match.
    """
    if (
        not envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ
        or envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_rocm()
    ):
        return None
    if (
        attn_output.ndim != 2
        or gate.ndim != 2
        or attn_output.shape != gate.shape
        or attn_output.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or not attn_output.is_contiguous()
        or gate.stride(-1) != 1
        or attn_output.data_ptr() % 16 != 0
        or gate.data_ptr() % 16 != 0
        or (gate.stride(0) * 2) % 16 != 0
    ):
        return None
    m, k = attn_output.shape
    if not (1 <= m <= 32) or k % 256 != 0:
        return None
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if not isinstance(kernel, _GlimmerNvFp4Kernel):
        return None
    if not bool(getattr(layer, "is_w4a16_nvfp4", False)):
        return None
    if getattr(layer, "bias", None) is not None:
        return None
    w = getattr(layer, "weight", None)
    s = getattr(layer, "weight_scale", None)
    g = getattr(layer, "weight_global_scale", None)
    if (
        w is None
        or s is None
        or g is None
        or w.dtype != torch.uint8
        or not w.is_contiguous()
        or w.storage_offset() % 4 != 0
        or w.data_ptr() % 4 != 0
        or not s.is_contiguous()
        or s.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or s.data_ptr() % 4 != 0
    ):
        return None
    n = w.size(0)
    if n < 2 or n % 2 != 0 or w.shape != (n, k // 2) or s.shape != (n, k // 16):
        return None
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return None
    from vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl import (
        nvfp4_w4a16_m16_v4_gated,
        pick_nvfp4_m16_v4_gated_config,
    )

    cfg = pick_nvfp4_m16_v4_gated_config(m, n, k)
    if cfg is None:
        return None
    y = nvfp4_w4a16_m16_v4_gated(
        attn_output, gate, w, s.view(torch.uint8), g, config=cfg
    )
    if (
        reduce_results
        and getattr(layer, "tp_size", 1) > 1
        and getattr(layer, "reduce_results", True)
    ):
        from vllm.distributed import tensor_model_parallel_all_reduce

        y = tensor_model_parallel_all_reduce(y)
    return y


# One row count per tiling `_linear` picks for up to 512 rows. Above that every
# matrix takes the unpacked path, which the full-budget dummy run compiles.
_WARMUP_ROWS = (1, 16, 32, 64, 128, 255, 256, 384, 512)


def warmup_nvfp4_linears(modules: Iterable[torch.nn.Module], max_rows: int) -> int:
    """Compile every row-dependent variant of the Glimmer NVFP4 linears.

    The number of rows picks the tiling, and so the compiled kernel. The dummy
    steps and captured graphs reach only some of them: a short prompt past the
    captured sizes, a few dozen logit rows, or the drafter's context step (one row
    per prompt token, never padded) would compile during serving.
    Returns the number of distinct weight shapes.
    """
    shapes = set()
    tuned_bf16_entries: list[tuple[torch.Tensor, float, dict[int, int]]] = []
    min_cached_rows = max(1, envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M)
    for module in modules:
        if isinstance(module, DFlashKVProjection):
            # Mid-M or the cache can take the upper end of a packed M bucket.
            for rows in sorted({min(m, max_rows) for m in (*_WARMUP_ROWS, 33, 65)}):
                module(
                    torch.zeros(
                        (rows, module.k),
                        dtype=torch.bfloat16,
                        device=module.weight.device,
                    )
                )
            continue
        kernel = getattr(getattr(module, "quant_method", None), "kernel", None)
        if not isinstance(kernel, _GlimmerNvFp4Kernel):
            continue
        cached = getattr(module, "_glimmer_bf16_weight", None)
        weight = module.weight
        if weight.shape in shapes:
            continue
        shapes.add(weight.shape)
        if cached is not None and envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM:
            sols = getattr(module, "_glimmer_bf16_tuned_solutions", None)
            if sols:
                tuned_bf16_entries.append(
                    (cached, float(module._glimmer_bf16_alpha), sols)
                )
        row_sizes = {min(rows, max_rows) for rows in _WARMUP_ROWS}
        if cached is not None:
            row_sizes = {rows for rows in row_sizes if rows < min_cached_rows}
        for rows in sorted(row_sizes):
            x = torch.zeros(
                (rows, 2 * weight.shape[1]), dtype=torch.bfloat16, device=weight.device
            )
            _linear(x, weight, module.weight_scale, module.weight_global_scale)
        if envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3:
            from vllm.models.muse_glimmer.amd.nvfp4_v3_flydsl import warm_up

            warm_up(
                weight,
                module.weight_scale,
                module.weight_global_scale,
                max_rows=min(max_rows, 192),
            )
        if (
            envs.VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1
            or envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM
        ):
            from vllm.models.muse_glimmer.amd.nvfp4_midm_flydsl import (
                preshuffle_nvfp4_weights,
                supports_nvfp4_midm_shape,
            )
            from vllm.models.muse_glimmer.amd.nvfp4_midm_flydsl import (
                warm_up as warm_up_midm,
            )

            n_w, half_k = weight.shape
            k_w = 2 * half_k
            if supports_nvfp4_midm_shape(n_w, k_w):
                w_shuf = getattr(module, "_glimmer_nvfp4_midm_w", None)
                s_shuf = getattr(module, "_glimmer_nvfp4_midm_s", None)
                if w_shuf is None or s_shuf is None:
                    w_shuf, s_shuf = preshuffle_nvfp4_weights(
                        weight, module.weight_scale
                    )
                    module.register_buffer(
                        "_glimmer_nvfp4_midm_w", w_shuf, persistent=False
                    )
                    module.register_buffer(
                        "_glimmer_nvfp4_midm_s", s_shuf, persistent=False
                    )
                warm_up_midm(
                    w_shuf,
                    s_shuf,
                    module.weight_global_scale,
                    n_orig=n_w,
                    k=k_w,
                    max_rows=max_rows,
                )
    if tuned_bf16_entries:
        from vllm.models.muse_glimmer.amd.nvfp4_bf16_tuned import (
            warmup_nvfp4_bf16_tuned_shapes,
        )

        warmup_nvfp4_bf16_tuned_shapes(tuned_bf16_entries, max_rows)
    return len(shapes)


def _use_packed(
    m: int, weight: torch.Tensor, scale: torch.Tensor, config_n: int | None = None
) -> bool:
    if envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3:
        from vllm.models.muse_glimmer.amd.nvfp4_v3_flydsl import supports_nvfp4_v3

        if (
            weight.data_ptr() % 16 == 0
            and scale.data_ptr() % 4 == 0
            and supports_nvfp4_v3(m, config_n or weight.size(0), 2 * weight.size(1))
        ):
            return True
        if 49 <= m <= 64:
            return False
    return m < max(1, envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M)


class _GlimmerNvFp4Kernel(EmulationNvFp4LinearKernel):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        weight, scale = layer.weight, layer.weight_scale
        valid_nvfp4 = (
            weight.dtype == torch.uint8
            and weight.is_contiguous()
            and scale.is_contiguous()
            and scale.dtype in (torch.float8_e4m3fn, torch.uint8)
            and weight.storage_offset() % 4 == 0
        )
        if (
            valid_nvfp4
            and (
                envs.VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1
                or envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM
            )
            and not envs.VLLM_BATCH_INVARIANT
            and (2 * weight.shape[1]) % 256 == 0
        ):
            from vllm.models.muse_glimmer.amd.nvfp4_midm_flydsl import (
                preshuffle_nvfp4_weights,
                supports_nvfp4_midm_shape,
            )

            if supports_nvfp4_midm_shape(weight.shape[0], 2 * weight.shape[1]):
                w_shuf, s_shuf = preshuffle_nvfp4_weights(weight, scale)
                layer.register_buffer(
                    "_glimmer_nvfp4_midm_w", w_shuf, persistent=False
                )
                layer.register_buffer(
                    "_glimmer_nvfp4_midm_s", s_shuf, persistent=False
                )
                logger.info(
                    "Glimmer NVFP4 Mid-M preshuffle: N=%d K=%d W4A16=%s bytes=%d",
                    weight.shape[0],
                    2 * weight.shape[1],
                    layer.is_w4a16_nvfp4,
                    w_shuf.nbytes + s_shuf.nbytes,
                )
        if not envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_CACHE or envs.VLLM_BATCH_INVARIANT:
            return
        if not valid_nvfp4:
            return

        n, packed_k = weight.shape
        k = 2 * packed_k
        cached = torch.empty((n, k), dtype=torch.bfloat16, device=weight.device)
        _unpack[(triton.cdiv(n * k, 2048),)](
            weight.view(torch.int32), scale.view(torch.uint8), cached,
            n * k, 2048, num_warps=2,
        )
        layer.register_buffer("_glimmer_bf16_weight", cached, persistent=False)
        layer._glimmer_bf16_alpha = layer.weight_global_scale.item()
        layer.register_buffer(
            "_glimmer_bf16_zero", cached.new_zeros(()), persistent=False
        )
        tuned_solutions: dict[int, int] = {}
        if envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM and current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx950

            if on_gfx950():
                from vllm.models.muse_glimmer.amd.nvfp4_bf16_tuned import (
                    get_nvfp4_bf16_plans_for_shape,
                )

                tuned_solutions = get_nvfp4_bf16_plans_for_shape(n, k)
        layer._glimmer_bf16_tuned_solutions = tuned_solutions
        logger.info(
            "Glimmer NVFP4 BF16 cache: N=%d K=%d W4A16=%s bytes=%d tuned_m=%d",
            n,
            k,
            layer.is_w4a16_nvfp4,
            cached.nbytes,
            len(tuned_solutions),
        )

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if (
            envs.VLLM_BATCH_INVARIANT
            or x.dtype != torch.bfloat16
            or layer.weight.dtype != torch.uint8
            or not layer.weight.is_contiguous()
            or not layer.weight_scale.is_contiguous()
            or layer.weight_scale.dtype not in (torch.float8_e4m3fn, torch.uint8)
        ):
            if not layer.is_w4a16_nvfp4:
                return super().apply_weights(layer, x, bias)
            weight = dequantize_to_dtype(
                layer.weight,
                layer.weight_scale,
                layer.weight_global_scale,
                x.dtype,
                swizzle=False,
            )
            return F.linear(x, weight, bias)
        a = x.reshape(-1, x.shape[-1]).contiguous()
        cached = getattr(layer, "_glimmer_bf16_weight", None)
        if not layer.is_w4a16_nvfp4:
            a = ref_nvfp4_quant_dequant(a, layer.input_global_scale_inv, 16)
        if (
            envs.VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1
            or envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM
        ):
            from vllm.models.muse_glimmer.amd.nvfp4_midm_flydsl import (
                nvfp4_w4a16_midm,
                nvfp4_w4a16_midm_preshuffled,
                supports_nvfp4_midm,
            )

            if supports_nvfp4_midm(a.shape[0], layer.weight.shape[0], a.shape[1]):
                w_shuf = getattr(layer, "_glimmer_nvfp4_midm_w", None)
                s_shuf = getattr(layer, "_glimmer_nvfp4_midm_s", None)
                if w_shuf is not None and s_shuf is not None:
                    y = nvfp4_w4a16_midm_preshuffled(
                        a,
                        w_shuf,
                        s_shuf,
                        layer.weight_global_scale,
                        n_orig=layer.weight.shape[0],
                    )
                else:
                    y = nvfp4_w4a16_midm(
                        a,
                        layer.weight,
                        layer.weight_scale,
                        layer.weight_global_scale,
                    )
                if bias is not None:
                    y = y + bias
                return y.view(*x.shape[:-1], y.size(-1))
        if cached is None or _use_packed(a.shape[0], layer.weight, layer.weight_scale):
            y = _linear(a, layer.weight, layer.weight_scale, layer.weight_global_scale)
        else:
            tuned_sol = None
            if envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM:
                sols = getattr(layer, "_glimmer_bf16_tuned_solutions", None)
                if sols:
                    tuned_sol = sols.get(a.shape[0])
            if tuned_sol is not None and cached.is_contiguous():
                from vllm.models.muse_glimmer.amd.nvfp4_bf16_tuned import (
                    run_scaled_hipblaslt,
                )

                y = run_scaled_hipblaslt(
                    a, cached, float(layer._glimmer_bf16_alpha), tuned_sol
                )
            else:
                # The BLAS epilogue applies the checkpoint scale before BF16
                # rounding without rounding a globally pre-scaled weight tensor.
                y = torch.addmm(
                    layer._glimmer_bf16_zero,
                    a,
                    cached.T,
                    beta=0,
                    alpha=layer._glimmer_bf16_alpha,
                )
        if bias is not None:
            y = y + bias
        return y.view(*x.shape[:-1], y.size(-1))


@register_weight_loader_v2_supported_method
class ModelOptGlimmerLinearMethod(ModelOptLinearMethod):
    """Use the ModelOpt parameter formats and loader with the local CDNA4 kernel."""

    def create_weights(
        self,
        layer,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = sum(output_partition_sizes)
        shapes = Shapes(output_partition_sizes, input_size_per_partition, params_dtype)
        self.wkey.create_weights(layer, WEIGHT, self.ctx, shapes, weight_loader)
        if self.akey:
            self.akey.create_weights(layer, ACT, self.ctx, shapes, weight_loader)
        self.fmt.extra_weights(layer, shapes, self.ctx, weight_loader)
        self.kernel = _GlimmerNvFp4Kernel(
            NvFp4LinearLayerConfig(act_dtype=params_dtype)
        )
        layer.fp8_weight_only = False


def _glimmer_method(method):
    if (
        type(method) is ModelOptLinearMethod
        and method.spec.weight == kNvfp4Static
        and method.ctx.group_size == 16
    ):
        recipe = "nvfp4_w4a16" if method.akey is None else "nvfp4_w4a4"
        if _get_linear_backend(quantization=recipe) == "auto":
            return ModelOptGlimmerLinearMethod(method.spec, method.ctx, method.fmt)
    return method


class _GlimmerMixedConfig(ModelOptMixedPrecisionConfig):
    def get_quant_method(self, layer, prefix):
        return _glimmer_method(super().get_quant_method(layer, prefix))


_DRAFT_QUANT = "muse_glimmer_dflash2_nvfp4"


class _GlimmerAssistantConfig(ModelOptNvFp4Config):
    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        # Never auto-detect this config for other checkpoints.
        return None

    def get_quant_method(self, layer, prefix):
        return _glimmer_method(super().get_quant_method(layer, prefix))


class DFlashKVProjection(torch.nn.Module):
    """W4A16 context projection derived from post-load Glimmer QKV weights."""

    @classmethod
    def create(cls, projs: list[torch.nn.Module], q_sizes: list[int]):
        if (
            not envs.VLLM_ROCM_GLIMMER_DFLASH_FUSED_KV_ONLY
            or envs.VLLM_BATCH_INVARIANT
            or not projs
            or len(set(q_sizes)) != 1
            or q_sizes[0] % 16
        ):
            return None
        n, k = projs[0].output_size_per_partition, projs[0].input_size_per_partition
        if not 0 < q_sizes[0] < n or n % 16:
            return None
        if not all(
            isinstance(p.quant_config, _GlimmerAssistantConfig)
            and isinstance(p.quant_method, ModelOptGlimmerLinearMethod)
            and getattr(p, "is_w4a16_nvfp4", False)
            and p.bias is None
            and p.params_dtype == torch.bfloat16
            and p.weight.shape == (n, k // 2)
            and p.weight.dtype == torch.uint8
            and p.weight.is_contiguous()
            and p.weight.data_ptr() % 16 == 0
            and p.weight_scale.data_ptr() % 4 == 0
            and p.weight_scale.shape == (n, k // 16)
            and p.weight_scale.dtype in (torch.float8_e4m3fn, torch.uint8)
            and p.weight_scale.is_contiguous()
            for p in projs
        ):
            return None
        return cls(projs, q_sizes[0])

    def __init__(self, projs: list[torch.nn.Module], q_size: int):
        super().__init__()
        self.q_size = q_size
        self.n, packed_k = projs[0].weight.shape
        self.k = 2 * packed_k
        self.refill(projs)

    def refill(self, projs: list[torch.nn.Module]) -> None:
        q = self.q_size
        # ModelOpt already took max(Q,K,V) per layer and retired input_scale.
        # Keep the FP32 multipliers on device, including across graph replays.
        refill_derived(
            self, "scales", torch.stack([p.weight_global_scale for p in projs])
        )
        refill_derived(self, "weight", torch.stack([p.weight[q:] for p in projs]))
        refill_derived(
            self,
            "blocks",
            torch.stack([p.weight_scale[q:].view(torch.uint8) for p in projs]),
        )
        cached = None
        if hasattr(projs[0], "_glimmer_bf16_weight"):
            cached = torch.cat([p._glimmer_bf16_weight[q:] for p in projs])
        refill_derived(self, "_fused_kv_weight", cached)
        # Each preshuffled tile spans 16 consecutive output rows.
        for name in ("_glimmer_nvfp4_midm_w", "_glimmer_nvfp4_midm_s"):
            tiles = None
            if hasattr(projs[0], name):
                tiles = torch.stack([getattr(p, name)[q // 16 :] for p in projs])
            refill_derived(self, name, tiles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logger.info_once(
            "Glimmer DFlash2 fused KV-only context projection active "
            "(layers=%d, KV=%d, K=%d, BF16 cache=%s)",
            len(self.scales),
            self.n - self.q_size,
            self.k,
            self._fused_kv_weight is not None,
        )
        m = x.size(0)
        if self._glimmer_nvfp4_midm_w is not None:
            from vllm.models.muse_glimmer.amd.nvfp4_midm_flydsl import (
                nvfp4_w4a16_midm_preshuffled,
                pick_nvfp4_midm_config,
                supports_nvfp4_midm,
            )

            if supports_nvfp4_midm(m, self.n, self.k):
                cfg = pick_nvfp4_midm_config(m, self.n, self.k)
                return torch.cat(
                    [
                        nvfp4_w4a16_midm_preshuffled(
                            x, w, s, g, n_orig=self.n - self.q_size, config=cfg
                        )
                        for w, s, g in zip(
                            self._glimmer_nvfp4_midm_w,
                            self._glimmer_nvfp4_midm_s,
                            self.scales,
                            strict=True,
                        )
                    ],
                    dim=1,
                )
        cached = self._fused_kv_weight
        if cached is None or _use_packed(m, self.weight[0], self.blocks[0], self.n):
            return torch.cat(
                [
                    _linear(x, w, s, g, config_n=self.n)
                    for w, s, g in zip(
                        self.weight, self.blocks, self.scales, strict=True
                    )
                ],
                dim=1,
            )

        # Do not fold the global scales into BF16 or round the dot before scaling.
        acc = torch.mm(x, cached.T, out_dtype=torch.float32)
        acc = acc.view(m, len(self.scales), self.n - self.q_size)
        y = x.new_empty(acc.shape)
        torch.mul(acc, self.scales[:, None], out=y)
        return y.flatten(1)


def with_glimmer_nvfp4(config: VllmConfig) -> VllmConfig:
    """Specialize only Glimmer's model and its own weight-only assistant."""
    if not current_platform.is_rocm():
        return config
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return config
    spec = config.speculative_config
    if spec is not None and spec.method == "dflash":
        draft = spec.draft_model_config
        if draft and draft.quantization == "modelopt_fp4":
            hf = draft.hf_config
            quant = getattr(hf, "quantization_config", None) or {}
            if (
                "DFlash2DraftModel" in hf.architectures
                and quant.get("quant_algo") == "W4A16_NVFP4"
                and quant.get("group_size") == 16
            ):
                # Draft loading resolves the quantization config separately.
                register_quantization_config(_DRAFT_QUANT)(_GlimmerAssistantConfig)
                draft.quantization = _DRAFT_QUANT
    q = config.quant_config
    if type(q) is not ModelOptMixedPrecisionConfig:
        return config
    local = _GlimmerMixedConfig(
        q.kv_cache_quant_method,
        q.exclude_modules,
        q.quantized_layers,
        q.fp8_config,
        q.nvfp4_config,
        q.w4a16_nvfp4_config,
        q.mxfp8_config,
    )
    local.packed_modules_mapping = q.packed_modules_mapping
    local.online_quantization_config = q.online_quantization_config
    config = copy(config)
    config.quant_config = local
    return config
