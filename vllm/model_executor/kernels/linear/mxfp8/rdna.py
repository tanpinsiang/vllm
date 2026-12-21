# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA decode projections with BF16 inputs and FP32 accumulation."""

import functools
from importlib import import_module

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode, get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .emulation import EmulationMxfp8LinearKernel
from .Mxfp8LinearKernel import Mxfp8LinearLayerConfig

logger = init_logger(__name__)

_BLOCK_K = 1024
_ON_GFX1151 = False
_ON_GFX1201 = False
_RDNA4 = False
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201, on_rdna4

    _ON_GFX1151 = on_gfx1151()
    _ON_GFX1201 = on_gfx1201()
    _RDNA4 = on_rdna4()


@functools.cache
def _flydsl_gemv():
    if not (_ON_GFX1151 or _ON_GFX1201):
        return None
    try:
        from .rdna_flydsl import flydsl_gemv
    except ImportError:
        return None
    return flydsl_gemv


@triton.jit
def rdna_e4m3_to_float(q):
    # Align E4M3's mantissa and sign in half. Correcting the exponent bias
    # after widening also handles E4M3 subnormals.
    b = q.to(tl.uint16)
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where((b & 127) == 127, float("nan"), f)


@triton.jit
def _expand_mxfp8(q, s):
    f = rdna_e4m3_to_float(q)
    # E8M0 zero denotes 2**-127, a subnormal in FP32.
    scale = tl.where(s == 0, 0x00400000, s.to(tl.int32) << 23)
    w = tl.reshape(f, (s.numel, 32)) * tl.reshape(
        scale.to(tl.float32, bitcast=True), (s.numel, 1)
    )
    return tl.reshape(w, q.shape).to(tl.bfloat16)


@triton.jit
def _gemv_kernel(
    X,
    W,
    S,
    Bias,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE_W: tl.constexpr,
):
    n = tl.program_id(0)
    if N * STRIDE_W >= 2**31:
        n = n.to(tl.int64)
    acc = ()
    for _ in tl.static_range(M):
        acc += (tl.full((BLOCK_K // WIDTH,), 0.0, tl.float32),)

    for t in range(K // BLOCK_K):
        start = t * BLOCK_K
        if K % 2048 == 0 and (M <= 4 or K == 4096):
            # Stagger 2 KiB-aligned rows across memory channels.
            start = ((t + n) % (K // BLOCK_K)) * BLOCK_K
        k = start + tl.arange(0, BLOCK_K)
        w = tl.load(W + n * STRIDE_W + k)
        if S is not None:
            s = tl.load(S + n * (K // 32) + start // 32 + tl.arange(0, BLOCK_K // 32))
            weight = _expand_mxfp8(w, s).to(tl.float32)
        else:
            weight = w.to(tl.float32)

        next_acc = ()
        for i in tl.static_range(M):
            x = tl.load(X + i * K + k).to(tl.float32)
            prod = tl.reshape(x * weight, (BLOCK_K // WIDTH, WIDTH))
            next_acc += (acc[i] + tl.sum(prod, 1),)
        acc = next_acc

    for i in tl.static_range(M):
        y = tl.sum(acc[i], 0)
        if Bias is not None:
            y += tl.load(Bias + n).to(tl.float32)
        tl.store(Out + i * N + n, y)


@triton.jit
def _skinny_gemm(
    X,
    W,
    S,
    Bias,
    Out,
    m,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PANEL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    STAGGER: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BM)
    if STAGGER:
        # Group 16-column tiles with the same K start.
        col = tl.arange(0, BN)
        cols = (
            pid // STAGGER * (STAGGER * BN)
            + pid % STAGGER * 16
            + col // 16 * (STAGGER * 16)
            + col % 16
        )
        rows += tl.program_id(2) * BM
    else:
        cols = pid * BN + tl.arange(0, BN)
    if N * STRIDE_W >= 2**31:
        cols = cols.to(tl.int64)
        pid = pid.to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // BK // SPLIT_K):
        # Stagger packed rows across memory channels. BF16 rows are padded.
        if STAGGER:
            # Match the per-column FlyDSL K order, including split boundaries.
            steps: tl.constexpr = K // BK // SPLIT_K
            step = (i + (pid % STAGGER) * (steps // STAGGER)) % steps
            start = tl.program_id(1) * (K // SPLIT_K) + step * BK
        elif SPLIT_K > 1:
            start = (i * SPLIT_K + tl.program_id(1)) * BK
        else:
            start = i * BK if S is None else ((i + pid) % (K // BK)) * BK
        k = start + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < m, 0)
        if PANEL:
            base = (pid * K + start) * BN
            packed = tl.load(W + base + tl.arange(0, BN * BK))
            s = tl.load(S + base // 32 + tl.arange(0, BN * BK // 32))
            tile = tl.reshape(_expand_mxfp8(packed, s), (BK // 32, BN, 32))
            w = tl.reshape(tl.permute(tile, 1, 0, 2), (BN, BK))
        else:
            w_ptr = W + cols[:, None] * STRIDE_W + k[None, :]
            if N % (BN * max(STAGGER, 1)):
                w = tl.load(w_ptr, cols[:, None] < N, 0)
            else:
                w = tl.load(w_ptr)
            if S is not None:
                groups = start // 32 + tl.arange(0, BK // 32)
                s_ptr = S + cols[:, None] * (K // 32) + groups[None, :]
                if N % (BN * max(STAGGER, 1)):
                    s = tl.load(s_ptr, cols[:, None] < N, 0)
                else:
                    s = tl.load(s_ptr)
                w = _expand_mxfp8(w, s)
        acc = tl.dot(x, tl.trans(w), acc)
    if SPLIT_K > 1:
        Out += tl.program_id(1) * m * N
    elif Bias is not None:
        acc += tl.load(Bias + cols, cols < N, 0)[None, :]
    tl.store(
        Out + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < m) & (cols[None, :] < N),
    )


def _use_skinny_gemm(m: int, n: int, k: int, *, head: bool) -> bool:
    # The narrow indexer projection needs additional K parallelism.
    if not head and (n, k) == (512, 3072):
        return _ON_GFX1151 and 16 < m <= 48
    return (
        _ON_GFX1151
        and (4 if head else 8) < m <= 48
        and n >= 3072
        and n % 16 == 0
        and k % 128 == 0
    )


@triton.jit(do_not_specialize=["m"])
def _mxfp8_mm(
    X,
    W,
    S,
    Partial,
    m,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLITS: tl.constexpr,
):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // (64 * SPLITS)):
        start = split * (K // SPLITS) + i * 64
        k = start + tl.arange(0, 64)
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < m, 0)
        w = tl.load(W + cols[:, None] * K + k[None, :])
        scales = tl.load(
            S + cols[:, None] * (K // 32) + start // 32 + tl.arange(0, 2)[None, :]
        )
        tile = _expand_mxfp8(w, scales)
        acc = tl.dot(x, tl.trans(tile), acc)
    dest = Partial + (split * m + rows[:, None]) * N + cols[None, :]
    tl.store(dest, acc, rows[:, None] < m)


@triton.jit(do_not_specialize=["m"])
def _reduce_splits(Partial, Bias, Out, m, N: tl.constexpr, SPLITS: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0.0, tl.float32)
    for t in tl.static_range(SPLITS):
        acc += tl.load(Partial + t * m * N + i, i < m * N, 0.0)
    if Bias is not None:
        acc += tl.load(Bias + i % N).to(tl.float32)
    tl.store(Out + i, acc, i < m * N)


def _use_decode_wmma(m: int) -> bool:
    # Avoid compiling a FlyDSL specialization for every short prompt. Logits
    # run outside the forward context and use only the sampled rows.
    return m <= 48 and (
        not is_forward_context_available()
        or get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    )


def _wide_wmma(x, weight, scales, bias, head, stagger, splits):
    n, k = weight.shape
    m = x.numel() // k
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32 if head else torch.bfloat16)
    out = x.new_empty((splits, m, n), dtype=torch.float32) if splits > 1 else y
    # All K partitions and rotation offsets are multiples of 64.
    if scales is not None:
        bm, bn = 128, 32
    elif n >= 3072:
        bm, bn = 64, 128
    else:
        bm, bn = 128, 64
    blocks = triton.cdiv(n, bn * stagger) * stagger
    _skinny_gemm[(blocks, splits, triton.cdiv(m, bm))](
        x.contiguous(),
        weight.view(torch.uint8) if scales is not None else weight,
        scales,
        bias,
        out,
        m,
        n,
        k,
        weight.stride(0),
        bm,
        bn,
        64,
        False,
        splits,
        stagger,
        num_warps=4,
        num_stages=2,
    )
    if splits > 1:
        _reduce_splits[(triton.cdiv(m * n, 256),)](
            out, bias, y, m, n, splits, num_warps=2
        )
    return y


def use_rdna_bf16_logits(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        (_ON_GFX1151 or _RDNA4)
        and not envs.VLLM_BATCH_INVARIANT
        and (
            0 < x.shape[0] <= 4
            or _use_skinny_gemm(x.shape[0], *weight.shape, head=True)
            or (
                _ON_GFX1201
                and 4 < x.shape[0] <= 8
                and weight.is_contiguous()
                and _flydsl_gemv() is not None
            )
        )
        and x.shape[1] == weight.shape[1] == 3072
        and x.dtype == weight.dtype == torch.bfloat16
        # gfx11 pads the lm_head row stride against cache aliasing.
        and weight.stride(1) == 1
    )


def rdna_bf16_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    if _ON_GFX1201 and envs.VLLM_ROCM_GFX1201_PACKED_HEAD:
        from vllm.model_executor.layers.lossless_pack.gfx1201_head import (
            try_packed_head,
        )

        if (out := try_packed_head(x, weight)) is not None:
            return out
    if _ON_GFX1201 and envs.VLLM_ROCM_RDNA_INVARIANT:
        from .rdna_bf16_wmma import bf16_linear

        if (out := bf16_linear(x, weight, head=True)) is not None:
            return out
    if not use_rdna_bf16_logits(x, weight):
        return None
    if envs.VLLM_ROCM_LOSSLESS_PACK:
        from vllm.model_executor.layers.lossless_pack import try_gemm

        if (out := try_gemm(x, weight, head=True)) is not None:
            return out
    return rdna_gemv(x, weight)


def rdna_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    use_flydsl: bool = True,
    panel: bool = False,
) -> torch.Tensor:
    """Packed MXFP8 linear or unscaled BF16 projection to FP32 logits."""
    n, k = weight.shape
    m = x.numel() // k
    if panel or (
        x.dtype == torch.bfloat16 and _use_skinny_gemm(m, n, k, head=scales is None)
    ):
        bm = max(16, triton.next_power_of_2(m))
        bn = 32 if not panel and n % 32 == 0 and n >= 4096 and bm == 16 else 16
        bk = 128 if bm == 16 or (scales is None and bm == 32) else 64
        if panel and n >= 12288 and bm <= 32:
            bk = 32
        split_k = 8 if n == 512 else 1
        dtype = torch.float32 if scales is None or split_k > 1 else torch.bfloat16
        out = x.new_empty((split_k, *x.shape[:-1], n), dtype=dtype)
        _skinny_gemm[(n // bn, split_k)](
            x.contiguous(),
            weight if scales is None else weight.view(torch.uint8),
            scales,
            bias,
            out,
            m,
            n,
            k,
            weight.stride(0),
            bm,
            bn,
            bk,
            panel,
            split_k,
            num_warps=bn // 16,
            num_stages=2,
        )
        if split_k > 1:
            result = out.sum(0)
            if bias is not None:
                result.add_(bias)
            return result.bfloat16()
        return out[0]
    if (
        use_flydsl
        and (not _ON_GFX1201 or x.numel() <= 8 * weight.shape[1])
        and (fn := _flydsl_gemv()) is not None
        and (out := fn(x, weight, scales, bias)) is not None
    ):
        return out
    block_k = _BLOCK_K
    if scales is None:
        dtype, warps, width = torch.float32, 4, 8
    else:
        weight = weight.view(torch.uint8)
        dtype, warps, width = torch.bfloat16, 2, 16
        if _RDNA4 and n >= 1024 and m <= 4:
            warps, width = 4, 1
        elif m == 4 and n >= 3072 and k in (3072, 4096):
            warps = 1
            width = 8 if k == 3072 else 16
        elif m > 4:
            # Fit all rows in one wave without spilling the accumulators.
            block_k = 512 if m <= 8 else 256
            warps, width = 1, 8
    out = torch.empty((*x.shape[:-1], n), dtype=dtype, device=x.device)
    _gemv_kernel[(n,)](
        x.contiguous(),
        weight,
        scales,
        bias,
        out,
        m,
        n,
        k,
        block_k,
        width,
        weight.stride(0),
        num_warps=warps,
    )
    return out


@triton.jit
def _expand_weights(W, S, Out, BLOCK_K: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    k = block * BLOCK_K + tl.arange(0, BLOCK_K)
    s = block * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    tl.store(Out + k, _expand_mxfp8(tl.load(W + k), tl.load(S + s)))


# Compiled specializations only. No tensors are kept alive across model reloads.
_WMMA_ROWS: dict[tuple[torch.device, int, int, torch.dtype | None, bool], set[int]] = {}


_TP2_SHAPES = {
    (512, 3072),
    (2048, 3072),
    (2560, 3072),
    (6144, 3072),
    (3072, 2048),
    (3072, 6144),
}


def _fixed_wmma(n: int, k: int, panel: bool) -> bool:
    return (
        _ON_GFX1201
        and envs.VLLM_ROCM_RDNA_INVARIANT
        and not panel
        and (n, k) in _TP2_SHAPES
    )


def _wmma_rows(n: int, k: int, panel: bool) -> range:
    mode = envs.VLLM_ROCM_MXFP8_WMMA
    if (
        mode == "off"
        or envs.VLLM_BATCH_INVARIANT
        or not (_ON_GFX1151 or _ON_GFX1201)
        or n % 16
        or k % 128
        or n * k >= 2**31
    ):
        return range(0)
    if _ON_GFX1201:
        if not panel and (
            (k == 3072 and n in (512, 2048, 2560, 3072, 6144))
            or (n == 3072 and k in (2048, 6144))
        ):
            return range(9 if n == 512 else 8, 49)
        if mode != "on":
            return range(0)
    # Preserve the existing reduction through 16 rows on Strix. Only narrow
    # panels and the row-major 3072x4096 use the same 128-column K stagger.
    if _ON_GFX1151 and not panel and (n, k) != (3072, 4096):
        return range(17, 49)
    return range(9 if k == 4096 else 8, 49)


@torch.no_grad()
def _prepare_wmma(layer: torch.nn.Module) -> None:
    weight, scales = layer.weight, layer.weight_scale
    bias = getattr(layer, "bias", None)
    n, k = weight.shape
    panel = n < 12288 and hasattr(layer, "panel_weight")
    if _fixed_wmma(n, k, panel):
        return
    rows = _wmma_rows(n, k, panel)
    if not rows or not weight.is_cuda:
        return
    key = (weight.device, n, k, bias.dtype if bias is not None else None, panel)
    if key in _WMMA_ROWS:
        return
    verified: set[int] = set()
    _WMMA_ROWS[key] = verified
    try:
        from .rdna_wmma import flydsl_mxfp8_wmma
    except ImportError:
        return

    try:
        # One-hot rows isolate weight decoding from the FP32 reduction order.
        # Random rows check the same K traversal across all batch sizes.
        gen = torch.Generator(device=weight.device).manual_seed(42)
        x = torch.randn(48, k, device=weight.device, generator=gen).bfloat16()
        cols = [0, 15, k // 2, k - 1]
        x[:4].zero_()
        for i, col in enumerate(cols):
            x[i, col] = 1
        expanded = torch.empty_like(weight, dtype=torch.bfloat16)
        _expand_weights[(weight.numel() // _BLOCK_K,)](
            weight.view(torch.uint8), scales, expanded, _BLOCK_K
        )
        expected = expanded[:, cols].T.float()
        if bias is not None:
            expected += bias.float()
        w = layer.panel_weight if panel else weight
        ref = flydsl_mxfp8_wmma(x, w, scales, bias, panel=panel)
        if ref is None or not torch.equal(ref[:4], expected.bfloat16()):
            logger.warning("MXFP8 WMMA decode check failed for %s", weight.shape)
            return
        for m in rows:
            y = flydsl_mxfp8_wmma(x[:m], w, scales, bias, panel=panel)
            if y is None or not torch.equal(
                y.view(torch.int16), ref[:m].view(torch.int16)
            ):
                logger.warning("MXFP8 WMMA mismatch for %s at M=%d", weight.shape, m)
                continue
            if _ON_GFX1151 and m <= 16:
                s = layer.panel_scale if panel else scales
                old = rdna_gemv(x[:m], w, s, bias, panel=panel)
                if not torch.equal(old.view(torch.int16), y.view(torch.int16)):
                    logger.warning("Keeping old GEMM for %s at M=%d", weight.shape, m)
                    continue
            verified.add(m)
    except Exception:
        logger.warning("MXFP8 WMMA unavailable for %s", weight.shape, exc_info=True)


@functools.cache
def _gfx1151_short_dense_module():
    try:
        return import_module(".rdna_short_prefill", __package__)
    except ImportError:
        return None


@functools.cache
def _gfx1151_sparse_down_module():
    try:
        return import_module(".rdna_mxfp8_sparse_down_gfx1151", __package__)
    except ImportError:
        return None


def rdna_bf16_prefill(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Dense BF16 projection shared by unquantized and expanded weights."""
    if _ON_GFX1151 and envs.VLLM_ROCM_ML5_GFX1151_SHORT_DENSE_PREFILL:
        module = _gfx1151_short_dense_module()
        if module is not None:
            out = module.flydsl_dense_bf16_gemm(x, weight)
            if out is not None:
                return out
    try:
        from .rdna_bf16_prefill import flydsl_dense_bf16_gemm
    except ImportError:
        return torch.nn.functional.linear(x, weight)
    out = flydsl_dense_bf16_gemm(x, weight)
    return out if out is not None else torch.nn.functional.linear(x, weight)


@functools.cache
def _gfx1201_dense_module():
    try:
        return import_module(
            "vllm.model_executor.kernels.linear.flydsl_dense_bf16_gfx1201"
        )
    except ImportError:
        return None


def try_gfx1201_dense_prefill(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor | None:
    if (
        not _ON_GFX1201
        or envs.VLLM_ROCM_RDNA_INVARIANT
        or envs.VLLM_BATCH_INVARIANT
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not is_forward_context_available()
    ):
        return None
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    for layer in metadata.values():
        if isinstance(layer, GDNAttentionMetadata):
            if (
                layer.num_prefill_tokens < 256
                or layer.num_decode_tokens
                or layer.num_spec_decodes
            ):
                return None
            break
    else:
        return None

    module = _gfx1201_dense_module()
    if module is None:
        return None
    n, k = weight.shape
    x2 = x.view(-1, k)
    cfg = module.select_config(x2.shape[0], n, k)
    if cfg is None:
        return None
    out = module.flydsl_dense_bf16_gemm_gfx1201(x2, weight, cfg=cfg)
    return out.view(*x.shape[:-1], n)


def _rdna_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
    panel_weight: torch.Tensor | None = None,
    panel_scale: torch.Tensor | None = None,
    col_weight: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    col_fast_scale: bool = False,
) -> torch.Tensor:
    # The model compiler traces with a prefill-sized input. Dispatch on the
    # actual token count inside the op, including during HIP graph capture.
    n, k = weight.shape
    m = x.numel() // k
    if (
        _ON_GFX1151
        and col_weight is not None
        and col_scale is not None
        and bias is None
        and 0 < m <= 4
        and envs.VLLM_ROCM_ML5_GFX1151_SPARSE_DOWN
        and not envs.VLLM_BATCH_INVARIANT
    ):
        module = _gfx1151_sparse_down_module()
        if module is not None and module.can_use_sparse_down(m, n, k, bias):
            return module.flydsl_mxfp8_sparse_down(
                x, col_weight, col_scale, fast_scale=col_fast_scale
            )
    if m and _fixed_wmma(n, k, panel_weight is not None):
        from .rdna_wmma import _select_config, flydsl_mxfp8_wmma

        if _use_decode_wmma(m):
            y = flydsl_mxfp8_wmma(x, weight, scales, bias)
            if y is not None:
                return y
        _, stagger, _, splits = _select_config(m, n, k, False)
        return _wide_wmma(x, weight, scales, bias, False, stagger, splits)
    if 8 <= m <= 48:
        # Wide panels use a different (32-column) K stagger.
        panel = n < 12288 and panel_weight is not None
        key = (weight.device, n, k, bias.dtype if bias is not None else None, panel)
        if m in _WMMA_ROWS.get(key, ()):
            from .rdna_wmma import flydsl_mxfp8_wmma

            w = panel_weight if panel and panel_weight is not None else weight
            if (out := flydsl_mxfp8_wmma(x, w, scales, bias, panel=panel)) is not None:
                return out
    if (
        _ON_GFX1201
        and 8 < m <= 48
        and n % 64 == 0
        and k in (2048, 3072, 4096, 6144, 12288)
        and n * k < 2**31
    ):
        # Split K to fill the GPU even for a single tile of verification rows.
        bm = 16 if m <= 16 else 32
        splits = k // (256 if m > 32 and k == 4096 else 512)
        bn = 2 * bm if k == 4096 else 16
        if (m > 16 and (k == 2048 or (n, k) == (2048, 3072))) or (
            m > 32 and (n, k) in ((6144, 3072), (3072, 6144))
        ):
            bm, bn = (64 if m > 32 else 32), 64
        partial = torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
        out = x.new_empty((*x.shape[:-1], n))
        _mxfp8_mm[(n // bn, triton.cdiv(m, bm), splits)](
            x.contiguous(),
            weight.view(torch.uint8),
            scales,
            partial,
            m,
            n,
            k,
            bm,
            bn,
            splits,
            num_warps=4 if bn == 64 else 1,
            num_stages=2,
        )
        _reduce_splits[(triton.cdiv(m * n, 256),)](
            partial, bias, out, m, n, splits, num_warps=2
        )
        return out
    if panel_weight is not None and panel_scale is not None and 8 <= m <= 48:
        return rdna_gemv(x, panel_weight, panel_scale, bias, panel=True)
    if 0 < m <= 16 or (
        _use_skinny_gemm(m, n, k, head=False) and (n != 512 or bias is None)
    ):
        return rdna_gemv(x, weight, scales, bias)
    short_prefill = (
        _ON_GFX1151
        and m >= 1024
        and bias is None
        and envs.VLLM_ROCM_ML5_GFX1151_SHORT_DENSE_PREFILL
    )
    if short_prefill and m < 4096:
        module = _gfx1151_short_dense_module()
        if module is not None:
            out = module.flydsl_mxfp8_prefill_gemm(x.reshape(-1, k), weight, scales)
            if out is not None:
                return out.view(*x.shape[:-1], n)
    expanded = torch.empty_like(weight, dtype=torch.bfloat16)
    _expand_weights[(weight.numel() // _BLOCK_K,)](
        weight.view(torch.uint8), scales, expanded, _BLOCK_K
    )
    if short_prefill or (_ON_GFX1151 and m >= 2048 and bias is None):
        return rdna_bf16_prefill(x, expanded)
    if (
        _ON_GFX1201
        and m >= 256
        and bias is None
        and envs.VLLM_ROCM_ML5_GFX1201_DENSE_PREFILL
        and (out := try_gfx1201_dense_prefill(x, expanded)) is not None
    ):
        return out
    return torch.nn.functional.linear(x, expanded, bias)


def _rdna_mxfp8_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
    panel_weight: torch.Tensor | None = None,
    panel_scale: torch.Tensor | None = None,
    col_weight: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    col_fast_scale: bool = False,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


if _ON_GFX1151 or _RDNA4:
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="rdna_mxfp8_linear",
        op_func=_rdna_mxfp8_linear,
        fake_impl=_rdna_mxfp8_linear_fake,
    )


class RdnaMxfp8LinearKernel(EmulationMxfp8LinearKernel):
    """Keep E4M3 weights packed for decode. Expand on demand for prefill."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if (_ON_GFX1151 or _RDNA4) and not envs.VLLM_BATCH_INVARIANT:
            return True, None
        return False, "requires gfx1151 or gfx120x without batch invariance"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        n, k = c.weight_shape
        if c.bmm_batch_size is not None or not n or not k or k % _BLOCK_K:
            return False, "requires a linear with K divisible by 1024"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        n, k = layer.weight.shape
        scales = layer.weight_scale.data[:n, : k // MXFP8_BLOCK_SIZE]
        replace_parameter(layer, "weight", layer.weight.data.contiguous())
        replace_parameter(layer, "weight_scale", scales.contiguous())
        config = get_current_vllm_config_or_none()
        extra = config.additional_config if config is not None else None
        if (
            _use_skinny_gemm(16, n, k, head=False)
            and isinstance(extra, dict)
            and extra.get("rdna_mxfp8_panels")
        ):
            # Small GEMVs and prefill still use row-major weights.
            for name, data in (
                ("panel_weight", layer.weight),
                ("panel_scale", layer.weight_scale),
            ):
                tile = data.detach().reshape(n // 16, 16, k // 32, -1)
                packed = tile.transpose(1, 2).contiguous().view_as(data)
                layer.register_buffer(name, packed, persistent=False)
        _prepare_wmma(layer)
        if (
            _ON_GFX1151
            and envs.VLLM_ROCM_ML5_GFX1151_SHORT_DENSE_PREFILL
            and layer.weight.is_cuda
        ):
            module = _gfx1151_short_dense_module()
            if module is not None:
                module.prewarm_all_rdna_prefill(layer.weight.device)
        if (
            _ON_GFX1151
            and envs.VLLM_ROCM_ML5_GFX1151_SPARSE_DOWN
            and not envs.VLLM_BATCH_INVARIANT
            and getattr(layer, "_rdna_relu2_down", False)
            and getattr(layer, "bias", None) is None
            and layer.weight.is_cuda
            and layer.weight.dtype == MXFP8_VALUE_DTYPE
        ):
            module = _gfx1151_sparse_down_module()
            if module is not None and module.is_supported_shape(n, k):
                col_w, col_s, has_nonfinite, fast_scale = module.repack_mxfp8_col_major(
                    layer.weight, layer.weight_scale
                )
                if not has_nonfinite:
                    layer.register_buffer("col_weight", col_w, persistent=False)
                    layer.register_buffer("col_scale", col_s, persistent=False)
                    layer._col_fast_scale = fast_scale
                    module.prewarm_sparse_down(
                        layer.weight.device, n, k, fast_scale=fast_scale
                    )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n, k = layer.weight.shape
        if (
            x.dtype == torch.bfloat16
            and x.shape[-1] == k
            and layer.weight.dtype == MXFP8_VALUE_DTYPE
            and (bias is None or (bias.shape == (n,) and bias.is_contiguous()))
        ):
            return torch.ops.vllm.rdna_mxfp8_linear(
                x,
                layer.weight,
                layer.weight_scale,
                bias,
                getattr(layer, "panel_weight", None),
                getattr(layer, "panel_scale", None),
                getattr(layer, "col_weight", None),
                getattr(layer, "col_scale", None),
                bool(getattr(layer, "_col_fast_scale", False)),
            )
        return super().apply_weights(layer, x, bias)
