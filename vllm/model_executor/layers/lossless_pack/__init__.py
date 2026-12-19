# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional, lossless RDNA decode copies. Keep dense weights for prefill."""

import weakref
from collections.abc import Callable
from typing import NamedTuple

import torch

from vllm import envs
from vllm.logger import init_logger

from .format import BLOCK, PackedWeight, encode

logger = init_logger(__name__)

_HEAD = (262144, 3072)


class _Entry(NamedTuple):
    owner: weakref.ref
    packed: PackedWeight
    batch: dict[int, Callable]


# The custom op can receive a view of the parameter. Keep the entry only
# while the owner is live, including when a drafter replaces its weight.
_PACKED: dict[tuple[int, int, int, int], _Entry] = {}


def _key(w: torch.Tensor):
    return (w.data_ptr(), w.size(0), w.size(1), w.stride(0))


def _register(w: torch.Tensor, pw: PackedWeight, batch: dict[int, Callable]) -> None:
    key = _key(w)

    def drop(ref: weakref.ref) -> None:
        if key in _PACKED and _PACKED[key].owner is ref:
            del _PACKED[key]

    _PACKED[key] = _Entry(weakref.ref(w, drop), pw, batch)


def _lookup(w: torch.Tensor) -> _Entry | None:
    if not _PACKED or w.ndim != 2 or w.stride(1) != 1:
        return None
    entry = _PACKED.get(_key(w))
    if entry is None:
        return None
    src = entry.owner()
    return entry if src is not None and src.data_ptr() == w.data_ptr() else None


def try_gemm(
    x: torch.Tensor, w: torch.Tensor, *, head: bool = False, matmul: bool = False
) -> torch.Tensor | None:
    entry = _lookup(w)
    if entry is None or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return None
    if x.shape[-1] != w.size(1):
        return None
    m = x.numel() // w.size(1)
    if matmul or (head and m > 4):
        kernel = entry.batch.get(m)
        if kernel is None or not x.is_contiguous() or head != (w.shape == _HEAD):
            return None
        return kernel(x, entry.packed, head=head)
    if not 0 < m <= 5:
        return None
    if head:
        from vllm.platforms.rocm import on_gfx1201

        if w.size(1) != 3072 or w.is_contiguous() != on_gfx1201():
            return None

    from .gemv import gemm

    return gemm(x, entry.packed, head=head).view(*x.shape[:-1], w.size(0))


def _batch_kernels(w: torch.Tensor, head: bool) -> dict[int, Callable]:
    from .flydsl_wmma import flydsl_wmma
    from .wmma import wmma

    shape = (*w.shape, w.stride(0))
    if head:
        if shape == (*_HEAD, 3136):
            return dict.fromkeys(range(5, 49), flydsl_wmma)
    elif shape == (18432, 3072, 3136):
        # Only used when the skinny GEMM guard selected hipBLASLt.
        return dict.fromkeys(range(2, 33), flydsl_wmma)
    elif shape == (3072, 1536, 1536):
        return {6: flydsl_wmma, **dict.fromkeys(range(7, 33), wmma)}
    elif shape == (3072, 768, 768):
        return {6: flydsl_wmma}
    return {}


def _verify(w: torch.Tensor, pw: PackedWeight, head: bool) -> dict[int, Callable]:
    """Compile before graph capture. Check each reduction once per shape."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_gemv
    from vllm.platforms.rocm import on_gfx1151
    from vllm.utils.platform_utils import num_compute_units

    from .gemv import gemm

    gen = torch.Generator(device=w.device).manual_seed(42)
    x = torch.randn(48, w.shape[1], device=w.device, generator=gen).bfloat16()
    for m in range(1, 5 if head else 6):
        if head:
            ref = rdna_gemv(x[:m], w)
        else:
            ref = ops.wvSplitK(w, x[:m], num_compute_units())
        actual = gemm(x[:m], pw, head=head)
        if not torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)):
            raise RuntimeError(f"Packed GEMV mismatch for {w.shape} at M={m}")

    # hipBLASLt can change its solution (and reduction order) between builds.
    if not on_gfx1151():
        return {}
    verified = {}
    for m, kernel in _batch_kernels(w, head).items():
        if head:
            ref = torch.mm(x[:m], w.T, out_dtype=torch.float32)
        else:
            ref = torch.nn.functional.linear(x[:m], w)
        try:
            actual = kernel(x[:m], pw, head=head)
        except Exception:
            logger.warning(
                "Packed WMMA unavailable for %s at M=%d", w.shape, m, exc_info=True
            )
            break
        if torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)):
            verified[m] = kernel
        else:
            logger.warning(
                "Keeping dense %s at M=%d for this hipBLASLt build", w.shape, m
            )
    return verified


@torch.no_grad()
def pack_model(model: torch.nn.Module) -> None:
    """Rebuild decode copies after a load or reload. Dense dispatch stays valid."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or envs.VLLM_BATCH_INVARIANT:
        return
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201
    from vllm.utils.mem_utils import device_memory_info

    if not (on_gfx1151() or on_gfx1201()):
        return

    todo = {}
    for module in model.modules():
        qm = getattr(module, "quant_method", None)
        if (
            type(qm) is not UnquantizedLinearMethod
            or qm._gemm_impl is not rocm_unquantized_gemm
            or getattr(module, "bias", None) is not None
        ):
            continue
        w = module.weight
        if (
            not w.is_cuda
            or w.ndim != 2
            or w.stride(1) != 1
            or w.dtype != torch.bfloat16
        ):
            continue
        n, k = w.shape
        if isinstance(module, ParallelLMHead):
            if k != 3072 or w.is_contiguous() != on_gfx1201():
                continue
        elif not envs.VLLM_ROCM_USE_SKINNY_GEMM or k not in (768, 1536, 3072):
            continue
        if (
            n > 8
            and n % 4 == 0
            and w.stride(0) % BLOCK == 0
            and n * w.stride(0) * 2 < 2**31
        ):
            if (old := _lookup(w)) is not None:
                pw = encode(w.data, dense_escapes=True, out=old.packed)
                _register(w, pw, old.batch)
            else:
                todo[_key(w)] = (
                    w,
                    isinstance(module, ParallelLMHead) or w.shape == _HEAD,
                )
    if not todo:
        return
    dense_bytes = sum(w.nbytes for w, _ in todo.values())
    try:
        device = next(iter(todo.values()))[0].device
        available, total = device_memory_info(device)
        if (
            min(available, total - torch.accelerator.memory_allocated(device))
            < dense_bytes
        ):
            logger.warning("Insufficient room for lossless decode copies")
            return
        verified = {}
        packed = []
        for w, head in todo.values():
            pw = encode(w.data, dense_escapes=True)
            shape = (*w.shape, w.stride(0), head)
            if shape not in verified:
                verified[shape] = _verify(w, pw, head)
            _register(w, pw, verified[shape])
            packed.append(pw)
    except Exception:
        for key in todo:
            _PACKED.pop(key, None)
        logger.warning(
            "Lossless pack unavailable, keeping dense weights", exc_info=True
        )
        return
    logger.info(
        "Lossless pack: %d matrices, %.3f GB BF16, %.3f GB read, %.3f GB extra",
        len(todo),
        dense_bytes / 1e9,
        sum(pw.nbytes_read() for pw in packed) / 1e9,
        sum(pw.p0.nbytes + pw.e.nbytes for pw in packed) / 1e9,
    )
