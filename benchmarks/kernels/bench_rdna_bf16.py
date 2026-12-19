# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-cache NemoChonk BF16 decode. Run on a ROCm build with FlyDSL.

VLLM_ROCM_LOSSLESS_PACK=1 PYTHONPATH=. python benchmarks/kernels/bench_rdna_bf16.py
"""

import argparse
import math
from collections import defaultdict

import torch
from bench_rdna_mxfp8_linear import HEAD, measure

from vllm import envs
from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_bf16_logits, rdna_gemv
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.lossless_pack import _lookup, pack_model
from vllm.model_executor.layers.utils import (
    maybe_pad_weight_avoid_cache_aliasing,
    rocm_unquantized_gemm_impl,
)

# Calls per target-model step at TP1.
SHAPES = {
    (18432, 3072): 32,  # GDP input
    (3072, 1536): 32,  # GDP output
    (768, 3072): 28,  # Routed latent down
    (3072, 768): 28,  # Routed latent up
    (96, 3072): 32,  # Decay and beta
    (132, 3072): 8,  # Indexer
    HEAD: 1,
}


def logits(x, w):
    y = rdna_bf16_logits(x, w)
    return y if y is not None else torch.mm(x, w.T, out_dtype=torch.float32)


def benchmark(shape, rows, repeats):
    n, k = shape
    head = shape == HEAD
    count = math.ceil((256 << 20) / (1.5 * n * k))
    layers = torch.nn.ModuleList()
    dense = []
    for _ in range(count):
        w = torch.randn(n, k, device="cuda").bfloat16()
        w = maybe_pad_weight_avoid_cache_aliasing(w)
        dense.append(w)
        layer = torch.nn.Module()
        layer.quant_method = UnquantizedLinearMethod()
        copy = torch.empty_strided(w.shape, w.stride(), dtype=w.dtype, device=w.device)
        layer.weight = torch.nn.Parameter(copy.copy_(w), requires_grad=False)
        layers.append(layer)
    pack_model(layers)
    entries = [_lookup(layer.weight) for layer in layers]
    assert all(entries)
    size = sum(e.packed.nbytes_read() for e in entries) / count
    raw = n * k * 2
    print(
        f"{n}x{k} stride={w.stride(0)} copies={count} ratio={size / raw:.4f} "
        f"wmma={entries[0].use_wmma}"
    )
    dispatch = logits if head else rocm_unquantized_gemm_impl
    if head:
        contiguous = w.contiguous()

    for m in rows:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

        def current(i, x=x):
            return dispatch(x, dense[i])

        def packed(i, x=x):
            return dispatch(x, layers[i].weight)

        for i in range(count):
            ref, actual = current(i), packed(i)
            assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))

        variants = {"current": current, "packed": packed}
        if head and not w.is_contiguous() and m <= 4:
            # Alternative reduction order. For timing only.
            variants["FlyDSL"] = lambda i, x=x: rdna_gemv(x, contiguous)
            variants["FlyDSL"](0)
        ms = measure(variants, count, repeats)
        print(f"M={m:2} " + " ".join(f"{name}={t:.6f} ms" for name, t in ms.items()))
        yield m, ms["current"], ms["packed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument(
        "--rows", type=int, nargs="+", choices=range(1, 17), default=[1, 3]
    )
    args = parser.parse_args()
    assert envs.VLLM_ROCM_LOSSLESS_PACK
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__)
    with torch.cuda.stream(torch.cuda.Stream()):
        totals = defaultdict(float)
        for shape, calls in SHAPES.items():
            for m, dense, packed in benchmark(shape, args.rows, args.repeats):
                totals[m] += calls * (dense - packed)
        for m, saved in totals.items():
            print(f"M={m:2} weighted saving={saved:.4f} ms per target step")
