# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-cache Nano TP1 linear projections on gfx1151 or gfx120x.

    PYTHONPATH=. python benchmarks/kernels/bench_rdna_mxfp8_linear.py --flydsl

Use HIP graph replay over at least 256 MiB per shape. Trunk times are sums
of medians weighted by layer count. The extra MTP projection is separate.
The BF16-output head baselines only measure speed.
"""

import argparse
import math
import statistics

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_gemv
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)

# (N, K) -> number of calls per trunk step. Attention O and shared down
# have the same shape.
TRUNK = {
    (4608, 3072): 8,
    (3072, 4096): 8 + 28,
    (512, 3072): 8,
    (4096, 3072): 28,
    (12288, 3072): 4,
    (3072, 12288): 4,
}
MTP = (3072, 6144)
HEAD = (262144, 3072)


def measure(variants, count, repeats):
    graphs = {}
    for name, fn in variants.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for i in range(count):
                fn(i)
        graphs[name] = graph
    times = {name: [] for name in graphs}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for rep in range(repeats + 2):
        for name in graphs if rep % 2 else reversed(graphs):
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if rep >= 2:
                times[name].append(start.elapsed_time(end) / count)
    return {name: statistics.median(samples) for name, samples in times.items()}


def benchmark(shape, m, args):
    n, k = shape
    head = shape == HEAD
    count = math.ceil((256 << 20) / (n * k * (2 if head else 1)))
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if head:
        w = torch.randn(count, n, k, device="cuda", dtype=torch.bfloat16)
        scales = [None]
        dense = w
    else:
        codes = torch.randint(256, (count, n, k), device="cuda", dtype=torch.uint8)
        codes.masked_fill_((codes & 127) == 127, 0)
        w = codes.view(torch.float8_e4m3fn)
        scales = torch.randint(
            110, 118, (count, n, k // 32), device="cuda", dtype=torch.uint8
        )
        dense = torch.empty_like(w, dtype=torch.bfloat16)
        for i in range(count):
            dense[i] = dequant_mxfp8_to_bf16(w[i], scales[i])

    variants = {
        "BF16-linear": lambda i: F.linear(x, dense[i]),
        "Triton": lambda i: rdna_gemv(x, w[i], scales[i], use_flydsl=False),
    }
    if head:
        cu = torch.cuda.get_device_properties(0).multi_processor_count
        variants["wvSplitK-BF16"] = lambda i: ops.wvSplitK(w[i], x, cu)
        variants["mm-FP32"] = lambda i: torch.mm(x, w[i].T, out_dtype=torch.float32)
    if args.flydsl:
        from rdna_mxfp8_flydsl import flydsl_gemv

        variants["FlyDSL"] = lambda i: flydsl_gemv(x, w[i], scales[i])

    ref = F.linear(x.double(), dense[0, :512].double()).float()
    for name, fn in variants.items():
        y = fn(0)[:, :512]
        if name in ("Triton", "FlyDSL"):
            assert y.dtype == (torch.float32 if head else torch.bfloat16)
            # Allow half a BF16 ULP after FP32 reduction on the trunk.
            torch.testing.assert_close(
                y.float(), ref, rtol=1e-6 if head else 2**-8, atol=1e-4
            )
    return measure(variants, count, args.repeats)


def report(m, label, times, weights, head=False):
    for name, ms in times.items():
        packed = not head and name in ("Triton", "FlyDSL")
        gb = weights * (33 / 32 if packed else 2) / 1e9
        print(f"{m:2} {label:14} {name:14} {ms:9.5f} {gb * 1000 / ms:7.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, nargs="+", choices=range(1, 17), default=[1, 2, 3, 4]
    )
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--flydsl", action="store_true")
    parser.add_argument("--only", choices=["trunk", "mtp", "head"])
    args = parser.parse_args()
    if max(args.rows) > 4 and args.only not in ("trunk", "mtp"):
        parser.error("The head benchmark supports 1 to 4 rows.")
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__)
    print("BLAS preference", torch.backends.cuda.preferred_blas_library())
    print(" M shape          kernel                ms    GB/s")
    for m in args.rows:
        if args.only in (None, "trunk"):
            totals = {}
            weights = 0
            for (n, k), layers in TRUNK.items():
                times = benchmark((n, k), m, args)
                report(m, f"{n}x{k}", times, n * k)
                for name, ms in times.items():
                    totals[name] = totals.get(name, 0) + layers * ms
                weights += layers * n * k
            report(m, "trunk", totals, weights)
        if args.only in (None, "mtp"):
            report(m, "mtp", benchmark(MTP, m, args), math.prod(MTP))
        if args.only in (None, "head"):
            report(m, "head", benchmark(HEAD, m, args), math.prod(HEAD), head=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
