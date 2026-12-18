# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Cold-cache Nano W4A16 decode. Run from the vLLM checkout.

For the two historical baselines, export the source files from the respective
trees and supply the paths with --original and --pr13.

    git show 82c08e5de6:vllm/models/mistral/mistral_large5/amd/rdna_mxfp4.py \
        > /tmp/rdna_base.py
    experts=vllm/model_executor/layers/fused_moe/experts
    git show 6a8840df20:$experts/mxfp4_fused_triton_moe.py \
        > /tmp/pr13.py
    PYTHONPATH=. python benchmarks/kernels/bench_rdna_mxfp4_moe.py \
        --original /tmp/rdna_base.py --pr13 /tmp/pr13.py --flydsl --dots

Time each projection independently. PR #13 writes a BF16 gate, with a separate
activation outside its GEMV. RDNA fuses the activation. All exclude top-k sum.
--dots includes approximate speed references and reports their mismatches.
The int8 reference includes a separate activation quantization launch.
"""

import argparse
import importlib.util
import math
import statistics
from pathlib import Path

import torch

from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import _decode_matmul
from vllm.triton_utils import triton

HIDDEN, INTERMEDIATE, TOPK, EXPERTS = 768, 4096, 10, 512
BYTES_PER_EXPERT = HIDDEN * INTERMEDIATE * 17 // 32


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernels(args):
    def rdna(a, w, s, out, ids, weights, down):
        _decode_matmul(a, w, s, out, ids, weights, 16.0, down, use_flydsl=False)

    yield "rdna", rdna

    if args.original:
        base = load_module(args.original)

        def original(a, w, s, out, ids, weights, down, bn=16, bk=128):
            n = w.shape[1]
            return base._expert_matmul[(ids.numel(), triton.cdiv(n, bn))](
                a,
                w,
                s,
                out,
                ids,
                weights,
                None,
                None,
                None,
                ids.numel(),
                16.0,
                n,
                a.shape[1],
                TOPK,
                down,
                1,
                bn,
                bk,
                num_warps=4,
            )

        yield "original", original

        def retiled(a, w, s, out, ids, weights, down):
            bn, bk = (16, 256) if down else (32, 128)
            original(a, w, s, out, ids, weights, down, bn, bk)

        yield "retiled", retiled

    if args.pr13:
        pr = load_module(args.pr13)

        def pr13(a, w, s, out, ids, weights, down):
            pr.invoke_fused_mxfp4_moe_gemv(
                a,
                w,
                s,
                out,
                ids,
                weights,
                a_is_expanded=down,
                mul_routed_weight=down,
            )

        yield "pr13", pr13

    if args.flydsl:
        from rdna_mxfp4_flydsl import launch

        yield "flydsl", launch
    if args.dots:
        from rdna_mxfp4_dots import bf16_dot, int8_dot

        yield "bf16_dot", bf16_dot
        yield "int8_dot", int8_dot


def measure(variants, m, w, s, down, reps):
    n, k = w.shape[1], w.shape[2] * 2
    routes = m * TOPK
    # Rotate a random permutation in groups of ten, without repeating an
    # expert within a replay. Every graph reads at least 256 MiB of weights.
    calls = math.ceil((256 << 20) / (routes * n * k // 2))
    perm = torch.randperm(EXPERTS, dtype=torch.int32, device="cuda")[: calls * routes]
    ids = perm.view(calls, m, TOPK).unbind()
    weights = torch.randn(m, TOPK, device="cuda").softmax(dim=-1)
    x = torch.randn(routes if down else m, k, device="cuda")
    # Exact products of binary fractions make rounding differences observable.
    x = ((x * 64).round() / 64).bfloat16()
    graphs = {}
    reference = None
    outputs = []
    for name, launch in variants.items():
        dtype = torch.float32 if down and name != "pr13" else torch.bfloat16
        out = torch.empty(routes, n, device="cuda", dtype=dtype)
        outputs.append(out)

        launch(x, w, s, out, ids[0], weights, down)
        check = out
        if not down and name == "pr13":
            check = (16 * torch.tanh(out.float() / 16)).bfloat16().relu().square()
        if name == "rdna":
            reference = check
        elif name.endswith("_dot"):
            count = (check != reference).count_nonzero().item()
            print(f"{name} M={m} K={k} changed {count}/{out.numel()} values")
        else:
            torch.testing.assert_close(check, reference.to(dtype), atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for i in ids:
                launch(x, w, s, out, i, weights, down)
        graphs[name] = graph

    samples = {name: [] for name in variants}
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for rep in range(reps + 2):
        order = list(graphs)
        if rep % 2:
            order.reverse()
        for name in order:
            begin.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if rep >= 2:
                samples[name].append(begin.elapsed_time(end) * 1000 / calls)
    return {name: statistics.median(times) for name, times in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--pr13", type=Path)
    parser.add_argument("--flydsl", action="store_true")
    parser.add_argument("--dots", action="store_true")
    parser.add_argument(
        "--tokens", nargs="+", type=int, choices=range(1, 17), default=[1, 2, 4, 8, 16]
    )
    parser.add_argument("--reps", type=int, default=15)
    args = parser.parse_args()
    torch.manual_seed(123)
    print(torch.cuda.get_device_properties(0), torch.__version__, triton.__version__)
    variants = dict(kernels(args))
    projections = []
    for n, k in [(INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE)]:
        w = torch.randint(256, (EXPERTS, n, k // 2), device="cuda", dtype=torch.uint8)
        s = torch.randint(
            119, 124, (EXPERTS, n, k // 32), device="cuda", dtype=torch.uint8
        )
        projections.append((w, s))
    print("M kernel up_us down_us mean_us 56_calls_ms weights_GB/s")
    for m in args.tokens:
        up, down = [
            measure(variants, m, w, s, bool(i), args.reps)
            for i, (w, s) in enumerate(projections)
        ]
        for name in variants:
            mean = (up[name] + down[name]) / 2
            gbps = m * TOPK * BYTES_PER_EXPERT / (mean * 1e3)
            print(
                m,
                name,
                f"{up[name]:.2f} {down[name]:.2f} {mean:.2f} "
                f"{56 * mean / 1e3:.3f} {gbps:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
