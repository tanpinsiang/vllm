# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-KV HIP graph screen for one RX 7900 XTX. Run from a staged vLLM tree."""

import argparse
import json
import math
import os
import statistics

import torch
from test_xtx_attn_v2_rocjitsu import _make_branching_tree, _make_inputs
from test_xtx_decode_attn_v3 import reference


def rotation(length, window):
    # At least 288 MiB read *between* visits, counting only visible tokens.
    payload = min(length - 16, window or length) * 1024
    return 1 + math.ceil((288 << 20) / payload), payload


def inputs(length, window):
    q, kv, table, sl = _make_inputs(16, length - 16, 2, 16, 17 + length)
    paths = _make_branching_tree()[0]
    expected = reference(q, kv, table, paths, length, window=window)
    if window:
        # Retain a whole preceding page for the HIP kernel's rounded reads.
        first = max(0, (length - 15 - window) // 16 - 1)
        kv = kv.index_select(0, table[0, first:].long())
        table[:, :first] = 0
        table[0, first:] = torch.arange(len(kv), dtype=torch.int32)
    return q, kv, table, sl, paths, expected


def benchmark(length, window, replays):
    from vllm.v1.attention.ops import (
        rocm_rdna_hip as hip,
    )
    from vllm.v1.attention.ops import (
        xtx_decode_attn_v3_flydsl as v3,
    )
    from vllm.v1.attention.ops import (
        xtx_long_decode_attn_v2_flydsl as v2,
    )

    copies, payload = rotation(length, window)
    q, kv, table, sl, paths, expected = (x.cuda() for x in inputs(length, window))
    pool = kv.unsqueeze(0).expand(copies, *kv.shape).clone().unbind()
    outs = torch.empty((copies, *q.shape), device=q.device, dtype=q.dtype)
    scale = 128**-0.5
    if window:
        variant = hip.variant_for(32, 2, 128, 1, 16, hip.KVLayout.HND, window, q.dtype)
        if variant is None or (module := hip.load(variant)) is None:
            raise RuntimeError("The staged gfx1100 rowwise HIP library is required")
        scratch = hip.make_scratch(variant, q.device, 16)
        names = ["hip", "window"]
    else:
        names = ["v2", "stream", "pinned"]

    def run(name, cache, out):
        if name == "hip":
            module.decode_attn(
                q,
                cache,
                table,
                out,
                *scratch,
                sl,
                scale,
                tree_rows=paths,
                verify_rows=16,
            )
        elif name == "v2":
            v2.xtx_long_decode_attn_v2(
                q,
                cache,
                table,
                out,
                sl,
                scale,
                paths=paths,
                variant="hix2_split_qs",
                num_splits=96,
            )
        else:
            v3.xtx_decode_attn_v3(
                q, cache, table, out, sl, scale, paths=paths, plan=name
            )

    def check(name):
        err = (outs.float() - expected).flatten(1).norm(dim=1).max() / expected.norm()
        if not err.item() < 0.005:
            raise RuntimeError(f"{name} length={length} rel_l2={err.item()}")
        return err.item()

    graphs = {}
    for name in names:
        run(name, pool[0], outs[0])
    torch.accelerator.synchronize()
    before = (len(v3._compiled), v2.get_compile_count())
    errors = {}
    for name in names:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for cache, out in zip(pool, outs.unbind(), strict=True):
                run(name, cache, out)
        graphs[name] = graph
        outs.fill_(float("nan"))
        graph.replay()
        errors[name] = check(name)
        for _ in range(3):
            graph.replay()

    samples = {name: [] for name in names}
    for order in (names, names[::-1]) * 3:
        for name in order:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(1000 * start.elapsed_time(end) / (copies * replays))
    if before != (len(v3._compiled), v2.get_compile_count()):
        raise RuntimeError("Late compilation")
    layers = 39 if window else 13
    for name in names:
        us = statistics.median(samples[name])
        print(
            json.dumps(
                dict(
                    length=length,
                    window=window,
                    kernel=name,
                    median_us=us,
                    samples_us=samples[name],
                    ms_round=layers * us / 1000,
                    rel_l2=errors[name],
                    effective_GBs=min(length, window or length) * 1024 / us / 1000,
                    cold_MiB=(copies - 1) * payload / 2**20,
                    late_jit=0,
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replays", type=int, default=10)
    args = parser.parse_args()
    cases = [(59256, 0), (59256, 2048), (2048, 2048), (32768, 0), (131072, 0)]
    if args.dry_run:
        for length, window in cases:
            copies, payload = rotation(length, window)
            q, kv, table, sl, paths, ref = inputs(length, window)
            assert (copies - 1) * payload >= (288 << 20)
            assert int(sl[0]) == length and paths.shape == (16, 17)
            assert table.max() < len(kv) and q.shape == ref.shape
            assert torch.isfinite(ref).all() and ref.norm() > 0
            print("PASS", length, window, copies, "copies")
        return
    os.environ.setdefault("VLLM_ROCM_RDNA_ATTN_GLIMMER", "1")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1100"):
        raise RuntimeError("Requires one gfx1100")
    from vllm.v1.attention.ops.xtx_decode_attn_v3_flydsl import warm_up_xtx_decode_v3

    with torch.cuda.stream(torch.cuda.Stream()):
        for plan in ("stream", "pinned"):
            warm_up_xtx_decode_v3(torch.device("cuda", 0), plan, True)
        for length, window in cases:
            benchmark(length, window, args.replays)


if __name__ == "__main__":
    main()
