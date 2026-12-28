# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP graph A/B of the RDNA drafter query path. One device, local TP shapes."""

import json
import statistics
import time

import torch

ROWS = (1, 8, 16, 32, 48, 64)
EPS = 1e-6


def difference(actual, expected):
    """Byte count and maximum BF16 ULP distance, folding signed zeros."""

    def ordered(x):
        i = x.view(torch.int16).int()
        return torch.where(i < 0, -32768 - i, i)

    a, b = actual.contiguous(), expected.contiguous()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise AssertionError("Non-finite output")
    return {
        "bytes": int((a.view(torch.uint8) != b.view(torch.uint8)).sum()),
        "ulp": int((ordered(a) - ordered(b)).abs().max()),
    }


def stock(x, qw, kw, tab, pos, slots, kv, heads, scale):
    from vllm.kernels import vllm_c
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    m = x.size(0)
    k = heads // 4
    a, b, v = x.split((heads * 128, k * 128, k * 128), -1)
    # The ROCm provider flattens the strided 3-D views, including both copies.
    q = vllm_c.rms_norm.impl_fn(a.view(m, heads, 128), qw, EPS).view(m, -1)
    key = vllm_c.rms_norm.impl_fn(b.view(m, k, 128), kw, EPS).view(m, -1)
    q, key = vllm_c.rotary_embedding.impl_fn(pos, q, key, 128, tab, True)
    kc, vc = kv.transpose(1, 2).split(128, -1)
    triton_reshape_and_cache_flash(
        key.view(m, k, 128), v.view(m, k, 128), kc, vc, slots, "auto", scale, scale
    )
    return q


def capture(fn, calls):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(calls):
            result = fn()
    graph.replay()
    return graph, result


def timings(pair, flush, calls):
    # Warm graphs amortize event overhead. A separate eviction sweep precedes
    # each cold sample, outside the events. Alternate order to reduce drift.
    samples = [[], []]
    for i in range(24):
        for arm in (i % 2, 1 - i % 2):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            if flush is not None:
                flush.add_(1)
            start.record()
            pair[arm].replay()
            end.record()
            samples[arm].append((start, end))
    torch.accelerator.synchronize()
    return [
        statistics.median(s.elapsed_time(e) * 1000 / calls for s, e in arm)
        for arm in samples
    ]


def run(m, h, tab, flush):
    from vllm.models.muse_glimmer.amd import dflash_qknorm_rope_kv_flydsl as fused

    k = h // 4

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    x = rand(m, (h + k * 2) * 128)
    qw, kw = rand(2, 128)
    scale = torch.ones((), device="cuda")
    pos = torch.arange(m, device="cuda") + 4096
    pages = torch.randperm(17, device="cuda")
    ids = torch.arange(m, device="cuda")
    slots = pages[ids // 16] * 16 + ids % 16
    kv = rand(17, k, 16, 256)
    out = kv.clone()
    inputs = (x, qw, kw, tab, pos, slots)

    def baseline():
        return stock(*inputs, kv, h, scale)

    def merged():
        return fused.insert(*inputs, out, h, EPS)

    fused.warmup(qw, kw, tab, h, EPS)
    ncompiled = len(fused._compiled)
    for _ in range(3):
        baseline()
        merged()
    ga, qa = capture(baseline, 1)
    gb, qb = capture(merged, 1)
    # Force writes after capture and vary both metadata pointers' contents.
    # Compare every byte of every page, including the untouched sentinel rows.
    worst = {key: {"bytes": 0, "ulp": 0} for key in ("q", "k", "v")}
    for i in range(50):
        x.neg_()
        pos.add_(1)
        slots.copy_(pages[(ids // 16 + i) % 17] * 16 + ids % 16)
        slots[i % 7 :: 7] = -1
        kv.fill_(19)
        out.fill_(19)
        ga.replay()
        gb.replay()
        for name, a, b in (
            ("q", qa, qb),
            ("k", kv[..., :128], out[..., :128]),
            ("v", kv[..., 128:], out[..., 128:]),
        ):
            diff = difference(b, a)
            for key in diff:
                worst[name][key] = max(worst[name][key], diff[key])
    slots.copy_(pages[ids // 16] * 16 + ids % 16)
    cold = timings((ga, gb), flush, 1)
    warm = timings((capture(baseline, 20)[0], capture(merged, 20)[0]), None, 20)
    # Also measure the five-layer subtotal directly, with distinct buffers.
    # No projection or attention work is included between the launches.
    layers = [
        ((rand(*x.shape), *rand(2, 128), tab, pos, slots), kv.clone(), out.clone())
        for _ in range(5)
    ]

    def stock_five():
        return [stock(*args, cache, h, scale) for args, cache, _ in layers]

    def fused_five():
        return [fused.insert(*args, cache, h, EPS) for args, _, cache in layers]

    five = (capture(stock_five, 1)[0], capture(fused_five, 1)[0])
    cold_five = timings(five, flush, 1)
    warm_five = timings((capture(stock_five, 4)[0], capture(fused_five, 4)[0]), None, 4)
    assert len(fused._compiled) == ncompiled
    ok = (
        max(warm[1], cold[1]) < 20
        and worst["q"]["ulp"] <= 1
        and worst["k"]["ulp"] <= 1
        and worst["v"]["bytes"] == 0
    )
    print(
        json.dumps(
            dict(
                tp=32 // h,
                rows=m,
                cold_us=cold,
                warm_us=warm,
                cold_five_us=cold_five,
                warm_five_us=warm_five,
                five_under_20_us=max(cold_five[1], warm_five[1]) < 20,
                replays=50,
                worst=worst,
                passed=ok,
            )
        ),
        flush=True,
    )
    return ok


@torch.inference_mode()
def main():
    started = time.monotonic()
    torch.manual_seed(356)
    with torch.cuda.stream(torch.cuda.Stream()):
        freqs = torch.arange(8192, device="cuda")[:, None] * (
            1e6 ** (-torch.arange(64, device="cuda") / 64.0)
        )
        table = torch.cat([freqs.cos(), freqs.sin()], dim=1).bfloat16()
        flush = torch.zeros(128 * 1024 * 1024, device="cuda", dtype=torch.uint8)
        print(torch.cuda.get_device_name(), "median us [stock, fused]")
        results = [run(m, h, table, flush) for h in (32, 16) for m in ROWS]
    print("PASS" if all(results) else "FAIL", "seconds", time.monotonic() - started)
    return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
