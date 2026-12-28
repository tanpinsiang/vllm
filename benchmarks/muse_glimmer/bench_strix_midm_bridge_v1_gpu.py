# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold Strix Halo W4A8 sweep. Run inside the serving environment on gfx1151.

Compare both timing orders against the live Strix preset, including the pinned
gate path. Only emit pins that beat the incumbent in both orders. Savings assume
one head call and 52 calls of every other projection at the indicated M.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
_FLAG = "VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1"
os.environ[_FLAG] = "0"
os.environ["VLLM_ROCM_GLIMMER_PRESET"] = "strix"

import torch  # noqa: E402

from vllm import envs  # noqa: E402
from vllm.models.muse_glimmer.amd import (  # noqa: E402
    int4_strix_midm_iu8_v2_flydsl as mid,
)
from vllm.models.muse_glimmer.amd import int4_strix_swiglu_v2_flydsl as sw  # noqa: E402


def _ring(n, k):
    # Uniform packed bytes have independent uniform high/low INT4 codes.
    # Sample directly in the serving layout to avoid model-load compilation.
    slots = max(2, math.ceil((112 << 20) / (n * k // 2)))
    print(f"N={n} K={k} slots={slots} packed_MiB={slots * n * k / 2**21:.1f}")
    return [
        (
            torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda"),
            torch.empty((n, k // 256), device="cuda").uniform_(0.004, 0.08).half(),
            torch.empty((n, k // 256), device="cuda").normal_(-7.5, 0.6).half(),
        )
        for _ in range(slots)
    ]


def _inputs(m, k):
    x = torch.randn((m, k), device="cuda") * 0.65
    x += (torch.rand_like(x) < 0.03) * torch.randn_like(x) * 9
    x *= torch.linspace(-1.5, 1.5, m, device="cuda").exp()[:, None]
    x[0].zero_()
    return x.bfloat16()


def _check(actual, expected):
    if isinstance(actual, torch.Tensor):
        actual, expected = (actual,), (expected,)
    diff = 0
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        diff += int(torch.count_nonzero(a.view(torch.uint8) != b.view(torch.uint8)))
    if diff:
        raise AssertionError(f"diff_bytes={diff}")


def _time(run, ring, rounds):
    for w in ring:
        run(w)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(rounds + 1)]
    events[0].record()
    for event in events[1:]:
        for w in ring:
            run(w)
        event.record()
    events[-1].synchronize()
    return statistics.median(
        a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)
    ) / len(ring)


def _cell(op, m, ring, rounds, replays):
    from vllm.models.muse_glimmer.amd import int4_rdna3 as rdna

    shape = mid.BRIDGE_SHAPES[op]
    x = rdna.act_quant(_inputs(m, shape[1]))
    gu = op == "gu"
    candidates = mid.bridge_candidates(op, m)

    def select(name):
        os.environ[_FLAG] = "0" if name == "off" else "1"
        os.environ[_FLAG + "_SPEC"] = f"{op}:{m}={name}"
        if name != "off":
            assert mid.pick_bridge_config(m, *shape, swiglu=gu) == candidates[name]
        dispatch = rdna.w4a8
        if gu:
            dispatch = (
                sw.pinned_swiglu_quant
                if sw.pinned_swiglu_enabled(m)
                else rdna.w4a8_swiglu_quant
            )
        return lambda w: dispatch(*x, *w)

    expected = select("off")(ring[0])
    for name in candidates:
        _check(select(name)(ring[0]), expected)
    before = mid.get_compile_count()
    names = ["off", *candidates]
    measures = [
        {name: _time(select(name), ring, rounds) for name in order}
        for order in (names, reversed(names))
    ]
    times = {name: statistics.mean(t[name] for t in measures) for name in names}
    eligible = ["off"]
    for name in candidates:
        if all(t[name] < t["off"] for t in measures):
            eligible.append(name)
        print(
            f"M={m} {op} {name} diff_bytes=0 ms={times[name]:.4f} "
            f"baseline_ms={times['off']:.4f}"
        )
    winner = min(eligible, key=times.get)
    if winner != "off":
        run = select(winner)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run(ring[0])
        for _ in range(replays):
            graph.replay()
        _check(out, expected)
    os.environ[_FLAG] = "0"
    assert before == mid.get_compile_count(), "late bridge JIT"
    saved = (times["off"] - times[winner]) * (1 if op == "head" else 52)
    print(f"M={m} {op} winner={winner} saved_ms={saved:.4f} late_jit=0", flush=True)
    return winner, saved


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ms",
        nargs="+",
        type=int,
        choices=mid.BRIDGE_BUCKETS,
        default=mid.BRIDGE_BUCKETS,
    )
    parser.add_argument(
        "--ops", nargs="+", choices=mid.BRIDGE_SHAPES, default=list(mid.BRIDGE_SHAPES)
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=50)
    args = parser.parse_args()
    if min(args.rounds, args.replays) < 1:
        parser.error("rounds and replays must be positive")
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151")
    envs.disable_envs_cache()
    assert envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
    torch.manual_seed(20261227)
    pins = []
    savings = dict.fromkeys(args.ms, 0.0)
    for op in args.ops:
        ring = _ring(*mid.BRIDGE_SHAPES[op])
        for m in args.ms:
            winner, saved = _cell(op, m, ring, args.rounds, args.replays)
            pins.append(f"{op}:{m}={winner}")
            savings[m] += saved
        del ring
    for m, saved in savings.items():
        print(f"M={m} saved_52_layer_ms={saved:.4f} ops={','.join(args.ops)}")
    spec = ",".join(pins)
    mid.parse_bridge_spec(spec)
    print(f"{_FLAG}_SPEC={spec}")


if __name__ == "__main__":
    main()
