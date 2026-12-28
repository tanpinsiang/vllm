# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP1 projection parity and cold HIP graph replay for the two DP2 row counts.

Run in the RX 7900 XTX serving environment. Optional --activations is a weights-only
torch.save dictionary of BF16 inputs keyed by op:rows, with shape [rows, K].
The round includes activation quantization and the drafter. Attention, norms,
sampling and request scheduling are outside this measurement.
"""

import argparse
import importlib.util
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from vllm.models.muse_glimmer.amd import int4_rdna3 as rdna
    from vllm.models.muse_glimmer.amd import int4_xtx_dp2_midm_v2 as suite

ROOT = Path(__file__).resolve().parents[3]
AMD = ROOT / "vllm/models/muse_glimmer/amd"
SWITCH = "VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2"
RING_BYTES = 288 << 20


def load_local(name):
    spec = importlib.util.spec_from_file_location(name, AMD / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slots(n, k):
    return math.ceil(RING_BYTES / (n * k // 2))


def select(spec):
    os.environ[SWITCH] = "1" if spec else "0"
    os.environ[SWITCH + "_SPEC"] = spec


def inputs(m, activations):
    xs, rings = {}, {}
    for op, (_, n, k) in suite.OPS.items():
        key = f"{op}:{m}"
        if key in activations:
            x = activations[key]
            if x.shape != (m, k) or x.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 [{m}, {k}] for {key}")
            xs[op] = x.cuda().contiguous()
        else:
            x = torch.randn(m, k, device="cuda")
            x[:, ::53] *= 10
            x *= torch.linspace(-1.5, 1.5, m, device="cuda").exp()[:, None]
            x[0].zero_()
            xs[op] = x.bfloat16()
        # Uniform packed nibbles remain uniform under both bijective retiles.
        # Construct them directly to avoid pack() warming unrelated buckets.
        rings[op] = [
            (
                torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8),
                torch.empty(n, k // 256, device="cuda", dtype=torch.float16).uniform_(
                    0.001, 0.007
                ),
                torch.empty(n, k // 256, device="cuda", dtype=torch.float16).normal_(
                    -7.5, 0.6
                ),
            )
            for _ in range(slots(n, k))
        ]
    return xs, rings


def project(op, x, weights):
    if op == "draft_gu":
        m, k = x.shape
        if m <= 32 or rdna.xtx_dp2_tile("draft_sw", m, weights[1].shape[0], k):
            return rdna.w4a16_swiglu(x, *weights)
        # Qwen3MLP at M=64 uses the unfused BF16 gate/up and SiluAndMul.
        gu = rdna.w4a16(x, *weights)
        out = gu.new_empty((m, gu.shape[1] // 2))
        torch.ops._C.silu_and_mul(out, gu)
        return out
    if op.startswith("draft_"):
        return rdna.w4a16(x, *weights)
    if op == "gu":
        return rdna.w4a8_swiglu_quant(*rdna.act_quant(x), *weights)
    q = x if op == "down" else rdna.act_quant(x)
    return rdna.w4a8(*q, *weights)


def projection_round(xs, rings):
    outputs = []

    def call(op, i=0, x=None):
        ring = rings[op]
        y = project(op, xs[op] if x is None else x, ring[i % len(ring)])
        outputs.append(y)
        return y

    for i in range(52):
        call("qkv", i)
        call("o", i)
        call("down", i, call("gu", i))
    call("lm_head")
    call("draft_fc")
    call("draft_kv")
    for i in range(5):
        call("draft_qkv", i)
        call("draft_o", i)
        call("draft_down", i, call("draft_gu", i))
    return outputs


def capture(fn):
    fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = fn()
    graph.replay()
    return graph, outputs


def diff_bytes(actual, expected):
    def flatten(outputs):
        for out in outputs:
            yield from out if isinstance(out, tuple) else (out,)

    diffs = []
    for a, b in zip(flatten(actual), flatten(expected), strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Projection output shape or dtype changed")
        diffs.append(torch.count_nonzero(a.view(torch.uint8) != b.view(torch.uint8)))
    return torch.stack(diffs).sum().item()


def timings(graphs, repeats, samples=4):
    times = {key: [] for key in graphs}
    order = list(graphs)
    for _ in range(samples):
        for key in order:
            graph = graphs[key]
            start, stop = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            graph.replay()
            start.record()
            for _ in range(repeats):
                graph.replay()
            stop.record()
            stop.synchronize()
            times[key].append(start.elapsed_time(stop) / repeats)
        order.reverse()
    return {key: statistics.median(values) for key, values in times.items()}


def sweep(op, m, x, ring):
    kind, n, k = suite.OPS[op]
    if op == "down":
        x = rdna.act_quant(x)

    def run():
        return [project(op, x, w) for w in ring]

    select("")
    base, ref = capture(run)
    graphs = {"off": base}
    for name in suite.candidates(op, m):
        select(f"{op}:{m}={name}")
        if rdna.xtx_dp2_tile(kind, m, n, k) != name:
            raise RuntimeError(f"Inactive pin {op}:{m}={name}")
        graph, out = capture(run)
        db = diff_bytes(out, ref)
        print(f"{op}:{m}={name} diff_bytes={db}")
        if db == 0:
            graphs[name] = graph
    times = timings(graphs, repeats=5)
    best = min(times, key=times.get)
    us = {name: round(ms * 1000 / len(ring), 2) for name, ms in times.items()}
    print(f"{op}:{m} slots={len(ring)} us={us} best={best}")
    return [] if best == "off" else [f"{op}:{m}={best}"]


def measure(m, activations):
    xs, rings = inputs(m, activations)
    pins = []
    for op in suite.OPS:
        if suite.candidates(op, m):
            pins.extend(sweep(op, m, xs[op], rings[op]))

    def run():
        return projection_round(xs, rings)

    select("")
    base, ref = capture(run)
    select(",".join(pins))
    candidate, out = capture(run)
    db = diff_bytes(out, ref)
    if db:
        raise RuntimeError(f"Combined M={m} diff_bytes={db}")
    ms = timings({"incumbent": base, "candidate": candidate}, repeats=2)
    delta = ms["incumbent"] - ms["candidate"]
    print(f"ROUND M={m} diff_bytes={db} ms={ms} saved_ms={delta:.3f}")
    return pins if delta > 0 else []


def main():
    global torch, rdna, suite
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    if args.dry_run:
        suite = load_local("int4_xtx_dp2_midm_v2")
        count = 0
        for op, (kind, n, k) in suite.OPS.items():
            for m in (32, 64):
                for tile in suite.candidates(op, m):
                    pins = suite.parse_spec(f"{op}:{m}={tile}")
                    assert pins[(kind, m, n, k)] == tile
                    count += 1
            print(op, n, k, slots(n, k), "slots")
        print(count, "candidate pins")
        return

    sys.path.insert(0, str(ROOT))
    for key in list(os.environ):
        if key.startswith(("VLLM_ROCM_GLIMMER_", "VLLM_GLIMMER_")):
            del os.environ[key]
    os.environ["VLLM_ROCM_GLIMMER_PRESET"] = "xtx_tp1"
    load_local("presets").apply_glimmer_preset("xtx_tp1")
    select("")
    import torch

    from vllm import envs
    from vllm.models.muse_glimmer.amd import int4_rdna3 as rdna
    from vllm.models.muse_glimmer.amd import int4_xtx_dp2_midm_v2 as suite

    envs.disable_envs_cache()
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx1100":
        raise RuntimeError(f"Expected gfx1100, got {props}")
    print(props, torch.__version__, torch.version.hip)
    torch.manual_seed(103)
    activations = {}
    if args.activations:
        activations = torch.load(
            args.activations, map_location="cpu", weights_only=True
        )
    print("Activation keys", sorted(activations), "using synthetic inputs elsewhere")
    pins = []
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for m in (32, 64):
            pins.extend(measure(m, activations))
    spec = ",".join(pins)
    print(f"elapsed_s={time.monotonic() - start:.1f}")
    print(f"{SWITCH}={int(bool(pins))} {SWITCH}_SPEC='{spec}'")


if __name__ == "__main__":
    main()
