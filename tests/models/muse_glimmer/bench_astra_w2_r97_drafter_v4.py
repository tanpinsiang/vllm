# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-gfx1201 paired screen for the two DFlash W4A16 V4 schedules.

Run in the Train 14 ROCm environment with rdna4_hip_largem.so installed.
--weights points to the assistant model.safetensors. Without it, use seeded
synthetic weights. TP2 uses the rank-zero layout and excludes collectives.
"""

import argparse
import contextlib
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

ARMS = ("off", "lds", "reg")
ROWS = (32, 64, 96)
PREFIX = "VLLM_ROCM_GLIMMER_"
V4 = PREFIX + "R9700_DRAFTER_V4"


def projections():
    yield "fc", ("fc",)
    for i in range(5):
        prefix = f"layers.{i}."
        yield "qkv", tuple(prefix + f"self_attn.{j}_proj" for j in "qkv")
        yield "o", (prefix + "self_attn.o_proj",)
        yield "gu", tuple(prefix + f"mlp.{j}_proj" for j in ("gate", "up"))
        yield "down", (prefix + "mlp.down_proj",)


def arm(tp, design):
    from vllm import envs
    from vllm.models.muse_glimmer.amd import int4_rdna_drafter_w4a16_v4_flydsl as v4
    from vllm.models.muse_glimmer.amd.presets import resolve_preset

    preset = resolve_preset(f"r9700_tp{tp}")
    flags = {}
    for key in (
        "INT4_KERNELS",
        "INT4_TP",
        "RDNA_DRAFTER_W4A16_V3",
        "RDNA_FLYDSL_W4A16",
        "RDNA_DRAFTER_FUSED_SWIGLU",
        "DRAFTER_LARGEM",
        "R9700_BW_MIDM_V1",
    ):
        flags[PREFIX + key] = preset.get(PREFIX + key) == "1"
    spec = PREFIX + "R9700_BW_MIDM_V1_SPEC"
    flags[spec] = preset.get(spec, "auto")
    flags[V4] = design != "off"
    flags[V4 + "_SPEC"] = (
        "auto" if design != "reg" else ",".join(f"{op}=reg" for op in v4.SHAPES[tp])
    )
    return patch.multiple(envs, **flags)


def plan(rows=ROWS):
    from vllm import envs
    from vllm.models.muse_glimmer.amd import int4_rdna_drafter_w4a16_v4_flydsl as v4

    assert len(list(projections())) == 21
    for tp, shapes in v4.SHAPES.items():
        totals = sum(shapes[op][0] * shapes[op][1] for op, _ in projections())
        assert totals * 132 // 256 == 1317888000 // tp
        for design in ARMS[1:]:
            with arm(tp, design):
                for op, (n, k) in shapes.items():
                    for m in range(16, 98):
                        cfg = v4.select(m, n, k, fused=op == "gu")
                        if 17 <= m <= 96:
                            assert cfg and cfg.design == design and cfg.bucket >= m
                            if m in rows:
                                print(tp, m, op, cfg)
                        else:
                            assert cfg is None
                n, k = shapes["gu"]
                expected = (
                    ("bw", "native", "native")
                    if tp == 1
                    else ("pair", "tree", "native")
                )
                for m, mode in zip(ROWS, expected, strict=True):
                    cfg = v4.select(m, n, k, fused=True)
                    assert cfg.mode == mode and cfg.parts == (
                        2 if mode == "pair" else 1
                    )
                with patch.object(envs, V4 + "_SPEC", "gu=off,gu:m64=lds,gu:57=reg"):
                    assert v4.select(32, n, k, fused=True) is None
                    assert v4.select(56, n, k, fused=True).design == "lds"
                    assert v4.select(57, n, k, fused=True).design == "reg"
                    assert v4.select(57, n, k, fused=False) is None
    print("PLAN PASS", flush=True)


def ring(tp, weights):
    from vllm.models.muse_glimmer.amd import int4_rdna4 as rdna
    from vllm.models.muse_glimmer.amd import int4_rdna_drafter_w4a16_v4_flydsl as v4

    source = contextlib.nullcontext()
    if weights:
        from safetensors import safe_open

        source = safe_open(weights, framework="pt", device="cpu")
    banks = ([], [])
    with source as f:
        for op, keys in projections():
            n, k = v4.SHAPES[tp][op]
            if f is None:
                raw = [
                    torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8),
                    (torch.rand(n, k // 256, device="cuda") * 0.004).half(),
                    (torch.randn(n, k // 256, device="cuda") * 0.25 - 7.5).half(),
                ]
            else:
                raw = []
                for suffix in ("weight_packed", "weight_scale", "weight_offset"):
                    pieces = []
                    for key in keys:
                        tensor = f.get_tensor(f"{key}.{suffix}")
                        axis = 1 if op in ("o", "down") else 0
                        pieces.append(tensor.chunk(tp, dim=axis)[0].contiguous().cuda())
                    raw.append(torch.cat(pieces))
            assert raw[0].shape == (n, k // 2) and raw[0].dtype == torch.uint8
            assert all(
                t.shape == (n, k // 256) and t.dtype == torch.float16 for t in raw[1:]
            )
            packed = rdna.pack("w4a16", *raw)
            banks[0].append((op, packed))
            banks[1].append((op, tuple(t.clone() for t in packed)))
    return banks


def invoke(op, x, packed):
    from vllm import envs
    from vllm.models.muse_glimmer.amd import int4_rdna4 as rdna

    if op == "gu":
        if x.size(0) <= 32 or getattr(envs, V4):
            return rdna.w4a16_swiglu(x, *packed)
        gu = rdna.w4a16(x, *packed)
        out = x.new_empty((x.size(0), gu.size(1) // 2))
        torch.ops._C.silu_and_mul(out, gu)
        return out
    return rdna.w4a16(x, *packed)


def capture(bank, xs, op):
    # Keep the result tensors alive to compare actual graph replay bytes.
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    ys = [
        invoke(label, x, params)
        for (label, params), x in zip(bank, xs, strict=True)
        if op in ("total", label)
    ]
    graph.capture_end()
    return graph, ys


def parity(tag, expected, actual):
    diffs = []
    for a, b in zip(expected, actual, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
        diffs.append((a.view(torch.uint8) != b.view(torch.uint8)).sum())
    values = torch.stack(diffs).tolist()
    if any(values):
        raise AssertionError(f"{tag} diff_bytes by projection {values}")
    return len(values)


def measure(pair, replays):
    for graph in pair:
        graph.replay()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for i in range(replays):
        pair[i % 2].replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / replays


def metrics(bank, op, m, times):
    weights = [params for name, params in bank if op in ("total", name)]
    byte_count = sum(t.nbytes for params in weights for t in params)
    mnk = m * sum(packed.numel() * 2 for packed, _, _ in weights)
    ms = statistics.median(times)
    return dict(
        calls=len(weights),
        ms_round=ms,
        ms_call=ms / len(weights),
        packed_bytes=byte_count,
        GB_s=byte_count / ms / 1e6,
        BF16_TOPS=2 * mnk / ms / 1e9,
        samples_ms=times,
    )


def warm_up(tp, bank, rows):
    from vllm.models.muse_glimmer.amd import int4, int4_rdna4
    from vllm.models.muse_glimmer.amd import int4_rdna_drafter_w4a16_v4_flydsl as v4

    with arm(tp, "off"):
        for op, packed in bank[:5]:
            n, k = v4.SHAPES[tp][op]
            assert int4._select("w4a16", n, k) == (int4_rdna4.w4a16, True)
            for m in rows:
                invoke(
                    op, torch.zeros(m, k, device="cuda", dtype=torch.bfloat16), packed
                )
    for design in ARMS[1:]:
        with arm(tp, design):
            for _, packed in bank[:5]:
                v4.warm_up(*packed)
    torch.accelerator.synchronize()


def inputs(bank):
    # Keep seed 121's original RNG sequence even for reordered or subset runs.
    return {
        m: [
            torch.randn(m, p[0].shape[1] * 2, device="cuda", dtype=torch.bfloat16)
            for _, p in bank
        ]
        for m in ROWS
    }


def screen(tp, banks, m, replays, xs):
    from vllm.models.muse_glimmer.amd import int4_rdna_drafter_w4a16_v4_flydsl as v4

    ops = ("total", *v4.SHAPES[tp])
    graphs = {}
    samples = {op: {d: [] for d in ARMS} for op in ops}
    count = 0
    with arm(tp, "off"):
        ref = [invoke(label, x, p) for (label, p), x in zip(banks[0], xs, strict=True)]
    for design in ARMS:
        with arm(tp, design):
            calls = []
            project = v4.project

            def audit(x, qw, ws, off, cfg, calls=calls, project=project):
                calls.append(cfg)
                return project(x, qw, ws, off, cfg)

            with patch.object(v4, "project", audit):
                eager = [
                    invoke(label, x, p)
                    for (label, p), x in zip(banks[0], xs, strict=True)
                ]
                assert len(calls) == (0 if design == "off" else 21)
                for cfg, (op, _) in zip(calls, banks[0]):
                    assert cfg.design == design and cfg.fused == (op == "gu")
                count += parity(f"tp{tp} M{m} {design} eager", ref, eager)
                print(f"tp{tp} M{m} {design} schedules {calls[:5]}", flush=True)
                for op in ops:
                    captures = [capture(bank, xs, op) for bank in banks]
                    graphs[design, op] = [graph for graph, _ in captures]
                    want = [
                        y
                        for (label, _), y in zip(banks[0], ref, strict=True)
                        if op in ("total", label)
                    ]
                    for graph, outputs in captures:
                        for out in outputs:
                            out.fill_(float("nan"))
                        graph.replay()
                        count += parity(
                            f"tp{tp} M{m} {design} {op} replay", want, outputs
                        )
                assert len(calls) == (0 if design == "off" else 105)
    # Rotate both the arm order and the two independent checkpoint allocations.
    for trial in range(6):
        order = ARMS[trial % 3 :] + ARMS[: trial % 3]
        for op in ops:
            for d in order if trial < 3 else order[::-1]:
                samples[op][d].append(measure(graphs[d, op], replays))
    results = {
        op: {d: metrics(banks[0], op, m, times) for d, times in arms.items()}
        for op, arms in samples.items()
    }
    for op, row in results.items():
        for d, values in row.items():
            print(
                f"tp{tp} M{m} {op} {d}: {values['ms_round']:.4f} ms/rd "
                f"{values['GB_s']:.1f} GB/s {values['BF16_TOPS']:.1f} TOPS",
                flush=True,
            )
    delta = {
        d: results["total"]["off"]["ms_round"] - results["total"][d]["ms_round"]
        for d in ARMS[1:]
    }
    return dict(ops=results, saved_ms=delta, comparisons=count, diff_bytes=0)


def parse_ms(value):
    try:
        rows = tuple(int(m) for m in value.split(","))
    except ValueError:
        rows = ()
    if not rows or len(set(rows)) != len(rows) or not set(rows).issubset(ROWS):
        raise argparse.ArgumentTypeError("expected a unique subset of 32,64,96")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--ms",
        type=parse_ms,
        default=ROWS,
        help="row counts in screen order (32,64,96)",
    )
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--json-out", type=Path, default=Path("drafter-v4.json"))
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        if not torch.cuda.is_available():
            from test_r9700_bw_midm_v1_rocjitsu import _setup_imports

            _setup_imports()
        return plan(args.ms)
    if args.replays < 2 or args.replays % 2:
        parser.error("--replays must be positive and even")
    import flydsl.compiler as flyc

    from vllm.models.muse_glimmer.amd import int4_rdna4 as rdna

    assert torch.accelerator.device_count() == 1 and rdna.on_gfx1201()
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1201"
    torch.manual_seed(121)
    start = time.monotonic()
    result = dict(
        weights=str(args.weights or "synthetic"), replays=args.replays, rows={}
    )

    def reject_jit(*args, **kwargs):
        raise RuntimeError("late FlyDSL compilation after warm-up")

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for tp in (1, 2):
            banks = ring(tp, args.weights)
            warm_up(tp, banks[0], args.ms)
            xs = inputs(banks[0])
            with patch.object(flyc, "compile", reject_jit):
                for m in args.ms:
                    result["rows"][f"tp{tp}_m{m}"] = screen(
                        tp, banks, m, args.replays, xs[m]
                    )
                    args.json_out.write_text(json.dumps(result, indent=2))
            del banks, xs
    results = result["rows"]
    # Only a complete screen can clear all three performance gates.
    if len(args.ms) != len(ROWS):
        print("Subset screen, skipping GO/NO-GO", flush=True)
    else:
        for tp in (1, 2):
            for design in ARMS[1:]:
                gains = [results[f"tp{tp}_m{m}"]["saved_ms"][design] for m in ROWS]
                passed = gains[0] > -0.05 and gains[1] >= 0.45 and gains[2] >= 0.8
                print(f"tp{tp} {design} saved ms {gains} {'GO' if passed else 'NO-GO'}")
                result[f"tp{tp}_{design}_go"] = passed
    result.update(late_jit=0, diff_bytes=0, elapsed_s=time.monotonic() - start)
    args.json_out.write_text(json.dumps(result, indent=2))
    print(f"PASS diff_bytes=0 late_jit=0 seconds={result['elapsed_s']:.2f}", flush=True)


if __name__ == "__main__":
    main()
