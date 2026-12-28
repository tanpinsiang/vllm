# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-L2 silicon A/B for `VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU` (One R9700, TP1).

Incumbent: the live `r9700_tp1` preset with `VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1=1`
and the `r97-g0-40` BW spec (override with `--inc-spec`). For every split-wave
tile of the matching `M` bucket it measures, with paired HIP-graph events on a
`>= --ring-mb` distinct-weight ring (gate/up and down rings rotated every call):

  * `gu`: fused gate+up+SwiGLU+INT8 quant alone, and
  * `seq`: activation quant -> fused gate+up -> next down projection.

Gates: literal `diff_bytes == 0` vs the live incumbent (quantized rows, row
scales, row sums and the down output), 50x graph replay determinism, and zero
late JIT inside timed regions. Emits JSON and `RECOMMENDED_SPEC`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

from vllm.models.muse_glimmer.amd.presets import GLIMMER_PRESETS

R97_G0_40_SPEC = (
    "tp1_gu:32=ldsx_sw_32x32_m2n2_h0,tp1_gu:48=reg_sw_48x64_m3n4_h0,"
    "tp1_down:32=ldsx_32x32_m2n2_d3_h1,tp1_down:48=ldsx_48x64_m3n4_d3_h1,"
    "tp1_qkv:32=ldsx_32x64_m2n4_d2_h0,tp1_qkv:48=ldsx_48x64_m3n4_d3_h0,"
    "tp1_o:32=ldsx_32x32_m2n2_d2_h1,tp1_o:48=reg_48x32_m3n1_wt2_h1,"
    "tp1_lmhead:28=ldsx_32x128_m2n8_d2_h0,tp1_lmhead:32=ldsx_32x128_m2n8_d2_h0,"
    "tp1_lmhead:44=ldsx_48x64_m3n4_d2_h0,tp1_lmhead:48=ldsx_48x64_m3n4_d2_h0"
)

for _k, _v in GLIMMER_PRESETS["r9700_tp1"].items():
    os.environ.setdefault(_k, _v)
os.environ["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1"] = "1"
os.environ["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU"] = "0"

import torch  # noqa: E402

from vllm.models.muse_glimmer.amd import int4_r9700_bw_midm_flydsl as bw  # noqa: E402
from vllm.models.muse_glimmer.amd import int4_rdna4  # noqa: E402
from vllm.models.muse_glimmer.amd.int4_r9700_splitwave_gu_flydsl import (  # noqa: E402
    SPLITWAVE_GU_CONFIGS,
)

GROUP = 256
GU = (39936, 6656)
DOWN = (6656, 19968)
CALLS = 52


def _diff_bytes(a, b) -> int:
    if isinstance(a, (tuple, list)):
        return sum(_diff_bytes(x, y) for x, y in zip(a, b))
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum()
    )


def _slot_bytes(n: int, k: int) -> int:
    return n * k // 2 + 2 * n * (k // GROUP) * 2


def _ring(n: int, k: int, ring_mb: int, seed: int):
    slots = max(2, -(-ring_mb * 2**20 // _slot_bytes(n, k)))
    g = torch.Generator(device="cpu").manual_seed(seed)
    codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8).cuda()
    ws = (torch.randn((n, k // GROUP), generator=g) * 0.02).to(torch.float16).cuda()
    off = (torch.randn((n, k // GROUP), generator=g) * 0.4).to(torch.float16).cuda()
    base = int4_rdna4.pack("w4a8", codes, ws, off)
    ring = [base] + [tuple(t.clone() for t in base) for _ in range(slots - 1)]
    torch.accelerator.synchronize()
    return ring


def _set_swg(spec: str | None) -> None:
    os.environ["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU"] = "0" if spec is None else "1"
    os.environ["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC"] = spec or "auto"


def _gu(x, w):
    return int4_rdna4.w4a8_swiglu_quant(*int4_rdna4.act_quant(x), *w)


def _seq(x, w, d):
    return int4_rdna4.w4a8(*_gu(x, w), *d)


def _capture(fn, reps: int):
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fn(i)
    torch.accelerator.synchronize()
    return g


def _paired(graphs: dict[str, torch.cuda.CUDAGraph], reps: int, rounds: int):
    ev = {k: [] for k in graphs}
    names = list(graphs)
    for r in range(rounds):
        order = names if r % 2 == 0 else names[::-1]
        for k in order:
            s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            s.record()
            graphs[k].replay()
            e.record()
            e.synchronize()
            ev[k].append(s.elapsed_time(e) * 1000.0 / reps)
    return {k: statistics.median(v) for k, v in ev.items()}


def _graph_50x(fn, ref) -> tuple[bool, int, int]:
    out = fn()
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.accelerator.synchronize()
    first = tuple(t.clone() for t in out)
    for _ in range(49):
        g.replay()
    torch.accelerator.synchronize()
    d_rep, d_ref = _diff_bytes(out, first), _diff_bytes(out, ref)
    return d_rep == 0 and d_ref == 0, d_ref, d_rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", nargs="+", type=int, default=[32, 48, 64])
    ap.add_argument("--ring-mb", type=int, default=288)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--inc-spec", default=R97_G0_40_SPEC)
    ap.add_argument("--configs", default="", help="comma list; default all of bucket")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    os.environ["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC"] = args.inc_spec

    print(f"Device: {torch.cuda.get_device_name(0)} ring_mb={args.ring_mb}", flush=True)
    gu_ring = _ring(*GU, args.ring_mb, 11)
    dn_ring = _ring(*DOWN, args.ring_mb, 12)
    slots = max(len(gu_ring), len(dn_ring))
    reps = 2 * slots
    gu_mb = len(gu_ring) * _slot_bytes(*GU) / 2**20
    dn_mb = len(dn_ring) * _slot_bytes(*DOWN) / 2**20
    print(
        f"rings: gu {len(gu_ring)} slots {gu_mb:.0f} MiB, down {len(dn_ring)} "
        f"slots {dn_mb:.0f} MiB, {reps} calls per replay",
        flush=True,
    )
    gu_gb = _slot_bytes(*GU) / 1e9

    out: dict = {"inc_spec": args.inc_spec, "ring_mb": [gu_mb, dn_mb], "m": {}}
    pins: list[str] = []
    bad = late = g_fail = 0
    for m in args.m:
        bkt = 32 if m <= 32 else (48 if m <= 48 else 64)
        x = torch.randn((m, GU[1]), generator=torch.Generator().manual_seed(m)) * 0.5
        x = x.to(torch.bfloat16).cuda()
        names = sorted(n for n, c in SPLITWAVE_GU_CONFIGS.items() if c.bm == bkt)
        if args.configs:
            names = [n for n in names if n in args.configs.split(",")]

        _set_swg(None)
        ref_gu = _gu(x, gu_ring[0])
        ref_seq = _seq(x, gu_ring[0], dn_ring[0])
        torch.accelerator.synchronize()
        arms = {"inc": None}
        for name in names:
            _set_swg(f"tp1_gu:{m}={name}")
            got_gu, got_seq = _gu(x, gu_ring[0]), _seq(x, gu_ring[0], dn_ring[0])
            torch.accelerator.synchronize()
            d = _diff_bytes(got_gu, ref_gu) + _diff_bytes(got_seq, ref_seq)
            if d:
                bad += 1
                print(f"  M={m} {name}: FAIL diff_bytes={d}", flush=True)
                continue
            arms[name] = f"tp1_gu:{m}={name}"

        graphs_gu, graphs_seq = {}, {}
        for arm, spec in arms.items():
            _set_swg(spec)
            graphs_gu[arm] = _capture(
                lambda i, x=x: _gu(x, gu_ring[i % len(gu_ring)]), reps
            )
            graphs_seq[arm] = _capture(
                lambda i, x=x: _seq(
                    x, gu_ring[i % len(gu_ring)], dn_ring[i % len(dn_ring)]
                ),
                reps,
            )
        c0 = bw.get_compile_count()
        t_gu = _paired(graphs_gu, reps, args.rounds)
        t_seq = _paired(graphs_seq, reps, args.rounds)
        late += bw.get_compile_count() - c0

        rows = {}
        for arm in arms:
            rows[arm] = {
                "gu_us": t_gu[arm],
                "gu_gbs": gu_gb / (t_gu[arm] / 1e6),
                "seq_us": t_seq[arm],
                "gu_saved_ms_per_round": (t_gu["inc"] - t_gu[arm]) * CALLS / 1000,
                "seq_saved_ms_per_round": (t_seq["inc"] - t_seq[arm]) * CALLS / 1000,
            }
            r = rows[arm]
            print(
                f"  M={m} {arm:<26} gu {r['gu_us']:7.1f} us ({r['gu_gbs']:5.1f} GB/s, "
                f"{r['gu_saved_ms_per_round']:+.3f} ms/rd) | seq {r['seq_us']:7.1f} us "
                f"({r['seq_saved_ms_per_round']:+.3f} ms/rd)",
                flush=True,
            )
        best = min(arms, key=lambda a: t_seq[a])
        graph_ok = True
        if best != "inc":
            _set_swg(arms[best])
            graph_ok, d_ref, d_rep = _graph_50x(lambda x=x: _gu(x, gu_ring[0]), ref_gu)
            print(
                f"  M={m} 50x graph {best}: {'PASS' if graph_ok else 'FAIL'} "
                f"diff_ref={d_ref} diff_replay={d_rep}",
                flush=True,
            )
            if not graph_ok:
                g_fail += 1
                best = "inc"
        pins.append(f"tp1_gu:{m}={'off' if best == 'inc' else best}")
        out["m"][m] = {"rows": rows, "best": best, "graph_50x_pass": graph_ok}

    _set_swg(None)
    out.update(
        recommended_spec=",".join(pins),
        bad_parity=bad,
        late_jit=late,
        graph_50x_fail=g_fail,
    )
    print(f"\nRECOMMENDED_SPEC={out['recommended_spec']}")
    print(f"GATES: bad_parity={bad} late_jit={late} graph_50x_fail={g_fail}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
    return 1 if (bad or late or g_fail) else 0


if __name__ == "__main__":
    sys.exit(main())
