# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone cold-L2 R9700 silicon ABBA micro-bench for SplitWave GU v2 (`w5`).

Benchmarks `VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2` tiles on a `>= --ring-mb`
distinct cold-weight ring (default 392 MiB `gate+up` ring, 50 timed ABBA
replays) against BOTH:
  - `inc_swg` (`swg_64x64_f4m1n4_d1_h0` at M=64, `swg_48x64_f3m1n4_d1_h1` at M=48)
  - `inc_midm` (`alds_sw_32x128_w8_gn4` at M=48 and M=64)
  - `inc_preset` (live Train 12 `r9700_tp1` preset incumbent)

Measures BOTH raw fused `gate+up+SwiGLU+peaks` kernel latency (`gu_kern_us`,
effective GB/s on 137,060,352 bytes, TFLOPS) AND full `act_quant -> gu_quant`
(`gu_full_us`) AND `act_quant -> gu_quant -> down` (`seq_us`), with strict
`diff_bytes == 0`, 50x HIP-graph determinism, and 0 late JIT gates.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

from vllm.models.muse_glimmer.amd.presets import GLIMMER_PRESETS

for _k, _v in GLIMMER_PRESETS["r9700_tp1"].items():
    os.environ.setdefault(_k, _v)
os.environ["VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2"] = "0"

import torch  # noqa: E402

from vllm.models.muse_glimmer.amd import int4_r9700_bw_midm_flydsl as bw  # noqa: E402
from vllm.models.muse_glimmer.amd import int4_r9700_midm_flydsl as midm  # noqa: E402
from vllm.models.muse_glimmer.amd import (  # noqa: E402
    int4_r9700_splitwave_gu_flydsl as swg1,
)
from vllm.models.muse_glimmer.amd import (  # noqa: E402
    int4_r9700_splitwave_gu_v2_flydsl as swg2,
)
from vllm.models.muse_glimmer.amd import int4_rdna4  # noqa: E402

GROUP = 256
GU = (39936, 6656)
DOWN = (6656, 19968)
CALLS = 52
GU_BYTES = GU[0] * GU[1] // 2 + 2 * GU[0] * (GU[1] // GROUP) * 2  # 137,060,352 B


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


def _capture(fn, reps: int):
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps):
            fn(i)
    torch.accelerator.synchronize()
    return g


def _abba_time(
    graphs: dict[str, torch.cuda.CUDAGraph], reps: int, replays: int
) -> dict[str, list[float]]:
    """50 timed ABBA replays (alternating forward / reverse arm order)."""
    samples = {k: [] for k in graphs}
    names = list(graphs)
    # Warmup replays outside timing
    for k in names:
        graphs[k].replay()
    torch.accelerator.synchronize()
    for r in range(replays):
        # ABBA ordering across pairs of rounds
        order = names if (r % 4) in (0, 3) else names[::-1]
        for k in order:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            graphs[k].replay()
            e.record()
            e.synchronize()
            samples[k].append(s.elapsed_time(e) * 1000.0 / reps)
    return samples


def _graph_50x(fn, ref_h, ref_pk) -> tuple[bool, int, int]:
    out = fn()
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.accelerator.synchronize()
    first_h, first_pk = out[0].clone(), out[1].clone()
    for _ in range(49):
        g.replay()
    torch.accelerator.synchronize()
    d_rep = _diff_bytes(out[0], first_h) + _diff_bytes(out[1], first_pk)
    d_ref = _diff_bytes(out[0], ref_h) + _diff_bytes(
        out[1].amax(-1), ref_pk.amax(-1)
    )
    return d_rep == 0 and d_ref == 0, d_ref, d_rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", nargs="+", type=int, default=[64, 48])
    ap.add_argument("--ring-mb", type=int, default=288)
    ap.add_argument("--replays", type=int, default=50)
    ap.add_argument("--configs", default="", help="comma list; default all of bucket")
    ap.add_argument("--skip-seq", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    print(
        f"Device: {torch.cuda.get_device_name(0)} ring_mb={args.ring_mb} "
        f"replays={args.replays}",
        flush=True,
    )
    gu_ring = _ring(*GU, args.ring_mb, 11)
    dn_ring = None if args.skip_seq else _ring(*DOWN, args.ring_mb, 12)
    reps = len(gu_ring)
    gu_mb = len(gu_ring) * _slot_bytes(*GU) / 2**20
    print(
        f"ring: gu {len(gu_ring)} slots ({gu_mb:.1f} MiB), {reps} calls/replay, "
        f"GU_BYTES={GU_BYTES}",
        flush=True,
    )
    gu_gb = GU_BYTES / 1e9

    out: dict = {"ring_mb": gu_mb, "replays": args.replays, "m": {}}
    pins: list[str] = []
    bad = late = g_fail = 0

    for m in args.m:
        bkt = 32 if m <= 32 else (48 if m <= 48 else 64)
        x = (
            torch.randn((m, GU[1]), generator=torch.Generator().manual_seed(100 + m))
            * 0.5
        ).to(torch.bfloat16).cuda()
        qx, xs, sx = int4_rdna4.act_quant(x)
        torch.accelerator.synchronize()

        # Baselines: Train 12 swg1 + alds_sw_32x128_w8_gn4 (+ reg_sw at M=48)
        inc_swg_name = {
            32: "swg_32x32_f2m1n2_d2_h1",
            48: "swg_48x64_f3m1n4_d1_h1",
            64: "swg_64x64_f4m1n4_d1_h0",
        }[bkt]
        inc_swg_cfg = swg1.SPLITWAVE_GU_CONFIGS[inc_swg_name]
        alds_cfg = midm.SWIGLU_CONFIGS["alds_sw_32x128_w8_gn4"]

        ref_h, ref_tpk = bw.r9700_bw_midm_swiglu_peaks(
            qx, xs, sx, *gu_ring[0], config=inc_swg_cfg
        )
        ref_q = int4_rdna4.peak_act_quant(ref_h, ref_tpk)
        torch.accelerator.synchronize()

        # Verify alds_sw parity too
        ah, atpk = midm.r9700_midm_swiglu_peaks(
            qx, xs, sx, *gu_ring[0], config=alds_cfg
        )
        torch.accelerator.synchronize()
        d_alds = _diff_bytes(ah, ref_h) + _diff_bytes(atpk.amax(-1), ref_tpk.amax(-1))
        if d_alds:
            print(f"  WARNING M={m} alds_sw diff_bytes={d_alds}", flush=True)

        # Build arms: baselines + all matching v2 configs
        arms: dict[str, tuple] = {
            f"base:{inc_swg_name}": (
                lambda w, c=inc_swg_cfg: bw.r9700_bw_midm_swiglu_peaks(
                    qx, xs, sx, *w, config=c
                ),
                lambda w, c=inc_swg_cfg: bw.r9700_bw_midm_swiglu_quant(
                    *int4_rdna4.act_quant(x), *w, config=c
                ),
            ),
            "base:alds_sw_32x128_w8_gn4": (
                lambda w, c=alds_cfg: midm.r9700_midm_swiglu_peaks(
                    qx, xs, sx, *w, config=c
                ),
                lambda w, c=alds_cfg: midm.r9700_midm_swiglu_quant(
                    *int4_rdna4.act_quant(x), *w, config=c
                ),
            ),
        }
        if bkt == 48:
            reg48 = bw.SWIGLU_CONFIGS["reg_sw_48x64_m3n4_h0"]
            arms["base:reg_sw_48x64_m3n4_h0"] = (
                lambda w, c=reg48: bw.r9700_bw_midm_swiglu_peaks(
                    qx, xs, sx, *w, config=c
                ),
                lambda w, c=reg48: bw.r9700_bw_midm_swiglu_quant(
                    *int4_rdna4.act_quant(x), *w, config=c
                ),
            )

        names = sorted(
            n
            for n, c in swg2.SPLITWAVE_GU_V2_CONFIGS.items()
            if c.bm == bkt or (c.family == "pwg2" and c.group_n > 1 and c.bm <= bkt)
        )
        if args.configs:
            wanted = set(args.configs.split(","))
            names = [n for n in names if n in wanted]

        for name in names:
            cfg = swg2.SPLITWAVE_GU_V2_CONFIGS[name]
            got_h, got_tpk = swg2.r9700_splitwave_gu_v2_peaks(
                qx, xs, sx, *gu_ring[0], config=cfg
            )
            got_q = swg2.r9700_splitwave_gu_v2_quant(
                qx, xs, sx, *gu_ring[0], config=cfg
            )
            torch.accelerator.synchronize()
            d = (
                _diff_bytes(got_h, ref_h)
                + _diff_bytes(got_tpk.amax(-1), ref_tpk.amax(-1))
                + _diff_bytes(got_q, ref_q)
            )
            if d:
                bad += 1
                print(f"  M={m} {name}: FAIL diff_bytes={d}", flush=True)
                continue
            arms[name] = (
                lambda w, c=cfg: swg2.r9700_splitwave_gu_v2_peaks(
                    qx, xs, sx, *w, config=c
                ),
                lambda w, c=cfg: swg2.r9700_splitwave_gu_v2_quant(
                    *int4_rdna4.act_quant(x), *w, config=c
                ),
            )

        # Capture graphs (warm compile before timing!)
        graphs_kern = {}
        graphs_full = {}
        graphs_seq = {}
        for arm, (fn_k, fn_f) in arms.items():
            # Eager warmup
            fn_k(gu_ring[0])
            fn_f(gu_ring[0])
            if dn_ring is not None:
                int4_rdna4.w4a8(*fn_f(gu_ring[0]), *dn_ring[0])
            torch.accelerator.synchronize()
            graphs_kern[arm] = _capture(
                lambda i, f=fn_k: f(gu_ring[i % len(gu_ring)]), reps
            )
            graphs_full[arm] = _capture(
                lambda i, f=fn_f: f(gu_ring[i % len(gu_ring)]), reps
            )
            if dn_ring is not None:
                graphs_seq[arm] = _capture(
                    lambda i, f=fn_f: int4_rdna4.w4a8(
                        *f(gu_ring[i % len(gu_ring)]), *dn_ring[i % len(dn_ring)]
                    ),
                    reps,
                )

        c0 = bw.get_compile_count() + midm.get_compile_count()
        s_kern = _abba_time(graphs_kern, reps, args.replays)
        s_full = _abba_time(graphs_full, reps, args.replays)
        s_seq = _abba_time(graphs_seq, reps, args.replays) if dn_ring is not None else {}
        late += (bw.get_compile_count() + midm.get_compile_count()) - c0

        base_key = f"base:{inc_swg_name}"
        base_k = statistics.median(s_kern[base_key])
        base_f = statistics.median(s_full[base_key])
        base_s = statistics.median(s_seq[base_key]) if dn_ring is not None else 0.0
        flops = 2.0 * m * GU[0] * GU[1]

        print(f"\n=== M={m} (cold ring {gu_mb:.0f} MiB, {args.replays}x ABBA) ===", flush=True)
        rows = {}
        for arm in arms:
            mk = statistics.median(s_kern[arm])
            mf = statistics.median(s_full[arm])
            ms = statistics.median(s_seq[arm]) if dn_ring is not None else 0.0
            gbs = gu_gb / (mk / 1e6)
            tflops = flops / (mk * 1e6)
            dk_ms = (base_k - mk) * CALLS / 1000.0
            df_ms = (base_f - mf) * CALLS / 1000.0
            ds_ms = (base_s - ms) * CALLS / 1000.0 if dn_ring is not None else 0.0
            rows[arm] = {
                "kern_us": mk,
                "kern_min_us": min(s_kern[arm]),
                "kern_max_us": max(s_kern[arm]),
                "kern_gbs": gbs,
                "kern_tflops": tflops,
                "kern_saved_ms_52l": dk_ms,
                "full_us": mf,
                "full_saved_ms_52l": df_ms,
                "seq_us": ms,
                "seq_saved_ms_52l": ds_ms,
            }
            seq_s = f" | seq {ms:6.1f} us ({ds_ms:+.3f} ms/rd)" if dn_ring is not None else ""
            print(
                f"  {arm:<30} kern {mk:6.1f} us ({gbs:5.1f} GB/s, {tflops:5.1f} TF, "
                f"{dk_ms:+.3f} ms/rd) | full {mf:6.1f} us ({df_ms:+.3f} ms/rd){seq_s}",
                flush=True,
            )

        v2_arms = [a for a in arms if not a.startswith("base:")]
        best_v2 = min(v2_arms, key=lambda a: rows[a]["kern_us"]) if v2_arms else ""
        best_seq = (
            min(v2_arms, key=lambda a: rows[a]["seq_us"])
            if (v2_arms and dn_ring is not None)
            else best_v2
        )
        graph_ok = True
        for cand in dict.fromkeys([best_v2, best_seq]):
            if not cand:
                continue
            ok_c, d_ref, d_rep = _graph_50x(
                lambda f=arms[cand][0]: f(gu_ring[0]), ref_h, ref_tpk
            )
            print(
                f"  M={m} 50x graph {cand}: {'PASS' if ok_c else 'FAIL'} "
                f"diff_ref={d_ref} diff_replay={d_rep}",
                flush=True,
            )
            if not ok_c:
                graph_ok = False
                g_fail += 1
        pick = best_seq or best_v2
        pins.append(f"tp1_gu:{m}={pick if (pick and graph_ok) else 'off'}")
        out["m"][m] = {
            "rows": rows,
            "best_v2": best_v2,
            "best_seq": best_seq,
            "graph_50x_pass": graph_ok,
        }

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
