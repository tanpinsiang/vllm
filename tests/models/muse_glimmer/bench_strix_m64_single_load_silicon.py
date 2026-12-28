# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""5-minute Strix Halo (`gfx1151`) silicon benchmark + exact parity + 50x HIP graph gate.

Benchmarks ALL 5 target W4A8 projections (`gate+up+SwiGLU`, `down`, `QKV`, `O`, `lm_head`)
across `M in {64, 128}` (configurable via `--ms`, e.g. `48,64,96,128,512,1024`) comparing:
  - Exact `rc1-train6` Strix Halo shipped incumbents (`pinned_swiglu_quant`, `int4_rdna3.w4a8`)
  - Design 1 (`reg_paired` / `reg_paired_sw`): 0 inner barriers, 1x weight loads, 16w/SIMD
  - Design 2 (`alds_paired` / `alds_paired_sw`): 0 `planes` launch, A-LDS + 1x reg weights

Every candidate is verified on realistic heavy-tailed activations for literal
`diff_bytes == 0` against the shipped incumbent, timed inside a cold-rotated
(>= 256 MiB weight ring, > 8x Strix MALL/L2) batched HIP graph, and validated
with a 50x HIP graph replay + zero-late-JIT check.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from typing import Any

# Enable exact `rc1-train6` Strix Halo incumbent flags before importing vllm.envs
_RC1_STRIX_ENV = {
    "VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU": "1",
    "VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2": "1",
    "VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2": "1",
    "VLLM_ROCM_GLIMMER_GFX11_W4A8_V3": "1",
    "VLLM_ROCM_GLIMMER_STRIX_TILES": "1",
    "VLLM_ROCM_GLIMMER_INT4_PREFILL": "1",
    "VLLM_ROCM_GLIMMER_STRIX_PREFILL_LDS": "1",
    "VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD": "0",
}
for _k, _v in _RC1_STRIX_ENV.items():
    os.environ.setdefault(_k, _v)

import torch

from vllm.models.muse_glimmer.amd import int4_rdna3
from vllm.models.muse_glimmer.amd import (
    int4_strix_m64_single_load_flydsl as strix_sl,
)
from vllm.models.muse_glimmer.amd import (
    int4_strix_swiglu_v2_flydsl as strix_sw,
)

GROUP = 256

SHAPES: list[tuple[str, int, int, int, bool]] = [
    # (op, N, K, calls_per_round, is_swiglu)
    ("gu", 39936, 6656, 52, True),
    ("down", 6656, 19968, 52, False),
    ("qkv", 8704, 6656, 52, False),
    ("o", 6656, 4096, 52, False),
    ("head", 202048, 6656, 1, False),
]


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.detach().contiguous().reshape(-1).view(torch.uint8)
    bb = b.detach().contiguous().reshape(-1).view(torch.uint8)
    if ab.shape != bb.shape:
        return -1
    return int((ab != bb).sum().item())


def _make_realistic_activations(m: int, k: int, seed: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_f = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.7
    mask = torch.rand((m, k), generator=g) < 0.02
    x_f = x_f + mask.to(torch.float32) * torch.randn((m, k), generator=g) * 10.0
    row_scales = torch.exp(torch.linspace(-1.5, 1.8, m))
    x_bf = (x_f * row_scales.unsqueeze(1)).to(torch.bfloat16).to(device)
    qx, xs, sx = int4_rdna3.act_quant(x_bf)
    return qx.contiguous(), xs.contiguous(), sx.contiguous()


def _make_weight_ring(
    n: int, k: int, min_ring_mb: int, device: torch.device, seed: int
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Allocate `>= min_ring_mb` of independent packed weights to flush Strix MALL/L2."""
    w_bytes = n * (k // 2) + 2 * n * (k // GROUP) * 2
    n_slots = max(2, min(8, math.ceil((min_ring_mb * 1024 * 1024) / max(1, w_bytes))))
    # Cap ring for huge lm_head (672 MB/slot -> 2 slots = 1.34 GB!)
    if w_bytes > 256 * 1024 * 1024:
        n_slots = 2
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Build one realistic weight tensor on GPU quickly, then vary slots cheaply on GPU
    base_u8 = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    groups = k // GROUP
    base_ws = (torch.rand((n, groups), generator=g) * 0.08 + 0.005).to(torch.float16)
    base_off = (torch.randn((n, groups), generator=g) * 0.6 - 7.5).to(torch.float16)
    qw0, ws0, off0 = int4_rdna3.pack("w4a8", base_u8, base_ws, base_off)
    qw0 = qw0.to(device).contiguous()
    ws0 = ws0.to(device).contiguous()
    off0 = off0.to(device).contiguous()
    ring = [(qw0, ws0, off0)]
    for s in range(1, n_slots):
        # Independent GPU storage per slot so every launch misses L2/MALL!
        ring.append((qw0.clone(), ws0.clone(), off0.clone()))
    return ring


def _time_hip_graph(fn_slot, n_slots: int, reps_per_graph: int, warmup_iters: int, timed_iters: int) -> float:
    """Capture a cold-ring batched HIP graph and return median microseconds per call."""
    # Warmup outside graph (compiles kernels & initializes caches)
    for i in range(max(2, n_slots)):
        fn_slot(i % n_slots)
    torch.cuda.synchronize()

    # Capture graph executing `reps_per_graph` consecutive rotated-slot calls
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(reps_per_graph):
            fn_slot(i % n_slots)
    torch.cuda.synchronize()

    for _ in range(warmup_iters):
        g.replay()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(timed_iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(timed_iters)]
    for i in range(timed_iters):
        ev_s[i].record()
        g.replay()
        ev_e[i].record()
    torch.cuda.synchronize()
    for i in range(timed_iters):
        ms = ev_s[i].elapsed_time(ev_e[i])
        samples_us.append((ms * 1000.0) / reps_per_graph)
    samples_us.sort()
    return samples_us[len(samples_us) // 2]


def _candidate_names(op: str, m: int, is_swiglu: bool) -> list[str]:
    if is_swiglu:
        if m <= 48:
            return [
                "alds_sw_32x64_2x4_tm1_h0",
                "alds_sw_64x64_4x4_tm1_h0",
                "alds_sw_64x32_2x4_tn1_h0",
                "reg_sw_64x64_4x4_tm1_h0",
                "reg_sw_64x32_2x4_tn1_h0",
            ]
        if m <= 96:
            return [
                "alds_sw_64x64_4x4_tm1_h0",
                "alds_sw_64x64_4x4_tm1_h2",
                "alds_sw_64x64_4x4_tm1_c32",
                "alds_sw_64x64_4x4_tm1_c48",
                "alds_sw_64x64_2x4_tn2_h0",
                "alds_sw_64x64_2x4_tn2_c32",
                "alds_sw_64x64_2x4_tn2_c48",
                "alds_sw_64x32_2x4_tn1_h0",
                "alds_sw_64x32_2x4_tn1_c32",
                "reg_sw_64x64_4x4_tm1_h0",
                "reg_sw_64x64_4x4_tm1_c32",
                "reg_sw_64x64_2x4_tn2_h0",
                "reg_sw_64x64_2x4_tn2_c32",
                "reg_sw_64x64_2x4_tn2_c48",
                "reg_sw_64x32_2x4_tn1_h0",
            ]
        return [
            "alds_sw_128x64_4x4_tm2_h0",
            "alds_sw_128x32_4x4_tm2_tn1_h0",
            "alds_sw_128x32_2x4_tm4_h0",
            "alds_sw_128x32_2x4_tm4_h2",
            "alds_sw_64x64_4x4_tm1_h0",
            "alds_sw_64x64_2x4_tn2_h0",
            "reg_sw_128x32_2x4_tm4_h0",
            "reg_sw_128x32_2x4_tm4_c32",
            "reg_sw_64x64_4x4_tm1_h0",
            "reg_sw_64x64_2x4_tn2_h0",
        ]
    # W4A8 GEMM ops (`down`, `qkv`, `o`, `head`)
    if m <= 48:
        return [
            "alds_32x128_2x4_tm1_h0",
            "alds_64x64_4x2_tm1_h0",
            "alds_64x128_4x4_tm1_h0",
            "reg_64x64_4x2_tm1_h0",
            "reg_64x64_2x4_tn1_h0",
        ]
    if m <= 96:
        cands = [
            "alds_64x128_4x4_tm1_h0",
            "alds_64x128_4x4_tm1_h2",
            "alds_64x128_4x4_tm1_c32",
            "alds_64x64_4x2_tm1_h0",
            "alds_64x64_4x2_tm1_h2",
            "alds_64x64_4x2_tm1_c32",
            "alds_64x128_2x4_tn2_h0",
            "alds_64x128_2x4_tn2_c32",
            "alds_64x64_2x4_tn1_h0",
            "alds_64x64_2x4_tn1_c32",
            "reg_64x128_4x4_tm1_h0",
            "reg_64x64_4x2_tm1_h0",
            "reg_64x128_2x4_tn2_h0",
            "reg_64x64_2x4_tn1_h0",
            "reg_64x64_2x2_tn2_h0",
        ]
        if op in ("qkv", "o", "down"):
            cands.append("alds_64x64_2x2_tn2_h0")
            cands.append("reg_64x32_2x2_tn1_h0")
        return cands
    return [
        "alds_128x128_4x4_tm2_h0",
        "alds_128x64_4x4_tm2_tn1_h0",
        "alds_128x64_2x4_tm4_h0",
        "alds_128x64_2x4_tm4_h2",
        "alds_64x128_4x4_tm1_h0",
        "alds_64x128_2x4_tn2_h0",
        "reg_128x64_2x4_tm4_h0",
        "reg_128x64_2x4_tm4_c32",
        "reg_64x128_4x4_tm1_h0",
        "reg_64x128_2x4_tn2_h0",
    ]


def _run_incumbent(op: str, m: int, qx, xs, sx, qw, ws, off, is_swiglu: bool):
    if is_swiglu:
        if strix_sw.pinned_swiglu_enabled(m):
            return strix_sw.pinned_swiglu_quant(qx, xs, sx, qw, ws, off)
        return int4_rdna3.w4a8_swiglu_quant(qx, xs, sx, qw, ws, off)
    return int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="64,128", help="Comma-separated M list (e.g. 48,64,96,128,512)")
    ap.add_argument("--ops", default="gu,down,qkv,o,head", help="Comma-separated op filter")
    ap.add_argument("--ring-mb", type=int, default=256, help="Min cold weight ring MiB")
    ap.add_argument("--json-out", default="/tmp/bench_strix_m64_single_load.json")
    ap.add_argument("--graph-replays", type=int, default=50)
    args = ap.parse_args()

    ms = [int(x.strip()) for x in args.ms.split(",") if x.strip()]
    want_ops = {x.strip().lower() for x in args.ops.split(",") if x.strip()}
    device = torch.device("cuda")
    t0_all = time.perf_counter()

    print(f"Device: {torch.cuda.get_device_name(device)} | Ms={ms} | ops={sorted(want_ops)}")
    results: dict[str, Any] = {"device": torch.cuda.get_device_name(device), "ms": ms, "entries": []}
    spec_winners: dict[str, str] = {}

    for m in ms:
        inc_round_ms = 0.0
        best_round_ms = 0.0
        print(f"\n==================== M = {m} ====================", flush=True)
        for op, n, k, calls_rd, is_swiglu in SHAPES:
            if op not in want_ops:
                continue
            qx, xs, sx = _make_realistic_activations(m, k, 1000 + m + n, device)
            ring = _make_weight_ring(n, k, args.ring_mb, device, 2000 + n + k)
            n_slots = len(ring)
            w_bytes = n * (k // 2) + 2 * n * (k // GROUP) * 2
            flops = 2.0 * m * n * k
            reps = max(n_slots, 4 if op == "head" else 12)
            timed_iters = 5 if op == "head" else 9

            # 1. Exact `rc1-train6` incumbent baseline
            ref = _run_incumbent(op, m, qx, xs, sx, *ring[0], is_swiglu)
            torch.cuda.synchronize()
            inc_us = _time_hip_graph(
                lambda s: _run_incumbent(op, m, qx, xs, sx, *ring[s], is_swiglu),
                n_slots,
                reps,
                warmup_iters=2,
                timed_iters=timed_iters,
            )
            inc_gbps = (w_bytes / 1e9) / (inc_us / 1e6)
            inc_tops = (flops / 1e12) / (inc_us / 1e6)
            inc_ms_rd = inc_us * calls_rd / 1000.0
            inc_round_ms += inc_ms_rd
            print(
                f"\n[{op:4s} M={m:4d} N={n:6d} K={k:5d} x{calls_rd:2d} ring={n_slots}] "
                f"INCUMBENT: {inc_us:8.2f} us | {inc_gbps:6.1f} GB/s | {inc_tops:5.1f} TOPS | {inc_ms_rd:6.3f} ms/rd",
                flush=True,
            )

            # 2. Sweep Design 1 + Design 2 candidates with strict `diff_bytes == 0`!
            best_name = "incumbent"
            best_us = inc_us
            cand_rows = []
            for cname in _candidate_names(op, m, is_swiglu):
                if is_swiglu:
                    cfg = strix_sl.SWIGLU_CONFIGS[cname]
                    got = strix_sl.strix_m64_swiglu_quant(qx, xs, sx, *ring[0], config=cfg)
                    db = sum(_diff_bytes(a, b) for a, b in zip(got, ref))
                    fn = lambda s, _cfg=cfg: strix_sl.strix_m64_swiglu_quant(
                        qx, xs, sx, *ring[s], config=_cfg
                    )
                else:
                    cfg = strix_sl.GEMM_CONFIGS[cname]
                    got = strix_sl.strix_m64_w4a8(qx, xs, sx, *ring[0], config=cfg)
                    db = _diff_bytes(got, ref)
                    fn = lambda s, _cfg=cfg: strix_sl.strix_m64_w4a8(
                        qx, xs, sx, *ring[s], config=_cfg
                    )
                torch.cuda.synchronize()
                if db != 0:
                    print(f"  [FAIL EXACT!] {cname:30s} diff_bytes={db}", flush=True)
                    cand_rows.append({"name": cname, "diff_bytes": db, "us": None})
                    continue
                us = _time_hip_graph(fn, n_slots, reps, warmup_iters=2, timed_iters=timed_iters)
                gbps = (w_bytes / 1e9) / (us / 1e6)
                tops = (flops / 1e12) / (us / 1e6)
                ms_rd = us * calls_rd / 1000.0
                spd = inc_us / us
                mark = " <-- BEST" if us < best_us else ""
                if us < best_us:
                    best_us = us
                    best_name = cname
                print(
                    f"  {cname:30s} | {us:8.2f} us ({spd:5.3f}x) | {gbps:6.1f} GB/s | {tops:5.1f} TOPS | "
                    f"{ms_rd:6.3f} ms/rd (delta {ms_rd - inc_ms_rd:+6.3f}) | diff=0{mark}",
                    flush=True,
                )
                cand_rows.append({"name": cname, "diff_bytes": 0, "us": round(us, 3), "gbps": round(gbps, 2), "tops": round(tops, 2)})

            # 3. 50x HIP graph replay + zero-late-JIT verification on winner!
            replay_ok = True
            replay_diff = 0
            new_compiles = 0
            if best_name != "incumbent":
                spec_winners[f"{op}:{m}"] = best_name
                c0 = strix_sl.get_compile_count()
                if is_swiglu:
                    wcfg = strix_sl.SWIGLU_CONFIGS[best_name]
                    g_rep = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_rep):
                        rep_out = strix_sl.strix_m64_swiglu_quant(qx, xs, sx, *ring[0], config=wcfg)
                    for _ in range(args.graph_replays):
                        g_rep.replay()
                    torch.cuda.synchronize()
                    replay_diff = sum(_diff_bytes(a, b) for a, b in zip(rep_out, ref))
                else:
                    wcfg = strix_sl.GEMM_CONFIGS[best_name]
                    g_rep = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_rep):
                        rep_out = strix_sl.strix_m64_w4a8(qx, xs, sx, *ring[0], config=wcfg)
                    for _ in range(args.graph_replays):
                        g_rep.replay()
                    torch.cuda.synchronize()
                    replay_diff = _diff_bytes(rep_out, ref)
                new_compiles = strix_sl.get_compile_count() - c0
                replay_ok = (replay_diff == 0 and new_compiles == 0)
                print(
                    f"  => {args.graph_replays}x HIP graph replay ({best_name}): "
                    f"{'PASS' if replay_ok else 'FAIL'} (diff_bytes={replay_diff}, new_compiles={new_compiles})",
                    flush=True,
                )
            else:
                spec_winners[f"{op}:{m}"] = "off"

            best_round_ms += best_us * calls_rd / 1000.0
            results["entries"].append(
                {
                    "m": m,
                    "op": op,
                    "n": n,
                    "k": k,
                    "calls_per_round": calls_rd,
                    "incumbent_us": round(inc_us, 3),
                    "best_name": best_name,
                    "best_us": round(best_us, 3),
                    "speedup": round(inc_us / best_us, 4),
                    "delta_ms_per_round": round((best_us - inc_us) * calls_rd / 1000.0, 3),
                    "replay_ok": replay_ok,
                    "replay_diff_bytes": replay_diff,
                    "replay_new_compiles": new_compiles,
                    "candidates": cand_rows,
                }
            )
            del ring, qx, xs, sx, ref
            gc.collect()
            torch.cuda.empty_cache()

        delta_rd = best_round_ms - inc_round_ms
        print(
            f"\n>>> M={m} TARGET GEMM ROLLUP: incumbent={inc_round_ms:.3f} ms/rd -> "
            f"best={best_round_ms:.3f} ms/rd (DELTA = {delta_rd:+.3f} ms/rd, "
            f"{(inc_round_ms / best_round_ms if best_round_ms > 0 else 1.0):.3f}x) <<<",
            flush=True,
        )

    spec_str = ",".join(f"{k}={v}" for k, v in spec_winners.items())
    results["recommended_spec"] = spec_str
    results["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nRECOMMENDED_SPEC={spec_str}")
    print(f"Saved JSON to {args.json_out} (elapsed {results['elapsed_s']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
