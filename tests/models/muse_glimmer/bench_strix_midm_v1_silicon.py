# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""30-second hot-clock Strix Halo (`gfx1151`) silicon sweep for
`STRIX_MIDM_V1` across `M in {32, 48, 64, 96, 128, 160, 192, 256}` and all 5
target W4A8 projections (`gu`, `down`, `qkv`, `o`, `head`).

CRITICAL: Applies the EXACT live `VLLM_ROCM_GLIMMER_PRESET=strix` BEFORE
importing vLLM modules so the incumbent runs the real serving path (with
`STRIX_MIDM_V1=0`), runs a 3-second thermal pre-soak, uses rotating cold-MALL
weight rings, checks literal `diff_bytes == 0`, `LATE_JIT == 0`, and 50x HIP
graph replay on every winner, and prints `RECOMMENDED_SPEC=...`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# 1. Apply exact live `strix` preset BEFORE importing vLLM modules!
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import importlib.util  # noqa: E402

_presets_spec = importlib.util.spec_from_file_location(
    "_glimmer_presets_boot",
    str(_REPO / "vllm" / "models" / "muse_glimmer" / "amd" / "presets.py"),
)
_presets_mod = importlib.util.module_from_spec(_presets_spec)
_presets_spec.loader.exec_module(_presets_mod)
_presets_mod.apply_glimmer_preset("strix")
os.environ["VLLM_ROCM_GLIMMER_STRIX_MIDM_V1"] = "0"
os.environ["VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD"] = "0"

import torch  # noqa: E402

from vllm.models.muse_glimmer.amd import int4_rdna3 as rdna3  # noqa: E402
from vllm.models.muse_glimmer.amd import int4_strix_midm_flydsl as sm  # noqa: E402
from vllm.models.muse_glimmer.amd import int4_strix_swiglu_v2_flydsl as sw2  # noqa: E402

GROUP = 256
OPS = [
    # (op, N, K, calls_per_round, ring_slots)
    ("gu", 39936, 6656, 52, 2),
    ("down", 6656, 19968, 52, 4),
    ("qkv", 8704, 6656, 52, 8),
    ("o", 6656, 4096, 52, 8),
    ("head", 202048, 6656, 1, 1),
]


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().reshape(-1).view(torch.uint8)
    bb = b.cpu().contiguous().reshape(-1).view(torch.uint8)
    return int((ab != bb).sum().item())


def _make_inputs(m: int, n: int, k: int, ring: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x_f = torch.randn((m, k), generator=g, device="cuda", dtype=torch.float32) * 0.65
    out_m = torch.rand((m, k), generator=g, device="cuda") < 0.02
    x_f = x_f + out_m.to(torch.float32) * torch.randn((m, k), generator=g, device="cuda") * 10.0
    x_f = x_f * torch.exp(torch.linspace(-1.4, 1.6, m, device="cuda")).unsqueeze(1)
    x_bf = x_f.to(torch.bfloat16)
    qx, xs, sx = rdna3.act_quant(x_bf)

    weights = []
    groups = k // GROUP
    for r in range(ring):
        codes = torch.randint(0, 16, (n, k), generator=g, device="cuda", dtype=torch.uint8)
        w_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
        ws = (torch.rand((n, groups), generator=g, device="cuda") * 0.08 + 0.005).to(torch.float16)
        off = (torch.randn((n, groups), generator=g, device="cuda") * 0.6 - 7.5).to(torch.float16)
        weights.append(rdna3.pack("w4a8", w_u8, ws, off))
    return qx, xs, sx, weights


def _bench_fn(fn, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def _hip_graph_check(run_once, ref_out, replays: int = 50) -> tuple[bool, int]:
    run_once()
    torch.cuda.synchronize()
    c0 = sm.get_compile_count()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run_once()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    c_delta = sm.get_compile_count() - c0
    if isinstance(ref_out, tuple):
        db = sum(_diff_bytes(a, b) for a, b in zip(out, ref_out))
    else:
        db = _diff_bytes(out, ref_out)
    return db == 0 and c_delta == 0, db


def _run_incumbent(op: str, m: int, qx, xs, sx, w):
    qw, ws, off = w
    if op == "gu":
        if sw2.pinned_swiglu_enabled(m):
            return sw2.pinned_swiglu_quant(qx, xs, sx, qw, ws, off)
        return rdna3.w4a8_swiglu_quant(qx, xs, sx, qw, ws, off)
    return rdna3.w4a8(qx, xs, sx, qw, ws, off)


def _cand_list(op: str, m: int):
    if op == "gu":
        cands = []
        for name, cfg in sm.SWIGLU_CONFIGS.items():
            # Keep sweep crisp (~30s): test configs whose BM fits m cleanly (<=25% pad)
            pad = ((m + cfg.bm - 1) // cfg.bm) * cfg.bm - m
            if pad <= max(16, m // 4):
                cands.append((name, cfg))
        return cands
    cands = []
    for name, cfg in sm.GEMM_CONFIGS.items():
        pad = ((m + cfg.bm - 1) // cfg.bm) * cfg.bm - m
        if pad <= max(16, m // 4):
            if op == "head" and cfg.bn < 64:
                continue
            cands.append((name, cfg))
    return cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--m",
        nargs="+",
        type=int,
        default=[32, 48, 64, 96, 128, 160, 192, 256],
    )
    ap.add_argument("--ops", nargs="+", default=["gu", "down", "qkv", "o", "head"])
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--soak-sec", type=float, default=3.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    print(f"Device: {torch.cuda.get_device_name(0)} | M={args.m} | ops={args.ops}", flush=True)

    # 3-second thermal pre-soak so clocks settle to sustained TDP!
    if args.soak_sec > 0:
        sqx, sxs, ssx, sws = _make_inputs(128, 39936, 6656, 1, 777)
        t_end = time.monotonic() + args.soak_sec
        while time.monotonic() < t_end:
            _run_incumbent("gu", 128, sqx, sxs, ssx, sws[0])
        torch.cuda.synchronize()
        del sqx, sxs, ssx, sws
        torch.cuda.empty_cache()

    rec_items = []
    summary_rows: dict[int, list[tuple[str, float, float, str]]] = {m: [] for m in args.m}
    total_cands = 0
    graph_pass = 0
    graph_total = 0
    bad_db = 0
    late_jit = 0

    for op, n, k, calls, ring in OPS:
        if op not in args.ops:
            continue
        # Allocate weight ring ONCE per op and reuse across all M!
        _, _, _, weights = _make_inputs(16, n, k, ring, 1000 + n)
        for m in args.m:
            qx, xs, sx, _ = _make_inputs(m, 32, k, 0, 2000 + m * 31 + n)
            # Re-quantize fresh activations of exact shape (m, k)
            g = torch.Generator(device="cuda").manual_seed(2000 + m * 31 + n)
            x_f = torch.randn((m, k), generator=g, device="cuda", dtype=torch.float32) * 0.65
            x_f = x_f * torch.exp(torch.linspace(-1.4, 1.6, m, device="cuda")).unsqueeze(1)
            qx, xs, sx = rdna3.act_quant(x_f.to(torch.bfloat16))

            idx_box = [0]

            def inc_step():
                w = weights[idx_box[0] % ring]
                idx_box[0] += 1
                return _run_incumbent(op, m, qx, xs, sx, w)

            ref_out = _run_incumbent(op, m, qx, xs, sx, weights[0])
            torch.cuda.synchronize()
            inc_us = _bench_fn(inc_step, warmup=3, iters=args.iters)
            flops = 2.0 * m * n * k
            wt_bytes = n * k * 0.5 + n * (k // GROUP) * 4
            inc_tops = flops / (inc_us * 1e6)
            inc_gbps = wt_bytes / (inc_us * 1e3)

            print(f"\n{'='*100}", flush=True)
            print(
                f"STRIX MID-M `{op}` ({n}x{k} x{calls}) M={m} vs LIVE `strix` preset",
                flush=True,
            )
            print(f"{'='*100}", flush=True)
            print(
                f"INCUMBENT (live strix)            : {inc_us:8.1f} us | {inc_tops:5.1f} TOPS | {inc_gbps:5.1f} GB/s | {inc_us*calls/1000:6.2f} ms/rd",
                flush=True,
            )

            best_name = "off"
            best_us = inc_us
            best_cfg = None
            for cname, cfg in _cand_list(op, m):
                total_cands += 1
                if op == "gu":
                    got = sm.strix_midm_swiglu_quant(
                        qx, xs, sx, *weights[0], config=cfg
                    )
                    torch.cuda.synchronize()
                    db = sum(_diff_bytes(a, b) for a, b in zip(got, ref_out))
                    c_before = sm.get_compile_count()
                    c_box = [0]

                    def cand_step(_cfg=cfg, _cb=c_box):
                        w = weights[_cb[0] % ring]
                        _cb[0] += 1
                        return sm.strix_midm_swiglu_quant(qx, xs, sx, *w, config=_cfg)
                else:
                    got = sm.strix_midm_w4a8(qx, xs, sx, *weights[0], config=cfg)
                    torch.cuda.synchronize()
                    db = _diff_bytes(got, ref_out)
                    c_before = sm.get_compile_count()
                    c_box = [0]

                    def cand_step(_cfg=cfg, _cb=c_box):
                        w = weights[_cb[0] % ring]
                        _cb[0] += 1
                        return sm.strix_midm_w4a8(qx, xs, sx, *w, config=_cfg)

                us = _bench_fn(cand_step, warmup=2, iters=args.iters)
                jit = sm.get_compile_count() - c_before
                if db != 0:
                    bad_db += 1
                if jit != 0:
                    late_jit += jit
                tops = flops / (us * 1e6)
                gbps = wt_bytes / (us * 1e3)
                d_ms = (us - inc_us) * calls / 1000.0
                spd = inc_us / us
                mark = ""
                if db == 0 and us < best_us:
                    best_us = us
                    best_name = cname
                    best_cfg = cfg
                    mark = " <-- BEST"
                print(
                    f"  {cname:30s}  : {us:8.1f} us | {tops:5.1f} TOPS | {gbps:5.1f} GB/s | {us*calls/1000:6.2f} ms/rd ({d_ms:+6.2f} ms, {spd:5.2f}x) db={db} jit={jit}{mark}",
                    flush=True,
                )

            if best_cfg is not None:
                graph_total += 1
                if op == "gu":
                    g_ok, g_db = _hip_graph_check(
                        lambda _c=best_cfg: sm.strix_midm_swiglu_quant(
                            qx, xs, sx, *weights[0], config=_c
                        ),
                        ref_out,
                    )
                else:
                    g_ok, g_db = _hip_graph_check(
                        lambda _c=best_cfg: sm.strix_midm_w4a8(
                            qx, xs, sx, *weights[0], config=_c
                        ),
                        ref_out,
                    )
                if g_ok:
                    graph_pass += 1
                print(
                    f"  => 50x HIP graph ({best_name}): {'PASS' if g_ok else 'FAIL'} (diff_bytes={g_db})",
                    flush=True,
                )

            rec_items.append(f"{op}:{m}={best_name}")
            summary_rows[m].append((op, inc_us * calls / 1000.0, best_us * calls / 1000.0, best_name))
        del weights
        torch.cuda.empty_cache()

    print(f"\n{'='*100}", flush=True)
    print("SUMMARY — PER-ROUND TARGET GEMM SAVINGS vs LIVE `strix` PRESET (52L + 1x head)", flush=True)
    print(f"{'='*100}", flush=True)
    for m in args.m:
        rows = summary_rows[m]
        inc_tot = sum(r[1] for r in rows)
        best_tot = sum(r[2] for r in rows)
        detail = ", ".join(f"{r[0]}={r[3]}({r[2]-r[1]:+.2f}ms)" for r in rows)
        print(
            f"M={m:3d}: {inc_tot:6.2f} -> {best_tot:6.2f} ms/rd ({best_tot-inc_tot:+6.2f} ms, {inc_tot/max(best_tot,1e-9):5.3f}x) | {detail}",
            flush=True,
        )

    print(f"\nRECOMMENDED_SPEC={','.join(rec_items)}", flush=True)
    print(f"ELAPSED_SEC={time.monotonic() - t0:.1f}", flush=True)
    print(
        f"[Log audit] candidates={total_cands} graph_replay={graph_pass}/{graph_total} bad_db={bad_db} LATE_JIT={late_jit}",
        flush=True,
    )
    return 0 if (bad_db == 0 and late_jit == 0 and graph_pass == graph_total) else 1


if __name__ == "__main__":
    sys.exit(main())
