#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""5-Minute Silicon Verification & Cold-Ring Benchmark for RX 7900 XTX (`gfx1100`).

Tests `int4_xtx_m16_v4_flydsl` (both structural designs per op) against the
shipped `rc1-train6` incumbents (`int4_xtx_v2_flydsl` / `int4_gfx11_v3_flydsl`)
across ALL `1x XTX (TP1)` AND `2x XTX (TP2)` `M=16` (plus `M=1, 8`) shapes:
  - `O`: `TP1 (6656, 4096)` & `TP2 (6656, 2048)`
  - `QKVG`: `TP1 (8704, 6656)` & `TP2 (4352, 6656)`
  - `gate_up + fused SwiGLU + peaks + INT8 quant`:
    `TP1 (39936, 6656)` (`parallel=False`) & `TP2 (19968, 6656)` (`parallel=True`)
  - Bonus `down`: `TP1 (6656, 19968)` & `TP2 (6656, 9984)`

Methodology:
  1. Realistic heavy-tailed activations (Gaussian + 5% 10x outliers + row scales).
  2. Strict `diff_bytes == 0` exact parity vs shipped `rc1-train6` incumbents
     (including full fused SwiGLU+peaks+`peak_act_quant` epilogue AND TP2
     `parallel=True` shared row-peak path!), plus `M=1 == M=16` cross-M invariance.
  3. 50-replay HIP Graph capture/replay verification + `0` late JIT check.
  4. Cold-rotated weight ring (`>= 256 MiB > 96 MiB` MALL) timed INSIDE a
     batched HIP graph (`reps` consecutive cold-ring launches per graph replay ->
     TRUE GPU kernel `us` and true `GB/s` without ~40 us per-call host sync noise!),
     printing per-op `us`, `GB/s`, `delta_us`, and `ms/52L` round savings!
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

from vllm.models.muse_glimmer.amd import (
    int4_gfx11_v3_flydsl as gfx11_v3,
    int4_rdna3 as k3,
    int4_xtx_m16_v4_flydsl as m16v4,
    int4_xtx_v2_flydsl as xtx_v2,
)

GROUP = 256


def make_heavy_tailed_acts(m: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.6
    mask = torch.rand((m, k), generator=g) < 0.05
    outliers = torch.randn((m, k), generator=g, dtype=torch.float32) * 6.5
    x = torch.where(mask, outliers, x)
    x = x * torch.linspace(0.35, 2.4, m, dtype=torch.float32).unsqueeze(1)
    return x.to(torch.bfloat16)


def make_weights(n: int, k: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    groups = k // GROUP
    qw = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    ws = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.04 + 0.01).to(
        torch.float16
    )
    off = (torch.randn((n, groups), generator=g, dtype=torch.float32) * 3.5 - 7.5).to(
        torch.float16
    )
    return qw, ws, off


def diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.cpu().contiguous().view(torch.uint8) != b.cpu().contiguous().view(torch.uint8))
        .sum()
        .item()
    )


def build_cold_ring(n: int, k: int, min_bytes: int = 256 * 1024 * 1024):
    """Allocate a cold-rotated packed weight ring exceeding 96 MiB MALL."""
    w_bytes = n * (k // 2) + 2 * n * (k // GROUP) * 2
    slots = max(4, (min_bytes + w_bytes - 1) // w_bytes)
    ring = []
    for s in range(slots):
        qw_r, ws_r, off_r = make_weights(n, k, seed=100 * s + n + k)
        qw_p, ws_p, off_p = k3.pack("w4a8", qw_r, ws_r, off_r)
        ring.append((qw_p.cuda(), ws_p.cuda(), off_p.cuda()))
    return ring, w_bytes


def time_graph_cold_ring(fn, slots: int, *, warmup_graphs: int = 4, timed_graphs: int = 12) -> float:
    """Measure TRUE GPU us/call by replaying a full cold-ring sweep inside a HIP graph."""
    # Ensure every slot kernel is warmed up before capture
    for s in range(slots):
        fn(s)
    torch.accelerator.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for s in range(slots):
            fn(s)
    torch.accelerator.synchronize()

    for _ in range(warmup_graphs):
        g.replay()
    torch.accelerator.synchronize()

    us_per_call = []
    for _ in range(timed_graphs):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g.replay()
        ev1.record()
        torch.accelerator.synchronize()
        us_per_call.append(ev0.elapsed_time(ev1) * 1000.0 / slots)
    return statistics.median(us_per_call)


def run_incumbent_gemm(m: int, n: int, k: int, qx, xs, sx, qw, ws, off):
    """Exact rc1-train6 incumbent dispatch for gfx1100 W4A8."""
    v3_cfg = gfx11_v3.pick_gfx1100_v3("w4a8", m, n, k)
    if v3_cfg is not None:
        return gfx11_v3.gfx11_v3_w4a8(qx, xs, sx, qw, ws, off, config=v3_cfg), "v3"
    v2_cfg = xtx_v2.pick_xtx_w4a8_v2(m, n, k)
    if v2_cfg is not None:
        return xtx_v2.xtx_w4a8_v2(qx, xs, sx, qw, ws, off, config=v2_cfg), f"v2/{v2_cfg.family}"
    if m == 16:
        from vllm.models.muse_glimmer.amd import int4_xtx_pipelined_flydsl as xtx_k2

        return xtx_k2.xtx_pipelined_w4a8(qx, xs, sx, qw, ws, off), "xtx_pipelined"
    return k3.w4a8(qx, xs, sx, qw, ws, off), "rdna3_default"


def run_incumbent_swiglu(m: int, n: int, k: int, qx, xs, sx, qw, ws, off, *, parallel: bool):
    """Exact rc1-train6 incumbent dispatch for gfx1100 fused SwiGLU+quant."""
    fake_gather = (lambda lp: torch.cat([lp, lp * 1.1], dim=-1)) if parallel else None
    v3_cfg = gfx11_v3.pick_gfx1100_v3("swiglu", m, n, k)
    if v3_cfg is not None:
        return (
            gfx11_v3.gfx11_v3_w4a8_swiglu_quant(
                qx, xs, sx, qw, ws, off,
                config=v3_cfg, single_round=False, parallel=parallel, peak_gather=fake_gather,
            ),
            "v3_npanel",
        )
    v2_cfg = xtx_v2.pick_xtx_swiglu_v2(m, n, k)
    if v2_cfg is not None:
        return (
            xtx_v2.xtx_v2_w4a8_swiglu_quant(
                qx, xs, sx, qw, ws, off,
                config=v2_cfg, single_round=False, parallel=parallel, peak_gather=fake_gather,
            ),
            f"v2/{v2_cfg.family}",
        )
    from vllm.models.muse_glimmer.amd import int4_xtx_pipelined_flydsl as xtx_k2

    return (
        xtx_k2.xtx_w4a8_swiglu_quant(
            qx, xs, sx, qw, ws, off,
            single_round=False, parallel=parallel, peak_gather=fake_gather,
        ),
        "xtx_pipelined_sw",
    )


def verify_hip_graph_50(tag: str, fn_capture, expected_tensors):
    """Capture fn_capture into a HIP graph, replay 50x, assert diff_bytes==0 & 0 late JIT."""
    c0 = m16v4.get_compile_count()
    out_buf = fn_capture()
    torch.accelerator.synchronize()
    c1 = m16v4.get_compile_count()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = fn_capture()
    torch.accelerator.synchronize()

    for _ in range(50):
        g.replay()
    torch.accelerator.synchronize()
    late_compiles = m16v4.get_compile_count() - c1

    outs = out_g if isinstance(out_g, tuple) else (out_g,)
    exps = expected_tensors if isinstance(expected_tensors, tuple) else (expected_tensors,)
    db = sum(diff_bytes(a, b) for a, b in zip(outs, exps))
    ok = (db == 0) and (late_compiles == 0)
    print(
        f"VALUE sil_{tag}_hipgraph50 {'PASS' if ok else 'FAIL'} "
        f"diff_bytes={db} late_compiles={late_compiles} (warmup_compiles={c1 - c0})",
        flush=True,
    )
    assert ok, f"HIP graph 50x replay failed for {tag}: db={db}, late={late_compiles}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ms", default="16", help="Comma-separated M values (default: 16; e.g. 1,8,16)")
    p.add_argument("--tp", default="1,2", help="Comma-separated TP modes (1, 2, or 1,2)")
    p.add_argument("--include-down", action="store_true", default=True)
    p.add_argument("--json-out", default="", help="Optional JSON summary path")
    args = p.parse_args()

    ms = [int(x) for x in args.ms.split(",") if x.strip()]
    tps = [int(x) for x in args.tp.split(",") if x.strip()]
    print(f"=== RX 7900 XTX (`gfx1100`) M<=16 v4 Silicon Verify & Cold-Ring Bench ===", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | M={ms} | TP={tps}", flush=True)
    t_start = time.monotonic()

    results = {"device": torch.cuda.get_device_name(0), "runs": []}

    # Candidate sweeps covering BOTH structural designs per op!
    gemm_sweeps = {
        "o_tp1": [
            "o_burst_sp4_bn32_h2",
            "o_burst_sp4_bn32_h0",
            "o_burst_sp4_bn16_h2",
            "roll4k_sp4_bn32_h2",
            "roll2k_sp4_bn32_h2",
            "ldsx_bn32_sp2_r1_h0",
        ],
        "o_tp2": [
            "roll4k_sp4_bn32_h2",
            "roll4k_sp4_bn16_h2",
            "o_burst_sp4_bn32_h2",
            "o_burst_sp4_bn16_h2",
            "roll2k_sp4_bn16_h2",
            "ldsx_bn32_sp2_r1_h0",
        ],
        "qkvg_tp1": [
            "roll4k_sp4_bn32_h0",
            "roll4k_sp4_bn32_h2",
            "roll2k_sp4_bn32_h0",
            "roll4k_sp4_bn16_h0",
            "roll4k_sp2_bn32_h0",
            "ldsx_bn32_sp1_r1_h0",
            "ldsx_bn64_sp1_r1_h0",
            "ldsx_bn64_sp1_r2_h0",
            "ldsx_bn32_sp2_r1_h0",
            "ldsx_bn32_sp2_r2_h0",
        ],
        "qkvg_tp2": [
            "roll4k_sp4_bn16_h0",
            "roll4k_sp4_bn16_h2",
            "roll2k_sp4_bn16_h0",
            "roll4k_sp4_bn32_h0",
            "roll4k_sp2_bn16_h0",
            "ldsx_bn16_sp2_r1_h0",
            "ldsx_bn32_sp2_r1_h0",
            "ldsx_bn32_sp1_r1_h0",
        ],
        "down_tp1": [
            "roll4k_sp4_bn16_h0",
            "roll4k_sp4_bn16_h2",
            "roll4k_sp4_bn32_h0",
            "roll2k_sp4_bn16_h0",
            "ldsx_bn32_sp2_r1_h0",
        ],
        "down_tp2": [
            "roll4k_sp4_bn16_h0",
            "roll4k_sp4_bn16_h2",
            "roll4k_sp4_bn32_h0",
            "roll2k_sp4_bn16_h0",
            "ldsx_bn32_sp2_r1_h0",
        ],
    }

    swiglu_sweeps = [
        # Design 2: ZERO-inner-barrier split-wave Gate/Up (2 barriers total!)
        "gu_reg_bn32_r2_h2",
        "gu_reg_bn32_r2_h0",
        "gu_reg_bn32_r1_h2",
        "gu_reg_bn64_r2_h2",
        "gu_reg_bn64_r2_h0",
        "gu_reg_bn64_r1_h2",
        # Design 1: Split-wave Gate/Up + double-buffered 8 KiB qx-LDS
        "gu_ldsx_bn64_r2_h2",
        "gu_ldsx_bn64_r2_h0",
        "gu_ldsx_bn64_r1_h2",
        "gu_ldsx_bn32_r1_h2",
        "gu_ldsx_bn32_r1_h0",
        "gu_ldsx_bn32_r2_h2",
    ]

    for tp in tps:
        shapes = [
            (f"o_tp{tp}", "gemm", 6656, 4096 if tp == 1 else 2048, 52),
            (f"qkvg_tp{tp}", "gemm", 8704 if tp == 1 else 4352, 6656, 52),
            (f"gu_tp{tp}", "swiglu", 39936 if tp == 1 else 19968, 6656, 52),
        ]
        if args.include_down:
            shapes.append((f"down_tp{tp}", "gemm", 6656, 19968 if tp == 1 else 9984, 52))

        for m in ms:
            print(f"\n==================== TP{tp} | M = {m} ====================", flush=True)
            tot_inc_ms = 0.0
            tot_best_ms = 0.0
            tot_core_inc_ms = 0.0
            tot_core_best_ms = 0.0

            for sname, kind, n, k, layers in shapes:
                ring, w_bytes = build_cold_ring(n, k)
                slots = len(ring)
                x = make_heavy_tailed_acts(m, k, seed=500 + tp * 100 + m + n).cuda()
                qx, xs, sx = k3.act_quant(x)

                if kind == "gemm":
                    y_inc, inc_tag = run_incumbent_gemm(m, n, k, qx, xs, sx, *ring[0])
                    torch.accelerator.synchronize()
                    base_us = time_graph_cold_ring(
                        lambda s: run_incumbent_gemm(m, n, k, qx, xs, sx, *ring[s])[0],
                        slots,
                    )
                    base_gbs = (w_bytes / 1e9) / (base_us / 1e6)
                    print(
                        f"\n  [{sname}] ({n}x{k}) {w_bytes / 1e6:.2f} MB (ring={slots} slots) | "
                        f"incumbent({inc_tag}): {base_us:6.2f} us ({base_gbs:5.1f} GB/s, "
                        f"{base_us * layers / 1000:.3f} ms/{layers}L)",
                        flush=True,
                    )
                    best_name, best_us = inc_tag, base_us
                    cand_rows = {}
                    for cname in gemm_sweeps[sname]:
                        cfg = m16v4.GEMM_CONFIGS[cname]
                        y_c = m16v4.xtx_m16_v4_w4a8(qx, xs, sx, *ring[0], config=cfg)
                        torch.accelerator.synchronize()
                        db = diff_bytes(y_c, y_inc)
                        assert db == 0, f"{sname} {cname} diff_bytes={db} != 0!"
                        c_us = time_graph_cold_ring(
                            lambda s, _cfg=cfg: m16v4.xtx_m16_v4_w4a8(
                                qx, xs, sx, *ring[s], config=_cfg
                            ),
                            slots,
                        )
                        c_gbs = (w_bytes / 1e9) / (c_us / 1e6)
                        d_us = c_us - base_us
                        d_ms = d_us * layers / 1000.0
                        cand_rows[cname] = {"us": round(c_us, 3), "gbs": round(c_gbs, 1), "diff_bytes": db}
                        mark = " <-- BEST" if c_us < best_us else ""
                        if c_us < best_us:
                            best_us, best_name = c_us, cname
                        print(
                            f"    {cname:24s}: {c_us:6.2f} us ({c_gbs:5.1f} GB/s, "
                            f"{d_us:+6.2f} us, {d_ms:+.3f} ms/{layers}L, diff_bytes={db}){mark}",
                            flush=True,
                        )
                    # Verify 50x HIP graph replay + 0 late JIT on best candidate (or default)
                    chk_name = best_name if best_name in m16v4.GEMM_CONFIGS else gemm_sweeps[sname][0]
                    chk_cfg = m16v4.GEMM_CONFIGS[chk_name]
                    verify_hip_graph_50(
                        f"{sname}_m{m}_{chk_name}",
                        lambda _cfg=chk_cfg: m16v4.xtx_m16_v4_w4a8(qx, xs, sx, *ring[0], config=_cfg),
                        y_inc,
                    )
                else:
                    par = tp == 2
                    fake_gather = (lambda lp: torch.cat([lp, lp * 1.1], dim=-1)) if par else None
                    out_inc, inc_tag = run_incumbent_swiglu(
                        m, n, k, qx, xs, sx, *ring[0], parallel=par
                    )
                    torch.accelerator.synchronize()
                    base_us = time_graph_cold_ring(
                        lambda s: run_incumbent_swiglu(
                            m, n, k, qx, xs, sx, *ring[s], parallel=par
                        )[0],
                        slots,
                    )
                    base_gbs = (w_bytes / 1e9) / (base_us / 1e6)
                    print(
                        f"\n  [{sname}] ({n}x{k}) {w_bytes / 1e6:.2f} MB (ring={slots} slots, parallel={par}) | "
                        f"incumbent({inc_tag}+quant): {base_us:6.2f} us ({base_gbs:5.1f} GB/s, "
                        f"{base_us * layers / 1000:.3f} ms/{layers}L)",
                        flush=True,
                    )
                    best_name, best_us = inc_tag, base_us
                    cand_rows = {}
                    for cname in swiglu_sweeps:
                        cfg = m16v4.SWIGLU_CONFIGS[cname]
                        out_c = m16v4.xtx_m16_v4_swiglu_quant(
                            qx, xs, sx, *ring[0],
                            single_round=False, parallel=par, peak_gather=fake_gather, config=cfg,
                        )
                        torch.accelerator.synchronize()
                        db = sum(diff_bytes(a, b) for a, b in zip(out_c, out_inc))
                        assert db == 0, f"{sname} {cname} diff_bytes={db} != 0!"
                        c_us = time_graph_cold_ring(
                            lambda s, _cfg=cfg: m16v4.xtx_m16_v4_swiglu_quant(
                                qx, xs, sx, *ring[s],
                                single_round=False, parallel=par, peak_gather=fake_gather, config=_cfg,
                            ),
                            slots,
                        )
                        c_gbs = (w_bytes / 1e9) / (c_us / 1e6)
                        d_us = c_us - base_us
                        d_ms = d_us * layers / 1000.0
                        cand_rows[cname] = {"us": round(c_us, 3), "gbs": round(c_gbs, 1), "diff_bytes": db}
                        mark = " <-- BEST" if c_us < best_us else ""
                        if c_us < best_us:
                            best_us, best_name = c_us, cname
                        print(
                            f"    {cname:24s}: {c_us:6.2f} us ({c_gbs:5.1f} GB/s, "
                            f"{d_us:+6.2f} us, {d_ms:+.3f} ms/{layers}L, diff_bytes={db}){mark}",
                            flush=True,
                        )
                    chk_name = best_name if best_name in m16v4.SWIGLU_CONFIGS else swiglu_sweeps[0]
                    chk_cfg = m16v4.SWIGLU_CONFIGS[chk_name]
                    verify_hip_graph_50(
                        f"{sname}_m{m}_{chk_name}",
                        lambda _cfg=chk_cfg: m16v4.xtx_m16_v4_swiglu_quant(
                            qx, xs, sx, *ring[0],
                            single_round=False, parallel=par, peak_gather=fake_gather, config=_cfg,
                        ),
                        out_inc,
                    )

                tot_inc_ms += base_us * layers / 1000.0
                tot_best_ms += best_us * layers / 1000.0
                if not sname.startswith("down"):
                    tot_core_inc_ms += base_us * layers / 1000.0
                    tot_core_best_ms += best_us * layers / 1000.0
                results["runs"].append(
                    {
                        "tp": tp,
                        "m": m,
                        "shape": sname,
                        "n": n,
                        "k": k,
                        "incumbent_us": round(base_us, 3),
                        "best_name": best_name,
                        "best_us": round(best_us, 3),
                        "delta_ms_52l": round((best_us - base_us) * layers / 1000.0, 3),
                        "candidates": cand_rows,
                    }
                )
                ring.clear()
                torch.accelerator.empty_cache()

            print(
                f"\n  >>> [TP{tp} M={m} O+QKVG+gate_up 52L] incumbent={tot_core_inc_ms:.3f} ms "
                f"vs best_v4={tot_core_best_ms:.3f} ms "
                f"(delta={tot_core_best_ms - tot_core_inc_ms:+.3f} ms/round!)",
                flush=True,
            )
            if args.include_down:
                print(
                    f"  >>> [TP{tp} M={m} ALL 4 PROJS 52L]    incumbent={tot_inc_ms:.3f} ms "
                    f"vs best_v4={tot_best_ms:.3f} ms "
                    f"(delta={tot_best_ms - tot_inc_ms:+.3f} ms/round!)",
                    flush=True,
                )

    # Quick cross-M row-0 invariance check (M=1 == M=16 bit-exact for draft==AR!)
    for tag, n, k, cname in (
        ("o_tp1", 6656, 4096, "o_burst_sp4_bn32_h2"),
        ("qkvg_tp1", 8704, 6656, "roll4k_sp4_bn32_h0"),
        ("qkvg_ldsx", 8704, 6656, "ldsx_bn32_sp2_r1_h0"),
    ):
        qw_r, ws_r, off_r = make_weights(n, k, seed=777 + n)
        qw_p, ws_p, off_p = [t.cuda() for t in k3.pack("w4a8", qw_r, ws_r, off_r)]
        x16 = make_heavy_tailed_acts(16, k, seed=778 + n).cuda()
        qx16, xs16, sx16 = k3.act_quant(x16)
        qx1, xs1, sx1 = k3.act_quant(x16[:1].contiguous())
        cfg = m16v4.GEMM_CONFIGS[cname]
        y16 = m16v4.xtx_m16_v4_w4a8(qx16, xs16, sx16, qw_p, ws_p, off_p, config=cfg)
        y1 = m16v4.xtx_m16_v4_w4a8(qx1, xs1, sx1, qw_p, ws_p, off_p, config=cfg)
        torch.accelerator.synchronize()
        db = diff_bytes(y1[0], y16[0])
        print(f"VALUE sil_cross_m_{tag} {'PASS' if db == 0 else 'FAIL'} diff_bytes={db}", flush=True)
        assert db == 0, f"Cross-M mismatch on {tag}: db={db}"

    elapsed = time.monotonic() - t_start
    print(f"\nDONE in {elapsed:.1f}s (all diff_bytes == 0, all 50x HIP graph replays PASS)", flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n")
        print(f"Wrote JSON summary -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
