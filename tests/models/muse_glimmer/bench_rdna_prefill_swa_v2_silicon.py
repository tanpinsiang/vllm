# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""30-second multi-arch RDNA (`gfx1151` Strix Halo, `gfx1100` RX 7900 XTX,
`gfx1201` Radeon AI PRO R9700) head-to-head silicon benchmark for 3-phase
fast-interior SWA (`window=2048`) prefill attention v2 vs shipped HIP prefill.

Verifies on real silicon:
  1. Accuracy (`rel_l2 < 3e-3`, `0` NaN/Inf) vs BOTH FP32 PyTorch SDPA (real
     sliding window at `prefix=2048, m=256`) AND shipped HIP `rocm_rdna_*.so`.
  2. Exact `ms/layer`, `ms/39L` (39 SWA layers per chunk), exact sliding-window
     `TFLOP/s`, speedup vs HIP, and projected integrated 39L SWA savings for
     8K / 32K / 64K / 128K prompts!
  3. Zero late JIT (`new_compiles == 0`) across all prefixes and ragged `M`!

Usage (inside serving venv on target GPU):
  python3 tests/models/muse_glimmer/bench_rdna_prefill_swa_v2_silicon.py --block-size 64
  python3 tests/models/muse_glimmer/bench_rdna_prefill_swa_v2_silicon.py --block-size 16 --hkv 2
  python3 tests/models/muse_glimmer/bench_rdna_prefill_swa_v2_silicon.py --block-size 16 --hkv 1
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from typing import Any

import torch

from vllm.v1.attention.ops.rocm_rdna_hip import (
    KVLayout,
    load_prefill,
    make_prefill_scratch,
    prefill_variant_for,
    prefill_variants,
)

SWA_LAYERS = 39
PEAK_TF_BY_ARCH = {
    "gfx1151": 59.4,
    "gfx1100": 122.8,
    "gfx1201": 191.0,
}


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float()
    bf = b.float()
    d = af - bf
    rel = float(torch.linalg.norm(d) / torch.linalg.norm(bf).clamp(min=1e-12))
    mx = float(d.abs().max().item())
    return rel, mx


def _swa_flops(m: int, prefix: int, win: int, hq: int, d: int) -> float:
    # Exact key-query pair count for causal sliding window of size `win`:
    # query row i in 0..m-1 attends to `min(prefix + i + 1, win)` keys (or `prefix+i+1` if win==0).
    if win <= 0:
        pairs = m * prefix + (m * (m + 1)) / 2.0
    else:
        pairs = sum(min(prefix + i + 1, win) for i in range(m))
    return 4.0 * hq * d * float(pairs)


def _time_fn(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    times_ms = sorted(ev_s[i].elapsed_time(ev_e[i]) for i in range(iters))
    return times_ms[len(times_ms) // 2]


def _hot_clock_soak(device: torch.device, seconds: float) -> None:
    if seconds <= 0:
        return
    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        _ = a @ b
    torch.cuda.synchronize()
    del a, b


def _load_backend(arch: str):
    if arch == "gfx1151":
        from vllm.v1.attention.ops import strix_prefill_attn_v2_flydsl as mod

        return (
            mod.strix_prefill_attn_v2,
            mod.get_compile_count,
            ("br256_db_qs", "br256_db", "br128_db", "br128_v2", "br256_db_bc32"),
        )
    if arch == "gfx1100":
        from vllm.v1.attention.ops import xtx_prefill_attn_v2_flydsl as mod

        return (
            mod.xtx_prefill_attn_v2,
            mod.get_compile_count,
            ("br128_v2", "br256_db", "br256_db_qs", "br128_db", "br256_db_bc32"),
        )
    if arch == "gfx1201":
        import flydsl.compiler as _flyc

        from vllm.v1.attention.ops import rdna4_prefill_attn_v2_flydsl as mod

        _cnt = [0]
        _orig = _flyc.compile

        def _counted(*a, **kw):
            _cnt[0] += 1
            return _orig(*a, **kw)

        _flyc.compile = _counted
        return (
            mod.rdna4_prefill_attn_v2,
            lambda: _cnt[0],
            ("br256_db", "br256_v2", "br256_pp", "bc64", "br256", "bc32"),
        )
    raise RuntimeError(f"Unsupported arch for RDNA SWA prefill v2: {arch}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--ragged-m", type=int, default=1377)
    ap.add_argument("--prefixes", default="0,2048,8192,32768")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--hkv", type=int, default=2)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--variants", default="")
    ap.add_argument("--soak-s", type=float, default=3.0)
    ap.add_argument("--json-out", default="/tmp/bench_rdna_prefill_swa_v2.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
    run_fn, get_compiles, default_vars = _load_backend(arch)
    peak_tf = PEAK_TF_BY_ARCH.get(arch, 100.0)

    m = args.m
    hkv = args.hkv
    hq = 16 * hkv
    d = 128
    bs = args.block_size
    win = args.window
    scale = 1.0 / math.sqrt(d)
    prefixes = [int(x.strip()) for x in args.prefixes.split(",") if x.strip()]
    variants = (
        [x.strip() for x in args.variants.split(",") if x.strip()]
        if args.variants.strip()
        else list(default_vars)
    )

    t0 = time.perf_counter()
    print(
        f"Device: {props.name} ({arch}) | M={m} ragged={args.ragged_m} "
        f"Hq={hq} Hkv={hkv} D={d} bs={bs} win={win} | prefixes={prefixes}",
        flush=True,
    )
    if args.soak_s > 0:
        print(f"Running {args.soak_s:.1f}s hot-clock soak...", flush=True)
        _hot_clock_soak(device, args.soak_s)

    # Shipped HIP SWA baseline
    hip_var = prefill_variant_for(hq, hkv, d, bs, KVLayout.HND, win, torch.bfloat16, m)
    hip_mod = load_prefill(hip_var) if hip_var is not None else None
    hip_scratch = None
    if hip_var is not None and hip_mod is not None:
        shape = (hq, hkv, d, bs, win, torch.bfloat16)
        hip_scratch = make_prefill_scratch([*prefill_variants(*shape), hip_var], device)
        print(f"Shipped HIP SWA baseline: {hip_var}", flush=True)
    else:
        print("WARNING: Shipped HIP SWA prefill build unavailable; timing FlyDSL only!", flush=True)

    max_seq = max(prefixes) + max(m, args.ragged_m)
    max_pages = (max_seq + bs - 1) // bs + 4
    torch.manual_seed(20261227)
    q = (torch.randn((m, hq, d), dtype=torch.float32, device=device) * 0.6).to(torch.bfloat16)
    kv = (
        torch.randn((max_pages, hkv, bs, 2 * d), dtype=torch.float32, device=device) * 0.6
    ).to(torch.bfloat16)
    # Inject boundary outliers to expose any off-by-1 window mask error
    kv[:, :, 0, :d] *= 2.5
    perm = torch.randperm(max_pages, dtype=torch.int32, device=device)
    out_ref = torch.empty_like(q)
    out_got = torch.empty_like(q)

    # Warmup compile all variants once on a tiny prefix=0 call
    sl_warm = torch.tensor([16], dtype=torch.int32, device=device)
    bt_warm = perm[:1].unsqueeze(0).contiguous()
    for v in variants:
        run_fn(q[:16].contiguous(), kv, bt_warm, out_got[:16], sl_warm, scale, window=win, variant=v)
    torch.cuda.synchronize()
    compiles_after_warm = get_compiles()

    # Exact FP32 PyTorch SDPA check at REAL sliding window (`prefix=2048, m=256, win=2048`)
    sdpa_m = 256
    sdpa_pref = 2048
    sdpa_seq = sdpa_pref + sdpa_m
    sdpa_pages = (sdpa_seq + bs - 1) // bs
    bt_sdpa = perm[:sdpa_pages].unsqueeze(0).contiguous()
    sl_sdpa = torch.tensor([sdpa_seq], dtype=torch.int32, device=device)
    k_log = torch.cat(
        [kv[int(perm[p]), :, :, :d].transpose(0, 1) for p in range(sdpa_pages)], dim=0
    )[:sdpa_seq].float()
    v_log = torch.cat(
        [kv[int(perm[p]), :, :, d:].transpose(0, 1) for p in range(sdpa_pages)], dim=0
    )[:sdpa_seq].float()
    q_pos = torch.arange(sdpa_pref, sdpa_seq, device=device).unsqueeze(1)
    k_pos = torch.arange(sdpa_seq, device=device).unsqueeze(0)
    attn_mask = (k_pos <= q_pos) & (k_pos >= (q_pos - (win - 1))) if win > 0 else (k_pos <= q_pos)
    sdpa_ref = torch.nn.functional.scaled_dot_product_attention(
        q[:sdpa_m].float().transpose(0, 1),
        k_log.repeat_interleave(16, dim=1).transpose(0, 1),
        v_log.repeat_interleave(16, dim=1).transpose(0, 1),
        attn_mask=attn_mask,
        scale=scale,
    ).transpose(0, 1)
    del k_log, v_log, attn_mask

    out_sdpa = torch.empty((sdpa_m, hq, d), dtype=torch.bfloat16, device=device)
    print(f"\n=== FP32 PyTorch SDPA Exactness (prefix={sdpa_pref}, m={sdpa_m}, win={win}) ===", flush=True)
    sdpa_fails = 0
    for v in variants:
        run_fn(
            q[:sdpa_m].contiguous(), kv, bt_sdpa, out_sdpa, sl_sdpa, scale, window=win, variant=v
        )
        torch.cuda.synchronize()
        rel, mx = _rel_l2(out_sdpa, sdpa_ref)
        fin = bool(torch.isfinite(out_sdpa.float()).all().item())
        ok = fin and rel < 3.0e-3
        if not ok:
            sdpa_fails += 1
        print(
            f"  {v:16s} vs FP32 SDPA: rel_l2={rel:.5f} max_abs={mx:.5f} finite={fin} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    results: dict[str, Any] = {
        "device": props.name,
        "arch": arch,
        "m": m,
        "hq": hq,
        "hkv": hkv,
        "d": d,
        "block_size": bs,
        "window": win,
        "hip_variant": str(hip_var),
        "sdpa_fails": sdpa_fails,
        "prefixes": {},
    }

    parity_fails = 0
    for pref in prefixes:
        seq_len = pref + m
        n_pages = (seq_len + bs - 1) // bs
        bt = perm[:n_pages].unsqueeze(0).contiguous()
        seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        flops = _swa_flops(m, pref, win, hq, d)
        iters = 15
        warm = 3

        print(f"\n==================== prefix={pref} (seq_len={seq_len}, win={win}) ====================", flush=True)
        hip_ms = None
        if hip_mod is not None and hip_scratch is not None:
            def _run_hip():
                hip_mod.prefill_attn(q, kv, bt, out_ref, *hip_scratch, seqlens, seq_len, scale, None)
            _run_hip()
            torch.cuda.synchronize()
            hip_ms = _time_fn(_run_hip, warm, iters)
            hip_tf = (flops / 1e12) / (hip_ms / 1e3)
            print(
                f"  {'HIP_INCUMBENT':16s} | {hip_ms:8.3f} ms/L | {hip_ms * SWA_LAYERS:8.2f} ms/39L | "
                f"{hip_tf:6.2f} TF ({100.0 * hip_tf / peak_tf:5.1f}% peak)",
                flush=True,
            )

        pref_rec: dict[str, Any] = {
            "seq_len": seq_len,
            "hip_ms_layer": round(hip_ms, 4) if hip_ms is not None else None,
            "hip_ms_39l": round(hip_ms * SWA_LAYERS, 3) if hip_ms is not None else None,
            "hip_tf": round((flops / 1e12) / (hip_ms / 1e3), 3) if hip_ms is not None else None,
            "variants": {},
        }

        for v in variants:
            def _run_v(_v=v):
                run_fn(q, kv, bt, out_got, seqlens, scale, window=win, variant=_v)
            _run_v()
            torch.cuda.synchronize()
            fin = bool(torch.isfinite(out_got.float()).all().item())
            rel_hip, mx_hip = (_rel_l2(out_got, out_ref) if hip_ms is not None else (0.0, 0.0))
            if not fin or (hip_ms is not None and rel_hip > 3.5e-3):
                parity_fails += 1
            v_ms = _time_fn(_run_v, warm, iters)
            v_tf = (flops / 1e12) / (v_ms / 1e3)
            spd = (hip_ms / v_ms) if hip_ms is not None else 1.0
            print(
                f"  {v:16s} | {v_ms:8.3f} ms/L | {v_ms * SWA_LAYERS:8.2f} ms/39L | "
                f"{v_tf:6.2f} TF ({100.0 * v_tf / peak_tf:5.1f}% peak) | "
                f"{spd:5.3f}x | rel_hip={rel_hip:.5f} max={mx_hip:.4f} fin={fin}",
                flush=True,
            )
            pref_rec["variants"][v] = {
                "ms_layer": round(v_ms, 4),
                "ms_39l": round(v_ms * SWA_LAYERS, 3),
                "tflops": round(v_tf, 3),
                "pct_peak": round(100.0 * v_tf / peak_tf, 2),
                "speedup_vs_hip": round(spd, 4),
                "rel_l2_vs_hip": round(rel_hip, 6),
                "max_abs_vs_hip": round(mx_hip, 5),
                "finite": fin,
            }
        results["prefixes"][str(pref)] = pref_rec

    # Ragged-M parity check (`m=1377, prefix=2048, win=2048`)
    if args.ragged_m > 0 and args.ragged_m <= m and hip_mod is not None:
        rm = args.ragged_m
        r_seq = 2048 + rm
        r_pages = (r_seq + bs - 1) // bs
        bt_r = perm[:r_pages].unsqueeze(0).contiguous()
        sl_r = torch.tensor([r_seq], dtype=torch.int32, device=device)
        q_r = q[:rm].contiguous()
        o_ref_r = torch.empty_like(q_r)
        o_got_r = torch.empty_like(q_r)
        hip_mod.prefill_attn(q_r, kv, bt_r, o_ref_r, *hip_scratch, sl_r, r_seq, scale, None)
        print(f"\n=== Ragged M={rm} (prefix=2048, win={win}) Parity vs HIP ===", flush=True)
        for v in variants:
            run_fn(q_r, kv, bt_r, o_got_r, sl_r, scale, window=win, variant=v)
            torch.cuda.synchronize()
            rel_r, mx_r = _rel_l2(o_got_r, o_ref_r)
            fin_r = bool(torch.isfinite(o_got_r.float()).all().item())
            ok_r = fin_r and rel_r < 3.5e-3
            if not ok_r:
                parity_fails += 1
            print(
                f"  {v:16s} ragged M={rm}: rel_hip={rel_r:.5f} max={mx_r:.4f} fin={fin_r} {'PASS' if ok_r else 'FAIL'}",
                flush=True,
            )

    new_compiles = get_compiles() - compiles_after_warm
    results["late_jit_compiles"] = new_compiles
    results["parity_fails"] = parity_fails
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)

    # Integrated 8K / 32K / 64K / 128K 39L SWA projection (chunk 0 at prefix=0, chunks 1..C-1 at prefix=2048)
    if "0" in results["prefixes"] and "2048" in results["prefixes"]:
        p0 = results["prefixes"]["0"]
        p1 = results["prefixes"]["2048"]
        if p0["hip_ms_39l"] is not None and p1["hip_ms_39l"] is not None:
            print("\n=== Projected 39L SWA Prompt Totals (mbt=2048) ===", flush=True)
            for lbl, chunks in (("8K", 4), ("32K", 16), ("64K", 32), ("128K", 64)):
                hip_s = (p0["hip_ms_39l"] + (chunks - 1) * p1["hip_ms_39l"]) / 1000.0
                best_v = min(
                    variants,
                    key=lambda v: p0["variants"][v]["ms_39l"] + (chunks - 1) * p1["variants"][v]["ms_39l"],
                )
                v_s = (
                    p0["variants"][best_v]["ms_39l"]
                    + (chunks - 1) * p1["variants"][best_v]["ms_39l"]
                ) / 1000.0
                print(
                    f"  {lbl:4s} ({chunks:2d} ch): HIP={hip_s:6.3f}s -> {best_v:14s}={v_s:6.3f}s "
                    f"(SAVES {hip_s - v_s:+6.3f}s = {(hip_s / v_s):.3f}x!)",
                    flush=True,
                )

    print(
        f"\nSDPA_FAILS={sdpa_fails} PARITY_FAILS={parity_fails} "
        f"LATE_JIT_COMPILES={new_compiles} | elapsed={results['elapsed_s']:.1f}s",
        flush=True,
    )
    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON to {args.json_out}")
    gc.collect()
    return 0 if (sdpa_fails == 0 and parity_fails == 0 and new_compiles == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
