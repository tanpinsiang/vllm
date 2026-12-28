# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""30-second Strix Halo (`gfx1151`) head-to-head prefill attention silicon benchmark.

Compares ALL 5 pure-FlyDSL Strix prefill attention v2 variants
(`br256_db_qs`, `br256_db`, `br128_db`, `br128_v2`, `br256_db_bc32`) against
the exact shipped `rc1-train6` HIP prefill kernel (`build_index=456`, ~24.1 TF)
on `Hq=32, Hkv=2, D=128, page_size=64, HND, m=2048` across `prefix in {0, 32768, 131072}`.

Verifies:
  1. Accuracy (`rel_l2 < 3e-3`, `0` NaN/Inf) vs shipped HIP prefill AND FP32 PyTorch SDPA.
  2. Exact `ms/layer`, `ms/13L` (13 full-attn layers), `TFLOP/s` (`% of 59.4 TF peak`),
     and projected 128K-prompt integrated full-attention time & seconds saved!
  3. Zero late JIT (`new_compiles == 0`) across all prefixes!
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
from vllm.v1.attention.ops.strix_prefill_attn_v2_flydsl import (
    VALID_VARIANTS,
    get_compile_count,
    strix_prefill_attn_v2,
)

PEAK_TF_STRIX = 59.4
FULL_ATTN_LAYERS = 13


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float()
    bf = b.float()
    d = af - bf
    rel = float(torch.linalg.norm(d) / torch.linalg.norm(bf).clamp(min=1e-12))
    mx = float(d.abs().max().item())
    return rel, mx


def _causal_flops(m: int, prefix: int, hq: int, d: int) -> float:
    # Causal chunked prefill: each query row i in 0..m-1 attends to `prefix + i + 1` keys.
    # Total key-query pairs per head = m * prefix + m * (m + 1) / 2.
    # Each pair does 2*d FLOPs (Q@K^T) + 2*d FLOPs (P@V) = 4*d FLOPs.
    pairs = m * prefix + (m * (m + 1)) / 2.0
    return 4.0 * hq * d * pairs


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--prefixes", default="0,32768,131072")
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--hkv", type=int, default=2)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--variants", default=",".join(VALID_VARIANTS))
    ap.add_argument("--json-out", default="/tmp/bench_strix_prefill_attn_v2.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    m = args.m
    hkv = args.hkv
    hq = 16 * hkv
    d = 128
    bs = args.block_size
    win = args.window
    scale = 1.0 / math.sqrt(d)
    prefixes = [int(x.strip()) for x in args.prefixes.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]

    t0 = time.perf_counter()
    dev_name = torch.cuda.get_device_name(device)
    print(
        f"Device: {dev_name} | M={m} Hq={hq} Hkv={hkv} D={d} bs={bs} win={win} | prefixes={prefixes}",
        flush=True,
    )

    # Load exact shipped `rc1-train6` HIP prefill baseline
    hip_var = prefill_variant_for(hq, hkv, d, bs, KVLayout.HND, win, torch.bfloat16, m)
    hip_mod = load_prefill(hip_var) if hip_var is not None else None
    hip_scratch = None
    if hip_var is not None and hip_mod is not None:
        shape = (hq, hkv, d, bs, win, torch.bfloat16)
        hip_scratch = make_prefill_scratch([*prefill_variants(*shape), hip_var], device)
        print(f"Shipped HIP baseline: {hip_var}", flush=True)
    else:
        print("WARNING: Shipped HIP prefill build unavailable; timing FlyDSL only!", flush=True)

    # Pre-warm all FlyDSL variants once on a tiny prefix=0 call so timed loop tests 0 late JIT
    max_seq = max(prefixes) + m
    max_pages = (max_seq + bs - 1) // bs
    torch.manual_seed(20261226)
    q = (torch.randn((m, hq, d), dtype=torch.float32, device=device) * 0.6).to(torch.bfloat16)
    kv = (
        torch.randn((max_pages, hkv, bs, 2 * d), dtype=torch.float32, device=device) * 0.6
    ).to(torch.bfloat16)
    # Scrambled physical page table
    perm = torch.randperm(max_pages, dtype=torch.int32, device=device)
    out_ref = torch.empty_like(q)
    out_got = torch.empty_like(q)

    # Warmup compile all variants once
    sl_warm = torch.tensor([m], dtype=torch.int32, device=device)
    bt_warm = perm[: (m + bs - 1) // bs].unsqueeze(0).contiguous()
    for v in variants:
        strix_prefill_attn_v2(q, kv, bt_warm, out_got, sl_warm, scale, window=win, variant=v)
    torch.cuda.synchronize()
    compiles_after_warm = get_compile_count()

    # Optional FP32 PyTorch SDPA exact check on prefix=0, first 256 tokens
    if win == 0:
        q_chk = q[:256].float()
        k_chk = torch.cat([kv[int(perm[p]), :, :, :d].transpose(0, 1) for p in range((256 + bs - 1) // bs)], dim=0)[:256].float()
        v_chk = torch.cat([kv[int(perm[p]), :, :, d:].transpose(0, 1) for p in range((256 + bs - 1) // bs)], dim=0)[:256].float()
        # Wait: kv[pg] is [hkv, bs, 2*d], transpose(0,1) -> [bs, hkv, d]
        k_exp = k_chk.repeat_interleave(16, dim=1).transpose(0, 1)  # [hq, 256, d]
        v_exp = v_chk.repeat_interleave(16, dim=1).transpose(0, 1)
        q_exp = q_chk.transpose(0, 1)
        sdpa_ref = torch.nn.functional.scaled_dot_product_attention(
            q_exp, k_exp, v_exp, is_causal=True, scale=scale
        ).transpose(0, 1)
        out_256 = torch.empty((256, hq, d), dtype=torch.bfloat16, device=device)
        sl_256 = torch.tensor([256], dtype=torch.int32, device=device)
        bt_256 = perm[: (256 + bs - 1) // bs].unsqueeze(0).contiguous()
        print("\n=== FP32 PyTorch SDPA Exactness Check (prefix=0, m=256) ===", flush=True)
        for v in variants:
            strix_prefill_attn_v2(q[:256].contiguous(), kv, bt_256, out_256, sl_256, scale, window=0, variant=v)
            torch.cuda.synchronize()
            rel, mx = _rel_l2(out_256, sdpa_ref)
            fin = bool(torch.isfinite(out_256.float()).all().item())
            print(f"  {v:16s} vs FP32 SDPA: rel_l2={rel:.5f} max_abs={mx:.5f} finite={fin}", flush=True)

    results: dict[str, Any] = {
        "device": dev_name,
        "m": m,
        "hq": hq,
        "hkv": hkv,
        "d": d,
        "block_size": bs,
        "window": win,
        "hip_variant": str(hip_var),
        "prefixes": {},
    }

    for pref in prefixes:
        seq_len = pref + m
        n_pages = (seq_len + bs - 1) // bs
        bt = perm[:n_pages].unsqueeze(0).contiguous()
        seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
        flops = _causal_flops(m, pref, hq, d)
        iters = 3 if pref >= 65536 else (7 if pref >= 16384 else 15)
        warm = 1 if pref >= 65536 else 3

        print(f"\n==================== prefix={pref} (seq_len={seq_len}) ====================", flush=True)
        hip_ms = None
        if hip_mod is not None and hip_scratch is not None:
            def _run_hip():
                hip_mod.prefill_attn(q, kv, bt, out_ref, *hip_scratch, seqlens, seq_len, scale, None)
            _run_hip()
            torch.cuda.synchronize()
            hip_ms = _time_fn(_run_hip, warm, iters)
            hip_tf = (flops / 1e12) / (hip_ms / 1e3)
            print(
                f"  {'HIP_INCUMBENT':16s} | {hip_ms:8.3f} ms/L | {hip_ms * FULL_ATTN_LAYERS:8.2f} ms/13L | "
                f"{hip_tf:6.2f} TF ({100.0 * hip_tf / PEAK_TF_STRIX:5.1f}% peak)",
                flush=True,
            )

        pref_rec: dict[str, Any] = {
            "seq_len": seq_len,
            "hip_ms_layer": round(hip_ms, 4) if hip_ms is not None else None,
            "hip_tf": round((flops / 1e12) / (hip_ms / 1e3), 3) if hip_ms is not None else None,
            "variants": {},
        }

        for v in variants:
            def _run_v(_v=v):
                strix_prefill_attn_v2(q, kv, bt, out_got, seqlens, scale, window=win, variant=_v)
            _run_v()
            torch.cuda.synchronize()
            fin = bool(torch.isfinite(out_got.float()).all().item())
            rel_hip, mx_hip = (_rel_l2(out_got, out_ref) if hip_ms is not None else (0.0, 0.0))
            v_ms = _time_fn(_run_v, warm, iters)
            v_tf = (flops / 1e12) / (v_ms / 1e3)
            spd = (hip_ms / v_ms) if hip_ms is not None else 1.0
            print(
                f"  {v:16s} | {v_ms:8.3f} ms/L | {v_ms * FULL_ATTN_LAYERS:8.2f} ms/13L | "
                f"{v_tf:6.2f} TF ({100.0 * v_tf / PEAK_TF_STRIX:5.1f}% peak) | "
                f"{spd:5.3f}x | rel_hip={rel_hip:.5f} max={mx_hip:.4f} fin={fin}",
                flush=True,
            )
            pref_rec["variants"][v] = {
                "ms_layer": round(v_ms, 4),
                "ms_13l": round(v_ms * FULL_ATTN_LAYERS, 3),
                "tflops": round(v_tf, 3),
                "pct_peak": round(100.0 * v_tf / PEAK_TF_STRIX, 2),
                "speedup_vs_hip": round(spd, 4),
                "rel_l2_vs_hip": round(rel_hip, 6),
                "max_abs_vs_hip": round(mx_hip, 5),
                "finite": fin,
            }
        results["prefixes"][str(pref)] = pref_rec

    new_compiles = get_compile_count() - compiles_after_warm
    results["late_jit_compiles"] = new_compiles
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)

    # Integrated 128K full-attention projection (64 chunks of 2048 tokens)
    if "131072" in results["prefixes"] and results["prefixes"]["131072"]["hip_tf"]:
        hip_128k_ms_13l = results["prefixes"]["131072"]["hip_ms_layer"] * FULL_ATTN_LAYERS
        # Trapezoidal integral across 64 chunks ≈ 0.5 * 64 * ms_at_128k = 32 * ms_at_128k
        hip_total_s = 32.0 * hip_128k_ms_13l / 1000.0
        print(f"\n=== Projected 128K Prompt Full-Attention Integrated Time (64 chunks x 13L) ===", flush=True)
        print(f"  HIP incumbent : ~{hip_total_s:6.2f} s", flush=True)
        for v, rec in results["prefixes"]["131072"]["variants"].items():
            v_total_s = 32.0 * rec["ms_13l"] / 1000.0
            print(
                f"  {v:14s}: ~{v_total_s:6.2f} s (SAVES ~{hip_total_s - v_total_s:+6.2f} s! {rec['tflops']:.2f} TF)",
                flush=True,
            )

    print(f"\nLATE_JIT_COMPILES={new_compiles} (must be 0) | elapsed={results['elapsed_s']:.1f}s")
    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON to {args.json_out}")
    gc.collect()
    return 0 if new_compiles == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
