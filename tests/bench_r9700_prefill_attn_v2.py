# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Silicon Exactness & Chunked-Prefill Microbenchmark on R9700 (gfx1201).

Compares incumbent `rdna_prefill_attn` (`_rocm_C`) against pure-FlyDSL RDNA4
Prefill Attention v2 designs:
  - Version 1: `bc64`, `br256`, `bc32`
  - Version 2: `br256_v2` (32 KiB upgraded split-phase), `br256_db` (64 KiB
    1-barrier double-buffered K+V), `br256_pp` (64 KiB FA3 2-wavegroup ping-pong)

Usage on R9700 GPU 1 (`gfx1201`):
    HIP_VISIBLE_DEVICES=1 PYTHONPATH=<wt> python3 <wt>/tests/bench_r9700_prefill_attn_v2.py
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from vllm.v1.attention.ops import rdna4_prefill_attn_v2_flydsl as v2
from vllm.v1.attention.ops.rocm_rdna_hip import (
    KVLayout,
    load_prefill,
    make_prefill_scratch,
    prefill_variant_for,
    prefill_variants,
)

# rc1-train6 measured baselines on One R9700 (13 full-attn layers, Q_chunk=2048)
_RC1_TTFT_MS = {8192: 2366.0, 32768: 10620.0, 65536: 24056.0, 131072: 58152.0}
_RC1_FULL_ATTN_MS = {8192: 75.0, 32768: 1208.0, 65536: 4830.0, 131072: 19320.0}
_PAITON_TARGET_X = {65536: 1.54, 131072: 1.32}


def _ref_sdpa_fp32_gpu(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    scale: float,
    window: int,
    q_tile: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-safe FP32 SDPA reference (returns fp32 ref and bf16-P floor)."""
    m, hq, d = q.shape
    s, hkv, _ = k_seq.shape
    g = hq // hkv
    context = s - m
    kf = k_seq.float().repeat_interleave(g, dim=1)
    vf = v_seq.float().repeat_interleave(g, dim=1)
    k_pos = torch.arange(s, device=q.device)[None, :]

    out_fp32 = torch.empty((m, hq, d), dtype=torch.float32, device=q.device)
    out_bf16p = torch.empty((m, hq, d), dtype=torch.float32, device=q.device)
    for qs in range(0, m, q_tile):
        qe = min(qs + q_tile, m)
        qf = q[qs:qe].float()
        scores = torch.einsum("mhd,shd->hms", qf, kf) * scale
        q_pos = torch.arange(context + qs, context + qe, device=q.device)[:, None]
        mask = k_pos <= q_pos
        if window > 0:
            mask = mask & (k_pos >= (q_pos - (window - 1)))
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out_fp32[qs:qe] = torch.einsum("hms,shd->mhd", probs, vf)
        out_bf16p[qs:qe] = torch.einsum(
            "hms,shd->mhd", probs.to(torch.bfloat16).float(), vf
        )
    return out_fp32, out_bf16p


def _pack_paged_kv(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    block_size: int,
    gen: torch.Generator,
    extra_nan_pages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    s, hkv, d = k_seq.shape
    n_pages = (s + block_size - 1) // block_size
    total_pages = n_pages + extra_nan_pages
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    bt = perm[:n_pages].contiguous().to(k_seq.device)
    kv_cache = torch.full(
        (total_pages, hkv, block_size, 2 * d),
        float("nan"),
        dtype=torch.bfloat16,
        device=k_seq.device,
    )
    pad = n_pages * block_size - s
    if pad:
        k_pad = torch.cat(
            [k_seq, torch.zeros((pad, hkv, d), dtype=torch.bfloat16, device=k_seq.device)],
            dim=0,
        )
        v_pad = torch.cat(
            [v_seq, torch.zeros((pad, hkv, d), dtype=torch.bfloat16, device=v_seq.device)],
            dim=0,
        )
    else:
        k_pad, v_pad = k_seq, v_seq
    kv_linear = torch.cat([k_pad, v_pad], dim=-1)
    kv_pages = kv_linear.view(n_pages, block_size, hkv, 2 * d).permute(0, 2, 1, 3)
    kv_cache[bt.long()] = kv_pages
    return kv_cache, bt.unsqueeze(0)


def _load_incumbent(hq: int, hkv: int, d: int, bs: int, win: int, m: int, dev: torch.device):
    var = prefill_variant_for(hq, hkv, d, bs, KVLayout.HND, win, torch.bfloat16, m)
    if var is None:
        return None, None, None
    mod = load_prefill(var)
    if mod is None:
        return None, None, None
    all_v = prefill_variants(hq, hkv, d, bs, win, torch.bfloat16)
    scratch = make_prefill_scratch([*all_v, var], dev)
    return var, mod, scratch


def _run_incumbent(mod, scratch, q, kv_cache, bt, out, seqlens, max_s: int, scale: float) -> None:
    mod.prefill_attn(q, kv_cache, bt, out, *scratch, seqlens, max_s, scale, None)


def _causal_flops(q_len: int, s_len: int, hq: int = 32, d: int = 128) -> float:
    pairs = q_len * (s_len - q_len) + q_len * (q_len + 1) / 2.0
    return 4.0 * hq * d * pairs


def _time_fn_us(
    fn,
    *,
    warmup: int = 4,
    iters: int = 12,
    flush_buf: torch.Tensor | None = None,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def run_exactness(dev: torch.device, variants: list[str]) -> bool:
    print(f"\n=== Phase 1: Silicon Exactness ({', '.join(variants)} vs FP32 SDPA & Incumbent) ===")
    scale = 1.0 / math.sqrt(128.0)
    gen = torch.Generator(device="cpu").manual_seed(20261226)
    cases = [
        ("fresh_m17_bs64", 17, 17, 2, 64, 0),
        ("chunk_m256_s2048_bs64", 256, 2048, 2, 64, 0),
        ("chunk_m2048_s2048_bs64", 2048, 2048, 2, 64, 0),
        ("chunk_m2048_s8192_bs64", 2048, 8192, 2, 64, 0),
        ("ragged_m257_s4113_bs64", 257, 4113, 2, 64, 0),
        ("chunk_m2048_s4096_bs16", 2048, 4096, 2, 16, 0),
        ("tp2_m512_s4096_bs64", 512, 4096, 1, 64, 0),
        ("win2048_m512_s4096_bs64", 512, 4096, 2, 64, 2048),
    ]
    all_ok = True
    for tag, m, s, hkv, bs, win in cases:
        hq = hkv * 16
        q = (torch.randn((m, hq, 128), generator=gen) * 1.1).to(torch.bfloat16).to(dev)
        k = (torch.randn((s, hkv, 128), generator=gen) * 1.1).to(torch.bfloat16).to(dev)
        v = (torch.randn((s, hkv, 128), generator=gen) * 0.9).to(torch.bfloat16).to(dev)
        k[0] = k[0] * 2.5
        if s > 70:
            k[70] = k[70] * 2.0
        kv_cache, bt = _pack_paged_kv(k, v, bs, gen)
        seqlens = torch.tensor([s], dtype=torch.int32, device=dev)

        ref_fp32, ref_bf16p = _ref_sdpa_fp32_gpu(q, k, v, scale, win)
        ref_norm = float(ref_fp32.norm().item()) + 1e-12
        floor_l2 = float(
            (ref_bf16p.to(torch.bfloat16).float() - ref_fp32).norm().item() / ref_norm
        )

        inc_out = None
        var, inc_mod, inc_scratch = _load_incumbent(hq, hkv, 128, bs, win, m, dev)
        if inc_mod is not None:
            inc_out = torch.full_like(q, float("nan"))
            _run_incumbent(inc_mod, inc_scratch, q, kv_cache, bt, inc_out, seqlens, s, scale)
            torch.cuda.synchronize()
            inc_diff = inc_out.float() - ref_fp32
            inc_max = float(inc_diff.abs().max().item())
            inc_l2 = float(inc_diff.norm().item() / ref_norm)
            print(
                f"  [{tag:24s}] inc: max_abs={inc_max:.4e} rel_l2={inc_l2:.4e} "
                f"(bf16p_floor={floor_l2:.4e})"
            )

        for variant in variants:
            out = torch.full_like(q, float("nan"))
            v2.rdna4_prefill_attn_v2(
                q, kv_cache, bt, out, seqlens, scale, window=win, variant=variant
            )
            torch.cuda.synchronize()
            got = out.float()
            finite = bool(torch.isfinite(got).all().item())
            diff = got - ref_fp32
            max_abs = float(diff.abs().max().item()) if finite else float("inf")
            rel_l2 = float(diff.norm().item() / ref_norm) if finite else float("inf")
            vs_inc = ""
            if inc_out is not None and finite:
                vi_max = float((got - inc_out.float()).abs().max().item())
                vs_inc = f" vs_inc_max={vi_max:.4e}"
            ok = finite and (max_abs <= 1.5e-2) and (rel_l2 <= max(2.5e-3, floor_l2 * 1.25))
            status = "PASS" if ok else "FAIL"
            print(
                f"    {variant:8s}: {status} finite={finite} max_abs={max_abs:.4e} "
                f"rel_l2={rel_l2:.4e}{vs_inc}"
            )
            all_ok &= ok
    return all_ok


def _integrate_schedule_ms(
    s_to_us: dict[int, float], total_len: int, q_chunk: int = 2048, n_layers: int = 13
) -> float:
    anchors = sorted(s_to_us.keys())
    total_us = 0.0
    for s in range(q_chunk, total_len + 1, q_chunk):
        if s in s_to_us:
            us = s_to_us[s]
        else:
            lo = max(a for a in anchors if a < s)
            hi = min(a for a in anchors if a > s)
            t = (s - lo) / float(hi - lo)
            us = s_to_us[lo] * (1.0 - t) + s_to_us[hi] * t
        total_us += us
    return total_us * n_layers / 1000.0


def run_benchmark(
    dev: torch.device,
    *,
    variants: list[str],
    block_size: int,
    iters: int,
    flush_l2: bool,
    exact_all: bool,
) -> None:
    print(
        f"\n=== Phase 2: Chunked Prefill Schedule Bench "
        f"(Q_chunk=2048, Hq=32, Hkv=2, D=128, bs={block_size}, flush_l2={flush_l2}) ==="
    )
    scale = 1.0 / math.sqrt(128.0)
    q_chunk = 2048
    max_s = 131072
    hkv = 2
    hq = 32
    d = 128

    n_pages = max_s // block_size
    gen = torch.Generator(device="cpu").manual_seed(42)
    bt_full = torch.randperm(n_pages, generator=gen, dtype=torch.int32).to(dev).unsqueeze(0)
    kv_cache = torch.randn((n_pages, hkv, block_size, 2 * d), dtype=torch.bfloat16, device=dev) * 0.5
    q = torch.randn((q_chunk, hq, d), dtype=torch.bfloat16, device=dev) * 0.5
    out = torch.empty_like(q)
    flush_buf = torch.empty((32 * 1024 * 1024,), dtype=torch.int32, device=dev) if flush_l2 else None

    # Pre-warm requested variants
    t0 = time.perf_counter()
    sl_w = torch.tensor([q_chunk], dtype=torch.int32, device=dev)
    for vn in variants:
        v2.rdna4_prefill_attn_v2(
            q, kv_cache, bt_full[:, : q_chunk // block_size].contiguous(),
            out, sl_w, scale, window=0, variant=vn,
        )
    torch.cuda.synchronize()
    print(f"  FlyDSL warmup ({', '.join(variants)}): {time.perf_counter() - t0:.2f}s")

    _, inc_mod, inc_scratch = _load_incumbent(hq, hkv, d, block_size, 0, q_chunk, dev)
    if inc_mod is None:
        print(f"  WARNING: Incumbent HIP prefill build not found for bs={block_size}!")

    if exact_all:
        s_points = list(range(q_chunk, max_s + 1, q_chunk))
    else:
        s_points = [2048, 8192, 16384, 32768, 65536, 98304, 131072]

    results: dict[str, dict[int, float]] = {"inc": {}, **{v: {} for v in variants}}

    hdr_cols = [f"{'KV_len':>8s}", f"{'inc us':>8s} {'TF':>6s}"] + [
        f"{v + ' us':>10s} {'TF':>6s} {'x':>5s}" for v in variants
    ]
    hdr = " | ".join(hdr_cols)
    print(hdr)
    print("-" * len(hdr))

    for s in s_points:
        seqlens = torch.tensor([s], dtype=torch.int32, device=dev)
        bt = bt_full[:, : (s + block_size - 1) // block_size].contiguous()
        flops = _causal_flops(q_chunk, s, hq, d)
        cur_iters = max(5, iters // 2) if s >= 65536 else iters

        if inc_mod is not None:
            inc_us = _time_fn_us(
                lambda: _run_incumbent(
                    inc_mod, inc_scratch, q, kv_cache, bt, out, seqlens, s, scale
                ),
                warmup=3,
                iters=cur_iters,
                flush_buf=flush_buf,
            )
        else:
            inc_us = float("nan")
        results["inc"][s] = inc_us
        inc_tf = flops / (inc_us * 1e6) if inc_us == inc_us else float("nan")

        row_parts = [f"{s:8d}", f"{inc_us:8.1f} {inc_tf:6.1f}"]
        for vn in variants:
            v_us = _time_fn_us(
                lambda vname=vn: v2.rdna4_prefill_attn_v2(
                    q, kv_cache, bt, out, seqlens, scale, window=0, variant=vname
                ),
                warmup=3,
                iters=cur_iters,
                flush_buf=flush_buf,
            )
            results[vn][s] = v_us
            v_tf = flops / (v_us * 1e6)
            sp = inc_us / v_us if inc_us == inc_us else float("nan")
            row_parts.append(f"{v_us:10.1f} {v_tf:6.1f} {sp:4.2f}x")
        print(" | ".join(row_parts), flush=True)

    print(f"\n=== Integrated 13-Layer Totals (bs={block_size}) & Projected TTFT ===")
    tot_hdr = " | ".join(
        [f"{'Prompt':>7s}", f"{'inc ms':>8s}"]
        + [f"{v + ' ms':>10s} {'x':>5s}" for v in variants]
        + [f"{'Best proj TTFT (vs rc1)':>28s}"]
    )
    print(tot_hdr)
    print("-" * len(tot_hdr))
    for plen in (8192, 32768, 65536, 131072):
        inc_ms = _integrate_schedule_ms(results["inc"], plen)
        vals = {v: _integrate_schedule_ms(results[v], plen) for v in variants}
        best_v = min(vals, key=vals.get)
        best_ms = vals[best_v]
        best_sp = inc_ms / best_ms if inc_ms == inc_ms else float("nan")
        rc1_ttft = _RC1_TTFT_MS[plen]
        rc1_attn = _RC1_FULL_ATTN_MS[plen]
        proj_attn = rc1_attn / best_sp if best_sp == best_sp else rc1_attn
        proj_ttft = rc1_ttft - rc1_attn + proj_attn
        gain_pct = (rc1_ttft / proj_ttft - 1.0) * 100.0
        tgt = f" tgt>={_PAITON_TARGET_X[plen]:.2f}x" if plen in _PAITON_TARGET_X else ""
        parts = [f"{plen // 1024:5d}K ", f"{inc_ms:8.1f}"]
        for v in variants:
            parts.append(f"{vals[v]:10.1f} {inc_ms / vals[v]:4.2f}x")
        parts.append(f"{best_v}:{proj_ttft:6.0f}ms ({gain_pct:+4.1f}%){tgt}")
        print(" | ".join(parts))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variants",
        default="br256,br256_v2,br256_db,br256_pp",
        help="Comma-separated variants to test/bench.",
    )
    ap.add_argument(
        "--block-sizes",
        default="16,64",
        help="Comma-separated KV block sizes to benchmark (default: 16,64).",
    )
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--flush-l2", action="store_true")
    ap.add_argument("--exact-all-chunks", action="store_true")
    ap.add_argument("--skip-exactness", action="store_true")
    args = ap.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    block_sizes = [int(b.strip()) for b in args.block_sizes.split(",") if b.strip()]

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} ({props.gcnArchName}), CUs={props.multi_processor_count}")
    if not v2.is_rdna4_prefill_attn_v2_supported(dev):
        print("ERROR: RDNA4 prefill attention v2 requires gfx1201 + FlyDSL.")
        return 1

    if not args.skip_exactness:
        ok = run_exactness(dev, variants)
        if not ok:
            print("EXACTNESS FAILED — aborting benchmark!")
            return 1
        print("ALL SILICON EXACTNESS CHECKS PASSED!")

    for bs in block_sizes:
        run_benchmark(
            dev,
            variants=variants,
            block_size=bs,
            iters=args.iters,
            flush_l2=args.flush_l2,
            exact_all=args.exact_all_chunks,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
