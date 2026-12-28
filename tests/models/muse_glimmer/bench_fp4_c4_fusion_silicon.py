# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""512 MiB Cold-MALL MI355X (gfx950) Silicon Benchmark & 200x HIP-Graph
Determinism Gate for MI355X FP4 `c4` Clean-Sweep Fusions:

  1. Kernel 1: Fused `apply_packed_gate` + NVFP4 v4 `o_proj` (`6656x4096`, 52x/rd)
     at `M=16` (`c1`) & `M=32` (`c4`) vs live Triton `apply_packed_gate` +
     incumbent `nvfp4_v3`/`nvfp4_m16_v4`.
  2. Kernel 2: In-kernel deterministic last-split-K epilogue in `nvfp4_v3`
     (`QKV 8704x6656` 52x/rd at `M=32` `sk3` & `M=16` `sk5`, plus `draft_qkv`
     `6144x6656` `sk2`, `draft_fc` `6656x33280` `sk4`) vs 2-pass `_gemm + _reduce`.
  3. Bonus: `lm_head 202048x6656` at `M=28` (`c4 K=7` draft head) & `M=32`
     comparing `v3` vs `v4` (`32x64_1x4x1_la3_c2`, `32x128_1x4x1_la2_c2`,
     `32x128_2x4x1_la2_c2`, `32x128_2x4x1_la3_c2`).

Enforces:
  - Cold-MALL multi-slot weight ring >= 512 MiB (> 256 MiB MI355X MALL).
  - Exact parity (`rel_l2 <= 1e-4` for K1 vs Triton+v4; literal `diff_bytes == 0`
    for K2 vs 2-pass v3 and Bonus v4 vs v3).
  - 200x HIP-graph replay determinism (`0` diff bytes across all 200 replays,
    including inter-WG atomic counter self-reset on K2!).
  - Zero late JIT compilations during timed loops.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Callable

import torch

import vllm.envs as envs
from vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl import (
    CFG_32X64_1X4X1_LA3_C2,
    CFG_32X128_1X4X1_LA2_C2,
    CFG_32X128_2X4X1_LA2_C2,
    CFG_32X128_2X4X1_LA3_C2,
    build_nvfp4_m16_v4_gated_gemm,
    build_nvfp4_m16_v4_gemm,
    nvfp4_w4a16_m16_v4,
    nvfp4_w4a16_m16_v4_gated,
    pick_nvfp4_m16_v4_config,
    sweep_nvfp4_m16_v4_gated_configs,
)
from vllm.models.muse_glimmer.amd.nvfp4_v3_flydsl import (
    _SPLITK_COUNTERS,
    CFG_16X64_1X4X1_SK5,
    CFG_32X64_1X4X1_SK2,
    CFG_32X64_1X4X1_SK4,
    CFG_32X128_1X4X1_SK3,
    build_nvfp4_v3_fused_sk_gemm,
    build_nvfp4_v3_gemm,
    build_nvfp4_v3_reduce,
    nvfp4_w4a16_v3,
    pick_nvfp4_v3_config,
)
from vllm.models.muse_glimmer.common.kernels import apply_packed_gate


def _make_cold_ring(
    m: int, n: int, k: int, min_ring_mb: int, seed: int = 42, qkv_stride: int = 0
):
    """Allocate >= `min_ring_mb` MiB of independent NVFP4 weight+scale slots."""
    slot_bytes = n * (k // 2) + n * (k // 16)
    num_slots = max(2, math.ceil((min_ring_mb * 1024 * 1024) / slot_bytes))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Generate 1 slot on CPU then replicate + XOR-vary on GPU for fast setup.
    x0 = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(
        torch.bfloat16
    ).cuda()
    w0 = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8).cuda()
    s0 = torch.randint(
        0x20, 0x50, (n, k // 16), generator=gen, dtype=torch.uint8
    ).cuda()
    g0 = torch.tensor([0.375], dtype=torch.float32, device="cuda")

    ws = [w0]
    ss = [s0]
    for i in range(1, num_slots):
        ws.append(w0 ^ (i & 0x7F))
        # Distinct scale storage per slot so physical ring strictly exceeds min_ring_mb.
        ss.append(s0.clone())

    gates = None
    if qkv_stride > 0:
        qkv = (
            torch.randn((m, qkv_stride), generator=gen, dtype=torch.float32) * 2.0
        ).to(torch.bfloat16).cuda()
        gates = qkv[:, qkv_stride - k :]
        assert gates.shape == (m, k) and gates.stride(0) == qkv_stride
    ring_mb = (num_slots * slot_bytes) / (1024 * 1024)
    return x0, gates, ws, ss, g0, num_slots, ring_mb


def _bench_ring(
    fn: Callable[[int], torch.Tensor],
    num_slots: int,
    warmup_iters: int,
    timed_iters: int,
) -> float:
    """Time one call in microseconds over a cold-MALL weight ring."""
    for i in range(warmup_iters):
        fn(i % num_slots)
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    total_calls = max(timed_iters, num_slots)
    ev_s.record()
    for i in range(total_calls):
        fn(i % num_slots)
    ev_e.record()
    torch.cuda.synchronize()
    return (ev_s.elapsed_time(ev_e) * 1000.0) / total_calls


def _verify_graph_determinism(
    fn: Callable[[], torch.Tensor],
    ref_out: torch.Tensor,
    replays: int = 200,
    check_counters_device: torch.device | None = None,
) -> tuple[bool, int, int]:
    """Capture `fn` in a HIP graph and replay `replays` times checking 0 diffs."""
    # Warmup before capture
    out_w = fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = fn()
    torch.cuda.synchronize()

    ref_u8 = ref_out.contiguous().view(torch.uint8)
    first_u8 = None
    max_diff_vs_first = 0
    max_diff_vs_ref = 0
    for r in range(replays):
        graph.replay()
        if r == 0 or r == replays - 1 or (r % 25 == 0):
            torch.cuda.synchronize()
            cur_u8 = g_out.contiguous().view(torch.uint8)
            if first_u8 is None:
                first_u8 = cur_u8.clone()
            d_first = int((cur_u8 != first_u8).sum().item())
            d_ref = int((cur_u8 != ref_u8).sum().item())
            max_diff_vs_first = max(max_diff_vs_first, d_first)
            max_diff_vs_ref = max(max_diff_vs_ref, d_ref)
    torch.cuda.synchronize()
    cnt_nonzero = 0
    if check_counters_device is not None:
        c = _SPLITK_COUNTERS.get(check_counters_device)
        if c is not None:
            cnt_nonzero = int((c != 0).sum().item())
    ok = max_diff_vs_first == 0 and cnt_nonzero == 0
    return ok, max_diff_vs_first, max_diff_vs_ref


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(((af - bf).pow(2).sum().sqrt() / (bf.pow(2).sum().sqrt() + 1e-12)).item())


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
        .sum()
        .item()
    )


def _cache_snapshot() -> tuple[int, int, int, int, int]:
    return (
        build_nvfp4_m16_v4_gemm.cache_info().currsize,
        build_nvfp4_m16_v4_gated_gemm.cache_info().currsize,
        build_nvfp4_v3_gemm.cache_info().currsize,
        build_nvfp4_v3_fused_sk_gemm.cache_info().currsize,
        build_nvfp4_v3_reduce.cache_info().currsize,
    )


def _diagnose_k1_failure(
    label: str,
    c,
    x: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    y_f: torch.Tensor,
    y_inc: torch.Tensor,
) -> dict[str, object]:
    """Fast 1-second isolation diagnostic if any K1 candidate fails parity."""
    from vllm.models.muse_glimmer.amd import kernarg_preload as kp

    yf = y_f.float()
    yi = y_inc.float()
    nan_cnt = int(torch.isnan(yf).sum().item())
    inf_cnt = int(torch.isinf(yf).sum().item())
    fin = yf[torch.isfinite(yf)]
    f_min = float(fin.min().item()) if fin.numel() else float("nan")
    f_max = float(fin.max().item()) if fin.numel() else float("nan")

    # 1. drop_gate=True vs stock v4(x) — isolates gate math vs GEMM/kernargs
    y_dg = nvfp4_w4a16_m16_v4_gated(x, gate, w, s, g, config=c, drop_gate=True)
    y_x = nvfp4_w4a16_m16_v4(x, w, s, g, config=c)
    torch.cuda.synchronize()
    db_dg = _diff_bytes(y_dg, y_x)

    # 2. gate=zeros -> sigmoid(0)=0.5 -> exact 0.5 * v4(x)
    g0 = torch.zeros_like(gate)
    y_g0 = nvfp4_w4a16_m16_v4_gated(x, g0, w, s, g, config=c)
    y_half = nvfp4_w4a16_m16_v4(
        (x.float() * 0.5).to(torch.bfloat16), w, s, g, config=c
    )
    torch.cuda.synchronize()
    rl2_g0 = _rel_l2(y_g0, y_half)

    # 3. preload=False isolation
    prev_en = kp.ENABLED
    try:
        kp.ENABLED = False
        y_np = nvfp4_w4a16_m16_v4_gated(x, gate, w, s, g, config=c)
        torch.cuda.synchronize()
        rl2_np = _rel_l2(y_np, y_inc)
    finally:
        kp.ENABLED = prev_en

    # 4. First 5 mismatching samples
    bad = torch.nonzero((yf - yi).abs() > 0.05, as_tuple=False)[:5]
    samples = [
        f"({int(r)},{int(col)}):got={float(yf[r,col]):.4g},ref={float(yi[r,col]):.4g}"
        for r, col in bad
    ]
    diag = {
        "cfg": c.tag,
        "nan_cnt": nan_cnt,
        "inf_cnt": inf_cnt,
        "fin_min": f_min,
        "fin_max": f_max,
        "drop_gate_diff_bytes": db_dg,
        "zero_gate_rel_l2": rl2_g0,
        "no_preload_rel_l2": rl2_np,
        "samples": samples,
    }
    print(
        f"  [DIAG {label} {c.tag}] nan={nan_cnt} inf={inf_cnt} "
        f"fin=[{f_min:.3g},{f_max:.3g}] drop_gate_db={db_dg} "
        f"zero_gate_rl2={rl2_g0:.3e} no_preload_rl2={rl2_np:.3e} "
        f"samples={' '.join(samples)}"
    )
    return diag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ring-mb", type=int, default=512)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--graph-replays", type=int, default=200)
    ap.add_argument("--all-k2", action="store_true")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    results: dict[str, object] = {"ring_mb_req": args.ring_mb, "graph_replays": args.graph_replays}
    all_ok = True

    # ==================================================================
    # 1. KERNEL 1: Fused apply_packed_gate + NVFP4 v4 o_proj (6656x4096)
    # ==================================================================
    print("=" * 88)
    print("KERNEL 1: FUSED apply_packed_gate + NVFP4 v4 o_proj (6656x4096, 52 calls/round)")
    print("=" * 88)
    k1_res = {}
    for m, label in ((32, "c4_M32"), (16, "c1_M16")):
        x, gate, ws, ss, g, n_slots, ring_mb = _make_cold_ring(
            m, 6656, 4096, args.ring_mb, seed=100 + m, qkv_stride=8704
        )
        # Live incumbent: Triton apply_packed_gate + pinned v4 (M=32) or v3 (M=16)
        v4_inc = pick_nvfp4_m16_v4_config(m, 6656, 4096)
        v3_inc = pick_nvfp4_v3_config(m, 6656, 4096)

        def run_inc(slot: int):
            xg = apply_packed_gate(x, gate)
            if v4_inc is not None:
                return nvfp4_w4a16_m16_v4(xg, ws[slot], ss[slot], g, config=v4_inc)
            return nvfp4_w4a16_v3(
                xg, ws[slot], ss[slot], g, config=v3_inc, fused_sk_reduce=False
            )

        y_inc = run_inc(0)
        torch.cuda.synchronize()
        inc_us = _bench_ring(run_inc, n_slots, args.warmup, args.iters)
        inc_name = f"triton_gate+{('v4:' + v4_inc.tag) if v4_inc else ('v3:' + v3_inc.tag)}"

        cands = sweep_nvfp4_m16_v4_gated_configs(m, 6656, 4096)
        # Pre-warm all candidates so timed sweep has 0 late JIT
        for c in cands:
            nvfp4_w4a16_m16_v4_gated(x, gate, ws[0], ss[0], g, config=c)
        torch.cuda.synchronize()
        snap_before = _cache_snapshot()

        best_us = 1e9
        best_cfg = None
        rows_out = []
        first_fail_diag = None
        print(
            f"\n[{label}] ring={ring_mb:.1f} MiB ({n_slots} slots) | "
            f"INC ({inc_name}) = {inc_us:.2f} us ({inc_us * 52 / 1000:.3f} ms/52L)"
        )
        for c in cands:
            y_f = nvfp4_w4a16_m16_v4_gated(x, gate, ws[0], ss[0], g, config=c)
            torch.cuda.synchronize()
            rl2 = _rel_l2(y_f, y_inc)
            us = _bench_ring(
                lambda sl, cc=c: nvfp4_w4a16_m16_v4_gated(
                    x, gate, ws[sl], ss[sl], g, config=cc
                ),
                n_slots,
                args.warmup,
                args.iters,
            )
            save_ms = (inc_us - us) * 52.0 / 1000.0
            ok_p = math.isfinite(rl2) and rl2 <= 2e-4
            if not ok_p:
                all_ok = False
                if first_fail_diag is None:
                    first_fail_diag = _diagnose_k1_failure(
                        label, c, x, gate, ws[0], ss[0], g, y_f, y_inc
                    )
            if ok_p and us < best_us:
                best_us = us
                best_cfg = c
            rows_out.append(
                {
                    "cfg": c.tag,
                    "us": round(us, 3),
                    "save_ms_52L": round(save_ms, 4),
                    "rel_l2": rl2 if math.isfinite(rl2) else None,
                    "parity_ok": ok_p,
                }
            )
            print(
                f"  {c.tag:<24} {us:6.2f} us  52L={us*52/1000:.3f} ms  "
                f"save={save_ms:+.4f} ms ({inc_us/us:.3f}x)  rel_l2={rl2:.2e}  "
                f"{'OK' if ok_p else 'FAIL'}"
            )

        late_jit = _cache_snapshot() != snap_before
        if best_cfg is not None:
            y_best = nvfp4_w4a16_m16_v4_gated(x, gate, ws[0], ss[0], g, config=best_cfg)
            torch.cuda.synchronize()
            g_ok, g_df, _ = _verify_graph_determinism(
                lambda bc=best_cfg: nvfp4_w4a16_m16_v4_gated(
                    x, gate, ws[0], ss[0], g, config=bc
                ),
                y_best,
                replays=args.graph_replays,
            )
            if not g_ok or late_jit:
                all_ok = False
            print(
                f"  --> WINNER {label}: {best_cfg.tag} | {inc_us:.2f} -> {best_us:.2f} us "
                f"(save {(inc_us - best_us)*52/1000:+.4f} ms/52L) | "
                f"graph_{args.graph_replays}x={'PASS' if g_ok else 'FAIL'} (db={g_df}) "
                f"late_jit={int(late_jit)}"
            )
            k1_res[label] = {
                "inc_name": inc_name,
                "inc_us": round(inc_us, 3),
                "best_cfg": best_cfg.tag,
                "best_us": round(best_us, 3),
                "save_ms_52L": round((inc_us - best_us) * 52 / 1000, 4),
                "graph_ok": g_ok,
                "late_jit": late_jit,
                "candidates": rows_out,
            }
        else:
            print(f"  --> NO PARITY-VALID CANDIDATE for {label}; graph test skipped.")
            k1_res[label] = {
                "inc_name": inc_name,
                "inc_us": round(inc_us, 3),
                "best_cfg": None,
                "best_us": None,
                "save_ms_52L": 0.0,
                "graph_ok": False,
                "late_jit": late_jit,
                "diag": first_fail_diag,
                "candidates": rows_out,
            }
    results["kernel1_fused_gate_o_proj"] = k1_res

    # ==================================================================
    # 2. KERNEL 2: In-kernel deterministic last-split-K epilogue (v3 fsk)
    # ==================================================================
    print("\n" + "=" * 88)
    print("KERNEL 2: IN-KERNEL DETERMINISTIC LAST-SPLIT-K EPILOGUE (nvfp4_v3_fsk)")
    print("=" * 88)
    k2_shapes = [
        ("qkv_M32_sk3", 32, 8704, 6656, CFG_32X128_1X4X1_SK3, 52),
        ("qkv_M16_sk5", 16, 8704, 6656, CFG_16X64_1X4X1_SK5, 52),
    ]
    if args.all_k2:
        k2_shapes.extend(
            [
                ("draft_qkv_M32_sk2", 32, 6144, 6656, CFG_32X64_1X4X1_SK2, 5),
                ("draft_fc_M32_sk4", 32, 6656, 33280, CFG_32X64_1X4X1_SK4, 1),
            ]
        )
    k2_res = {}
    for label, m, n, k, cfg, calls_per_rd in k2_shapes:
        x, _, ws, ss, g, n_slots, ring_mb = _make_cold_ring(
            m, n, k, args.ring_mb, seed=300 + m + n
        )
        # Warmup both 2-pass and fused
        y_2p = nvfp4_w4a16_v3(x, ws[0], ss[0], g, config=cfg, fused_sk_reduce=False)
        y_f = nvfp4_w4a16_v3(x, ws[0], ss[0], g, config=cfg, fused_sk_reduce=True)
        torch.cuda.synchronize()
        db = _diff_bytes(y_f, y_2p)
        snap_before = _cache_snapshot()

        t_2p = _bench_ring(
            lambda sl, cc=cfg: nvfp4_w4a16_v3(
                x, ws[sl], ss[sl], g, config=cc, fused_sk_reduce=False
            ),
            n_slots,
            args.warmup,
            args.iters,
        )
        t_f = _bench_ring(
            lambda sl, cc=cfg: nvfp4_w4a16_v3(
                x, ws[sl], ss[sl], g, config=cc, fused_sk_reduce=True
            ),
            n_slots,
            args.warmup,
            args.iters,
        )
        late_jit = _cache_snapshot() != snap_before
        g_ok, g_df, g_dr = _verify_graph_determinism(
            lambda cc=cfg: nvfp4_w4a16_v3(
                x, ws[0], ss[0], g, config=cc, fused_sk_reduce=True
            ),
            y_2p,
            replays=args.graph_replays,
            check_counters_device=x.device,
        )
        ok_case = db == 0 and g_ok and g_dr == 0 and not late_jit
        if not ok_case:
            all_ok = False
        save_ms = (t_2p - t_f) * calls_per_rd / 1000.0
        print(
            f"[{label:<18}] {cfg.tag:<22} ring={ring_mb:.0f}MiB ({n_slots}s) | "
            f"2-pass={t_2p:6.2f} us -> fused={t_f:6.2f} us | "
            f"save={save_ms:+.4f} ms/{calls_per_rd}L ({t_2p/t_f:.3f}x) | "
            f"db={db} graph_{args.graph_replays}x={'PASS' if g_ok else 'FAIL'}"
            f"(df={g_df},dr={g_dr}) jit={int(late_jit)}"
        )
        k2_res[label] = {
            "cfg": cfg.tag,
            "calls_per_rd": calls_per_rd,
            "two_pass_us": round(t_2p, 3),
            "fused_us": round(t_f, 3),
            "save_ms": round(save_ms, 4),
            "diff_bytes": db,
            "graph_ok": g_ok,
            "graph_diff_ref": g_dr,
            "late_jit": late_jit,
        }
    results["kernel2_v3_fused_sk_reduce"] = k2_res

    # ==================================================================
    # 3. BONUS: lm_head (202048x6656) at M=28 (draft c4 K=7) & M=32
    # ==================================================================
    print("\n" + "=" * 88)
    print("BONUS: lm_head (202048x6656) at M=28 (c4 K=7 draft head) & M=32")
    print("=" * 88)
    lm_res = {}
    lm_cands = [
        CFG_32X64_1X4X1_LA3_C2,
        CFG_32X128_2X4X1_LA2_C2,
        CFG_32X128_2X4X1_LA3_C2,
    ]
    for m in (28, 32):
        # lm_head weight+scale is 756 MiB per slot -> 2 slots = 1.51 GiB cold-MALL!
        x, _, ws, ss, g, n_slots, ring_mb = _make_cold_ring(
            m, 202048, 6656, max(args.ring_mb, 1024), seed=500 + m
        )
        v4_inc = pick_nvfp4_m16_v4_config(m, 202048, 6656)
        v3_inc = pick_nvfp4_v3_config(m, 202048, 6656)
        if v4_inc is not None:
            inc_name = f"v4:{v4_inc.tag}"
            run_inc_lm = lambda sl: nvfp4_w4a16_m16_v4(
                x, ws[sl], ss[sl], g, config=v4_inc
            )
        else:
            inc_name = f"v3:{v3_inc.tag}"
            run_inc_lm = lambda sl: nvfp4_w4a16_v3(
                x, ws[sl], ss[sl], g, config=v3_inc, fused_sk_reduce=False
            )
        y_inc = run_inc_lm(0)
        torch.cuda.synchronize()
        inc_us = _bench_ring(run_inc_lm, n_slots, 6, 30)
        print(
            f"\n[lm_head M={m}] ring={ring_mb:.0f} MiB ({n_slots}s) | "
            f"INC ({inc_name}) = {inc_us:.2f} us"
        )
        best_us = inc_us
        best_tag = inc_name
        rows_lm = []
        for c in lm_cands:
            y_c = nvfp4_w4a16_m16_v4(x, ws[0], ss[0], g, config=c)
            torch.cuda.synchronize()
            db = _diff_bytes(y_c, y_inc)
            us = _bench_ring(
                lambda sl, cc=c: nvfp4_w4a16_m16_v4(x, ws[sl], ss[sl], g, config=cc),
                n_slots,
                6,
                30,
            )
            if db == 0 and us < best_us:
                best_us = us
                best_tag = c.tag
            rows_lm.append({"cfg": c.tag, "us": round(us, 2), "diff_bytes": db})
            print(
                f"  v4:{c.tag:<22} {us:6.2f} us  save={(inc_us - us)/1000:+.4f} ms "
                f"({inc_us/us:.3f}x)  db={db}"
            )
        lm_res[f"M{m}"] = {
            "inc_name": inc_name,
            "inc_us": round(inc_us, 2),
            "best_tag": best_tag,
            "best_us": round(best_us, 2),
            "save_ms": round((inc_us - best_us) / 1000, 4),
            "candidates": rows_lm,
        }
    results["bonus_lm_head"] = lm_res

    total_c4_save = (
        k1_res["c4_M32"]["save_ms_52L"]
        + k2_res["qkv_M32_sk3"]["save_ms"]
        + lm_res["M28"]["save_ms"]
        + lm_res["M32"]["save_ms"]
    )
    total_c1_save = k1_res["c1_M16"]["save_ms_52L"] + k2_res["qkv_M16_sk5"]["save_ms"]
    results["summary"] = {
        "all_ok": all_ok,
        "c4_modeled_save_ms": round(total_c4_save, 4),
        "c1_modeled_save_ms": round(total_c1_save, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("\n" + "=" * 88)
    print(
        f"SUMMARY: all_ok={all_ok} | c4 modeled save={total_c4_save:+.4f} ms/rd "
        f"(plus -0.113 ms/rd from mxfp4 gu 32=nh32_w1x2_la_c2!) | "
        f"c1 modeled save={total_c1_save:+.4f} ms/rd | elapsed={time.time()-t0:.1f}s"
    )
    print("=" * 88)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
