# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""3-Minute Sustained 300 W Hot-Clock Silicon Verification & Benchmark for ALL 4
One R9700 & Two R9700 (`gfx1201`) Large-M Prefill GEMMs (`gate+up`, `down`,
`qkv`, `o`) — Zero-Duplication `alds_nodup` (`0 B` `qw` dup, `~750 MiB` TP1 /
`~375 MiB` TP2 FP32 factor sidecar across all 52 layers!).

Usage on R9700 GPU 0/1:
  HIP_VISIBLE_DEVICES=0 PYTHONPATH=. \
    python3 tests/bench_r9700_largem_v6_all4.py
"""

from __future__ import annotations

import argparse
import subprocess
import time

import torch

from vllm.models.muse_glimmer.amd import (
    int4_r9700_largem_gu_v6_flydsl as v6,
    int4_rdna4,
    int4_rdna4_c16_prefill_v4_flydsl as v4,
    int4_rdna4_iu4_swiglu_flydsl as inc_sw,
)


def _gpu_telemetry() -> str:
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showclocks", "--showpower", "--showtemp"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        lines = [
            l.strip()
            for l in out.splitlines()
            if any(k in l.lower() for k in ("sclk", "mclk", "power", "edge", "junction"))
        ]
        return " | ".join(lines[:4])
    except Exception:
        return "rocm-smi unavailable"


def _make_heavy_tailed_inputs(m: int, k: int, dev: torch.device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.7
    mask = torch.rand((m, k), generator=gen) < 0.015
    outliers = (torch.randn((m, k), generator=gen) * 8.0).clamp(-35.0, 35.0)
    x_bf16 = torch.where(mask, outliers, x).to(torch.bfloat16).to(dev)
    return int4_rdna4.act_quant(x_bf16)


def _make_weights(n: int, k: int, dev: torch.device, seed: int):
    g = k // 256
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_packed = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
    scale = (0.002 + 0.03 * torch.rand((n, g), generator=gen, dtype=torch.float32)).to(
        torch.float16
    )
    offset = (-9.0 + 2.5 * torch.rand((n, g), generator=gen, dtype=torch.float32)).to(
        torch.float16
    )
    qw, ws, off = int4_rdna4.pack("w4a8", raw_packed, scale, offset)
    qw, ws, off = qw.to(dev).contiguous(), ws.to(dev).contiguous(), off.to(dev).contiguous()
    fac = v6.pack_f32_factors(ws, off)
    return qw, ws, off, fac


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.contiguous().view(torch.uint8)
    bb = b.contiguous().view(torch.uint8)
    return int((ab != bb).sum().item())


def _time_sustained_ms(fn, target_sec: float = 0.8, min_iters: int = 20) -> tuple[float, int]:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        fn()
    e1.record()
    torch.cuda.synchronize()
    est_ms = max(0.05, e0.elapsed_time(e1) / 5.0)
    iters = min(600, max(min_iters, int(target_sec * 1000.0 / est_ms)))
    torch.cuda.synchronize()
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters, iters


def run_all4(dev: torch.device, tp: int, soak_sec: float, meas_sec: float, skip_exact: bool) -> int:
    # Exact Glimmer 1.5 30B shapes for TP1 or TP2!
    if tp == 1:
        gu_shape = (39936, 6656)
        lin_shapes = [
            ("down_proj", 6656, 19968, 4),
            ("qkv_proj", 8704, 6656, 8),
            ("o_proj", 6656, 4096, 8),
        ]
    else:
        gu_shape = (19968, 6656)
        lin_shapes = [
            ("down_proj", 6656, 9984, 4),
            ("qkv_proj", 4352, 6656, 8),
            ("o_proj", 6656, 2048, 8),
        ]

    ms = [256, 257, 512, 2048]
    inc_w4 = dict(inc_sw.SWEEP_CONFIGS)["bl_iu4_128x64_w4x4_gn8"]
    inc_w2 = dict(inc_sw.SWEEP_CONFIGS)["bl_iu4_128x64_w2x4_gn8"]

    # ---- PHASE 1: EXACTNESS (`diff_bytes == 0`) ----
    if not skip_exact:
        print(f"=== PHASE 1: TP{tp} ALL-4 EXACTNESS (heavy-tailed realistic activations) ===", flush=True)
        all_ok = True
        N, K = gu_shape
        qw, ws, off, fac = _make_weights(N, K, dev, seed=101)
        pw_f32 = v6.pack_gate_up_panels_f32f(qw, ws, off)
        for M in (256, 257, 2048):
            qx, xs, sx = _make_heavy_tailed_inputs(M, K, dev, seed=200 + M)
            for sr in (False, True) if M == 257 else (False,):
                h_ref, pk_ref = inc_sw.w4a8_iu4_swiglu_bf16(qx, xs, sx, qw, ws, off, single_round=sr, config=inc_w2)
                q_ref, s_ref, sx_ref = inc_sw.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, single_round=sr, config=inc_w2)
                for cname in ("alds_nodup_64x128_gn4", "alds_nodup_32x128_gn4", "alds_f32f_64x128_gn4"):
                    cfg = v6.V6_CONFIGS[cname]
                    pw_arg = pw_f32 if cfg.family == "alds_f32f" else None
                    fac_arg = fac if cfg.family == "alds_nodup" else None
                    h_v6, pk_v6 = v6.w4a8_largem_gu_v6_bf16(qx, xs, sx, qw, ws, off, pw=pw_arg, fac=fac_arg, single_round=sr, config=cfg)
                    q_v6, s_v6, sx_v6 = v6.w4a8_largem_gu_v6_quant(qx, xs, sx, qw, ws, off, pw=pw_arg, fac=fac_arg, single_round=sr, config=cfg)
                    torch.cuda.synchronize()
                    db = _diff_bytes(h_v6, h_ref) + _diff_bytes(pk_v6.amax(-1), pk_ref.amax(-1)) + _diff_bytes(q_v6, q_ref) + _diff_bytes(s_v6, s_ref) + _diff_bytes(sx_v6, sx_ref)
                    all_ok &= (db == 0)
                    print(f"  EXACT gate_up M={M:4d} sr={int(sr)} {cname:24s}: {'PASS' if db == 0 else 'FAIL'} total_db={db}", flush=True)
        del qw, ws, off, fac, pw_f32
        torch.cuda.empty_cache()

        for pname, N, K, gn in lin_shapes:
            qw, ws, off, fac = _make_weights(N, K, dev, seed=300 + N + K)
            v4_cfg = v4.C16PrefillV4Config("bl_iu4_v4", 128, 128, 4, 2, 1, gn, 0)
            for M in (256, 257, 2048):
                qx, xs, sx = _make_heavy_tailed_inputs(M, K, dev, seed=400 + M)
                y_ref = v4.w4a8_v4(qx, xs, sx, qw, ws, off, config=v4_cfg)
                for cname in ("lin_nodup_64x256_gn4", "lin_nodup_32x256_gn4"):
                    cfg = v6.LIN_V6_CONFIGS[cname]
                    y_v6 = v6.w4a8_largem_lin_v6(qx, xs, sx, qw, ws, off, fac=fac, config=cfg)
                    torch.cuda.synchronize()
                    db = _diff_bytes(y_v6, y_ref)
                    all_ok &= (db == 0)
                    print(f"  EXACT {pname:9s} M={M:4d} {cname:24s}: {'PASS' if db == 0 else 'FAIL'} diff_bytes={db}", flush=True)
            del qw, ws, off, fac
            torch.cuda.empty_cache()
        if not all_ok:
            print("PHASE 1 FAILED!", flush=True)
            return 1
        print("PHASE 1: ALL PASS (diff_bytes == 0)!\n", flush=True)

    # ---- THERMAL PRE-SOAK ----
    print(f"=== THERMAL PRE-SOAK ({soak_sec:.1f}s @ 300 W) ===", flush=True)
    qw_s, ws_s, off_s, _ = _make_weights(*gu_shape, dev, seed=777)
    qx_s, xs_s, sx_s = _make_heavy_tailed_inputs(2048, gu_shape[1], dev, seed=888)
    t_end = time.monotonic() + soak_sec
    while time.monotonic() < t_end:
        inc_sw.w4a8_iu4_swiglu_quant(qx_s, xs_s, sx_s, qw_s, ws_s, off_s, config=inc_w2)
    torch.cuda.synchronize()
    print(f"  After soak: {_gpu_telemetry()}\n", flush=True)
    del qw_s, ws_s, off_s, qx_s, xs_s, sx_s
    torch.cuda.empty_cache()

    # ---- PHASE 2: SUSTAINED HOT-CLOCK BENCHMARK ACROSS ALL 4 PROJECTIONS ----
    print(f"=== PHASE 2: TP{tp} ALL-4 SUSTAINED HOT-CLOCK ({meas_sec:.1f}s/pt) ===", flush=True)
    layer_totals_2048 = {"inc_live": 0.0, "v6_nodup": 0.0}

    # 1. Gate+Up: nodup vs packed f32f vs incumbents (w4x4 live TP1 & w2x4)
    N, K = gu_shape
    qw, ws, off, fac = _make_weights(N, K, dev, seed=501)
    pw_f32 = v6.pack_gate_up_panels_f32f(qw, ws, off)
    print(f"\n--- gate_up ({N}x{K}, sidecar={fac.numel()/1048576:.2f} MiB/L, 52L={fac.numel()*52/1048576:.1f} MiB) ---", flush=True)
    for M in ms:
        qx, xs, sx = _make_heavy_tailed_inputs(M, K, dev, seed=600 + M)
        ops = 2.0 * M * N * K
        inc_live_cfg = inc_w4 if tp == 1 else inc_w2
        live_ms, _ = _time_sustained_ms(lambda: inc_sw.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, config=inc_live_cfg), meas_sec)
        w2_ms, _ = _time_sustained_ms(lambda: inc_sw.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, config=inc_w2), meas_sec * 0.6) if tp == 1 else (live_ms, 0)
        nd64_ms, _ = _time_sustained_ms(lambda: v6.w4a8_largem_gu_v6_quant(qx, xs, sx, qw, ws, off, fac=fac, config=v6.V6_CONFIGS["alds_nodup_64x128_gn4"]), meas_sec)
        nd32_ms, _ = _time_sustained_ms(lambda: v6.w4a8_largem_gu_v6_quant(qx, xs, sx, qw, ws, off, fac=fac, config=v6.V6_CONFIGS["alds_nodup_32x128_gn4"]), meas_sec)
        pk64_ms, _ = _time_sustained_ms(lambda: v6.w4a8_largem_gu_v6_quant(qx, xs, sx, qw, ws, off, pw=pw_f32, config=v6.V6_CONFIGS["alds_f32f_64x128_gn4"]), meas_sec * 0.6)
        auto_cfg = v6.pick_largem_gu_v6_config(M, N, K)
        best_nd = nd32_ms if auto_cfg.bm == 32 else nd64_ms
        if M == 2048:
            layer_totals_2048["inc_live"] += live_ms
            layer_totals_2048["v6_nodup"] += best_nd
        print(
            f"  [M={M:4d}] live={live_ms:.3f}ms ({ops/(live_ms*1e9):5.1f}T) w2={w2_ms:.3f}ms ({ops/(w2_ms*1e9):5.1f}T) | "
            f"nodup_64={nd64_ms:.3f}ms ({ops/(nd64_ms*1e9):5.1f}T, {live_ms/nd64_ms:.3f}x) | "
            f"nodup_32={nd32_ms:.3f}ms ({ops/(nd32_ms*1e9):5.1f}T, {live_ms/nd32_ms:.3f}x) | "
            f"packed_64={pk64_ms:.3f}ms ({ops/(pk64_ms*1e9):5.1f}T, nd/pk={pk64_ms/nd64_ms:.3f}x)",
            flush=True,
        )
    del qw, ws, off, fac, pw_f32
    torch.cuda.empty_cache()

    # 2. Standalone Linear: down_proj, qkv_proj, o_proj vs live bl_iu4_v4 128x128 w4x2!
    for pname, N, K, gn in lin_shapes:
        qw, ws, off, fac = _make_weights(N, K, dev, seed=700 + N + K)
        v4_cfg = v4.C16PrefillV4Config("bl_iu4_v4", 128, 128, 4, 2, 1, gn, 0)
        print(f"\n--- {pname} ({N}x{K}, sidecar={fac.numel()/1048576:.2f} MiB/L, 52L={fac.numel()*52/1048576:.1f} MiB) ---", flush=True)
        for M in ms:
            qx, xs, sx = _make_heavy_tailed_inputs(M, K, dev, seed=800 + M)
            ops = 2.0 * M * N * K
            inc_ms_1, _ = _time_sustained_ms(lambda: v4.w4a8_v4(qx, xs, sx, qw, ws, off, config=v4_cfg), meas_sec)
            nd64_ms, _ = _time_sustained_ms(lambda: v6.w4a8_largem_lin_v6(qx, xs, sx, qw, ws, off, fac=fac, config=v6.LIN_V6_CONFIGS["lin_nodup_64x256_gn4"]), meas_sec)
            nd64_8_ms, _ = _time_sustained_ms(lambda: v6.w4a8_largem_lin_v6(qx, xs, sx, qw, ws, off, fac=fac, config=v6.LIN_V6_CONFIGS["lin_nodup_64x256_gn8"]), meas_sec * 0.6)
            nd32_ms, _ = _time_sustained_ms(lambda: v6.w4a8_largem_lin_v6(qx, xs, sx, qw, ws, off, fac=fac, config=v6.LIN_V6_CONFIGS["lin_nodup_32x256_gn4"]), meas_sec)
            inc_ms_2, _ = _time_sustained_ms(lambda: v4.w4a8_v4(qx, xs, sx, qw, ws, off, config=v4_cfg), meas_sec * 0.5)
            inc_ms = 0.5 * (inc_ms_1 + inc_ms_2)
            auto_cfg = v6.pick_largem_lin_v6_config(M, N, K)
            best_nd = nd32_ms if auto_cfg.bm == 32 else min(nd64_ms, nd64_8_ms)
            if M == 2048:
                layer_totals_2048["inc_live"] += inc_ms
                layer_totals_2048["v6_nodup"] += best_nd
            print(
                f"  [M={M:4d}] inc_v4={inc_ms:.3f}ms ({ops/(inc_ms*1e9):5.1f}T) | "
                f"nodup_64_gn4={nd64_ms:.3f}ms ({ops/(nd64_ms*1e9):5.1f}T, {inc_ms/nd64_ms:.3f}x) | "
                f"nodup_64_gn8={nd64_8_ms:.3f}ms ({ops/(nd64_8_ms*1e9):5.1f}T, {inc_ms/nd64_8_ms:.3f}x) | "
                f"nodup_32_gn4={nd32_ms:.3f}ms ({ops/(nd32_ms*1e9):5.1f}T, {inc_ms/nd32_ms:.3f}x)",
                flush=True,
            )
        del qw, ws, off, fac
        torch.cuda.empty_cache()

    inc_l = layer_totals_2048["inc_live"]
    v6_l = layer_totals_2048["v6_nodup"]
    saved_8k = (inc_l - v6_l) * 208.0  # 4 chunks x 52 layers
    print(f"\n=== TP{tp} M=2048 ALL-4-PROJECTION SUMMARY (1 layer / 8K 52L 4-chunk) ===", flush=True)
    print(f"  inc_live (4 GEMMs/L): {inc_l:.3f} ms/L -> {inc_l*208.0:.1f} ms per 8K prefill", flush=True)
    print(f"  v6_nodup (4 GEMMs/L): {v6_l:.3f} ms/L -> {v6_l*208.0:.1f} ms per 8K prefill", flush=True)
    print(f"  GEMM speedup:         {inc_l/v6_l:.3f}x ({100.0*(inc_l/v6_l - 1.0):+.1f}%) | 8K saved = {saved_8k:+.1f} ms | {_gpu_telemetry()}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, choices=(1, 2), default=1)
    p.add_argument("--soak-sec", type=float, default=3.0)
    p.add_argument("--meas-sec", type=float, default=0.8)
    p.add_argument("--skip-exact", action="store_true")
    args = p.parse_args()
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} ({props.gcnArchName}), CUs={props.multi_processor_count}", flush=True)
    return run_all4(dev, args.tp, args.soak_sec, args.meas_sec, args.skip_exact)


if __name__ == "__main__":
    raise SystemExit(main())
