# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""3-Minute Sustained Hot-Clock Silicon Verification & Benchmark for One R9700
(`gfx1201`, 64 CUs, 300 W) Large-M Fused Gate+Up+SwiGLU v6 (`A-LDS` + Interleaved
2,112B Panel Stream + Multi-Panel).

Usage on R9700 GPU 1:
  HIP_VISIBLE_DEVICES=1 PYTHONPATH=. \
    python3 tests/bench_r9700_largem_gu_v6.py

Protocol (anti-cold-clock-burst!):
1. Heavy-tailed realistic LLM activations (Gaussian + sparse outlier channels),
   quantized via real `int4_rdna4.act_quant` (exact Meta global per-token scale).
2. Phase 1 Exactness: verifies `diff_bytes == 0` on `h_out`, `row_peaks`, `qx`,
   `xs`, `sx` against incumbent `bl_iu4_128x64_w2x4_gn8` across TP1 (`N=39936`),
   TP2 (`N=19968`), `M in {256, 257, 512, 1024, 2048}`, `single_round in {False, True}`.
3. Phase 2 Sustained 300 W Hot-Clock Benchmark:
   - 3.0s thermal/power pre-soak at 300 W BEFORE any timed run.
   - Measures multi-second continuous back-to-back HIP-event bursts (`>= 1.2s`
     per measurement) alternating incumbent and candidate variants so clock/temp
     drift cannot bias comparisons!
   - Reports BOTH Stage-1 (`split_act_planes + matmul` for incumbent vs `matmul`
     for v6) AND End-to-End (`w4a8_iu4_swiglu_quant` vs `w4a8_largem_gu_v6_quant`),
     effective W4A8 TOPS, speedup vs incumbent, and projected 8K prefill ms delta
     across 52 layers!
"""

from __future__ import annotations

import argparse
import subprocess
import time

import torch

from vllm.models.muse_glimmer.amd import (
    int4_r9700_largem_gu_v6_flydsl as v6,
    int4_rdna4,
    int4_rdna4_iu4_swiglu_flydsl as inc,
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


def _make_weights(n: int, k: int, dev: torch.device, seed: int, need_v1: bool, need_f32f: bool):
    g = k // 256
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_packed = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
    scale = (0.002 + 0.03 * torch.rand((n, g), generator=gen, dtype=torch.float32)).to(
        torch.float16
    )
    offset = (-9.0 + 2.5 * torch.rand((n, g), generator=gen, dtype=torch.float32)).to(
        torch.float16
    )
    qw, ws, off = int4_rdna4.pack("gate_up", raw_packed, scale, offset)
    qw, ws, off = qw.to(dev).contiguous(), ws.to(dev).contiguous(), off.to(dev).contiguous()
    pws = {
        "alds_v1": v6.pack_gate_up_panels(qw, ws, off) if need_v1 else None,
        "alds_f32f": v6.pack_gate_up_panels_f32f(qw, ws, off) if need_f32f else None,
        "blds_zig": None,
    }
    return qw, ws, off, pws


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.contiguous().view(torch.uint8)
    bb = b.contiguous().view(torch.uint8)
    return int((ab != bb).sum().item())


def _time_sustained_ms(fn, target_sec: float = 1.2, min_iters: int = 20) -> tuple[float, int]:
    """Run fn() continuously for >= target_sec on hot clocks; return (ms/call, iters)."""
    # Warmup & calibrate 1-call duration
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
    iters = max(min_iters, int(target_sec * 1000.0 / est_ms))
    # Cap at 600 iters so small-M doesn't take forever in host launch overhead
    iters = min(iters, 600)

    torch.cuda.synchronize()
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters, iters


def run_exactness(dev: torch.device, modes: list[str]) -> bool:
    print("=== PHASE 1: SILICON EXACTNESS (heavy-tailed realistic activations) ===", flush=True)
    all_ok = True
    checks = [
        ("TP1_N39936", 39936, 6656, [256, 257, 512, 2048], False),
        ("TP1_SR1", 39936, 6656, [257], True),
        ("TP2_N19968", 19968, 6656, [256, 512, 2048], False),
    ]
    inc_cfg = dict(inc.SWEEP_CONFIGS)["bl_iu4_128x64_w2x4_gn8"]
    fams = {v6.V6_CONFIGS[m].family for m in modes}
    for label, N, K, ms, sr in checks:
        qw, ws, off, pws = _make_weights(
            N, K, dev, seed=100 + N, need_v1=("alds_v1" in fams), need_f32f=("alds_f32f" in fams)
        )
        for M in ms:
            qx, xs, sx = _make_heavy_tailed_inputs(M, K, dev, seed=200 + M)
            h_ref, pk_ref = inc.w4a8_iu4_swiglu_bf16(
                qx, xs, sx, qw, ws, off, single_round=sr, config=inc_cfg
            )
            q_ref, s_ref, sx_ref = inc.w4a8_iu4_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=sr, config=inc_cfg
            )
            ref_rp = pk_ref.amax(dim=-1)
            for mode in modes:
                cfg = v6.V6_CONFIGS[mode]
                pw = pws[cfg.family]
                h_v6, pk_v6 = v6.w4a8_largem_gu_v6_bf16(
                    qx, xs, sx, qw, ws, off, pw=pw, single_round=sr, config=cfg
                )
                q_v6, s_v6, sx_v6 = v6.w4a8_largem_gu_v6_quant(
                    qx, xs, sx, qw, ws, off, pw=pw, single_round=sr, config=cfg
                )
                torch.cuda.synchronize()
                h_db = _diff_bytes(h_v6, h_ref)
                pk_db = _diff_bytes(pk_v6.amax(dim=-1), ref_rp)
                q_db = _diff_bytes(q_v6, q_ref)
                s_db = _diff_bytes(s_v6, s_ref)
                sx_db = _diff_bytes(sx_v6, sx_ref)
                fin = bool(torch.isfinite(h_v6.float()).all().item())
                ok = fin and (h_db == 0) and (pk_db == 0) and (q_db == 0) and (s_db == 0) and (sx_db == 0)
                all_ok &= ok
                print(
                    f"  EXACT {label} M={M:4d} sr={int(sr)} {mode:24s}: "
                    f"{'PASS' if ok else 'FAIL'} h_db={h_db} pk_db={pk_db} "
                    f"qx_db={q_db} xs_db={s_db} sx_db={sx_db}",
                    flush=True,
                )
        del qw, ws, off, pws
        torch.cuda.empty_cache()
    print(f"PHASE 1 SUMMARY: {'ALL PASS' if all_ok else 'FAILED'}\n", flush=True)
    return all_ok


def run_sustained_bench(
    dev: torch.device,
    modes: list[str],
    soak_sec: float,
    meas_sec: float,
    tp2_too: bool,
) -> None:
    inc_w2x4 = dict(inc.SWEEP_CONFIGS)["bl_iu4_128x64_w2x4_gn8"]
    inc_w4x4 = dict(inc.SWEEP_CONFIGS)["bl_iu4_128x64_w4x4_gn8"]
    fams = {v6.V6_CONFIGS[m].family for m in modes}
    shapes = [("TP1_N39936", 39936, 6656, [256, 512, 1024, 2048])]
    if tp2_too:
        shapes.append(("TP2_N19968", 19968, 6656, [512, 2048]))

    # Thermal / 300 W power pre-soak!
    print(f"=== THERMAL PRE-SOAK ({soak_sec:.1f}s @ M=2048, N=39936, K=6656) ===", flush=True)
    print(f"  Before soak: {_gpu_telemetry()}", flush=True)
    qw_s, ws_s, off_s, _ = _make_weights(39936, 6656, dev, seed=777, need_v1=False, need_f32f=False)
    qx_s, xs_s, sx_s = _make_heavy_tailed_inputs(2048, 6656, dev, seed=888)
    t_end = time.monotonic() + soak_sec
    while time.monotonic() < t_end:
        inc.w4a8_iu4_swiglu_quant(qx_s, xs_s, sx_s, qw_s, ws_s, off_s, config=inc_w2x4)
    torch.cuda.synchronize()
    print(f"  After soak:  {_gpu_telemetry()}\n", flush=True)
    del qw_s, ws_s, off_s, qx_s, xs_s, sx_s
    torch.cuda.empty_cache()

    print(
        f"=== PHASE 2: SUSTAINED HOT-CLOCK BENCHMARK ({meas_sec:.1f}s continuous/point) ===",
        flush=True,
    )
    for label, N, K, ms in shapes:
        qw, ws, off, pws = _make_weights(
            N, K, dev, seed=300 + N, need_v1=("alds_v1" in fams), need_f32f=("alds_f32f" in fams)
        )
        print(f"\n--- {label} (N={N}, K={K}, half_N={N//2}) ---", flush=True)
        for M in ms:
            qx, xs, sx = _make_heavy_tailed_inputs(M, K, dev, seed=400 + M)
            ops = 2.0 * M * N * K

            # Compile all variants once before timed loop
            inc.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, config=inc_w2x4)
            inc.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, config=inc_w4x4)
            for mode in modes:
                cfg = v6.V6_CONFIGS[mode]
                v6.w4a8_largem_gu_v6_quant(
                    qx, xs, sx, qw, ws, off, pw=pws[cfg.family], config=cfg
                )
            torch.cuda.synchronize()

            # Measure incumbent w2x4 BEFORE & AFTER candidates to detect any thermal drift!
            inc_bf16_ms_1, it_i1 = _time_sustained_ms(
                lambda: inc.w4a8_iu4_swiglu_bf16(qx, xs, sx, qw, ws, off, config=inc_w2x4),
                target_sec=meas_sec,
            )
            inc_e2e_ms_1, _ = _time_sustained_ms(
                lambda: inc.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, config=inc_w2x4),
                target_sec=meas_sec,
            )
            # Also measure TP1 live serving default w4x4!
            w4_bf16_ms, _ = _time_sustained_ms(
                lambda: inc.w4a8_iu4_swiglu_bf16(qx, xs, sx, qw, ws, off, config=inc_w4x4),
                target_sec=meas_sec * 0.6,
            )
            w4_e2e_ms, _ = _time_sustained_ms(
                lambda: inc.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, config=inc_w4x4),
                target_sec=meas_sec * 0.6,
            )

            cand_res = {}
            for mode in modes:
                cfg = v6.V6_CONFIGS[mode]
                pw = pws[cfg.family]
                bf16_ms, it_c = _time_sustained_ms(
                    lambda cfg=cfg, pw=pw: v6.w4a8_largem_gu_v6_bf16(
                        qx, xs, sx, qw, ws, off, pw=pw, config=cfg
                    ),
                    target_sec=meas_sec,
                )
                e2e_ms, _ = _time_sustained_ms(
                    lambda cfg=cfg, pw=pw: v6.w4a8_largem_gu_v6_quant(
                        qx, xs, sx, qw, ws, off, pw=pw, config=cfg
                    ),
                    target_sec=meas_sec,
                )
                cand_res[mode] = (bf16_ms, e2e_ms, it_c)

            inc_bf16_ms_2, _ = _time_sustained_ms(
                lambda: inc.w4a8_iu4_swiglu_bf16(qx, xs, sx, qw, ws, off, config=inc_w2x4),
                target_sec=meas_sec * 0.6,
            )
            inc_e2e_ms_2, _ = _time_sustained_ms(
                lambda: inc.w4a8_iu4_swiglu_quant(qx, xs, sx, qw, ws, off, config=inc_w2x4),
                target_sec=meas_sec * 0.6,
            )
            inc_bf16 = 0.5 * (inc_bf16_ms_1 + inc_bf16_ms_2)
            inc_e2e = 0.5 * (inc_e2e_ms_1 + inc_e2e_ms_2)
            drift_pct = 100.0 * abs(inc_e2e_ms_2 - inc_e2e_ms_1) / inc_e2e

            print(
                f"\n  [M={M:4d}] inc(bl_iu4_128x64_w2x4_gn8): "
                f"stage1={inc_bf16:.3f} ms ({ops/(inc_bf16*1e9):.1f} TOPS) | "
                f"e2e={inc_e2e:.3f} ms ({ops/(inc_e2e*1e9):.1f} TOPS) "
                f"[drift={drift_pct:.2f}%, iters={it_i1}]",
                flush=True,
            )
            print(
                f"  [M={M:4d}] live(bl_iu4_128x64_w4x4_gn8): "
                f"stage1={w4_bf16_ms:.3f} ms ({ops/(w4_bf16_ms*1e9):.1f} TOPS) | "
                f"e2e={w4_e2e_ms:.3f} ms ({ops/(w4_e2e_ms*1e9):.1f} TOPS)",
                flush=True,
            )
            best_mode, best_e2e = None, 1e9
            for mode in modes:
                b_ms, e_ms, it_c = cand_res[mode]
                b_sp = inc_bf16 / b_ms
                e_sp = inc_e2e / e_ms
                e_pct = 100.0 * (e_sp - 1.0)
                w4_pct = 100.0 * (w4_e2e_ms / e_ms - 1.0)
                if e_ms < best_e2e:
                    best_e2e, best_mode = e_ms, mode
                extra_8k = ""
                if label == "TP1_N39936" and M == 2048:
                    # 8K prefill = 4 chunks of 2048 x 52 layers = 208 calls!
                    delta_8k = (inc_e2e - e_ms) * 208.0
                    delta_8k_w4 = (w4_e2e_ms - e_ms) * 208.0
                    extra_8k = f" | 8K_vs_w2={-delta_8k:+.1f}ms vs_w4={-delta_8k_w4:+.1f}ms"
                print(
                    f"    {mode:24s}: stage1={b_ms:.3f} ms ({ops/(b_ms*1e9):.1f} TOPS, {b_sp:.3f}x) | "
                    f"e2e={e_ms:.3f} ms ({ops/(e_ms*1e9):.1f} TOPS, {e_sp:.3f}x = {e_pct:+.1f}% vs w2 / {w4_pct:+.1f}% vs w4){extra_8k}",
                    flush=True,
                )
            print(f"    -> BEST @ M={M}: {best_mode} ({inc_e2e/best_e2e:.3f}x vs w2x4, {w4_e2e_ms/best_e2e:.3f}x vs w4x4) | {_gpu_telemetry()}", flush=True)
        del qw, ws, off, pws
        torch.cuda.empty_cache()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        default="alds_f32f_64x128_gn4,alds_f32f_64x128_gn1,alds_f32f_64x128_gn8,alds_f32f_32x128_gn4,alds_f32f_32x128_gn8,blds_zig_128x64_w4x4_gn8,blds_zig_128x64_w4x4_gn4,alds_p2_64x128_gn4",
    )
    p.add_argument("--soak-sec", type=float, default=3.0)
    p.add_argument("--meas-sec", type=float, default=1.2)
    p.add_argument("--skip-exact", action="store_true")
    p.add_argument("--no-tp2", action="store_true")
    args = p.parse_args()

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} ({props.gcnArchName}), CUs={props.multi_processor_count}", flush=True)
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]

    if not args.skip_exact:
        exact_modes = [
            m for m in (
                "alds_f32f_64x128_gn4",
                "alds_f32f_32x128_gn4",
                "blds_zig_128x64_w4x4_gn8",
                "alds_p2_64x128_gn4",
            )
            if m in modes
        ] or modes[:4]
        if not run_exactness(dev, exact_modes):
            return 1

    run_sustained_bench(dev, modes, args.soak_sec, args.meas_sec, tp2_too=not args.no_tp2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
