# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""30-second COLD-MALL Strix Halo (`gfx1151`, 40 CUs, 32 MB MALL)
silicon head-to-head benchmark for `STRIX_PREFILL_W4A8_V1` (Design 1 `iu8` vs
Design 2 `iu4`) against the EXACT live `rc1-train7` `strix` preset across
`M in {512, 1024, 1377, 2048}` and ALL 4 target prefill shapes (`gu` full fused
SwiGLU+quant, `down`, `qkv`, `o`)!

Enforces true cold-MALL discipline:
- Applies live `presets.apply_glimmer_preset("strix")` BEFORE importing kernels.
- Runs a 3-second hot-clock GPU soak before timing.
- Rotates across independent weight slots totaling >= 112 MB (> 3.5x 32 MB MALL).
- Checks literal `diff_bytes == 0` against live `rc1-train7` `strix` incumbent
  and `0` late JIT on every candidate!

Usage (on Strix Halo inside serving venv):
  python3 tests/models/muse_glimmer/bench_strix_prefill_w4a8_v1_silicon.py
  python3 tests/models/muse_glimmer/bench_strix_prefill_w4a8_v1_silicon.py \
      --m 512 1024 1377 2048
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from vllm.models.muse_glimmer.amd import presets

presets.apply_glimmer_preset("strix")

from vllm.models.muse_glimmer.amd import int4_rdna3  # noqa: E402
from vllm.models.muse_glimmer.amd.fuse_mlp import fused_silu_and_mul_int8_quant  # noqa: E402
from vllm.models.muse_glimmer.amd.int4_strix_prefill_w4a8_v1_flydsl import (  # noqa: E402
    STRIX_PREFILL_SWIGLU_CANDIDATES,
    STRIX_PREFILL_W4A8_CANDIDATES,
    get_compile_count,
    strix_prefill_swiglu_quant,
    strix_prefill_w4a8,
)
from vllm.models.muse_glimmer.amd.int4_strix_swiglu_v2_flydsl import (  # noqa: E402
    pinned_swiglu_enabled,
    pinned_swiglu_quant,
)


def _hot_clock_soak(device: torch.device, seconds: float = 3.0) -> None:
    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        _ = a @ b
    torch.accelerator.synchronize()
    del a, b


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
        .sum()
        .item()
    )


def _time_ring(fn_slot, n_slots: int, *, warmup: int = 3, iters: int = 12) -> float:
    for i in range(warmup):
        fn_slot(i % n_slots)
    torch.accelerator.synchronize()
    eff_iters = max(iters, min(n_slots, 24))
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for i in range(eff_iters):
        fn_slot((warmup + i) % n_slots)
    ev1.record()
    torch.accelerator.synchronize()
    return ev0.elapsed_time(ev1) / eff_iters  # ms/call


def _make_weights_ring(n: int, k: int, ring_mb: int, device: torch.device, seed: int):
    groups = k // 256
    w_bytes = n * (k // 2) + n * groups * 4
    slots = max(2, math.ceil((ring_mb * 1024 * 1024) / w_bytes))
    ring = []
    for s in range(slots):
        g = torch.Generator(device="cpu").manual_seed(seed + s * 17)
        qw_raw = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
        ws = (torch.randn((n, groups), generator=g) * 0.04 + 0.08).to(torch.float16)
        off = (torch.randn((n, groups), generator=g) * 2.0 - 7.5).to(torch.float16)
        qw_p, ws_p, off_p = int4_rdna3.pack("w4a8", qw_raw, ws, off)
        ring.append((qw_p.to(device), ws_p.to(device), off_p.to(device)))
    return ring, slots * w_bytes / 1e6


def _make_x(m: int, k: int, device: torch.device, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.4
    spikes = (torch.rand((m, k), generator=g) < 0.015).to(torch.float32)
    x = (
        (x + spikes * (torch.randn((m, k), generator=g) * 2.5))
        .to(torch.bfloat16)
        .to(device)
    )
    return int4_rdna3.act_quant(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="+", default=[512, 1024, 1377, 2048])
    ap.add_argument("--ring-mb", type=int, default=112)
    args = ap.parse_args()

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(
        f"Device: {props.name} ({getattr(props, 'gcnArchName', '')}), "
        f"CUs={props.multi_processor_count}"
    )
    print("Running 3.0s hot-clock soak...")
    _hot_clock_soak(device, 3.0)
    t0 = time.time()

    shapes = [
        ("gu", 39936, 6656, 52, True),
        ("down", 6656, 19968, 52, False),
        ("qkv", 8704, 6656, 52, False),
        ("o", 6656, 4096, 52, False),
    ]
    rec_pins: list[str] = []
    totals_by_m: dict[int, list[float]] = {m: [0.0, 0.0] for m in args.m}

    for tag, n, k, layers, is_gu in shapes:
        ring, ring_mb_actual = _make_weights_ring(
            n, k, args.ring_mb, device, seed=100 + n
        )
        slots = len(ring)
        for m in args.m:
            qx, xs, sx = _make_x(m, k, device, seed=500 + m + n)
            flops = 2.0 * m * n * k

            # Exact live `rc1-train7` `strix` incumbent!
            if is_gu:

                def _run_inc(s, m=m, qx=qx, ring=ring, sx=sx, xs=xs):
                    qw, ws, off = ring[s]
                    if pinned_swiglu_enabled(m):
                        return pinned_swiglu_quant(qx, xs, sx, qw, ws, off)
                    gu_out = int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)
                    return tuple(fused_silu_and_mul_int8_quant(gu_out, "flydsl"))

                inc_label = (
                    "INC_strix_pinned"
                    if pinned_swiglu_enabled(m)
                    else "INC_strix_UNFUSED"
                )
            else:

                def _run_inc(s, qx=qx, ring=ring, sx=sx, xs=xs):
                    qw, ws, off = ring[s]
                    return int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)

                inc_label = "INC_strix_live"

            ref_out = _run_inc(0)
            torch.accelerator.synchronize()
            ms_inc = _time_ring(_run_inc, slots)
            print(
                f"\n=== STRIX PREFILL `{tag}` ({n}x{k} x{layers}) M={m} "
                f"[cold ring={slots} slots = {ring_mb_actual:.1f} MB] ==="
            )
            print(
                f"  {inc_label:36s}: {ms_inc * 1e3:8.1f} us | "
                f"{flops / (ms_inc * 1e9):5.1f} TOPS | "
                f"{ms_inc * layers:7.2f} ms/52L"
            )

            cands = (
                STRIX_PREFILL_SWIGLU_CANDIDATES
                if is_gu
                else STRIX_PREFILL_W4A8_CANDIDATES
            )
            best_name, best_ms = "off", ms_inc
            for cname, cfg in cands.items():
                if is_gu:
                    got = strix_prefill_swiglu_quant(qx, xs, sx, *ring[0], config=cfg)
                    torch.accelerator.synchronize()
                    db = sum(_diff_bytes(a, b) for a, b in zip(got, ref_out))
                    c0 = get_compile_count()
                    ms = _time_ring(
                        lambda s, cfg=cfg, qx=qx, ring=ring, sx=sx, xs=xs: (
                            strix_prefill_swiglu_quant(qx, xs, sx, *ring[s], config=cfg)
                        ),
                        slots,
                    )
                else:
                    got = strix_prefill_w4a8(qx, xs, sx, *ring[0], config=cfg)
                    torch.accelerator.synchronize()
                    db = _diff_bytes(got, ref_out)
                    c0 = get_compile_count()
                    ms = _time_ring(
                        lambda s, cfg=cfg, qx=qx, ring=ring, sx=sx, xs=xs: (
                            strix_prefill_w4a8(qx, xs, sx, *ring[s], config=cfg)
                        ),
                        slots,
                    )
                jit = get_compile_count() - c0
                assert db == 0, f"EXACTNESS FAIL {tag} M={m} {cname}: diff_bytes={db}"
                assert jit == 0, f"LATE JIT FAIL {tag} M={m} {cname}: jit={jit}"
                mark = ""
                if ms < best_ms:
                    best_ms = ms
                    best_name = cname
                    mark = " <-- BEST"
                delta = (ms - ms_inc) * layers
                print(
                    f"  {cname:36s}: {ms * 1e3:8.1f} us | "
                    f"{flops / (ms * 1e9):5.1f} TOPS | "
                    f"{ms * layers:7.2f} ms/52L "
                    f"({delta:+7.2f} ms, {ms_inc / ms:5.2f}x) "
                    f"db={db} jit={jit}{mark}"
                )
            totals_by_m[m][0] += ms_inc * layers
            totals_by_m[m][1] += best_ms * layers
            rec_pins.append(f"{tag}:{m}={best_name}")
        ring.clear()
        torch.accelerator.empty_cache()

    print(
        "\n=== SUMMARY: 52-LAYER TARGET PREFILL GEMM TIME (ms/chunk)"
        " vs LIVE `strix` ==="
    )
    for m in args.m:
        inc_t, best_t = totals_by_m[m]
        print(
            f"  M={m:4d}: {inc_t:8.2f} -> {best_t:8.2f} ms/chunk "
            f"({best_t - inc_t:+8.2f} ms, {inc_t / best_t:.3f}x)"
        )
    print(f"RECOMMENDED_SPEC={','.join(rec_pins)}")
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
