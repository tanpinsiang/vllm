# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""25-second R9700 (`gfx1201`) hot-clock silicon sweep for `R9700_MIDM_V1` vs
the **EXACT LIVE `rc1-train7` `r9700_tp1` AND `r9700_tp2` presets** across
`M in {32, 48, 64, 96, 128, 192}` (`4u/8u/16u/32u` decode batch sizes!):

  - Applies the EXACT live `VLLM_ROCM_GLIMMER_PRESET=r9700_tp1|r9700_tp2`
    preset BEFORE importing vLLM modules so the incumbent runs the exact live
    serving stack (`C16_PREFILL_V4` -> `IU4_SWIGLU_V3` -> `W4A8_V3` ->
    `PIPELINED_M16` -> `K3_V2` -> `FAST_LARGEM` -> `BASE_STAGED_V1`, plus
    1-launch P2P scale loopback on TP2 `M <= 128`!).
  - Runs a 5-second sustained hot-clock thermal pre-soak before timing.
  - Verifies literal `diff_bytes == 0`, `LATE_JIT == 0`, 50x HIP-graph replay
    on every winner, TOPS, GB/s, per-52L round ms delta, and prints the exact
    `RECOMMENDED_SPEC=...`.

Usage (on R9700 inside serving container):
  python3 tests/models/muse_glimmer/bench_r9700_midm_v1_silicon.py --tp 1
  python3 tests/models/muse_glimmer/bench_r9700_midm_v1_silicon.py --tp 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def _parse_early_tp() -> int:
    for i, a in enumerate(sys.argv[1:]):
        if a == "--tp" and i + 2 <= len(sys.argv[1:]):
            return int(sys.argv[i + 2])
        if a.startswith("--tp="):
            return int(a.split("=", 1)[1])
    return 1


_TP = _parse_early_tp()
os.environ["VLLM_ROCM_GLIMMER_PRESET"] = f"r9700_tp{_TP}"
os.environ["VLLM_ROCM_GLIMMER_R9700_MIDM_V1"] = "0"

from vllm.models.muse_glimmer.amd.presets import apply_glimmer_preset  # noqa: E402

apply_glimmer_preset(f"r9700_tp{_TP}")

import torch  # noqa: E402

from vllm.models.muse_glimmer.amd import (  # noqa: E402
    int4_r9700_midm_flydsl as midm,
    int4_rdna4 as rdna4,
    int4_rdna4_c16_prefill_v4_flydsl as c16_v4,
    rdna_tp2_fused_scale_flydsl as tp2_scale,
)

GROUP = 256


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.contiguous().reshape(-1).view(torch.uint8)
    bb = b.contiguous().reshape(-1).view(torch.uint8)
    return int((ab != bb).sum().item())


def _make_weights(n: int, k: int, *, slots: int, device: torch.device):
    groups = k // GROUP
    ring = []
    for s in range(slots):
        g = torch.Generator(device="cpu").manual_seed(2000 + s)
        codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
        w_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
        ws = (torch.rand((n, groups), generator=g) * 0.08 + 0.005).to(torch.float16)
        off = (torch.randn((n, groups), generator=g) * 0.6 - 7.5).to(torch.float16)
        qw, ws_p, off_p = rdna4.pack("w4a8", w_u8, ws, off)
        ring.append((qw.to(device), ws_p.to(device), off_p.to(device)))
    return ring


def _make_act(m: int, k: int, device: torch.device, seed: int = 77):
    groups = k // GROUP
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_f = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.7
    out_m = torch.rand((m, k), generator=g) < 0.02
    x_f = x_f + out_m.to(torch.float32) * torch.randn((m, k), generator=g) * 11.0
    row_scales = torch.exp(torch.linspace(-1.5, 1.8, m))
    x_f = (x_f * row_scales.unsqueeze(1)).to(torch.bfloat16).float()
    absmax = x_f.abs().amax(dim=1).clamp(min=1e-12)
    xs = (absmax / 127.0).to(torch.float32)
    qx = torch.round(x_f / xs.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    sx = qx.to(torch.int32).view(m, groups, GROUP).sum(dim=2).to(torch.int32)
    return qx.to(device), xs.to(device), sx.to(device)


def _make_loopback_p2p(device: torch.device):
    max_rows = tp2_scale.SCALE_P2P_MAX_ROWS
    ring_depth = tp2_scale.SCALE_P2P_RING_DEPTH
    buf = torch.zeros(
        (ring_depth * max_rows * (tp2_scale.SCALE_P2P_ENTRY_BYTES // 4),),
        dtype=torch.int32,
        device=device,
    )
    seq = torch.zeros((max_rows,), dtype=torch.int32, device=device)
    return buf, buf, seq


def _thermal_soak(device: torch.device, secs: float = 5.0) -> None:
    if secs <= 0:
        return
    a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
    t_end = time.monotonic() + secs
    while time.monotonic() < t_end:
        _ = a @ b
    torch.cuda.synchronize()
    print(f"Thermal hot-clock pre-soak complete ({secs:.1f}s).", flush=True)


def _bench_ring(fn, ring, *, warmup: int = 5, iters: int = 30) -> float:
    slots = len(ring)
    for i in range(warmup):
        fn(*ring[i % slots])
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for i in range(iters):
        fn(*ring[i % slots])
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1e3) / iters


def _graph50_check(fn, args, ref_out) -> int:
    fn(*args)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(*args)
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    if isinstance(ref_out, tuple):
        return sum(_diff_bytes(a, b) for a, b in zip(out, ref_out))
    return _diff_bytes(out, ref_out)


def bench_swiglu(tp: int, m_list, device, winners) -> None:
    n, k = (39936, 6656) if tp == 1 else (19968, 6656)
    parallel = tp == 2
    ring = _make_weights(n, k, slots=4, device=device)
    my_rx, peer_tx, seq = _make_loopback_p2p(device)

    for m in m_list:
        use_p2p = parallel and m <= 128
        mode_tag = (
            "TP2 1-launch P2P loopback"
            if use_p2p
            else ("TP2 shared-peak quant" if parallel else "TP1 fused")
        )
        print("\n" + "=" * 108)
        print(f"R9700 TP{tp} MID-M FUSED `gate+up` ({n}x{k}) M={m} [{mode_tag}] vs LIVE `r9700_tp{tp}`")
        print("=" * 108)
        qx, xs, sx = _make_act(m, k, device, seed=100 + m)
        g_peer = torch.Generator(device="cpu").manual_seed(9000 + m)
        peer_gpu = (torch.rand((m, 1), generator=g_peer) * 8.0).to(torch.float32).to(device)

        def _mock_gather(local_p):
            return torch.cat((local_p, peer_gpu), dim=1)

        c16_sw_cfg = c16_v4.pick_swiglu_v4_config(m, n, k)
        orig_try_p2p = tp2_scale.try_rdna_tp2_p2p_reduce_peak_quant
        if use_p2p:
            def _loopback_try_p2p(h_o, tp_o):
                return tp2_scale.rdna_tp2_p2p_reduce_peak_quant(
                    h_o, tp_o, my_rx, peer_tx, seq, rank=0, arch="gfx1201"
                )
            tp2_scale.try_rdna_tp2_p2p_reduce_peak_quant = _loopback_try_p2p

        try:
            # EXACT live `common/model.py` SwiGLU dispatch order!
            if c16_sw_cfg is not None:
                inc_label = f"INCUMBENT (c16_v4:{c16_sw_cfg.family})"

                def _run_inc(qw, ws, off):
                    return c16_v4.w4a8_swiglu_quant_v4(
                        qx, xs, sx, qw, ws, off, single_round=False,
                        parallel=parallel,
                        peak_gather=None if (not parallel or use_p2p) else _mock_gather,
                        config=c16_sw_cfg,
                    )
            else:
                inc_label = f"INCUMBENT (live r9700_tp{tp})"

                def _run_inc(qw, ws, off):
                    return rdna4.w4a8_swiglu_quant(
                        qx, xs, sx, qw, ws, off, single_round=False,
                        parallel=parallel,
                        peak_gather=None if (not parallel or use_p2p) else _mock_gather,
                    )

            ref_out = _run_inc(*ring[0])
            torch.cuda.synchronize()
            us_inc = _bench_ring(_run_inc, ring)
            flops = 2.0 * m * n * k
            wbytes = n * k * 0.5
            print(
                f"{inc_label[:38]:38s}: {us_inc:7.1f} us | {flops/(us_inc*1e6):6.1f}T | "
                f"{wbytes/(us_inc*1e3):5.0f}GB/s | {us_inc*52/1e3:6.2f} ms/52L"
            )

            best = (us_inc, "incumbent", None)
            for name, cfg in midm.SWIGLU_CONFIGS.items():
                def _run_mm(qw, ws, off, _cfg=cfg):
                    return midm.r9700_midm_swiglu_quant(
                        qx, xs, sx, qw, ws, off, single_round=False,
                        parallel=parallel,
                        peak_gather=None if (not parallel or use_p2p) else _mock_gather,
                        config=_cfg,
                    )

                got = _run_mm(*ring[0])
                torch.cuda.synchronize()
                db = sum(_diff_bytes(a, b) for a, b in zip(got, ref_out))
                c0 = midm.get_compile_count()
                us = _bench_ring(_run_mm, ring)
                late = midm.get_compile_count() - c0
                assert db == 0, f"PARITY FAIL tp{tp} gu M={m} {name}: db={db}"
                assert late == 0, f"LATE JIT tp{tp} gu M={m} {name}: {late}"
                d_ms = (us - us_inc) * 52 / 1e3
                star = " <-- BEST" if us < best[0] else ""
                if us < best[0]:
                    best = (us, name, _run_mm)
                print(
                    f"  {name:36s}: {us:7.1f} us | {flops/(us*1e6):6.1f}T | "
                    f"{wbytes/(us*1e3):5.0f}GB/s | {us*52/1e3:6.2f} ms/52L "
                    f"({d_ms:+6.2f}ms, {us_inc/us:5.2f}x) db={db} jit={late}{star}"
                )
            if best[2] is not None:
                g_db = _graph50_check(best[2], ring[0], ref_out)
                assert g_db == 0, f"HIP GRAPH 50x FAIL tp{tp} gu M={m} {best[1]}: db={g_db}"
                print(f"  => 50x HIP graph ({best[1]}): PASS (diff_bytes=0)")
            winners[f"tp{tp}_gu:{m}"] = (best[1], us_inc, best[0])
        finally:
            tp2_scale.try_rdna_tp2_p2p_reduce_peak_quant = orig_try_p2p


def bench_gemm(tp: int, op: str, n: int, k: int, m_list, device, winners) -> None:
    ring = _make_weights(n, k, slots=4, device=device)
    for m in m_list:
        print("\n" + "=" * 108)
        print(f"R9700 TP{tp} MID-M GEMM `{op}` ({n}x{k}) M={m} vs LIVE `r9700_tp{tp}` (`rdna4.w4a8`)")
        print("=" * 108)
        qx, xs, sx = _make_act(m, k, device, seed=200 + m)

        def _run_inc(qw, ws, off):
            return rdna4.w4a8(qx, xs, sx, qw, ws, off)

        ref_y = _run_inc(*ring[0])
        torch.cuda.synchronize()
        us_inc = _bench_ring(_run_inc, ring)
        flops = 2.0 * m * n * k
        wbytes = n * k * 0.5
        print(
            f"{f'INCUMBENT (live r9700_tp{tp} rdna4.w4a8)':38s}: {us_inc:7.1f} us | "
            f"{flops/(us_inc*1e6):6.1f}T | {wbytes/(us_inc*1e3):5.0f}GB/s | {us_inc*52/1e3:6.2f} ms/52L"
        )

        best = (us_inc, "incumbent", None)
        for name, cfg in midm.GEMM_CONFIGS.items():
            def _run_mm(qw, ws, off, _cfg=cfg):
                return midm.r9700_midm_w4a8(qx, xs, sx, qw, ws, off, config=_cfg)

            got_y = _run_mm(*ring[0])
            torch.cuda.synchronize()
            db = _diff_bytes(got_y, ref_y)
            c0 = midm.get_compile_count()
            us = _bench_ring(_run_mm, ring)
            late = midm.get_compile_count() - c0
            assert db == 0, f"PARITY FAIL tp{tp} {op} M={m} {name}: db={db}"
            assert late == 0, f"LATE JIT tp{tp} {op} M={m} {name}: {late}"
            d_ms = (us - us_inc) * 52 / 1e3
            star = " <-- BEST" if us < best[0] else ""
            if us < best[0]:
                best = (us, name, _run_mm)
            print(
                f"  {name:36s}: {us:7.1f} us | {flops/(us*1e6):6.1f}T | "
                f"{wbytes/(us*1e3):5.0f}GB/s | {us*52/1e3:6.2f} ms/52L "
                f"({d_ms:+6.2f}ms, {us_inc/us:5.2f}x) db={db} jit={late}{star}"
            )
        if best[2] is not None:
            g_db = _graph50_check(best[2], ring[0], ref_y)
            assert g_db == 0, f"HIP GRAPH 50x FAIL tp{tp} {op} M={m} {best[1]}: db={g_db}"
            print(f"  => 50x HIP graph ({best[1]}): PASS (diff_bytes=0)")
        winners[f"tp{tp}_{op}:{m}"] = (best[1], us_inc, best[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, choices=[1, 2], default=_TP)
    ap.add_argument("--m", type=int, nargs="+", default=[32, 48, 64, 96, 128, 192])
    ap.add_argument("--soak-secs", type=float, default=5.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(device)} | TP={args.tp} | M={args.m}")
    _thermal_soak(device, args.soak_secs)

    winners: dict[str, tuple[str, float, float]] = {}
    bench_swiglu(args.tp, args.m, device, winners)
    shapes = (
        [("down", 6656, 19968), ("qkv", 8704, 6656), ("o", 6656, 4096)]
        if args.tp == 1
        else [("down", 6656, 9984), ("qkv", 4352, 6656), ("o", 6656, 2048)]
    )
    for op, n, k in shapes:
        bench_gemm(args.tp, op, n, k, args.m, device, winners)

    print("\n" + "=" * 108)
    print(f"SUMMARY TP{args.tp} — PER-52L SAVINGS vs LIVE `r9700_tp{args.tp}` (ALL `diff_bytes == 0`, 50x GRAPH PASS)")
    print("=" * 108)
    spec_parts = []
    for m in args.m:
        inc_tot, v1_tot, parts = 0.0, 0.0, []
        for op in ("gu", "down", "qkv", "o"):
            key = f"tp{args.tp}_{op}:{m}"
            w_name, u_inc, u_best = winners[key]
            inc_tot += u_inc * 52 / 1e3
            v1_tot += u_best * 52 / 1e3
            parts.append(f"{op}={w_name}({(u_best - u_inc)*52/1e3:+.2f}ms)")
            spec_parts.append(f"{key}={w_name if w_name != 'incumbent' else 'off'}")
        print(
            f"M={m:3d}: {inc_tot:6.2f} -> {v1_tot:6.2f} ms/52L "
            f"({v1_tot - inc_tot:+6.2f} ms, {inc_tot/v1_tot:.3f}x) | " + ", ".join(parts)
        )
    print(f"\nRECOMMENDED_SPEC={','.join(spec_parts)}")
    print(f"ELAPSED_SEC={time.monotonic() - t0:.1f}")


if __name__ == "__main__":
    main()
