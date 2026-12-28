# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-MALL (`>= 112 MiB` ring) Strix Halo (`gfx1151`) silicon sweep for
`STRIX_MIDM_IU8_V2` across `M in {32, 48, 64, 96, 128}` and all 5 Strix Halo
target W4A8 projections (`gu`, `down`, `qkv`, `o`, `head`).

Compares strictly against the LIVE `rc1-train8` `VLLM_ROCM_GLIMMER_PRESET=strix`
dispatch path (including all incumbent `planes` / `reduce_row_peaks` /
`peak_act_quant` launches!), using rotating cold-MALL weight rings (`>= 112 MiB`
> Strix Halo's 32 MiB MALL), 3-second hot-clock thermal pre-soak, realistic
heavy-tailed activations, literal `diff_bytes == 0`, real `LATE_JIT == 0`, and
50x HIP-graph replay determinism on every winning tile.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# Apply exact live `strix` preset BEFORE importing vLLM modules!
_presets_spec = importlib.util.spec_from_file_location(
    "_glimmer_presets_boot",
    str(_REPO / "vllm" / "models" / "muse_glimmer" / "amd" / "presets.py"),
)
_presets_mod = importlib.util.module_from_spec(_presets_spec)
_presets_spec.loader.exec_module(_presets_mod)
_presets_mod.apply_glimmer_preset("strix")
os.environ["VLLM_ROCM_GLIMMER_STRIX_MIDM_V1"] = "0"
os.environ["VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2"] = "0"
os.environ["VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD"] = "0"

import torch  # noqa: E402

from vllm.models.muse_glimmer.amd import int4_rdna3 as rdna3  # noqa: E402
from vllm.models.muse_glimmer.amd import int4_strix_midm_iu8_v2_flydsl as m2  # noqa: E402
from vllm.models.muse_glimmer.amd import int4_strix_swiglu_v2_flydsl as sw2  # noqa: E402

GROUP = 256
# (op, N, K, calls_per_round)
OPS = [
    ("gu", 39936, 6656, 52),
    ("down", 6656, 19968, 52),
    ("qkv", 8704, 6656, 52),
    ("o", 6656, 4096, 52),
    ("head", 202048, 6656, 1),
]


def _ring_slots(n: int, k: int, ring_mb: float) -> int:
    # W4 packed + fp16 scale + fp16 off per slot
    bytes_per_slot = n * (k // 2) + 2 * n * (k // GROUP) * 2
    slots = max(2, int((ring_mb * 1024 * 1024 + bytes_per_slot - 1) // bytes_per_slot))
    if n >= 200000:
        return 1  # lm_head is already ~688 MB >> 32 MiB MALL!
    return slots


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
    qx, xs, sx = rdna3.act_quant(x_f.to(torch.bfloat16))

    weights = []
    groups = k // GROUP
    for _ in range(ring):
        codes = torch.randint(0, 16, (n, k), generator=g, device="cuda", dtype=torch.uint8)
        w_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
        ws = (torch.rand((n, groups), generator=g, device="cuda") * 0.08 + 0.005).to(torch.float16)
        off = (torch.randn((n, groups), generator=g, device="cuda") * 0.6 - 7.5).to(torch.float16)
        weights.append(rdna3.pack("w4a8", w_u8, ws, off))
    return qx, xs, sx, weights


def _bench_ring(run_slot, ring: int, warmup: int = 3, iters: int = 12) -> float:
    """Measure cold-MALL GPU time (us/call) rotating across `ring` slots."""
    for i in range(warmup):
        run_slot(i % ring)
    torch.cuda.synchronize()
    times = []
    idx = warmup
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        run_slot(idx % ring)
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
        idx += 1
    times.sort()
    return times[len(times) // 2]


def _hip_graph_check(run_once, ref_out, replays: int = 50) -> tuple[bool, int, int]:
    run_once()
    torch.cuda.synchronize()
    c0 = m2.get_compile_count()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run_once()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    c_delta = m2.get_compile_count() - c0
    if isinstance(ref_out, tuple):
        db = sum(_diff_bytes(a, b) for a, b in zip(out, ref_out))
    else:
        db = _diff_bytes(out, ref_out)
    return db == 0 and c_delta == 0, db, c_delta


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
        for name, cfg in m2.SWIGLU_CONFIGS.items():
            if m == 64 and cfg.bm != 64:
                continue
            if m == 32 and cfg.bm != 32:
                continue
            if m == 48 and cfg.bm != 48:
                continue
            if m == 96 and cfg.bm not in (48, 96):
                continue
            if m == 128 and cfg.bm not in (64, 128):
                continue
            cands.append((name, cfg))
        return cands

    cands = []
    for name, cfg in m2.GEMM_CONFIGS.items():
        if op == "head" and (
            cfg.split_k > 1 or cfg.bn < 64 or cfg.engine == "iu8_reg_kw4"
        ):
            continue
        if m == 64 and cfg.bm not in (32, 64):
            continue
        if m == 64 and cfg.bm == 32 and cfg.engine != "iu8_reg_kw4":
            continue
        if m == 32 and cfg.bm != 32:
            continue
        if m == 48 and cfg.bm != 48:
            continue
        if m == 96 and cfg.bm not in (48, 96):
            continue
        if m == 128 and cfg.bm not in (64, 128):
            continue
        cands.append((name, cfg))
    return cands


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", nargs="+", type=int, default=[64, 32, 48, 96, 128])
    ap.add_argument("--ops", nargs="+", default=["gu", "down", "qkv", "o", "head"])
    ap.add_argument("--ring-mb", type=float, default=112.0)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--soak-sec", type=float, default=3.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    print(
        f"Device: {torch.cuda.get_device_name(0)} | M={args.m} | ops={args.ops} | ring_mb={args.ring_mb}",
        flush=True,
    )

    if args.soak_sec > 0:
        sqx, sxs, ssx, sws = _make_inputs(64, 39936, 6656, 2, 777)
        t_end = time.monotonic() + args.soak_sec
        si = 0
        while time.monotonic() < t_end:
            _run_incumbent("gu", 64, sqx, sxs, ssx, sws[si & 1])
            si += 1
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

    for op, n, k, calls in OPS:
        if op not in args.ops:
            continue
        ring = _ring_slots(n, k, args.ring_mb)
        bytes_per_slot = n * (k // 2) + 2 * n * (k // GROUP) * 2
        ring_actual_mb = ring * bytes_per_slot / (1024 * 1024)

        for m in args.m:
            qx, xs, sx, weights = _make_inputs(m, n, k, ring, seed=1000 + m * 17 + n % 97)
            ref0 = _run_incumbent(op, m, qx, xs, sx, weights[0])
            torch.cuda.synchronize()

            inc_us = _bench_ring(
                lambda s: _run_incumbent(op, m, qx, xs, sx, weights[s]),
                ring,
                warmup=3,
                iters=args.iters,
            )
            flops = 2.0 * m * n * k
            w_bytes = float(bytes_per_slot)
            inc_ms = inc_us * calls / 1000.0
            print(
                f"\n{'=' * 100}\n"
                f"STRIX MID-M IU8 V2 `{op}` ({n}x{k} x{calls}, ring={ring} [{ring_actual_mb:.1f} MiB]) "
                f"M={m} vs LIVE `strix`\n"
                f"{'=' * 100}\n"
                f"INCUMBENT (live strix)            : {inc_us:8.1f} us | "
                f"{flops / (inc_us * 1e6):5.1f} TOPS | {w_bytes / (inc_us * 1e3):5.1f} GB/s | "
                f"{inc_ms:6.2f} ms/rd",
                flush=True,
            )

            best_us = inc_us
            best_name = "off"
            best_cfg = None

            for cname, cfg in _cand_list(op, m):
                total_cands += 1
                if op == "gu":
                    def run_c(s, _cfg=cfg):
                        qw, ws, off = weights[s]
                        return m2.strix_midm_iu8_v2_swiglu_quant(
                            qx, xs, sx, qw, ws, off, config=_cfg
                        )
                else:
                    def run_c(s, _cfg=cfg):
                        qw, ws, off = weights[s]
                        return m2.strix_midm_iu8_v2_w4a8(
                            qx, xs, sx, qw, ws, off, config=_cfg
                        )

                out0 = run_c(0)
                torch.cuda.synchronize()
                if isinstance(ref0, tuple):
                    db = sum(_diff_bytes(a, b) for a, b in zip(out0, ref0))
                else:
                    db = _diff_bytes(out0, ref0)
                if db != 0:
                    bad_db += 1

                c_before = m2.get_compile_count()
                us = _bench_ring(run_c, ring, warmup=2, iters=args.iters)
                jit_delta = m2.get_compile_count() - c_before
                if jit_delta != 0:
                    late_jit += jit_delta

                ms = us * calls / 1000.0
                delta = ms - inc_ms
                mark = ""
                if db == 0 and jit_delta == 0 and us < best_us:
                    best_us = us
                    best_name = cname
                    best_cfg = cfg
                    mark = " <-- BEST"
                print(
                    f"  {cname:32s}: {us:8.1f} us | {flops / (us * 1e6):5.1f} TOPS | "
                    f"{w_bytes / (us * 1e3):5.1f} GB/s | {ms:6.2f} ms/rd "
                    f"({delta:+6.2f} ms, {inc_us / us:5.2f}x) db={db} jit={jit_delta}{mark}",
                    flush=True,
                )

            if best_cfg is not None:
                graph_total += 1
                if op == "gu":
                    def run_g(_cfg=best_cfg):
                        qw, ws, off = weights[0]
                        return m2.strix_midm_iu8_v2_swiglu_quant(
                            qx, xs, sx, qw, ws, off, config=_cfg
                        )
                else:
                    def run_g(_cfg=best_cfg):
                        qw, ws, off = weights[0]
                        return m2.strix_midm_iu8_v2_w4a8(
                            qx, xs, sx, qw, ws, off, config=_cfg
                        )
                g_ok, g_db, g_jit = _hip_graph_check(run_g, ref0, replays=50)
                if g_ok:
                    graph_pass += 1
                else:
                    bad_db += g_db
                    late_jit += g_jit
                print(
                    f"  => 50x HIP graph ({best_name}): {'PASS' if g_ok else 'FAIL'} "
                    f"(diff_bytes={g_db}, late_jit={g_jit})",
                    flush=True,
                )

            rec_items.append(f"{op}:{m}={best_name}")
            summary_rows[m].append((op, inc_ms, best_us * calls / 1000.0, best_name))
            del qx, xs, sx, weights, ref0
            torch.cuda.empty_cache()

    print("\n" + "=" * 100)
    print("SUMMARY — COLD-MALL PER-ROUND TARGET GEMM SAVINGS vs LIVE `strix` PRESET (52L + 1x head)")
    print("=" * 100)
    for m in args.m:
        rows = summary_rows[m]
        tot_inc = sum(r[1] for r in rows)
        tot_best = sum(r[2] for r in rows)
        parts = ", ".join(f"{r[0]}={r[3]}({r[2] - r[1]:+.2f}ms)" for r in rows)
        print(
            f"M={m:3d}: {tot_inc:6.2f} -> {tot_best:6.2f} ms/rd "
            f"({tot_best - tot_inc:+6.2f} ms, {tot_inc / max(tot_best, 1e-6):.3f}x) | {parts}",
            flush=True,
        )
    print(f"\nRECOMMENDED_SPEC={','.join(rec_items)}", flush=True)
    print(
        f"ELAPSED_SEC={time.monotonic() - t0:.1f} | "
        f"candidates={total_cands} graph_replay={graph_pass}/{graph_total} "
        f"bad_db={bad_db} LATE_JIT={late_jit}",
        flush=True,
    )
    return 0 if (bad_db == 0 and late_jit == 0 and graph_pass == graph_total) else 1


if __name__ == "__main__":
    raise SystemExit(main())
