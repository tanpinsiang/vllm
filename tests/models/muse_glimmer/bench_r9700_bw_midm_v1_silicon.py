# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-L2 (`>= 256 MiB` distinct weight ring) silicon sweep for `R9700_BW_MIDM_V1`.

Supports BOTH `--tp 1` (`r9700_tp1`) and `--tp 2` (`r9700_tp2`) live presets
across ALL 5 target W4A8 projections (`gu`, `down`, `qkv`, `o`, `lmhead`) PLUS
fused W4A16 `draft_gu` (5 calls/rd) at `M in {32, 48, 64}` (+ `lmhead` `M=28, 44`).

Mandatory anti-L2-illusion & correctness gates:
  1. Distinct packed-weight + distinct factor ring `>= --ring-mb` (default 288 MiB
     > 4.5x R9700's 64 MiB MALL) rotated on EVERY timed iteration!
  2. Incumbent timed through the LIVE `r9700_tp{1,2}` preset dispatch (with
     `VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1=0` during incumbent calls!).
  3. Literal `diff_bytes == 0` vs live incumbent on EVERY W4A8 candidate, and
     `rel_l2 < 5e-3` vs live incumbent on EVERY W4A16 `draft_gu` candidate.
  4. `50x` HIP-graph capture & replay determinism (`diff_bytes == 0` across replays
     and vs ref for W4A8) on EVERY winning candidate.
  5. `LATE_JIT == 0` (`get_compile_count()` delta == 0 during timed loops).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

# Pre-parse --tp BEFORE importing vllm.envs so exact live preset applies cleanly!
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--tp", type=int, choices=[1, 2], default=1)
_pre_args, _ = _pre.parse_known_args()
_PRESET_NAME = "r9700_tp1" if _pre_args.tp == 1 else "r9700_tp2"

from vllm.models.muse_glimmer.amd.presets import PRESETS  # noqa: E402

for _k, _v in PRESETS[_PRESET_NAME].items():
    os.environ.setdefault(_k, _v)
os.environ["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1"] = "0"

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vllm.models.muse_glimmer.amd import int4_r9700_bw_midm_flydsl as bw  # noqa: E402
from vllm.models.muse_glimmer.amd import int4_rdna4  # noqa: E402

GROUP = 256

OPS_BY_TP: dict[int, list[tuple[str, int, int, int, str]]] = {
    1: [
        # (op, N, K, calls_per_round, kind: "w4a8_sw"|"w4a8"|"w4a16_sw")
        ("gu", 39936, 6656, 52, "w4a8_sw"),
        ("down", 6656, 19968, 52, "w4a8"),
        ("qkv", 8704, 6656, 52, "w4a8"),
        ("o", 6656, 4096, 52, "w4a8"),
        ("lmhead", 202048, 6656, 1, "w4a8"),
        ("draft_gu", 39936, 6656, 5, "w4a16_sw"),
    ],
    2: [
        ("gu", 19968, 6656, 52, "w4a8_sw"),
        ("down", 6656, 9984, 52, "w4a8"),
        ("qkv", 4352, 6656, 52, "w4a8"),
        ("o", 6656, 2048, 52, "w4a8"),
        ("lmhead", 101024, 6656, 1, "w4a8"),
        ("draft_gu", 19968, 6656, 5, "w4a16_sw"),
    ],
}


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
        .sum()
        .item()
    )


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(bf) + 1e-12))


def _make_cold_ring(
    n: int, k: int, op_mode: str, ring_mb: int, device: torch.device
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    bytes_per_slot = (n * k // 2) + 2 * (n * (k // GROUP) * 2)
    min_bytes = ring_mb * 1024 * 1024
    slots = max(2, (min_bytes + bytes_per_slot - 1) // bytes_per_slot)
    g = torch.Generator(device="cpu").manual_seed(1234 + n + k)
    raw_codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    packed = (raw_codes[:, 0::2] | (raw_codes[:, 1::2] << 4)).to(device)
    groups = k // GROUP
    ws = (
        (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.06)
        .to(torch.float16)
        .to(device)
    )
    off = (
        (torch.randn((n, groups), generator=g, dtype=torch.float32) * 0.4)
        .to(torch.float16)
        .to(device)
    )
    qw0, ws0, off0 = int4_rdna4.pack(op_mode, packed, ws, off)
    del raw_codes, packed, ws, off
    ring = [(qw0, ws0, off0)]
    for _ in range(1, slots):
        ring.append((qw0.clone(), ws0.clone(), off0.clone()))
    torch.accelerator.synchronize()
    return ring


def _time_cold(fn, ring, warmup: int, iters: int) -> float:
    n_slots = len(ring)
    for i in range(warmup):
        fn(*ring[i % n_slots])
    torch.accelerator.synchronize()
    times_us: list[float] = []
    rep = max(iters, n_slots)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for r in range(3):
        start.record()
        for i in range(rep):
            fn(*ring[(r * rep + i) % n_slots])
        end.record()
        torch.accelerator.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0 / rep)
    return statistics.median(times_us)


def _candidates_for(op: str, kind: str, m: int, k: int) -> list[str]:
    bkt = 32 if m <= 32 else (48 if m <= 48 else 64)
    g = k // GROUP
    segs = g // bw.segment_groups(g)
    if kind == "w4a8_sw":
        return sorted(n for n, c in bw.SWIGLU_CONFIGS.items() if c.bm == bkt)
    if kind == "w4a16_sw":
        return sorted(
            n
            for n, c in bw.W4A16_SWIGLU_CONFIGS.items()
            if c.bm == bkt and (g % c.waves_k == 0)
        )
    cands = []
    for name, cfg in bw.GEMM_CONFIGS.items():
        if cfg.bm != bkt:
            continue
        if cfg.waves_k > 1 and (segs % cfg.waves_k != 0):
            continue
        if cfg.family == "ldsx" and cfg.waves_k > 1 and (segs // cfg.waves_k) != 1:
            continue
        if cfg.bn == 128 and op in ("o", "down"):
            continue
        cands.append(name)
    return sorted(cands)


def _verify_hip_graph_50x(
    fn_cand, ref_tensors, qw, ws, off, *, exact_ref: bool = True
) -> tuple[bool, int, int]:
    _ = fn_cand(qw, ws, off)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = fn_cand(qw, ws, off)
    torch.accelerator.synchronize()
    g.replay()
    torch.accelerator.synchronize()
    if isinstance(out_g, tuple):
        first = tuple(t.clone() for t in out_g)
        for _ in range(49):
            g.replay()
        torch.accelerator.synchronize()
        df_ref = sum(_diff_bytes(a, b) for a, b in zip(out_g, ref_tensors))
        df_rep = sum(_diff_bytes(a, b) for a, b in zip(out_g, first))
    else:
        first = out_g.clone()
        for _ in range(49):
            g.replay()
        torch.accelerator.synchronize()
        df_ref = _diff_bytes(out_g, ref_tensors) if exact_ref else 0
        df_rep = _diff_bytes(out_g, first)
    ok = (df_rep == 0) and (df_ref == 0 if exact_ref else True)
    return ok, df_ref, df_rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, choices=[1, 2], default=1)
    ap.add_argument("--m", nargs="+", type=int, default=[32, 48])
    ap.add_argument("--ring-mb", type=int, default=288)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    device = torch.device("cuda")
    tp_s = f"tp{args.tp}"
    print(
        f"Device: {torch.cuda.get_device_name(0)} | preset={_PRESET_NAME}"
        f" | ring_mb={args.ring_mb}"
    )

    summary: dict[int, dict[str, dict]] = {}
    rec_pins: list[str] = []
    total_late_jit = 0
    total_graph_pass = 0
    total_graph_fail = 0
    total_bad_parity = 0

    for op, n, k, calls, kind in OPS_BY_TP[args.tp]:
        pack_mode = "w4a16" if kind == "w4a16_sw" else "w4a8"
        ring = _make_cold_ring(n, k, pack_mode, args.ring_mb, device)
        slot_mb = (
            len(ring) * ((n * k // 2) + 2 * (n * (k // GROUP) * 2)) / (1024 * 1024)
        )
        print(
            f"\n=== OP={tp_s}_{op} ({n}x{k}, {calls}x/rd, {kind}) | "
            f"ring={len(ring)} slots ({slot_mb:.0f} MiB) ===",
            flush=True,
        )

        m_list = list(args.m)
        if op == "lmhead":
            for m0 in list(args.m):
                if m0 == 32 and 28 not in m_list:
                    m_list.append(28)
                if m0 == 48 and 44 not in m_list:
                    m_list.append(44)
            m_list.sort()

        for m in m_list:
            g_cpu = torch.Generator(device="cpu").manual_seed(777 + m + n)
            x = (
                (torch.randn((m, k), generator=g_cpu) * 0.5)
                .to(torch.bfloat16)
                .to(device)
            )
            qx, xs, sx = (
                int4_rdna4.act_quant(x) if kind != "w4a16_sw" else (None, None, None)
            )

            def _fake_gather(local_pk: torch.Tensor) -> torch.Tensor:
                return torch.cat([local_pk, local_pk * 1.25], dim=-1)

            if kind == "w4a8_sw":
                par = args.tp == 2

                def inc_fn(qw, ws, off, _par=par, qx=qx, sx=sx, xs=xs):
                    return int4_rdna4.w4a8_swiglu_quant(
                        qx,
                        xs,
                        sx,
                        qw,
                        ws,
                        off,
                        single_round=False,
                        parallel=_par,
                        peak_gather=_fake_gather if _par else None,
                    )
            elif kind == "w4a16_sw":

                def inc_fn(qw, ws, off, _m=m, x=x):
                    if _m <= 32:
                        return int4_rdna4.w4a16_swiglu(x, qw, ws, off)
                    gu = int4_rdna4.w4a16(x, qw, ws, off)
                    g_t, u_t = gu.chunk(2, dim=-1)
                    return F.silu(g_t) * u_t
            else:

                def inc_fn(qw, ws, off, qx=qx, sx=sx, xs=xs):
                    return int4_rdna4.w4a8(qx, xs, sx, qw, ws, off)

            ref_out = inc_fn(*ring[0])
            torch.accelerator.synchronize()
            inc_us = _time_cold(inc_fn, ring, warmup=3, iters=args.iters)
            w_bytes = (n * k // 2) + 2 * (n * (k // GROUP) * 2)
            inc_gbs = (w_bytes / 1e9) / (inc_us / 1e6)

            cands = _candidates_for(op, kind, m, k)
            best_name = "off"
            best_us = inc_us
            cand_rows = []

            for cname in cands:
                if kind == "w4a8_sw":
                    cfg = bw.SWIGLU_CONFIGS[cname]
                    par = args.tp == 2

                    def cand_fn(qw, ws, off, _cfg=cfg, _par=par, qx=qx, sx=sx, xs=xs):
                        return bw.r9700_bw_midm_swiglu_quant(
                            qx,
                            xs,
                            sx,
                            qw,
                            ws,
                            off,
                            single_round=False,
                            parallel=_par,
                            peak_gather=_fake_gather if _par else None,
                            config=_cfg,
                        )
                elif kind == "w4a16_sw":
                    cfg = bw.W4A16_SWIGLU_CONFIGS[cname]

                    def cand_fn(qw, ws, off, _cfg=cfg, x=x):
                        return bw.r9700_bw_midm_w4a16_swiglu(
                            x, qw, ws, off, config=_cfg
                        )
                else:
                    cfg = bw.GEMM_CONFIGS[cname]

                    def cand_fn(qw, ws, off, _cfg=cfg, qx=qx, sx=sx, xs=xs):
                        return bw.r9700_bw_midm_w4a8(
                            qx, xs, sx, qw, ws, off, config=_cfg
                        )

                got = cand_fn(*ring[0])
                torch.accelerator.synchronize()
                if kind == "w4a16_sw":
                    rl2 = _rel_l2(got, ref_out)
                    if rl2 >= 5e-3 or not torch.isfinite(got.float()).all().item():
                        total_bad_parity += 1
                        print(
                            f"  [M={m:2d}] {cname:<34} FAIL rel_l2={rl2:.6f}",
                            flush=True,
                        )
                        continue
                else:
                    db = (
                        sum(_diff_bytes(a, b) for a, b in zip(got, ref_out))
                        if kind == "w4a8_sw"
                        else _diff_bytes(got, ref_out)
                    )
                    if db != 0:
                        total_bad_parity += 1
                        print(
                            f"  [M={m:2d}] {cname:<34} FAIL diff_bytes={db}", flush=True
                        )
                        continue

                c_before = bw.get_compile_count()
                us = _time_cold(cand_fn, ring, warmup=2, iters=args.iters)
                c_after = bw.get_compile_count()
                if c_after != c_before:
                    total_late_jit += c_after - c_before
                gbs = (w_bytes / 1e9) / (us / 1e6)
                cand_rows.append((us, gbs, cname))
                if us < best_us:
                    best_us = us
                    best_name = cname

            cand_rows.sort()
            top3 = ", ".join(
                f"{cn}={u:.1f}us({gb:.0f}GB/s)" for u, gb, cn in cand_rows[:3]
            )
            delta_ms = (inc_us - best_us) * calls / 1000.0
            sp = inc_us / best_us
            best_gbs = (w_bytes / 1e9) / (best_us / 1e6)

            graph_ok = True
            if best_name != "off":
                if kind == "w4a8_sw":
                    bcfg = bw.SWIGLU_CONFIGS[best_name]
                    par = args.tp == 2
                    bfn = lambda qw, ws, off, _c=bcfg, _p=par, qx=qx, sx=sx, xs=xs: (
                        bw.r9700_bw_midm_swiglu_quant(
                            qx,
                            xs,
                            sx,
                            qw,
                            ws,
                            off,
                            single_round=False,
                            parallel=_p,
                            peak_gather=_fake_gather if _p else None,
                            config=_c,
                        )
                    )
                elif kind == "w4a16_sw":
                    bcfg = bw.W4A16_SWIGLU_CONFIGS[best_name]
                    bfn = lambda qw, ws, off, _c=bcfg, x=x: (
                        bw.r9700_bw_midm_w4a16_swiglu(x, qw, ws, off, config=_c)
                    )
                else:
                    bcfg = bw.GEMM_CONFIGS[best_name]
                    bfn = lambda qw, ws, off, _c=bcfg, qx=qx, sx=sx, xs=xs: (
                        bw.r9700_bw_midm_w4a8(qx, xs, sx, qw, ws, off, config=_c)
                    )
                graph_ok, dfr, dfp = _verify_hip_graph_50x(
                    bfn, ref_out, *ring[0], exact_ref=(kind != "w4a16_sw")
                )
                if graph_ok:
                    total_graph_pass += 1
                else:
                    total_graph_fail += 1
                    print(
                        f"  [M={m:2d}] GRAPH_50x FAIL {best_name} dfr={dfr} dfp={dfp}",
                        flush=True,
                    )
                    best_name = "off"
                    best_us = inc_us
                    delta_ms = 0.0
                    sp = 1.0
                    best_gbs = inc_gbs

            print(
                f"  M={m:2d} | INC={inc_us:7.2f}us ({inc_gbs:5.1f} GB/s) -> "
                f"BEST={best_us:7.2f}us ({best_gbs:5.1f} GB/s, "
                f"{sp:.3f}x, -{delta_ms:5.3f}ms/{calls}x) "
                f"[{best_name}] | top3: {top3}",
                flush=True,
            )
            rec_pins.append(f"{tp_s}_{op}:{m}={best_name}")
            summary.setdefault(m, {})[op] = {
                "inc_us": inc_us,
                "best_us": best_us,
                "inc_gbs": inc_gbs,
                "best_gbs": best_gbs,
                "calls": calls,
                "delta_ms": delta_ms,
                "winner": best_name,
                "graph_50x_pass": graph_ok,
            }

        del ring
        torch.accelerator.empty_cache()

    print(f"\n=== SUMMARY: COLD-L2 ROUND TIME DELTA vs LIVE `{_PRESET_NAME}` ===")
    for m_round, lm_draft_m in ((32, 28), (48, 44), (64, None)):
        if m_round not in summary:
            continue
        inc_ms = 0.0
        new_ms = 0.0
        for op in ("gu", "down", "qkv", "o", "lmhead", "draft_gu"):
            if op in summary[m_round]:
                r = summary[m_round][op]
                inc_ms += r["inc_us"] * r["calls"] / 1000.0
                new_ms += r["best_us"] * r["calls"] / 1000.0
        if (
            lm_draft_m is not None
            and lm_draft_m in summary
            and "lmhead" in summary[lm_draft_m]
        ):
            r = summary[lm_draft_m]["lmhead"]
            inc_ms += r["inc_us"] * r["calls"] / 1000.0
            new_ms += r["best_us"] * r["calls"] / 1000.0
        extra = f" (+draft_lmhead M={lm_draft_m})" if lm_draft_m else ""
        print(
            f"  {tp_s} M={m_round:2d}{extra}: "
            f"{inc_ms:6.2f} -> {new_ms:6.2f} ms/rd "
            f"(-{inc_ms - new_ms:5.3f} ms, {inc_ms / new_ms:.3f}x)"
        )

    rec_spec = ",".join(rec_pins)
    print(f"\nRECOMMENDED_SPEC={rec_spec}")
    print(
        f"GATES: bad_parity={total_bad_parity} late_jit={total_late_jit} "
        f"graph_50x_pass={total_graph_pass} graph_50x_fail={total_graph_fail}"
    )

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(
                {
                    "preset": _PRESET_NAME,
                    "tp": args.tp,
                    "summary": summary,
                    "recommended_spec": rec_spec,
                    "bad_parity": total_bad_parity,
                    "late_jit": total_late_jit,
                    "graph_50x_pass": total_graph_pass,
                    "graph_50x_fail": total_graph_fail,
                },
                f,
                indent=2,
            )

    return 1 if (total_bad_parity or total_late_jit or total_graph_fail) else 0


if __name__ == "__main__":
    sys.exit(main())
