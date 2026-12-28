# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-L2 (`>= 288 MiB` distinct weight ring) silicon sweep for `R9700_LARGEM_V6B`.

Compares Design 1 (`pipe_*`: low-LDS-traffic + early `wn[0]`/`wn[1]` prefetch +
Citri PR 13 2x unroll + fused Gufo PR #2583 `sx_c`) and Design 2 (`occ2_*`:
`V <= 192` -> `2` WGs/CU = `16` waves/CU on `BM=64` and `BM=48`) strictly against
the LIVE `r9700_tp1` / `r9700_tp2` preset (`R9700_LARGEM_V6=1`) across ALL 4
target prefill projections (`gu`, `down`, `qkv`, `o`) at `M in {256, 512, 1024, 2048}`:
  1. Producer microbench: `split_act_planes` vs fused `split_act_planes_sxc`.
  2. Cold-L2 (`>= --ring-mb`, default 288 MiB > 4.5x R9700 64 MiB MALL) distinct
     packed `qw` + `ws` + `off` + pre-cached `fac` sidecar ring rotated on every
     timed iteration.
  3. Literal `diff_bytes == 0` vs live incumbent on EVERY candidate (all 3 output
     tensors `(qx, xs, sx)` for `gu`, BF16 `[M, N]` for `down/qkv/o`).
  4. `LATE_JIT == 0` (`get_compile_count()` delta == 0 during timed loops) and
     `50x` HIP-graph replay determinism (`df_ref == 0, df_rep == 0`) on winners.
  5. Chained MLP end-to-end timing (`act_quant -> gu_quant -> down`) at `M=2048`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

# Pre-parse --tp BEFORE importing vllm.envs so exact live preset applies cleanly.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--tp", type=int, choices=[1, 2], default=1)
_pre_args, _ = _pre.parse_known_args()
_PRESET_NAME = "r9700_tp1" if _pre_args.tp == 1 else "r9700_tp2"

from vllm.models.muse_glimmer.amd.presets import apply_glimmer_preset  # noqa: E402

apply_glimmer_preset(_PRESET_NAME)
os.environ["VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B"] = "0"

import torch  # noqa: E402

from vllm.models.muse_glimmer.amd import (  # noqa: E402
    int4_r9700_largem_gu_v6_flydsl as v6,
)
from vllm.models.muse_glimmer.amd import (  # noqa: E402
    int4_r9700_largem_v6b_flydsl as v6b,
)
from vllm.models.muse_glimmer.amd import (  # noqa: E402
    int4_rdna4,
)
from vllm.models.muse_glimmer.amd.int4_rdna4_iu4_swiglu_flydsl import (  # noqa: E402
    split_act_planes,
)

GROUP = 256

OPS_BY_TP: dict[int, list[tuple[str, int, int, int, str]]] = {
    1: [
        ("gu", 39936, 6656, 52, "w4a8_sw"),
        ("down", 6656, 19968, 52, "w4a8"),
        ("qkv", 8704, 6656, 52, "w4a8"),
        ("o", 6656, 4096, 52, "w4a8"),
    ],
    2: [
        ("gu", 19968, 6656, 52, "w4a8_sw"),
        ("down", 6656, 9984, 52, "w4a8"),
        ("qkv", 4352, 6656, 52, "w4a8"),
        ("o", 6656, 2048, 52, "w4a8"),
    ],
}


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
        .sum()
        .item()
    )


def _make_cold_ring(
    n: int, k: int, ring_mb: int, device: torch.device
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    bytes_per_slot = (n * k // 2) + 2 * (n * (k // GROUP) * 2) + (n * (k // GROUP) * 8)
    min_bytes = ring_mb * 1024 * 1024
    slots = max(2, (min_bytes + bytes_per_slot - 1) // bytes_per_slot)
    g = torch.Generator(device="cpu").manual_seed(4321 + n + k)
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
    qw0, ws0, off0 = int4_rdna4.pack("w4a8", packed, ws, off)
    del raw_codes, packed, ws, off
    ring = []
    for i in range(slots):
        if i == 0:
            qw_i, ws_i, off_i = qw0, ws0, off0
        else:
            qw_i, ws_i, off_i = qw0.clone(), ws0.clone(), off0.clone()
        # Pre-populate FP32 sidecar identically to model-load `prepack_layer_v6`.
        fac_i = v6.get_f32_factor_sidecar(ws_i, off_i)
        ring.append((qw_i, ws_i, off_i, fac_i))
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


def _time_simple(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    times_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.accelerator.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(times_us)


def _verify_hip_graph_50x(fn_cand, ref_out, qw, ws, off, fac) -> tuple[bool, int, int]:
    _ = fn_cand(qw, ws, off, fac)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = fn_cand(qw, ws, off, fac)
    torch.accelerator.synchronize()
    g.replay()
    torch.accelerator.synchronize()
    if isinstance(out_g, tuple):
        first = tuple(t.clone() for t in out_g)
        for _ in range(49):
            g.replay()
        torch.accelerator.synchronize()
        df_ref = sum(_diff_bytes(a, b) for a, b in zip(out_g, ref_out))
        df_rep = sum(_diff_bytes(a, b) for a, b in zip(out_g, first))
    else:
        first = out_g.clone()
        for _ in range(49):
            g.replay()
        torch.accelerator.synchronize()
        df_ref = _diff_bytes(out_g, ref_out)
        df_rep = _diff_bytes(out_g, first)
    return (df_ref == 0 and df_rep == 0), df_ref, df_rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, choices=[1, 2], default=1)
    ap.add_argument("--m", nargs="+", type=int, default=[256, 512, 1024, 2048])
    ap.add_argument("--ring-mb", type=int, default=288)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    device = torch.device("cuda")
    tp_s = f"tp{args.tp}"
    print(
        f"Device: {torch.cuda.get_device_name(0)} | preset={_PRESET_NAME} | "
        f"ring_mb={args.ring_mb} | m={args.m}",
        flush=True,
    )

    # 1. Producer microbench: `split_act_planes` vs fused `split_act_planes_sxc`
    print(
        "\n=== PRODUCER MICROBENCH: split_act_planes vs split_act_planes_sxc ===",
        flush=True,
    )
    prod_results: dict[str, dict] = {}
    k_prod_list = [6656, 19968] if args.tp == 1 else [6656, 9984]
    for k in k_prod_list:
        for m in args.m:
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            qx, _, sx = int4_rdna4.act_quant(x)
            qp0 = split_act_planes(qx)
            qp1, sxc1 = v6b.split_act_planes_sxc(qx, sx)
            torch.accelerator.synchronize()
            assert _diff_bytes(qp0, qp1) == 0
            t_inc = _time_simple(lambda qx=qx: split_act_planes(qx), 4, 20)
            t_sxc = _time_simple(
                lambda qx=qx, sx=sx: v6b.split_act_planes_sxc(qx, sx), 4, 20
            )
            key = f"k{k}_m{m}"
            prod_results[key] = {
                "inc_us": round(t_inc, 3),
                "sxc_us": round(t_sxc, 3),
                "delta_us": round(t_sxc - t_inc, 3),
            }
            print(
                f"  K={k:5d} M={m:4d}: split={t_inc:6.2f} us | "
                f"split_sxc={t_sxc:6.2f} us | delta={t_sxc - t_inc:+6.2f} us",
                flush=True,
            )

    summary: dict[int, dict[str, dict]] = {}
    rec_pins: list[str] = []
    best_cfg_by_op_m: dict[tuple[str, int], v6b.R9700LargeMV6bConfig | None] = {}
    total_bad_db = 0
    total_late_jit = 0
    total_graph_pass = 0
    total_graph_fail = 0

    for op, n, k, calls, kind in OPS_BY_TP[args.tp]:
        ring = _make_cold_ring(n, k, args.ring_mb, device)
        slot_mb = (
            len(ring)
            * ((n * k // 2) + 2 * (n * (k // GROUP) * 2) + (n * (k // GROUP) * 8))
            / (1024 * 1024)
        )
        print(
            f"\n=== OP={tp_s}_{op} ({n}x{k}, {calls}x/chunk, {kind}) | "
            f"ring={len(ring)} slots ({slot_mb:.0f} MiB) ===",
            flush=True,
        )
        for m in args.m:
            g_cpu = torch.Generator(device="cpu").manual_seed(900 + m + n)
            x = (
                (torch.randn((m, k), generator=g_cpu) * 0.5)
                .to(torch.bfloat16)
                .to(device)
            )
            qx, xs, sx = int4_rdna4.act_quant(x)

            def _fake_gather(local_pk: torch.Tensor) -> torch.Tensor:
                return torch.cat([local_pk, local_pk * 1.25], dim=-1)

            par = args.tp == 2
            if kind == "w4a8_sw":

                def inc_fn(qw, ws, off, _fac, _par=par, qx=qx, sx=sx, xs=xs):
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
            else:

                def inc_fn(qw, ws, off, _fac, qx=qx, sx=sx, xs=xs):
                    return int4_rdna4.w4a8(qx, xs, sx, qw, ws, off)

            ref_out = inc_fn(*ring[0])
            torch.accelerator.synchronize()
            inc_us = _time_cold(inc_fn, ring, warmup=3, iters=args.iters)
            flops = 2.0 * m * n * k
            inc_tops = flops / (inc_us * 1e6)

            all_cfgs = v6b.V6B_GU_CONFIGS if kind == "w4a8_sw" else v6b.V6B_LIN_CONFIGS

            cands = [
                (cname, cfg)
                for cname, cfg in all_cfgs.items()
                if (m <= 384 or cfg.bm >= 48)
            ]

            best_name = "off"
            best_us = inc_us
            best_cfg = None
            cand_rows = []
            for cname, cfg in cands:
                if kind == "w4a8_sw":

                    def cand_fn(
                        qw, ws, off, fac, _cfg=cfg, _par=par, qx=qx, sx=sx, xs=xs
                    ):
                        return v6b.w4a8_largem_gu_v6b_quant(
                            qx,
                            xs,
                            sx,
                            qw,
                            ws,
                            off,
                            fac=fac,
                            single_round=False,
                            parallel=_par,
                            peak_gather=_fake_gather if _par else None,
                            config=_cfg,
                        )
                else:

                    def cand_fn(qw, ws, off, fac, _cfg=cfg, qx=qx, sx=sx, xs=xs):
                        return v6b.w4a8_largem_lin_v6b(
                            qx, xs, sx, qw, ws, off, fac=fac, config=_cfg
                        )

                got_out = cand_fn(*ring[0])
                torch.accelerator.synchronize()
                if isinstance(got_out, tuple):
                    db = sum(_diff_bytes(a, b) for a, b in zip(got_out, ref_out))
                else:
                    db = _diff_bytes(got_out, ref_out)
                if db != 0:
                    total_bad_db += 1
                    print(f"  [BAD_DB] M={m:4d} {cname}: diff_bytes={db}", flush=True)
                    cand_rows.append({"name": cname, "db": db, "us": None})
                    continue

                c_before = v6b.get_compile_count()
                cand_us = _time_cold(cand_fn, ring, warmup=3, iters=args.iters)
                c_after = v6b.get_compile_count()
                if c_after != c_before:
                    total_late_jit += c_after - c_before
                    print(
                        f"  [LATE_JIT] M={m:4d} {cname}: +{c_after - c_before}",
                        flush=True,
                    )

                tops = flops / (cand_us * 1e6)
                cand_rows.append(
                    {
                        "name": cname,
                        "db": 0,
                        "us": round(cand_us, 3),
                        "tops": round(tops, 2),
                        "speedup": round(inc_us / cand_us, 4),
                    }
                )
                if cand_us < best_us:
                    best_us = cand_us
                    best_name = cname
                    best_cfg = cfg

            # Verify 50x HIP-graph determinism on the winning candidate
            graph_status = "skip(off)"
            if best_cfg is not None:
                if kind == "w4a8_sw":

                    def win_fn(
                        qw, ws, off, fac, _cfg=best_cfg, _par=par, qx=qx, sx=sx, xs=xs
                    ):
                        return v6b.w4a8_largem_gu_v6b_quant(
                            qx,
                            xs,
                            sx,
                            qw,
                            ws,
                            off,
                            fac=fac,
                            single_round=False,
                            parallel=_par,
                            peak_gather=_fake_gather if _par else None,
                            config=_cfg,
                        )
                else:

                    def win_fn(qw, ws, off, fac, _cfg=best_cfg, qx=qx, sx=sx, xs=xs):
                        return v6b.w4a8_largem_lin_v6b(
                            qx, xs, sx, qw, ws, off, fac=fac, config=_cfg
                        )

                g_ok, df_ref, df_rep = _verify_hip_graph_50x(win_fn, ref_out, *ring[0])
                if g_ok:
                    total_graph_pass += 1
                    graph_status = "PASS(50x,0/0)"
                else:
                    total_graph_fail += 1
                    graph_status = f"FAIL(ref={df_ref},rep={df_rep})"

            best_cfg_by_op_m[(op, m)] = best_cfg
            rec_pins.append(f"{tp_s}_{op}:{m}={best_name}")
            delta_ms = (best_us - inc_us) * calls / 1000.0
            best_tops = flops / (best_us * 1e6)
            summary.setdefault(m, {})[op] = {
                "inc_us": round(inc_us, 3),
                "inc_tops": round(inc_tops, 2),
                "best_name": best_name,
                "best_us": round(best_us, 3),
                "best_tops": round(best_tops, 2),
                "delta_ms_52L": round(delta_ms, 3),
                "speedup": round(inc_us / best_us, 4),
                "graph": graph_status,
                "candidates": cand_rows,
            }
            print(
                f"  M={m:4d}: inc={inc_us:7.2f} us ({inc_tops:5.1f} TOPS) -> "
                f"best={best_name:28s} {best_us:7.2f} us ({best_tops:5.1f} TOPS) | "
                f"52L={delta_ms:+7.2f} ms ({inc_us / best_us:.4f}x)"
                f" | graph={graph_status}",
                flush=True,
            )
            for row in sorted(
                (r for r in cand_rows if r["us"] is not None), key=lambda r: r["us"]
            )[:4]:
                print(
                    f"      cand {row['name']:28s}: {row['us']:7.2f} us "
                    f"({row['tops']:5.1f} TOPS, {row['speedup']:.4f}x)",
                    flush=True,
                )
        del ring
        torch.accelerator.empty_cache()

    # 3. Chained MLP end-to-end verification at max M (default 2048)
    m_chain = max(args.m)
    gu_n = 39936 if args.tp == 1 else 19968
    dn_k = gu_n // 2
    print(
        f"\n=== CHAINED MLP (act_quant -> gu_quant -> down) AT M={m_chain} ===",
        flush=True,
    )
    ring_gu = _make_cold_ring(gu_n, 6656, args.ring_mb, device)
    ring_dn = _make_cold_ring(6656, dn_k, args.ring_mb, device)
    x_mlp = (torch.randn((m_chain, 6656), device=device) * 0.5).to(torch.bfloat16)
    par = args.tp == 2

    def _fg(local_pk: torch.Tensor) -> torch.Tensor:
        return torch.cat([local_pk, local_pk * 1.25], dim=-1)

    paired_ring = [
        (ring_gu[i % len(ring_gu)], ring_dn[i % len(ring_dn)])
        for i in range(max(len(ring_gu), len(ring_dn)))
    ]

    def chain_inc(g_slot, d_slot):
        qx, xs, sx = int4_rdna4.act_quant(x_mlp)
        hq, hs, hsx = int4_rdna4.w4a8_swiglu_quant(
            qx,
            xs,
            sx,
            g_slot[0],
            g_slot[1],
            g_slot[2],
            single_round=False,
            parallel=par,
            peak_gather=_fg if par else None,
        )
        return int4_rdna4.w4a8(hq, hs, hsx, d_slot[0], d_slot[1], d_slot[2])

    gu_win = best_cfg_by_op_m.get(("gu", m_chain))
    dn_win = best_cfg_by_op_m.get(("down", m_chain))

    def chain_v6b(g_slot, d_slot):
        qx, xs, sx = int4_rdna4.act_quant(x_mlp)
        if gu_win is not None:
            hq, hs, hsx = v6b.w4a8_largem_gu_v6b_quant(
                qx,
                xs,
                sx,
                g_slot[0],
                g_slot[1],
                g_slot[2],
                fac=g_slot[3],
                single_round=False,
                parallel=par,
                peak_gather=_fg if par else None,
                config=gu_win,
            )
        else:
            hq, hs, hsx = int4_rdna4.w4a8_swiglu_quant(
                qx,
                xs,
                sx,
                g_slot[0],
                g_slot[1],
                g_slot[2],
                single_round=False,
                parallel=par,
                peak_gather=_fg if par else None,
            )
        if dn_win is not None:
            return v6b.w4a8_largem_lin_v6b(
                hq,
                hs,
                hsx,
                d_slot[0],
                d_slot[1],
                d_slot[2],
                fac=d_slot[3],
                config=dn_win,
            )
        return int4_rdna4.w4a8(hq, hs, hsx, d_slot[0], d_slot[1], d_slot[2])

    y_ci = chain_inc(*paired_ring[0])
    y_cv = chain_v6b(*paired_ring[0])
    torch.accelerator.synchronize()
    chain_db = _diff_bytes(y_ci, y_cv)
    if chain_db != 0:
        total_bad_db += 1
    t_ci = _time_cold(chain_inc, paired_ring, warmup=3, iters=args.iters)
    t_cv = _time_cold(chain_v6b, paired_ring, warmup=3, iters=args.iters)
    print(
        f"  M={m_chain}: inc={t_ci:.2f} us -> v6b={t_cv:.2f} us | "
        f"52L={(t_cv - t_ci) * 52 / 1000.0:+.2f} ms "
                f"({t_ci / t_cv:.4f}x) | db={chain_db}",
        flush=True,
    )

    print(f"\n=== 52-LAYER TARGET GEMM SUMMARY ({_PRESET_NAME}) ===", flush=True)
    for m in args.m:
        inc_ms = sum(
            summary[m][op]["inc_us"] * 52 / 1000.0 for op in ("gu", "down", "qkv", "o")
        )
        best_ms = sum(
            summary[m][op]["best_us"] * 52 / 1000.0 for op in ("gu", "down", "qkv", "o")
        )
        print(
            f"  M={m:4d}: {inc_ms:7.2f} -> {best_ms:7.2f} ms/52L "
            f"({best_ms - inc_ms:+7.2f} ms, {inc_ms / best_ms:.4f}x)",
            flush=True,
        )
    print(f"RECOMMENDED_SPEC={','.join(rec_pins)}", flush=True)
    print(
        f"GATES: bad_db={total_bad_db} late_jit={total_late_jit} "
        f"graph_pass={total_graph_pass} graph_fail={total_graph_fail}",
        flush=True,
    )

    if args.json_out:
        payload = {
            "device": torch.cuda.get_device_name(0),
            "preset": _PRESET_NAME,
            "ring_mb": args.ring_mb,
            "producer": prod_results,
            "summary": summary,
            "chained_mlp": {
                "m": m_chain,
                "gu": gu_win.name if gu_win else "off",
                "down": dn_win.name if dn_win else "off",
                "inc_us": round(t_ci, 3),
                "v6b_us": round(t_cv, 3),
                "delta_ms_52L": round((t_cv - t_ci) * 52 / 1000.0, 3),
                "diff_bytes": chain_db,
            },
            "recommended_spec": ",".join(rec_pins),
            "gates": {
                "bad_db": total_bad_db,
                "late_jit": total_late_jit,
                "graph_pass": total_graph_pass,
                "graph_fail": total_graph_fail,
            },
        }
        with open(args.json_out, "w") as f:
            json.dump(payload, f, indent=2)
    return (
        0
        if (total_bad_db == 0 and total_late_jit == 0 and total_graph_fail == 0)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
