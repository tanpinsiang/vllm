# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocJITsu (`gfx1201 --mode race`) verification for the split-wave gate+up kernel.

Every `SPLITWAVE_GU_CONFIGS` tile runs at the production `K=6656` (`SEG=13`,
`SEGS=2`) and must match, byte for byte, both an independent CPU exact reference
and the live R9700 BW mid-M v1 incumbent (`ldsx_sw` / `reg_sw`). Also covered:
`M` boundaries, `N` tails, `SEGS=1`, `single_round`, the fused INT8 quantizer
(TP1 and TP2 `peak_gather`), cross-`M` row invariance, zero recompiles across
`M`, accuracy mutants that must fail, and `--positive-race` barrier controls.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
if os.environ.get("VLLM_REPO_ROOT"):
    _HERE = Path(os.environ["VLLM_REPO_ROOT"]) / "tests" / "models" / "muse_glimmer"

INCUMBENT = {
    32: "ldsx_sw_32x32_m2n2_h0",
    48: "reg_sw_48x64_m3n4_h0",
    64: "ldsx_sw_64x64_m4n4_h1",
}


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _setup():
    bwt = _load(
        "_r9700_bw_midm_v1_rocjitsu", _HERE / "test_r9700_bw_midm_v1_rocjitsu.py"
    )
    bw, rdna4 = bwt._setup_imports()
    swg = _load(
        "vllm.models.muse_glimmer.amd.int4_r9700_splitwave_gu_flydsl",
        bwt.AMD_DIR / "int4_r9700_splitwave_gu_flydsl.py",
    )
    return bwt, bw, rdna4, swg


def _bucket(m: int) -> int:
    return 32 if m <= 32 else (48 if m <= 48 else 64)


def _run_positive_race(mode: str, bwt, bw, rdna4, swg) -> None:
    qx, xs, sx, qw, ws, off, *_ = bwt._make_inputs(48, 256, 512, 901, rdna4, "cuda")
    cfg = swg.SPLITWAVE_GU_CONFIGS["swg_48x64_f3m1n4_d2_h1"]
    h, pk = bw.r9700_bw_midm_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        config=cfg,
        _strip_barrier=mode == "epi",
        _mutant="strip_kbar" if mode == "kbar" else "",
    )
    torch.accelerator.synchronize()
    print(f"POS_RACE {mode} ran shape={tuple(h.shape)} pk={tuple(pk.shape)}")
    print(f"DUMPED_HSACOS={bwt._dump_hsacos(bw)}", flush=True)


def _run_suite(bwt, bw, rdna4, swg, configs: list[str]) -> int:
    failures = 0

    def report(tag: str, ok: bool, detail: str) -> None:
        nonlocal failures
        failures += not ok
        print(f"VALUE {tag} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    db = bwt._diff_bytes
    cache: dict[tuple, tuple] = {}

    def case(m: int, n: int, k: int, seed: int, sr: bool):
        key = (m, n, k, seed, sr)
        if key not in cache:
            qx, xs, sx, qw, ws, off, raw_c, ws_c, off_c = bwt._make_inputs(
                m, n, k, seed, rdna4, "cuda"
            )
            y = bwt._cpu_exact_w4a8_ref(
                qx, xs, sx, raw_c, ws_c, off_c, bw.segment_groups
            )
            h_ref, pk_ref = bwt._ref_swiglu_peaks(y, sr)
            inc_cfg = bw.SWIGLU_CONFIGS[INCUMBENT[_bucket(m)]]
            h_inc, tpk_inc = bw.r9700_bw_midm_swiglu_peaks(
                qx, xs, sx, qw, ws, off, single_round=sr, config=inc_cfg
            )
            torch.accelerator.synchronize()
            ok = db(h_inc, h_ref) == 0 and db(tpk_inc.cpu().amax(-1), pk_ref) == 0
            report(f"incumbent_vs_ref_m{m}_n{n}_k{k}_sr{int(sr)}", ok, inc_cfg.family)
            cache[key] = ((qx, xs, sx, qw, ws, off), h_ref, pk_ref, h_inc)
        return cache[key]

    def check(tag: str, name: str, m: int, n: int, k: int, seed: int, sr: bool):
        args, h_ref, pk_ref, h_inc = case(m, n, k, seed, sr)
        cfg = swg.SPLITWAVE_GU_CONFIGS[name]
        h, tpk = bw.r9700_bw_midm_swiglu_peaks(*args, single_round=sr, config=cfg)
        torch.accelerator.synchronize()
        d_ref, d_inc = db(h, h_ref), db(h, h_inc)
        d_pk = db(tpk.cpu().amax(-1), pk_ref)
        report(
            tag,
            d_ref == 0 and d_inc == 0 and d_pk == 0,
            f"cfg={name} M={m} N={n} K={k} sr={sr} diff_bytes_ref={d_ref} "
            f"diff_bytes_incumbent={d_inc} diff_bytes_peaks={d_pk}",
        )

    # 1. Every tile at production K=6656 (SEG=13, SEGS=2): full and ragged M.
    for idx, name in enumerate(configs):
        cfg = swg.SPLITWAVE_GU_CONFIGS[name]
        m = cfg.bm if cfg.w_hint else cfg.bm - 3
        check(f"prod_{name}_m{m}", name, m, 256, 6656, 500 + m, idx % 3 == 2)

    # 2. Boundaries: M=17, N tails (partial last workgroup), SEGS=1, SEG=8.
    for tag, name, m, n, k, sr in (
        ("m17_k512", "swg_32x64_f2m1n4_d1_h1", 17, 256, 512, False),
        ("m28_ntail_k512", "swg_32x64_f2m1n4_d2_h0", 28, 320, 512, False),
        ("m32_ntail_n8_k512", "swg_32x128_f2m1n8_d1_h1", 32, 320, 512, True),
        ("m44_ntail_k4096", "swg_48x64_f3m1n4_d2_h1", 44, 320, 4096, False),
        ("m48_n2_k4096", "swg_48x32_f3m1n2_d2_h0", 48, 256, 4096, True),
        ("m49_k512", "swg_64x64_f4m1n4_d1_h1", 49, 256, 512, False),
        ("m60_mh2_ntail_k4096", "swg_64x64_f2m2n4_d2_h1", 60, 320, 4096, False),
    ):
        check(f"edge_{tag}", name, m, n, k, 600 + m, sr)

    # 3. Fused INT8 quantizer, TP1 and TP2 (`peak_gather`), vs live incumbent.
    def gather(local_pk: torch.Tensor) -> torch.Tensor:
        return torch.cat([local_pk, local_pk * 1.5], dim=-1)

    for m, name in (
        (32, "swg_32x64_f2m1n4_d2_h0"),
        (48, "swg_48x64_f3m1n4_d2_h0"),
        (64, "swg_64x64_f4m1n4_d2_h0"),
    ):
        (qx, xs, sx, qw, ws, off), *_ = case(m, 512, 6656, 700 + m, False)
        for par in (False, True):
            outs = [
                bw.r9700_bw_midm_swiglu_quant(
                    qx,
                    xs,
                    sx,
                    qw,
                    ws,
                    off,
                    parallel=par,
                    peak_gather=gather if par else None,
                    config=c,
                )
                for c in (
                    swg.SPLITWAVE_GU_CONFIGS[name],
                    bw.SWIGLU_CONFIGS[INCUMBENT[m]],
                )
            ]
            torch.accelerator.synchronize()
            d = sum(db(a, b) for a, b in zip(*outs))
            report(
                f"quant_tp{2 if par else 1}_m{m}", d == 0, f"cfg={name} diff_bytes={d}"
            )

    # 4. Cross-M row invariance: rows of M=17 and M=29 equal rows of M=32.
    (qx, xs, sx, qw, ws, off), _, _, h32 = case(32, 256, 4096, 800, False)
    cfg = swg.SPLITWAVE_GU_CONFIGS["swg_32x64_f2m1n4_d2_h1"]
    swg_compiles = bw.get_compile_count()
    for m_sub in (17, 29, 32):
        h, _ = bw.r9700_bw_midm_swiglu_peaks(
            qx[:m_sub], xs[:m_sub], sx[:m_sub], qw, ws, off, config=cfg
        )
        torch.accelerator.synchronize()
        d = db(h, h32[:m_sub])
        report(f"cross_m_inv_{m_sub}", d == 0, f"diff_bytes={d}")
    recompiles = bw.get_compile_count() - swg_compiles
    report("pointer_only_zero_recompile", recompiles <= 1, f"compiles={recompiles}")

    # 5. Accuracy mutants must be caught.
    args, h_ref, _, _ = case(48, 256, 4096, 801, False)
    for mut in ("drop_offset", "nibble_swap", "swap_roles"):
        h, _ = bw.r9700_bw_midm_swiglu_peaks(
            *args,
            config=swg.SPLITWAVE_GU_CONFIGS["swg_48x64_f3m1n4_d1_h1"],
            _mutant=mut,
        )
        torch.accelerator.synchronize()
        d = db(h, h_ref)
        report(f"mutant_caught_{mut}", d > 0, f"diff_bytes={d}")

    n_h = bwt._dump_hsacos(bw)
    print(f"DUMPED_HSACOS={n_h} SUMMARY failures={failures}", flush=True)
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positive-race", default="", choices=["", "epi", "kbar"])
    ap.add_argument("--configs", default="all")
    args = ap.parse_args()
    bwt, bw, rdna4, swg = _setup()
    if args.positive_race:
        _run_positive_race(args.positive_race, bwt, bw, rdna4, swg)
        return 0
    names = sorted(swg.SPLITWAVE_GU_CONFIGS)
    if args.configs != "all":
        names = [n for n in names if any(p in n for p in args.configs.split(","))]
    return _run_suite(bwt, bw, rdna4, swg, names)


if __name__ == "__main__":
    sys.exit(main())
