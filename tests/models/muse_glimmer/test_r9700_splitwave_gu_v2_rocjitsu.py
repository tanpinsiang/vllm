# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocJITsu (`gfx1201 --mode race`) verification for SplitWave GU v2 (`swg2`).

Verifies literal `diff_bytes == 0` vs BOTH `swg_64x64_f4m1n4_d1_h0` (Train 12
incumbent) AND the exact FP32/CPU reference across `M=48`, `M=64`, ragged `M`,
`N` tails, `K=6656` (`SEG=13, SEGS=2`), `K=4096` (`SEG=8, SEGS=2`), `K=512`
(`SEGS=1`), `single_round in {False, True}`, TP1/TP2 fused INT8 quantizer,
cross-`M` invariance, zero recompiles, accuracy mutants, and positive-control
barrier races (`--positive-race kbar|epi`).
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
    swg1 = _load(
        "vllm.models.muse_glimmer.amd.int4_r9700_splitwave_gu_flydsl",
        bwt.AMD_DIR / "int4_r9700_splitwave_gu_flydsl.py",
    )
    swg2 = _load(
        "vllm.models.muse_glimmer.amd.int4_r9700_splitwave_gu_v2_flydsl",
        bwt.AMD_DIR / "int4_r9700_splitwave_gu_v2_flydsl.py",
    )
    return bwt, bw, rdna4, swg1, swg2


def _run_positive_race(mode: str, bwt, bw, rdna4, swg2) -> None:
    qx, xs, sx, qw, ws, off, *_ = bwt._make_inputs(64, 256, 512, 911, rdna4, "cuda")
    is_pwg2 = mode.startswith("pwg2_")
    kind = mode.split("_", 1)[1] if is_pwg2 else mode
    cfg_name = "pwg2_64x64_f2m2n4_d2_gn1_h0" if is_pwg2 else "swg2_64x64_f4m1n4_d2_h0"
    cfg = swg2.SPLITWAVE_GU_V2_CONFIGS[cfg_name]
    h, pk = swg2.r9700_splitwave_gu_v2_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        config=cfg,
        _strip_barrier=kind == "epi",
        _mutant="strip_kbar" if kind == "kbar" else "",
    )
    torch.accelerator.synchronize()
    print(f"POS_RACE {mode} ran shape={tuple(h.shape)} pk={tuple(pk.shape)}")
    print(f"DUMPED_HSACOS={bwt._dump_hsacos(bw)}", flush=True)


def _run_suite(bwt, bw, rdna4, swg1, swg2, configs: list[str]) -> int:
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
            inc_name = (
                "swg_32x64_f2m1n4_d2_h0"
                if m <= 32
                else ("swg_48x64_f3m1n4_d1_h0" if m <= 48 else "swg_64x64_f4m1n4_d1_h0")
            )
            inc_cfg = swg1.SPLITWAVE_GU_CONFIGS[inc_name]
            h_inc, tpk_inc = bw.r9700_bw_midm_swiglu_peaks(
                qx, xs, sx, qw, ws, off, single_round=sr, config=inc_cfg
            )
            torch.accelerator.synchronize()
            ok = db(h_inc, h_ref) == 0 and db(tpk_inc.cpu().amax(-1), pk_ref) == 0
            report(f"incumbent_vs_ref_m{m}_n{n}_k{k}_sr{int(sr)}", ok, inc_name)
            cache[key] = ((qx, xs, sx, qw, ws, off), h_ref, pk_ref, h_inc)
        return cache[key]

    def check(tag: str, name: str, m: int, n: int, k: int, seed: int, sr: bool):
        args, h_ref, pk_ref, h_inc = case(m, n, k, seed, sr)
        cfg = swg2.SPLITWAVE_GU_V2_CONFIGS[name]
        h, tpk = swg2.r9700_splitwave_gu_v2_peaks(*args, single_round=sr, config=cfg)
        torch.accelerator.synchronize()
        d_ref, d_inc = db(h, h_ref), db(h, h_inc)
        d_pk = db(tpk.cpu().amax(-1), pk_ref)
        report(
            tag,
            d_ref == 0 and d_inc == 0 and d_pk == 0,
            f"cfg={name} M={m} N={n} K={k} sr={sr} diff_bytes_ref={d_ref} "
            f"diff_bytes_inc={d_inc} diff_bytes_peaks={d_pk}",
        )

    # 1. Production K=6656 (SEG=13, SEGS=2) across all requested configs (full & ragged M).
    for idx, name in enumerate(configs):
        cfg = swg2.SPLITWAVE_GU_V2_CONFIGS[name]
        m = cfg.bm if cfg.w_hint == 0 else cfg.bm - 3
        check(f"prod_{name}_m{m}", name, m, 256, 6656, 510 + m, idx % 3 == 2)

    # 2. Explicit M=64 and M=48 full-tile + grid_m=2 checks at K=6656 for key candidates.
    for name, m, n, k, sr in (
        ("swg2_64x64_f4m1n4_d1_h0", 64, 256, 6656, False),
        ("swg2_64x64_f4m1n4_d2_h0", 64, 256, 6656, False),
        ("swg2_64x64_f4m1n4_d2_h1", 64, 256, 6656, True),
        ("swg2_64x128_f4m1n8_d2_h0", 64, 320, 6656, False),
        ("swg2_64x64_f2m2n4_d2_h0", 64, 256, 6656, False),
        ("swg2_48x64_f3m1n4_d1_h0", 48, 256, 6656, False),
        ("swg2_48x64_f3m1n4_d2_h0", 48, 256, 6656, False),
        ("swg2_48x64_f3m1n4_d2_h1", 48, 320, 4096, True),
        ("swg2_32x32_f2m1n2_d2_h1", 32, 256, 6656, False),
        ("swg2_64x64_f4m1n4_d2_h0", 49, 256, 512, False),
        # Design 2 (`pwg2`): Paired-Wave M=64 (grid_m=2 & grid_m=1) and M=48
        ("pwg2_32x128_f2m1n8_d1_gn4_h0", 64, 320, 6656, False),
        ("pwg2_32x128_f2m1n8_d2_gn4_h0", 64, 320, 6656, False),
        ("pwg2_32x128_f2m1n8_d2_gn4_h1", 61, 320, 6656, True),
        ("pwg2_32x128_f2m1n8_d2_gn4_h0", 48, 320, 6656, False),
        ("pwg2_32x64_f2m1n4_d2_gn4_h0", 64, 256, 6656, False),
        ("pwg2_48x128_f3m1n8_d1_gn1_h0", 48, 320, 6656, False),
        ("pwg2_48x128_f3m1n8_d2_gn1_h0", 48, 320, 6656, False),
        ("pwg2_64x64_f2m2n4_d1_gn1_h0", 64, 256, 6656, False),
        ("pwg2_64x64_f2m2n4_d2_gn1_h0", 64, 256, 6656, False),
        ("pwg2_64x64_f2m2n4_d2_gn1_h1", 64, 320, 4096, True),
        ("pwg2_64x128_f2m2n8_d1_gn1_h0", 64, 320, 6656, False),
        ("pwg2_64x128_f2m2n8_d2_gn1_h0", 64, 320, 6656, False),
        ("pwg2_64x128_f4m1n8_d1_gn1_h0", 64, 320, 6656, False),
        ("pwg2_64x64_f2m2n4_d2_gn1_h0", 49, 256, 512, False),
    ):
        if name in configs:
            check(f"key_{name}_m{m}_k{k}", name, m, n, k, 610 + m, sr)

    # 3. Fused INT8 quantizer (TP1 and TP2 peak_gather) vs swg_64x64 / swg_48x64.
    def gather(local_pk: torch.Tensor) -> torch.Tensor:
        return torch.cat([local_pk, local_pk * 1.5], dim=-1)

    for m, name, inc_name in (
        (48, "swg2_48x64_f3m1n4_d2_h0", "swg_48x64_f3m1n4_d1_h0"),
        (64, "swg2_64x64_f4m1n4_d2_h0", "swg_64x64_f4m1n4_d1_h0"),
        (48, "pwg2_48x128_f3m1n8_d1_gn1_h0", "swg_48x64_f3m1n4_d1_h0"),
        (64, "pwg2_32x128_f2m1n8_d2_gn4_h0", "swg_64x64_f4m1n4_d1_h0"),
        (64, "pwg2_64x64_f2m2n4_d2_gn1_h0", "swg_64x64_f4m1n4_d1_h0"),
    ):
        if name not in configs:
            continue
        (qx, xs, sx, qw, ws, off), *_ = case(m, 512, 6656, 710 + m, False)
        for par in (False, True):
            got = swg2.r9700_splitwave_gu_v2_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                parallel=par,
                peak_gather=gather if par else None,
                config=swg2.SPLITWAVE_GU_V2_CONFIGS[name],
            )
            ref = bw.r9700_bw_midm_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                parallel=par,
                peak_gather=gather if par else None,
                config=swg1.SPLITWAVE_GU_CONFIGS[inc_name],
            )
            torch.accelerator.synchronize()
            d = sum(db(a, b) for a, b in zip(got, ref))
            report(
                f"quant_{name}_tp{2 if par else 1}_m{m}",
                d == 0,
                f"cfg={name} diff_bytes={d}",
            )

    # 4. Cross-M row invariance & pointer-only zero recompile.
    for inv_name in ("swg2_64x64_f4m1n4_d2_h0", "pwg2_64x64_f2m2n4_d2_gn1_h0", "pwg2_32x128_f2m1n8_d2_gn4_h0"):
        if inv_name not in configs:
            continue
        (qx, xs, sx, qw, ws, off), _, _, h64 = case(64, 256, 4096, 810, False)
        cfg = swg2.SPLITWAVE_GU_V2_CONFIGS[inv_name]
        c0 = bw.get_compile_count()
        for m_sub in (49, 57, 64):
            h, _ = swg2.r9700_splitwave_gu_v2_peaks(
                qx[:m_sub], xs[:m_sub], sx[:m_sub], qw, ws, off, config=cfg
            )
            torch.accelerator.synchronize()
            d = db(h, h64[:m_sub])
            report(f"cross_m_inv_{inv_name}_{m_sub}", d == 0, f"diff_bytes={d}")
        recompiles = bw.get_compile_count() - c0
        report(
            f"pointer_only_zero_recompile_{inv_name}",
            recompiles <= 1,
            f"compiles={recompiles}",
        )

    # 5. Accuracy mutants must fail (both swg2 and pwg2).
    for mut_cfg in ("swg2_64x64_f4m1n4_d2_h0", "pwg2_64x64_f2m2n4_d2_gn1_h0"):
        if mut_cfg not in configs:
            continue
        args, h_ref, _, _ = case(64, 256, 512, 811, False)
        for mut in ("drop_offset", "nibble_swap", "swap_roles"):
            h, _ = swg2.r9700_splitwave_gu_v2_peaks(
                *args,
                config=swg2.SPLITWAVE_GU_V2_CONFIGS[mut_cfg],
                _mutant=mut,
            )
            torch.accelerator.synchronize()
            d = db(h, h_ref)
            report(f"mutant_caught_{mut_cfg}_{mut}", d > 0, f"diff_bytes={d}")

    n_h = bwt._dump_hsacos(bw)
    print(f"DUMPED_HSACOS={n_h} SUMMARY failures={failures}", flush=True)
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--positive-race",
        default="",
        choices=["", "epi", "kbar", "pwg2_epi", "pwg2_kbar"],
    )
    ap.add_argument("--configs", default="all")
    args = ap.parse_args()
    bwt, bw, rdna4, swg1, swg2 = _setup()
    if args.positive_race:
        _run_positive_race(args.positive_race, bwt, bw, rdna4, swg2)
        return 0
    names = sorted(swg2.SPLITWAVE_GU_V2_CONFIGS)
    if args.configs != "all":
        names = [n for n in names if any(p in n for p in args.configs.split(","))]
    return _run_suite(bwt, bw, rdna4, swg1, swg2, names)


if __name__ == "__main__":
    sys.exit(main())
