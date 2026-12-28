# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` + `rj_waitcheck` verification for `int4_strix_midm_flydsl`
on Strix Halo (`gfx1151`): Design 1 (`reg_paired` / `reg_sw_p`) and Design 2
(`alds_paired` / `alds_sw_p`), literal `diff_bytes == 0` vs shipped `int4_rdna3`
across `BM in {32, 48, 64, 96}`, `seg_parts in {1, 4}`, `single_round in
{False, True}`, non-multiple `M` (incl. `M=1, 49, 97`), dynamic-M zero-retrace,
accuracy mutants, and 3 positive barrier race controls.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import re
import sys
import types
from pathlib import Path

import torch

_p = Path(__file__).resolve()
_default_root = (
    _p.parents[3]
    if len(_p.parents) > 3 and (_p.parents[3] / "vllm").is_dir()
    else Path(__file__).resolve().parents[3]
)
REPO_ROOT = Path(os.environ.get("VLLM_REPO_ROOT", str(_default_root)))
AMD_DIR = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd"
GROUP = 256


def _setup_imports():
    pkg_ver = types.ModuleType("packaging.version")
    pkg_ver.Version = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s)))
    pkg = types.ModuleType("packaging")
    pkg.version = pkg_ver
    sys.modules.setdefault("packaging", pkg)
    sys.modules.setdefault("packaging.version", pkg_ver)

    for mod_name, path in [
        ("vllm", [str(REPO_ROOT / "vllm")]),
        ("vllm.models", [str(REPO_ROOT / "vllm" / "models")]),
        (
            "vllm.models.muse_glimmer",
            [str(REPO_ROOT / "vllm" / "models" / "muse_glimmer")],
        ),
        ("vllm.models.muse_glimmer.amd", [str(AMD_DIR)]),
        ("vllm.platforms", [str(REPO_ROOT / "vllm" / "platforms")]),
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = path
            sys.modules[mod_name] = m

    if "vllm.logger" not in sys.modules:
        lg = types.ModuleType("vllm.logger")

        def _init_logger(name: str):
            log = logging.getLogger(name)
            if not hasattr(log, "info_once"):
                log.info_once = log.info  # type: ignore[attr-defined]
            return log

        lg.init_logger = _init_logger
        sys.modules["vllm.logger"] = lg

    if "vllm.platforms.rocm" not in sys.modules:
        rocm = types.ModuleType("vllm.platforms.rocm")
        rocm.on_gfx1151 = lambda: True
        rocm.on_gfx1100 = lambda: False
        rocm.on_gfx1201 = lambda: False
        rocm._ON_GFX950 = False
        sys.modules["vllm.platforms.rocm"] = rocm

    if "vllm.envs" not in sys.modules:
        envs = types.ModuleType("vllm.envs")
        envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC = "auto"
        envs.VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB = 0
        envs.VLLM_ROCM_GLIMMER_GFX1100_TUNED_WMMA = False
        sys.modules["vllm.envs"] = envs
        sys.modules["vllm"].envs = envs

    if "vllm.models.muse_glimmer.amd.int4" not in sys.modules:
        ik = types.ModuleType("vllm.models.muse_glimmer.amd.int4")
        ik.Int4Kernels = lambda **kw: types.SimpleNamespace(**kw)
        sys.modules["vllm.models.muse_glimmer.amd.int4"] = ik

    def _load(name: str, path: Path):
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    rk = _load(
        "vllm.models.muse_glimmer.amd.int4_rdna3_kernels",
        AMD_DIR / "int4_rdna3_kernels.py",
    )
    rdna3 = _load(
        "vllm.models.muse_glimmer.amd.int4_rdna3",
        AMD_DIR / "int4_rdna3.py",
    )
    sm = _load(
        "vllm.models.muse_glimmer.amd.int4_strix_midm_flydsl",
        AMD_DIR / "int4_strix_midm_flydsl.py",
    )
    return sm, rk, rdna3.pack


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().reshape(-1).view(torch.uint8)
    bb = b.cpu().contiguous().reshape(-1).view(torch.uint8)
    assert ab.shape == bb.shape
    return int((ab != bb).sum().item())


def _make_realistic_inputs(m: int, n: int, k: int, seed: int, pack_fn):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_f = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.65
    out_m = torch.rand((m, k), generator=g) < 0.02
    x_f = x_f + out_m.to(torch.float32) * torch.randn((m, k), generator=g) * 10.0
    row_scales = torch.exp(torch.linspace(-1.4, 1.6, m))
    x_f = x_f * row_scales.unsqueeze(1)
    if m >= 3:
        x_f[0, :16] = 0.0
        x_f[m - 1, -16:] = torch.tensor(
            [16.5, -19.0, 0.0, 0.004, -0.004, 11.25, -6.75, 2.5] * 2
        )
    x_bf = x_f.to(torch.bfloat16)

    codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    w_packed_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    groups = k // GROUP
    ws = (torch.rand((n, groups), generator=g) * 0.08 + 0.005).to(torch.float16)
    off = (torch.randn((n, groups), generator=g) * 0.6 - 7.5).to(torch.float16)
    qw, ws_p, off_p = pack_fn("w4a8", w_packed_u8, ws, off)
    return x_bf.cuda(), qw.cuda(), ws_p.cuda(), off_p.cuda()


def _ref_w4a8(rk, qx, xs, sx, qw, ws, off, seg_parts: int) -> torch.Tensor:
    return rk.wmma(qx, xs, sx, qw, ws, off, 2, seg_parts, 2, 32)


def _ref_swiglu_quant(
    rk, qx, xs, sx, qw, ws, off, single_round: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact shipped BF16 SwiGLU reference matching `w4a8(split=1)` + `silu_and_mul` + `act_quant`!
    h_ref, tp_ref = rk.wmma_swiglu(qx, xs, sx, qw, ws, off, 2, 1, 4, single_round=single_round)
    return rk.peak_act_quant(h_ref, tp_ref)


def _dump_hsacos(mod_list) -> int:
    dump_dir = os.environ.get("RG_DUMP", "")
    if not dump_dir:
        return 0
    os.makedirs(dump_dir, exist_ok=True)
    n_dumped = 0
    seen_hashes: set[int] = set()
    for mod in mod_list:
        comp_dict = getattr(mod, "_compiled", None)
        if not isinstance(comp_dict, dict):
            continue
        for k, comp in comp_dict.items():
            b = (
                comp.binaries()
                if callable(getattr(comp, "binaries", None))
                else getattr(comp, "binaries", None)
            )
            if isinstance(b, dict):
                items = list(b.items())
            elif isinstance(b, (bytes, bytearray)):
                items = [(str(k), b)]
            else:
                continue
            for name, data in items:
                if not isinstance(data, (bytes, bytearray)) or data[:4] != b"\x7fELF":
                    continue
                h = hash(bytes(data))
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))[:120]
                out = os.path.join(dump_dir, f"{n_dumped:03d}_{safe}.hsaco")
                with open(out, "wb") as f:
                    f.write(data)
                n_dumped += 1
    return n_dumped


def run_verify() -> int:
    sm, rk, pack_fn = _setup_imports()
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"VALUE {tag} {status} {detail}", flush=True)

    # --- Part 1: W4A8 GEMM (`reg_paired` + `alds_paired`, BM=32/48/64/96, s4 & s1) ---
    gemm_cases = [
        ("reg_32x32_m33_s4", "reg_32x32_1x2_tm2_tn1", 33, 128, 1280, 4, 101),
        ("reg_32x64_2x4_m32_s4", "reg_32x64_2x4_tm1_tn1", 32, 160, 1024, 4, 102),
        ("reg_48x32_tm3_m49_s4", "reg_48x32_1x2_tm3_tn1", 49, 128, 1280, 4, 103),
        ("reg_48x64_3x2_m48_s4", "reg_48x64_3x2_tm1_tn2", 48, 160, 1280, 4, 104),
        ("reg_48x128_3x4_m49_s1", "reg_48x128_3x4_tm1_tn2", 49, 160, 1024, 1, 105),
        ("reg_64x32_2x2_m65_s4", "reg_64x32_2x2_tm2_tn1", 65, 128, 1280, 4, 106),
        ("reg_64x32_tm4_m64_s4", "reg_64x32_1x2_tm4_tn1", 64, 128, 1024, 4, 107),
        ("reg_64x64_2x2_tn2_m65_s4", "reg_64x64_2x2_tm2_tn2", 65, 160, 1280, 4, 108),
        ("reg_64x128_4x4_m64_s1", "reg_64x128_4x4_tm1_tn2", 64, 160, 1024, 1, 109),
        ("reg_96x64_3x4_m97_s4", "reg_96x64_3x4_tm2_tn1", 97, 160, 1024, 4, 110),
        ("alds_32x32_m1_s4", "alds_32x32_2x2_tm1_tn1", 1, 128, 1024, 4, 201),
        ("alds_32x128_m35_s4", "alds_32x128_2x4_tm1_tn2", 35, 160, 1280, 4, 202),
        ("alds_48x32_3x2_m49_s4", "alds_48x32_3x2_tm1_tn1", 49, 128, 1280, 4, 203),
        ("alds_48x64_3x2_m48_s4", "alds_48x64_3x2_tm1_tn2", 48, 160, 1280, 4, 204),
        ("alds_48x64_1x4_tm3_m50_s4", "alds_48x64_1x4_tm3_tn1", 50, 160, 1024, 4, 205),
        ("alds_48x128_3x4_m49_s1", "alds_48x128_3x4_tm1_tn2", 49, 160, 1024, 1, 206),
        ("alds_64x32_2x2_m65_s4", "alds_64x32_2x2_tm2_tn1", 65, 128, 1280, 4, 207),
        ("alds_64x32_4x2_m64_s4", "alds_64x32_4x2_tm1_tn1", 64, 128, 1024, 4, 208),
        ("alds_64x64_2x4_m65_s4", "alds_64x64_2x4_tm2_tn1", 65, 160, 1280, 4, 209),
        ("alds_64x128_2x4_m64_s4", "alds_64x128_2x4_tm2_tn2", 64, 160, 1024, 4, 210),
        ("alds_64x128_4x4_m65_s1", "alds_64x128_4x4_tm1_tn2", 65, 160, 1024, 1, 211),
        ("alds_96x64_3x4_m97_s4", "alds_96x64_3x4_tm2_tn1", 97, 160, 1024, 4, 212),
        ("alds_96x64_2x4_tm3_m97_s4", "alds_96x64_2x4_tm3_tn1", 97, 160, 1024, 4, 213),
    ]
    for tag, cname, m, n, k, sp, seed in gemm_cases:
        x, qw, ws, off = _make_realistic_inputs(m, n, k, seed, pack_fn)
        qx, xs, sx = rk.act_quant(x)
        y_ref = _ref_w4a8(rk, qx, xs, sx, qw, ws, off, sp)
        y_got = sm.strix_midm_w4a8(
            qx, xs, sx, qw, ws, off, config=sm.GEMM_CONFIGS[cname], seg_parts=sp
        )
        torch.cuda.synchronize()
        db = _diff_bytes(y_got, y_ref)
        finite = bool(torch.isfinite(y_got.cpu().float()).all().item())
        nz = bool(y_got.cpu().float().abs().max().item() > 1e-3)
        report(tag, db == 0 and finite and nz, f"diff_bytes={db} finite={finite}")

    # --- Part 2: PAIRED-WAVE Fused SwiGLU + Quant (`reg_sw_p` + `alds_sw_p`) ---
    sw_cases = [
        ("reg_swp_32x32_tm2_sr0", "reg_swp_32x32_1x2_tm2", 33, 512, 1024, False, 301),
        ("reg_swp_48x32_3x2_sr0", "reg_swp_48x32_3x2_tm1", 49, 512, 1024, False, 302),
        ("reg_swp_48x64_1x4_tm3_sr1", "reg_swp_48x64_1x4_tm3", 49, 512, 1024, True, 303),
        ("reg_swp_64x32_4x2_sr0", "reg_swp_64x32_4x2_tm1", 65, 512, 1024, False, 304),
        ("reg_swp_64x64_2x4_tm2_c32", "reg_swp_64x64_2x4_tm2_c32", 65, 512, 1024, False, 305),
        ("reg_swp_96x64_3x4_tm2", "reg_swp_96x64_3x4_tm2", 97, 512, 1024, False, 306),
        ("alds_swp_32x32_m1_sr0", "alds_swp_32x32_2x2_tm1", 1, 512, 1024, False, 401),
        ("alds_swp_48x32_3x2_m49_sr0", "alds_swp_48x32_3x2_tm1", 49, 512, 1024, False, 402),
        ("alds_swp_48x64_3x4_m48_sr1", "alds_swp_48x64_3x4_tm1", 48, 512, 1024, True, 403),
        ("alds_swp_48x64_1x4_tm3_m49", "alds_swp_48x64_1x4_tm3", 49, 512, 1024, False, 404),
        ("alds_swp_64x32_4x2_m65_c32", "alds_swp_64x32_4x2_tm1_c32", 65, 512, 1024, False, 405),
        ("alds_swp_64x64_2x4_tm2_m65", "alds_swp_64x64_2x4_tm2", 65, 512, 1024, False, 406),
        ("alds_swp_96x64_3x4_m97", "alds_swp_96x64_3x4_tm2", 97, 512, 1024, False, 407),
        ("alds_swp_96x64_2x4_tm3_m97", "alds_swp_96x64_2x4_tm3", 97, 512, 1024, False, 408),
    ]
    for tag, cname, m, n, k, sr, seed in sw_cases:
        x, qw, ws, off = _make_realistic_inputs(m, n, k, seed, pack_fn)
        qx, xs, sx = rk.act_quant(x)
        rq, rxs, rsx = _ref_swiglu_quant(rk, qx, xs, sx, qw, ws, off, sr)
        gq, gxs, gsx = sm.strix_midm_swiglu_quant(
            qx, xs, sx, qw, ws, off, single_round=sr, config=sm.SWIGLU_CONFIGS[cname]
        )
        torch.cuda.synchronize()
        db_q = _diff_bytes(gq, rq)
        db_xs = _diff_bytes(gxs, rxs)
        db_sx = _diff_bytes(gsx, rsx)
        nz = bool(gq.cpu().float().abs().max().item() > 0)
        report(
            tag,
            db_q == 0 and db_xs == 0 and db_sx == 0 and nz,
            f"db_q={db_q} db_xs={db_xs} db_sx={db_sx}",
        )

    # --- Part 3: Dynamic-M zero-retrace check (pointer-only ABI) ---
    x_d, qw_d, ws_d, off_d = _make_realistic_inputs(53, 512, 1024, 555, pack_fn)
    qx_d, xs_d, sx_d = rk.act_quant(x_d)
    c0 = sm.get_compile_count()
    gq_d, gxs_d, gsx_d = sm.strix_midm_swiglu_quant(
        qx_d, xs_d, sx_d, qw_d, ws_d, off_d,
        single_round=False,
        config=sm.SWIGLU_CONFIGS["alds_swp_48x32_3x2_tm1"],
    )
    torch.cuda.synchronize()
    c_delta = sm.get_compile_count() - c0
    rq_d, rxs_d, rsx_d = _ref_swiglu_quant(rk, qx_d, xs_d, sx_d, qw_d, ws_d, off_d, False)
    torch.cuda.synchronize()
    db_dyn = _diff_bytes(gq_d, rq_d) + _diff_bytes(gxs_d, rxs_d) + _diff_bytes(gsx_d, rsx_d)
    report("dynamic_m_zero_retrace", c_delta == 0 and db_dyn == 0, f"compile_delta={c_delta} db={db_dyn}")

    # --- Part 4: Positive accuracy mutants (MUST produce large diff_bytes > 0) ---
    x_m, qw_m, ws_m, off_m = _make_realistic_inputs(48, 512, 1024, 901, pack_fn)
    qx_m, xs_m, sx_m = rk.act_quant(x_m)
    y_m_ref = _ref_w4a8(rk, qx_m, xs_m, sx_m, qw_m, ws_m, off_m, 4)
    y_m1 = sm.strix_midm_w4a8(
        qx_m, xs_m, sx_m, qw_m, ws_m, off_m,
        config=sm.GEMM_CONFIGS["alds_48x64_3x2_tm1_tn2"],
        seg_parts=4,
        _mutant="drop_k_tail",
    )
    rq_m, _, _ = _ref_swiglu_quant(rk, qx_m, xs_m, sx_m, qw_m, ws_m, off_m, False)
    gq_m, _, _ = sm.strix_midm_swiglu_quant(
        qx_m, xs_m, sx_m, qw_m, ws_m, off_m,
        single_round=False,
        config=sm.SWIGLU_CONFIGS["alds_swp_48x32_3x2_tm1"],
        _mutant="drop_k_tail",
    )
    torch.cuda.synchronize()
    db_m1 = _diff_bytes(y_m1, y_m_ref)
    db_m2 = _diff_bytes(gq_m, rq_m)
    report("mutant_alds_w4a8_drop_k_tail", db_m1 > 1000, f"diff_bytes={db_m1}")
    report("mutant_alds_swp_drop_k_tail", db_m2 > 1000, f"diff_bytes={db_m2}")

    n_hsaco = _dump_hsacos([sm])
    print(f"DUMPED_HSACOS={n_hsaco}", flush=True)
    return 0 if fails == 0 else 1


def run_race_control(which: str) -> int:
    sm, rk, pack_fn = _setup_imports()
    x, qw, ws, off = _make_realistic_inputs(48, 512, 512, 801, pack_fn)
    qx, xs, sx = rk.act_quant(x)
    if which == "race_alds_w4a8":
        sm.strix_midm_w4a8(
            qx, xs, sx, qw, ws, off,
            config=sm.GEMM_CONFIGS["alds_48x64_3x2_tm1_tn2"],
            seg_parts=4,
            _mutant="no_lds_bar",
        )
    elif which == "race_alds_swp":
        sm.strix_midm_swiglu_peaks(
            qx, xs, sx, qw, ws, off,
            config=sm.SWIGLU_CONFIGS["alds_swp_48x32_3x2_tm1"],
            _mutant="no_lds_bar",
        )
    elif which == "race_reg_swp":
        sm.strix_midm_swiglu_peaks(
            qx, xs, sx, qw, ws, off,
            config=sm.SWIGLU_CONFIGS["reg_swp_48x32_3x2_tm1"],
            _mutant="no_lds_bar",
        )
    else:
        raise ValueError(f"Unknown race mode: {which}")
    torch.cuda.synchronize()
    n_hsaco = _dump_hsacos([sm])
    print(f"DUMPED_HSACOS={n_hsaco}", flush=True)
    print(f"VALUE {which} PASS executed", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        default="verify",
        choices=["verify", "race_alds_w4a8", "race_alds_swp", "race_reg_swp"],
    )
    args = ap.parse_args()
    if args.mode == "verify":
        return run_verify()
    return run_race_control(args.mode)


if __name__ == "__main__":
    sys.exit(main())
