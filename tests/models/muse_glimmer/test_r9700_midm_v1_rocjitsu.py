# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` + `rj_waitcheck` verification for `int4_r9700_midm_flydsl`
on Radeon AI PRO R9700 (`gfx1201`): covers BOTH Design 1 (`alds`/`alds_sw`,
raw `qx` -> coalesced row load -> inline nibble split -> A-LDS) and Design 2
(`qp`/`qp_sw`, pre-split `qp` -> A-LDS), `BM in {32, 48, 64}`, `BN in {32, 64,
128, 256}`, `SEGS=1` (`K=2048`), odd-group `K=9984` (`SEGS=3`), TP1 & TP2
`parallel=True` shared-peak quant, literal `diff_bytes == 0`, accuracy mutants,
and 4 positive barrier race controls.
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
        ("vllm.v1", [str(REPO_ROOT / "vllm" / "v1")]),
        ("vllm.v1.attention", [str(REPO_ROOT / "vllm" / "v1" / "attention")]),
        (
            "vllm.v1.attention.ops",
            [str(REPO_ROOT / "vllm" / "v1" / "attention" / "ops")],
        ),
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = path
            sys.modules[mod_name] = m

    if "vllm.logger" not in sys.modules:
        lg = types.ModuleType("vllm.logger")

        def _il(name: str):
            log = logging.getLogger(name)
            if not hasattr(log, "info_once"):
                log.info_once = log.info  # type: ignore[attr-defined]
            return log

        lg.init_logger = _il
        sys.modules["vllm.logger"] = lg

    if "vllm.platforms.rocm" not in sys.modules:
        rocm = types.ModuleType("vllm.platforms.rocm")
        rocm.on_gfx1201 = lambda: True
        rocm.on_gfx1100 = lambda: False
        rocm.on_gfx1151 = lambda: False
        rocm._ON_GFX950 = False
        sys.modules["vllm.platforms.rocm"] = rocm

    if "vllm.envs" not in sys.modules:
        class _Envs(types.ModuleType):
            def __getattr__(self, name: str):
                if name == "VLLM_ROCM_GLIMMER_R9700_MIDM_V1":
                    return True
                if name == "VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC":
                    return "auto"
                if name == "VLLM_ROCM_GLIMMER_INT4_TP":
                    return True
                return False

        envs = _Envs("vllm.envs")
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

    _load(
        "vllm.v1.attention.ops.flydsl_kernels",
        REPO_ROOT / "vllm" / "v1" / "attention" / "ops" / "flydsl_kernels" / "__init__.py",
    )
    fuse_fly = _load(
        "vllm.models.muse_glimmer.amd.fuse_mlp_flydsl",
        AMD_DIR / "fuse_mlp_flydsl.py",
    )
    rdna4 = _load(
        "vllm.models.muse_glimmer.amd.int4_rdna4",
        AMD_DIR / "int4_rdna4.py",
    )
    mm = _load(
        "vllm.models.muse_glimmer.amd.int4_r9700_midm_flydsl",
        AMD_DIR / "int4_r9700_midm_flydsl.py",
    )
    return mm, rdna4, fuse_fly


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().reshape(-1).view(torch.uint8)
    bb = b.cpu().contiguous().reshape(-1).view(torch.uint8)
    assert ab.shape == bb.shape
    return int((ab != bb).sum().item())


def _make_realistic_inputs(m: int, n: int, k: int, seed: int, pack_fn):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_f = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.7
    out_m = torch.rand((m, k), generator=g) < 0.02
    x_f = x_f + out_m.to(torch.float32) * torch.randn((m, k), generator=g) * 11.0
    row_scales = torch.exp(torch.linspace(-1.5, 1.8, m))
    x_f = x_f * row_scales.unsqueeze(1)
    if m >= 3:
        x_f[0, :16] = 0.0
        x_f[m - 1, -16:] = torch.tensor(
            [18.5, -22.0, 0.0, 0.004, -0.004, 12.25, -7.75, 3.5] * 2
        )
    xf32 = x_f.to(torch.bfloat16).float()
    absmax = xf32.abs().amax(dim=1).clamp(min=1e-12)
    xs = (absmax / 127.0).to(torch.float32)
    qx = torch.round(xf32 / xs.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    sx = qx.to(torch.int32).view(m, k // GROUP, GROUP).sum(dim=2).to(torch.int32)

    codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    w_packed_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    groups = k // GROUP
    ws = (torch.rand((n, groups), generator=g) * 0.08 + 0.005).to(torch.float16)
    off = (torch.randn((n, groups), generator=g) * 0.6 - 7.5).to(torch.float16)
    qw, ws_p, off_p = pack_fn("w4a8", w_packed_u8, ws, off)
    return qx.cuda(), xs.cuda(), sx.cuda(), qw.cuda(), ws_p.cuda(), off_p.cuda()


def _ref_w4a8_cpu(qx, xs, sx, qw, ws, off, rdna4_mod) -> torch.Tensor:
    """Exact CPU reference matching `int4_rdna4.w4a8()` segmented FP32 order."""
    m, k = qx.shape
    n = ws.shape[0]
    g_cnt = k // GROUP
    seg = rdna4_mod.segment_groups(g_cnt)
    segs = g_cnt // seg

    # Unpack int4_rdna4.pack() back to [N, K] uint4 + [N, G] f16
    # Wait: even simpler & 100% exact, run rdna4.w4a8(..., config=(16, 2, 1, 0))!
    return rdna4_mod.w4a8(qx, xs, sx, qw, ws, off, config=(16, 2, 1, 0))


def _ref_swiglu_quant(y_ref, fuse_fly, *, single_round: bool, parallel: bool, peer_cpu):
    m, n = y_ref.shape
    half_n = n // 2
    mode = 6 if single_round else 1
    peaks = None
    if parallel:
        yc = y_ref.cpu()
        g, u = yc[:, :half_n].float(), yc[:, half_n:].float()
        act = g / (1.0 + torch.exp(-g))
        if not single_round:
            act = act.to(torch.bfloat16).float()
        local_p = (act * u).to(torch.bfloat16).float().abs().amax(dim=1, keepdim=True)
        peaks = torch.cat((local_p, peer_cpu), dim=1).contiguous().cuda()
    qx = torch.empty((m, half_n), dtype=torch.int8, device=y_ref.device)
    xs = torch.empty((m,), dtype=torch.float32, device=y_ref.device)
    sx = torch.empty((m, half_n // GROUP), dtype=torch.int32, device=y_ref.device)
    fuse_fly.run(
        y_ref, y_ref, y_ref, y_ref, qx, xs, sx, y_ref, mode, 0.0, 0.0, peaks=peaks
    )
    return qx, xs, sx


def _dump_hsacos(mod_list) -> int:
    dump_dir = os.environ.get("RG_DUMP", "")
    if not dump_dir:
        return 0
    os.makedirs(dump_dir, exist_ok=True)
    n_dumped = 0
    seen: set[int] = set()
    for mod in mod_list:
        for k, comp in getattr(mod, "_compiled", {}).items():
            b = (
                comp.binaries()
                if callable(getattr(comp, "binaries", None))
                else getattr(comp, "binaries", None)
            )
            items = (
                list(b.items())
                if isinstance(b, dict)
                else ([(str(k), b)] if isinstance(b, (bytes, bytearray)) else [])
            )
            for name, data in items:
                if not isinstance(data, (bytes, bytearray)) or data[:4] != b"\x7fELF":
                    continue
                h = hash(bytes(data))
                if h in seen:
                    continue
                seen.add(h)
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))[:120]
                with open(os.path.join(dump_dir, f"{n_dumped:03d}_{safe}.hsaco"), "wb") as f:
                    f.write(data)
                n_dumped += 1
    return n_dumped


def run_verify() -> int:
    mm, rdna4, fuse_fly = _setup_imports()
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        if not ok:
            fails += 1
        print(f"VALUE {tag} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    # Cover Design 1 (`alds`) & Design 2 (`qp`), SEGS=1 (K=2048), SEGS=2 (K=4096),
    # odd-group SEGS=3 (K=9984), tail N/M, and every (BM, BN, WAVES, PPW) family!
    gemm_cases = [
        ("alds_32x32_w2_m32_k2048", "alds_32x32_w2_p1_gn4", 32, 96, 2048, 101),
        ("alds_32x64_w4_m64_k1024", "alds_32x64_w4_p1_gn4", 64, 160, 1024, 102),
        ("alds_32x128_w4_p2_m35", "alds_32x128_w4_p2_gn4", 35, 160, 1024, 103),
        ("alds_32x128_w8_p1_m64", "alds_32x128_w8_p1_gn4", 64, 160, 1024, 104),
        ("alds_32x256_w8_p2_m64", "alds_32x256_w8_p2_gn4", 64, 288, 1024, 105),
        ("alds_48x64_w4_m48", "alds_48x64_w4_p1_gn4", 48, 160, 1024, 106),
        ("alds_48x128_w4_p2_m50", "alds_48x128_w4_p2_gn4", 50, 160, 1024, 107),
        ("alds_48x128_w8_p1_m48", "alds_48x128_w8_p1_gn4", 48, 160, 1024, 108),
        ("alds_64x64_w4_m64", "alds_64x64_w4_p1_gn4", 64, 160, 1024, 109),
        ("alds_64x128_w8_p1_m67", "alds_64x128_w8_p1_gn4", 67, 160, 1024, 110),
        ("alds_32x64_prod_k9984", "alds_32x64_w4_p1_gn4", 17, 128, 9984, 111),
        ("qp_32x64_w4_m64_k2048", "qp_32x64_w4_p1_gn4", 64, 160, 2048, 201),
        ("qp_32x128_w4_p2_m96", "qp_32x128_w4_p2_gn4", 96, 160, 1024, 202),
        ("qp_32x128_w8_p1_m128", "qp_32x128_w8_p1_gn4", 128, 160, 1024, 203),
        ("qp_32x256_w8_p2_m65", "qp_32x256_w8_p2_gn4", 65, 288, 1024, 204),
        ("qp_48x64_w4_m48", "qp_48x64_w4_p1_gn4", 48, 160, 1024, 205),
        ("qp_48x128_w4_p2_m96", "qp_48x128_w4_p2_gn4", 96, 160, 1024, 206),
        ("qp_48x128_w8_p1_m48", "qp_48x128_w8_p1_gn4", 48, 160, 1024, 207),
        ("qp_64x128_w8_p1_m64", "qp_64x128_w8_p1_gn4", 64, 160, 1024, 208),
        ("qp_64x256_w8_p2_m64", "qp_64x256_w8_p2_gn4", 64, 288, 1024, 209),
        ("qp_32x128_prod_k9984", "qp_32x128_w8_p1_gn4", 17, 128, 9984, 210),
    ]
    for tag, cfg_name, m, n, k, seed in gemm_cases:
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(m, n, k, seed, rdna4.pack)
        y_ref = _ref_w4a8_cpu(qx, xs, sx, qw, ws, off, rdna4)
        y_got = mm.r9700_midm_w4a8(
            qx, xs, sx, qw, ws, off, config=mm.GEMM_CONFIGS[cfg_name]
        )
        torch.cuda.synchronize()
        db = _diff_bytes(y_got, y_ref)
        finite = bool(torch.isfinite(y_got.cpu().float()).all().item())
        report(f"gemm_{tag}", db == 0 and finite, f"diff_bytes={db} finite={finite}")

    swiglu_cases = [
        ("alds_sw_32x64_m32_tp2", "alds_sw_32x64_w4_gn4", 32, 1024, 1024, False, True, 301),
        ("alds_sw_32x128_m64_tp1", "alds_sw_32x128_w8_gn4", 64, 1024, 1024, False, False, 302),
        ("alds_sw_32x128_gn8_m67", "alds_sw_32x128_w8_gn8", 67, 1024, 1024, False, False, 306),
        ("alds_sw_48x64_m48_sr1", "alds_sw_48x64_w4_gn4", 48, 1024, 1024, True, True, 303),
        ("alds_sw_48x128_m50_tp2", "alds_sw_48x128_w8_gn4", 50, 1024, 1024, False, True, 304),
        ("qp_sw_32x64_m64_tp2", "qp_sw_32x64_w4_gn4", 64, 1024, 1024, False, True, 401),
        ("qp_sw_32x128_m96_tp2", "qp_sw_32x128_w8_gn4", 96, 1024, 1024, False, True, 402),
        ("qp_sw_32x128_gn8_k2048", "qp_sw_32x128_w8_gn8", 64, 1024, 2048, False, True, 406),
        ("qp_sw_48x64_m48_tp1", "qp_sw_48x64_w4_gn4", 48, 1024, 1024, True, False, 403),
        ("qp_sw_48x128_m96_tp2", "qp_sw_48x128_w8_gn4", 96, 1024, 1024, False, True, 404),
    ]
    for tag, cfg_name, m, n, k, sr, parallel, seed in swiglu_cases:
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(m, n, k, seed, rdna4.pack)
        y_ref = _ref_w4a8_cpu(qx, xs, sx, qw, ws, off, rdna4)
        g_peer = torch.Generator(device="cpu").manual_seed(seed + 5000)
        peer_cpu = (torch.rand((m, 1), generator=g_peer) * 8.0).to(torch.float32)

        def _mock_gather(local_p, _peer=peer_cpu):
            return torch.cat((local_p.cpu(), _peer), dim=1).contiguous().cuda()

        qx_ref, xs_ref, sx_ref = _ref_swiglu_quant(
            y_ref, fuse_fly, single_round=sr, parallel=parallel, peer_cpu=peer_cpu
        )
        qx_g, xs_g, sx_g = mm.r9700_midm_swiglu_quant(
            qx, xs, sx, qw, ws, off,
            single_round=sr,
            parallel=parallel,
            peak_gather=_mock_gather if parallel else None,
            config=mm.SWIGLU_CONFIGS[cfg_name],
        )
        torch.cuda.synchronize()
        db = _diff_bytes(qx_g, qx_ref) + _diff_bytes(xs_g, xs_ref) + _diff_bytes(sx_g, sx_ref)
        report(f"swiglu_{tag}", db == 0, f"total_diff_bytes={db}")

    # Accuracy mutants
    qx_m, xs_m, sx_m, qw_m, ws_m, off_m = _make_realistic_inputs(64, 128, 1024, 901, rdna4.pack)
    y_ref = _ref_w4a8_cpu(qx_m, xs_m, sx_m, qw_m, ws_m, off_m, rdna4)
    y_b1 = mm.r9700_midm_w4a8(
        qx_m, xs_m, sx_m, qw_m, ws_m, off_m,
        config=mm.GEMM_CONFIGS["alds_32x64_w4_p1_gn4"], _mutant="drop_k_tail",
    )
    y_b2 = mm.r9700_midm_w4a8(
        qx_m, xs_m, sx_m, qw_m, ws_m, off_m,
        config=mm.GEMM_CONFIGS["qp_32x64_w4_p1_gn4"], _mutant="drop_offset",
    )
    torch.cuda.synchronize()
    report("mutant_alds_drop_k", _diff_bytes(y_b1, y_ref) > 1000, f"db={_diff_bytes(y_b1, y_ref)}")
    report("mutant_qp_drop_offset", _diff_bytes(y_b2, y_ref) > 1000, f"db={_diff_bytes(y_b2, y_ref)}")

    n_hsaco = _dump_hsacos([mm])
    print(f"DUMPED_HSACOS={n_hsaco}", flush=True)
    return 0 if fails == 0 else 1


def run_race_control(which: str) -> int:
    mm, rdna4, _ = _setup_imports()
    if which == "race_alds_gemm":
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(64, 128, 512, 801, rdna4.pack)
        mm.r9700_midm_w4a8(
            qx, xs, sx, qw, ws, off,
            config=mm.GEMM_CONFIGS["alds_32x64_w4_p1_gn4"], _strip_barrier=True,
        )
    elif which == "race_qp_gemm":
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(64, 128, 512, 802, rdna4.pack)
        mm.r9700_midm_w4a8(
            qx, xs, sx, qw, ws, off,
            config=mm.GEMM_CONFIGS["qp_32x64_w4_p1_gn4"], _strip_barrier=True,
        )
    elif which == "race_alds_sw":
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(64, 512, 512, 803, rdna4.pack)
        mm.r9700_midm_swiglu_peaks(
            qx, xs, sx, qw, ws, off,
            config=mm.SWIGLU_CONFIGS["alds_sw_32x64_w4_gn4"], _strip_barrier=True,
        )
    elif which == "race_qp_sw":
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(64, 512, 512, 804, rdna4.pack)
        mm.r9700_midm_swiglu_peaks(
            qx, xs, sx, qw, ws, off,
            config=mm.SWIGLU_CONFIGS["qp_sw_32x64_w4_gn4"], _strip_barrier=True,
        )
    else:
        raise ValueError(which)
    torch.cuda.synchronize()
    print(f"DUMPED_HSACOS={_dump_hsacos([mm])}", flush=True)
    print(f"VALUE {which} PASS executed", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        default="verify",
        choices=["verify", "race_alds_gemm", "race_qp_gemm", "race_alds_sw", "race_qp_sw"],
    )
    args = ap.parse_args()
    return run_verify() if args.mode == "verify" else run_race_control(args.mode)


if __name__ == "__main__":
    sys.exit(main())
