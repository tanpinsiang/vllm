# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU `rocJITsu` + `rj_waitcheck` verification for Strix Halo M>=32 single-load W4A8."""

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
    """Minimal package stubs so FlyDSL modules import cleanly inside `rj_run.sh`."""
    pkg_ver = types.ModuleType("packaging.version")
    pkg_ver.Version = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s)))
    pkg = types.ModuleType("packaging")
    pkg.version = pkg_ver
    sys.modules.setdefault("packaging", pkg)
    sys.modules.setdefault("packaging.version", pkg_ver)

    for mod_name, path in [
        ("vllm", [str(REPO_ROOT / "vllm")]),
        ("vllm.models", [str(REPO_ROOT / "vllm" / "models")]),
        ("vllm.models.muse_glimmer", [str(REPO_ROOT / "vllm" / "models" / "muse_glimmer")]),
        ("vllm.models.muse_glimmer.amd", [str(AMD_DIR)]),
        ("vllm.platforms", [str(REPO_ROOT / "vllm" / "platforms")]),
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = path
            sys.modules[mod_name] = m

    if "vllm.logger" not in sys.modules:
        lg = types.ModuleType("vllm.logger")
        lg.init_logger = lambda name: logging.getLogger(name)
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
        envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD = True
        envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC = "auto"
        envs.VLLM_ROCM_GLIMMER_INT4_PREFILL = True
        envs.VLLM_ROCM_GLIMMER_STRIX_TILES = True
        envs.VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU = True
        envs.VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_DRAFTER_W4A16_V2 = True
        envs.VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB = 0
        envs.VLLM_ROCM_GLIMMER_GFX11_W4A8_V3 = False
        envs.VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3 = False
        envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4 = False
        sys.modules["vllm.envs"] = envs
        sys.modules["vllm"].envs = envs

    def _load(name: str, path: Path):
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    # Preload shared helpers & shipped Strix incumbents
    _load("vllm.models.muse_glimmer.amd.int4_rdna3_kernels", AMD_DIR / "int4_rdna3_kernels.py")
    strix_v2 = _load(
        "vllm.models.muse_glimmer.amd.int4_strix_drafter_w4a8_v2_flydsl",
        AMD_DIR / "int4_strix_drafter_w4a8_v2_flydsl.py",
    )
    strix_sw = _load(
        "vllm.models.muse_glimmer.amd.int4_strix_swiglu_v2_flydsl",
        AMD_DIR / "int4_strix_swiglu_v2_flydsl.py",
    )
    strix_sl = _load(
        "vllm.models.muse_glimmer.amd.int4_strix_m64_single_load_flydsl",
        AMD_DIR / "int4_strix_m64_single_load_flydsl.py",
    )
    return strix_sl, strix_v2, strix_sw


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    ab = a.cpu().contiguous().reshape(-1).view(torch.uint8)
    bb = b.cpu().contiguous().reshape(-1).view(torch.uint8)
    assert ab.shape == bb.shape, f"shape mismatch: {ab.shape} vs {bb.shape}"
    return int((ab != bb).sum().item())


def _pack_rdna3_cpu(w_u4: torch.Tensor, ws: torch.Tensor, off: torch.Tensor):
    """Exact CPU `int4_rdna3.pack()` layout for (qw, ws_packed, off_packed)."""
    n, k = w_u4.shape
    groups = k // GROUP
    assert n % 32 == 0 and k % GROUP == 0
    # Pack nibbles: [N, K/2] with low=even, high=odd? Wait: check int4_rdna3.pack!
    # Re-use exact int4_rdna3.pack on CPU!
    u = w_u4.to(torch.uint8)
    # Match int4_rdna3.pack: reshape [N/32, 2, 16, K/256, 8, 2, 2, 4, 2]
    # Better: load int4_rdna3.pack directly so we never drift!
    w = u.view(n, k // 2, 2)
    packed = (w[..., 0] | (w[..., 1] << 4)).contiguous()
    # int4_rdna3.pack expects packed_u8 [N, K/2] and scales/offsets [N, G] fp16!
    return _pack_from_packed_u8(packed, ws, off)


def _pack_from_packed_u8(w_packed: torch.Tensor, ws: torch.Tensor, off: torch.Tensor):
    """Exact replica of `int4_rdna3.pack()` on CPU (zero CUDA ATen ops)."""
    # Exact RDNA3 / Strix Halo packed weight layout:
    # See int4_rdna3.py::pack()!
    n, half_k = w_packed.shape
    k = half_k * 2
    groups = k // GROUP
    # Unpack nibbles [N, K] u8
    lo = w_packed & 0x0F
    hi = (w_packed >> 4) & 0x0F
    u = torch.stack((lo, hi), dim=-1).reshape(n, k)
    # Tile layout: [N/32, 2(sub16), 16(row), G, 8(b32), 2(k16), 2(lane_half=lo/hi), 8(k8)]
    # Wait: let's import int4_rdna3.pack directly!
    raise RuntimeError("Use int4_rdna3.pack directly")


def _make_realistic_inputs(m: int, n: int, k: int, seed: int, pack_fn):
    """Build realistic heavy-tailed activations + quantized INT4 weights on CPU -> GPU."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Heavy-tailed activations: Gaussian + 2% outlier spikes (12x) + varied row norms + zeros
    x_f = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.7
    outlier_mask = torch.rand((m, k), generator=g) < 0.02
    x_f = x_f + outlier_mask.to(torch.float32) * torch.randn((m, k), generator=g) * 10.0
    row_scales = torch.exp(torch.linspace(-1.5, 1.8, m))
    x_f = x_f * row_scales.unsqueeze(1)
    if m >= 3:
        x_f[0, :16] = 0.0
        x_f[m - 1, -16:] = torch.tensor(
            [18.5, -22.0, 0.0, 0.004, -0.004, 12.25, -7.75, 3.5] * 2
        )
    x_bf = x_f.to(torch.bfloat16)

    # Exact per-row symmetric INT8 activation quantization on CPU
    xf32 = x_bf.to(torch.float32)
    absmax = xf32.abs().amax(dim=1).clamp(min=1e-12)
    xs = (absmax / 127.0).to(torch.float32)
    qx = torch.round(xf32 / xs.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    sx = qx.to(torch.int32).view(m, k // GROUP, GROUP).sum(dim=2).to(torch.int32)

    # Realistic 4-bit weights (full 0..15 range), scales, and offsets (non-zero!)
    codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    w_packed_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    groups = k // GROUP
    ws = (torch.rand((n, groups), generator=g) * 0.08 + 0.005).to(torch.float16)
    off = (torch.randn((n, groups), generator=g) * 0.6 - 7.5).to(torch.float16)

    qw, ws_p, off_p = pack_fn("w4a8", w_packed_u8, ws, off)
    return (
        qx.cuda(),
        xs.cuda(),
        sx.cuda(),
        qw.cuda(),
        ws_p.cuda(),
        off_p.cuda(),
    )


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
            b = comp.binaries() if callable(getattr(comp, "binaries", None)) else getattr(comp, "binaries", None)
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


def _load_pack_fn():
    if "vllm.models.muse_glimmer.amd.int4" not in sys.modules:
        ik = types.ModuleType("vllm.models.muse_glimmer.amd.int4")
        ik.Int4Kernels = lambda **kw: types.SimpleNamespace(**kw)
        sys.modules["vllm.models.muse_glimmer.amd.int4"] = ik
    spec = importlib.util.spec_from_file_location(
        "vllm.models.muse_glimmer.amd.int4_rdna3", str(AMD_DIR / "int4_rdna3.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.pack


def run_verify() -> int:
    strix_sl, strix_v2, strix_sw = _setup_imports()
    pack_fn = _load_pack_fn()
    fails = 0

    def report(tag: str, ok: bool, detail: str):
        nonlocal fails
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"VALUE {tag} {status} {detail}", flush=True)

    # ------------------------------------------------------------------
    # 1. W4A8 GEMM (`reg_paired` & `alds_paired`) vs shipped `w4a8_largem_v2`
    #    Cover M={1, 32, 48, 63, 64, 96, 128}, N={160 (partial tile!), 256},
    #    K={1024 (4 groups), 1536 (6 groups uneven seg4!)}, seg_parts={1, 4},
    #    lds_cap_kb={0, 32}, w_hint={0, 2}!
    # ------------------------------------------------------------------
    gemm_cases = [
        # (tag, cfg_name, m, n, k, seg_parts, lds_cap_kb, seed)
        ("reg_64x64_tn1_m64_s1", "reg_64x64_2x4_tn1_h0", 64, 256, 1024, 1, 0, 101),
        ("reg_64x64_tn1_m64_s4", "reg_64x64_2x4_tn1_h2", 64, 160, 1536, 4, 32, 102),
        ("reg_64x64_tm1_m63_s4", "reg_64x64_4x2_tm1_h0", 63, 160, 1024, 4, 0, 103),
        ("reg_64x128_tm1_m64_s1", "reg_64x128_4x4_tm1_h0", 64, 256, 1024, 1, 0, 104),
        ("reg_64x128_tn2_m64_s4", "reg_64x128_2x4_tn2_h0", 64, 256, 1024, 4, 0, 105),
        ("reg_128x64_tm4_m128_s1", "reg_128x64_2x4_tm4_h0", 128, 160, 1024, 1, 0, 106),
        ("alds_32x128_tm1_m48_s4", "alds_32x128_2x4_tm1_h0", 48, 160, 1536, 4, 0, 201),
        ("alds_64x64_tn1_m64_s4", "alds_64x64_2x4_tn1_h0", 64, 160, 1024, 4, 32, 202),
        ("alds_64x64_tm1_m1_s1", "alds_64x64_4x2_tm1_h0", 1, 160, 1024, 1, 0, 203),
        ("alds_64x64_tm1_m63_s4", "alds_64x64_4x2_tm1_h2", 63, 160, 1536, 4, 0, 204),
        ("alds_64x128_tm1_m64_s1", "alds_64x128_4x4_tm1_h0", 64, 256, 1024, 1, 0, 205),
        ("alds_64x128_tm1_m96_s4", "alds_64x128_4x4_tm1_h0", 96, 256, 1024, 4, 0, 206),
        ("alds_64x128_tn2_m64_s1", "alds_64x128_2x4_tn2_h0", 64, 256, 1024, 1, 0, 207),
        ("alds_64x128_tn2_m64_s4", "alds_64x128_2x4_tn2_h0", 64, 256, 1024, 4, 0, 208),
        ("alds_128x64_tm4_m128_s1", "alds_128x64_2x4_tm4_h0", 128, 160, 1024, 1, 0, 209),
        ("alds_128x64_tm2_m128_s4", "alds_128x64_4x4_tm2_tn1_h0", 128, 160, 1024, 4, 0, 210),
        ("alds_128x128_tm2_m128_s1", "alds_128x128_4x4_tm2_h0", 128, 256, 1024, 1, 0, 211),
    ]

    for tag, cfg_name, m, n, k, sp, cap, seed in gemm_cases:
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(m, n, k, seed, pack_fn)
        if m < 32:
            # Pad to M=32 for `w4a8_largem_v2` reference and slice row 0..m-1!
            pad = 32 - m
            qx_r = torch.cat([qx.cpu(), torch.zeros((pad, k), dtype=torch.int8)], dim=0).cuda()
            xs_r = torch.cat([xs.cpu(), torch.ones((pad,), dtype=torch.float32)], dim=0).cuda()
            sx_r = torch.cat([sx.cpu(), torch.zeros((pad, k // GROUP), dtype=torch.int32)], dim=0).cuda()
            ref = strix_v2.w4a8_largem_v2(qx_r, xs_r, sx_r, qw, ws, off, seg_parts=sp)[:m]
        else:
            ref = strix_v2.w4a8_largem_v2(qx, xs, sx, qw, ws, off, seg_parts=sp)
        cfg = strix_sl.GEMM_CONFIGS[cfg_name]
        got = strix_sl.strix_m64_w4a8(
            qx, xs, sx, qw, ws, off, config=cfg, seg_parts=sp, lds_cap_kb=cap
        )
        db = _diff_bytes(got, ref)
        fin = bool(torch.isfinite(got.cpu().float()).all().item())
        nz = bool((got.cpu().float().abs().max().item() > 0.1))
        report(
            f"gemm_{tag}",
            db == 0 and fin and nz,
            f"diff_bytes={db} finite={fin} max_abs={got.cpu().float().abs().max().item():.3f}",
        )

    # ------------------------------------------------------------------
    # 2. Fused SwiGLU + peaks + INT8 quant (`reg_paired_sw` & `alds_paired_sw`)
    #    vs shipped `w4a8_largem_fused_swiglu_quant` (ALL 3 outputs diff_bytes==0!)
    # ------------------------------------------------------------------
    swiglu_cases = [
        # (tag, cfg_name, m, n, k, sp, sr, cap, seed)
        ("reg_sw_64x64_tn2_m64_sr0", "reg_sw_64x64_2x4_tn2_h0", 64, 512, 1024, 1, False, 0, 301),
        ("reg_sw_64x64_tm1_m64_sr0", "reg_sw_64x64_4x4_tm1_h0", 64, 512, 1024, 1, False, 32, 302),
        ("reg_sw_64x64_tm1_m63_sr1", "reg_sw_64x64_4x4_tm1_h0", 63, 512, 1024, 1, True, 0, 303),
        ("reg_sw_64x32_tn1_m48_sr0", "reg_sw_64x32_2x4_tn1_h0", 48, 512, 1024, 1, False, 0, 304),
        ("reg_sw_128x32_tm4_m128_sr0", "reg_sw_128x32_2x4_tm4_h0", 128, 512, 1024, 1, False, 0, 305),
        ("alds_sw_32x64_tm1_m48_sr0", "alds_sw_32x64_2x4_tm1_h0", 48, 512, 1024, 1, False, 0, 401),
        ("alds_sw_64x64_tm1_m64_sr0", "alds_sw_64x64_4x4_tm1_h0", 64, 512, 1024, 1, False, 48, 402),
        ("alds_sw_64x64_tm1_m63_sr1", "alds_sw_64x64_4x4_tm1_h2", 63, 512, 1024, 1, True, 0, 403),
        ("alds_sw_64x64_tm1_m1_sr0", "alds_sw_64x64_4x4_tm1_h0", 1, 512, 1024, 1, False, 0, 404),
        ("alds_sw_64x64_tn2_m64_sr0", "alds_sw_64x64_2x4_tn2_h0", 64, 512, 1024, 1, False, 0, 405),
        ("alds_sw_64x32_tn1_m96_sr0", "alds_sw_64x32_2x4_tn1_h0", 96, 512, 1024, 1, False, 0, 406),
        ("alds_sw_128x32_tm4_m128_sr0", "alds_sw_128x32_2x4_tm4_h0", 128, 512, 1024, 1, False, 0, 407),
        ("alds_sw_128x32_tm2_m128_sr0", "alds_sw_128x32_4x4_tm2_tn1_h0", 128, 512, 1024, 1, False, 0, 408),
        ("alds_sw_128x64_tm2_m128_sr0", "alds_sw_128x64_4x4_tm2_h0", 128, 512, 1024, 1, False, 0, 409),
    ]

    for tag, cfg_name, m, n, k, sp, sr, cap, seed in swiglu_cases:
        qx, xs, sx, qw, ws, off = _make_realistic_inputs(m, n, k, seed, pack_fn)
        if m < 32:
            pad = 32 - m
            qx_r = torch.cat([qx.cpu(), torch.zeros((pad, k), dtype=torch.int8)], dim=0).cuda()
            xs_r = torch.cat([xs.cpu(), torch.ones((pad,), dtype=torch.float32)], dim=0).cuda()
            sx_r = torch.cat([sx.cpu(), torch.zeros((pad, k // GROUP), dtype=torch.int32)], dim=0).cuda()
            rq, rs, rsx = strix_sw.w4a8_largem_fused_swiglu_quant(
                qx_r, xs_r, sx_r, qw, ws, off, single_round=sr, seg_parts=sp
            )
            ref_q, ref_s, ref_sx = rq[:m], rs[:m], rsx[:m]
        else:
            ref_q, ref_s, ref_sx = strix_sw.w4a8_largem_fused_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=sr, seg_parts=sp
            )
        cfg = strix_sl.SWIGLU_CONFIGS[cfg_name]
        got_q, got_s, got_sx = strix_sl.strix_m64_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=sr,
            config=cfg,
            seg_parts=sp,
            lds_cap_kb=cap,
        )
        dq = _diff_bytes(got_q, ref_q)
        ds = _diff_bytes(got_s, ref_s)
        dsx = _diff_bytes(got_sx, ref_sx)
        nz = bool(got_s.cpu().abs().max().item() > 0.0)
        report(
            f"swiglu_{tag}",
            dq == 0 and ds == 0 and dsx == 0 and nz,
            f"diff_q={dq} diff_s={ds} diff_sx={dsx} max_xs={got_s.cpu().max().item():.4f}",
        )

    # ------------------------------------------------------------------
    # 3. Cross-M Invariance (M=64 rows == M=128 first 64 rows, diff_bytes==0)
    # ------------------------------------------------------------------
    qx128, xs128, sx128, qw, ws, off = _make_realistic_inputs(128, 512, 1024, 501, pack_fn)
    y128 = strix_sl.strix_m64_w4a8(
        qx128, xs128, sx128, qw, ws, off,
        config=strix_sl.GEMM_CONFIGS["alds_128x128_4x4_tm2_h0"], seg_parts=1
    )
    y64 = strix_sl.strix_m64_w4a8(
        qx128[:64].contiguous(), xs128[:64].contiguous(), sx128[:64].contiguous(),
        qw, ws, off,
        config=strix_sl.GEMM_CONFIGS["alds_64x128_4x4_tm1_h0"], seg_parts=1
    )
    db_inv = _diff_bytes(y64, y128[:64])
    report("cross_m_invariance_gemm_64_vs_128", db_inv == 0, f"diff_bytes={db_inv}")

    # ------------------------------------------------------------------
    # 4. Zero-Retrace Check (dynamic M and N reuse compiled kernel!)
    # ------------------------------------------------------------------
    c0 = strix_sl.get_compile_count()
    _ = strix_sl.strix_m64_w4a8(
        qx128[:48].contiguous(), xs128[:48].contiguous(), sx128[:48].contiguous(),
        qw, ws, off,
        config=strix_sl.GEMM_CONFIGS["alds_64x128_4x4_tm1_h0"], seg_parts=1
    )
    _ = strix_sl.strix_m64_swiglu_quant(
        qx128[:48].contiguous(), xs128[:48].contiguous(), sx128[:48].contiguous(),
        qw, ws, off,
        config=strix_sl.SWIGLU_CONFIGS["alds_sw_64x64_4x4_tm1_h0"], seg_parts=1
    )
    c1 = strix_sl.get_compile_count()
    report("zero_retrace_dynamic_m", c1 == c0, f"new_compiles={c1 - c0}")

    # ------------------------------------------------------------------
    # 5. Value-Mutant Positive Controls (`drop_k_tail` on ALL 4 families!)
    # ------------------------------------------------------------------
    qx64, xs64, sx64, qw, ws, off = _make_realistic_inputs(64, 512, 1024, 601, pack_fn)
    for fam_tag, is_sw, cfg_name in [
        ("reg_paired", False, "reg_64x64_4x2_tm1_h0"),
        ("alds_paired", False, "alds_64x128_4x4_tm1_h0"),
        ("reg_paired_sw", True, "reg_sw_64x64_4x4_tm1_h0"),
        ("alds_paired_sw", True, "alds_sw_64x64_4x4_tm1_h0"),
    ]:
        if not is_sw:
            cfg = strix_sl.GEMM_CONFIGS[cfg_name]
            good = strix_sl.strix_m64_w4a8(qx64, xs64, sx64, qw, ws, off, config=cfg, seg_parts=1)
            bad = strix_sl.strix_m64_w4a8(
                qx64, xs64, sx64, qw, ws, off, config=cfg, seg_parts=1, _mutant="drop_k_tail"
            )
            db_m = _diff_bytes(good, bad)
        else:
            cfg = strix_sl.SWIGLU_CONFIGS[cfg_name]
            good_q, _, _ = strix_sl.strix_m64_swiglu_quant(
                qx64, xs64, sx64, qw, ws, off, config=cfg, seg_parts=1
            )
            bad_q, _, _ = strix_sl.strix_m64_swiglu_quant(
                qx64, xs64, sx64, qw, ws, off, config=cfg, seg_parts=1, _mutant="drop_k_tail"
            )
            db_m = _diff_bytes(good_q, bad_q)
        report(f"value_mutant_{fam_tag}", db_m > 0, f"diff_bytes={db_m}")

    # Dump all compiled HSACOs for `rj_waitcheck`!
    dumped = _dump_hsacos([strix_sl])
    print(f"DUMPED_HSACOS={dumped}", flush=True)
    return 1 if fails else 0


def run_race_control(which: str) -> int:
    strix_sl, _, _ = _setup_imports()
    pack_fn = _load_pack_fn()
    qx, xs, sx, qw, ws, off = _make_realistic_inputs(64, 512, 1024, 701, pack_fn)
    if which == "race_reg_sw":
        cfg = strix_sl.SWIGLU_CONFIGS["reg_sw_64x64_4x4_tm1_h0"]
        _ = strix_sl.strix_m64_swiglu_peaks(
            qx, xs, sx, qw, ws, off, config=cfg, seg_parts=1, _mutant="no_lds_bar"
        )
    elif which == "race_alds_w4a8":
        cfg = strix_sl.GEMM_CONFIGS["alds_64x128_4x4_tm1_h0"]
        _ = strix_sl.strix_m64_w4a8(
            qx, xs, sx, qw, ws, off, config=cfg, seg_parts=1, _mutant="no_lds_bar"
        )
    elif which == "race_alds_sw":
        cfg = strix_sl.SWIGLU_CONFIGS["alds_sw_64x64_4x4_tm1_h0"]
        _ = strix_sl.strix_m64_swiglu_peaks(
            qx, xs, sx, qw, ws, off, config=cfg, seg_parts=1, _mutant="no_lds_bar"
        )
    else:
        raise ValueError(f"Unknown race mode: {which}")
    torch.cuda.synchronize()
    _dump_hsacos([strix_sl])
    print(f"VALUE {which}_ran PASS done", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=("verify", "race_reg_sw", "race_alds_w4a8", "race_alds_sw"),
        default="verify",
    )
    args = ap.parse_args()
    if args.mode == "verify":
        return run_verify()
    return run_race_control(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
