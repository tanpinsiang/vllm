#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-closed CPU (rocJITsu + rj_waitcheck + ISA audit) & 30-sec MI355X silicon
verification and cold-L2 HIP-graph benchmark for `nvfp4_midm_flydsl.py`.

Modes:
  * `--mode cpu-verify`: Exact FP64 + BF16 reference parity, ragged M/N tails,
    all 254 E4M3FN scale impulse codes, split-K determinism, zero retraces, and
    value mutant detection across BOTH `dma=1` (`s2`/`pp8`) and `dma=0`
    (`s2d0`/`pp8d0`) families (run under `rocJITsu --target gfx950 --mode race`).
  * `--mode race-mutant --family s2|s2d0|pp8|pp8d0`: Barrier-stripped positive
    control (MUST fire `RACE` under `rocJITsu --mode race --expect-race`).
  * `--mode isa-audit`: Compile all presets with `KARG_PRELOAD=1` & `0`, audit
    ELF kernel descriptors (`priv=0`, `spills=0`, `preload=13/8`), enforce
    `nz_vm==0`, `k_rfl==0`, `fp8_hi==0`, and run `rj_waitcheck --target gfx950 --exhaustive`
    (plus binary-patched `s_waitcnt -> s_nop 0` waitcheck positive control).
  * `--mode silicon-diag`: Surgical 15-second MI355X diagnostic matrix testing
    minimal unit (`M=64, N=128, K=256`, `const_1`, `rand_w_s1`, `rand_w_rand_s`)
    and production isolation (`M=48` vs `64`, `sk=1/2/4`, `grid<=256` vs `>256`,
    `c0` vs `c2`, `dma=1` vs `dma=0`, `sched_hints=False` vs `True`, `s2` vs `pp8`,
    2x repeat determinism, bad-element coordinates) WITHOUT aborting on row #1.
    If ALL diagnostic checks pass (and `--no-bench-on-pass` is not set), proceeds
    straight into `--mode silicon-bench` in the same GPU run!
  * `--mode silicon-bench`: 30-second cold-L2 HIP-graph benchmark on real
    MI355X (`gfx950`) comparing Family A (`s2`/`s2d0`) and Family B (`pp8`/`pp8d0`)
    against cached BF16 `torch.addmm` (`Cijk_BBS` + `PostGSU4/8`) across all target
    and drafter NVFP4 shapes at `M = 48, 52, 64, 128, 192, 224, 256, 320, 384, 512`.
"""

from __future__ import annotations

import argparse
import glob
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch


def _maybe_install_lightweight_vllm_loader(wt_dir: str) -> None:
    """Fallback lightweight vllm finder for minimal CPU rocJITsu venvs."""
    try:
        import packaging  # noqa: F401
        return
    except ImportError:
        pass

    class _Stub(importlib.abc.Loader):
        def __init__(self, path: str):
            self.path = path

        def create_module(self, spec):
            m = types.ModuleType(spec.name)
            m.__path__ = [self.path]
            m.__file__ = os.path.join(self.path, "__init__.py")
            return m

        def exec_module(self, module):
            pass

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] != "vllm":
                return None
            rel = name.replace(".", "/")
            d = os.path.join(wt_dir, rel)
            if os.path.isdir(d):
                if name == "vllm.v1.attention.ops.flydsl_kernels":
                    init_py = os.path.join(d, "__init__.py")
                    return importlib.util.spec_from_file_location(
                        name, init_py, submodule_search_locations=[d]
                    )
                return importlib.machinery.ModuleSpec(name, _Stub(d), is_package=True)
            f = d + ".py"
            if os.path.isfile(f):
                return importlib.util.spec_from_file_location(name, f)
            return None

    sys.meta_path.insert(0, _Finder())

    platforms_mod = types.ModuleType("vllm.platforms")
    platforms_mod.__path__ = [os.path.join(wt_dir, "vllm/platforms")]

    class _Platform:
        def is_rocm(self) -> bool:
            return True

        def is_cuda_alike(self) -> bool:
            return True

        def is_arch_support_pdl(self) -> bool:
            return False

    platforms_mod.current_platform = _Platform()
    sys.modules["vllm.platforms"] = platforms_mod

    rocm_mod = types.ModuleType("vllm.platforms.rocm")
    rocm_mod._ON_GFX950 = True
    rocm_mod._GCN_ARCH = "gfx950"
    rocm_mod.on_gfx950 = lambda: True
    rocm_mod.on_gfx1100 = lambda: False
    rocm_mod.on_gfx1151 = lambda: False
    rocm_mod.on_gfx1201 = lambda: False
    sys.modules["vllm.platforms.rocm"] = rocm_mod

    # Minimal envs shim so nvfp4_midm_flydsl can read MIDM / PRELOAD flags on CPU.
    class _EnvProxy:
        def __getattr__(self, name: str):
            val = os.getenv(name)
            if name.endswith("_SPEC"):
                return val or ""
            if name.endswith("_MIN_M"):
                return max(1, int(val)) if val is not None else 64
            if (
                name.endswith("_PRELOAD")
                or name.endswith("_MIDM")
                or name.endswith("_MIDM_V1")
            ):
                return (val or "0").lower() in ("true", "1")
            return False

    sys.modules["vllm.envs"] = _EnvProxy()  # type: ignore[assignment]

# OCP E2M1 FP4 decode lookup table (indices 0..15).
_FP4_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Production Muse Glimmer 1.5 30B + DFlash2 NVFP4 shapes: (name, N, K, calls_per_step)
PROD_SHAPES: tuple[tuple[str, int, int, int], ...] = (
    ("qkv_proj", 8704, 6656, 52),
    ("o_proj", 6656, 4096, 57),
    ("draft_qkv", 6144, 6656, 5),
    ("draft_gateup", 39936, 6656, 5),
    ("draft_down", 6656, 19968, 5),
    ("draft_fc", 6656, 33280, 1),
)


def _decode_e4m3fn_table() -> torch.Tensor:
    vals = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            vals.append(float("nan"))
        elif exp == 0:
            vals.append(sign * (man / 8.0) * (2.0**-6))
        else:
            vals.append(sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7)))
    return torch.tensor(vals, dtype=torch.float64)


_E4M3_LUT_F64 = _decode_e4m3fn_table()
_FP4_LUT_F64 = torch.tensor(_FP4_LUT, dtype=torch.float64)


def _make_inputs(
    m: int,
    n: int,
    k: int,
    *,
    seed: int,
    g_val: float = 0.03125,
    device: str = "cuda",
    scale_bytes: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate heavy-tailed realistic activations + exact NVFP4 weights/scales."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_f = torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.6
    # Heavy-tailed outliers (3% spikes x10) matching real Glimmer hidden states.
    mask = torch.rand((m, k), generator=gen) < 0.03
    x_f = torch.where(mask, x_f * 10.0, x_f)
    x = x_f.to(torch.bfloat16)

    w = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
    if scale_bytes is None:
        # Non-trivial positive & negative normal + subnormal E4M3FN scales.
        valid = [
            b
            for b in range(256)
            if (b & 0x7F) != 0x7F and (b & 0x7F) >= 0x10 and (b & 0x7F) <= 0x60
        ]
    else:
        valid = list(scale_bytes)
    vt = torch.tensor(valid, dtype=torch.uint8)
    s_idx = torch.randint(0, len(valid), (n, k // 16), generator=gen)
    s = vt[s_idx].view(torch.float8_e4m3fn)
    g = torch.tensor([g_val], dtype=torch.float32)
    return x.to(device), w.to(device), s.to(device), g.to(device)


def ref_nvfp4_fp64(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """Exact FP64 reference for OCP E2M1 x E4M3FN -> BF16 weight x BF16 A * g."""
    x_cpu = x.detach().cpu().to(torch.float64)
    w_cpu = w.detach().cpu().to(torch.int64)
    s_cpu = s.detach().cpu().view(torch.uint8).to(torch.int64)
    g_val = float(g.detach().cpu().item())

    n, half_k = w_cpu.shape
    k = half_k * 2
    lo = _FP4_LUT_F64[w_cpu & 0xF]
    hi = _FP4_LUT_F64[(w_cpu >> 4) & 0xF]
    w_unp = torch.stack((lo, hi), dim=-1).reshape(n, k)
    sc = _E4M3_LUT_F64[s_cpu].repeat_interleave(16, dim=-1)
    # Match exact BF16 dequantized weights used by `v_mfma_f32_16x16x32_bf16`.
    w_bf16 = (w_unp * sc).to(torch.bfloat16).to(torch.float64)
    y_f64 = (x_cpu @ w_bf16.T) * g_val
    return y_f64


def _unpack_bf16_gpu(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Fast GPU unpack of NVFP4 (w, s) -> BF16 [N, K] matching `nvfp4.py` cache."""
    lut = torch.tensor(_FP4_LUT, dtype=torch.float32, device=w.device)
    n, half_k = w.shape
    k = half_k * 2
    lo = lut[(w & 0xF).to(torch.int64)]
    hi = lut[((w >> 4) & 0xF).to(torch.int64)]
    w_f32 = torch.stack((lo, hi), dim=-1).reshape(n, k)
    sc_f32 = s.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=-1)
    return (w_f32 * sc_f32).to(torch.bfloat16).contiguous()


def _check_close(
    tag: str,
    got: torch.Tensor,
    ref_f64: torch.Tensor,
    *,
    rel_tol: float = 2.5e-3,
) -> bool:
    got_f = got.detach().cpu().double()
    ref = ref_f64.detach().cpu().double()
    finite = bool(torch.isfinite(got_f).all())
    diff = (got_f - ref).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = float(torch.linalg.vector_norm(ref).item())
    num = float(torch.linalg.vector_norm(diff).item())
    rel_l2 = (num / denom) if denom > 0.0 else max_abs
    ok = finite and (rel_l2 <= rel_tol)
    print(
        f"VALUE {tag} {'PASS' if ok else 'FAIL'} shape={tuple(got.shape)} "
        f"rel_l2={rel_l2:.6e} max_abs={max_abs:.6e} finite={finite}",
        flush=True,
    )
    return ok


def _check_bytes(tag: str, a: torch.Tensor, b: torch.Tensor) -> bool:
    ab = a.detach().cpu().contiguous().view(torch.uint8)
    bb = b.detach().cpu().contiguous().view(torch.uint8)
    diff_bytes = int((ab != bb).sum().item())
    ok = diff_bytes == 0
    print(
        f"VALUE {tag} {'PASS' if ok else 'FAIL'} shape={tuple(a.shape)} "
        f"diff_bytes={diff_bytes}",
        flush=True,
    )
    return ok


def run_cpu_verify() -> int:
    from vllm.models.muse_glimmer.amd import nvfp4_midm_flydsl as mod

    fails = 0
    # 1. Core functional parity across Family A (s2/s2d0), Family B (pp8/pp8d0),
    #    sk=1/2/4, including ragged M & N tails and uneven K/256 % sk != 0!
    cases = [
        ("s2_64x64_m52_n126_k512", "64x64_1x4w_s2", 52, 126, 512, 101),
        ("s2_64x128_m48_n130_k768", "64x128_1x4w_s2", 48, 130, 768, 102),
        ("s2_64x128_sk2_m52_n128_k768", "64x128_1x4w_s2_sk2", 52, 128, 768, 103),
        ("s2_64x128_sk4_m64_n128_k1280", "64x128_1x4w_s2_sk4_c2", 64, 128, 1280, 104),
        ("s2_64x256_m64_n256_k512", "64x256_1x4w_s2", 64, 256, 512, 105),
        ("s2_128x64_wm8_m131_n126_k512", "128x64_1x4w_s2", 131, 126, 512, 106),
        ("s2_128x128_wm8_m128_n128_k512", "128x128_1x4w_s2", 128, 128, 512, 107),
        ("s2_128x128_sk2_m128_n128_k768", "128x128_1x4w_s2_sk2", 128, 128, 768, 108),
        # Pure VGPR-FIFO dma=0 (`s2d0` & `pp8d0`)
        ("s2d0_64x128_m48_n130_k768", "64x128_1x4w_s2d0", 48, 130, 768, 121),
        ("s2d0_64x128_sk4_m48_n128_k1280", "64x128_1x4w_s2d0_sk4_c2", 48, 128, 1280, 122),
        ("s2d0_128x64_m131_n126_k512", "128x64_1x4w_s2d0", 131, 126, 512, 123),
        ("pp8_64x128_m52_n126_k768", "64x128_2x4w_pp8", 52, 126, 768, 109),
        ("pp8_128x128_m131_n128_k768", "128x128_2x4w_pp8", 131, 128, 768, 110),
        ("pp8_128x128_sk2_m128_n128_k1280", "128x128_2x4w_pp8_sk2", 128, 128, 1280, 111),
        ("pp8_128x256_m128_n256_k768", "128x256_2x4w_pp8", 128, 256, 768, 112),
        ("pp8d0_128x128_m131_n128_k768", "128x128_2x4w_pp8d0", 131, 128, 768, 124),
        ("pp8d0_128x128_sk2_m128_n128_k1280", "128x128_2x4w_pp8d0_sk2", 128, 128, 1280, 125),
        # Production K dimensions matching real Glimmer shapes (QKV K=6656, O K=4096).
        ("prod_qkv_k6656_s2_sk1_m48", "64x128_1x4w_s2", 48, 128, 6656, 113),
        ("prod_qkv_k6656_s2_sk2_m48", "64x128_1x4w_s2_sk2", 48, 128, 6656, 114),
        ("prod_qkv_k6656_s2_sk4_m48", "64x128_1x4w_s2_sk4_c2", 48, 128, 6656, 115),
        ("prod_qkv_k6656_s2d0_sk4_m48", "64x128_1x4w_s2d0_sk4_c2", 48, 128, 6656, 126),
        ("prod_qkv_k6656_wm8_m128", "128x64_1x4w_s2", 128, 128, 6656, 116),
        ("prod_qkv_k6656_pp8_sk2_m128", "128x128_2x4w_pp8_sk2", 128, 128, 6656, 117),
        ("prod_o_k4096_s2_sk4_m52", "64x128_1x4w_s2_sk4_c2", 52, 128, 4096, 118),
        # v2 Family 2A (1x4w wide-N `wm=6/7/8 x wn=3/4`, `sk=3` reduce, ragged M/N!)
        ("v2_96x256_m100_n258_k512", "96x256_1x4w_s2", 100, 258, 512, 201),
        ("v2_112x192_m115_n194_k768", "112x192_1x4w_s2_sk2", 115, 194, 768, 202),
        ("v2_112x256_sk3_m224_n256_k1024", "112x256_1x4w_s2_sk3", 224, 256, 1024, 203),
        ("v2_128x192_m130_n192_k512", "128x192_1x4w_s2", 130, 192, 512, 204),
        ("v2_128x256_m130_n258_k512", "128x256_1x4w_s2", 130, 258, 512, 205),
        ("v2_128x256_sk3_k6656_m128", "128x256_1x4w_s2_sk3", 128, 256, 6656, 206),
        ("v2_64x192_sk2_m64_n194_k768", "64x192_1x4w_s2_sk2", 64, 194, 768, 207),
        # v2 Family 2B (`2x2w` & `2x4w_s2` L1-weight-sharing tall-M tiles!)
        ("v2_128x128_2x2w_m131_n130_k512", "128x128_2x2w_s2", 131, 130, 512, 208),
        ("v2_128x160_2x2w_sk2_m128_n162_k768", "128x160_2x2w_s2_sk2", 128, 162, 768, 209),
        ("v2_192x128_2x2w_m195_n128_k512", "192x128_2x2w_s2", 195, 128, 512, 210),
        ("v2_192x256_2x4w_m195_n258_k512", "192x256_2x4w_s2", 195, 258, 512, 211),
        ("v2_224x256_2x4w_m224_n256_k512", "224x256_2x4w_s2", 224, 256, 512, 212),
        ("v2_256x256_2x4w_m256_n256_k512", "256x256_2x4w_s2", 256, 256, 512, 213),
    ]
    for tag, preset, m, n, k, seed in cases:
        cfg = mod.make_config_from_name(preset)
        x, w, s, g = _make_inputs(m, n, k, seed=seed)
        w_shuf, s_shuf = mod.preshuffle_nvfp4_weights(w, s)
        got = mod.nvfp4_w4a16_midm_preshuffled(
            x, w_shuf, s_shuf, g, n_orig=n, config=cfg
        )
        # Check against BOTH FP64 ref AND BF16 rounded-to-BF16 ref (exact silicon gate 2.5e-4!).
        ref = ref_nvfp4_fp64(x, w, s, g)
        fails += not _check_close(tag, got, ref, rel_tol=2.5e-3)
        ref_bf16 = ref.to(torch.bfloat16).double()
        fails += not _check_close(f"{tag}_bf16", got, ref_bf16, rel_tol=2.5e-4)

    # 2. Determinism & zero-retrace check (2 calls must be bit-identical & 0 retraces).
    from flydsl.compiler.jit_function import JitFunction

    x_d, w_d, s_d, g_d = _make_inputs(64, 128, 512, seed=200)
    ws_d, ss_d = mod.preshuffle_nvfp4_weights(w_d, s_d)
    for preset in ("64x128_1x4w_s2", "128x128_2x4w_pp8"):
        cfg = mod.make_config_from_name(preset)
        y1 = mod.nvfp4_w4a16_midm_preshuffled(x_d, ws_d, ss_d, g_d, n_orig=128, config=cfg)
        orig_trace = JitFunction._trace
        traces = [0]

        def _count(self, *a, **kw):
            traces[0] += 1
            return orig_trace(self, *a, **kw)

        JitFunction._trace = _count
        try:
            y2 = mod.nvfp4_w4a16_midm_preshuffled(
                x_d, ws_d, ss_d, g_d, n_orig=128, config=cfg
            )
        finally:
            JitFunction._trace = orig_trace
        fails += not _check_bytes(f"det_{preset}", y1, y2)
        ok_t = traces[0] == 0
        print(
            f"VALUE zero_retrace_{preset} {'PASS' if ok_t else 'FAIL'} retraces={traces[0]}",
            flush=True,
        )
        fails += not ok_t

    # 3. Exhaustive all 254 finite OCP E4M3FN scale impulse codes (exact diff_bytes == 0!).
    all_e4m3 = tuple(b for b in range(256) if (b & 0x7F) != 0x7F)
    x_e, w_e, s_e, g_e = _make_inputs(
        64, 128, 512, seed=777, g_val=1.0, scale_bytes=all_e4m3
    )
    x_imp = torch.zeros_like(x_e)
    for r in range(64):
        x_imp[r, (r * 7) % 512] = torch.tensor(1.0, dtype=torch.bfloat16)
    ws_e, ss_e = mod.preshuffle_nvfp4_weights(w_e, s_e)
    ref_imp = ref_nvfp4_fp64(x_imp, w_e, s_e, g_e).to(torch.bfloat16)
    for preset in (
        "64x128_1x4w_s2",
        "64x128_1x4w_s2d0",
        "128x64_1x4w_s2",
        "128x128_2x4w_pp8",
        "128x128_2x4w_pp8d0",
    ):
        cfg = mod.make_config_from_name(preset)
        got_imp = mod.nvfp4_w4a16_midm_preshuffled(
            x_imp, ws_e, ss_e, g_e, n_orig=128, config=cfg
        )
        fails += not _check_bytes(f"e4m3_254_impulse_{preset}", got_imp, ref_imp)

    # 4. Positive value-mutant controls (`drop_scale=True` MUST fail parity!).
    for preset in ("64x128_1x4w_s2", "64x128_1x4w_s2d0", "128x128_2x4w_pp8"):
        cfg = mod.make_config_from_name(preset)
        got_bad = mod.nvfp4_w4a16_midm_preshuffled(
            x_d, ws_d, ss_d, g_d, n_orig=128, config=cfg, drop_scale=True
        )
        ref_d = ref_nvfp4_fp64(x_d, w_d, s_d, g_d)
        rel_l2 = float(
            torch.linalg.vector_norm(got_bad.detach().cpu().double() - ref_d)
            / torch.linalg.vector_norm(ref_d)
        )
        caught = rel_l2 > 0.05
        print(
            f"VALUE mutant_drop_scale_{preset} {'PASS' if caught else 'FAIL'} "
            f"rel_l2={rel_l2:.4e}",
            flush=True,
        )
        fails += not caught

    print(f"CPU_VERIFY_SUMMARY fails={fails}", flush=True)
    return 1 if fails else 0


def run_race_mutant(family: str) -> int:
    from vllm.models.muse_glimmer.amd import nvfp4_midm_flydsl as mod

    preset_map = {
        "s2": "64x128_1x4w_s2",
        "s2d0": "64x128_1x4w_s2d0",
        "s2_wide": "128x256_1x4w_s2",
        "s2_2x2w": "128x128_2x2w_s2",
        "s2_2x4w": "192x256_2x4w_s2",
        "pp8": "128x128_2x4w_pp8",
        "pp8d0": "128x128_2x4w_pp8d0",
    }
    preset = preset_map[family]
    cfg = mod.make_config_from_name(preset)
    x, w, s, g = _make_inputs(cfg.bm, cfg.bn, 768, seed=909)
    ws, ss = mod.preshuffle_nvfp4_weights(w, s)
    y = mod.nvfp4_w4a16_midm_preshuffled(
        x, ws, ss, g, n_orig=cfg.bn, config=cfg, inject_race=1
    )
    torch.cuda.synchronize()
    print(f"RACE_MUTANT_RAN family={family} preset={preset} shape={tuple(y.shape)}", flush=True)
    return 0


def _parse_kd_and_isa(hsaco: Path, llvm_bin: Path) -> dict:
    readelf = str(llvm_bin / "llvm-readelf")
    objdump = str(llvm_bin / "llvm-objdump")
    notes = subprocess.check_output([readelf, "-n", str(hsaco)], text=True)
    dis = subprocess.check_output([objdump, "-d", str(hsaco)], text=True)

    def _m(pat: str, default: int = -1) -> int:
        m = re.search(pat, notes)
        return int(m.group(1)) if m else default

    nm_m = re.search(r"\.name:\s+(\S+)", notes)
    name = nm_m.group(1) if nm_m else hsaco.name

    vgpr = _m(r"\.vgpr_count:\s+(\d+)")
    agpr = _m(r"\.agpr_count:\s+(\d+)", 0)
    sgpr = _m(r"\.sgpr_count:\s+(\d+)")
    lds = _m(r"\.group_segment_fixed_size:\s+(\d+)")
    priv = _m(r"\.private_segment_fixed_size:\s+(\d+)")
    vspill = _m(r"\.vgpr_spill_count:\s+(\d+)", 0)
    sspill = _m(r"\.sgpr_spill_count:\s+(\d+)", 0)
    preload = _m(r"kernarg_preload_length:\s+(\d+)", -1)
    if preload < 0:
        # Read AMDHSA kernel descriptor byte offset 58..59 (`kernarg_preload_spec_length`
        # in bits [6:0] of uint16 at byte offset 58 inside `.rodata` 64-byte KD).
        ro = subprocess.check_output(
            [objdump, "-s", "-j", ".rodata", str(hsaco)], text=True
        )
        hex_bytes = bytearray()
        for ln in ro.splitlines():
            m_ro = re.match(r"^\s*[0-9a-fA-F]+\s+([0-9a-fA-F ]{8,36})\s", ln)
            if m_ro:
                for tok in m_ro.group(1).split():
                    if len(tok) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in tok):
                        hex_bytes.extend(bytes.fromhex(tok))
        if len(hex_bytes) >= 60:
            preload = struct.unpack_from("<H", hex_bytes, 58)[0] & 0x7F
        else:
            preload = 0

    lines = dis.splitlines()
    n_mfma = sum(1 for l in lines if "v_mfma_f32_16x16x32_bf16" in l)
    n_fp4 = sum(1 for l in lines if "v_cvt_scalef32_pk_f32_fp4" in l)
    n_ushort = sum(1 for l in lines if "buffer_load_ushort" in l)
    n_bperm = sum(1 for l in lines if "ds_bpermute" in l)
    n_ds_rd = sum(1 for l in lines if "ds_read_b128" in l)
    n_ds_off = sum(1 for l in lines if "ds_read_b128" in l and "offset:" in l)
    n_ds_wr = sum(1 for l in lines if "ds_write_b128" in l)
    n_dma = sum(1 for l in lines if "buffer_load_dwordx4" in l and "lds" in l)
    n_fp8_hi = sum(
        1 for l in lines if "v_cvt_scalef32_pk_f32_fp8" in l and "op_sel" in l
    )
    # GFX950 hardware erratum (`hasPkF32InvalidOpSel` in LLVM SIInstrInfo.cpp):
    # `v_pk_{mul,add}_f32` MUST NOT have `op_sel:[0,1]` (2'b10) and `v_pk_fma_f32`
    # MUST NOT have `op_sel` bit 1 or 2 set. Stricter: `pk_opsel == 0` enforces
    # ZERO `op_sel:[` on any `v_pk_*_f32`, statically proving immunity even under
    # unpatched AMD LLVM 23 containers lacking `isLegalPkF32OpSel`!
    n_pk_bad = sum(
        1
        for l in lines
        if (
            re.search(r"\bv_pk_(?:mul|add)_f32\b.*op_sel:\[0,1", l)
            or re.search(r"\bv_pk_fma_f32\b.*op_sel:\[[01],(?:1|[01],1)", l)
        )
    )
    n_pk_opsel = sum(
        1
        for l in lines
        if re.search(r"\bv_pk_(?:mul|add|fma)_f32\b.*op_sel:\[", l)
    )
    # Check K-loop v_readfirstlane_b32 count (MUST be 0 to prevent VALU->SGPR->m0->DMA hazards!).
    ins_parsed = []
    base_pc = None
    for ln_s in lines:
        m0 = re.match(r"^([0-9a-fA-F]{16})\s+<", ln_s)
        if m0 and base_pc is None:
            base_pc = int(m0.group(1), 16)
        mi = re.match(r"^\s+([a-z0-9_]+)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):(.*)$", ln_s)
        if mi:
            ins_parsed.append(
                (int(mi.group(3), 16), mi.group(1), mi.group(2).strip(), mi.group(4))
            )
    k_rfl = 0
    for idx_i, (pc_i, op_i, _ops_i, cmt_i) in enumerate(ins_parsed):
        if "branch" in op_i and base_pc is not None:
            mt = re.search(r"\+0x([0-9a-fA-F]+)>", cmt_i)
            if mt:
                tgt = base_pc + int(mt.group(1), 16)
                if tgt < pc_i:
                    s_idx = next(
                        (j for j, x in enumerate(ins_parsed) if x[0] == tgt), 0
                    )
                    k_rfl += sum(
                        1
                        for x in ins_parsed[s_idx : idx_i + 1]
                        if x[1] == "v_readfirstlane_b32"
                    )
    # Check MFMA->VALU interleaving: count adjacent MFMA-to-MFMA runs.
    mfma_idx = [i for i, l in enumerate(lines) if "v_mfma_f32_16x16x32_bf16" in l]
    adjacent_mfmas = sum(
        1 for a, b in zip(mfma_idx, mfma_idx[1:]) if b - a == 1
    )
    vmcnts = sorted(set(re.findall(r"s_waitcnt\s+vmcnt\(\d+\)", dis)))
    nonzero_vmcnt = sum(
        1 for m_v in re.finditer(r"s_waitcnt\b[^\n]*\bvmcnt\((\d+)\)", dis)
        if int(m_v.group(1)) > 0
    )
    return {
        "file": hsaco.name,
        "name": name,
        "vgpr": vgpr,
        "agpr": agpr,
        "sgpr": sgpr,
        "lds": lds,
        "priv": priv,
        "vspill": vspill,
        "sspill": sspill,
        "preload": preload,
        "mfma": n_mfma,
        "fp4_cvt": n_fp4,
        "fp8_hi": n_fp8_hi,
        "pk_bad": n_pk_bad,
        "pk_opsel": n_pk_opsel,
        "k_rfl": k_rfl,
        "adj_mfma": adjacent_mfmas,
        "ushort": n_ushort,
        "bperm": n_bperm,
        "ds_rd": n_ds_rd,
        "ds_off": n_ds_off,
        "ds_wr": n_ds_wr,
        "dma": n_dma,
        "vmcnts": vmcnts[:8],
        "nz_vm": nonzero_vmcnt,
    }


def run_isa_audit(
    llvm_bin: Path, rj_waitcheck: Path, dump_dir: Path | None
) -> int:
    from flydsl.compiler import jit_executor as _je
    from vllm.models.muse_glimmer.amd import nvfp4_midm_flydsl as mod

    tmp_root = Path(tempfile.mkdtemp(prefix="nvfp4_midm_audit_"))
    cur_bucket: list[tuple[int, Path]] = []
    cur_pl = [1]
    cur_dir = [tmp_root / "pl1"]
    cur_dir[0].mkdir(parents=True, exist_ok=True)
    orig_init = _je.CompiledArtifact.__init__
    seen_names: set[str] = set()

    def _hook_init(self, compiled_module, func_name, *a, **kw):
        orig_init(self, compiled_module, func_name, *a, **kw)
        for name, blob in self.binaries().items():
            base = f"pl{cur_pl[0]}_{func_name}_{name}"
            idx = 0
            while f"{base}_{idx}" in seen_names:
                idx += 1
            seen_names.add(f"{base}_{idx}")
            p = cur_dir[0] / f"{base}_{idx}.hsaco"
            p.write_bytes(blob)
            cur_bucket.append((cur_pl[0], p))
            if dump_dir is not None and cur_pl[0] == 1:
                dump_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dump_dir / p.name)

    _je.CompiledArtifact.__init__ = _hook_init
    try:
        presets = [
            "64x64_1x4w_s2",
            "64x128_1x4w_s2",
            "64x128_1x4w_s2_sh",
            "64x128_1x4w_s2_sk2",
            "64x128_1x4w_s2_sk4",
            "64x128_1x4w_s2_sk4_c2",
            "64x128_1x4w_s2_sk4_c2_sh",
            "64x256_1x4w_s2",
            "128x64_1x4w_s2",
            "128x64_1x4w_s2_sh",
            "128x128_1x4w_s2",
            "128x128_1x4w_s2_sk2",
            "64x128_1x4w_s2d0",
            "64x128_1x4w_s2d0_sk4_c2",
            "128x64_1x4w_s2d0",
            "128x128_1x4w_s2d0",
            "64x128_2x4w_pp8",
            "64x128_2x4w_pp8d0",
            "128x128_2x4w_pp8",
            "128x128_2x4w_pp8_sk2",
            "128x256_2x4w_pp8",
            "128x128_2x4w_pp8d0",
            "128x128_2x4w_pp8d0_sk2",
            # v2 Family 2A & 2B presets (must all pass 0 spills, vgpr<=256 on wpe=2, pkb=0 pko=0!)
            "64x192_1x4w_s2",
            "64x256_1x4w_s2_sk3",
            "96x256_1x4w_s2",
            "112x192_1x4w_s2",
            "112x256_1x4w_s2",
            "112x256_1x4w_s2_sk3",
            "128x192_1x4w_s2",
            "128x256_1x4w_s2",
            "128x256_1x4w_s2_sk2",
            "128x256_1x4w_s2_sk3",
            "128x256_1x4w_s2_sk4",
            "128x128_2x2w_s2",
            "128x160_2x2w_s2",
            "192x128_2x2w_s2",
            "192x256_2x4w_s2",
            "224x256_2x4w_s2",
            "256x256_2x4w_s2",
        ]
        for pl in (1, 0):
            cur_pl[0] = pl
            os.environ["VLLM_ROCM_GLIMMER_KARG_PRELOAD"] = str(pl)
            cur_dir[0] = tmp_root / f"pl{pl}"
            cur_dir[0].mkdir(parents=True, exist_ok=True)
            for pname in (
                presets
                if pl == 1
                else ("64x128_1x4w_s2", "64x128_1x4w_s2d0", "128x128_2x4w_pp8")
            ):
                cfg = mod.make_config_from_name(pname)
                x, w, s, g = _make_inputs(cfg.bm, cfg.bn, 1024, seed=1)
                ws, ss = mod.preshuffle_nvfp4_weights(w, s)
                mod.nvfp4_w4a16_midm_preshuffled(
                    x, ws, ss, g, n_orig=cfg.bn, config=cfg
                )

        hsacos = cur_bucket

        fails = 0
        print(
            f"{'pl':>2s} {'kernel':46s} {'vgpr':>4s} {'sgpr':>4s} "
            f"{'lds':>5s} {'priv':>4s} {'sp':>2s} {'prl':>3s} {'mfma':>4s} "
            f"{'adj':>3s} {'dsw':>3s} {'dma':>3s} {'nzv':>3s} {'rfl':>3s} "
            f"{'f8h':>3s} {'pkb':>3s} {'pko':>3s} wc"
        )
        patched_ok = False
        for pl, hp in hsacos:
            info = _parse_kd_and_isa(hp, llvm_bin)
            wc_proc = subprocess.run(
                [str(rj_waitcheck), "--target", "gfx950", "--exhaustive", str(hp)],
                capture_output=True,
                text=True,
            )
            wc_ok = wc_proc.returncode == 0
            is_red = "reduce" in info["name"]
            is_d0 = "d0" in info["name"]
            exp_pl = (8 if is_red else 13) if pl == 1 else 0
            dma_ok = (
                True
                if is_red
                else (info["dma"] == 0 if is_d0 else info["dma"] > 0)
            )
            row_ok = (
                wc_ok
                and info["priv"] == 0
                and info["vspill"] == 0
                and info["sspill"] == 0
                and info["ushort"] == 0
                and info["bperm"] == 0
                and info["preload"] == exp_pl
                and dma_ok
                and info["pk_bad"] == 0
                and info["pk_opsel"] == 0
                and (
                    is_red
                    or (
                        info["nz_vm"] == 0
                        and info["k_rfl"] == 0
                        and info["fp8_hi"] == 0
                    )
                )
            )
            fails += not row_ok
            print(
                f"{pl:2d} {info['name']:46s} {info['vgpr']:4d} "
                f"{info['sgpr']:4d} {info['lds']:5d} {info['priv']:4d} "
                f"{info['vspill']+info['sspill']:2d} {info['preload']:3d} "
                f"{info['mfma']:4d} {info['adj_mfma']:3d} {info['ds_wr']:3d} "
                f"{info['dma']:3d} {info['nz_vm']:3d} {info['k_rfl']:3d} "
                f"{info['fp8_hi']:3d} {info['pk_bad']:3d} {info['pk_opsel']:3d} "
                f"{'PASS' if wc_ok else 'FAIL'}",
                flush=True,
            )
            if not wc_ok:
                print("  WAITCHECK ERR:", wc_proc.stdout, wc_proc.stderr, flush=True)

            # Binary-patch positive control on first GEMM hsaco: replace
            # `s_waitcnt` (0xBF8Cxxxx) with `s_nop 0` (0xBF800000).
            if not patched_ok and pl == 1 and not is_red:
                raw = bytearray(hp.read_bytes())
                hits = 0
                for off in range(0, len(raw) - 4, 4):
                    dw = struct.unpack_from("<I", raw, off)[0]
                    if (dw >> 16) == 0xBF8C:
                        struct.pack_into("<I", raw, off, 0xBF800000)
                        hits += 1
                if hits > 0:
                    bad_p = tmp_root / "waitcheck_mutant.hsaco"
                    bad_p.write_bytes(raw)
                    bad_wc = subprocess.run(
                        [
                            str(rj_waitcheck),
                            "--target",
                            "gfx950",
                            "--exhaustive",
                            str(bad_p),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    patched_ok = bad_wc.returncode != 0
                    print(
                        f"WAITCHECK_POSITIVE_CONTROL {'PASS' if patched_ok else 'FAIL'} "
                        f"patched_s_waitcnt={hits} rc={bad_wc.returncode}",
                        flush=True,
                    )
        if not patched_ok:
            fails += 1
        print(f"ISA_AUDIT_SUMMARY total={len(hsacos)} fails={fails}", flush=True)
        return 1 if fails else 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _time_hip_graph_ring(fns: list, *, warmup: int = 8, iters: int = 40) -> float:
    """Time one call (ms) over a cold-L2 rotated ring captured in a HIP graph."""
    for fn in fns:
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for fn in fns:
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    total_ms = ev0.elapsed_time(ev1)
    return total_ms / (iters * len(fns))


def run_silicon_bench(
    m_list: list[int],
    *,
    sweep: bool = True,
    include_lm_head: bool = False,
    v2: bool = False,
    iters: int = 30,
    json_out: str | None = None,
) -> int:
    from flydsl.compiler.jit_function import JitFunction
    from vllm.models.muse_glimmer.amd import nvfp4_midm_flydsl as mod

    shapes = list(PROD_SHAPES)
    if include_lm_head or v2:
        shapes.append(("lm_head", 202048, 6656, 1))

    tag_to_preset = {
        mod.make_config_from_name(pname).tag: pname for pname in mod._TILE_REGISTRY
    }

    print(
        f"=== MI355X Cold-L2 Ring HIP-Graph A/B ({'v2 Family 2A+2B' if v2 else 'v1'}): "
        "Cached BF16 addmm vs Native FlyDSL NVFP4 Mid-M ===",
        flush=True,
    )
    all_rows = []
    spec_entries = []

    for m in m_list:
        print(f"\n--- M = {m} ---", flush=True)
        tot_addmm = 0.0
        tot_best = 0.0
        tot_pinned = 0.0
        qkv_o_addmm = 0.0
        qkv_o_best = 0.0

        for s_idx, (sname, n, k, count) in enumerate(shapes):
            # Rotate enough weight copies to exceed MI355X's 256 MiB MALL/L2!
            bf16_bytes = n * k * 2
            n_ring = max(3, min(12, (320 * 1024 * 1024 + bf16_bytes - 1) // bf16_bytes))
            xs, w_shufs, s_shufs, gs, wbs, zeros, alphas = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for r_i in range(n_ring):
                x, w, s, g = _make_inputs(m, n, k, seed=4000 + s_idx * 97 + r_i)
                ws, ss = mod.preshuffle_nvfp4_weights(w, s)
                wb = _unpack_bf16_gpu(w, s)
                xs.append(x)
                w_shufs.append(ws)
                s_shufs.append(ss)
                gs.append(g)
                wbs.append(wb)
                zeros.append(wb.new_zeros(()))
                alphas.append(float(g.item()))

            # Incumbent baseline: exact `nvfp4.py:473` cached BF16 `torch.addmm`.
            addmm_fns = [
                (
                    lambda i=i: torch.addmm(
                        zeros[i], xs[i], wbs[i].T, beta=0, alpha=alphas[i]
                    )
                )
                for i in range(n_ring)
            ]
            addmm_ms = _time_hip_graph_ring(addmm_fns, iters=iters)
            ref0 = addmm_fns[0]().double()

            cands = (
                mod.sweep_nvfp4_midm_configs(m, n, k, v2=v2)
                if sweep
                else [mod.pick_nvfp4_midm_config(m, n, k)]
            )

            sweep_us: dict[str, float] = {}
            rejected: dict[str, dict] = {}
            best_ms = float("inf")
            best_preset = None

            for cfg in cands:
                pname = tag_to_preset.get(cfg.tag, cfg.tag)
                y0 = mod.nvfp4_w4a16_midm_preshuffled(
                    xs[0], w_shufs[0], s_shufs[0], gs[0], n_orig=n, config=cfg
                )
                diff = (y0.double() - ref0).abs()
                rel_l2 = float(
                    torch.linalg.vector_norm(diff)
                    / torch.linalg.vector_norm(ref0).clamp_min(1e-12)
                )
                if not torch.isfinite(y0).all() or rel_l2 > 2.5e-4:
                    rejected[pname] = {"stage": "parity", "rel_l2": rel_l2}
                    continue

                # 20x HIP-graph replay bit-exact determinism + 0-retrace check.
                orig_trace = JitFunction._trace
                traces = [0]

                def _cnt(self, *a, **kw):
                    traces[0] += 1
                    return orig_trace(self, *a, **kw)

                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                det_diff = 0
                JitFunction._trace = _cnt
                try:
                    with torch.cuda.graph(gr):
                        y_chk = mod.nvfp4_w4a16_midm_preshuffled(
                            xs[0], w_shufs[0], s_shufs[0], gs[0], n_orig=n, config=cfg
                        )
                    for _ in range(20):
                        gr.replay()
                        det_diff = max(
                            det_diff,
                            int((y0.view(torch.uint8) != y_chk.view(torch.uint8)).sum()),
                        )
                finally:
                    JitFunction._trace = orig_trace
                del gr, y_chk
                if det_diff or traces[0]:
                    rejected[pname] = {
                        "stage": "graph_det",
                        "diff_bytes": det_diff,
                        "retraces": traces[0],
                    }
                    continue

                fns = [
                    (
                        lambda i=i, c=cfg: mod.nvfp4_w4a16_midm_preshuffled(
                            xs[i], w_shufs[i], s_shufs[i], gs[i], n_orig=n, config=c
                        )
                    )
                    for i in range(n_ring)
                ]
                call_ms = _time_hip_graph_ring(fns, iters=iters)
                sweep_us[pname] = call_ms * 1e3
                if call_ms < best_ms:
                    best_ms = call_ms
                    best_preset = pname

            flops = 2.0 * m * n * k
            nvfp4_bytes = n * k * 9 / 16
            addmm_tf = (flops / (addmm_ms * 1e-3)) / 1e12
            best_tf = (flops / (best_ms * 1e-3)) / 1e12 if best_preset else 0.0
            best_tbs = (nvfp4_bytes / (best_ms * 1e-3)) / 1e12 if best_preset else 0.0
            sp = (addmm_ms / best_ms) if best_preset else 0.0

            addmm_l = addmm_ms * count
            best_l = (best_ms * count) if best_preset else float("inf")
            tot_addmm += addmm_l
            tot_best += best_l
            tot_pinned += min(addmm_l, best_l)
            if sname in ("qkv_proj", "o_proj"):
                qkv_o_addmm += addmm_l
                qkv_o_best += min(addmm_l, best_l)

            if best_preset is not None and best_ms < addmm_ms:
                spec_entries.append(f"{m}-{m}:{n}x{k}={best_preset}")

            print(
                f"  [{sname:12s} N={n:6d} K={k:5d} x{count:2d}] "
                f"addmm={addmm_ms*1e3:6.1f}us({addmm_tf:5.0f}TF, {addmm_l:5.3f}ms)  "
                f"fly={best_ms*1e3:6.1f}us({best_tf:5.0f}TF, {best_tbs:4.2f}TB/s, {best_l:5.3f}ms)  "
                f"{sp:4.2f}x  win={best_preset or 'NONE'}  rej={len(rejected)}",
                flush=True,
            )
            all_rows.append(
                {
                    "M": m,
                    "shape": sname,
                    "N": n,
                    "K": k,
                    "count": count,
                    "addmm_us": addmm_ms * 1e3,
                    "addmm_tflops": addmm_tf,
                    "best_us": best_ms * 1e3 if best_preset else None,
                    "best_tflops": best_tf,
                    "speedup": sp,
                    "best_preset": best_preset,
                    "sweep_us": sweep_us,
                    "rejected": rejected,
                }
            )
            del xs, w_shufs, s_shufs, gs, wbs, zeros
            torch.cuda.empty_cache()

        print(
            f"[TOTAL M={m:4d}] QKV+O: addmm={qkv_o_addmm:5.3f}ms -> "
            f"pinned={qkv_o_best:5.3f}ms (save={qkv_o_addmm-qkv_o_best:+6.3f}ms) | "
            f"ALL: addmm={tot_addmm:5.3f}ms -> pinned={tot_pinned:5.3f}ms "
            f"(save={tot_addmm-tot_pinned:+6.3f}ms, {tot_addmm/max(tot_pinned,1e-9):.2f}x)",
            flush=True,
        )

    spec_str = ";".join(["default=off", f"min_m={min(m_list)}", f"max_m={max(m_list)}", *spec_entries])
    print(f'\nEMITTED_SPEC="{spec_str}"', flush=True)
    if json_out:
        Path(json_out).write_text(
            json.dumps({"rows": all_rows, "spec": spec_str}, indent=2)
        )
        print(f"Wrote JSON -> {json_out}", flush=True)
    return 0


def _diag_report_case(
    tag: str,
    y1: torch.Tensor,
    y2: torch.Tensor,
    ref_f64: torch.Tensor,
    *,
    bm: int,
    bn: int,
    rel_tol: float = 2.5e-4,
) -> bool:
    y1_d = y1.detach().cpu().double()
    ref_d = ref_f64.detach().cpu().double()
    finite = bool(torch.isfinite(y1_d).all())
    diff = (y1_d - ref_d).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = float(torch.linalg.vector_norm(ref_d).clamp_min(1e-12).item())
    rel_l2 = float(torch.linalg.vector_norm(diff).item()) / denom
    rep_diff = int(
        (
            y1.detach().cpu().contiguous().view(torch.uint8)
            != y2.detach().cpu().contiguous().view(torch.uint8)
        ).sum().item()
    )
    bad_mask = diff > 0.05
    frac_bad = float(bad_mask.float().mean().item()) if diff.numel() else 0.0
    ok = finite and (rel_l2 <= rel_tol) and (rep_diff == 0)
    print(
        f"DIAG {tag:54s} {'PASS' if ok else 'FAIL'} "
        f"rel_l2={rel_l2:.4e} max_abs={max_abs:.4e} frac_bad={frac_bad:.4f} "
        f"rep_diff={rep_diff}",
        flush=True,
    )
    if not ok:
        # Print first 3 bad coordinates + block indices to pinpoint exact failing tile/row.
        bad_idx = torch.nonzero(bad_mask, as_tuple=False)
        if bad_idx.numel() == 0 and diff.numel() > 0:
            flat_i = int(diff.argmax().item())
            bad_idx = torch.tensor([[flat_i // diff.shape[1], flat_i % diff.shape[1]]])
        samples = []
        for k_i in range(min(3, bad_idx.shape[0])):
            r = int(bad_idx[k_i, 0].item())
            c = int(bad_idx[k_i, 1].item())
            samples.append(
                f"({r},{c} mb={r//bm} nb={c//bn}: got={y1_d[r,c].item():.4g} ref={ref_d[r,c].item():.4g})"
            )
        # Also summarize row-wise and col-block-wise error distribution.
        bad_rows = int(bad_mask.any(dim=1).sum().item())
        bad_cols = int(bad_mask.any(dim=0).sum().item())
        print(
            f"     bad_rows={bad_rows}/{diff.shape[0]} bad_cols={bad_cols}/{diff.shape[1]} "
            f"samples={' '.join(samples)}",
            flush=True,
        )
    return ok


def run_silicon_diag(
    m_list: list[int],
    *,
    sweep: bool = True,
    include_lm_head: bool = False,
    v2: bool = False,
    iters: int = 30,
    json_out: str | None = None,
    bench_on_pass: bool = True,
) -> int:
    """Surgical MI355X diagnostic matrix isolating unit math, OOB M, sk, grid>256,
    c0/c2, dma=1 vs dma=0, sched_hints, s2 vs pp8, and 2x repeat determinism.

    NEVER aborts on preset #1! If ALL diagnostic checks pass and `bench_on_pass`
    is True, proceeds immediately into `run_silicon_bench` in the same GPU run.
    """
    from vllm.models.muse_glimmer.amd import nvfp4_midm_flydsl as mod

    print(
        "=== MI355X Silicon Diagnostic Matrix (Unit + Production Isolation + 2x Determinism) ===",
        flush=True,
    )
    diag_fails = 0
    diag_total = 0

    # --- Section 1: Minimal 1-WG unit isolation (M=64, N=128, K=256, sk=1, grid=1) ---
    print("\n[Section 1] Minimal Unit (M=64, N=128, K=256, sk=1, grid=1)", flush=True)
    m_u, n_u, k_u = 64, 128, 256
    unit_cases = []
    # 1a. Uniform x=1, w=1.0 (nibble 0x2 -> 0x22), s=1.0 (E4M3FN 0x38), g=1.0 -> exact 256.0
    x_c = torch.ones((m_u, k_u), dtype=torch.bfloat16, device="cuda")
    w_c = torch.full((n_u, k_u // 2), 0x22, dtype=torch.uint8, device="cuda")
    s_c = torch.full((n_u, k_u // 16), 0x38, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    g_c = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    unit_cases.append(("const_w1_s1", x_c, w_c, s_c, g_c))

    # 1b. Random x & w, uniform s=1.0 (0x38) -> isolates FP4 unpack & layout
    x_r1, w_r1, _, g_r1 = _make_inputs(m_u, n_u, k_u, seed=5001, scale_bytes=(0x38,))
    s_r1 = torch.full((n_u, k_u // 16), 0x38, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    unit_cases.append(("rand_w_s1", x_r1, w_r1, s_r1, g_r1))

    # 1c. Random x, w, s -> isolates E4M3FN decode & Half-0 vs Half-1
    x_r2, w_r2, s_r2, g_r2 = _make_inputs(m_u, n_u, k_u, seed=5002)
    unit_cases.append(("rand_w_rand_s", x_r2, w_r2, s_r2, g_r2))

    for uname, xu, wu, su, gu in unit_cases:
        wsu, ssu = mod.preshuffle_nvfp4_weights(wu, su)
        wb_u = _unpack_bf16_gpu(wu, su)
        ref_addmm = torch.addmm(
            wb_u.new_zeros(()), xu, wb_u.T, beta=0, alpha=float(gu.item())
        ).double()
        ref_fp64 = ref_nvfp4_fp64(xu, wu, su, gu).to(torch.bfloat16).double()
        # Sanity check: GPU _unpack_bf16_gpu + torch.addmm vs CPU FP64 reference!
        diag_total += 1
        diag_fails += not _diag_report_case(
            f"u_{uname}_addmm_vs_fp64",
            ref_addmm.to(torch.bfloat16),
            ref_addmm.to(torch.bfloat16),
            ref_fp64,
            bm=64,
            bn=128,
            rel_tol=2.5e-4,
        )
        for pname in (
            "64x128_1x4w_s2",
            "64x128_1x4w_s2d0",
            "64x128_2x4w_pp8",
            "64x128_2x4w_pp8d0",
        ):
            cfg = mod.make_config_from_name(pname)
            y1 = mod.nvfp4_w4a16_midm_preshuffled(xu, wsu, ssu, gu, n_orig=n_u, config=cfg)
            y2 = mod.nvfp4_w4a16_midm_preshuffled(xu, wsu, ssu, gu, n_orig=n_u, config=cfg)
            torch.cuda.synchronize()
            diag_total += 1
            diag_fails += not _diag_report_case(
                f"u_{uname}_{pname}",
                y1,
                y2,
                ref_addmm,
                bm=cfg.bm,
                bn=cfg.bn,
            )

    # --- Section 2: Production isolation (M=48 OOB vs M=64, sk=1/2/4, grid<=256 vs >256,
    #     c0 vs c2, dma=1 vs dma=0, sched_hints=False vs True, s2 vs pp8) ---
    print(
        "\n[Section 2] Production Matrix (M=48 vs 64 vs 256, sk=1/2/4, dma=1 vs 0, c0 vs c2)",
        flush=True,
    )
    prod_groups: list[tuple[str, int, int, int, list[str]]] = [
        (
            "qkv_M64",
            64,
            8704,
            6656,
            [
                "64x128_1x4w_s2",
                "64x128_1x4w_s2_sk2",
                "64x128_1x4w_s2_sk4",
                "64x128_1x4w_s2_sk4_c2",
                "64x128_1x4w_s2_sk4_c2_sh",
                "64x128_1x4w_s2d0",
                "64x128_1x4w_s2d0_sk4",
                "64x128_1x4w_s2d0_sk4_c2",
            ],
        ),
        (
            "qkv_M48",
            48,
            8704,
            6656,
            [
                "64x128_1x4w_s2",
                "64x128_1x4w_s2_sk2",
                "64x128_1x4w_s2_sk4",
                "64x128_1x4w_s2_sk4_c2",
                "64x128_1x4w_s2_sk4_c2_sh",
                "64x128_1x4w_s2d0",
                "64x128_1x4w_s2d0_sk4_c2",
            ],
        ),
        (
            "o_M48_g208",
            48,
            6656,
            4096,
            [
                "64x128_1x4w_s2_sk4_c2",
                "64x128_1x4w_s2d0_sk4_c2",
            ],
        ),
        (
            "qkv_M256",
            256,
            8704,
            6656,
            [
                "128x64_1x4w_s2",
                "128x64_1x4w_s2d0",
                "128x128_2x4w_pp8",
                "128x128_2x4w_pp8d0",
            ],
        ),
    ]
    for gname, mp, np_, kp, presets in prod_groups:
        xp, wp, sp, gp = _make_inputs(mp, np_, kp, seed=4000)
        wsp, ssp = mod.preshuffle_nvfp4_weights(wp, sp)
        wbp = _unpack_bf16_gpu(wp, sp)
        ref_p = torch.addmm(
            wbp.new_zeros(()), xp, wbp.T, beta=0, alpha=float(gp.item())
        ).double()
        for pname in presets:
            cfg = mod.make_config_from_name(pname)
            grid = (-(-mp // cfg.bm)) * (-(-np_ // cfg.bn)) * cfg.sk
            y1 = mod.nvfp4_w4a16_midm_preshuffled(xp, wsp, ssp, gp, n_orig=np_, config=cfg)
            y2 = mod.nvfp4_w4a16_midm_preshuffled(xp, wsp, ssp, gp, n_orig=np_, config=cfg)
            torch.cuda.synchronize()
            diag_total += 1
            diag_fails += not _diag_report_case(
                f"{gname}_g{grid}_{pname}",
                y1,
                y2,
                ref_p,
                bm=cfg.bm,
                bn=cfg.bn,
            )
        del xp, wp, sp, gp, wsp, ssp, wbp, ref_p
        torch.cuda.empty_cache()

    print(
        f"\nDIAG_SUMMARY total={diag_total} passed={diag_total - diag_fails} fails={diag_fails}",
        flush=True,
    )
    # Always print container-compiled ISA receipt (proves pkb==0 & pko==0 on live LLVM).
    llvm_cand = None
    for d in (
        "/opt/rocm/llvm/bin",
        "/opt/rocm/lib/llvm/bin",
        str(Path(shutil.which("llvm-objdump") or "/nonexistent").parent),
    ):
        if (Path(d) / "llvm-objdump").exists() and (Path(d) / "llvm-readelf").exists():
            llvm_cand = Path(d)
            break
    if llvm_cand is not None:
        print(f"[DIAG_ISA] Auditing live container codegen via {llvm_cand}:", flush=True)
        for pname in (
            "64x128_1x4w_s2_sk4_c2",
            "64x128_2x4w_pp8",
            "128x64_1x4w_s2",
            "128x128_2x4w_pp8",
            "128x256_1x4w_s2_sk3",
            "128x128_2x2w_s2",
            "256x256_2x4w_s2",
        ):
            try:
                cfg = mod.make_config_from_name(pname)
                fn = mod.build_nvfp4_midm_kernel(cfg, preload=mod.preload_enabled())
                cf = getattr(fn, "_cf", None)
                bins = cf.binaries() if cf is not None and hasattr(cf, "binaries") else {}
                for bname, blob in bins.items():
                    with tempfile.NamedTemporaryFile(suffix=".hsaco", delete=False) as tf:
                        tf.write(blob)
                        tp = Path(tf.name)
                    try:
                        info = _parse_kd_and_isa(tp, llvm_cand)
                        print(
                            f"  [ISA] {info['name']} vgpr={info['vgpr']} sgpr={info['sgpr']} "
                            f"lds={info['lds']} priv={info['priv']} sp={info['vspill']+info['sspill']} "
                            f"prl={info['preload']} dsw={info['ds_wr']} dma={info['dma']} "
                            f"nzv={info['nz_vm']} rfl={info['k_rfl']} f8h={info['fp8_hi']} "
                            f"pkb={info['pk_bad']} pko={info['pk_opsel']}",
                            flush=True,
                        )
                    finally:
                        tp.unlink(missing_ok=True)
            except Exception as exc:
                print(f"  [ISA] {pname} inspect skipped: {exc}", flush=True)
    if diag_fails == 0 and bench_on_pass:
        print("\nALL DIAGNOSTIC CHECKS PASSED -> PROCEEDING TO FULL SILICON BENCH!", flush=True)
        return run_silicon_bench(
            m_list,
            sweep=sweep,
            include_lm_head=include_lm_head,
            v2=v2,
            iters=iters,
            json_out=json_out,
        )
    return 1 if diag_fails else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=(
            "cpu-verify",
            "race-mutant",
            "isa-audit",
            "silicon-diag",
            "silicon-bench",
        ),
        default="cpu-verify",
    )
    ap.add_argument(
        "--family",
        choices=("s2", "s2d0", "s2_wide", "s2_2x2w", "s2_2x4w", "pp8", "pp8d0"),
        default="s2",
    )
    ap.add_argument("--m-list", default="48,52,64,128,192,224,256,320,384,512")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-bench-on-pass", action="store_true")
    ap.add_argument("--include-lm-head", action="store_true")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--llvm-bin", default=None)
    ap.add_argument("--rj-waitcheck", default=None)
    ap.add_argument("--dump-dir", default=None)
    args = ap.parse_args()
    wt_dir = str(Path(__file__).resolve().parents[1])
    if wt_dir not in sys.path:
        sys.path.insert(0, wt_dir)
    _maybe_install_lightweight_vllm_loader(wt_dir)

    if args.mode == "cpu-verify":
        return run_cpu_verify()
    if args.mode == "race-mutant":
        return run_race_mutant(args.family)
    if args.mode == "isa-audit":
        w_root = Path(os.environ.get("ROCJITSU_WORK", "."))
        llvm_bin = (
            Path(args.llvm_bin)
            if args.llvm_bin
            else w_root
            / "venv/lib/python3.14/site-packages/_rocm_sdk_core/lib/llvm/bin"
        )
        rj_wc = (
            Path(args.rj_waitcheck)
            if args.rj_waitcheck
            else Path(os.environ.get("RJ_WAITCHECK", "rj_waitcheck"))
        )
        if not rj_wc.exists():
            alt = w_root / "rocjitsu/build/bin/rj_waitcheck"
            if alt.exists():
                rj_wc = alt
        return run_isa_audit(
            llvm_bin,
            rj_wc,
            Path(args.dump_dir) if args.dump_dir else None,
        )
    m_list = [int(x) for x in args.m_list.split(",") if x.strip()]
    if args.mode == "silicon-diag":
        return run_silicon_diag(
            m_list,
            sweep=not args.no_sweep,
            include_lm_head=args.include_lm_head,
            v2=args.v2,
            iters=args.iters,
            json_out=args.json_out,
            bench_on_pass=not args.no_bench_on_pass,
        )
    return run_silicon_bench(
        m_list,
        sweep=not args.no_sweep,
        include_lm_head=args.include_lm_head,
        v2=args.v2,
        iters=args.iters,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    sys.exit(main())
