# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for One R9700 (`gfx1201`) Large-M Fused Gate+Up+SwiGLU v6."""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types

import torch

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
KERNEL_PATH = os.path.join(
    WT, "vllm/models/muse_glimmer/amd/int4_r9700_largem_gu_v6_flydsl.py"
)
ENVS_PATH = os.path.join(WT, "vllm/envs.py")
PRESETS_PATH = os.path.join(WT, "vllm/models/muse_glimmer/amd/presets.py")


def _load_v6_module():
    mod_name = "vllm.models.muse_glimmer.amd.int4_r9700_largem_gu_v6_flydsl"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    stub_names = (
        "vllm",
        "vllm.envs",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.ops",
        "vllm.v1.attention.ops.flydsl_kernels",
    )
    saved = {k: sys.modules.get(k) for k in stub_names}
    try:
        vllm_mod = types.ModuleType("vllm")
        envs_mod = types.ModuleType("vllm.envs")
        envs_mod.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6 = False
        envs_mod.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6 = False
        envs_mod.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6_MODE = "auto"
        envs_mod.VLLM_ROCM_GLIMMER_R9700_LARGEM_LIN_V6_MODE = "auto"
        vllm_mod.envs = envs_mod
        sys.modules["vllm"] = vllm_mod
        sys.modules["vllm.envs"] = envs_mod
        for sub in ("vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"):
            sys.modules[sub] = types.ModuleType(sub)
        fk = types.ModuleType("vllm.v1.attention.ops.flydsl_kernels")
        fk._run_compiled = lambda fn, *a, **kw: fn(*a, **kw)
        sys.modules["vllm.v1.attention.ops.flydsl_kernels"] = fk

        spec = importlib.util.spec_from_file_location(mod_name, KERNEL_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_default_off_and_r9700_presets():
    with open(ENVS_PATH) as f:
        envs_src = f.read()
    assert "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6: bool = False" in envs_src
    assert 'os.getenv("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6", "0")' in envs_src
    assert "VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6: bool = False" in envs_src
    assert 'os.getenv("VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6", "0")' in envs_src
    assert 'VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6_MODE: str = "auto"' in envs_src
    assert 'VLLM_ROCM_GLIMMER_R9700_LARGEM_LIN_V6_MODE: str = "auto"' in envs_src
    if os.path.exists(PRESETS_PATH):
        spec = importlib.util.spec_from_file_location("presets_v6_check", PRESETS_PATH)
        presets = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(presets)
        assert (
            presets.resolve_preset("r9700_tp1")["VLLM_ROCM_GLIMMER_R9700_LARGEM_V6"]
            == "1"
        )
        assert (
            presets.resolve_preset("r9700_tp2")["VLLM_ROCM_GLIMMER_R9700_LARGEM_V6"]
            == "1"
        )
        non_r97_presets = (
            "mi355x_fp4",
            "mi355x_int4",
            "mi355x_bf16",
            "xtx_tp1",
            "xtx_tp2",
            "strix",
        )
        for non_r97 in non_r97_presets:
            cfg = presets.resolve_preset(non_r97)
            assert "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6" not in cfg
            assert "VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6" not in cfg


def test_pure_flydsl_ast_hygiene():
    with open(KERNEL_PATH) as f:
        src = f.read()
    tree = ast.parse(src)
    # Zero inline_asm / s_load_b256 / permlanex16 calls in code (docstrings excluded)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.attr if isinstance(fn, ast.Attribute)
                else fn.id if isinstance(fn, ast.Name) else ""
            )
            assert name != "inline_asm", "Forbidden inline_asm call found"
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    assert "permlanex16" not in arg.value
                    assert "s_load_b256" not in arg.value


def test_pack_gate_up_panels_exact_bijection():
    mod = _load_v6_module()
    n, k = 512, 6656
    g = k // 256
    gen = torch.Generator().manual_seed(42)
    qw = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8)
    ws = torch.randn((n, g), generator=gen, dtype=torch.float16)
    off = torch.randn((n, g), generator=gen, dtype=torch.float16)

    pw = mod.pack_gate_up_panels(qw, ws, off)
    assert pw.shape == (n // 32, 2, g, 2112)
    assert pw.dtype == torch.uint8
    assert pw.is_contiguous()
    # Exact 1.000x memory footprint (zero padding overhead!)
    assert pw.numel() == qw.numel() + ws.numel() * 2 + off.numel() * 2

    # Spot-check scale/offset bijection for arbitrary (tile, gu, grp, half, i)
    half_strips = n // 64
    ws_u16 = ws.view(torch.uint16).view(2, half_strips, g, 2, 2, 8)
    off_u16 = off.view(torch.uint16).view(2, half_strips, g, 2, 2, 8)
    for st in (0, 3, half_strips - 1):
        for sub16 in (0, 1):
            t16 = st * 2 + sub16
            for gu in (0, 1):
                for grp in (0, 12, 13, g - 1):
                    rec_u16 = pw[t16, gu, grp, :64].view(torch.uint16).view(2, 8, 2)
                    assert torch.equal(rec_u16[:, :, 0], ws_u16[gu, st, grp, sub16])
                    assert torch.equal(rec_u16[:, :, 1], off_u16[gu, st, grp, sub16])

    # Weakref cache returns identical tensor object
    pw2 = mod.get_packed_gate_up_panels(qw, ws, off)
    pw3 = mod.get_packed_gate_up_panels(qw, ws, off)
    assert pw2.data_ptr() == pw3.data_ptr()

    # Design 2A 128B-aligned FP32-factor 2,176B panel bijection & power-of-2 scaling!
    pwf = mod.pack_gate_up_panels_f32f(qw, ws, off)
    assert pwf.shape == (n // 32, 2, g, 2176)
    assert pwf.dtype == torch.uint8
    assert pwf.is_contiguous()
    for st in (0, 3, half_strips - 1):
        for sub16 in (0, 1):
            t16 = st * 2 + sub16
            for gu in (0, 1):
                for grp in (0, 12, 13, g - 1):
                    hdr = pwf[t16, gu, grp, :128].view(torch.float32).view(2, 2, 8)
                    ws_v = ws.view(2, half_strips, g, 2, 2, 8)[gu, st, grp, sub16]
                    off_v = off.view(2, half_strips, g, 2, 2, 8)[gu, st, grp, sub16]
                    exp_d = ws_v.float() * (2.0**-46)
                    exp_z = off_v.float() * (2.0**46)
                    assert torch.equal(hdr[0], exp_d)
                    assert torch.equal(hdr[1], exp_z)
                    assert torch.equal(pwf[t16, gu, grp, 128:], pw[t16, gu, grp, 64:])
    pwf2 = mod.get_packed_gate_up_panels_f32f(qw, ws, off)
    pwf3 = mod.get_packed_gate_up_panels_f32f(qw, ws, off)
    assert pwf2.data_ptr() == pwf3.data_ptr()

    # Zero-duplication tiny FP32 factor sidecar (`pack_f32_factors`) bijection & cache!
    fac = mod.pack_f32_factors(ws, off)
    assert fac.shape == (n // 32, g, 2, 128)
    assert fac.dtype == torch.uint8
    assert fac.is_contiguous()
    assert fac.numel() == ws.numel() * 8  # ONLY 8 bytes per (row, group), 0 B qw dup!
    ws_s = ws.view(n // 32, g, 2, 2, 8).float() * (2.0**-46)
    off_s = off.view(n // 32, g, 2, 2, 8).float() * (2.0**46)
    fac_f = fac.view(torch.float32).view(n // 32, g, 2, 2, 2, 8)
    assert torch.equal(fac_f[:, :, :, 0], ws_s)
    assert torch.equal(fac_f[:, :, :, 1], off_s)
    fac2 = mod.get_f32_factor_sidecar(ws, off)
    fac3 = mod.get_f32_factor_sidecar(ws, off)
    assert fac2.data_ptr() == fac3.data_ptr()


def test_config_selection():
    mod = _load_v6_module()
    assert mod.pick_largem_gu_v6_config(64, 39936, 6656) is None
    assert (
        mod.pick_largem_gu_v6_config(256, 39936, 6656).name == "alds_nodup_32x128_gn4"
    )
    assert (
        mod.pick_largem_gu_v6_config(257, 39936, 6656).name == "alds_nodup_32x128_gn4"
    )
    assert (
        mod.pick_largem_gu_v6_config(512, 39936, 6656).name == "alds_nodup_64x128_gn4"
    )
    assert (
        mod.pick_largem_gu_v6_config(2048, 19968, 6656).name == "alds_nodup_64x128_gn4"
    )
    assert mod.V6_CONFIGS["alds_nodup_64x128_gn4"].family == "alds_nodup"
    assert mod.V6_CONFIGS["alds_f32f_64x128_gn4"].family == "alds_f32f"
    assert mod.V6_CONFIGS["blds_zig_128x64_w4x4_gn8"].family == "blds_zig"
    assert len(mod.V6_CONFIGS) == 21
    # Standalone linear (down/qkv/o) auto-selection & lm_head exclusion
    assert mod.pick_largem_lin_v6_config(64, 6656, 19968) is None
    assert mod.pick_largem_lin_v6_config(2048, 202048, 6656) is None  # skip lm_head!
    assert (
        mod.pick_largem_lin_v6_config(256, 6656, 19968).name == "lin_nodup_32x256_gn4"
    )
    assert mod.pick_largem_lin_v6_config(257, 8704, 6656).name == "lin_nodup_32x256_gn4"
    assert mod.pick_largem_lin_v6_config(512, 6656, 4096).name == "lin_nodup_64x256_gn4"
    assert (
        mod.pick_largem_lin_v6_config(2048, 4352, 6656).name == "lin_nodup_64x256_gn4"
    )
    assert len(mod.LIN_V6_CONFIGS) == 5


if __name__ == "__main__":
    test_default_off_and_r9700_presets()
    test_pure_flydsl_ast_hygiene()
    test_pack_gate_up_panels_exact_bijection()
    test_config_selection()
    print("ALL 4 CPU UNIT TESTS PASSED")
