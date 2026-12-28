# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit & hygiene tests for MI355X FP4 c4 fusion deliverables."""

import ast
import importlib.util
import os
import re
import sys
import types

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _read_text(rel: str) -> str:
    with open(os.path.join(_REPO, rel), encoding="utf-8") as fp:
        return fp.read()


def _load_isolated():
    saved = {}
    mods = (
        "vllm",
        "vllm.envs",
        "vllm.platforms",
        "vllm.platforms.rocm",
        "vllm.utils",
        "vllm.utils.torch_utils",
        "vllm.models",
        "vllm.models.muse_glimmer",
        "vllm.models.muse_glimmer.amd",
        "vllm.models.muse_glimmer.amd.kernarg_preload",
        "vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl",
        "vllm.models.muse_glimmer.amd.nvfp4_v3_flydsl",
        "vllm.models.muse_glimmer.amd.mxfp4_m16_fused_gu_v2_flydsl",
    )
    for k in mods:
        if k in sys.modules:
            saved[k] = sys.modules[k]

    for pkg in (
        "vllm",
        "vllm.models",
        "vllm.models.muse_glimmer",
        "vllm.models.muse_glimmer.amd",
        "vllm.platforms",
    ):
        m = types.ModuleType(pkg)
        m.__path__ = [os.path.join(_REPO, *pkg.split("."))]
        sys.modules[pkg] = m

    envs = types.ModuleType("vllm.envs")
    envs.VLLM_ROCM_GLIMMER_KARG_PRELOAD = True
    envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4 = False
    envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC = ""
    envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28 = False
    envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ = False
    envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3 = False
    envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE = False
    envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16 = False
    envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC = ""
    envs.VLLM_BATCH_INVARIANT = False
    sys.modules["vllm.envs"] = envs
    sys.modules["vllm"].envs = envs
    sys.modules["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_rocm=lambda: True
    )
    rocm_mod = types.ModuleType("vllm.platforms.rocm")
    rocm_mod.on_gfx950 = lambda: True
    sys.modules["vllm.platforms.rocm"] = rocm_mod
    u_pkg = types.ModuleType("vllm.utils")
    u_pkg.__path__ = []
    sys.modules["vllm.utils"] = u_pkg
    tu_mod = types.ModuleType("vllm.utils.torch_utils")
    tu_mod.direct_register_custom_op = lambda *a, **kw: None
    tu_mod.eager_bypass_custom_op = lambda *a, **kw: None
    sys.modules["vllm.utils.torch_utils"] = tu_mod

    def _load(name, rel):
        spec = importlib.util.spec_from_file_location(name, os.path.join(_REPO, rel))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load(
        "vllm.models.muse_glimmer.amd.kernarg_preload",
        "vllm/models/muse_glimmer/amd/kernarg_preload.py",
    )
    v4 = _load(
        "vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl",
        "vllm/models/muse_glimmer/amd/nvfp4_m16_v4_flydsl.py",
    )
    v3 = _load(
        "vllm.models.muse_glimmer.amd.nvfp4_v3_flydsl",
        "vllm/models/muse_glimmer/amd/nvfp4_v3_flydsl.py",
    )
    gu = _load(
        "vllm.models.muse_glimmer.amd.mxfp4_m16_fused_gu_v2_flydsl",
        "vllm/models/muse_glimmer/amd/mxfp4_m16_fused_gu_v2_flydsl.py",
    )
    return envs, v4, v3, gu, saved, mods


def _restore(saved, mods):
    for k in mods:
        if k in saved:
            sys.modules[k] = saved[k]
        else:
            sys.modules.pop(k, None)


def test_envs_default_off_and_alphabetical():
    src = _read_text("vllm/envs.py")
    tree = ast.parse(src)

    # Verify both new flags exist in TYPE_CHECKING and environment_variables
    # and default to False.
    tc_keys = []
    dict_keys = []
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(
                    stmt.target, ast.Name
                ):
                    tc_keys.append(stmt.target.id)
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "environment_variables"
            and isinstance(node.value, ast.Dict)
        ):
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    dict_keys.append(k.value)

    new_flags = (
        "VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ",
        "VLLM_ROCM_GLIMMER_MI355X_NVFP4_V3_FUSED_SK_REDUCE",
    )
    for flag in new_flags:
        assert flag in tc_keys, f"{flag} missing from TYPE_CHECKING"
        assert flag in dict_keys, f"{flag} missing from environment_variables"
        # Check local alphabetical order around the new flag
        i_tc = tc_keys.index(flag)
        if i_tc > 0:
            assert tc_keys[i_tc - 1] < flag
        if i_tc + 1 < len(tc_keys):
            assert flag < tc_keys[i_tc + 1]
        i_d = dict_keys.index(flag)
        if i_d > 0:
            assert dict_keys[i_d - 1] < flag
        if i_d + 1 < len(dict_keys):
            assert flag < dict_keys[i_d + 1]
        assert re.search(rf"{flag}:\s*bool\s*=\s*False", src)
        assert re.search(rf'os\.getenv\("{flag}",\s*"0"\)', src)


def test_pointer_only_flydsl_abi():
    for rel in (
        "vllm/models/muse_glimmer/amd/nvfp4_m16_v4_flydsl.py",
        "vllm/models/muse_glimmer/amd/nvfp4_v3_flydsl.py",
        "vllm/models/muse_glimmer/amd/mxfp4_m16_fused_gu_v2_flydsl.py",
    ):
        src = _read_text(rel)
        assert "mark_shape_dynamic" not in src, f"Forbidden dynamic tensor ABI in {rel}"


def test_mxfp4_fused_gu_m_gt_32_guard_and_overlay():
    envs, _v4, _v3, gu, saved, mods = _load_isolated()
    try:
        # Default spec: only M=1 matches
        assert gu.pick_fused_gu_m16_v2_config(1, 19968, 6656) is not None
        assert gu.pick_fused_gu_m16_v2_config(32, 19968, 6656) is None
        for m_hi in (33, 48, 64, 128, 224, 2048):
            assert gu.pick_fused_gu_m16_v2_config(m_hi, 19968, 6656) is None

        # Explicit 32=nh32_w1x2_la_c2 MUST NEVER leak to M > 32!
        envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC = (
            "+32=nh32_w1x2_la_c2"
        )
        c32 = gu.pick_fused_gu_m16_v2_config(32, 19968, 6656)
        assert c32 is not None and c32.short_spec == "nh32_w1x2_la_c2"
        assert gu.pick_fused_gu_m16_v2_config(1, 19968, 6656) is not None
        assert gu.pick_fused_gu_m16_v2_config(16, 19968, 6656) is None
        for m_hi in (33, 48, 64, 128, 224, 2048):
            assert gu.pick_fused_gu_m16_v2_config(m_hi, 19968, 6656) is None

        envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16_SPEC = (
            "1=nh32_w1x2_la_c2;32=nh32_w1x2_la_c2"
        )
        assert gu.pick_fused_gu_m16_v2_config(32, 19968, 6656) is not None
        for m_hi in (33, 48, 64, 128, 224, 2048):
            assert gu.pick_fused_gu_m16_v2_config(m_hi, 19968, 6656) is None
    finally:
        _restore(saved, mods)


def test_nvfp4_v4_gated_and_lmhead_overlay_routing():
    envs, v4, _v3, _gu, saved, mods = _load_isolated()
    try:
        # Default v4 pinned spec untouched
        assert v4.pick_nvfp4_m16_v4_config(28, 202048, 6656) is None
        c32_def = v4.pick_nvfp4_m16_v4_config(32, 202048, 6656)
        assert c32_def is not None and c32_def.tag == "32x64_1x4x1_la3_c2"

        # + overlay cleanly adds @28 and upgrades @32 without enabling unpinned QKV
        envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC = (
            "+202048x6656@28=32x128_1x4x1_la2_c2;"
            "202048x6656@32=32x128_1x4x1_la2_c2"
        )
        c28 = v4.pick_nvfp4_m16_v4_config(28, 202048, 6656)
        c32 = v4.pick_nvfp4_m16_v4_config(32, 202048, 6656)
        assert c28 is not None and c28.tag == "32x128_1x4x1_la2_c2"
        assert c32 is not None and c32.tag == "32x128_1x4x1_la2_c2"
        assert v4.pick_nvfp4_m16_v4_config(32, 8704, 6656) is None
        assert 28 in v4.V4_WARMUP_ROWS

        # Gated o_proj covers both M=16 (c1) and M=32 (c4)
        envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC = ""
        g16 = v4.pick_nvfp4_m16_v4_gated_config(16, 6656, 4096)
        g32 = v4.pick_nvfp4_m16_v4_gated_config(32, 6656, 4096)
        assert g16 is not None and g16.tag == "16x32_1x2x4_la1_c2"
        assert g32 is not None and g32.tag == "32x32_1x2x4_la1_c2"
        assert v4.pick_nvfp4_m16_v4_gated_config(33, 6656, 4096) is None

        # Explicit =off disables gated o_proj
        envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC = "6656x4096@16=off"
        assert v4.pick_nvfp4_m16_v4_gated_config(16, 6656, 4096) is None
        assert v4.pick_nvfp4_m16_v4_gated_config(32, 6656, 4096) is not None
    finally:
        _restore(saved, mods)


def test_nvfp4_v3_fused_sk_reduce_qkv_only_guard():
    envs, _v4, v3, _gu, saved, mods = _load_isolated()
    try:
        # Target QKV (8704x6656) at 1 <= M <= 32 is strictly allowed.
        for m in (1, 16, 24, 28, 32):
            assert v3._fused_sk_reduce_allowed(m, 8704, 6656)
        # M > 32 and non-QKV shapes (draft_qkv/fc, o_proj, lm_head) must stay OFF.
        for m, n, k in (
            (0, 8704, 6656),
            (33, 8704, 6656),
            (48, 8704, 6656),
            (64, 8704, 6656),
            (32, 6144, 6656),
            (32, 6656, 33280),
            (32, 6656, 4096),
            (32, 6656, 19968),
            (32, 202048, 6656),
        ):
            assert not v3._fused_sk_reduce_allowed(m, n, k), (
                f"Expected fused SK guard False for ({m}, {n}, {k})"
            )
    finally:
        _restore(saved, mods)
