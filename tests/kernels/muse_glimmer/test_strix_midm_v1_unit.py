# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for `int4_strix_midm_flydsl` (`STRIX_MIDM_V1`)."""

from __future__ import annotations

import ast
import importlib.util
import logging
import re
import sys
import types
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[3]
AMD_DIR = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd"
KERNEL_FILE = AMD_DIR / "int4_strix_midm_flydsl.py"
ENVS_FILE = REPO_ROOT / "vllm" / "envs.py"


def _load_mod(monkeypatch):
    for mod_name, path in [
        ("vllm", [str(REPO_ROOT / "vllm")]),
        ("vllm.models", [str(REPO_ROOT / "vllm" / "models")]),
        ("vllm.models.muse_glimmer", [str(REPO_ROOT / "vllm" / "models" / "muse_glimmer")]),
        ("vllm.models.muse_glimmer.amd", [str(AMD_DIR)]),
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__path__ = path
            monkeypatch.setitem(sys.modules, mod_name, m)

    envs = types.ModuleType("vllm.envs")
    envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1 = False
    envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC = "auto"
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    sys.modules["vllm"].envs = envs

    lg = types.ModuleType("vllm.logger")

    def _il(name: str):
        log = logging.getLogger(name)
        if not hasattr(log, "info_once"):
            log.info_once = log.info  # type: ignore[attr-defined]
        return log

    lg.init_logger = _il
    monkeypatch.setitem(sys.modules, "vllm.logger", lg)

    if "vllm.models.muse_glimmer.amd.int4_rdna3_kernels" not in sys.modules:
        rk = types.ModuleType("vllm.models.muse_glimmer.amd.int4_rdna3_kernels")
        rk.GROUP = 256
        for sym in ("_at", "_base", "_f32", "_fma", "_gep", "_load", "_raw", "_stream", "_ty", "_vec"):
            setattr(rk, sym, lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "vllm.models.muse_glimmer.amd.int4_rdna3_kernels", rk)

    spec = importlib.util.spec_from_file_location(
        "vllm.models.muse_glimmer.amd.int4_strix_midm_flydsl", str(KERNEL_FILE)
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod, envs


def test_envs_default_off_and_alphabetical():
    text = ENVS_FILE.read_text()
    assert re.search(
        r'"VLLM_ROCM_GLIMMER_STRIX_MIDM_V1":\s*lambda:\s*\(\s*os\.getenv\(\s*"VLLM_ROCM_GLIMMER_STRIX_MIDM_V1",\s*"0"\s*\)',
        text,
    )
    pos_prev = text.index('"VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC":')
    pos_v1 = text.index('"VLLM_ROCM_GLIMMER_STRIX_MIDM_V1":')
    pos_spec = text.index('"VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC":')
    pos_next = text.index('"VLLM_ROCM_GLIMMER_STRIX_PAGE64":')
    assert pos_prev < pos_v1 < pos_spec < pos_next


def test_ast_pure_flydsl_pointer_only_abi():
    source = KERNEL_FILE.read_text()
    tree = ast.parse(source)
    attrs = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
    assert "mark_shape_dynamic" not in attrs
    assert "inline_asm" not in attrs
    assert "permlanex16" not in attrs
    code_only = re.sub(r'""".*?"""', "", source, flags=re.S)
    assert "s_buffer_load_b256" not in code_only


def test_routing_bounds_and_spec(monkeypatch):
    mod, envs = _load_mod(monkeypatch)
    mod.reset_cache()

    # M < 32, M == 32 (already at DRAM wall in auto), and M > 256 must return None in auto
    for m in (1, 16, 32, 257, 512, 2048):
        assert mod.pick_strix_midm_w4a8(m, 6656, 19968) is None
        assert mod.pick_strix_midm_swiglu(m, 39936, 6656) is None

    # M in 48..256 must dispatch all 5 Strix Halo target shapes
    for m in (48, 64, 96, 128, 160, 192, 256):
        assert mod.pick_strix_midm_swiglu(m, 39936, 6656) is not None
        for n, k in ((6656, 19968), (8704, 6656), (6656, 4096), (202048, 6656)):
            assert mod.pick_strix_midm_w4a8(m, n, k) is not None
        # TP2 shapes untouched
        assert mod.pick_strix_midm_swiglu(m, 19968, 6656) is None
        assert mod.pick_strix_midm_w4a8(m, 6656, 9984) is None

    # SPEC overrides (including enabling M=32 or disabling an op)
    envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC = (
        "gu:32=alds_swp_32x32_2x2_tm1,down:48=reg_48x32_3x2_tm1_tn1,qkv=off"
    )
    mod.reset_cache()
    assert mod.pick_strix_midm_swiglu(32, 39936, 6656) == mod.SWIGLU_CONFIGS["alds_swp_32x32_2x2_tm1"]
    assert mod.pick_strix_midm_w4a8(48, 6656, 19968) == mod.GEMM_CONFIGS["reg_48x32_3x2_tm1_tn1"]
    assert mod.pick_strix_midm_w4a8(64, 8704, 6656) is None


if __name__ == "__main__":
    class _MP:
        def __init__(self):
            self._s = []

        def setitem(self, m, k, v):
            self._s.append((m, k, m.get(k, None), k in m))
            m[k] = v

        def undo(self):
            for m, k, old, had in reversed(self._s):
                if had:
                    m[k] = old
                else:
                    m.pop(k, None)

    test_envs_default_off_and_alphabetical()
    test_ast_pure_flydsl_pointer_only_abi()
    mp = _MP()
    try:
        test_routing_bounds_and_spec(mp)
    finally:
        mp.undo()
    print("UNIT_TESTS_3_OF_3_PASS")
