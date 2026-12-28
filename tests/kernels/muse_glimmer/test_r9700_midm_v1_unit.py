# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for `int4_r9700_midm_flydsl`."""

from __future__ import annotations

import ast
import importlib.util
import logging
import re
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
AMD_DIR = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd"
KERNEL_FILE = AMD_DIR / "int4_r9700_midm_flydsl.py"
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
    envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1 = False
    envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC = "auto"
    envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR = False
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

    spec = importlib.util.spec_from_file_location(
        "vllm.models.muse_glimmer.amd.int4_r9700_midm_flydsl", str(KERNEL_FILE)
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod, envs


def test_envs_default_off_and_alphabetical():
    text = ENVS_FILE.read_text()
    assert re.search(
        r'"VLLM_ROCM_GLIMMER_R9700_MIDM_V1":\s*lambda:\s*\(\s*os\.getenv\(\s*"VLLM_ROCM_GLIMMER_R9700_MIDM_V1",\s*"0"\s*\)',
        text,
    )
    pos_prev = text.index('"VLLM_ROCM_GLIMMER_PROMPT_LOOKUP_MIN_LEN":')
    pos_v1 = text.index('"VLLM_ROCM_GLIMMER_R9700_MIDM_V1":')
    pos_spec = text.index('"VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC":')
    pos_next = text.index('"VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5":')
    assert pos_prev < pos_v1 < pos_spec < pos_next


def test_ast_pure_flydsl_pointer_only_abi():
    source = KERNEL_FILE.read_text()
    tree = ast.parse(source)
    attrs = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
    assert "mark_shape_dynamic" not in attrs
    assert "inline_asm" not in attrs
    assert "permlanex16" not in attrs


def test_routing_bounds_tp1_tp2_and_spec(monkeypatch):
    mod, envs = _load_mod(monkeypatch)
    mod.reset_cache()

    # M <= 16 and M >= 256 must return None (keeps M<=16 & M>=256 prefill untouched!)
    for m in (1, 8, 16, 256, 512, 2048):
        for n, k in ((6656, 19968), (6656, 9984), (8704, 6656), (4352, 6656)):
            assert mod.pick_r9700_midm_w4a8(m, n, k) is None
        for n, k in ((39936, 6656), (19968, 6656)):
            assert mod.pick_r9700_midm_swiglu(m, n, k) is None

    for m in (32, 48, 64, 96, 128, 192):
        for n, k in (
            (6656, 19968), (8704, 6656), (6656, 4096),
            (6656, 9984), (4352, 6656), (6656, 2048),
        ):
            assert mod.pick_r9700_midm_w4a8(m, n, k) is not None
        for n, k in ((39936, 6656), (19968, 6656)):
            assert mod.pick_r9700_midm_swiglu(m, n, k) is not None
        # lm_head untouched
        assert mod.pick_r9700_midm_w4a8(m, 202048, 6656) is None
        assert mod.pick_r9700_midm_w4a8(m, 101024, 6656) is None

    envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1_SPEC = (
        "tp1_down:128=qp_32x128_w8_p1_gn4,tp2_qkv:64=off,tp2_gu:96=alds_sw_48x128_w8_gn4"
    )
    mod.reset_cache()
    assert mod.pick_r9700_midm_w4a8(128, 6656, 19968) == mod.GEMM_CONFIGS["qp_32x128_w8_p1_gn4"]
    assert mod.pick_r9700_midm_w4a8(64, 4352, 6656) is None
    assert mod.pick_r9700_midm_swiglu(96, 19968, 6656) == mod.SWIGLU_CONFIGS["alds_sw_48x128_w8_gn4"]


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
        test_routing_bounds_tp1_tp2_and_spec(mp)
    finally:
        mp.undo()
    print("UNIT_TESTS_3_OF_3_PASS")
