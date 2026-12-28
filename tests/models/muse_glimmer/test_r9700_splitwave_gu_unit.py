# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for `VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU` routing and hygiene."""

from __future__ import annotations

import ast
import importlib.util
import os
import pathlib
import sys
import types
import unittest

_HERE = pathlib.Path(__file__).resolve().parent


def _load():
    name = "_r9700_bw_midm_v1_unit"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, str(_HERE / "test_r9700_bw_midm_v1_unit.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    envs, bw = sys.modules[name]._load_bw_and_envs()
    # Namespace stubs so relative imports skip the heavy package __init__ files.
    amd = pathlib.Path(bw.__file__).parent
    for pkg, path in (
        ("vllm.models", amd.parents[1]),
        ("vllm.models.muse_glimmer", amd.parent),
        ("vllm.models.muse_glimmer.amd", amd),
    ):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(path)]
            sys.modules[pkg] = mod
    from vllm.models.muse_glimmer.amd import int4_r9700_splitwave_gu_flydsl as swg

    return envs, bw, swg


class _Env:
    def __init__(self, **kv: str) -> None:
        self.kv = kv

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        os.environ.update(self.kv)

    def __exit__(self, *exc) -> None:
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


ON = "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU"
SPEC = "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC"


class TestR9700SplitWaveGuUnit(unittest.TestCase):
    def test_envs_default_off(self) -> None:
        envs, _, _ = _load()
        with _Env():
            os.environ.pop(ON, None)
            os.environ.pop(SPEC, None)
            self.assertIs(envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU, False)
            self.assertEqual(envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_SPEC, "auto")

    def test_off_keeps_bw_incumbent(self) -> None:
        _, bw, _ = _load()
        with _Env(**{ON: "0"}):
            for m in (17, 32, 48, 64):
                cfg = bw.pick_r9700_bw_midm_swiglu(m, 39936, 6656)
                self.assertIn(cfg.family, ("ldsx_sw", "reg_sw"))

    def test_on_routes_tp1_auto_and_keeps_tp2(self) -> None:
        _, bw, swg = _load()
        with _Env(**{ON: "1", SPEC: "auto"}):
            for m in (17, 32, 33, 48, 49, 64):
                cfg = bw.pick_r9700_bw_midm_swiglu(m, 39936, 6656)
                self.assertEqual(cfg.family, "swg")
                self.assertGreaterEqual(cfg.bm, m)
                self.assertIs(cfg, swg.SPLITWAVE_GU_CONFIGS[cfg.name])
                tp2 = bw.pick_r9700_bw_midm_swiglu(m, 19968, 6656)
                self.assertNotEqual(tp2.family, "swg")
            self.assertIsNone(bw.pick_r9700_bw_midm_swiglu(16, 39936, 6656))
            self.assertIsNone(bw.pick_r9700_bw_midm_swiglu(65, 39936, 6656))

    def test_spec_exact_bucket_off_and_invalid(self) -> None:
        _, bw, swg = _load()
        spec = (
            "tp1_gu:32=swg_32x128_f2m1n8_d1_h1,gu:m64=off,"
            "tp2_gu:m48=swg_48x32_f3m1n2_d2_h0"
        )
        with _Env(**{ON: "1", SPEC: spec}):
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(32, 39936, 6656),
                swg.SPLITWAVE_GU_CONFIGS["swg_32x128_f2m1n8_d1_h1"],
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(64, 39936, 6656).family, "ldsx_sw"
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(44, 19968, 6656),
                swg.SPLITWAVE_GU_CONFIGS["swg_48x32_f3m1n2_d2_h0"],
            )
        for bad in ("gu:m48=swg_32x64_f2m1n4_d2_h0", "gu:32=nope"):
            with _Env(**{ON: "1", SPEC: bad}), self.assertRaises(ValueError):
                bw.pick_r9700_bw_midm_swiglu(48 if "m48" in bad else 32, 39936, 6656)

    def test_catalog_shapes(self) -> None:
        _, _, swg = _load()
        per_bm: dict[int, set] = {}
        for name, cfg in swg.SPLITWAVE_GU_CONFIGS.items():
            self.assertEqual(name, cfg.name)
            self.assertLessEqual(cfg.waves, 16)
            self.assertEqual((cfg.mf * cfg.mh * 8) % cfg.waves, 0)
            lds = 4 * max(
                2 * (cfg.mf * cfg.mh * 1024 + cfg.bm),
                cfg.mf * cfg.mh * cfg.wn * 256 + cfg.bm * cfg.wn,
            )
            self.assertLessEqual(lds, 65536)
            per_bm.setdefault(cfg.bm, set()).add((cfg.mf, cfg.mh, cfg.wn, cfg.depth))
        self.assertEqual(sorted(per_bm), [32, 48, 64])
        self.assertTrue(all(2 <= len(v) <= 4 for v in per_bm.values()))

    def test_source_hygiene(self) -> None:
        _, _, swg = _load()
        tree = ast.parse(pathlib.Path(swg.__file__).read_text())
        idents = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        idents |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for banned in ("mark_shape_dynamic", "inline_asm", "permlanex16"):
            self.assertNotIn(banned, idents)


if __name__ == "__main__":
    unittest.main()
