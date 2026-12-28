# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for `VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2` routing & hygiene."""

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
    try:
        from vllm import envs
        from vllm.models.muse_glimmer.amd import (
            int4_r9700_bw_midm_flydsl as bw,
        )
        from vllm.models.muse_glimmer.amd import (
            int4_r9700_splitwave_gu_v2_flydsl as swg2,
        )

        swg2.reset_cache()
        return envs, bw, swg2
    except Exception:
        pass
    name = "_r9700_bw_midm_v1_unit"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, str(_HERE / "test_r9700_bw_midm_v1_unit.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    envs, bw = sys.modules[name]._load_bw_and_envs()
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
    from vllm.models.muse_glimmer.amd import int4_r9700_splitwave_gu_v2_flydsl as swg2

    swg2.reset_cache()
    return envs, bw, swg2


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


ON = "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2"
SPEC = "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC"
V1_ON = "VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU"


class TestR9700SplitWaveGuV2Unit(unittest.TestCase):
    def test_envs_default_off(self) -> None:
        envs, _, _ = _load()
        with _Env():
            os.environ.pop(ON, None)
            os.environ.pop(SPEC, None)
            self.assertIs(envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2, False)
            self.assertEqual(envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2_SPEC, "auto")

    def test_off_preserves_incumbent_and_v1(self) -> None:
        _, bw, _ = _load()
        with _Env(**{ON: "0", V1_ON: "0"}):
            for m in (17, 32, 48, 64):
                cfg = bw.pick_r9700_bw_midm_swiglu(m, 39936, 6656)
                self.assertIn(cfg.family, ("ldsx_sw", "reg_sw"))
        with _Env(**{ON: "0", V1_ON: "1"}):
            cfg = bw.pick_r9700_bw_midm_swiglu(64, 39936, 6656)
            self.assertEqual(cfg.family, "swg")

    def test_on_overrides_v1_and_routes_auto(self) -> None:
        _, bw, swg2 = _load()
        with _Env(**{ON: "1", SPEC: "auto", V1_ON: "1"}):
            for m in (17, 32, 33, 48, 49, 64):
                cfg = bw.pick_r9700_bw_midm_swiglu(m, 39936, 6656)
                self.assertIn(cfg.family, ("swg2", "pwg2"))
                if cfg.family == "swg2":
                    self.assertGreaterEqual(cfg.bm, m)
                self.assertIs(cfg, swg2.SPLITWAVE_GU_V2_CONFIGS[cfg.name])
                tp2 = swg2.pick_r9700_splitwave_gu_v2(m, 19968, 6656)
                self.assertIsNone(tp2)
            self.assertIsNone(swg2.pick_r9700_splitwave_gu_v2(16, 39936, 6656))
            self.assertIsNone(swg2.pick_r9700_splitwave_gu_v2(65, 39936, 6656))

    def test_spec_exact_bucket_off_and_invalid(self) -> None:
        _, bw, swg2 = _load()
        spec = (
            "tp1_gu:64=pwg2_32x128_f2m1n8_d2_gn4_h0,gu:m48=off,"
            "tp2_gu:m64=swg2_64x64_f4m1n4_d1_h0"
        )
        with _Env(**{ON: "1", SPEC: spec, V1_ON: "0"}):
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(64, 39936, 6656),
                swg2.SPLITWAVE_GU_V2_CONFIGS["pwg2_32x128_f2m1n8_d2_gn4_h0"],
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(48, 39936, 6656).family, "ldsx_sw"
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(64, 19968, 6656),
                swg2.SPLITWAVE_GU_V2_CONFIGS["swg2_64x64_f4m1n4_d1_h0"],
            )
        for bad in ("gu:m48=swg2_32x64_f2m1n4_d2_h0", "gu:64=nope"):
            with _Env(**{ON: "1", SPEC: bad}), self.assertRaises(ValueError):
                swg2.pick_r9700_splitwave_gu_v2(48 if "m48" in bad else 64, 39936, 6656)

    def test_catalog_lds_strictly_le_32kib(self) -> None:
        _, _, swg2 = _load()
        per_bm: dict[int, set] = {}
        for name, cfg in swg2.SPLITWAVE_GU_V2_CONFIGS.items():
            self.assertEqual(name, cfg.name)
            self.assertLessEqual(cfg.waves, 16)
            self.assertEqual((cfg.mf * cfg.mh * 8) % cfg.waves, 0)
            # Double-buffered A-LDS without sx: strictly <= 32,768 B (4 WGs/WGP!).
            x_dw = 2 * cfg.mf * cfg.mh * 1024
            self.assertLessEqual(x_dw * 4, 32768)
            per_bm.setdefault(cfg.bm, set()).add(cfg.name)
        self.assertEqual(sorted(per_bm), [32, 48, 64])
        self.assertIn("swg2_64x64_f4m1n4_d2_h0", swg2.SPLITWAVE_GU_V2_CONFIGS)
        self.assertIn("swg2_64x64_f4m1n4_d1_h0", swg2.SPLITWAVE_GU_V2_CONFIGS)
        self.assertIn("swg2_48x64_f3m1n4_d2_h0", swg2.SPLITWAVE_GU_V2_CONFIGS)
        self.assertIn("pwg2_32x128_f2m1n8_d2_gn4_h0", swg2.SPLITWAVE_GU_V2_CONFIGS)
        self.assertIn("pwg2_64x64_f2m2n4_d2_gn1_h0", swg2.SPLITWAVE_GU_V2_CONFIGS)
        self.assertIn("pwg2_48x128_f3m1n8_d1_gn1_h0", swg2.SPLITWAVE_GU_V2_CONFIGS)
        fams = {c.family for c in swg2.SPLITWAVE_GU_V2_CONFIGS.values()}
        self.assertEqual(fams, {"swg2", "pwg2"})

    def test_source_hygiene(self) -> None:
        _, _, swg2 = _load()
        tree = ast.parse(pathlib.Path(swg2.__file__).read_text())
        idents = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        idents |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for banned in ("mark_shape_dynamic", "inline_asm", "permlanex16"):
            self.assertNotIn(banned, idents)


if __name__ == "__main__":
    unittest.main()
