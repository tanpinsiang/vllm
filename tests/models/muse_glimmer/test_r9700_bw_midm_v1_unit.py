# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for `VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1` routing & hygiene."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

import regex as re

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _load_bw_and_envs():
    # Works both in full vLLM pytest and minimal CPU venv without `packaging`.
    if "packaging" not in sys.modules:
        try:
            import packaging  # noqa: F401
        except ImportError:
            pv = types.ModuleType("packaging.version")
            pv.Version = lambda s: tuple(int(x) for x in re.findall(r"\d+", str(s)))
            pk = types.ModuleType("packaging")
            pk.version = pv
            sys.modules["packaging"] = pk
            sys.modules["packaging.version"] = pv
    if "vllm" not in sys.modules:
        v = types.ModuleType("vllm")
        v.__path__ = [str(_REPO_ROOT / "vllm")]
        sys.modules["vllm"] = v
    if "vllm.envs" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "vllm.envs", str(_REPO_ROOT / "vllm" / "envs.py")
        )
        envs_mod = importlib.util.module_from_spec(spec)
        sys.modules["vllm.envs"] = envs_mod
        spec.loader.exec_module(envs_mod)
        sys.modules["vllm"].envs = envs_mod
    if "vllm.logger" not in sys.modules:
        lg = types.ModuleType("vllm.logger")
        lg.init_logger = lambda n: types.SimpleNamespace(
            info=lambda *a, **k: None, info_once=lambda *a, **k: None
        )
        sys.modules["vllm.logger"] = lg
    if "vllm.models.muse_glimmer.amd.int4_r9700_bw_midm_flydsl" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "vllm.models.muse_glimmer.amd.int4_r9700_bw_midm_flydsl",
            str(
                _REPO_ROOT
                / "vllm"
                / "models"
                / "muse_glimmer"
                / "amd"
                / "int4_r9700_bw_midm_flydsl.py"
            ),
        )
        bw_mod = importlib.util.module_from_spec(spec)
        sys.modules["vllm.models.muse_glimmer.amd.int4_r9700_bw_midm_flydsl"] = bw_mod
        spec.loader.exec_module(bw_mod)
    return (
        sys.modules["vllm.envs"],
        sys.modules["vllm.models.muse_glimmer.amd.int4_r9700_bw_midm_flydsl"],
    )


class TestR9700BwMidmV1Unit(unittest.TestCase):
    def test_tp1_preset_pins_small_cells_and_disables_larger_bw_buckets(self) -> None:
        _, bw = _load_bw_and_envs()
        from vllm.models.muse_glimmer.amd import int4_r9700_splitwave_gu_flydsl as sw
        from vllm.models.muse_glimmer.amd import (
            int4_r9700_splitwave_gu_v2_flydsl as sw2,
        )
        from vllm.models.muse_glimmer.amd.presets import resolve_preset

        pins = (
            (6656, 19968, "ldsx_32x32_m2n2_d3_h1"),
            (8704, 6656, "ldsx_32x64_m2n4_d2_h0"),
            (6656, 4096, "ldsx_32x32_m2n2_d2_h1"),
            (202048, 6656, "ldsx_32x128_m2n8_d2_h0"),
        )
        with patch.dict(os.environ, resolve_preset("r9700_tp1")):
            for n, k, pin32 in pins:
                with self.subTest(n=n, k=k):
                    for m in (33, 44, 48, 49, 64):
                        self.assertIsNone(bw.pick_r9700_bw_midm_w4a8(m, n, k))
                    self.assertEqual(
                        bw.pick_r9700_bw_midm_w4a8(32, n, k), bw.GEMM_CONFIGS[pin32]
                    )
            self.assertEqual(
                bw.pick_r9700_bw_midm_w4a8(28, 202048, 6656),
                bw.GEMM_CONFIGS["ldsx_32x128_m2n8_d2_h0"],
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(32, 39936, 6656),
                bw.SWIGLU_CONFIGS["ldsx_sw_32x32_m2n2_h0"],
            )
            self.assertIsNone(bw.pick_r9700_bw_midm_swiglu(48, 39936, 6656))
            for m in (33, 48, 49, 64):
                self.assertIsNone(bw.pick_r9700_bw_midm_w4a16_swiglu(m, 39936, 6656))
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(64, 39936, 6656),
                sw2.SPLITWAVE_GU_V2_CONFIGS["pwg2_64x128_f2m2n8_d1_gn1_h0"],
            )
            with patch.dict(
                os.environ, {"VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2": "0"}
            ):
                self.assertEqual(
                    bw.pick_r9700_bw_midm_swiglu(64, 39936, 6656),
                    sw.SPLITWAVE_GU_CONFIGS["swg_64x64_f4m1n4_d1_h0"],
                )

    def test_envs_default_off_and_alphabetical(self) -> None:
        envs, _ = _load_bw_and_envs()
        self.assertIs(envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1, False)
        self.assertEqual(envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC, "auto")
        txt = (_REPO_ROOT / "vllm" / "envs.py").read_text()
        ann = re.findall(r"^\s+(VLLM_ROCM_GLIMMER_R9700_\w+):", txt, re.M)
        self.assertEqual(ann, sorted(ann))
        dct = re.findall(r'^\s+"(VLLM_ROCM_GLIMMER_R9700_\w+)":', txt, re.M)
        self.assertEqual(dct, sorted(dct))

    def test_source_hygiene_pointer_only_and_pure_flydsl(self) -> None:
        import ast

        _, bw = _load_bw_and_envs()
        tree = ast.parse(pathlib.Path(bw.__file__).read_text())
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for banned in ("mark_shape_dynamic", "inline_asm", "permlanex16"):
            self.assertNotIn(banned, attrs)
            self.assertNotIn(banned, names)

    def test_auto_routing_all_five_ops_grid_m_one(self) -> None:
        _, bw = _load_bw_and_envs()
        bw.reset_cache()
        for m in (17, 28, 32, 44, 48, 64):
            for n, k in (
                (6656, 19968),
                (8704, 6656),
                (6656, 4096),
                (202048, 6656),
                (6656, 9984),
                (4352, 6656),
                (6656, 2048),
                (101024, 6656),
            ):
                cfg = bw.pick_r9700_bw_midm_w4a8(m, n, k)
                self.assertIsNotNone(cfg, f"missing linear cfg for {(m, n, k)}")
                self.assertGreaterEqual(cfg.bm, m)
            for n, k in ((39936, 6656), (19968, 6656)):
                self.assertIsNone(bw.pick_r9700_bw_midm_w4a8(m, n, k))
                sw = bw.pick_r9700_bw_midm_swiglu(m, n, k)
                self.assertIsNotNone(sw, f"missing swiglu cfg for {(m, n, k)}")
                self.assertGreaterEqual(sw.bm, m)
                w16 = bw.pick_r9700_bw_midm_w4a16_swiglu(m, n, k)
                self.assertIsNotNone(w16, f"missing w4a16 draft_gu cfg for {(m, n, k)}")
                self.assertGreaterEqual(w16.bm, m)

        # TP2 specific auto defaults: wk=2 qkv, wk=3 down at M=32
        self.assertEqual(
            bw.pick_r9700_bw_midm_w4a8(32, 4352, 6656),
            bw.GEMM_CONFIGS["reg_32x32_m2n1_wt2_wk2_h1"],
        )
        self.assertEqual(
            bw.pick_r9700_bw_midm_w4a8(32, 6656, 9984),
            bw.GEMM_CONFIGS["reg_32x32_m2n1_wt2_wk3_h1"],
        )

        self.assertIsNone(bw.pick_r9700_bw_midm_w4a8(16, 6656, 19968))
        self.assertIsNone(bw.pick_r9700_bw_midm_w4a8(65, 6656, 19968))
        self.assertIsNone(bw.pick_r9700_bw_midm_swiglu(16, 39936, 6656))
        self.assertIsNone(bw.pick_r9700_bw_midm_swiglu(65, 39936, 6656))
        self.assertIsNone(bw.pick_r9700_bw_midm_w4a16_swiglu(16, 39936, 6656))
        self.assertIsNone(bw.pick_r9700_bw_midm_w4a16_swiglu(65, 39936, 6656))

    def test_spec_overrides_exact_bucket_and_off(self) -> None:
        _, bw = _load_bw_and_envs()
        orig = os.environ.get("VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC")
        try:
            os.environ["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC"] = (
                "tp1_gu:48=reg_sw_48x64_m3n4_h1,"
                "tp1_down:48=off,"
                "tp1_lmhead:m32=reg_32x64_m2n2_wt2_h0,"
                "tp1_o:32=ldsx_32x32_m2n2_wk2_d2_h1,"
                "tp1_draft_gu:48=w4a16_ldsx_sw_48x64_m3n4_h1,"
                "tp2_draft_gu:32=off"
            )
            bw.reset_cache()
            self.assertEqual(
                bw.pick_r9700_bw_midm_swiglu(48, 39936, 6656),
                bw.SWIGLU_CONFIGS["reg_sw_48x64_m3n4_h1"],
            )
            self.assertIsNone(bw.pick_r9700_bw_midm_w4a8(48, 6656, 19968))
            self.assertEqual(
                bw.pick_r9700_bw_midm_w4a8(28, 202048, 6656),
                bw.GEMM_CONFIGS["reg_32x64_m2n2_wt2_h0"],
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_w4a8(32, 202048, 6656),
                bw.GEMM_CONFIGS["reg_32x64_m2n2_wt2_h0"],
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_w4a8(32, 6656, 4096),
                bw.GEMM_CONFIGS["ldsx_32x32_m2n2_wk2_d2_h1"],
            )
            self.assertEqual(
                bw.pick_r9700_bw_midm_w4a16_swiglu(48, 39936, 6656),
                bw.W4A16_SWIGLU_CONFIGS["w4a16_ldsx_sw_48x64_m3n4_h1"],
            )
            self.assertIsNone(bw.pick_r9700_bw_midm_w4a16_swiglu(32, 19968, 6656))

            os.environ["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC"] = (
                "tp1_o:32=bogus_tile"
            )
            bw.reset_cache()
            with self.assertRaisesRegex(ValueError, "Unknown"):
                bw.pick_r9700_bw_midm_w4a8(32, 6656, 4096)
        finally:
            if orig is None:
                os.environ.pop("VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC", None)
            else:
                os.environ["VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC"] = orig
            bw.reset_cache()


if __name__ == "__main__":
    unittest.main()
