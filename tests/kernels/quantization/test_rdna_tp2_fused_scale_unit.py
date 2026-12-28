# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Design 1 (`VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR`).

Verifies default-OFF safety, env switch declarations, ring geometry invariants,
preset isolation, and FlyDSL guard/interceptor no-op behavior without requiring
a physical GPU or full vLLM runtime dependencies.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVS_PATH = REPO_ROOT / "vllm" / "envs.py"
PRESETS_PATH = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd" / "presets.py"
RDNA_AR_PATH = (
    REPO_ROOT / "vllm" / "distributed" / "device_communicators" / "rdna_ar.py"
)
FUSED_SCALE_PATH = (
    REPO_ROOT
    / "vllm"
    / "models"
    / "muse_glimmer"
    / "amd"
    / "rdna_tp2_fused_scale_flydsl.py"
)
AR_V3_PATH = (
    REPO_ROOT
    / "vllm"
    / "models"
    / "muse_glimmer"
    / "amd"
    / "rdna_tp2_ar_v3_flydsl.py"
)


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_int_constants(path: Path) -> dict[str, int]:
    tree = ast.parse(path.read_text())
    env: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                try:
                    val = eval(
                        compile(ast.Expression(node.value), str(path), "eval"),
                        {"__builtins__": {}},
                        env,
                    )
                except Exception:
                    continue
                if isinstance(val, int):
                    env[t.id] = val
    return env


class TestRdnaTp2FusedScaleUnit(unittest.TestCase):
    def test_env_flag_declared_default_off(self) -> None:
        src = ENVS_PATH.read_text()
        for name in (
            "VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR",
            "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3",
            "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_8W",
            "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_13W",
            "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_26W",
        ):
            self.assertIn(f"{name}: bool = False", src)
            self.assertIn(f'os.getenv("{name}", "0")', src)

    def test_ring_geometry_constants_match_rdna_ar(self) -> None:
        ar_c = _parse_int_constants(RDNA_AR_PATH)
        fs_c = _parse_int_constants(FUSED_SCALE_PATH)
        v3_c = _parse_int_constants(AR_V3_PATH)

        self.assertEqual(ar_c["_SCALE_P2P_MAX_ROWS"], fs_c["SCALE_P2P_MAX_ROWS"])
        self.assertEqual(ar_c["_SCALE_P2P_RING_DEPTH"], fs_c["SCALE_P2P_RING_DEPTH"])
        self.assertEqual(
            ar_c["_SCALE_P2P_ENTRY_BYTES"], fs_c["SCALE_P2P_ENTRY_BYTES"]
        )
        self.assertEqual(ar_c["_SCALE_P2P_RING_BYTES"], fs_c["SCALE_P2P_RING_BYTES"])
        self.assertEqual(fs_c["SCALE_P2P_ENTRY_BYTES"] % 64, 0)
        self.assertGreaterEqual(fs_c["SCALE_P2P_RING_DEPTH"], 4)
        self.assertEqual(
            fs_c["SCALE_P2P_RING_DEPTH"] & (fs_c["SCALE_P2P_RING_DEPTH"] - 1), 0
        )
        self.assertEqual(fs_c["SCALE_P2P_RING_BYTES"], 32 * 1024)

        self.assertEqual(ar_c["_AR_V3_MAX_ROWS"], v3_c["AR_V3_MAX_ROWS"])
        self.assertEqual(ar_c["_AR_V3_RING_DEPTH"], v3_c["AR_V3_RING_DEPTH"])
        self.assertEqual(ar_c["_AR_V3_WIDTH"], v3_c["AR_V3_WIDTH"])
        self.assertEqual(
            ar_c["_AR_V3_FLAG_STRIDE_BYTES"], v3_c["AR_V3_FLAG_STRIDE_BYTES"]
        )
        self.assertEqual(ar_c["_AR_V3_SCRATCH_BYTES"], v3_c["AR_V3_SCRATCH_BYTES"])
        self.assertEqual(ar_c["_AR_V3_FLAGS_BYTES"], v3_c["AR_V3_FLAGS_BYTES"])
        self.assertEqual(v3_c["AR_V3_FLAG_STRIDE_BYTES"] % 64, 0)

    def test_presets_enable_only_tp2_and_keep_subknobs_off(self) -> None:
        presets = _load_by_path("_test_presets_fs", PRESETS_PATH)
        for name, cfg in presets.GLIMMER_PRESETS.items():
            if name in ("r9700_tp2", "xtx_tp2"):
                self.assertEqual(
                    cfg.get("VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR"), "1"
                )
                self.assertEqual(cfg.get("VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3"), "1")
            else:
                self.assertNotIn(
                    "VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR",
                    cfg,
                    f"Preset {name} must leave FUSED_SCALE_AR OFF",
                )
                self.assertNotIn(
                    "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3",
                    cfg,
                    f"Preset {name} must leave AR_V3 OFF",
                )
            for flag in (
                "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_8W",
                "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_13W",
                "VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_26W",
            ):
                self.assertNotIn(
                    flag,
                    cfg,
                    f"Preset {name} must leave {flag} OFF by default",
                )

    def test_zero_s_load_b256_or_inline_asm_in_kernel_source(self) -> None:
        import io
        import tokenize

        for path in (FUSED_SCALE_PATH, AR_V3_PATH):
            src = path.read_text()
            code_tokens = [
                tok.string
                for tok in tokenize.generate_tokens(io.StringIO(src).readline)
                if tok.type not in (tokenize.COMMENT, tokenize.STRING)
            ]
            code_only = " ".join(code_tokens)
            self.assertNotIn("inline_asm", code_only)
            self.assertNotIn("s_load_b256", code_only)
            self.assertIn("functools.partial(_run_compiled, launch)", src)

    def test_interceptors_noop_when_flag_off_or_oversize(self) -> None:
        # Lightweight test using stubs if full vllm/flydsl are unavailable.
        try:
            import torch
        except ImportError:
            self.skipTest("torch not available")

        envs_stub = types.SimpleNamespace(
            VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR=False
        )
        fly_mod = types.ModuleType("flydsl")
        flyc_mod = types.ModuleType("flydsl.compiler")
        flyc_mod.kernel = lambda *a, **kw: (lambda f: f)
        flyc_mod.jit = lambda f: f
        fly_mod.compiler = flyc_mod
        fx_mod = types.ModuleType("flydsl.expr")
        fx_mod.const_expr = lambda x: x
        fx_mod.range_constexpr = range
        fly_mod.expr = fx_mod
        mlir_mod = types.ModuleType("flydsl._mlir")
        mlir_mod.ir = types.SimpleNamespace()
        dialects_mod = types.ModuleType("flydsl._mlir.dialects")
        dialects_mod.gpu = types.SimpleNamespace()
        dialects_mod.llvm = types.SimpleNamespace()
        dialects_mod.scf = types.SimpleNamespace()
        mlir_mod.dialects = dialects_mod
        fly_mod._mlir = mlir_mod

        with patch.dict(
            sys.modules,
            {
                "vllm": types.SimpleNamespace(envs=envs_stub),
                "vllm.envs": envs_stub,
                "vllm.platforms": types.SimpleNamespace(
                    current_platform=types.SimpleNamespace(is_rocm=lambda: False)
                ),
                "vllm.models.muse_glimmer.amd.fuse_mlp": types.SimpleNamespace(
                    GlimmerInt8Input=tuple
                ),
                "vllm.v1.attention.ops.flydsl_kernels": types.SimpleNamespace(
                    _run_compiled=lambda *a, **kw: None
                ),
                "flydsl": fly_mod,
                "flydsl.compiler": flyc_mod,
                "flydsl.expr": fx_mod,
                "flydsl._mlir": mlir_mod,
                "flydsl._mlir.dialects": dialects_mod,
            },
        ):
            fs = _load_by_path("_test_fs_mod", FUSED_SCALE_PATH)
            x = torch.zeros((16, 2048), dtype=torch.bfloat16)
            g = torch.zeros((16, 2048), dtype=torch.bfloat16)
            h = torch.zeros((16, 9984), dtype=torch.bfloat16)
            tp = torch.zeros((16, 96), dtype=torch.float32)

            self.assertIsNone(fs.try_rdna_tp2_p2p_gate_quant(x, g))
            self.assertIsNone(fs.try_rdna_tp2_p2p_reduce_peak_quant(h, tp))

            envs_stub.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR = True
            x_big = torch.zeros((129, 2048), dtype=torch.bfloat16)
            g_big = torch.zeros((129, 2048), dtype=torch.bfloat16)
            h_big = torch.zeros((129, 9984), dtype=torch.bfloat16)
            tp_big = torch.zeros((129, 96), dtype=torch.float32)
            self.assertIsNone(fs.try_rdna_tp2_p2p_gate_quant(x_big, g_big))
            self.assertIsNone(fs.try_rdna_tp2_p2p_reduce_peak_quant(h_big, tp_big))

    def test_ar_v3_row_cap_and_default_routing(self) -> None:
        # Verify M<=32 row cap in rdna_ar.py and fuse_mlp_serving.py so M>=64
        # cleanly falls back to incumbent 2:1 ARC-compressed large-ring P2P.
        ar_src = RDNA_AR_PATH.read_text()
        self.assertIn("return self.ar_v3_enabled and 1 <= rows <= 32", ar_src)
        fms_path = (
            REPO_ROOT
            / "vllm"
            / "models"
            / "muse_glimmer"
            / "amd"
            / "fuse_mlp_serving.py"
        )
        fms_src = fms_path.read_text()
        self.assertIn(
            "v3_on = envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3 and 1 <= rows <= 32",
            fms_src,
        )
        # Verify AR v3 default routing: M<=16 -> 13w, 17<=M<=32 -> 26w, _8W -> 8w.
        v3_src = AR_V3_PATH.read_text()
        self.assertIn("elif envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_8W:", v3_src)
        self.assertIn("elif width == AR_V3_WIDTH and m <= 16:", v3_src)
        self.assertIn("elif width == AR_V3_WIDTH and m <= 32:", v3_src)


if __name__ == "__main__":
    unittest.main()
