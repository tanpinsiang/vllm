# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for MI355X NVFP4 cached-BF16 tuned hipBLASLt dispatch."""

from __future__ import annotations

import os
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

from vllm import envs
from vllm.models.muse_glimmer.amd import nvfp4, nvfp4_bf16_tuned


class TestNvfp4Bf16Tuned(unittest.TestCase):
    def setUp(self) -> None:
        nvfp4_bf16_tuned.load_nvfp4_bf16_plans.cache_clear()
        nvfp4_bf16_tuned._VALIDATED_PLANS.clear()

    def test_env_defaults_strictly_off(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM", None)
            os.environ.pop("VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_CSV", None)
            os.environ.pop("VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_MODE", None)
            self.assertFalse(envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM)
            self.assertIsNone(envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_CSV)
            self.assertEqual(envs.VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_MODE, "cold")

    def test_bundled_csv_cold_and_warm_plans(self) -> None:
        csv_path = nvfp4_bf16_tuned.default_csv_path()
        self.assertTrue(csv_path.is_file())

        cold = nvfp4_bf16_tuned.load_nvfp4_bf16_plans(str(csv_path), "cold")
        cold_total = sum(len(m_map) for m_map in cold.values())
        self.assertEqual(cold_total, 25)
        # Verify exact mi-g1-05 cold winners and rocBLAS fallbacks.
        self.assertEqual(cold[(8704, 6656)][256], 17985)
        self.assertEqual(cold[(8704, 6656)][640], 18560)
        self.assertEqual(cold[(6656, 4096)][256], 21553)
        self.assertEqual(cold[(6656, 4096)][512], 21553)
        self.assertEqual(cold[(6656, 4096)][640], 18379)
        self.assertEqual(cold[(202048, 6656)][512], 18738)
        self.assertEqual(cold[(202048, 6656)][640], 21574)
        # drafter_fc (6656, 33280) never beat rocBLAS -> stays on torch.addmm.
        self.assertNotIn((6656, 33280), cold)
        # lm_head M=224/256 stayed rocBLAS in cold mode.
        self.assertNotIn(224, cold[(202048, 6656)])
        self.assertNotIn(256, cold[(202048, 6656)])

        warm = nvfp4_bf16_tuned.load_nvfp4_bf16_plans(str(csv_path), "warm")
        warm_total = sum(len(m_map) for m_map in warm.values())
        self.assertEqual(warm_total, 26)
        self.assertEqual(warm[(8704, 6656)][256], 17177)
        self.assertNotIn(640, warm[(8704, 6656)])
        self.assertEqual(warm[(202048, 6656)][224], 18046)

    def test_raw_mi_g1_05_csv_schema_supported(self) -> None:
        raw_csv = Path(os.environ.get("GLIMMER_RAW_BF16_TUNED_CSV", ""))
        if not raw_csv.is_file():
            self.skipTest("mi-g1-05 raw CSV not mounted")
        bundled_cold = nvfp4_bf16_tuned.load_nvfp4_bf16_plans(
            str(nvfp4_bf16_tuned.default_csv_path()), "cold"
        )
        raw_cold = nvfp4_bf16_tuned.load_nvfp4_bf16_plans(str(raw_csv), "cold")
        self.assertEqual(raw_cold, bundled_cold)

        bundled_warm = nvfp4_bf16_tuned.load_nvfp4_bf16_plans(
            str(nvfp4_bf16_tuned.default_csv_path()), "warm"
        )
        raw_warm = nvfp4_bf16_tuned.load_nvfp4_bf16_plans(str(raw_csv), "warm")
        self.assertEqual(raw_warm, bundled_warm)

    def test_invalid_mode_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            nvfp4_bf16_tuned.load_nvfp4_bf16_plans(mode="invalid")

    def test_apply_weights_default_off_and_tuned_dispatch(self) -> None:
        kernel = nvfp4._GlimmerNvFp4Kernel.__new__(nvfp4._GlimmerNvFp4Kernel)
        m, n, k = 256, 32, 64
        x = torch.randn((m, k), dtype=torch.bfloat16)
        cached = torch.randn((n, k), dtype=torch.bfloat16)
        alpha = 0.00025
        layer = types.SimpleNamespace(
            is_w4a16_nvfp4=True,
            weight=torch.zeros((n, k // 2), dtype=torch.uint8),
            weight_scale=torch.zeros((n, k // 16), dtype=torch.uint8),
            weight_global_scale=torch.tensor(alpha, dtype=torch.float32),
            _glimmer_bf16_weight=cached,
            _glimmer_bf16_alpha=alpha,
            _glimmer_bf16_zero=torch.zeros((), dtype=torch.bfloat16),
            _glimmer_bf16_tuned_solutions={256: 17985},
        )
        expected = torch.addmm(
            layer._glimmer_bf16_zero, x, cached.T, beta=0, alpha=alpha
        )

        # 1. Default OFF: must call torch.addmm and NEVER invoke hipBLASLt.
        with (
            mock.patch.dict(
                os.environ,
                {
                    "VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M": "65",
                    "VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM": "0",
                    "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3": "0",
                },
            ),
            mock.patch.object(
                nvfp4_bf16_tuned,
                "run_scaled_hipblaslt",
                side_effect=AssertionError("must not call hipBLASLt when OFF"),
            ),
        ):
            out_off = kernel.apply_weights(layer, x)
            self.assertTrue(torch.equal(out_off, expected))

        # 2. Enabled + M=256 hit -> invokes run_scaled_hipblaslt with exact args.
        called: list[tuple[int, int, int, float, int]] = []

        def _fake_run(a_in, w_in, alpha_in, sol_in):
            called.append(
                (a_in.shape[0], w_in.shape[0], a_in.shape[1], alpha_in, sol_in)
            )
            return torch.addmm(
                layer._glimmer_bf16_zero, a_in, w_in.T, beta=0, alpha=alpha_in
            )

        with (
            mock.patch.dict(
                os.environ,
                {
                    "VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M": "65",
                    "VLLM_ROCM_GLIMMER_NVFP4_BF16_TUNED_GEMM": "1",
                    "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3": "0",
                },
            ),
            mock.patch.object(
                nvfp4_bf16_tuned, "run_scaled_hipblaslt", side_effect=_fake_run
            ),
        ):
            out_on = kernel.apply_weights(layer, x)
            self.assertEqual(called, [(256, 32, 64, alpha, 17985)])
            self.assertTrue(torch.equal(out_on, expected))

            # 3. Unplanned M=300 falls back cleanly to torch.addmm.
            called.clear()
            x_miss = torch.randn((300, k), dtype=torch.bfloat16)
            out_miss = kernel.apply_weights(layer, x_miss)
            self.assertEqual(called, [])
            exp_miss = torch.addmm(
                layer._glimmer_bf16_zero, x_miss, cached.T, beta=0, alpha=alpha
            )
            self.assertTrue(torch.equal(out_miss, exp_miss))

    def test_warmup_drops_missing_solution_and_primes_valid(self) -> None:
        prepared: list[tuple[int, int, int]] = []
        primed: list[tuple[int, int, int, float, int]] = []

        class _FakeLib:
            def glimmer_nvfp4_lt_has_solution(self, sol: int) -> int:
                return 1 if sol == 17985 else 0

            def glimmer_nvfp4_lt_prepare_shape(self, m: int, n: int, k: int) -> int:
                prepared.append((m, n, k))
                return 0

        sols = {256: 17985, 384: 999999, 640: 17985}
        w = torch.zeros((32, 64), dtype=torch.bfloat16)
        with (
            mock.patch.object(
                nvfp4_bf16_tuned, "_load_scaled_lt_lib", return_value=_FakeLib()
            ),
            mock.patch.object(
                nvfp4_bf16_tuned,
                "_get_workspace",
                return_value=torch.empty(16, dtype=torch.uint8),
            ),
            mock.patch.object(
                nvfp4_bf16_tuned,
                "run_scaled_hipblaslt",
                side_effect=lambda a, ww, al, sol: primed.append(
                    (a.shape[0], ww.shape[0], a.shape[1], al, sol)
                ),
            ),
        ):
            warmed = nvfp4_bf16_tuned.warmup_nvfp4_bf16_tuned_shapes(
                [(w, 0.001, sols)], max_rows=512
            )
        self.assertEqual(warmed, 1)
        self.assertEqual(prepared, [(256, 32, 64)])
        self.assertEqual(primed, [(256, 32, 64, 0.001, 17985)])
        self.assertNotIn(384, sols)
        self.assertIn(256, sols)
        self.assertIn(640, sols)


if __name__ == "__main__":
    unittest.main()
