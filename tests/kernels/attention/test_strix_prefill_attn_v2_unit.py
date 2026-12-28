# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-safe unit & regression tests for Strix Halo (gfx1151) prefill attention v2."""

from __future__ import annotations

import ast
import inspect
import os
import unittest
from pathlib import Path

import torch

from vllm import envs

_REPO = Path(__file__).resolve().parents[3]
_KERNEL_FILE = _REPO / "vllm/v1/attention/ops/strix_prefill_attn_v2_flydsl.py"
_BACKEND_FILE = _REPO / "vllm/v1/attention/backends/rocm_rdna_attn.py"
_WARMUP_FILE = _REPO / "vllm/models/muse_glimmer/amd/warmup_rdna_common.py"


class TestStrixPrefillAttnV2Unit(unittest.TestCase):
    def test_env_switches_default_off(self) -> None:
        self.assertIs(envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2, False)
        self.assertIs(envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2, False)
        self.assertEqual(envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2_VARIANT, "auto")

    def test_backend_and_warmup_wiring(self) -> None:
        backend_src = _BACKEND_FILE.read_text(encoding="utf-8")
        self.assertIn("envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2", backend_src)
        self.assertIn("envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2", backend_src)
        self.assertIn("Strix FlyDSL prefill attention v2 (%s) is active.", backend_src)
        self.assertIn("Strix FlyDSL prefill SWA v2 (%s, win=%d) is active.", backend_src)
        self.assertIn("strix_prefill_attn_v2", backend_src)

        warmup_src = _WARMUP_FILE.read_text(encoding="utf-8")
        self.assertIn("_warmup_strix_prefill_attn_v2", warmup_src)
        self.assertIn("VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2", warmup_src)
        self.assertIn("warm_up_strix_prefill_attn_v2", warmup_src)

    def test_no_mark_shape_dynamic_in_kernel_wrapper(self) -> None:
        src = _KERNEL_FILE.read_text(encoding="utf-8")
        tree = ast.parse(src)
        attrs = [
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "mark_shape_dynamic"
        ]
        self.assertEqual(attrs, [])
        self.assertIn("flyc.from_torch_tensor(t)", src)

    def test_module_imports_and_variant_resolution(self) -> None:
        from vllm.v1.attention.ops import strix_prefill_attn_v2_flydsl as mod

        self.assertTrue(callable(mod.strix_prefill_attn_v2))
        self.assertTrue(callable(mod.warm_up_strix_prefill_attn_v2))
        self.assertTrue(callable(mod.is_strix_prefill_attn_v2_supported))
        self.assertEqual(mod.resolve_strix_prefill_variant(2048, "auto"), "br256_db_qs")
        self.assertEqual(mod.resolve_strix_prefill_variant(128, "auto"), "br128_db")
        sig = inspect.signature(mod.strix_prefill_attn_v2)
        self.assertIn("variant", sig.parameters)
        self.assertIn("window", sig.parameters)

    def test_cached_dispatch_handles_over_int32_kv_cache_and_vllm_warmup_tensors(
        self,
    ) -> None:
        """Regression test for stx-50 startup crash (`struct.error` in jit_executor).

        On 128 GiB Strix Halo (`--gpu-memory-utilization 0.7`, `--max-model-len 163840`),
        each global attention layer's BF16 KV cache exceeds 4 GiB (`numel() > 2^31 - 1`).
        Using `mark_shape_dynamic(0)` causes FlyDSL's `_LayoutPlan` to pack `shape[0]`
        as signed 32-bit `int32` (`struct.Struct("<i")`), raising `struct.error` on the
        first real vLLM warmup call after synthetic 1-block warmup compiled the kernel.
        """
        try:
            import flydsl.compiler as flyc
            import flydsl.expr as fx
            from flydsl.compiler.kernel_function import CompilationContext
        except ImportError:
            self.skipTest("flydsl not installed in this environment")

        from vllm.v1.attention.ops import strix_prefill_attn_v2_flydsl as mod

        prev_arch = os.environ.get("FLYDSL_GPU_ARCH")
        prev_co = os.environ.get("FLYDSL_COMPILE_ONLY")
        os.environ["FLYDSL_GPU_ARCH"] = "gfx1151"
        os.environ["FLYDSL_COMPILE_ONLY"] = "1"
        try:
            q_warm = torch.zeros((16, 32, 128), dtype=torch.bfloat16)
            kv_warm = torch.zeros((1, 2, 64, 256), dtype=torch.bfloat16)
            bt_warm = torch.zeros((1, 1), dtype=torch.int32)
            out_warm = torch.empty_like(q_warm)
            sl_warm = torch.tensor([16], dtype=torch.int32)
            stream = fx.Stream(0)

            # Simulate 128 GiB Strix Halo per-layer full-attention KV cache (> 4.5 GiB).
            big_kv = torch.empty((1, 2, 64, 256), dtype=torch.bfloat16).expand(
                75_000, 2, 64, 256
            )
            self.assertGreater(big_kv.numel(), 2**31 - 1)

            # Real vLLM warmup-like tensors: M=2048, non-contiguous bt slice, int64 sl/bt.
            q_real = torch.zeros((2048, 32, 128), dtype=torch.bfloat16)
            out_real = torch.empty_like(q_real)
            bt_nc_i64 = torch.zeros((2, 2560), dtype=torch.int64)[1:2, ::2]
            self.assertFalse(bt_nc_i64.is_contiguous())
            sl_i64 = torch.tensor([2048], dtype=torch.int64)
            bt_1d = bt_nc_i64.to(torch.int32).contiguous().reshape(-1)
            sl_1d = sl_i64.to(torch.int32).contiguous().reshape(-1)

            for win in (0, 2048):
                for vname in ("br256_db_qs", "br128_db"):
                    launch, wpe = mod._build_strix_prefill_v2(
                        vname, 2, 64, win, False, ""
                    )
                    warm_tensors = (
                        q_warm,
                        kv_warm,
                        bt_warm.reshape(-1),
                        out_warm,
                        sl_warm,
                    )
                    wrapped = [flyc.from_torch_tensor(t) for t in warm_tensors]
                    self.assertTrue(all(not w.dynamic_layout for w in wrapped))
                    rargs = (16, 1.0, 2, stream)
                    if wpe is not None:
                        with CompilationContext.compile_hints({"waves_per_eu": wpe}):
                            compiled = flyc.compile(launch, *wrapped, *rargs)
                    else:
                        compiled = flyc.compile(launch, *wrapped, *rargs)

                    self.assertIsNotNone(compiled)
                # Pointer-only ABI: zero dynamic-layout int32 struct fillers.
                self.assertTrue(
                    all("c_byte_Array" not in str(ctype) for _, ctype, _ in compiled._call_spec)
                )
                self.assertEqual(len(compiled._call_spec), 9)

                # Fill every C-ABI argument slot with >2^31-1 KV cache & real M=2048 args.
                call_args = (q_real, big_kv, bt_1d, out_real, sl_1d, 2048, 1.0, 256, stream)
                for idx, ctype, fill in compiled._call_spec:
                    slot = ctype()
                    fill(call_args[idx], slot)
        finally:
            if prev_arch is None:
                os.environ.pop("FLYDSL_GPU_ARCH", None)
            else:
                os.environ["FLYDSL_GPU_ARCH"] = prev_arch
            if prev_co is None:
                os.environ.pop("FLYDSL_COMPILE_ONLY", None)
            else:
                os.environ["FLYDSL_COMPILE_ONLY"] = prev_co


if __name__ == "__main__":
    unittest.main()
