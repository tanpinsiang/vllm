# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-safe unit & ABI regression tests for RX 7900 XTX (gfx1100) attention v2."""

from __future__ import annotations

import ast
import os
import unittest
from pathlib import Path

import torch

from vllm import envs

_REPO = Path(__file__).resolve().parents[3]
_DEC_FILE = _REPO / "vllm/v1/attention/ops/xtx_long_decode_attn_v2_flydsl.py"
_PF_FILE = _REPO / "vllm/v1/attention/ops/xtx_prefill_attn_v2_flydsl.py"


class TestXtxAttnV2Unit(unittest.TestCase):
    def test_env_switches_default_off(self) -> None:
        self.assertIs(envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2, False)
        self.assertIs(envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2, False)
        self.assertIs(envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_SWA_V2, False)

    def test_no_mark_shape_dynamic_in_kernel_wrappers(self) -> None:
        for path in (_DEC_FILE, _PF_FILE):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            attrs = [
                node.attr
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute) and node.attr == "mark_shape_dynamic"
            ]
            self.assertEqual(attrs, [], f"mark_shape_dynamic found in {path.name}")

    def test_silicon_pinned_auto_plans(self) -> None:
        from vllm.v1.attention.ops import xtx_long_decode_attn_v2_flydsl as dec
        from vllm.v1.attention.ops import xtx_prefill_attn_v2_flydsl as pf

        self.assertEqual(dec.resolve_xtx_decode_plan(2, max_seq_len=0), ("hix2_split_qs", 96))
        self.assertEqual(dec.resolve_xtx_decode_plan(2, max_seq_len=59000), ("hix2_split_qs", 96))
        self.assertEqual(dec.resolve_xtx_decode_plan(2, max_seq_len=131072), ("db_qpin", 48))
        self.assertEqual(dec.resolve_xtx_decode_plan(1, max_seq_len=59000), ("db_qs", 96))
        self.assertEqual(dec.resolve_xtx_decode_plan(1, max_seq_len=131072), ("db_qpin", 48))
        self.assertEqual(pf.resolve_xtx_prefill_variant(2048, 2), "br128_v2")
        self.assertEqual(pf.resolve_xtx_prefill_variant(2048, 1), "br256_db")

    def test_pointer_only_abi_handles_over_int32_kv_cache(self) -> None:
        try:
            import flydsl.compiler as flyc
            import flydsl.expr as fx
            from flydsl.compiler.kernel_function import CompilationContext
        except ImportError:
            self.skipTest("flydsl not installed in this environment")

        from vllm.v1.attention.ops import xtx_long_decode_attn_v2_flydsl as dec
        from vllm.v1.attention.ops import xtx_prefill_attn_v2_flydsl as pf

        prev_arch = os.environ.get("FLYDSL_GPU_ARCH")
        prev_co = os.environ.get("FLYDSL_COMPILE_ONLY")
        os.environ["FLYDSL_GPU_ARCH"] = "gfx1100"
        os.environ["FLYDSL_COMPILE_ONLY"] = "1"
        try:
            q = torch.zeros((16, 32, 128), dtype=torch.bfloat16)
            kv = torch.zeros((1, 2, 16, 256), dtype=torch.bfloat16)
            bt = torch.zeros((1,), dtype=torch.int32)
            out = torch.empty_like(q)
            sl = torch.tensor([16], dtype=torch.int32)
            o_part = torch.zeros((16, 96, 32, 128), dtype=torch.float32)
            m_part = torch.zeros((16, 32, 96), dtype=torch.float32)
            l_part = torch.zeros((16, 32, 96), dtype=torch.float32)
            stream = fx.Stream(0)
            big_kv = torch.empty((1, 2, 64, 256), dtype=torch.bfloat16).expand(
                75_000, 2, 64, 256
            )
            self.assertGreater(big_kv.numel(), 2**31 - 1)

            # Decode Stage 1
            s1, wpe = dec._build_xtx_decode_s1("hix2_split_qs", 2, 16, 1, False, "")
            wr = [flyc.from_torch_tensor(t) for t in (q, kv, bt, sl, sl, o_part, m_part, l_part)]
            rargs = (16, 96, 96, 96, 1.0, 96, 2, stream)
            with CompilationContext.compile_hints({"waves_per_eu": wpe}):
                c1 = flyc.compile(s1, *wr, *rargs)
            self.assertTrue(all("c_byte_Array" not in str(ct) for _, ct, _ in c1._call_spec))
            for idx, ct, fill in c1._call_spec:
                slot = ct()
                fill((q, big_kv, bt, sl, sl, o_part, m_part, l_part, *rargs)[idx], slot)

            # Prefill (full + SWA win=2048)
            for win in (0, 2048):
                pf_l, pf_wpe = pf._build_xtx_prefill_v2("br128_v2", 2, 16, win, False, "")
                wr_pf = [flyc.from_torch_tensor(t) for t in (q, kv, bt, out, sl)]
                pf_args = (16, 1.0, 4, stream)
                c_pf = (
                    flyc.compile(pf_l, *wr_pf, *pf_args)
                    if pf_wpe is None
                    else flyc.compile(pf_l, *wr_pf, *pf_args)
                )
                self.assertTrue(
                    all("c_byte_Array" not in str(ct) for _, ct, _ in c_pf._call_spec)
                )
                for idx, ct, fill in c_pf._call_spec:
                    slot = ct()
                    fill((q, big_kv, bt, out, sl, 2048, 1.0, 512, stream)[idx], slot)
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
