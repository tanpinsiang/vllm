# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise QKV linears and ModelOpt post-load processing with CPU arithmetic."""

import os
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tests.models.muse_glimmer.bench_dflash_fused_kv_only_gpu import (
    ROWS,
    SWITCH,
    incumbent,
    make_projs,
)
from vllm.models.muse_glimmer.amd import nvfp4


def decode(w, s):
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = torch.stack([w & 15, w >> 4], -1).flatten(1).long()
    values = levels[codes & 7] * torch.where(codes < 8, 1, -1)
    return (
        values * s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    ).bfloat16()


class Unpack:
    def __getitem__(self, grid):
        def launch(w, s, out, *args, **kwargs):
            out.copy_(decode(w.view(torch.uint8), s))

        return launch


def packed_mm(x, w, s, g, *, config_n=None):
    if config_n is not None:
        assert config_n == 768 and w.size(0) == 256
    return ((x.float() @ decode(w, s).float().T) * g).bfloat16()


class CpuAccumulation(TorchDispatchMode):
    """CPU lacks mm(out_dtype=float32) and addmm can round before alpha."""

    def __torch_dispatch__(self, func, types, args: tuple = (), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten.mm.dtype:
            assert args[2] == torch.float32
            return args[0].float() @ args[1].float()
        if func == torch.ops.aten.addmm.default:
            assert kwargs["beta"] == 0
            return ((args[1].float() @ args[2].float()) * kwargs["alpha"]).bfloat16()
        return func(*args, **kwargs)


class TestDFlashKV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.object(nvfp4, "_unpack", Unpack()))
        cls.enterClassContext(patch.object(nvfp4, "_linear", packed_mm))
        cls.enterClassContext(
            patch.dict(
                os.environ,
                {
                    SWITCH: "1",
                    "VLLM_ROCM_GLIMMER_NVFP4_BF16_CACHE": "1",
                    "VLLM_ROCM_GLIMMER_NVFP4_BF16_MIN_M": "65",
                    "VLLM_ROCM_GLIMMER_MI355X_FLYDSL_NVFP4_V3": "0",
                    "VLLM_ROCM_GLIMMER_MI355X_NVFP4_MIDM": "0",
                    "VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1": "0",
                },
            )
        )

    def setUp(self):
        torch.manual_seed(42)
        self.projs = make_projs("cpu", k=256, head_dim=16)
        self.q = [512] * 5

    def test_opt_in(self):
        with patch.dict(os.environ, {SWITCH: "0"}):
            self.assertIsNone(nvfp4.DFlashKVProjection.create(self.projs, self.q))
        self.assertIsNotNone(nvfp4.DFlashKVProjection.create(self.projs, self.q))

    def test_exact_projection(self):
        for cache in ("0", "1"):
            with patch.dict(os.environ, {"VLLM_ROCM_GLIMMER_NVFP4_BF16_CACHE": cache}):
                projs = make_projs("cpu", k=256, head_dim=16)
                kv = nvfp4.DFlashKVProjection.create(projs, self.q)
                self.assertIsNotNone(kv)
                for i, p in enumerate(projs):
                    self.assertEqual(p.weight_scale_2.unique().numel(), 3)
                    self.assertEqual(p.input_scale.unique().numel(), 3)
                    self.assertEqual(kv.scales[i], p.weight_scale_2.max())
                self.assertEqual(kv.scales.unique().numel(), 5)
                for m in ROWS:
                    with self.subTest(m=m, cache=cache), CpuAccumulation():
                        x = torch.randn(m, 256, dtype=torch.bfloat16)
                        torch.testing.assert_close(
                            kv(x), incumbent(projs, x), atol=0, rtol=0
                        )

    def test_midm_tiles(self):
        from vllm.models.muse_glimmer.amd.nvfp4_midm_flydsl import (
            preshuffle_nvfp4_weights,
        )

        with patch.dict(
            os.environ,
            {
                "VLLM_ROCM_GLIMMER_NVFP4_MIDM_V1": "1",
                "VLLM_ROCM_GLIMMER_NVFP4_MIDM_SPEC": "default=on",
            },
        ):
            projs = make_projs("cpu", k=256, head_dim=16)
            kv = nvfp4.DFlashKVProjection.create(projs, self.q)
            for i, p in enumerate(projs):
                w, s = preshuffle_nvfp4_weights(p.weight[512:], p.weight_scale[512:])
                self.assertTrue(torch.equal(kv._glimmer_nvfp4_midm_w[i], w))
                self.assertTrue(torch.equal(kv._glimmer_nvfp4_midm_s[i], s))

    def test_reload(self):
        kv = nvfp4.DFlashKVProjection.create(self.projs, self.q)
        held = (kv.weight, kv.blocks, kv.scales, kv._fused_kv_weight)
        old = [t.clone() for t in held]
        projs = make_projs("cpu", k=256, head_dim=16, scale=1.37)
        kv.refill(projs)
        for t, prev in zip(held, old, strict=True):
            self.assertFalse(torch.equal(t, prev))
        with CpuAccumulation():
            for m in (16, 200):
                x = torch.randn(m, 256, dtype=torch.bfloat16)
                torch.testing.assert_close(kv(x), incumbent(projs, x), atol=0, rtol=0)
