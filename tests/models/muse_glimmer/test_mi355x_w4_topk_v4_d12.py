# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Neon Writer 4:
  - Part A.1: MI355X exact full-vocab Top-16 switch, routing, and warmup hooks
  - Part A.2: NVFP4 m16 v4 additive exact-M M=28 & M=15 lm_head pins
  - Part B:   MI355X INT4 D12 final-layer slab-pruning swizzle inverse,
              slab planner, guards, and warmup hooks
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

import vllm.envs as envs
from vllm.models.muse_glimmer.amd import last_layer_d12 as d12
from vllm.models.muse_glimmer.amd import nvfp4_m16_v4_flydsl as v4
from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d12_gfx950_flydsl import (
    d12_tile_supports_slab_prune,
    inv_xcd_2d_swizzle_py,
)
from vllm.models.muse_glimmer.amd.last_layer_d12 import (
    compute_d12_slabs,
    extract_needed_row_spans,
)
from vllm.models.muse_glimmer.amd.mi355x_exact_topk16_flydsl import (
    DEFAULT_VARIANT,
    TOPK16_VARIANTS,
    supports_mi355x_exact_topk16,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVS_PATH = REPO_ROOT / "vllm" / "envs.py"


def _forward_xcd_2d_swizzle_py(
    wg: int, m_blocks: int, n_blocks: int, gm: int
) -> tuple[int, int]:
    total = m_blocks * n_blocks
    xcd = wg & 7
    local = wg >> 3
    base = total >> 3
    rem = total & 7
    xcd_start = xcd * base + (xcd if xcd < rem else rem)
    pid = xcd_start + local
    group_size = gm * n_blocks
    group_id = pid // group_size
    first_m = group_id * gm
    cur_gm = min(gm, m_blocks - first_m)
    in_grp = pid - group_id * group_size
    return first_m + (in_grp % cur_gm), in_grp // cur_gm


class TestW4EnvSwitches:
    NEW_FLAGS = (
        "VLLM_ROCM_GLIMMER_MI355X_EXACT_TOPK16",
        "VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER",
        "VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28",
    )

    def test_defaults_off_and_env_parsing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for flag in self.NEW_FLAGS:
            monkeypatch.delenv(flag, raising=False)
            assert getattr(envs, flag) is False
            monkeypatch.setenv(flag, "1")
            assert getattr(envs, flag) is True
            monkeypatch.setenv(flag, "0")
            assert getattr(envs, flag) is False

    def test_alphabetical_order_in_envs_py(self) -> None:
        tree = ast.parse(ENVS_PATH.read_text())
        tc_mi355x: list[str] = []
        ev_mi355x: list[str] = []
        for node in tree.body:
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"
            ):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(
                        stmt.target, ast.Name
                    ):
                        if stmt.target.id.startswith("VLLM_ROCM_GLIMMER_MI355X_"):
                            tc_mi355x.append(stmt.target.id)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "environment_variables"
            ):
                assert isinstance(node.value, ast.Dict)
                for k in node.value.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        if k.value.startswith("VLLM_ROCM_GLIMMER_MI355X_"):
                            ev_mi355x.append(k.value)
        for flag in self.NEW_FLAGS:
            assert flag in tc_mi355x
            assert flag in ev_mi355x
        assert tc_mi355x == sorted(tc_mi355x)
        assert ev_mi355x == sorted(ev_mi355x)


class TestPartA2NvFp4V4DrafterPins:
    def test_default_off_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28", raising=False)
        monkeypatch.delenv("VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC", raising=False)
        assert v4.pick_nvfp4_m16_v4_config(28, 202048, 6656) is None
        assert v4.pick_nvfp4_m16_v4_config(15, 202048, 6656) is None
        # Existing pinned rows untouched
        assert (
            v4.pick_nvfp4_m16_v4_config(32, 202048, 6656)
            == v4.CFG_32X64_1X4X1_LA3_C2
        )
        assert (
            v4.pick_nvfp4_m16_v4_config(16, 202048, 6656)
            == v4.CFG_16X128_1X4X1_LA2_C2
        )

    def test_enabled_pins_m28_and_m15_and_allows_sweep_overlay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VLLM_ROCM_GLIMMER_MI355X_NVFP4_V4_DRAFTER_M28", "1")
        monkeypatch.delenv("VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC", raising=False)
        assert (
            v4.pick_nvfp4_m16_v4_config(28, 202048, 6656)
            == v4.CFG_32X128_1X4X1_LA2_C2
        )
        assert (
            v4.pick_nvfp4_m16_v4_config(15, 202048, 6656)
            == v4.CFG_16X64_1X4X1_LA3_C2
        )
        # Unpinned exact-M stays strictly rejected (no accidental fallback)
        assert v4.pick_nvfp4_m16_v4_config(13, 202048, 6656) is None
        assert v4.pick_nvfp4_m16_v4_config(27, 202048, 6656) is None

        # Additive `+` overlay lets silicon sweeps override M=28 & M=15 cleanly
        monkeypatch.setenv(
            "VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4_SPEC",
            "+202048x6656@28=32x64_1x4x1_la3_c2;202048x6656@15=16x128_1x4x1_la2_c2",
        )
        assert (
            v4.pick_nvfp4_m16_v4_config(28, 202048, 6656)
            == v4.CFG_32X64_1X4X1_LA3_C2
        )
        assert (
            v4.pick_nvfp4_m16_v4_config(15, 202048, 6656)
            == v4.CFG_16X128_1X4X1_LA2_C2
        )
        assert 15 in v4.V4_WARMUP_ROWS and 28 in v4.V4_WARMUP_ROWS


class TestPartA1ExactTopK16Guards:
    def test_variants_and_shape_guards(self) -> None:
        assert DEFAULT_VARIANT in TOPK16_VARIANTS
        for name, (shards, waves, vpt) in TOPK16_VARIANTS.items():
            assert shards in (64, 128)
            assert waves in (4, 8)
            # Must cover full 202,048 vocab without overflowing static vec loads
            assert shards * waves * 64 * vpt * 8 >= 202048, name
        # CPU tensor rejected by supports_mi355x_exact_topk16
        cpu_t = torch.zeros((28, 202048), dtype=torch.bfloat16)
        assert supports_mi355x_exact_topk16(cpu_t, 16) is False

    def test_qwen3_dflash2_routing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from vllm.model_executor.models import qwen3_dflash2 as qd

        # Create a fake CUDA-like BF16 tensor stub for pure CPU routing check
        class _FakeCudaTensor:
            def __init__(self, shape, dtype=torch.bfloat16, is_cuda=True):
                self.shape = shape
                self.dtype = dtype
                self.is_cuda = is_cuda

        called: list[str] = []
        monkeypatch.setenv("VLLM_ROCM_GLIMMER_MI355X_EXACT_TOPK16", "1")
        monkeypatch.setenv("VLLM_ROCM_GLIMMER_DFLASH_AITER_TOPK", "0")
        fake_rocm = SimpleNamespace(on_gfx950=lambda: True)
        monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm)
        with (
            mock.patch(
                "vllm.models.muse_glimmer.amd.mi355x_exact_topk16_flydsl.mi355x_exact_topk16",
                side_effect=lambda x, k: (called.append(f"exact:{x.shape[0]}"), (x, x))[1],
            ),
            mock.patch(
                "torch.topk",
                side_effect=lambda x, k, dim=-1: (
                    called.append(f"torch:{x.shape[0]}"),
                    (x, x),
                )[1],
            ),
        ):
            qd._glimmer_exact_or_aiter_topk(_FakeCudaTensor((28, 202048)), 16)
            qd._glimmer_exact_or_aiter_topk(_FakeCudaTensor((15, 202048)), 16)
            qd._glimmer_exact_or_aiter_topk(_FakeCudaTensor((64, 202048)), 16)
            qd._glimmer_exact_or_aiter_topk(_FakeCudaTensor((28, 202048)), 8)
            qd._glimmer_exact_or_aiter_topk(
                _FakeCudaTensor((28, 202048), dtype=torch.float32), 16
            )
        assert called == [
            "exact:28",
            "exact:15",
            "torch:64",
            "torch:28",
            "torch:28",
        ]


class TestPartBD12SlabPruning:
    @pytest.mark.parametrize(
        ("m_blocks", "n_blocks", "gm"),
        [
            (64, 156, 8),   # 8K GU 128x128h
            (32, 52, 8),    # 8K DN 256x128
            (8, 312, 8),    # 2K GU 256x64h
            (8, 26, 16),    # 1K DN 128x256_gm16
            (52, 156, 8),   # 8K burst40 GU 160x128h (non-mult-of-gm!)
            (1, 5, 8),      # tiny total < 8 (base == 0!)
            (3, 3, 2),      # prime total = 9
            (17, 13, 8),    # ragged prime grid = 221
            (5, 4, 8),      # ragged M=517 GU
        ],
    )
    def test_inv_xcd_2d_swizzle_exact_bijection(
        self, m_blocks: int, n_blocks: int, gm: int
    ) -> None:
        total = m_blocks * n_blocks
        seen_wgs: set[int] = set()
        for mb in range(m_blocks):
            for nb in range(n_blocks):
                wg = inv_xcd_2d_swizzle_py(mb, nb, m_blocks, n_blocks, gm)
                assert 0 <= wg < total
                got_mb, got_nb = _forward_xcd_2d_swizzle_py(wg, m_blocks, n_blocks, gm)
                assert (got_mb, got_nb) == (mb, nb)
                seen_wgs.add(wg)
        assert len(seen_wgs) == total

    def test_d12_tile_slab_support(self) -> None:
        assert d12_tile_supports_slab_prune("128x128h_2x4w_d12ai8_lds", swiglu=True)
        assert d12_tile_supports_slab_prune("256x64h_4x2w_d12ai8_lds", swiglu=True)
        assert d12_tile_supports_slab_prune("160x128h_2x4w_d12a_b40i8_lds", swiglu=True)
        assert not d12_tile_supports_slab_prune("128x128h_2x4w_d12a_st2_lds", swiglu=True)
        assert d12_tile_supports_slab_prune("256x128_4x2w_d12ai8_lds_sk1", swiglu=False)
        assert d12_tile_supports_slab_prune(
            "128x256_2x4w_d12ai8_lds_gm16_sk1", swiglu=False
        )
        assert d12_tile_supports_slab_prune(
            "160x256_2x4w_d12a_b40i8_lds_sk1", swiglu=False
        )
        assert not d12_tile_supports_slab_prune("160x256_2x4w_d12ai8_lds_sk1", swiglu=False)

    def test_compute_d12_slabs_8k_single_and_multi_and_ragged(self) -> None:
        # 1-request 8K prefill: row 8191 -> single 256-row slab [7936, 8192)
        slabs = compute_d12_slabs(((8191, 8192),), 8192, bm_gu=128, bm_dn=256)
        assert slabs == [(7936, 8192, 7936, 8192)]

        # 2-request 8K prefill: rows 4095 and 8191 -> 2 disjoint 256-row slabs
        slabs2 = compute_d12_slabs(
            ((4095, 4096), (8191, 8192)), 8192, bm_gu=128, bm_dn=256
        )
        assert slabs2 == [(3840, 4096, 3840, 4096), (7936, 8192, 7936, 8192)]

        # Ragged M=8197: row 8196 -> expands backward to [7936, 8197) so dn_rows=261 >= 16!
        slabs_rag = compute_d12_slabs(((8196, 8197),), 8197, bm_gu=128, bm_dn=256)
        assert slabs_rag == [(7936, 8197, 7936, 8197)]
        assert slabs_rag[0][3] - slabs_rag[0][2] == 261 >= 16

        # burst40 GU (160) + burst32 DN (128) at 8K: row 8191 -> dn [8064, 8192), gu [8000, 8192)
        slabs_b40 = compute_d12_slabs(((8191, 8192),), 8192, bm_gu=160, bm_dn=128)
        assert slabs_b40 == [(8000, 8192, 8064, 8192)]

        # Empty spans -> [] (100% skip!)
        assert compute_d12_slabs((), 8192, bm_gu=128, bm_dn=256) == []

        # High coverage (> 50% of rows) -> None (fallback to full M)
        many = tuple((i * 256 + 1, i * 256 + 2) for i in range(20))
        assert compute_d12_slabs(many, 8192, bm_gu=128, bm_dn=256) is None

    def test_extract_needed_row_spans_zero_sync(self) -> None:
        batch = SimpleNamespace(
            num_reqs=2,
            query_start_loc_np=np.array([0, 4096, 8192], dtype=np.int32),
            cu_num_logits_np=np.array([0, 1, 2], dtype=np.int32),
        )
        assert extract_needed_row_spans(batch) == ((4095, 4096), (8191, 8192))

        # 0 logits scheduled (intermediate chunk)
        batch0 = SimpleNamespace(
            num_reqs=1,
            query_start_loc_np=np.array([0, 8192], dtype=np.int32),
            cu_num_logits_np=np.array([0, 0], dtype=np.int32),
        )
        assert extract_needed_row_spans(batch0) == ()

    @pytest.mark.parametrize(
        ("needed_spans", "message"),
        [
            ((), "slabs=[] (0 logit rows, 100.0% MLP skipped)"),
            (((8191, 8192),), "slabs=((7936, 8192),)"),
        ],
    )
    def test_slab_dispatch_logs_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        needed_spans: tuple[tuple[int, int], ...],
        message: str,
    ) -> None:
        qx = torch.zeros((8192, 1), dtype=torch.int8)
        residual = torch.zeros_like(qx, dtype=torch.float32)
        proj = torch.nn.Module()
        proj.register_buffer("weight_packed", qx)
        proj.register_buffer("weight_scale", residual)
        mlp = torch.nn.ModuleDict({"gate_up_proj": proj, "down_proj": proj})
        norm = torch.nn.Identity()
        monkeypatch.setattr(
            d12,
            "resolve_d12_last_layer_tiles",
            lambda *_: ("128x128h_2x4w_d12ai8_lds", "256x128_4x2w_d12ai8_lds_sk1"),
        )
        monkeypatch.setattr(
            d12, "run_d12_slab_mlp_single", lambda *_, **__: residual[-256:]
        )
        monkeypatch.setattr(d12.logger, "handlers", [caplog.handler])
        monkeypatch.setattr(d12.logger, "propagate", False)
        caplog.set_level(logging.INFO, logger=d12.logger.name)

        for _ in range(2):
            assert d12.try_run_last_layer_d12_mlp_and_norm(
                mlp, (qx, residual, qx), residual, norm, None, needed_spans
            ) is not None

        records = [r.getMessage() for r in caplog.records if r.name == d12.logger.name]
        assert len(records) == 1
        assert message in records[0]
