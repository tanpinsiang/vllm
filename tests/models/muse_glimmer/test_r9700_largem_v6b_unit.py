# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline unit tests for R9700 (`gfx1201`) large-M v6b routing & env hygiene."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from vllm.models.muse_glimmer.amd import int4_r9700_largem_v6b_flydsl as v6b

ROOT = Path(__file__).resolve().parents[3]


def test_envs_alphabetical_and_default_off():
    src = (ROOT / "vllm/envs.py").read_text()
    tree = ast.parse(src)

    ann_names = [
        stmt.target.id
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
        for stmt in node.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    ]
    assert "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B" in ann_names
    assert "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC" in ann_names
    i_v6 = ann_names.index("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6")
    i_v6b = ann_names.index("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B")
    i_spec = ann_names.index("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC")
    i_midm = ann_names.index("VLLM_ROCM_GLIMMER_R9700_MIDM_V1")
    assert i_v6 < i_v6b < i_spec < i_midm

    dict_keys = [
        key.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "environment_variables"
        and isinstance(node.value, ast.Dict)
        for key in node.value.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    ]
    assert dict_keys.index("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6") < dict_keys.index(
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B"
    )
    assert dict_keys.index("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B") < dict_keys.index(
        "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC"
    )
    assert dict_keys.index("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC") < dict_keys.index(
        "VLLM_ROCM_GLIMMER_R9700_MIDM_V1"
    )
    assert 'os.getenv("VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B", "0")' in src


def test_routing_and_spec_overrides(monkeypatch):
    spec_key = "VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B_SPEC"
    monkeypatch.setenv(spec_key, "auto")
    v6b.reset_cache()

    # Default auto routing: M < 128 -> None; M=256/257 -> BM=32; M=512/2048 -> BM=64
    assert v6b.pick_r9700_largem_v6b_gu(64, 39936, 6656) is None
    assert v6b.pick_r9700_largem_v6b_lin(64, 6656, 19968) is None
    assert v6b.pick_r9700_largem_v6b_lin(2048, 202048, 6656) is None  # excludes lm_head
    assert v6b.pick_r9700_largem_v6b_gu(257, 39936, 6656).bm == 32
    assert v6b.pick_r9700_largem_v6b_gu(2048, 39936, 6656).bm == 64
    assert v6b.pick_r9700_largem_v6b_lin(257, 6656, 19968).bm == 32
    assert v6b.pick_r9700_largem_v6b_lin(2048, 6656, 19968).bm == 64

    # Spec overrides including `off` and Design 2 `occ2`
    monkeypatch.setenv(
        spec_key,
        "tp1_gu:2048=occ2_gu_64x128_u1_sxc_gn4,"
        "tp1_down:2048=occ2_lin_48x256_u2_sxc_gn4,"
        "tp2_o:2048=off",
    )
    v6b.reset_cache()
    assert (
        v6b.pick_r9700_largem_v6b_gu(2048, 39936, 6656).name
        == "occ2_gu_64x128_u1_sxc_gn4"
    )
    assert (
        v6b.pick_r9700_largem_v6b_lin(2048, 6656, 19968).name
        == "occ2_lin_48x256_u2_sxc_gn4"
    )
    assert v6b.pick_r9700_largem_v6b_lin(2048, 6656, 2048) is None
    v6b.reset_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
