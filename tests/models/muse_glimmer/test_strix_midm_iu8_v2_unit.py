# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Strix Halo (`gfx1151`) mid-M `iu8` v2 routing & hygiene."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from vllm import envs
from vllm.models.muse_glimmer.amd import int4_strix_midm_iu8_v2_flydsl as m2

_SRC = (
    Path(__file__).resolve().parents[3]
    / "vllm"
    / "models"
    / "muse_glimmer"
    / "amd"
    / "int4_strix_midm_iu8_v2_flydsl.py"
)


def test_default_off_and_env_alphabetical():
    assert envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2 is False
    assert envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC == "auto"

    env_path = Path(__file__).resolve().parents[3] / "vllm" / "envs.py"
    txt = env_path.read_text()
    i_sl = txt.index("VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC")
    i_v2 = txt.index("VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2:")
    i_v1 = txt.index("VLLM_ROCM_GLIMMER_STRIX_MIDM_V1:")
    assert i_sl < i_v2 < i_v1


def test_pointer_only_abi_and_no_forbidden_constructs():
    src = _SRC.read_text()
    tree = ast.parse(src)
    attrs = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "mark_shape_dynamic" not in attrs
    assert "inline_asm" not in attrs
    assert "permlanex16" not in attrs


def test_auto_routing_and_ceiling_bucketing(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC", "auto")
    m2.reset_cache()

    # Out of range or unknown shapes return None
    assert m2.pick_strix_midm_iu8_v2_w4a8(16, 6656, 19968) is None
    assert m2.pick_strix_midm_iu8_v2_w4a8(512, 6656, 19968) is None
    assert m2.pick_strix_midm_iu8_v2_w4a8(64, 1024, 1024) is None
    assert m2.pick_strix_midm_iu8_v2_swiglu(16, 39936, 6656) is None
    assert m2.pick_strix_midm_iu8_v2_swiglu(64, 19968, 6656) is None

    # Primary M=32..128 shapes route cleanly (M=32 gu & head stay off on D1/incumbent)
    assert m2.pick_strix_midm_iu8_v2_swiglu(32, 39936, 6656) is None
    for m in (48, 64, 65, 96, 128, 192, 256):
        assert m2.pick_strix_midm_iu8_v2_swiglu(m, 39936, 6656) is not None
    for m in (32, 48, 64, 65, 96, 128, 192, 256):
        for n, k in ((6656, 19968), (8704, 6656), (6656, 4096)):
            cfg = m2.pick_strix_midm_iu8_v2_w4a8(m, n, k)
            assert cfg is not None
            assert cfg.split_k in (1, 2, 4)

    # Exact stx-67 M=64 silicon winners pinned in auto
    assert (
        m2.pick_strix_midm_iu8_v2_w4a8(64, 6656, 19968)
        == m2.GEMM_CONFIGS["iu8_64x64_1x4_tm4_tn1_k64"]
    )
    assert (
        m2.pick_strix_midm_iu8_v2_swiglu(64, 39936, 6656)
        == m2.SWIGLU_CONFIGS["iu8_sw_64x32_1x4_tm4_tn1_k128"]
    )

    # Head at M=32 stays off by default (225.9 GB/s incumbent), active at M=64
    assert m2.pick_strix_midm_iu8_v2_w4a8(32, 202048, 6656) is None
    head64 = m2.pick_strix_midm_iu8_v2_w4a8(64, 202048, 6656)
    assert head64 == m2.GEMM_CONFIGS["iu8_64x128_1x4_tm4_tn2_k128"]


def test_spec_overrides_and_off_pins(monkeypatch):
    spec = (
        "gu:64=wlds_sw_64x64_1x4_tm4_tp1_k128,"
        "down:64=iu8_64x128_1x4_tm4_tn2_k128_sk4,"
        "qkv:64=iu8_64x32_1x2_tm4_tn1_k64,"
        "o:64=off,"
        "head:64=iu8_64x128_2x4_tm2_tn2_k128"
    )
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC", spec)
    m2.reset_cache()

    assert (
        m2.pick_strix_midm_iu8_v2_swiglu(64, 39936, 6656)
        == m2.SWIGLU_CONFIGS["wlds_sw_64x64_1x4_tm4_tp1_k128"]
    )
    # Non-bucket M=60 ceiling-buckets to 64
    assert (
        m2.pick_strix_midm_iu8_v2_w4a8(60, 6656, 19968)
        == m2.GEMM_CONFIGS["iu8_64x128_1x4_tm4_tn2_k128_sk4"]
    )
    assert (
        m2.pick_strix_midm_iu8_v2_w4a8(64, 8704, 6656)
        == m2.GEMM_CONFIGS["iu8_64x32_1x2_tm4_tn1_k64"]
    )
    assert m2.pick_strix_midm_iu8_v2_w4a8(64, 6656, 4096) is None
    assert (
        m2.pick_strix_midm_iu8_v2_w4a8(64, 202048, 6656)
        == m2.GEMM_CONFIGS["iu8_64x128_2x4_tm2_tn2_k128"]
    )

    # Unknown name fails loud
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC", "down:64=bogus_cfg")
    with pytest.raises(ValueError, match="Unknown"):
        m2.pick_strix_midm_iu8_v2_w4a8(64, 6656, 19968)
