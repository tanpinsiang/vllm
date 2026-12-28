# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the serving pin format without loading torch or ROCm."""

import importlib.util
from pathlib import Path

import pytest


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load(Path(__file__).with_name("bench_xtx_dp2_m32m64_v2.py"))
suite = bench.load_local("int4_xtx_dp2_midm_v2")


def test_switches_registered_and_default_off(monkeypatch):
    monkeypatch.delenv(bench.SWITCH, raising=False)
    monkeypatch.delenv(bench.SWITCH + "_SPEC", raising=False)
    envs = _load(bench.ROOT / "vllm/envs.py")
    assert envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2 is False
    assert envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2_SPEC == ""
    monkeypatch.setenv(bench.SWITCH, "1")
    monkeypatch.setenv(bench.SWITCH + "_SPEC", "o:64=reg")
    assert envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2 is True
    assert envs.VLLM_ROCM_GLIMMER_XTX_DP2_MIDM_V2_SPEC == "o:64=reg"


def test_pins_do_not_alias_draft_or_unfused_or_other_rows():
    assert suite.parse_spec("") == {}
    assert suite.parse_spec("gu:64=lds,draft_gu:64=narrow,down:32=local4") == {
        ("sw", 64, 39936, 6656): "lds",
        ("draft_sw", 64, 39936, 6656): "narrow",
        ("w4a8", 32, 6656, 19968): "local4",
    }


@pytest.mark.parametrize(
    "spec",
    [
        "down:32=lds,down:32=reg",
        "gu:48=reg",
        "lm_head:64=local4",
        "draft_gu:32=wide",
        "draft_o:64=lds",
        "unknown:64=reg",
    ],
)
def test_reject_invalid_schedules(spec):
    with pytest.raises(ValueError):
        suite.parse_spec(spec)


@pytest.mark.parametrize("op", suite.OPS)
def test_all_tiles_round_trip_with_cold_weights(op):
    kind, n, k = suite.OPS[op]
    assert bench.slots(n, k) * n * k // 2 >= 288 << 20
    for m in (64,) if op.startswith("draft_") else (32, 64):
        tiles = suite.candidates(op, m)
        assert len(set(tiles)) >= 2
        for tile in tiles:
            pins = suite.parse_spec(f"{op}:{m}={tile}")
            assert pins == {(kind, m, n, k): tile}
