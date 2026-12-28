# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & ABI regression tests for `STRIX_PREFILL_W4A8_V1`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vllm.models.muse_glimmer.amd import int4_strix_prefill_w4a8_v1_flydsl as mod

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_env_alphabetical_and_default_off():
    src = (REPO_ROOT / "vllm" / "envs.py").read_text()
    p0 = src.index("VLLM_ROCM_GLIMMER_STRIX_PREFILL_LDS: bool")
    p1 = src.index("VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1: bool = False")
    p2 = src.index('VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC: str = "auto"')
    p3 = src.index("VLLM_ROCM_GLIMMER_STRIX_TILES: bool")
    assert p0 < p1 < p2 < p3
    print("UNIT test_env_alphabetical_and_default_off PASS")


def test_picker_and_spec_overrides(monkeypatch):
    spec_key = "VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1_SPEC"
    monkeypatch.setenv(spec_key, "auto")
    assert mod.pick_strix_prefill_w4a8(256, 6656, 19968) is None
    assert mod.pick_strix_prefill_w4a8(2048, 6656, 19968).engine == "iu8_ks_alds"
    assert mod.pick_strix_prefill_w4a8(2048, 6656, 19968).k_stage == 128
    assert mod.pick_strix_prefill_w4a8(512, 8704, 6656).bn == 64
    assert mod.pick_strix_prefill_w4a8(512, 6656, 4096).bn == 128
    assert mod.pick_strix_prefill_swiglu(2048, 39936, 6656).engine == "iu8_ks_sw_split"
    assert mod.pick_strix_prefill_swiglu(1377, 39936, 6656).w_hint == 2
    assert mod.pick_strix_prefill_swiglu(512, 39936, 6656).lds_cap_kb == 32
    assert mod.pick_strix_prefill_swiglu(256, 39936, 6656) is None

    # Ceiling `_bucket_m(m)` non-power-of-2 chunk bucketing!
    assert mod._bucket_m(512) == 512
    assert mod._bucket_m(800) == 1024
    assert mod._bucket_m(1377) == 1377
    assert mod._bucket_m(1500) == 2048
    assert mod._bucket_m(4096) == 2048

    monkeypatch.setenv(
        spec_key,
        "gu:2048=wlds_sw_128x64_2x4_tm4_tp1_k128,"
        "gu:1024=iu4_sw_96x64_2x4_tm3_tn2_k64_db,"
        "down=off,"
        "qkv:1024=wlds_128x128_4x2_tm2_tn4_k128,"
        "o=iu4_64x192_2x4_tm2_tn3_k64_db",
    )
    assert mod.pick_strix_prefill_swiglu(1800, 39936, 6656).engine == "iu8_wlds_sw"
    assert mod.pick_strix_prefill_swiglu(800, 39936, 6656).engine == "iu4_ks_sw_split"
    assert mod.pick_strix_prefill_w4a8(2048, 6656, 19968) is None
    assert mod.pick_strix_prefill_w4a8(900, 8704, 6656).engine == "iu8_wlds"
    assert mod.pick_strix_prefill_w4a8(2048, 6656, 4096).engine == "iu4_ks_alds"
    print("UNIT test_picker_and_spec_overrides PASS")


def test_pointer_only_abi_compile(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1151")
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    qx = torch.empty((2048, 6656), dtype=torch.int8, device="meta")
    xs = torch.empty((2048,), dtype=torch.float32, device="meta")
    sx = torch.empty((2048, 26), dtype=torch.int32, device="meta")
    qw = torch.empty((39936, 3328), dtype=torch.uint8, device="meta")
    ws = torch.empty((39936, 26), dtype=torch.float16, device="meta")
    off = torch.empty((39936, 26), dtype=torch.float16, device="meta")
    h_out = torch.empty((2048, 19968), dtype=torch.bfloat16, device="meta")
    tp = torch.empty((2048, 312), dtype=torch.float32, device="meta")
    y_out = torch.empty((2048, 39936), dtype=torch.bfloat16, device="meta")

    for eng, launch_fn, args in [
        (
            "iu4_ks_alds",
            mod._get_prefill_w4a8_ks_launcher(
                "iu4_ks_alds", 6656, 3, 2, 2, 4, 64, 8, 1, 0
            )[0],
            (
                (qx, xs, sx, qw, ws, off, y_out),
                (2048, 39936, 22, 312, 22 * 312, 0, fx.Stream(0)),
            ),
        ),
        (
            "iu8_wlds",
            mod._get_prefill_w4a8_wlds_launcher(6656, 4, 2, 2, 4, 128, 8, 1, 0)[0],
            (
                (qx, xs, sx, qw, ws, off, y_out),
                (2048, 39936, 16, 312, 16 * 312, 0, fx.Stream(0)),
            ),
        ),
        (
            "iu4_ks_sw_split",
            mod._get_prefill_swiglu_ks_launcher(
                "iu4_ks_sw_split", 6656, 3, 2, 2, 4, 64, 8, 0, False
            )[0],
            (
                (qx, xs, sx, qw, ws, off, h_out, tp),
                (2048, 19968, 22, 312, 22 * 312, 0, fx.Stream(0)),
            ),
        ),
        (
            "iu8_wlds_sw",
            mod._get_prefill_swiglu_wlds_launcher(6656, 4, 2, 2, 4, 128, 8, 0, False)[
                0
            ],
            (
                (qx, xs, sx, qw, ws, off, h_out, tp),
                (2048, 19968, 16, 312, 16 * 312, 0, fx.Stream(0)),
            ),
        ),
    ]:
        tensors, rargs = args
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        c = flyc.compile(launch_fn, *wrapped, *rargs)
        assert c is not None, f"compile failed for {eng}"
    print("UNIT test_pointer_only_abi_compile PASS")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
