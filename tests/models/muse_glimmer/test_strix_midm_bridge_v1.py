# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU routing tests and gfx1151 rocJITsu race-strict checks.

Run as a script with tests/models/muse_glimmer and the repo on PYTHONPATH.
The default uses exact-size tail buffers, --full-k covers all production K
specializations on small grids.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_FLAG = "VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1"
_V2 = "VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2"


def _load_kernel():
    # Avoid importing the multimodal model and its serving dependencies.
    path = Path(__file__).resolve().parents[3] / "vllm/models/muse_glimmer/amd"
    name = "int4_strix_midm_iu8_v2_flydsl"
    spec = importlib.util.spec_from_file_location(name, path / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ != "__main__":
    import pytest

    mid = _load_kernel()


def test_mixed_batch_and_decode_boundaries(monkeypatch):
    monkeypatch.delenv(_FLAG, raising=False)
    monkeypatch.setenv(_V2, "0")
    assert mid.pick_midm_config(297, 6656, 4096) is None
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setenv(_FLAG + "_SPEC", "auto")
    for op, shape in mid.BRIDGE_SHAPES.items():
        gu = op == "gu"
        for m in (32, 63, 64, 65, 127, 128, 512, 513):
            assert mid.pick_midm_config(m, *shape, swiglu=gu) is None
        for m in range(129, 512):
            cfg = mid.pick_midm_config(m, *shape, swiglu=gu)
            assert isinstance(
                cfg, mid.StrixMidmIu8SwiGluConfig if gu else mid.StrixMidmIu8GemmConfig
            )
            assert mid.pick_midm_config(m, *shape, swiglu=not gu) is None
    assert mid.pick_midm_config(173, 19968, 6656, swiglu=True) is None


def test_ceiling_pins_preserve_unlisted_cells(monkeypatch):
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setenv(_V2, "1")
    monkeypatch.setenv(_V2 + "_SPEC", "o:160=off,o:192=off")
    monkeypatch.setenv(
        _FLAG + "_SPEC",
        "o:64=w64, o:128=db128, o:160=off, O:192=w192, gu:448=db112",
    )
    for m, bm in [(64, 64), (128, 128), (161, 192), (173, 192), (192, 192)]:
        assert mid.pick_midm_config(m, 6656, 4096).bm == bm
    for m in (48, 63, 65, 127, 160, 193, 256, 257):
        assert mid.pick_midm_config(m, 6656, 4096) == mid.pick_strix_midm_iu8_v2_w4a8(
            m, 6656, 4096
        )
    for m in (385, 421, 448, 449, 511):
        assert mid.pick_midm_config(m, 39936, 6656, swiglu=True).bm == 112


def test_invalid_pins_fail_before_capture():
    for spec in (
        "bad:160=db80",
        "gu:173=w96",
        "head:128=sk4_128",
        "o:192=bogus",
        "gu:192=w192,gu:192=off",
        "o=db80",
    ):
        with pytest.raises(ValueError):
            mid.parse_bridge_spec(spec)


def test_every_candidate_is_warmed_and_preserves_segments(monkeypatch):
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setenv(_V2, "0")
    for op, (n, k) in mid.BRIDGE_SHAPES.items():
        for b in mid.BRIDGE_BUCKETS:
            assert b in mid._WARMUP_MS
            choices = mid.bridge_candidates(op, b)
            assert 2 <= len(choices) <= 4
            for name, cfg in choices.items():
                monkeypatch.setenv(_FLAG + "_SPEC", f"{op}:{b}={name}")
                assert mid.pick_midm_config(b, n, k, swiglu=op == "gu") == cfg
                if op != "gu":
                    assert (
                        mid._effective_split_k(cfg, k, mid._strix_seg_parts(n))
                        == cfg.split_k
                    )
                    if op == "head":
                        assert cfg.split_k == 1


def _rocjitsu():
    import test_strix_midm_iu8_v2_rocjitsu as ref
    import torch

    from vllm.models.muse_glimmer.amd import int4_rdna3_kernels as base

    assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151")
    kernel = ref.m2
    cases = (
        (173, "qkv", 192, "w192"),
        (211, "o", 256, "sk4_128"),
        (297, "down", 320, "db80"),
        (355, "head", 384, "db128"),
        (421, "o", 448, "db112"),
        (511, "down", 448, "w96"),
        (173, "gu", 192, "w192"),
        (297, "gu", 320, "db80"),
        (421, "gu", 448, "db112"),
    )
    full_k = "--full-k" in sys.argv
    if full_k:
        cases = (
            (3, op, b, name)
            for op in kernel.BRIDGE_SHAPES
            for b in kernel.BRIDGE_BUCKETS
            for name in kernel.bridge_candidates(op, b)
        )
    seen = set()
    for m, op, bucket, name in sorted(cases):
        gu = op == "gu"
        cfg = kernel.bridge_candidates(op, bucket)[name]
        if (op, cfg) in seen:
            continue
        seen.add((op, cfg))
        k = kernel.BRIDGE_SHAPES[op][1] if full_k else (256 if gu else 1280)
        case = ref._make_case(m, 512 if gu else 96, k, m)
        args = case[:6]
        if gu:
            diff = 0
            for sr in (False, True):
                h, peaks = base.wmma_swiglu(*args, 2, 1, 4, single_round=sr)
                expected = base.peak_act_quant(h, peaks)
                if not full_k:
                    bf16, _ = kernel.strix_midm_iu8_v2_swiglu_peaks(
                        *args, config=cfg, single_round=sr
                    )
                    diff += ref._diff_bytes(h, bf16)
                actual = kernel.strix_midm_iu8_v2_swiglu_quant(
                    *args, config=cfg, single_round=sr
                )
                diff += sum(
                    ref._diff_bytes(x, y) for x, y in zip(expected, actual, strict=True)
                )
        else:
            sp = 1 if op == "head" else 4
            expected = base.wmma(*args, 2, sp, 1, lds_cap_kb=0)
            actual = kernel.strix_midm_iu8_v2_w4a8(*args, config=cfg, seg_parts=sp)
            assert ref._diff_bytes(expected, ref._ref_w4a8_bf16(*case[6:], sp)) == 0
            diff = ref._diff_bytes(actual, expected)
        ref._dump_hsacos()
        print(
            f"VALUE {op}_{name}_{m} {'FAIL' if diff else 'PASS'} diff_bytes={diff}",
            flush=True,
        )
        assert diff == 0

    h = torch.randn(
        3 if full_k else 173, 19968, generator=torch.Generator().manual_seed(12)
    ).bfloat16()
    peaks = h.abs().float().amax(dim=1, keepdim=True)
    outputs = kernel.strix_midm_iu8_peak_act_quant(h.cuda(), peaks.cuda())
    ref._dump_hsacos()
    for x, y in zip(outputs, ref._act_quant_cpu(h), strict=True):
        assert ref._diff_bytes(x, y) == 0
    print("VALUE gu_quant PASS diff_bytes=0")


if __name__ == "__main__":
    _rocjitsu()
