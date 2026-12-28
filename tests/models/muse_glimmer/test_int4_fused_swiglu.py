# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for gfx950 fused gate_up SwiGLU wiring and kernarg preloading."""

import inspect
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.models.muse_glimmer.amd import int4, int4_gfx950
from vllm.models.muse_glimmer.amd import kernarg_preload as kp

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("enabled", [False, True])
def test_kernarg_preload_merges_llvm_options_and_reorders_signature(
    monkeypatch, enabled
):
    monkeypatch.setattr(kp, "ENABLED", enabled)
    shared = {"slp-vectorize-once-used": False}
    launch = SimpleNamespace(compile_hints={"waves_per_eu": 2, "llvm_options": shared})

    assert kp.preload_kernargs(launch) is launch
    options = launch.compile_hints["llvm_options"]
    assert launch.compile_hints["waves_per_eu"] == 2
    assert options == (kp.OPTIONS | shared if enabled else shared)
    # Never mutate a caller's shared dict.
    assert shared == {"slp-vectorize-once-used": False}

    def kernel(a: int, b: int, c: float):
        return a, b, c

    assert kp.kernargs_first("c", "b")(kernel) is kernel
    params = inspect.signature(kernel).parameters
    assert list(params) == (["c", "b", "a"] if enabled else ["a", "b", "c"])
    assert params["c"].annotation is float
    assert kernel(a=1, b=2, c=3.0) == (1, 2, 3.0)


def test_default_switches_are_off(monkeypatch):
    monkeypatch.delenv("VLLM_ROCM_GLIMMER_FUSED_GATE_UP_SWIGLU", raising=False)
    monkeypatch.delenv("VLLM_ROCM_GLIMMER_KARG_PRELOAD", raising=False)
    assert envs.VLLM_ROCM_GLIMMER_FUSED_GATE_UP_SWIGLU is False
    assert envs.VLLM_ROCM_GLIMMER_KARG_PRELOAD is False


def test_pick_swiglu_config_covers_small_m(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_STREAM_W4A8", "0")
    for m, expected_rows in ((1, 1), (2, 4), (4, 4), (8, 8), (15, 16), (16, 16), (32, 32)):
        cfg = int4_gfx950.pick_swiglu_config(m, 39936, 6656)
        assert cfg.k == 6656
        assert cfg.rows == expected_rows
        assert cfg.ns == 1
        assert cfg.weight_cache == 0
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_STREAM_W4A8", "1")
    assert int4_gfx950.pick_swiglu_config(15, 39936, 6656).weight_cache == 2
    assert int4_gfx950.pick_swiglu_config(16, 39936, 6656).weight_cache == 2
    assert int4_gfx950.pick_swiglu_config(32, 39936, 6656).weight_cache == 0


def test_w4a8_swiglu_quant_fake_shapes():
    qx = torch.empty((15, 6656), dtype=torch.int8)
    xs = torch.empty((15,), dtype=torch.float32)
    sx = torch.empty((15, 26), dtype=torch.int32)
    qw = torch.empty((39936, 3328), dtype=torch.uint8)
    ws = torch.empty((39936, 26, 2), dtype=torch.float16)
    off = torch.empty((0,), dtype=torch.float16)
    out_qx, out_xs, out_sx = int4._w4a8_swiglu_quant_fake(qx, xs, sx, qw, ws, off)
    assert out_qx.shape == (15, 19968) and out_qx.dtype == torch.int8
    assert out_xs.shape == (15,) and out_xs.dtype == torch.float32
    assert out_sx.shape == (15, 78) and out_sx.dtype == torch.int32


def test_bind_gates_target_gate_up_only_never_drafter(monkeypatch):
    warmed = []

    def fake_w4a8(*args):
        raise NotImplementedError

    fake_w4a8.__module__ = "vllm.models.muse_glimmer.amd.int4_gfx950"

    def fake_w4a16(*args):
        raise NotImplementedError

    fake_w4a16.__module__ = "vllm.models.muse_glimmer.amd.int4_gfx950"

    def fake_pack(op, qw, ws, off):
        return qw, ws, off

    def fake_warm_swiglu(qw, ws, off):
        warmed.append((qw.shape[0], qw.shape[1] * 2))

    kernels = int4.Int4Kernels(
        w4a8=fake_w4a8,
        w4a16=fake_w4a16,
        pack=fake_pack,
        w4a8_swiglu_quant=lambda *a: a,
        warm_up_swiglu=fake_warm_swiglu,
    )
    monkeypatch.setattr(int4, "_load_kernels", lambda arch: kernels)
    monkeypatch.setattr(int4, "_warmed_shapes", set())
    monkeypatch.setattr(int4, "_warmed_swiglu_shapes", set())
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_KERNELS", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_FUSED_GATE_UP_SWIGLU", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_BF16_LARGEM", "0")
    int4.int4_kernels.cache_clear()
    int4._select.cache_clear()

    def make_layer(prefix: str, n: int, k: int) -> torch.nn.Module:
        layer = torch.nn.Module()
        layer.prefix = prefix
        layer.register_parameter(
            "weight_packed",
            torch.nn.Parameter(torch.zeros((n, k // 2), dtype=torch.uint8), False),
        )
        layer.register_parameter(
            "weight_scale",
            torch.nn.Parameter(torch.ones((n, k // 256), dtype=torch.float16), False),
        )
        layer.register_parameter(
            "weight_offset",
            torch.nn.Parameter(torch.zeros((n, k // 256), dtype=torch.float16), False),
        )
        return layer

    # Monkeypatch rocm arch lookup so bind_int4_kernels runs on CPU.
    import vllm.platforms.rocm as rocm_plat

    monkeypatch.setattr(rocm_plat, "_GCN_ARCH", "gfx950:sramecc+:xnack-", raising=False)

    gate_up = make_layer("model.layers.0.mlp.gate_up_proj", 1024, 6656)
    down = make_layer("model.layers.0.mlp.down_proj", 6656, 512)
    qkv = make_layer("model.layers.0.self_attn.qkv_proj", 1024, 6656)
    draft_gate_up = make_layer("model.layers.0.mlp.gate_up_proj", 1024, 6656)

    int4.bind_int4_kernels(gate_up, "w4a8")
    int4.bind_int4_kernels(down, "w4a8")
    int4.bind_int4_kernels(qkv, "w4a8")
    int4.bind_int4_kernels(draft_gate_up, "w4a16")

    assert gate_up.glimmer_int4_fused_swiglu is True
    assert down.glimmer_int4_fused_swiglu is False
    assert down.glimmer_int4_native_w4a8 is True
    assert qkv.glimmer_int4_fused_swiglu is False
    # Drafter is W4A16 — NEVER fused!
    assert draft_gate_up.glimmer_int4_fused_swiglu is False
    assert int4.fused_gate_up_swiglu_enabled(gate_up, down, 16) is True
    assert int4.fused_gate_up_swiglu_enabled(draft_gate_up, down, 16) is False
    assert warmed == [(1024, 6656)]

    int4.int4_kernels.cache_clear()
    int4._select.cache_clear()
