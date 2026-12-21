# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for gfx1201 lossless bf16x12 compressed target head."""

import gc

import pytest
import torch

import vllm.envs as envs


def test_gfx1201_packed_head_switch_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_ROCM_GFX1201_PACKED_HEAD", raising=False)
    assert envs.VLLM_ROCM_GFX1201_PACKED_HEAD is False
    monkeypatch.setenv("VLLM_ROCM_GFX1201_PACKED_HEAD", "1")
    assert envs.VLLM_ROCM_GFX1201_PACKED_HEAD is True
    monkeypatch.setenv("VLLM_ROCM_GFX1201_PACKED_HEAD", "0")
    assert envs.VLLM_ROCM_GFX1201_PACKED_HEAD is False


def test_gfx1201_packed_head_memory_guard(monkeypatch):
    from vllm.model_executor.layers.lossless_pack import gfx1201_head
    from vllm.utils import mem_utils

    packed_bytes = 131072 * (3072 * 3 // 2) + 131072 * (3072 // 64)
    total = 32 * (1 << 30)
    dev = torch.device("cpu")

    # Insufficient free memory -> must refuse without allocating.
    monkeypatch.setattr(mem_utils, "device_memory_info", lambda _d: (1 << 30, total))
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _d: 31 << 30)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    assert not gfx1201_head._has_memory_for_packed_head(dev, packed_bytes)

    # Sufficient available & unallocated memory -> permits packing.
    monkeypatch.setattr(mem_utils, "device_memory_info", lambda _d: (4 << 30, total))
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _d: 28 << 30)
    assert gfx1201_head._has_memory_for_packed_head(dev, packed_bytes)

    # Cached-allocator pressure relieved by empty_cache() -> permits packing.
    calls = {"empty": 0}

    def fake_mem_info(_d):
        return (4 << 30, total) if calls["empty"] else (512 << 20, total)

    def fake_empty_cache():
        calls["empty"] += 1

    monkeypatch.setattr(mem_utils, "device_memory_info", fake_mem_info)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _d: 28 << 30)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "empty_cache", fake_empty_cache)
    assert gfx1201_head._has_memory_for_packed_head(dev, packed_bytes)
    assert calls["empty"] == 1


def test_gfx1201_packed_head_live_exact_reload_and_graph(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8 import rdna
    from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_wmma import bf16_linear
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.lossless_pack import gfx1201_head
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    if not rdna._ON_GFX1201:
        pytest.skip("requires gfx1201")
    pytest.importorskip("flydsl")

    monkeypatch.setattr(rdna.envs, "VLLM_ROCM_RDNA_INVARIANT", True)
    monkeypatch.setattr(rdna.envs, "VLLM_ROCM_GFX1201_PACKED_HEAD", True)
    monkeypatch.setattr(rdna.envs, "VLLM_BATCH_INVARIANT", False)

    n, k = 131072, 3072
    gen = torch.Generator(device="cuda").manual_seed(2026)
    w_init = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    w_init.mul_(0.03)
    # Inject escapes across odd prologue/epilogue, wrap tile 23, partial rows,
    # full-escaped tile, and -0.0 non-escaped block.
    w_init[17, 128] = 0.0
    w_init[17, 0] = 0.0
    w_init[23 * 16 + 5, 2944] = 0.0
    w_init[23 * 16 + 5, 0] = 0.0
    w_init[23 * 16 + 5, 2816] = 0.0
    w_init[100, ::64] = 0.0
    w_init[103, ::128] = 0.0
    w_init[200:216, ::64] = 0.0
    w_init[300, 0:64] = -0.0

    # Construct a lightweight ParallelLMHead subclass without requiring TP init.
    class _StubHead(ParallelLMHead):
        def __init__(self, weight: torch.Tensor):
            torch.nn.Module.__init__(self)
            self.quant_method = UnquantizedLinearMethod()
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.bias = None

    head = _StubHead(w_init)
    model = torch.nn.Module()
    model.lm_head = head

    dense_ref_w = w_init.clone()
    gfx1201_head.pack_target_head(model)
    entry = gfx1201_head._lookup(head.weight)
    assert entry is not None
    assert entry.verified == frozenset({1, 2, 3, 4})

    x = torch.randn((8, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    for m in (1, 2, 3, 4, 8):
        ref = bf16_linear(x[:m], dense_ref_w, head=True)
        actual = rdna.rdna_bf16_logits(x[:m], head.weight)
        assert actual is not None and ref is not None
        assert torch.equal(actual.view(torch.int32), ref.view(torch.int32)), m

    # Capture HIP graph at M=4 and verify mutated-input NaN-poisoned replay.
    x_buf = x[:4].clone()
    _ = rdna.rdna_bf16_logits(x_buf, head.weight)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_buf = rdna.rdna_bf16_logits(x_buf, head.weight)
    assert y_buf is not None

    x_new = torch.randn((4, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    x_buf.copy_(x_new)
    y_buf.fill_(float("nan"))
    graph.replay()
    torch.accelerator.synchronize()
    ref_new = bf16_linear(x_new, dense_ref_w, head=True)
    assert not torch.isnan(y_buf).any()
    assert torch.equal(y_buf.view(torch.int32), ref_new.view(torch.int32))

    # In-place weight reload: must preserve p0, e, esc GPU addresses so the
    # already-captured HIP graph produces bit-exact updated logits without recapture.
    p0_ptr = entry.packed.p0.data_ptr()
    e_ptr = entry.packed.e.data_ptr()
    esc_ptr = entry.packed.esc.data_ptr()

    w_reload = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    w_reload.mul_(0.04)
    w_reload[::17, ::64] = 0.0
    w_reload[0:32, ::64] = 0.0
    head.weight.data.copy_(w_reload)
    dense_ref_w.copy_(w_reload)

    gfx1201_head.pack_target_head(model)
    entry2 = gfx1201_head._lookup(head.weight)
    assert entry2 is not None
    assert entry2.packed.p0.data_ptr() == p0_ptr
    assert entry2.packed.e.data_ptr() == e_ptr
    assert entry2.packed.esc.data_ptr() == esc_ptr

    y_buf.fill_(float("nan"))
    graph.replay()
    torch.accelerator.synchronize()
    ref_reload = bf16_linear(x_new, dense_ref_w, head=True)
    assert not torch.isnan(y_buf).any()
    assert torch.equal(y_buf.view(torch.int32), ref_reload.view(torch.int32))

    for m in (1, 2, 3, 4):
        ref_m = bf16_linear(x[:m], dense_ref_w, head=True)
        got_m = rdna.rdna_bf16_logits(x[:m], head.weight)
        assert torch.equal(got_m.view(torch.int32), ref_m.view(torch.int32)), m

    # Weakref cleanup on model deletion.
    key = gfx1201_head._key(head.weight)
    del entry, entry2, head, model, graph, y_buf, dense_ref_w, w_init, w_reload
    gc.collect()
    assert key not in gfx1201_head._PACKED_HEAD
