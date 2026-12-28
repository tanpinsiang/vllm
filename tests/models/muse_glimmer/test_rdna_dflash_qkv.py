# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of ROCm DFlash2 query fusion dispatch, KV side effects and A/B oracle."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.models.muse_glimmer import bench_rdna_dflash_qkv as bench
from vllm import envs
from vllm.model_executor.models import qwen3_dflash as d
from vllm.models.muse_glimmer import amd

FLAG = "VLLM_ROCM_GLIMMER_RDNA_DRAFTER_FUSED_QKNORM_ROPE_KV"
CDNA_FLAG = "VLLM_ROCM_GLIMMER_CDNA_DRAFTER_FUSED_QKNORM_ROPE_KV"


def bare(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


@pytest.fixture
def layer(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(
        d,
        "current_platform",
        SimpleNamespace(
            is_rocm=lambda: True, is_cuda=lambda: False, is_cpu=lambda: False
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        SimpleNamespace(
            on_gfx950=lambda: False,
            on_gfx1100=lambda: False,
            on_gfx1151=lambda: False,
            on_gfx1201=lambda: True,
        ),
    )
    a = bare(d.DFlashQwen3Attention)
    a.head_dim, a.num_heads, a.num_kv_heads = 128, 32, 8
    a.q_size, a.kv_size = 4096, 1024
    a.cache_block_size = 32
    a.v_scale = None
    a.attn = Mock(
        layer_name="draft",
        head_size=128,
        kv_cache_dtype="auto",
        kv_cache=torch.empty(0),
        kv_sharing_target_layer_name=None,
        attn_type=d.AttentionType.DECODER,
    )
    a.attn.attn_backend.get_name.return_value = "ROCM_RDNA_ATTN"
    a.attn.impl.dcp_world_size = 1
    a.rotary_emb = bare(d.RotaryEmbedding)
    a.rotary_emb.is_neox_style = True
    a.rotary_emb.head_size = a.rotary_emb.rotary_dim = 128
    a.rotary_emb.cos_sin_cache = torch.ones(16, 128, dtype=torch.bfloat16)
    a.q_norm, a.k_norm = bare(d.RMSNorm), bare(d.RMSNorm)
    for norm in (a.q_norm, a.k_norm):
        norm.has_weight = True
        norm.variance_epsilon = bench.EPS
        norm.weight = nn.Parameter(torch.ones(128, dtype=torch.bfloat16))
    return a


def test_opt_in(layer, monkeypatch):
    monkeypatch.delenv(FLAG)
    assert FLAG in envs.environment_variables and not getattr(envs, FLAG)
    assert not layer.can_fuse_qknorm_rope_kv_insert()
    monkeypatch.setenv(FLAG, "1")
    for n in (32, 16):
        layer.num_heads, layer.num_kv_heads = n, n // 4
        assert layer.can_fuse_qknorm_rope_kv_insert()
    layer.attn.attn_backend.get_name.return_value = "FLASHINFER"
    assert not layer.can_fuse_qknorm_rope_kv_insert()
    monkeypatch.setattr(d, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    assert layer.can_fuse_qknorm_rope_kv_insert()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("attn.kv_cache_dtype", "fp8"),
        ("attn.kv_sharing_target_layer_name", "target"),
        ("attn.impl.dcp_world_size", 2),
        ("num_kv_heads", 2),
        ("rotary_emb.rotary_dim", 64),
        ("rotary_emb.is_neox_style", False),
        ("v_scale", 2.0),
        ("q_norm.has_weight", False),
        ("k_norm.variance_epsilon", 1e-5),
        ("rotary_emb.cos_sin_cache", torch.ones(16, 128)),
    ],
)
def test_guard(layer, name, value):
    parts = name.split(".")
    obj = layer
    for key in parts[:-1]:
        obj = getattr(obj, key)
    setattr(obj, parts[-1], value)
    assert not layer.can_fuse_qknorm_rope_kv_insert()


def test_cdna_dispatch(layer, monkeypatch):
    layer.attn.attn_backend.get_name.return_value = "TRITON_ATTN"
    monkeypatch.setenv(CDNA_FLAG, "1")
    assert not layer.can_fuse_qknorm_rope_kv_insert()
    monkeypatch.setattr(sys.modules["vllm.platforms.rocm"], "on_gfx950", lambda: True)
    monkeypatch.setenv(CDNA_FLAG, "0")
    assert not layer.can_fuse_qknorm_rope_kv_insert()
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.setenv(CDNA_FLAG, "1")
    assert layer.can_fuse_qknorm_rope_kv_insert()
    layer.cache_block_size = 48
    assert not layer.can_fuse_qknorm_rope_kv_insert()
    layer.cache_block_size = 64
    layer.attn.kv_cache_dtype = "fp8"
    assert not layer.can_fuse_qknorm_rope_kv_insert()


@pytest.mark.parametrize("page_size", [16, 32, 48, 64, 128])
def test_rdna_drafter_dispatch_uses_live_page_size(layer, monkeypatch, page_size):
    supported = page_size in (16, 32, 64)
    # Weights load before KV binding. The configured size and live page can differ.
    layer.fuse_qknorm_rope_kv_insert = layer.can_fuse_qknorm_rope_kv_insert()
    assert layer.fuse_qknorm_rope_kv_insert
    layer.attn.kv_cache = torch.empty(1, 8, page_size, 256, dtype=torch.bfloat16)
    x = torch.ones(1, 6144, dtype=torch.bfloat16)
    q, k, v = x.split((4096, 1024, 1024), dim=-1)
    layer.qkv_proj = Mock(return_value=(x, None))
    layer.o_proj = Mock(return_value=(q, None))
    layer.q_norm.forward = lambda x: x
    layer.k_norm.forward = lambda x: x
    layer.rotary_emb.forward = lambda _positions, q, k: (q, k)
    monkeypatch.setattr(torch.ops.vllm, "dflash_qknorm_rope_kv_insert", lambda *_: q)

    layer(torch.arange(1), x)
    assert layer.can_fuse_qknorm_rope_kv_insert() == supported
    _, forwarded_k, forwarded_v = layer.attn.call_args.args
    if supported:
        assert forwarded_k is forwarded_v is None
    else:
        torch.testing.assert_close(forwarded_k, k)
        torch.testing.assert_close(forwarded_v, v)


@pytest.mark.parametrize("cdna", [True, False])
def test_dynamic_slots_and_warmup(layer, monkeypatch, cdna):
    if cdna:
        monkeypatch.setenv(FLAG, "0")
        monkeypatch.setenv(CDNA_FLAG, "1")
        monkeypatch.setattr(
            sys.modules["vllm.platforms.rocm"], "on_gfx950", lambda: True
        )
        layer.attn.attn_backend.get_name.return_value = "TRITON_ATTN"
    fake = Mock()
    monkeypatch.setattr(amd, "dflash_qknorm_rope_kv_flydsl", fake, raising=False)
    model = bare(d.DFlashQwen3Model)
    model.layers = [SimpleNamespace(self_attn=layer)]
    model._build_context_kv_buffers = Mock()
    x = torch.randn(3, 6144, dtype=torch.bfloat16)
    q = x[:, :4096].contiguous()
    layer.qkv_proj = Mock(return_value=(x, None), bias=None)
    layer.o_proj = Mock(return_value=(q, None))
    layer.attn.return_value = q
    fake.insert.return_value = q
    model._build_fused_kv_buffers()
    assert model._fused_context_kv_writer is None
    fake.warmup.assert_called_once()
    kv = torch.empty(1, 8, 16, 256, dtype=x.dtype)
    context = Mock()
    monkeypatch.setattr(d, "get_attention_context", context)
    monkeypatch.setattr(
        torch.ops.vllm, "dflash_qknorm_rope_kv_insert", d.dflash_qknorm_rope_kv_insert
    )
    for slots in (None, torch.tensor([2, 4, -1]), torch.tensor([3, -1, 7])):
        context.return_value = (None, layer.attn, kv, slots)
        assert layer(torch.arange(3), x) is q
        assert fake.insert.call_args.args[5] is slots
        assert fake.insert.call_args.args[6] is kv
        layer.attn.assert_called_with(q, None, None)


@pytest.mark.parametrize("h", [16, 32])
@pytest.mark.parametrize("m", bench.ROWS)
@pytest.mark.parametrize("page", [16, 32, 64])
def test_bench_stock(monkeypatch, h, m, page):
    from vllm.kernels import vllm_c
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash as tr

    def norm(out, x, w, eps):
        assert x.is_contiguous() and x.ndim == 2
        a = x.float()
        out.copy_(a * (a.square().mean(-1, True) + eps).rsqrt() * w.float())

    def rotate(pos, q, k, dim, tab, neox):
        assert neox and dim == 128
        c, s = tab[pos].float().unsqueeze(1).chunk(2, -1)
        for a in (q, k):
            v = a.view(m, -1, dim)
            x, y = v.float().chunk(2, -1)
            v.copy_(torch.cat((x * c - y * s, y * c + x * s), dim=-1))

    def write(k, v, kc, vc, slots, dtype, ks, vs):
        mask = slots >= 0
        idx = slots[mask]
        kc[idx // page, idx % page] = k[mask]
        vc[idx // page, idx % page] = v[mask]

    monkeypatch.setattr(vllm_c, "IS_ROCM", True)
    monkeypatch.setattr(d.ops, "rotary_embedding", rotate)
    monkeypatch.setattr(torch.ops._C, "rms_norm", norm, raising=False)
    monkeypatch.setattr(tr, "triton_reshape_and_cache_flash", write)
    x = torch.randn(m, (h + h // 2) * 128).bfloat16()
    w = torch.ones(128, dtype=x.dtype)
    tab = torch.ones(m, 128, dtype=x.dtype)
    tab[:, 64:] = 0
    slots = torch.randperm(6 * page)[:m]
    slots[1::4] = -1
    kv = x.new_full((6, h // 4, page, 256), -5)
    if page == 32:
        kv = kv.transpose(1, 2).contiguous().transpose(1, 2)
    q = bench.stock(x, w, w, tab, torch.arange(m), slots, kv, h, torch.ones(()))

    def ref(t):
        a = t.view(m, -1, 128).double()
        return (a * (a.square().mean(-1, True) + bench.EPS).rsqrt()).bfloat16()

    q0, k0, v = x.split((h * 128, h * 32, h * 32), -1)
    assert bench.difference(q, ref(q0).flatten(1))["ulp"] <= 1
    expected = torch.full_like(kv, -5)
    valid = slots >= 0
    ids = slots[valid]
    # Compare TritonAttentionImpl's split view with the FlyDSL byte addresses.
    sb, sh, st = (2 * s for s in kv.stride()[:3])
    shift = page.bit_length() - 1
    base = (ids >> shift) * sb + (ids & (page - 1)) * st
    offset = base[:, None] + torch.arange(h // 4) * sh
    data = torch.cat([ref(k0), v.view(m, -1, 128)], -1)[valid]
    flat = expected.as_strided((expected.numel(),), (1,))
    flat[offset[..., None] // 2 + torch.arange(256)] = data
    assert bench.difference(kv, expected)["ulp"] <= 1
