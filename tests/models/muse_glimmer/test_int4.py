# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's fractional_q4 checkpoints: config, loading and reference math."""

import pytest
import torch
from torch.testing import assert_close

from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization import fractional_q4 as fq4
from vllm.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.platforms import current_platform

pytestmark = pytest.mark.cpu_test

SHARDS = {"q": 256, "k": 64, "v": 64}
TARGET = {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}


@pytest.fixture(autouse=True)
def _bf16(monkeypatch):
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(old)


def _tensors(n: int, k: int) -> dict[str, torch.Tensor]:
    groups = k // 256
    scale = (torch.rand(n, groups, dtype=torch.float32) + 0.1) * 1e-2
    return {
        "weight_packed": torch.randint(0, 256, (n, k // 2), dtype=torch.uint8),
        "weight_scale": scale.half(),
        "weight_offset": (-15 * torch.rand(n, groups, dtype=torch.float32)).half(),
    }


def _exact(x: torch.Tensor, t: dict[str, torch.Tensor], act: bool) -> torch.Tensor:
    """FP64 product from the checkpoint's documented formulas, one code at a time."""
    n, half = t["weight_packed"].shape
    q = torch.empty(n, 2 * half, dtype=torch.float64)
    q[:, 0::2] = (t["weight_packed"] % 16).double()
    q[:, 1::2] = (t["weight_packed"] // 16).double()
    offset = t["weight_offset"].double().repeat_interleave(256, dim=1)
    scale = t["weight_scale"].double().repeat_interleave(256, dim=1)
    weight = (q + offset) * scale
    x = x.double()
    if act:
        xs = (x.abs().amax(-1, keepdim=True) / 127).clamp(min=2.0**-24).half().double()
        x = (x / xs).round().clamp(-127, 127) * xs
    else:
        weight = weight.float().bfloat16().double()
    return x @ weight.T


def _load(layer, tensors, shards=(None,)):
    for shard, group in zip(shards, tensors, strict=True):
        for name, value in group.items():
            param = getattr(layer, name)
            param.weight_loader(param, value, *(() if shard is None else (shard,)))
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def _config(bits: int = 8) -> fq4.FractionalQ4Config:
    return fq4.FractionalQ4Config.from_config({**TARGET, "activation_bits": bits})


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_linear_matches_fp64_and_broken_weights_do_not(bits, m):
    t = _tensors(64, 1024)
    layer = ReplicatedLinear(
        1024, 64, bias=False, quant_config=_config(bits), return_bias=False,
        disable_tp=True,
    )  # fmt: skip
    _load(layer, [t])
    x = torch.randn(m, 1024) * torch.logspace(-3, 3, m, dtype=torch.float32)[:, None]
    x = x.bfloat16()
    exact = _exact(x, t, bits == 8)
    y = layer(x)
    assert y.dtype == torch.bfloat16
    # One BF16 rounding of the exact result; W4A16 sums in FP32 first.
    slack = 0 if bits == 8 else 1e-4 * exact.abs().amax()
    assert ((y.double() - exact).abs() <= exact.abs() * 2.0**-8 + slack).all()

    packed = t["weight_packed"]
    for broken in (
        {"weight_packed": (packed >> 4) | (packed << 4)},
        {"weight_offset": -t["weight_offset"]},
        {"weight_offset": t["weight_offset"].roll(1, -1)},
    ):
        wrong = _load(layer, [{**t, **broken}])(x).double()
        assert (wrong - exact).norm() > 0.1 * exact.norm()


@pytest.mark.parametrize("bits", [8, 16])
def test_one_token_strided_view(bits):
    layer = ReplicatedLinear(
        512, 32, bias=False, quant_config=_config(bits), return_bias=False,
        disable_tp=True,
    )  # fmt: skip
    _load(layer, [_tensors(32, 512)])
    columns = torch.randn(512, 3)
    view = columns.t()[1:2]
    assert not view.is_contiguous()
    assert torch.equal(layer(view), layer(columns[:, 1].clone()[None]))
    assert torch.equal(layer(columns.t()[None])[0], layer(columns.t().contiguous()))
    assert layer(view[:0]).shape == (0, 32)


def test_act_quant_edges():
    x = torch.zeros(4, 256)
    x[1, 0] = 2.0**-30  # below the smallest scale
    x[2, :4] = torch.tensor([127.0, 0.5, 1.5, -2.5])  # ties round to even
    x[3, 1] = -3.0
    codes, scale, sums = fq4.act_quant(x)
    assert scale.tolist()[:3] == [2.0**-24, 2.0**-24, 1.0]
    assert codes[:2].eq(0).all()
    assert codes[2, :4].tolist() == [127, 0, 2, -2]
    assert codes[3, 1] == -127
    assert torch.equal(sums[:, 0], codes.int().sum(-1))
    assert codes.dtype == torch.int8 and sums.dtype == torch.int32


def test_fused_projections_load_rows_in_place():
    q, k, v, gate = (_tensors(n, 512) for n in (256, 64, 64, 256))
    fused = MergedColumnParallelLinear(
        512, [256, 64, 64, 256], bias=False, quant_config=_config(), disable_tp=True
    )
    _load(fused, [q, k, v, gate], range(4))
    x = torch.randn(3, 512)
    y, _ = fused(x)
    exact = torch.cat([_exact(x, t, True) for t in (q, k, v, gate)], -1)
    assert_close(y.double(), exact, rtol=2.0**-8, atol=0)

    qkv = QKVParallelLinear(
        512, 64, 4, 1, bias=False, quant_config=_config(), disable_tp=True
    )
    _load(qkv, [q, k, v], "qkv")
    assert torch.equal(qkv(x)[0], y[:, :384])


def test_drafter_context_projection_stacks_the_kv_rows():
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    model = DFlashQwen3Model.__new__(DFlashQwen3Model)
    torch.nn.Module.__init__(model)
    model.layers = torch.nn.ModuleList()
    checkpoint = [{s: _tensors(n, 512) for s, n in SHARDS.items()} for _ in range(2)]
    for i, tensors in enumerate(checkpoint):
        layer = torch.nn.Module()
        layer.self_attn = attn = torch.nn.Module()
        attn.q_size, attn.kv_size = 256, 64
        attn.qkv_proj = QKVParallelLinear(
            512, 64, 4, 1, bias=False, quant_config=_config(16), disable_tp=True,
            prefix=f"model.layers.{i}.self_attn.qkv_proj",
        )  # fmt: skip
        _load(attn.qkv_proj, list(tensors.values()), "qkv")
        model.layers.append(layer)
    attentions = [layer.self_attn for layer in model.layers]
    proj = model._context_kv_proj = model._make_context_kv_proj(attentions)
    stream = (
        (f"layers.{i}.self_attn.{shard}_proj.{name}", value)
        for i, tensors in enumerate(checkpoint)
        for shard, group in tensors.items()
        for name, value in group.items()
    )
    assert len(list(model._tee_context_kv(stream))) == 18
    proj.quant_method.process_weights_after_loading(proj)
    x = torch.randn(3, 512)
    expected = [attn.qkv_proj(x)[0][:, 256:] for attn in attentions]
    assert torch.equal(proj(x), torch.cat(expected, -1))


def test_config_reads_the_recipe():
    from types import SimpleNamespace

    def config(architecture, **extra):
        quant = fq4.FractionalQ4Config.from_config({**TARGET, **extra})
        hf = SimpleNamespace(architectures=[architecture])
        quant.maybe_update_config("model", hf_config=hf)
        return quant

    layer = ReplicatedLinear(
        512, 32, bias=False, quant_config=_config(), disable_tp=True
    )
    for architecture, bits in (
        ("MuseGlimmerForConditionalGeneration", 8),
        ("DFlash2DraftModel", 16),
    ):
        quant = config(architecture)
        assert quant.activation_bits == bits
        method = quant.get_quant_method(layer, "model.layers.0.mlp.down_proj")
        assert method.quantize_activations == (bits == 8)
    assert config("DFlash2DraftModel", activation_bits=8).activation_bits == 8
    conv = "model.layers.52.attention_conv.kernel_projection"
    method = config("DFlash2DraftModel").get_quant_method(layer, conv)
    assert type(method).__name__ == "UnquantizedLinearMethod"
    with pytest.raises(ValueError, match="groups of 256"):
        config("MuseGlimmerForConditionalGeneration", group_size=128)


def test_vision_layers_dequantize_after_loading():
    def codes(n, k):
        packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        scale = (torch.rand(n, k // 32, dtype=torch.float32) * 1e-2).half()
        low = (-torch.rand(n, k // 32, dtype=torch.float32)).half()
        q = torch.stack((packed % 16, packed // 16), -1).view(n, -1, 32).float()
        weight = q * scale.float()[..., None] + low.float()[..., None]
        t = {"weight_packed": packed, "weight_scale": scale, "weight_min": low}
        return t, weight.view(n, k).bfloat16()

    def int8(n, k):
        q = torch.randint(-127, 128, (n, k), dtype=torch.int8)
        scale = (torch.rand(n, k // 32, dtype=torch.float32) * 1e-2).half()
        weight = q.view(n, -1, 32).float() * scale.float()[..., None]
        return {"weight": q, "weight_scale": scale}, weight.view(n, k).bfloat16()

    prefix, config = "vision_encoder.transformer.0.", _config()
    kwargs = dict(bias=False, quant_config=config, disable_tp=True)
    (q, wq), (k, wk), (v, wv) = codes(64, 64), codes(64, 64), int8(64, 64)
    qkv = QKVParallelLinear(64, 16, 4, **kwargs, prefix=prefix + "attn.qkv_proj")
    _load(qkv, [q, k, v], "qkv")
    assert torch.equal(qkv.weight, torch.cat((wq, wk, wv)))
    for name, (t, weight) in (("c_fc", codes(96, 64)), ("c_proj", int8(64, 96))):
        layer = ColumnParallelLinear(
            weight.shape[1], weight.shape[0], **kwargs, prefix=f"{prefix}mlp.{name}"
        )
        _load(layer, [t])
        assert torch.equal(layer.weight, weight)


def test_packed_gate_mapping_covers_int4_tensors():
    from vllm.models.muse_glimmer.common.model import _QKVG_MAPPER

    mapper = _QKVG_MAPPER | MuseGlimmerForCausalLM.hf_to_vllm_mapper
    for suffix in ("weight_packed", "weight_scale", "weight_offset"):
        for shard, name in enumerate(("q_proj", "k_proj", "v_proj", "gate_proj")):
            key = f"model.language_model.layers.3.self_attn.{name}.{suffix}"
            [(mapped, weight)] = mapper.apply([(key, torch.empty(0))])
            assert mapped == f"model.layers.3.self_attn.qkv_proj.{suffix}"
            assert weight.shard_id == shard


@pytest.mark.skipif(not current_platform.is_rocm(), reason="AMD kernel dispatch")
def test_kernel_dispatch(monkeypatch):
    from vllm.models.muse_glimmer.amd import int4

    calls = []

    def w4a8(qx, xs, sx, qw, ws, off):
        calls.append(tuple(qx.shape))
        return fq4.w4a8(qx, xs, sx, qw.flip(1), ws, off)

    def pack(op, qw, ws, off):
        assert op == "w4a8"
        return qw.flip(1), ws, off

    kernels = int4.Int4Kernels(
        w4a8=w4a8, pack=pack, supports=lambda op, n, k: (n, k) == (32, 512)
    )
    monkeypatch.setattr(int4, "_load_kernels", lambda arch: kernels)
    x = torch.randn(2, 512)
    outputs = []
    for switch in ("0", "1"):
        monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_KERNELS", switch)
        int4.int4_kernels.cache_clear()
        int4._select.cache_clear()
        for n in (32, 64):
            torch.manual_seed(n)
            layer = ReplicatedLinear(
                512, n, bias=False, quant_config=_config(), return_bias=False,
                disable_tp=True,
            )  # fmt: skip
            outputs.append(_load(layer, [_tensors(n, 512)])(x))
        # Off: never called. On: only for the shape it supports.
        assert calls == ([] if switch == "0" else [(2, 512)])
    int4.int4_kernels.cache_clear()
    int4._select.cache_clear()
    assert torch.equal(outputs[0], outputs[2]) and torch.equal(outputs[1], outputs[3])
