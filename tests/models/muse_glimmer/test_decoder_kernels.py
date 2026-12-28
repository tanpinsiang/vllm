# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch

from vllm.models.muse_glimmer.common.kernels import (
    apply_packed_gate,
    fused_sandwich_norm,
    fused_weightless_qk_norm_rope,
    scale_and_soft_cap,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

DTYPE = torch.bfloat16
SEED = 13


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(32, 2), (4, 1)])
@pytest.mark.parametrize("cache_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [1, 19])
def test_weightless_qk_norm_rope(
    num_q_heads: int,
    num_kv_heads: int,
    cache_dtype: torch.dtype | None,
    num_tokens: int,
) -> None:
    set_random_seed(SEED)
    q_size, kv_size = 128 * num_q_heads, 128 * num_kv_heads
    # A merged output gate leaves a gap of q_size columns between QKV rows.
    width = q_size + 2 * kv_size
    stride = width + q_size if num_q_heads == 32 else width
    qkv = torch.randn(num_tokens, stride, dtype=DTYPE, device="cuda")[:, :width]
    qkv[0, :128] = 0
    positions = torch.arange(2 * num_tokens, device="cuda")[::2]
    cache = None
    if cache_dtype is not None:
        angles = torch.randn(2 * num_tokens, 64, device="cuda")
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(cache_dtype)
    eps, scale = 1e-5, 3.87
    actual = fused_weightless_qk_norm_rope(
        qkv, positions, cache, num_q_heads, num_kv_heads, eps, scale
    )

    for is_q, src, dst in zip(
        [True, False], qkv.split([q_size, kv_size, kv_size], dim=-1)[:2], actual
    ):
        x = src.reshape(num_tokens, -1, 128).float()
        ref = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(DTYPE)
        if is_q:
            ref = ref * scale
        if cache is not None:
            cos, sin = cache[positions, None].float().chunk(2, dim=-1)
            a, b = ref.float().chunk(2, dim=-1)
            ref = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(DTYPE)
        torch.testing.assert_close(dst, ref.flatten(1), atol=0.032, rtol=0.01)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("rows", [0, 1, 19, 512])
def test_glimmer_packed_gate(rows: int) -> None:
    set_random_seed(SEED)
    x = torch.randn(rows, 4096, device="cuda", dtype=DTYPE)
    qkvg = torch.randn(rows, 8704, device="cuda", dtype=DTYPE)
    gate = qkvg[:, -4096:]
    expected = torch.sigmoid(gate) * x
    assert torch.equal(apply_packed_gate(x, gate), expected)


@pytest.mark.parametrize("scale,cap", [(1 / math.sqrt(26), 20.0), (0.3, 25.0)])
def test_scale_and_soft_cap_all_bf16_logits(scale, cap):
    bits = torch.arange(1 << 16, dtype=torch.int32, device=current_platform.device_type)
    logits = bits.to(torch.int16).view(torch.bfloat16)
    # Cover every bit pattern and a partially filled final block.
    logits = torch.cat([logits, logits[:3]])
    expected = cap * torch.tanh((logits * scale) / cap)
    actual = scale_and_soft_cap(logits, scale, cap)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_scale_and_soft_cap_preserves_fp32_head():
    logits = torch.linspace(-40, 40, 128).view(8, 16).T
    expected = 20 * torch.tanh((logits * 0.3) / 20)
    assert torch.equal(scale_and_soft_cap(logits, 0.3, 20), expected)
    assert torch.equal(scale_and_soft_cap(logits, 0.3, None), logits * 0.3)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("rows", [0, 1, 33, 512])
def test_muse_sandwich_norm(rows: int) -> None:
    def norm(t, weight, eps):
        t = t.float()
        scale = torch.rsqrt(t.square().mean(-1, keepdim=True) + eps)
        return t * scale * (1.0 + weight.float())

    set_random_seed(1064)
    width = 6656
    # Independent row strides and storage offsets, with a dense decode case.
    pad = 7 if rows == 33 else 0
    x = torch.randn(rows, width + pad, device="cuda", dtype=DTYPE)[:, :width]
    residual = torch.randn(rows, width + 2 * pad, device="cuda", dtype=DTYPE)[
        :, -width:
    ]
    if rows > 1:
        x[0].zero_()
    post, pre = torch.randn(2, width, device="cuda", dtype=DTYPE)
    actual, out = fused_sandwich_norm(x, residual, post, pre, 1e-8, 1e-5)
    added = norm(x, post, 1e-8) + residual.float()
    expected = norm(added, pre, 1e-5)
    for a, b in ((actual, expected.bfloat16()), (out, added.bfloat16())):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.is_contiguous()
        assert (a.float() - b.float()).norm() <= 0.001 * b.float().norm()


def test_fp4_decode_norm_dispatch(monkeypatch):
    from vllm.models.muse_glimmer.amd import sandwich_mxfp4_v2_flydsl as sw

    flag = "VLLM_ROCM_GLIMMER_MI355X_FP4_DECODE_NORM"
    weight = torch.empty(6656, dtype=torch.bfloat16)
    x = weight.new_empty(65, 6656)
    monkeypatch.delenv(flag, raising=False)
    assert not sw.decode_norm_enabled(x[:16], x[:16], weight, weight)
    monkeypatch.setenv(flag, "1")
    for m in range(66):
        assert sw.decode_norm_enabled(x[:m], x[:m], weight, weight) == (1 <= m <= 64)
    y = x[:32]
    odd = weight.new_empty(6657)[1:]
    assert not sw.decode_norm_enabled(y, y, weight.float(), weight)
    assert not sw.decode_norm_enabled(y, y, weight, odd)
    assert not sw.decode_norm_enabled(y, x[::2][:32], weight, weight)
    assert not sw.decode_norm_enabled(y, x[:16], weight, weight)
    assert not sw.decode_norm_enabled(y[:, :128], y[:, :128], weight, weight)


@pytest.mark.parametrize("rows", [1, 16, 32, 64])
def test_fp4_decode_norm_meta(rows):
    x = torch.empty((rows, 6656), device="meta", dtype=DTYPE)
    weight = torch.empty(6656, device="meta", dtype=DTYPE)
    normalized, residual = torch.ops.vllm.glimmer_mi355x_decode_norm(
        x, x, weight, weight, 1e-6, 1e-6
    )
    for result in (normalized, residual):
        assert result.shape == x.shape
        assert result.dtype == x.dtype
        assert result.is_contiguous()


def test_glimmer_boundary_rounding():
    from tests.models.muse_glimmer.bench_mi355x_4u_fusions import eager_norm
    from vllm.models.muse_glimmer.common.kernels import boundary_norm

    device = current_platform.device_type
    x = torch.ones(2, 128, device=device, dtype=DTYPE)
    x[1].neg_()
    post = x.new_full((128,), 2**-9)
    residual = x * (3 * 2**-10)
    final = torch.linspace(0.5, 1.5, 128, device=device).bfloat16().float()
    # The two small contributions round away separately but survive together.
    expected = eager_norm(x, post.float() + 1, 0.0)
    state = residual + expected
    assert not torch.equal(
        state, (x.float() * (post.float() + 1) + residual).bfloat16()
    )
    _, inp = boundary_norm(x, post, 0.0)
    actual, out = boundary_norm(x, post, 0.0, residual, final, 0.0)
    assert torch.equal(inp, expected)
    assert torch.equal(actual, state)
    assert torch.equal(out, eager_norm(state, final, 0.0))


def test_merge_prefix_gate_rounding():
    from vllm.v1.attention.ops.glimmer_batch_verify import _merge_prefix

    device = current_platform.device_type
    set_random_seed(SEED)
    p = torch.randn(3, 2, 4, 128, device=device)
    stats = torch.randn(3, 2, 4, 2, device=device).abs()
    counts = torch.tensor([0, 3, 4], dtype=torch.int32, device=device)
    gate = torch.randn(3, 8704, dtype=DTYPE, device=device)[:, 4608:4864]
    out = gate.new_empty(3, 256)
    expected = torch.empty_like(out)
    args = (2, 128, 256, 128, 4)
    _merge_prefix[(6,)](p, stats, counts, expected, *args, num_warps=4)
    apply_packed_gate(expected, gate, inplace=True)
    _merge_prefix[(6,)](
        p, stats, counts, out, *args, Gate=gate, GATE_STRIDE=gate.stride(0), num_warps=4
    )
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("rows", [1, 16, 32, 64, 512, 2048])
@torch.inference_mode()
def test_glimmer_boundary_model_parity(rows, monkeypatch):
    """Exercise both decoder boundaries and the draft taps without loading weights."""
    from transformers import MuseGlimmerTextConfig

    from tests.models.muse_glimmer.bench_mi355x_4u_fusions import eager_norm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.muse_glimmer.common import model

    device = "cuda" if current_platform.is_rocm() else "cpu"
    config = MuseGlimmerTextConfig()
    width = config.hidden_size
    set_random_seed(SEED)
    inputs, residual, mlp_out = torch.randn(3, rows, width, device=device).bfloat16()
    inputs.mul_(0.003)
    mlp_out.mul_(0.0001)
    seen = []

    class Attention(torch.nn.Module):
        output_gate_proj = qkv_proj = o_proj = None

        def forward(self, *, hidden_states, **kwargs):
            seen.append(hidden_states)
            return hidden_states

    class MLP(torch.nn.Module):
        allow_int4_fusion = False
        gate_up_proj = down_proj = None

        def forward(self, x, **kwargs):
            return mlp_out

    class Interior(torch.nn.Module):
        self_attn = Attention()
        input_layernorm = None

        def quantize_attn_input(self, rows):
            return False

        def forward(self, positions, hidden_states, previous, **kwargs):
            return residual, residual

    class SingleRank:
        is_first_rank = is_last_rank = True

    # Replace the GPU launches with CPU math, keeping the decoder's arguments.
    def cpu_boundary(x, weight, eps, residual=None, final_weight=None, final_eps=None):
        y = eager_norm(x, weight.float() + 1, eps)
        if residual is None:
            return x, y
        state = residual + y
        return state, eager_norm(state, final_weight, final_eps)

    def sandwich(x, r, post, pre, post_eps, pre_eps):
        state = r + eager_norm(x, post.float() + 1, post_eps)
        return eager_norm(state, pre.float() + 1, pre_eps), state

    monkeypatch.setattr(model, "MuseGlimmerAttention", lambda **kw: Attention())
    monkeypatch.setattr(model, "MuseGlimmerMLP", lambda **kw: MLP())
    monkeypatch.setattr(model, "get_pp_group", SingleRank)
    if device == "cpu":
        monkeypatch.setattr(model, "fused_sandwich_norm", sandwich)
        monkeypatch.setattr(model, "boundary_norm", cpu_boundary)
    with set_current_vllm_config(VllmConfig()):
        first, last = [
            model.MuseGlimmerDecoderLayer(config).to(device, DTYPE) for _ in range(2)
        ]
        first.input_layernorm.weight.normal_()
        last.post_feedforward_layernorm.weight.normal_()
        final = model.RMSNorm(width, eps=config.rms_norm_eps, dtype=torch.float32).to(
            device
        )
        final.weight.normal_()
    interior = Interior()
    interior.input_layernorm = last.input_layernorm

    class Decoder(model.EagleModelMixin):
        forward = model.MuseGlimmerModel.forward
        fuse_across_layers = True
        start_layer, end_layer = 0, 52
        layers = [first] + [interior] * 50 + [last]
        norm = final
        aux_hidden_state_layers = (0, 1, 52)

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    decoder = Decoder()
    original = inputs.clone()
    eager_calls = []
    first.input_layernorm.register_forward_hook(lambda *_: eager_calls.append("input"))
    final.register_forward_hook(lambda *_: eager_calls.append("final"))

    def run(fast):
        monkeypatch.setattr(model.envs, "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS", fast)
        result = decoder.forward(None, torch.arange(rows, device=device), None, inputs)
        assert isinstance(result, tuple)
        out, taps = result
        assert len(taps) == 3 and len(seen) == 2
        assert torch.equal(inputs, original) and torch.equal(taps[0], original)
        actual = [*seen, *taps, out]
        seen.clear()
        return actual

    expected = run(False)
    assert eager_calls == ["input", "final"]
    eager_calls.clear()
    actual = run(True)
    assert not eager_calls
    for x, y in zip(actual, expected, strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
