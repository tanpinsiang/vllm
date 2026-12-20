# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused tests for the ROCm Mistral 5 Gated DeltaProduct path."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.models.mistral.mistral_large5.amd import gdp
from vllm.platforms import current_platform

needs_rocm = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="requires ROCm Triton kernels"
)


@pytest.mark.parametrize("lower_bound", [None, -20.0])
def test_log_decay_fp32(lower_bound: float | None) -> None:
    logits = torch.tensor([[-15.0, 100.0], [1.0, 0.1]], dtype=torch.bfloat16)
    a_log = torch.tensor([0.3, 0.5])
    dt_bias = torch.tensor([-1.0, -0.5])
    expected = -a_log.exp() * F.softplus(logits.float() + dt_bias)
    if lower_bound is not None:
        expected = expected.clamp_min(lower_bound)
    torch.testing.assert_close(
        gdp.compute_log_decay(a_log, logits, dt_bias, lower_bound), expected
    )


@pytest.mark.parametrize("dim_first", [False, True])
def test_state_shape_with_mtp_history(
    monkeypatch: pytest.MonkeyPatch, dim_first: bool
) -> None:
    monkeypatch.setattr(gdp, "is_conv_state_dim_first", lambda: dim_first)
    config = SimpleNamespace(
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_householder=3,
        linear_conv_kernel_dim=4,
    )
    shape = gdp.MistralGDPAttention.state_shape(config, tp_size=4, num_spec=3)
    assert shape == ((1792, 6) if dim_first else (6, 1792), (4, 64, 128))
    cache = SimpleNamespace(mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto")
    assert gdp.MistralGDPAttention.state_dtype(torch.bfloat16, cache) == (
        torch.bfloat16,
        torch.float32,
    )


def _inputs(
    tokens: int, updates: int, qk_heads: int, v_heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Slices from a single projection give the non-dense token strides used
    # by the model. The real Mistral 5 key and value head dimensions are 128/64.
    device = "cuda"
    columns = [qk_heads * 128, qk_heads * updates * 128, v_heads * updates * 64]
    packed = torch.randn(tokens, sum(columns) + 32, dtype=torch.bfloat16, device=device)
    q, k, v, _ = packed.split([*columns, 32], dim=-1)
    logits = torch.randn(tokens, v_heads * (1 + updates), device=device)
    decay, beta = logits.split([v_heads, v_heads * updates], dim=-1)
    return (
        q.unflatten(-1, (qk_heads, 128)),
        k.unflatten(-1, (qk_heads, updates, 128)),
        v.unflatten(-1, (v_heads, updates, 64)),
        -0.4 * F.softplus(decay),
        beta.unflatten(-1, (v_heads, updates)).sigmoid(),
    )


def _reference_window(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct FP32 Householder recurrence, including each token's snapshot."""
    state = initial_state.float()
    if not q.size(0):
        return state.new_empty(0, *v.shape[1::2]), state.new_empty(0, *state.shape)
    heads_per_qk = v.size(1) // q.size(1)
    q, k = [
        (
            x.float() * (x.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        ).repeat_interleave(heads_per_qk, dim=1)
        for x in (q, k)
    ]
    outputs, states = [], []
    for t in range(q.size(0)):
        state = state * g[t, :, None, None].exp()
        for u in range(k.size(2)):
            key = k[t, :, u, None, :]
            residual = v[t, :, u].float() - (state * key).sum(-1)
            state = state + (residual * beta[t, :, u, None])[:, :, None] * key
        states.append(state)
        outputs.append((state * q[t, :, None, :]).sum(-1) * q.size(-1) ** -0.5)
    return torch.stack(outputs), torch.stack(states)


@needs_rocm
@pytest.mark.parametrize(("updates", "qk_heads"), [(1, 2), (3, 1), (3, 2)])
@torch.inference_mode()
def test_prefill_packed_householder(updates: int, qk_heads: int) -> None:
    # Includes an empty sequence and an expanded sequence crossing a FLA chunk.
    offsets = [0, 5, 5, 72]
    inputs = _inputs(offsets[-1], updates, qk_heads, v_heads=2)
    initial_state = 0.05 * torch.randn(3, 2, 64, 128, device="cuda")
    output, final = gdp.gated_delta_net_prefill(
        *inputs,
        initial_state,
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
    )

    ref_output, ref_state = [], []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        out, snapshots = _reference_window(
            *(x[start:end] for x in inputs), initial_state[i]
        )
        ref_output.append(out)
        ref_state.append(snapshots[-1] if end > start else initial_state[i])
    torch.testing.assert_close(
        output.float(), torch.cat(ref_output), atol=3e-3, rtol=2e-2
    )
    torch.testing.assert_close(final, torch.stack(ref_state), atol=5e-3, rtol=3e-2)


@pytest.mark.skipif(not gdp.rdna_decode.GFX950, reason="requires gfx950")
@torch.inference_mode()
def test_gfx950_compact_prefill_strided_slots():
    """A block table column can have a stride of one speculative window."""
    torch.manual_seed(42)
    h, tokens = 12, 69
    dim = h * (128 + 384 + 192)
    options = dict(dtype=torch.bfloat16, device="cuda")
    x = torch.randn(tokens, dim + 64, **options)[:, :dim]
    w = torch.randn(dim, 4, **options)
    state = torch.randn(6, 6, dim, **options).transpose(1, 2)
    ref_state = state.clone()
    slots = torch.tensor(
        [[2, 1, 4, 5], [3, 4, 1, 2]], device="cuda", dtype=torch.int32
    )[:, 0]
    starts = torch.tensor([0, 2, tokens], device="cuda", dtype=torch.int32)
    has = torch.tensor([True, True], device="cuda")
    ref = gdp.causal_conv1d_fn(
        x.T, w, None, ref_state, starts, slots.contiguous(), has
    ).T
    q, k, v = gdp.gdp_conv_prep(
        x,
        w,
        state,
        slots,
        has,
        starts,
        num_k_heads=h,
        num_v_heads=h,
        updates=3,
        k_dim=128,
        v_dim=64,
    )
    assert torch.equal(state, ref_state)
    q0, k0, v0 = ref.split([h * 128, h * 384, h * 192], -1)
    g = -torch.rand(tokens, h, device="cuda")
    beta = torch.rand(tokens, h, 3, device="cuda")
    initial = torch.randn(2, h, 64, 128, device="cuda")
    expected, final = gdp.gated_delta_net_prefill(
        q0.view(tokens, h, 128),
        k0.view(tokens, h, 3, 128),
        v0.view(tokens, h, 3, 64),
        g,
        beta,
        initial,
        starts,
    )
    output = torch.empty_like(expected, memory_format=torch.contiguous_format)
    new_state = gdp.gated_delta_net_prefill_compact(
        q, k, v, g, beta, initial, starts, 3, output
    )
    # Stock FLA may autotune a different K reduction tile.
    torch.testing.assert_close(output, expected, rtol=2**-7, atol=4e-6)
    assert torch.equal(new_state, final)


@needs_rocm
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("speculative", [False, True])
@torch.inference_mode()
def test_decode_updates_padded_pool(
    state_dtype: torch.dtype, speculative: bool
) -> None:
    offsets = [0, 3, 5, 5] if speculative else [0, 1, 2, 2]
    rows = [[1, 4, 5], [2, 3, 6], [0, 0, 0]] if speculative else [[1], [2], [0]]
    accepted = [2, 3, 1] if speculative else None
    tokens = offsets[-1] + 2
    inputs = _inputs(tokens, updates=3, qk_heads=1, v_heads=2)
    # Simulate page padding: the pool rows are separated by an unused interval.
    backing = 0.05 * torch.randn(16, 2, 64, 128, device="cuda", dtype=state_dtype)
    original = backing.clone()
    pool = backing[::2]
    output = gdp.gated_delta_net_decode(
        *inputs,
        pool,
        torch.tensor(rows, device="cuda", dtype=torch.int32),
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
        None
        if accepted is None
        else torch.tensor(accepted, device="cuda", dtype=torch.int32),
    )

    expected = original.clone()
    expected_output = torch.zeros_like(output.float())
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        read_slot = rows[i][0 if accepted is None else accepted[i] - 1]
        out, snapshots = _reference_window(
            *(x[start:end] for x in inputs), original[2 * read_slot]
        )
        expected_output[start:end] = out
        for j, snapshot in enumerate(snapshots):
            expected[2 * rows[i][j]] = snapshot.to(state_dtype)
    torch.testing.assert_close(output.float(), expected_output, atol=8e-4, rtol=4e-3)
    torch.testing.assert_close(backing, expected, atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(backing[1::2], original[1::2], atol=0, rtol=0)
    torch.testing.assert_close(backing[0], original[0], atol=0, rtol=0)


@pytest.mark.skipif(
    not gdp.rdna_decode.USE_FUSED_DECODE, reason="requires fused ROCm decode"
)
@pytest.mark.parametrize(
    "spec",
    [None, "rdna"]
    + (["gfx950"] if gdp.rdna_decode.GFX950 else [])
    + (["gfx1151"] if gdp.rdna_decode.GFX1151 else []),
)
def test_fused_decode_step(spec):
    torch.manual_seed(123)
    h = 12 if spec == "gfx950" else 24
    tokens = {None: 3, "rdna": 6, "gfx950": 8, "gfx1151": 48}[spec]
    columns = [h * 128, h * 384, h * 192]
    qkv = torch.randn(tokens, sum(columns), device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split(columns, dim=-1)
    gates = torch.randn(tokens, 4 * h, device="cuda", dtype=torch.bfloat16)
    a_log, bias = torch.randn(2, h, device="cuda")
    state = 0.05 * torch.randn(max(18, 2 * tokens), h, 64, 128, device="cuda")
    if spec == "gfx1151":
        slots = [[i + 1, i + 2, i + 3] for i in range(0, 45, 3)] + [[0, 0, 0]]
        starts = list(range(0, 46, 3)) + [45]
        accepted = torch.tensor([1, 2, 3, 1] * 4, device="cuda", dtype=torch.int32)
    elif spec == "gfx950":
        slots = [[4, 1, 6, 2], [3, 7, 8, 5], [0, 0, 0, 0]]
        starts = [0, 4, 6, 6]
        accepted = torch.tensor([3, 2, 1], device="cuda", dtype=torch.int32)
    elif spec == "rdna":
        slots = [[1, 4, 5], [2, 3, 6], [0, 0, 0]]
        starts = [0, 3, 5, 5]
        accepted = torch.tensor([2, 3, 1], device="cuda", dtype=torch.int32)
    else:
        slots = [[2], [1], [0]]
        starts = [0, 1, 2, 2]
        accepted = None
    slots = torch.tensor(slots, device="cuda", dtype=torch.int32)
    starts = torch.tensor(starts, device="cuda", dtype=torch.int32)
    ref_state = state.clone()
    ref = gdp.gated_delta_net_decode(
        q.view(tokens, h, 128),
        k.view(tokens, h, 3, 128),
        v.view(tokens, h, 3, 64),
        gdp.compute_log_decay(a_log, gates[:, :h], bias, None),
        gates[:, h:].float().sigmoid().view(tokens, h, 3),
        ref_state[::2],
        slots,
        starts,
        accepted,
    )
    out = torch.empty_like(ref)
    gdp.rdna_decode.gdp_step(
        qkv, gates, a_log, bias, state[::2], slots, out, starts, accepted
    )
    torch.testing.assert_close(state, ref_state, rtol=1e-6, atol=3e-7)
    torch.testing.assert_close(
        out, ref, rtol=2**-7 if spec == "gfx1151" else 0, atol=4e-6
    )
    assert out[-1].count_nonzero() == 0
    torch.testing.assert_close(state[:2], ref_state[:2], rtol=0, atol=0)


@pytest.mark.skipif(not gdp.rdna_decode.GFX1151, reason="requires gfx1151")
@torch.inference_mode()
def test_prefill_pack_gfx1151(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gdp, "_flydsl_chunk", lambda: None)
    pytest.importorskip("flydsl")
    from vllm.third_party.flash_linear_attention.ops.l2norm import (
        USE_DEFAULT_FLA_NORM,
        l2norm_fwd,
    )

    if USE_DEFAULT_FLA_NORM:
        pytest.skip("requires FLA l2norm_fwd_kernel2")
    torch.manual_seed(42)
    pack = gdp._flydsl_pack_qkv()
    assert pack is not None
    inputs = _inputs(513, 3, 24, 24)
    q, k, v = inputs[:3]
    q[3].zero_()
    k[4].fill_(1e-5)
    assert pack(q[..., :64], k, v) is None
    packed = pack(q, k, v)
    assert packed is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = pack(q, k, v)
    assert replay is not None
    for candidate in (packed, replay):
        if candidate is replay:
            q.normal_()
            k.normal_()
            v.normal_()
            graph.replay()
        eq, ek, ev, _, _ = gdp._expand_householder_updates(*inputs)
        for x, y in zip(candidate, (l2norm_fwd(eq), l2norm_fwd(ek), ev)):
            assert torch.equal(x.view(torch.int16), y.view(torch.int16))

    state = torch.randn(3, 24, 64, 128, device="cuda") * 0.05
    offsets = torch.tensor([0, 5, 5, 513], device="cuda", dtype=torch.int32)
    result = gdp.gated_delta_net_prefill(*inputs, state, offsets)
    monkeypatch.setattr(gdp, "_flydsl_pack_qkv", lambda: None)
    ref = gdp.gated_delta_net_prefill(*inputs, state, offsets)
    for x, y in zip(result, ref):
        assert torch.equal(x.view(torch.int16), y.view(torch.int16))


@pytest.mark.skipif(not gdp.rdna_decode.GFX1151, reason="requires gfx1151")
@torch.inference_mode()
def test_rdna_chunk_prefill(monkeypatch):
    pytest.importorskip("flydsl")
    torch.manual_seed(20)
    inputs = _inputs(513, 3, 24, 24)
    state = torch.randn(3, 24, 64, 128, device="cuda") * 0.05
    cu = torch.tensor([0, 17, 17, 513], device="cuda", dtype=torch.int32)
    args = (*inputs, state, cu)
    assert gdp._can_chunk(*args)
    assert not gdp._can_chunk(*_inputs(513, 3, 12, 24), state, cu)
    chunk = gdp._flydsl_chunk()
    assert chunk is not None
    ref = chunk(*args)
    actual = gdp.gated_delta_net_prefill(*args)
    for x, y in zip(actual, ref):
        assert torch.equal(x, y)
    assert torch.equal(actual[1][1], state[1])
    monkeypatch.setattr(gdp, "_flydsl_chunk", lambda: None)
    old = gdp.gated_delta_net_prefill(*args)
    for x, y in zip(actual, old):
        assert (x.float() - y.float()).norm() < 0.01 * y.float().norm()


@pytest.mark.skipif(not gdp.rdna_decode.GFX1201, reason="requires gfx1201")
@torch.inference_mode()
def test_gfx1201_chunk_prefill(monkeypatch):
    pytest.importorskip("flydsl")
    torch.manual_seed(20)
    inputs = _inputs(513, 3, 12, 12)
    state = torch.randn(3, 12, 64, 128, device="cuda") * 0.05
    cu = torch.tensor([0, 17, 17, 513], device="cuda", dtype=torch.int32)
    args = (*inputs, state, cu)
    assert gdp._can_chunk(*args)
    chunk = gdp._gfx1201_flydsl_chunk()
    assert chunk is not None
    ref = chunk(*args)
    actual = gdp.gated_delta_net_prefill(*args)
    for x, y in zip(actual, ref):
        assert torch.equal(x, y)
    assert torch.equal(actual[1][1], state[1])
    monkeypatch.setattr(gdp, "_gfx1201_flydsl_chunk", lambda: None)
    old = gdp.gated_delta_net_prefill(*args)
    for x, y in zip(actual, old):
        assert (x.float() - y.float()).norm() < 0.01 * y.float().norm()


@pytest.mark.skipif(not gdp.rdna_decode.GFX1151, reason="requires gfx1151")
@pytest.mark.parametrize("tokens,history", [(256, 3), (513, 6), (1915, 6), (8192, 3)])
@torch.inference_mode()
def test_gfx1151_conv_prefill(tokens, history):
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd.rdna_gdp_chunk import (
        try_gdp_conv_prefill,
    )

    torch.manual_seed(42)
    h, dim = 24, 16896
    options = dict(dtype=torch.bfloat16, device="cuda")
    w = torch.randn(dim, 4, **options)
    conv = torch.randn(8, history, dim, **options).transpose(1, 2)
    if history == 6:
        conv = conv.contiguous()
    ssm = torch.randn(8, h, 64, 128, device="cuda")
    ref_conv, ref_ssm = conv.clone(), ssm.clone()
    # MTP3 can leave a singleton with a stride of four in the block table.
    offsets = [0, tokens] if tokens == 1915 else [0, 2, tokens]
    starts = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 1, 3, 0], [3, 0, 2, 1]], device="cuda", dtype=torch.int32)
    slots = table[: len(offsets) - 1, 0]
    out = torch.empty(tokens, h, 64, **options)
    for continuation in (False, True):
        x = torch.randn(tokens, 18432, **options)[:, :dim]
        g = -torch.rand(tokens, h, device="cuda")
        beta = torch.rand(tokens, h, 3, device="cuda")
        has = torch.tensor([True, continuation], device="cuda")[-slots.numel() :]
        ref = gdp.causal_conv1d_fn(
            x.T, w, None, ref_conv[::2], starts, slots.contiguous(), has
        ).T
        q, k, v = ref.split((h * 128, h * 384, h * 192), dim=-1)
        initial = ref_ssm[::2][slots]
        initial.masked_fill_(~has[:, None, None, None], 0)
        expected, final = gdp.gated_delta_net_prefill(
            q.view(tokens, h, 128),
            k.view(tokens, h, 3, 128),
            v.view(tokens, h, 3, 64),
            g,
            beta,
            initial,
            starts,
        )
        ref_ssm[::2][slots] = final
        assert try_gdp_conv_prefill(
            x, w, conv[::2], g, beta, ssm[::2], slots, has, starts, out
        )
        assert torch.equal(out, expected)
        assert torch.equal(conv, ref_conv)
        assert torch.equal(ssm, ref_ssm)
