# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.models.mistral.mistral_large5.amd import mlp, rdna_decode
from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2
from vllm.models.mistral.mistral_large5.amd.moe import sigmoid_bias_routing
from vllm.models.mistral.mistral_large5.amd.mxfp4_routed_experts import (
    MistralMxfp4TritonExperts,
    _checked_weight_loader,
    _validate_pair,
    fused_mxfp4_experts,
)
from vllm.triton_utils import tl, triton


@pytest.mark.parametrize("round_clamp", [False, True])
def test_tanh_clamped_squared_relu(round_clamp):
    x = torch.linspace(-48, 48, 257).bfloat16()
    clamped = 16.0 * torch.tanh(x.float() / 16.0)
    if round_clamp:
        clamped = clamped.bfloat16()
    expected = clamped.clamp_min(0).square().bfloat16()
    torch.testing.assert_close(
        clamped_relu2(x, 16.0, round_clamp=round_clamp), expected
    )
    assert clamped_relu2(x, 16.0)[-1] < 16**2
    assert clamped_relu2(x, 16.0)[0] == 0


@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_router_bias_selects_but_does_not_weight(bias_space):
    logits = torch.tensor([[2.0, 0.0, -2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    bias = torch.tensor([0.0, 0.0, 0.6])
    weights, ids = sigmoid_bias_routing(
        logits,
        logits,
        2,
        True,
        router_biases=bias,
        bias_space=bias_space,
        routed_scale=2.5,
        is_padding=torch.tensor([False, False, True]),
    )
    expected = torch.tensor([[0, 1 if bias_space == "logit" else 2], [2, 0]])
    torch.testing.assert_close(ids[:2].long(), expected)
    scores = logits[:2].sigmoid().gather(-1, expected)
    torch.testing.assert_close(weights[:2], 2.5 * scores / scores.sum(-1, keepdim=True))
    assert ids[-1].tolist() == [-1, -1]
    assert weights[-1].tolist() == [0.0, 0.0]


@pytest.mark.skipif(not rdna_decode.GFX950, reason="requires gfx950")
@pytest.mark.parametrize("shape", [(4, 2048), (3, 384)])
def test_gfx950_mxfp8_relu2_matches_separate_quantization(shape):
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.mistral.mistral_large5.amd.mlp import _quantized_relu2

    torch.manual_seed(42)
    x = torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 10
    x[0, :32] = 0
    expected, scale = mxfp8_e4m3_quantize(clamped_relu2(x, 16.0))
    got = _quantized_relu2(x, 16.0)
    assert torch.equal(got.data.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(got.scale, scale)


@pytest.mark.parametrize("tp", [2, 4])
def test_packed_tp_slices_keep_weight_and_scale_aligned(tp):
    # Use the same non-gated checkpoint loader routines as the AMD quant method.
    h, full_i = 96, 384
    local_i = full_i // tp
    loader = SimpleNamespace(
        moe_config=SimpleNamespace(
            is_act_and_mul=False, moe_parallel_config=SimpleNamespace(tp_size=tp)
        ),
        _get_hidden_dim=RoutedExperts._get_hidden_dim,
        _narrow_expert_data_for_padding=lambda dst, src, **kw: dst,
    )
    for rank in range(tp):
        i = slice(rank * local_i, (rank + 1) * local_i)
        for packing in (2, 32):
            w1 = (
                torch.arange(full_i * (h // packing)).view(full_i, h // packing)
                + 29 * (torch.arange(full_i)[:, None] // local_i)
            ).to(torch.uint8)
            w2 = (
                torch.arange(h * (full_i // packing), dtype=torch.int64)
                .view(h, full_i // packing)
                .to(torch.uint8)
            )
            local_w1 = torch.zeros_like(w1[:local_i])
            local_w2 = torch.zeros_like(w2[:, : local_i // packing])
            RoutedExperts._load_w13(loader, local_w1, 0, "w1", w1, rank)
            RoutedExperts._load_w2(loader, local_w2, 1, w2, rank)
            torch.testing.assert_close(local_w1, w1[i])
            torch.testing.assert_close(
                local_w2, w2[:, i.start // packing : i.stop // packing]
            )


def test_mxfp4_rejects_mismatched_scale_blocks():
    w = torch.zeros((2, 96, 48), dtype=torch.uint8)
    s = torch.zeros((2, 96, 3), dtype=torch.uint8)
    _validate_pair(w, s, 2, 96, 96)
    with pytest.raises(ValueError, match="E8M0"):
        _validate_pair(w, s[:, :, :2].contiguous(), 2, 96, 96)


@pytest.mark.parametrize("tp", [2, 4])
def test_shared_mlp_tp_shard_outputs_sum_to_dense(monkeypatch, tp):
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(4, 8, generator=rng)
    w1 = torch.randn(12, 8, generator=rng)
    w2 = torch.randn(8, 12, generator=rng)

    class Linear(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = weight

        def forward(self, x):
            return x @ self.weight.T, None

    def row_parallel(*args, reduce_results, **kwargs):
        assert not reduce_results
        return Linear(w2.chunk(tp, dim=1)[rank])

    monkeypatch.setattr(mlp, "RowParallelLinear", row_parallel)
    out = torch.zeros_like(x)
    for rank in range(tp):
        monkeypatch.setattr(
            mlp,
            "ColumnParallelLinear",
            lambda *a, r=rank, **kw: Linear(w1.chunk(tp)[r]),
        )
        shared = mlp.ClampedReLU2FeedForward(
            hidden_size=8,
            intermediate_size=12,
            clamp_scale=16.0,
            quant_config=None,
            prefix="shared_experts",
            reduce_results=False,
        )
        out += shared(x)
    expected = clamped_relu2(x @ w1.T, 16.0) @ w2.T
    torch.testing.assert_close(out, expected)


def test_packed_loader_keeps_e8m0_codes_and_rejects_short_scale():
    class Loader:
        def copy(self, param, src, name, shard, expert, *, return_success):
            del name, shard, expert
            torch.testing.assert_close(src, expected)
            return return_success

    base = Loader()
    load = _checked_weight_loader(base.copy, tp_size=4, packed=True)
    param = torch.empty(1, 96, 3, dtype=torch.uint8)
    expected = (120 + torch.arange(12, dtype=torch.uint8)).repeat(96, 1)
    scale = expected.view(torch.float8_e8m0fnu)
    assert load(param, scale, "w2_weight_scale", "w2", 0, return_success=True)
    with pytest.raises(ValueError, match="expected"):
        load(param, scale[:, :-1], "w2_weight_scale", "w2", 0)
    with pytest.raises(ValueError, match="torch.uint8"):
        load(param, scale.float(), "w2_weight_scale", "w2", 0)


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("tokens", [3, 40, 41, 73, 160, 161, 1024, 4096])
def test_native_mxfp4_gfx950_matches_tp_sharded_reference(tp, tokens):
    if not MistralMxfp4TritonExperts._supports_current_device():
        pytest.skip("native MXFP4 experts require ROCm gfx950")

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )

    torch.manual_seed(42)
    device = "cuda"
    e, h, full_i = 4, 96, 384  # local I=192/96; exercise masked K tails.
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    ids = torch.arange(2 * tokens, device=device, dtype=torch.int32).view(-1, 2) % e
    ids[-1] = -1
    weights = torch.tensor([0.75, 0.25], device=device).expand(tokens, -1).clone()
    weights[-1] = 0.0
    # Independent random low/high nibbles and independent scales per expert,
    # row and K block catch layout errors and accidental w1/w2 scale swaps.
    w1 = torch.randint(0, 256, (e, full_i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, full_i // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(119, 124, (e, full_i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(119, 124, (e, h, full_i // 32), dtype=torch.uint8, device=device)

    def qdq(a):
        return dequant_mxfp8_to_bf16(*mxfp8_e4m3_quantize(a)).float()

    x_qdq = qdq(x)
    tp_actual, tp_expected = [], []
    for rank in range(tp):
        start, stop = rank * (full_i // tp), (rank + 1) * (full_i // tp)
        q1 = w1[:, start:stop, :].contiguous()
        a1 = s1[:, start:stop, :].contiguous()
        q2 = w2[:, :, start // 2 : stop // 2].contiguous()
        a2 = s2[:, :, start // 32 : stop // 32].contiguous()
        actual = fused_mxfp4_experts(x, q1, a1, q2, a2, ids, weights, 16.0)
        if tokens >= 1024:
            # Compare prefill tiles to the same routes in decode-sized chunks.
            chunks = [
                fused_mxfp4_experts(a, q1, a1, q2, a2, routes, p, 16.0)
                for a, routes, p in zip(
                    x.split(128), ids.split(128), weights.split(128), strict=True
                )
            ]
            torch.testing.assert_close(actual, torch.cat(chunks), rtol=0, atol=0)
            continue
        dense1 = dequantize_mxfp4_e8m0(q1, a1, torch.bfloat16).float()
        dense2 = dequantize_mxfp4_e8m0(q2, a2, torch.bfloat16).float()
        mapped = ids.clamp_min(0).long()
        intermediate = torch.einsum("mh,mkih->mki", x_qdq, dense1[mapped]).bfloat16()
        act = clamped_relu2(intermediate, 16.0, round_clamp=True)
        act = qdq(act.flatten(0, 1)).reshape_as(act)
        expected = (
            (torch.einsum("mki,mkhi->mkh", act, dense2[mapped]) * weights[..., None])
            .sum(dim=1)
            .bfloat16()
        )
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.005)
        assert actual[-1].count_nonzero() == 0
        tp_actual.append(actual)
        tp_expected.append(expected)
    if tp_actual:
        torch.testing.assert_close(
            sum(tp_actual), sum(tp_expected), rtol=0.03, atol=0.01
        )


@pytest.fixture(scope="module")
def rdna():
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm.platforms.rocm import on_gfx1151, on_rdna4

    if not (on_gfx1151() or on_rdna4()):
        pytest.skip("requires gfx1151 or gfx120x")


@pytest.mark.parametrize("bias_space", ["score", "logit"])
def test_tp2_route(monkeypatch, bias_space):
    from vllm.models.mistral.mistral_large5.amd import moe

    torch.manual_seed(208)
    route = partial(
        sigmoid_bias_routing,
        router_biases=torch.zeros(512),
        routed_scale=1.25,
        bias_space=bias_space,
    )
    for rows in (24, 511, 512, 513, 4096, 4097):
        x = torch.randn(rows, 512).bfloat16()
        x[0].zero_()  # tied logits
        pad = torch.arange(rows) % 37 == 2
        pad[-1] = True
        monkeypatch.setattr(moe, "get_moe_padding_mask", lambda n, pad=pad: pad[:n])

        def gate(t):
            return t.float(), None

        expected = route(x, x.float(), 10, True, is_padding=pad)
        gathered = torch.cat((expected[0].view(torch.int32), expected[1]), dim=1)
        for rank in range(2):
            monkeypatch.setattr(
                moe, "get_tensor_model_parallel_rank", lambda rank=rank: rank
            )
            sent = []

            def gather(t, dim, sent=sent, gathered=gathered):
                assert dim == 0 and t.is_contiguous() and t.dtype == torch.int32
                sent.append(t)
                return gathered

            monkeypatch.setattr(moe, "tensor_model_parallel_all_gather", gather)
            actual = moe._tp2_route(x, x, 10, True, gate=gate, route=route)
            for a, b in zip(actual, expected, strict=True):
                assert a.is_contiguous() and torch.equal(
                    a.view(torch.int32), b.view(torch.int32)
                )
            if 512 <= rows <= 4096:
                (part,) = sent
                n = (rows + 1) // 2
                ref = gathered[rank * n : (rank + 1) * n]
                assert part.shape == (n, 20)
                assert torch.equal(part[: len(ref)], ref)
            else:
                assert not sent


@pytest.mark.skipif(not rdna_decode.GFX1201, reason="requires gfx1201")
def test_nano_router_matches_single_token():
    from vllm.model_executor.layers.fused_moe.router.gate_linear import (
        fp32_router_gemm_dispatch_impl as router,
    )

    torch.manual_seed(150)
    x = torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 3072, device="cuda", dtype=torch.float32)
    expected = torch.cat([router(row, w, False) for row in x.split(1)])
    for rows in (2, 3, 4, 8, 24, 48, 92, 4096):
        batch = x.repeat((rows + 3) // 4, 1)[:rows]
        assert torch.equal(router(batch, w, False)[:4], expected[:rows])


@pytest.fixture(scope="module", params=[2048, 4096])
def nano_experts(rdna, request):
    return _nano_experts(request.param)


def _nano_experts(intermediate):
    torch.manual_seed(42)

    def packed(n, k):
        w = torch.randint(256, (512, n, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.randint(119, 124, (512, n, k // 32), dtype=torch.uint8, device="cuda")
        return w, s

    return *packed(intermediate, 768), *packed(768, intermediate)


@pytest.mark.skipif(not rdna_decode.GFX950, reason="requires gfx950")
@pytest.mark.parametrize("intermediate", [2048, 4096])
def test_gfx950_shuffled_experts_decode_and_prefill(intermediate):
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd.mxfp4_routed_experts_flydsl import (
        preshuffle_expert_weights,
    )

    raw = _nano_experts(intermediate)
    shuffled = preshuffle_expert_weights(*raw)
    for tokens in (1, 4, 32, 160, 161, 1024):
        x = torch.randn(tokens, 768, dtype=torch.bfloat16, device="cuda")
        ids = torch.rand(tokens, 512, device="cuda").topk(10).indices.int()
        weights = torch.rand(tokens, 10, device="cuda").softmax(-1)
        out = torch.empty_like(x)

        run = partial(
            fused_mxfp4_experts,
            x,
            *shuffled,
            ids,
            weights,
            16.0,
            output=out,
            shuffled=True,
        )
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for skewed in (False, True):
            if skewed:
                ids[:] = torch.arange(10, device="cuda")
                ids[-1] = -1
                x.neg_()
            out.fill_(float("nan"))
            graph.replay()
            ref = fused_mxfp4_experts(x, *raw, ids, weights, 16.0)
            assert torch.equal(out, ref)
            saved = out.clone()
            out.zero_()
            graph.replay()
            assert torch.equal(out, saved)


@pytest.mark.skipif(not rdna_decode.GFX950, reason="requires gfx950")
def test_gfx950_small_expert_scales():
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd.mxfp4_routed_experts_flydsl import (
        preshuffle_expert_weights,
    )

    # W1 produces 2**-59. Squaring it puts amax / 448 in the FP32
    # subnormal range, where E8M0 code 0 would overflow the FP8 conversion.
    w1, s1, w2, s2 = _nano_experts(2048)
    w1.zero_()
    w1[:, :, 0] = 2
    s1.fill_(68)
    w2.fill_(0x22)
    s2.fill_(127)
    raw = w1, s1, w2, s2
    shuffled = preshuffle_expert_weights(*raw)
    for tokens in (4, 32):
        x = torch.ones(tokens, 768, device="cuda", dtype=torch.bfloat16)
        ids = torch.arange(10, device="cuda", dtype=torch.int32).repeat(tokens, 1)
        weights = torch.full(ids.shape, 0.1, device="cuda", dtype=torch.float32)
        ref = fused_mxfp4_experts(x, *raw, ids, weights, 16.0)
        out = fused_mxfp4_experts(x, *shuffled, ids, weights, 16.0, shuffled=True)
        assert torch.equal(out, ref)


@triton.jit(do_not_specialize=["m"])
def _dense_wmma_gate(x, w, out, m, N: tl.constexpr, K: tl.constexpr):
    # One wave per tile. Keep the FP32 accumulator before the gate's BF16 cast.
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 16 + tl.arange(0, 16)
    acc = tl.zeros((16, 16), tl.float32)
    for start in range(0, K, 16):
        k = start + tl.arange(0, 16)
        a = tl.load(x + rows[:, None] * K + k[None, :], rows[:, None] < m, 0)
        b = tl.load(w + cols[:, None] * K + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(out + rows[:, None] * N + cols[None, :], acc, rows[:, None] < m)


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 8, 16, 24, 33, 48, 49, 256, 1024, 2048])
def test_rdna_nano_mxfp4_experts(nano_experts, tokens):
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import (
        GFX1151,
        GFX1201,
        _flydsl_decode,
        rdna_mxfp4_experts,
    )

    torch.manual_seed(123)
    w1, s1, w2, s2 = nano_experts
    hidden = torch.randn(tokens, 3072, dtype=torch.bfloat16, device="cuda")
    proj = torch.randn(768, 3072, dtype=torch.bfloat16, device="cuda")
    # Inputs are multiples of 2**-6 and the smallest weight step is 2**-9.
    x = (hidden @ proj.T).round() / 64
    # Exercise sparse IDs across the entire table and multiple blocks per expert.
    pool = torch.linspace(0, 511, 23, dtype=torch.int32)
    ids = pool[torch.rand(tokens, pool.numel()).topk(10).indices]
    ids[0, -1] = -1
    weights = torch.rand(tokens, 10, device="cuda").softmax(-1)
    actual = torch.empty_like(x)
    rdna_mxfp4_experts(x, w1, s1, w2, s2, ids.cuda(), weights, 16.0, output=actual)

    grouped = (
        GFX1201 or (GFX1151 and w1.shape[1] == 4096)
    ) and _flydsl_decode() is not None
    grouped_wmma = (
        grouped and tokens >= 5 and ((GFX1201 and w1.shape[1] == 2048) or GFX1151)
    )
    # Dequantize one routed expert at a time to bound reference memory.
    ref = torch.zeros(tokens, 10, 768, device="cuda")
    for e in pool.tolist():
        rows, slots = torch.where(ids == e)
        if not rows.numel():
            continue
        up = dequantize_mxfp4_e8m0(w1[e], s1[e], torch.float32)
        down = dequantize_mxfp4_e8m0(w2[e], s2[e], torch.float32)
        a = x[rows]
        gate = a.float() @ up.T
        if grouped_wmma or tokens > (48 if grouped else 16):
            # Bound WMMA error by half a product step. Only use its rounding
            # for FP32 gates exactly halfway between adjacent BF16 values.
            m, n = gate.shape
            wmma = torch.empty_like(gate)
            _dense_wmma_gate[(triton.cdiv(m, 16), n // 16)](
                a, up.bfloat16(), wmma, m, n, a.shape[1], num_warps=1
            )
            torch.testing.assert_close(wmma, gate, rtol=0, atol=2**-16)
            halfway = (gate.view(torch.int32) & 0xFFFF) == 0x8000
            gate = torch.where(halfway, wmma, gate)
        act = clamped_relu2(gate.bfloat16(), 16.0, round_clamp=True)
        ref[rows, slots] = act.float() @ down.T
    expected = (ref * weights[..., None]).sum(1).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.001)


def test_rdna_grouped_experts_replay(nano_experts):
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import (
        GFX1151,
        GFX1201,
        _flydsl_decode,
        rdna_mxfp4_experts,
    )

    if (
        not (GFX1201 or (GFX1151 and nano_experts[0].shape[1] == 4096))
        or _flydsl_decode() is None
    ):
        pytest.skip("requires grouped FlyDSL")
    torch.manual_seed(42)
    x = torch.randn(16, 768, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(16, 10, device="cuda").softmax(-1)
    ids = torch.arange(160, device="cuda", dtype=torch.int32).view(16, 10)

    def run(rows):
        return rdna_mxfp4_experts(
            x[rows], *nano_experts, ids[rows], weights[rows], 16.0
        )

    run(slice(0, 2))
    run(slice(None))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(slice(None))
    for shared in (0, 5, 10):
        ids[:, :shared] = torch.arange(shared, device="cuda")
        ids[-1].fill_(-1)
        graph.replay()
        # Compare equal reduction orders within the WMMA dispatch range.
        chunk = 8 if GFX1151 or nano_experts[0].shape[1] == 2048 else 1
        ref = torch.cat([run(slice(i, i + chunk)) for i in range(0, 16, chunk)])
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.skipif(not rdna_decode.GFX1151, reason="requires gfx1151")
def test_gfx1151_short_prefill_dispatch(nano_experts):
    if nano_experts[0].shape[1] != 4096:
        pytest.skip("requires full-width weights")
    pytest.importorskip("flydsl")
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4_flydsl_gfx1151 import (
        supports_gfx1151_batch_moe,
    )
    from vllm.models.mistral.mistral_large5.amd.sparse_mqa import SparseMQAMetadata

    x = torch.empty(32, 768, dtype=torch.bfloat16, device="cuda")
    ids = torch.empty(32, 10, dtype=torch.int32, device="cuda")
    weights = torch.empty_like(ids, dtype=torch.float32)
    for requests in (1, 16):
        starts = torch.arange(0, 33, 32 // requests, device="cuda")
        md = SparseMQAMetadata(32, ids, ids, ids, ids, starts)
        ctx = ForwardContext({}, {"attn": md}, {})
        with override_forward_context(ctx):
            assert supports_gfx1151_batch_moe(x, *nano_experts, ids, weights, 16.0) == (
                requests > 1
            )


@pytest.mark.skipif(not rdna_decode.GFX1151, reason="requires gfx1151")
def test_gfx1151_batch_experts_invariant(nano_experts, monkeypatch):
    if nano_experts[0].shape[1] != 4096:
        pytest.skip("requires full-width weights")
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4 as rdna

    def unexpected(*args, **kwargs):
        pytest.fail("expected grouped WMMA")

    monkeypatch.setattr(rdna, "_decode_matmul", unexpected)
    torch.manual_seed(42)
    x = torch.randn(48, 768, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(48, 10, device="cuda").softmax(-1)
    ids = torch.arange(480, device="cuda", dtype=torch.int32).view(48, 10)
    # Hot experts span three row tiles. Keep sparse and padded routes too.
    ids[:, :5] = torch.arange(507, 512, device="cuda")
    ids[0].fill_(-1)
    ids[1, -1] = -1

    def run(rows):
        out = rdna.rdna_mxfp4_experts(
            x[rows], *nano_experts, ids[rows], weights[rows], 16.0
        )
        return out.view(torch.int16)

    expected = run(slice(None))
    assert not expected[0].count_nonzero()
    for m in range(5, 49):
        rows = torch.randperm(m, device="cuda")
        assert torch.equal(run(rows), expected[rows]), m


@pytest.mark.skipif(not rdna_decode.GFX1201, reason="requires gfx1201")
def test_rdna4_grouped_wmma_hot_experts(nano_experts, monkeypatch):
    if nano_experts[0].shape[1] != 2048:
        pytest.skip("requires TP2 weights")
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4 as rdna

    def unexpected(*args, **kwargs):
        pytest.fail("expected grouped WMMA")

    monkeypatch.setattr(rdna, "_decode_matmul", unexpected)
    torch.manual_seed(42)
    x = torch.randn(48, 768, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(10, device="cuda", dtype=torch.int32).repeat(48, 1)
    weights = torch.rand(48, 10, device="cuda").softmax(-1)
    ids[-1].fill_(-1)

    def run(rows):
        return rdna.rdna_mxfp4_experts(
            x[rows], *nano_experts, ids[rows], weights[rows], 16.0
        )

    expected = torch.cat([run(slice(i, i + 8)) for i in range(0, 48, 8)])
    assert not expected[-1].count_nonzero()
    for m in (5, 12, 17, 24, 33, 48):
        torch.testing.assert_close(run(slice(m)), expected[:m], rtol=0, atol=0)


@pytest.mark.skipif(not rdna_decode.GFX1151, reason="requires gfx1151")
def test_rdna_prefill_replay(nano_experts, monkeypatch):
    """Compare graph replay on new routes with the original Triton path."""
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4 as rdna

    backend = rdna._flydsl_prefill()
    assert backend is not None
    launches = []

    def record(fn):
        def checked(*args):
            assert fn(*args)
            launches.append(fn.__name__)
            return True

        monkeypatch.setattr(backend, fn.__name__, checked)

    record(backend.flydsl_prefill_matmul)
    record(backend.flydsl_sum_top10)
    torch.manual_seed(42)
    tokens = 131
    x = torch.randn(tokens, 768, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(512, (tokens, 10), device="cuda", dtype=torch.int32)
    weights = torch.rand(tokens, 10, device="cuda").softmax(-1)
    args = (x, *nano_experts, ids, weights, 10.0)
    out = torch.empty_like(x)
    assert rdna.rdna_mxfp4_experts(*args, output=out) is out
    assert launches == ["flydsl_prefill_matmul"] * 2 + ["flydsl_sum_top10"]
    flat = torch.empty_like(out).view(-1)
    assert rdna.rdna_mxfp4_experts(*args, output=flat) is flat
    assert torch.equal(flat, out.flatten())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rdna.rdna_mxfp4_experts(*args, output=out)
    monkeypatch.setattr(rdna, "_flydsl_prefill", lambda: None)
    for shared in (0, 5, 10):
        ids[:, :shared] = torch.arange(shared, device="cuda")
        ids[-1].fill_(-1)
        x.normal_()
        out.fill_(float("nan"))
        graph.replay()
        expected = rdna.rdna_mxfp4_experts(*args)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not rdna_decode.GFX1151, reason="requires gfx1151")
def test_rdna_prefill_fallbacks(monkeypatch):
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4_prefill as p

    assert p.flydsl_prefill_block_size(4096, 768, 768, 4096) == 64
    assert p.flydsl_prefill_block_size(4096, 736, 736, 4096) is None
    assert p.flydsl_prefill_block_size(4032, 768, 768, 4032) is None

    def check(blocks, clamp):
        def empty(*shape, dtype=torch.int32):
            return torch.empty(shape, device="meta", dtype=dtype)

        return p.flydsl_prefill_matmul(
            empty(64, 768, dtype=torch.bfloat16),
            empty(512, 4096, 384, dtype=torch.uint8),
            empty(512, 4096, 24, dtype=torch.uint8),
            empty(640, 4096, dtype=torch.bfloat16),
            empty(64, 10),
            empty(64, 10, dtype=torch.float32),
            empty(blocks * 64),
            empty(blocks),
            empty(1),
            clamp,
            False,
        )

    assert not check(65536, 10.0)
    assert not check(512, 0.0)
    monkeypatch.setattr(p, "_MAX_BUF_BYTES", 1)
    assert not check(512, 10.0)


@pytest.mark.parametrize("tokens", [1, 17, 49])
def test_rdna_routed_activation_rounds_before_square(rdna, tokens):
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import rdna_mxfp4_experts

    # Two identity projections isolate the fused activation, including K tails.
    x = torch.linspace(-48, 48, tokens * 96, device="cuda").view(tokens, 96).bfloat16()
    eye = torch.eye(96, device="cuda").to(torch.uint8) * 2
    w = (eye[:, ::2] | (eye[:, 1::2] << 4)).unsqueeze(0)
    scale = torch.full((1, 96, 3), 127, dtype=torch.uint8, device="cuda")
    ids = torch.zeros((tokens, 1), dtype=torch.int32, device="cuda")
    weights = torch.ones_like(ids, dtype=torch.float32)
    actual = rdna_mxfp4_experts(x, w, scale, w, scale, ids, weights, 16.0)
    expected = clamped_relu2(x, 16.0, round_clamp=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not rdna_decode.USE_FUSED_DECODE, reason="requires fused ROCm decode"
)
@pytest.mark.parametrize("tokens", [1, 4, 16, 128])
def test_expert_sum_matches_torch(tokens):
    from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import reduce_experts

    torch.manual_seed(123)
    down = torch.randn(tokens, 10, 768, device="cuda")
    out = torch.empty(tokens, 768, device="cuda", dtype=torch.bfloat16)
    reduce_experts(down, torch.empty_like(out), 10, out, fuse=True)
    torch.testing.assert_close(out, down.sum(1).bfloat16(), rtol=0, atol=0)


@pytest.mark.skipif(
    not rdna_decode.USE_FUSED_DECODE, reason="requires fused ROCm decode"
)
def test_nano_router():
    from vllm.model_executor.layers.fused_moe.router.gate_linear import (
        fp32_router_gemm_dispatch_impl,
    )

    torch.manual_seed(123)
    x = torch.randn(4, 3072, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(512, 3072, device="cuda") * 0.01
    logits = fp32_router_gemm_dispatch_impl(x, w, False)
    torch.testing.assert_close(
        logits, (x.double() @ w.double().T).float(), rtol=1e-5, atol=3e-6
    )
    logits[1].zero_()
    bias = torch.zeros(512, device="cuda")
    bias[20] = 1
    pad = torch.tensor([False, False, False, True], device="cuda")
    weights, ids = sigmoid_bias_routing(
        x,
        logits,
        10,
        True,
        router_biases=bias,
        routed_scale=2.5,
        bias_space="score",
        is_padding=pad,
    )
    scores = logits.sigmoid()
    ref = torch.argsort(scores + bias, descending=True, stable=True)[:, :10]
    selected = scores.gather(-1, ref)
    expected = selected / selected.sum(-1, keepdim=True) * 2.5
    torch.testing.assert_close(ids, ref.int().masked_fill(pad[:, None], -1))
    torch.testing.assert_close(weights, expected.masked_fill(pad[:, None], 0))


@pytest.mark.skipif(not rdna_decode.GFX950, reason="requires gfx950")
def test_gfx950_router_sigmoid_rounding():
    # Inputs where the ROCm expf lowering differs by one rounding step.
    bits = torch.tensor(
        [
            -1057322722,
            -1049295672,
            -1046547310,
            -1041471980,
            -1041047142,
            -1037836694,
            -1036477472,
            -1034269725,
            -1033609889,
            -1032407015,
            -1030610709,
            -1030096057,
            -1029826866,
            -1028701240,
        ],
        device="cuda",
        dtype=torch.int32,
    )
    logits = torch.full((len(bits), 512), -100.0, device="cuda")
    logits[:, 10:12] = bits.view(torch.float32)[:, None]
    weights, ids = rdna_decode.route(
        logits, logits.new_zeros(512), None, 1.0, sigmoid=True, normalize=False
    )
    scores = logits.sigmoid()
    ref = scores.argsort(descending=True, stable=True)[:, :10]
    assert torch.equal(ids, ref.int())
    assert torch.equal(weights, scores.gather(1, ref))


@pytest.mark.skipif(not rdna_decode.GFX1151, reason="requires gfx1151")
def test_nano_padded_router_matches_sequential_decode():
    from vllm.model_executor.layers.fused_moe.router.gate_linear import (
        fp32_router_gemm_dispatch_impl,
    )
    from vllm.model_executor.layers.utils import maybe_pad_weight_avoid_cache_aliasing

    torch.manual_seed(123)
    x = torch.randn(4, 3072, dtype=torch.bfloat16, device="cuda")
    w = maybe_pad_weight_avoid_cache_aliasing(torch.randn(512, 3072, device="cuda"))
    expected = torch.cat(
        [fp32_router_gemm_dispatch_impl(row, w, False) for row in x.split(1)]
    )
    for n in (2, 3, 4):
        actual = fp32_router_gemm_dispatch_impl(x[:n], w, False)
        assert torch.equal(actual, expected[:n])


def test_gfx1201_expert_prefill(nano_experts, monkeypatch):
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4 as ops

    if not ops.GFX1201 or nano_experts[0].shape[1] != 2048:
        pytest.skip("requires gfx1201 TP2")
    pytest.importorskip("flydsl")
    torch.manual_seed(44)
    impl = ops._gfx1201_prefill()
    assert impl is not None
    called = []
    mm = impl.flydsl_prefill_matmul

    def record(*args):
        ok = mm(*args)
        called.append(ok)
        return ok

    monkeypatch.setattr(impl, "flydsl_prefill_matmul", record)
    x = (torch.randint(-32, 33, (4096, 768), device="cuda") / 64).bfloat16()
    ids = torch.randint(0, 512, (4096, 10), device="cuda", dtype=torch.int32)
    ids[0, -1] = -1
    weights = torch.rand(4096, 10, device="cuda").softmax(-1)

    def run(m):
        return ops.rdna_mxfp4_experts(x[:m], *nano_experts, ids[:m], weights[:m], 16.0)

    run(48)
    assert called == []
    small = run(64)
    actual = run(4096)
    assert called == [True, True] * 2
    strided = x[:64].T.contiguous().T
    result = ops.rdna_mxfp4_experts(
        strided, *nano_experts, ids[:64], weights[:64], 16.0
    )
    assert result.stride() == strided.stride()
    assert torch.equal(result, small)
    monkeypatch.setattr(ops, "_gfx1201_prefill", lambda: None)
    assert torch.equal(small, run(64))
    assert torch.equal(actual, run(4096))


@pytest.mark.skipif(not rdna_decode.GFX1201, reason="requires gfx1201")
def test_gfx1201_tp2_invariant_experts(monkeypatch):
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4 as ops

    monkeypatch.setattr(rdna_decode, "INVARIANT", True)
    experts = _nano_experts(2048)
    x = torch.randn(256, 768, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(256, 512, device="cuda").topk(10).indices.int()
    ids[1:35] = ids[0].clone()
    weights = torch.rand(256, 10, device="cuda").softmax(-1)

    def run(m):
        return ops.rdna_mxfp4_experts(x[:m], *experts, ids[:m], weights[:m], 16.0)

    ref = run(256)
    for m in (1, 4, 8, 12, 24, 48, 49, 64):
        assert torch.equal(run(m).view(torch.int16), ref[:m].view(torch.int16)), m
    monkeypatch.setattr(ops, "_gfx1201_prefill", lambda: None)
    assert torch.equal(run(256), ref)


@pytest.mark.skipif(not rdna_decode.GFX1151, reason="requires gfx1151")
@torch.inference_mode()
def test_gfx1151_sorted_prefill_with_decode_copy(monkeypatch):
    """K-major W2 is decode-only. Both prefill routes use row-major weights."""
    pytest.importorskip("flydsl")
    from vllm import envs
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4 as ops
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4_zskip_gfx1151 as zskip

    weights = _nano_experts(4096)
    decode = zskip.repack_w2_k_major(*weights[2:])
    zskip_fn = zskip.rdna_mxfp4_experts_zskip_gfx1151
    sorted_fn = ops._flydsl_prefill_sorted()
    assert sorted_fn is not None
    calls = []

    def record_zskip(*args, **kwargs):
        calls.append("decode")
        return zskip_fn(*args, **kwargs)

    def record_sorted(*args, **kwargs):
        calls.append("sorted")
        result = sorted_fn(*args, **kwargs)
        assert result is not None
        return result

    monkeypatch.setattr(zskip, "rdna_mxfp4_experts_zskip_gfx1151", record_zskip)
    monkeypatch.setattr(ops, "_flydsl_prefill_sorted", lambda: record_sorted)
    x = torch.randn(8192, 768, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 512, (8192, 10), device="cuda", dtype=torch.int32)
    probs = torch.rand(8192, 10, device="cuda").softmax(-1)
    ids[0].fill_(-1)
    ids[1, 1::2] = -1

    def run(m, sorted_prefill):
        monkeypatch.setattr(envs, "VLLM_ROCM_RDNA_SORTED_PREFILL", sorted_prefill)
        args = x[:m], *weights, ids[:m], probs[:m], 16.0
        out = torch.empty_like(x[:m])
        calls.clear()
        assert ops.rdna_mxfp4_experts(*args, output=out, decode_w2=decode) is out
        expected = ["sorted"] if sorted_prefill and m >= 2560 else []
        assert calls == (["decode"] if m <= 48 else expected)
        return out

    for m in (1, 4, 48):
        ref = zskip_fn(x[:m], *weights[:2], *decode, ids[:m], probs[:m], 16.0)
        assert torch.equal(run(m, True).view(torch.int16), ref.view(torch.int16))

    for m in (49, 2559, 2560, 2561, 8192):
        monkeypatch.setattr(envs, "VLLM_ROCM_RDNA_SORTED_PREFILL", False)
        ref = ops.rdna_mxfp4_experts(x[:m], *weights, ids[:m], probs[:m], 16.0)
        for enabled in (False, True):
            out = run(m, enabled)
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = run(8192, True)
    for masked in (True, False):
        x.normal_()
        if masked:
            ids.fill_(-1)
        else:
            ids.random_(0, 512)
        replay.fill_(float("nan"))
        graph.replay()
        assert torch.equal(replay.view(torch.int16), run(8192, False).view(torch.int16))
