# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 or gfx120x packed MXFP8 linear and BF16 output projection."""

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    RdnaMxfp8LinearKernel,
    init_mxfp8_linear_kernel,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_gemv
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.triton_utils import tl, triton

pytestmark = pytest.mark.skipif(
    not RdnaMxfp8LinearKernel.is_supported()[0], reason="requires gfx1151 or gfx120x"
)


def _linear(weight, scales, panels=False):
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    with set_current_vllm_config(
        VllmConfig(additional_config={"rdna_mxfp8_panels": panels})
    ):
        kernel = init_mxfp8_linear_kernel(weight_shape=weight.shape)
        kernel.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.float8_e4m3fn
    return layer, kernel


@triton.jit(do_not_specialize=["m"])
def _dense_wmma(
    x,
    w,
    out,
    m,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    STAGGER: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 16 + tl.arange(0, 16)
    split = tl.program_id(2)
    acc = tl.zeros((16, 16), tl.float32)
    BLOCKS: tl.constexpr = K // SPLITS // BK
    for i in range(BLOCKS):
        if STAGGER:
            start = (tl.program_id(1) % STAGGER) * (BLOCKS // STAGGER)
            block = (start + i) % BLOCKS + split * BLOCKS
        else:
            block = i * SPLITS + split
        k = block * BK + tl.arange(0, BK)
        a = tl.load(x + rows[:, None] * K + k[None, :], rows[:, None] < m, 0)
        b = tl.load(w + cols[:, None] * K + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        out + (split * m + rows[:, None]) * N + cols[None, :], acc, rows[:, None] < m
    )


def _uses_flydsl_order(device, m, n, k):
    from vllm.model_executor.kernels.linear.mxfp8 import rdna

    # Fixed-order projections bypass the per-row warm-up cache.
    key = (device, n, k, None, False)
    return rdna._fixed_wmma(n, k, False) or m in rdna._WMMA_ROWS.get(key, ())


def _wmma_reference(x, dense):
    # WMMA rounds differently from scalar FP32. Preserve the kernel's K order
    # while multiplying independently dequantized BF16 weights.
    from vllm.model_executor.kernels.linear.mxfp8 import rdna

    n, k = dense.shape
    m = x.numel() // k
    if _uses_flydsl_order(x.device, m, n, k):
        from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import _select_config

        _, stagger, _, splits = _select_config(m, n, k, False)
        bk = 128
    elif not rdna._use_skinny_gemm(m, n, k, head=False):
        return F.linear(x, dense)
    else:
        bk = 128 if m <= 16 else 64
        stagger, splits = (0, 8) if n == 512 else (k // bk, 1)
    partial = x.new_empty((splits, *x.shape[:-1], n), dtype=torch.float32)
    _dense_wmma[(triton.cdiv(m, 16), n // 16, splits)](
        x.contiguous(), dense, partial, m, n, k, splits, stagger, bk, num_warps=1
    )
    # FlyDSL adds its splits in order. Triton uses torch.sum.
    return (sum(partial) if stagger else partial.sum(0)).bfloat16()


def test_rdna_mxfp8_decode_codes():
    # Select a single column to isolate dequantization from reduction order.
    exponents = [0, 1, 2, 3, 110, 127, 245, 254]
    n, k = len(exponents) * 256, 3072
    q = torch.zeros(n, k, device="cuda", dtype=torch.uint8)
    q[:, 0] = torch.arange(n, device="cuda").to(torch.uint8)
    s = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
    s[:, 0] = torch.tensor(exponents, device="cuda").repeat_interleave(256)
    w = q.view(torch.float8_e4m3fn)
    x = torch.zeros(1, k, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 1
    expected = dequant_mxfp8_to_bf16(w, s)
    actual = rdna_gemv(x, w, s)[0]
    torch.testing.assert_close(actual, expected[:, 0], atol=0, rtol=0, equal_nan=True)

    from vllm.platforms.rocm import on_rdna4

    if on_rdna4():
        from vllm.model_executor.kernels.linear.mxfp8.rdna import (
            _BLOCK_K,
            _expand_weights,
        )

        expanded = torch.empty_like(expected)
        _expand_weights[(q.numel() // _BLOCK_K,)](q, s, expanded, _BLOCK_K)
        torch.testing.assert_close(expanded, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("k", [2048, 3072, 4096, 6144, 12288])
def test_rdna_mxfp8_linear(k):
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201

    torch.manual_seed(42)
    # Binary fractions with small integer numerators keep every possible
    # partial sum exact in FP32. Require identical BF16 rounding, including bias.
    n = 512
    w = torch.randint(-15, 16, (n, k), device="cuda") / 8
    w = w.to(torch.float8_e4m3fn)
    s = torch.randint(124, 128, (n, k // 32), device="cuda", dtype=torch.uint8)
    expanded = dequant_mxfp8_to_bf16(w, s)
    layer, kernel = _linear(w, s)
    x = (torch.randint(-8, 9, (48, k + 1), device="cuda") / 8).bfloat16()
    bias = (torch.randint(-8, 9, (n,), device="cuda") / 8).bfloat16()
    # Avoid device GEMM rounding in the reference at BF16 halfway points.
    reference = F.linear(x[:, :k].double(), expanded.double())
    for m in (0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 33, 48):
        a = x[None, :m, :k]
        b = bias if m % 2 else None
        actual = kernel.apply_weights(layer, a, b)
        if m and (m <= 16 or on_gfx1201()):
            y = reference[None, :m]
            expected = (y if b is None else y + b).bfloat16()
        elif on_gfx1151() and m > 16 and b is None:
            expected = _wmma_reference(a, expanded)
        else:
            expected = F.linear(a, expanded, b)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("k", [2048, 3072, 4096])
@pytest.mark.parametrize("m", [4, 8, 12, 24, 48])
def test_rdna_mxfp8_decode_rows(k, m):
    from vllm.platforms.rocm import on_gfx1151

    # Exercise decode tiles with general BF16 inputs. Permit only
    # FP32 reduction noise *before* the final BF16 rounding.
    torch.manual_seed(42)
    n = 3072
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q = torch.randint(256, (n, k), device="cuda", dtype=torch.uint8)
    q.masked_fill_((q & 127) == 127, 0)
    w = q.view(torch.float8_e4m3fn)
    s = torch.randint(110, 118, (n, k // 32), device="cuda", dtype=torch.uint8)
    dense = dequant_mxfp8_to_bf16(w, s)
    layer, kernel = _linear(w, s)
    actual = kernel.apply_weights(layer, x)
    if (on_gfx1151() and m > 8) or _uses_flydsl_order(x.device, m, n, k):
        expected = _wmma_reference(x, dense)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return
    ref = F.linear(x.double(), dense.double())
    lower, upper = (ref - 4e-6).bfloat16(), (ref + 4e-6).bfloat16()
    torch.testing.assert_close(actual, actual.clamp(lower, upper), rtol=0, atol=0)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 6, 8])
def test_rdna_bf16_logits(m):
    torch.manual_seed(42)
    x = torch.randn(m, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2048, 3072, device="cuda", dtype=torch.bfloat16)
    expected = F.linear(x.double(), w.double()).float()
    actual = rdna_gemv(x, w)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-6)


@pytest.mark.parametrize("n,k", [(512, 3072), (3072, 4096), (4096, 3072)])
@pytest.mark.parametrize("panels", [False, True])
def test_rdna_batched_projections(n, k, panels):
    from vllm.model_executor.kernels.linear.mxfp8.rdna import use_rdna_bf16_logits
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    torch.manual_seed(12)
    # Select a different column per row to isolate dequantization and indexing.
    x = torch.zeros(48, k + 1, device="cuda", dtype=torch.bfloat16)
    cols = torch.linspace(0, k - 1, 48, device="cuda").long()
    x[torch.arange(48, device="cuda"), cols] = 1
    w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    s = torch.randint(120, 129, (n, k // 32), device="cuda", dtype=torch.uint8)
    layer, kernel = _linear(w, s, panels)
    dense = dequant_mxfp8_to_bf16(w, s)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    padded = F.pad(dense, (0, 64))[:, :k]
    for m in (5, 8, 9, 16, 17, 24, 32, 48):
        a = x[:m, :k]
        # Use the same WMMA rounding before adding the bias at BF16 ties.
        expected = torch.mm(a, padded.T, out_dtype=torch.float32)
        if n == 512:
            if m > 16:
                actual = kernel.apply_weights(layer, a)
                torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
            continue
        if m > 8 or (m == 8 and panels):
            actual = kernel.apply_weights(layer, a, bias)
            torch.testing.assert_close(
                actual, (expected + bias).bfloat16(), atol=0, rtol=0
            )
        if k == 3072:
            assert use_rdna_bf16_logits(a, padded)
            logits = rdna_gemv(a, padded)
            torch.testing.assert_close(logits, expected, atol=0, rtol=0)


@pytest.fixture
def wmma_backend():
    from vllm.model_executor.kernels.linear.mxfp8 import rdna
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    pytest.importorskip("flydsl")
    return rdna


def test_rdna4_mxfp8_wmma_rows(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8 import rdna

    monkeypatch.setattr(rdna, "_ON_GFX1151", False)
    monkeypatch.setattr(rdna, "_ON_GFX1201", True)
    monkeypatch.setattr(rdna.envs, "VLLM_ROCM_MXFP8_WMMA", "auto")
    assert rdna._wmma_rows(512, 3072, False) == range(9, 49)
    for n in (2048, 2560, 3072, 6144):
        assert rdna._wmma_rows(n, 3072, False) == range(8, 49)
    for k in (2048, 6144):
        assert rdna._wmma_rows(3072, k, False) == range(8, 49)
    assert not rdna._wmma_rows(3072, 4096, False)
    assert not rdna._wmma_rows(3072, 3072, True)
    monkeypatch.setattr(rdna.envs, "VLLM_BATCH_INVARIANT", True)
    assert not rdna._wmma_rows(3072, 3072, False)


def test_rdna_mxfp8_wmma_codes():
    """Exercise every E4M3/E8M0 pair in both halves of a scale block."""
    pytest.importorskip("flydsl")
    from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import flydsl_mxfp8_wmma

    n, k = 65536, 1024
    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    q = torch.zeros(n, k, device="cuda", dtype=torch.uint8)
    w = q.view(torch.float8_e4m3fn)
    s = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
    s[:, 0] = codes.repeat_interleave(256)
    x = torch.zeros(17, k, device="cuda", dtype=torch.bfloat16)
    for col in (0, 1, 2, 3, 16, 17, 18, 19, 31):
        q.zero_()
        q[:, col] = codes.repeat(256)
        x.zero_()
        x[:, col] = 1
        actual = flydsl_mxfp8_wmma(x, w, s)
        # Include the device's BF16 subnormal handling in the reference.
        expected = F.linear(x, dequant_mxfp8_to_bf16(w, s))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize(
    "n,k,panels,mode,start",
    [
        (512, 3072, False, "auto", 17),
        (3072, 4096, False, "on", 9),
        (3072, 4096, True, "auto", 9),
        (4096, 3072, True, "auto", 8),
        (3072, 12288, False, "on", 17),
        (12288, 3072, True, "auto", 17),
    ],
)
def test_rdna_mxfp8_wmma_rows(wmma_backend, monkeypatch, n, k, panels, mode, start):
    rdna = wmma_backend
    monkeypatch.setenv("VLLM_ROCM_MXFP8_WMMA", mode)
    torch.manual_seed(345)
    q = torch.randint(256, (n, k), device="cuda", dtype=torch.uint8)
    q.masked_fill_((q & 127) == 127, 0)
    w = q.view(torch.float8_e4m3fn)
    s = torch.randint(115, 130, (n, k // 32), device="cuda", dtype=torch.uint8)
    layer, kernel = _linear(w, s, panels)
    key = (w.device, n, k, None, panels and n < 12288)
    assert rdna._WMMA_ROWS[key] == set(range(start, 49))
    x = torch.randn(1, 49, k + 1, device="cuda", dtype=torch.bfloat16)[..., :k]
    ref = kernel.apply_weights(layer, x[:, :48])
    for m in range(1, 49):
        a = x[:, :m]
        y = kernel.apply_weights(layer, a)
        if m >= start:
            assert torch.equal(y.view(torch.int16), ref[:, :m].view(torch.int16)), m
        if m <= 16:
            if panels and m >= 8:
                old = rdna_gemv(a, layer.panel_weight, layer.panel_scale, panel=True)
            else:
                old = rdna_gemv(a, w, s)
            assert torch.equal(y.view(torch.int16), old.view(torch.int16)), m
    expected = F.linear(x, dequant_mxfp8_to_bf16(w, s))
    assert torch.equal(kernel.apply_weights(layer, x), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x[:, :24])
    graph.replay()
    assert torch.equal(captured.view(torch.int16), ref[:, :24].view(torch.int16))


def test_rdna_mxfp8_wmma_guards(wmma_backend, monkeypatch):
    rdna = wmma_backend
    monkeypatch.setenv("VLLM_ROCM_MXFP8_WMMA", "on")
    assert rdna._wmma_rows(3072, 4096, False) == range(9, 49)
    assert not rdna._wmma_rows(3071, 3072, False)
    assert not rdna._wmma_rows(3072, 3104, False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert not rdna._wmma_rows(3072, 3072, False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setenv("VLLM_ROCM_MXFP8_WMMA", "off")
    assert not rdna._wmma_rows(3072, 3072, False)


def test_bf16x12_round_trip():
    """All BF16 bit patterns, with escapes crossing chunk boundaries."""
    from vllm.model_executor.layers.lossless_pack.format import decode, encode

    bits = torch.arange(65536).short().reshape(64, 1024)
    w = F.pad(bits, (0, 64))[:, :1024].view(torch.bfloat16)
    for dense in (False, True):
        pw = encode(w, chunk_rows=1, dense_escapes=dense)
        assert pw.n_raw == 4
        assert torch.equal(decode(pw).view(torch.int16), bits)


@pytest.mark.parametrize(
    "k,head", [(768, False), (1536, False), (3072, False), (3072, True)]
)
def test_rdna_bf16x12_same_bits(k, head):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.lossless_pack import pack_model, try_gemm
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201

    if not (on_gfx1151() or on_gfx1201()):
        pytest.skip("requires gfx1151 or gfx1201")
    pytest.importorskip("flydsl")
    torch.manual_seed(42)
    layer = torch.nn.Module()
    layer.quant_method = UnquantizedLinearMethod()
    layer.weight = torch.nn.Parameter(
        torch.randn(512, k, device="cuda").bfloat16(), requires_grad=False
    )
    layer.quant_method.process_weights_after_loading(layer)
    reference = rdna_gemv if head else rocm_unquantized_gemm_impl
    x = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    for reload in (False, True):
        if reload:
            # Force every block to escape, including the last padded row.
            layer.weight[:, ::64] = 0
        dense = layer.weight.new_empty_strided(
            layer.weight.size(), layer.weight.stride()
        )
        dense.copy_(layer.weight)
        pack_model(layer)
        for m in (1, 2, 3, 4):
            actual = try_gemm(x[:m], layer.weight, head=head)
            expected = reference(x[:m], dense)
            assert actual is not None
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        if not reload:
            with torch.cuda.graph(graph):
                captured = try_gemm(x, layer.weight, head=head)
        graph.replay()
        assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize(
    "n,k,head,rows",
    [
        (18432, 3072, False, range(2, 49)),
        (3072, 1536, False, range(6, 33)),
        (768, 3072, False, (6, 16, 24, 32, 48)),
        (3072, 768, False, (*range(6, 17), 24, 32, 48)),
        (262144, 3072, True, range(5, 49)),
    ],
)
def test_rdna_bf16x12_wmma_same_bits(n, k, head, rows):
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151 WMMA")
    pytest.importorskip("flydsl")
    from vllm.model_executor.layers.lossless_pack.flydsl_wmma import flydsl_wmma
    from vllm.model_executor.layers.lossless_pack.format import encode
    from vllm.model_executor.layers.lossless_pack.wmma import wmma
    from vllm.model_executor.layers.utils import maybe_pad_weight_avoid_cache_aliasing

    torch.manual_seed(345)
    w = maybe_pad_weight_avoid_cache_aliasing(
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    )
    # Force escapes in the staggered prologue and epilogue as well as full tiles.
    w[::3, ::64] = 0
    pw = encode(w, dense_escapes=True)
    x = torch.randn(max(rows), k, device="cuda", dtype=torch.bfloat16)
    for m in rows:
        actual = flydsl_wmma(x[:m], pw, head=head)
        expected = wmma(x[:m], pw, head=head)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), m


def test_rdna_bf16x12_wmma_dispatch():
    pytest.importorskip("flydsl")
    from vllm.model_executor.layers.lossless_pack import _batch_kernels
    from vllm.model_executor.layers.lossless_pack.flydsl_wmma import flydsl_wmma

    def kernels(n, k, stride, head=False):
        w = torch.empty_strided(
            (n, k), (stride, 1), device="meta", dtype=torch.bfloat16
        )
        return _batch_kernels(w, head)

    def expected(start, stop):
        return dict.fromkeys(range(start, stop), flydsl_wmma)

    assert kernels(262144, 3072, 3136, head=True) == expected(5, 49)
    assert not kernels(262144, 3072, 3072, head=True)
    assert kernels(18432, 3072, 3136) == expected(2, 49)
    assert kernels(3072, 1536, 1536) == expected(6, 33)
    assert not kernels(768, 3072, 3136)
    assert kernels(3072, 768, 768) == expected(6, 17)


@pytest.mark.parametrize(
    ("n", "k", "rows"),
    [
        (18432, 3072, (8192, 2049, 2317)),
        (3072, 1536, (2048, 2051)),
        (3072, 768, (2048, 2051)),
        (4096, 3072, (4096, 4133)),
        (4608, 3072, (4096, 4133)),
        (12288, 3072, (4096, 4133)),
        (3072, 4096, (2048, 2051)),
        (3072, 12288, (2048, 2051, 2527)),
    ],
)
def test_rdna_bf16_prefill(n, k, rows):
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_prefill import (
        flydsl_dense_bf16_gemm,
    )
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    torch.manual_seed(42)
    pad = 64 if n == 18432 else 0
    w = torch.randn(n, k + pad, device="cuda", dtype=torch.bfloat16)
    w[:, k:] = float("nan")
    weight = w[:, :k]
    for m in rows:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        y = flydsl_dense_bf16_gemm(x, weight)
        assert y is not None
        actual = rocm_unquantized_gemm_impl(x, weight)
        torch.testing.assert_close(actual, y, rtol=0, atol=0)
        # K staggering and split-K reorder FP32 accumulation before BF16 rounding.
        ref = F.linear(x, weight).float()
        assert (actual.float() - ref).norm() < 5e-4 * ref.norm()


def test_rdna_expanded_mxfp8_prefill():
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_prefill import (
        flydsl_dense_bf16_gemm,
    )

    torch.manual_seed(42)
    m, n, k = 2051, 3072, 4096
    q = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.randint(119, 128, (n, k // 32), device="cuda", dtype=torch.uint8)
    dense = dequant_mxfp8_to_bf16(q, scales)
    layer, kernel = _linear(q, scales)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    # Check expansion and dispatch with the same WMMA reduction order.
    ref = flydsl_dense_bf16_gemm(x, dense)
    assert ref is not None
    torch.testing.assert_close(kernel.apply_weights(layer, x), ref, rtol=0, atol=0)


def test_rdna_bf16_prefill_fallback():
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    torch.manual_seed(42)
    x = torch.randn(2048, 1536, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3072, 1536, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(3072, device="cuda", dtype=torch.bfloat16)
    for a, b, c in (
        (x, w, bias),
        (x[:-1], w, None),
        (x, w[:-1], None),
        (x, w.T.contiguous().T, None),
    ):
        out = rocm_unquantized_gemm_impl(a, b, c)
        torch.testing.assert_close(out, F.linear(a, b, c), rtol=0, atol=0)


@pytest.mark.parametrize(
    "n,k,mx",
    [
        (9216, 3072, False),
        (3072, 768, False),
        (768, 3072, False),
        (48, 3072, False),
        (132, 3072, False),
        (131072, 3072, False),
        (512, 3072, True),
        (2048, 3072, True),
        (2560, 3072, True),
        (6144, 3072, True),
        (3072, 2048, True),
        (3072, 6144, True),
    ],
)
def test_gfx1201_tp2_invariant_linear(monkeypatch, n, k, mx):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.kernels.linear.mxfp8 import rdna
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if not rdna._ON_GFX1201:
        pytest.skip("requires gfx1201")
    pytest.importorskip("flydsl")
    monkeypatch.setattr(rdna.envs, "VLLM_ROCM_RDNA_INVARIANT", True)
    torch.manual_seed(301)
    x = torch.randn(257, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    head = n == 131072
    if mx:
        weight = weight.to(torch.float8_e4m3fn)
        scales = torch.randint(119, 128, (n, k // 32), device="cuda", dtype=torch.uint8)

    def apply(rows):
        if mx:
            return rdna._rdna_mxfp8_linear(rows, weight, scales, None)
        if head:
            return rdna.rdna_bf16_logits(rows, weight)
        return rocm_unquantized_gemm_impl(rows, weight)

    x[4].zero_()
    x[4, k - 9] = 1
    ref = apply(x)
    assert ref.dtype == (torch.float32 if head else torch.bfloat16)
    expanded = dequant_mxfp8_to_bf16(weight, scales) if mx else weight
    assert torch.equal(ref[4], expanded[:, k - 9].to(ref.dtype))
    for m in (1, 4, 5, 8, 9, 12, 24, 48, 49, 92, 129):
        out = apply(x[3 : 3 + m])
        assert torch.equal(out.view(torch.uint8), ref[3 : 3 + m].view(torch.uint8)), m

    with override_forward_context(ForwardContext({}, {}, {})):
        assert not rdna._use_decode_wmma(29)
        assert torch.equal(apply(x[3:32]), ref[3:32])
