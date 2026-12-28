# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for non-causal sliding-window layers on ROCM_AITER_FA, the
attention of a DFlash drafter: its queries attend the context inside the window
and every position of their own block, earlier and later."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends import rocm_aiter_fa
from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionImpl

pytestmark = pytest.mark.cpu_test

HEAD_SIZE = 8
NUM_HEADS = 4
NUM_KV_HEADS = 2
BLOCK_SIZE = 16
WINDOW = 32
SCALE = HEAD_SIZE**-0.5


def _attend(q, k, v, offset, causal, window):
    """FP64 attention with flash-attn window semantics. The first query sits at
    position `offset` of the keys."""
    q, k, v = q.double(), k.double(), v.double()
    ratio = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(ratio, 1), v.repeat_interleave(ratio, 1)
    dist = offset + torch.arange(len(q))[:, None] - torch.arange(len(k))[None]
    mask = torch.ones_like(dist, dtype=torch.bool)
    if causal:
        mask &= dist >= 0
    if window[0] >= 0:
        mask &= dist <= window[0]
    if window[1] >= 0:
        mask &= -dist <= window[1]
    scores = torch.einsum("qhd,khd->hqk", q, k) * SCALE
    probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    return torch.einsum("hqk,khd->qhd", probs, v)


def _flash_attn_with_kvcache(
    q, k_cache, v_cache, cache_seqlens, causal, window_size, page_table, **_
):
    outs = []
    for i, seq_len in enumerate(cache_seqlens.tolist()):
        k = k_cache[page_table[i]].flatten(0, 1)[:seq_len]
        v = v_cache[page_table[i]].flatten(0, 1)[:seq_len]
        outs.append(_attend(q[i], k, v, seq_len - q.shape[1], causal, window_size))
    return torch.stack(outs).to(q.dtype)


def _flash_attn_varlen(
    q, k, v, cu_seqlens_q, cu_seqlens_k, causal, window_size, out, **_
):
    q_bounds, k_bounds = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for i in range(len(q_bounds) - 1):
        rows = slice(q_bounds[i], q_bounds[i + 1])
        cols = slice(k_bounds[i], k_bounds[i + 1])
        out[rows] = _attend(q[rows], k[cols], v[cols], 0, causal, window_size)


@pytest.fixture
def impl(monkeypatch):
    mha_v3 = ModuleType("aiter.ops.triton.attention.mha_v3")
    mha_v3.flash_attn_with_kvcache = _flash_attn_with_kvcache
    parent = ""
    for part in ("aiter", "ops", "triton", "attention"):
        parent = f"{parent}.{part}".lstrip(".")
        monkeypatch.setitem(sys.modules, parent, ModuleType(parent))
    monkeypatch.setitem(sys.modules, mha_v3.__name__, mha_v3)
    ops = rocm_aiter_fa.rocm_aiter_ops
    monkeypatch.setattr(ops, "is_shuffle_kv_cache_enabled", lambda: False)
    monkeypatch.setattr(ops, "flash_attn_varlen_func", _flash_attn_varlen)
    return AiterFlashAttentionImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        scale=SCALE,
        num_kv_heads=NUM_KV_HEADS,
        alibi_slopes=None,
        sliding_window=WINDOW,
        kv_cache_dtype="auto",
    )


def _run(impl, seq_lens: list[int], query_len: int, causal: bool, prefill: bool):
    """Forward a uniform batch; returns the output and an FP64 reference."""
    torch.manual_seed(0)
    num_reqs, num_tokens = len(seq_lens), len(seq_lens) * query_len
    max_blocks = -(-max(seq_lens) // BLOCK_SIZE)
    block_table = torch.randperm(num_reqs * max_blocks).view(num_reqs, max_blocks)
    # (B, H, N, 2 * hs), as the backend splits it.
    kv_cache = torch.randn(
        num_reqs * max_blocks, NUM_KV_HEADS, BLOCK_SIZE, 2 * HEAD_SIZE
    )
    keys, values = kv_cache.transpose(1, 2).split(HEAD_SIZE, dim=-1)
    keys = [keys[b].flatten(0, 1)[:n] for b, n in zip(block_table, seq_lens)]
    values = [values[b].flatten(0, 1)[:n] for b, n in zip(block_table, seq_lens)]
    query = torch.randn(num_tokens, NUM_HEADS, HEAD_SIZE)
    starts = torch.arange(num_reqs + 1) * query_len
    split = SimpleNamespace(
        query_start_loc=starts, max_query_len=query_len, max_seq_len=max(seq_lens)
    )
    metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decodes=0 if prefill else num_reqs,
        num_decode_tokens=0 if prefill else num_tokens,
        num_extends=0,
        num_extend_tokens=0,
        num_prefills=num_reqs if prefill else 0,
        prefill_metadata=split,
        decode_metadata=SimpleNamespace(
            max_query_len=query_len, swa_block_table=None, verify_map=None
        ),
        seq_lens=torch.tensor(seq_lens),
        block_table=block_table,
        causal=causal,
    )
    output = torch.zeros_like(query)
    # The new tokens' K/V, which a prefill reads directly.
    new_keys = torch.cat([k[-query_len:] for k in keys])
    new_values = torch.cat([v[-query_len:] for v in values])
    impl.forward(None, query, new_keys, new_values, kv_cache, metadata, output)
    # vLLM's window: keys less than WINDOW positions back are visible.
    window = (WINDOW - 1, -1)
    reference = torch.cat(
        [
            _attend(q, k, v, len(k) - query_len, causal, window)
            for q, k, v in zip(query.split(query_len), keys, values)
        ]
    )
    return output.double(), reference


# One context token, shorter than the window, and past it.
@pytest.mark.parametrize("seq_lens", [[17], [17, 40, 48, 100]])
def test_noncausal_window_sees_the_whole_block(impl, seq_lens):
    out, reference = _run(impl, seq_lens, query_len=16, causal=False, prefill=False)
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)


def test_noncausal_window_prefill_sees_later_tokens(impl):
    out, reference = _run(impl, [16, 16], query_len=16, causal=False, prefill=True)
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)


def test_causal_window_prefill_is_unchanged(impl):
    out, reference = _run(impl, [48, 48], query_len=48, causal=True, prefill=True)
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)


def test_left_only_window_would_hide_later_drafts(impl, monkeypatch):
    """The reference catches the window this backend used to pass."""
    monkeypatch.setattr(rocm_aiter_fa, "maybe_symmetrize_window", lambda w, _: w)
    out, reference = _run(impl, [40], query_len=16, causal=False, prefill=False)
    error = (out - reference).abs().amax(dim=(1, 2))
    # Only the last position of the block has nothing after it.
    assert (error[:-1] > 1e-3).all() and error[-1] < 1e-5
