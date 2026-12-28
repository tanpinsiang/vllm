# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS."""

import sys
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.v1.attention.backends import rocm_rdna_attn as rdna_attn
from vllm.v1.attention.ops import shared_kv_rdna_v2_flydsl as skv2
from vllm.v1.kv_cache_interface import KVQuantMode


def _make_impl() -> rdna_attn.RocmRdnaAttentionImpl:
    impl = object.__new__(rdna_attn.RocmRdnaAttentionImpl)
    impl.num_heads = 32
    impl.num_kv_heads = 2
    impl.head_size = 128
    impl.sliding_window = (-1, -1)
    impl._kv_quant_mode = KVQuantMode.NONE
    return impl


def _make_inputs(nseq: int, max_q: int = 1) -> tuple[torch.Tensor, dict]:
    kv_cache = torch.empty((2, 2, 64, 256), dtype=torch.bfloat16)
    q = torch.empty((nseq * max_q, 32, 128), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    args = {
        "q": q,
        "out": out,
        "seqused_k": torch.full((nseq,), 1024, dtype=torch.int32),
        "block_table": torch.zeros((nseq, 2), dtype=torch.int32),
        "max_seqlen_q": max_q,
        "softmax_scale": 128**-0.5,
        "causal": True,
        "window_size": (-1, -1),
        "alibi_slopes": None,
        "sinks": None,
        "softcap": 0.0,
        "mm_ranges_decode": None,
        "mm_future_keys": False,
        "rswa_prefix_lens": None,
        "chunk_lookback": -1,
        "kv_quant_mode": KVQuantMode.NONE,
    }
    return kv_cache, args


def test_shared_kv_v2_max_seqs_gates_non_tree_batched_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    monkeypatch.setenv("VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ", "4096")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        SimpleNamespace(
            on_gfx1100=lambda: False,
            on_gfx1151=lambda: True,
            on_gfx1201=lambda: False,
        ),
    )
    monkeypatch.setattr(skv2, "supports_shared_kv_v2", lambda *a, **kw: True)
    monkeypatch.setattr(
        skv2,
        "shared_kv_rdna_v2_attention",
        lambda q, k, v, seq_lens, *a, **kw: calls.append(int(seq_lens.shape[0])),
    )

    impl = _make_impl()
    kv_c64, args_c64 = _make_inputs(nseq=64, max_q=1)
    kv_c1, args_c1 = _make_inputs(nseq=1, max_q=16)
    kv_c4, args_c4 = _make_inputs(nseq=4, max_q=8)

    # Default MAX_SEQS=0 preserves legacy unlimited behavior (even during capture).
    monkeypatch.delenv("VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS", raising=False)
    assert envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS == 0
    assert impl._serve_rdna_shared_kv_v2(kv_c64, args_c64, max_seq_len=1024) is True
    assert calls == [64]

    # MAX_SEQS=1 rejects non-tree nseq > 1 (e.g. c64/c32/c16/c4 FULL graph capture),
    # while keeping nseq == 1 and force_batched_tree=True enabled.
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS", "1")
    assert envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MAX_SEQS == 1
    assert impl._serve_rdna_shared_kv_v2(kv_c64, args_c64, max_seq_len=1024) is False
    assert impl._serve_rdna_shared_kv_v2(kv_c4, args_c4, max_seq_len=1024) is False
    assert impl._serve_rdna_shared_kv_v2(kv_c1, args_c1, max_seq_len=1024) is True
    assert (
        impl._serve_rdna_shared_kv_v2(
            kv_c4, args_c4, max_seq_len=1024, force_batched_tree=True
        )
        is True
    )
    assert calls == [64, 1, 4]
