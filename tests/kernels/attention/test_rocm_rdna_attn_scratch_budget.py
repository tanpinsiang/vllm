# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for ROCM_RDNA_ATTN batched decode scratch budget."""

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.v1.attention.backends import rocm_rdna_attn as rdna_attn
from vllm.v1.attention.ops.rocm_rdna_hip import (
    KernelVariant,
    KVLayout,
    scratch_bytes,
)
from vllm.v1.kv_cache_interface import KVQuantMode


def _make_strix_m16_variant(*, page_size: int = 64, window: int = 0) -> KernelVariant:
    """Representative gfx1151 Glimmer BF16 batched M=16 decode build."""
    return KernelVariant(
        head_size=128,
        num_q_heads=32,
        num_kv_heads=2,
        max_query_len=16,
        page_size=page_size,
        layout=KVLayout.HND,
        max_segments=5,
        row_groups=16 if page_size == 64 else 8,
        min_segment_blocks=1,
        waves=8,
        dtype=torch.bfloat16,
        window=window,
        batched=1,
    )


def _make_impl(max_seqs: int) -> rdna_attn.RocmRdnaAttentionImpl:
    impl = object.__new__(rdna_attn.RocmRdnaAttentionImpl)
    impl.num_heads = 32
    impl.num_kv_heads = 2
    impl.head_size = 128
    impl.sliding_window = (-1, -1)
    impl._glimmer_gfx1100 = False
    impl._glimmer_join_native = False
    impl._variant = None
    impl._built = None
    impl._rejected = None
    impl.kernel_calls = 0
    impl.fallback_calls = 0
    impl._max_seqs = max_seqs
    impl._cap = 0
    impl._window_covers_seqs = False
    return impl


def _prepare_args(
    variant: KernelVariant, nseq: int
) -> tuple[torch.Tensor, dict]:
    kv_cache = torch.empty(
        (2, variant.num_kv_heads, variant.page_size, 2 * variant.head_size),
        dtype=variant.dtype,
    )
    q = torch.empty(
        (nseq * variant.max_query_len, variant.num_q_heads, variant.head_size),
        dtype=variant.dtype,
    )
    out = torch.empty_like(q)
    return kv_cache, {
        "q": q,
        "out": out,
        "seqused_k": torch.ones(nseq, dtype=torch.int32),
        "max_seqlen_q": variant.max_query_len,
        "causal": True,
        "window_size": (variant.window - 1, 0) if variant.window else (-1, -1),
        "alibi_slopes": None,
        "sinks": None,
        "softcap": 0.0,
        "mm_prefix_range": None,
        "mm_future_keys": False,
        "mm_ranges_decode": None,
        "rswa_prefix_lens": None,
        "chunk_lookback": -1,
        "kv_quant_mode": KVQuantMode.NONE,
    }


@pytest.mark.parametrize("page_size", [16, 64])
def test_rdna_attn_scratch_mb_raises_gfx1151_cap_from_50_to_64(
    monkeypatch: pytest.MonkeyPatch, page_size: int
) -> None:
    variant = _make_strix_m16_variant(page_size=page_size, window=0)
    per_seq = scratch_bytes(variant)
    assert (64 * 1024**2) // per_seq == 50
    assert (128 * 1024**2) // per_seq == 100

    fake_module = SimpleNamespace(name=variant.name)
    recorded_caps: list[int] = []

    def _fake_make_scratch(v: KernelVariant, device: torch.device, max_seqs: int = 0):
        recorded_caps.append(max_seqs)
        return ("acc", "m", "l", "cnt")

    monkeypatch.setattr(rdna_attn, "_SCRATCH", {})
    monkeypatch.setattr(rdna_attn, "variant_for", lambda *args, **kwargs: variant)
    monkeypatch.setattr(rdna_attn, "load", lambda v: fake_module)
    monkeypatch.setattr(rdna_attn, "make_scratch", _fake_make_scratch)
    monkeypatch.setattr(rdna_attn, "max_decode_tokens", lambda: 16)

    # Default 64 MiB keeps exact cap=50 and rejects nseq=64.
    monkeypatch.delenv("VLLM_ROCM_RDNA_ATTN_SCRATCH_MB", raising=False)
    assert envs.VLLM_ROCM_RDNA_ATTN_SCRATCH_MB == 64
    impl_default = _make_impl(max_seqs=64)
    kv_cache, kwargs = _prepare_args(variant, nseq=64)
    assert impl_default._prepare(kv_cache, **kwargs) is None
    assert impl_default._cap == 50
    assert impl_default._rejected == "64 sequences, the decode scratch holds 50"
    assert recorded_caps == [50]

    # Raising VLLM_ROCM_RDNA_ATTN_SCRATCH_MB=128 unlocks cap=64 for nseq=64.
    monkeypatch.setattr(rdna_attn, "_SCRATCH", {})
    monkeypatch.setenv("VLLM_ROCM_RDNA_ATTN_SCRATCH_MB", "128")
    assert envs.VLLM_ROCM_RDNA_ATTN_SCRATCH_MB == 128
    impl_128 = _make_impl(max_seqs=64)
    built = impl_128._prepare(kv_cache, **kwargs)
    assert built is not None
    assert built[0] is fake_module
    assert impl_128._cap == 64
    assert impl_128._rejected is None
    assert recorded_caps == [50, 64]
