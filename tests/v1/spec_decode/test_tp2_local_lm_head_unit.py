# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for bit-exact TP2 local lm_head filtering (Glimmer tree)."""

from __future__ import annotations

import inspect
import types

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.models.muse_glimmer.common.kernels import scale_and_soft_cap
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.spec_decode.dflash2.tp2_local_lm_head import (
    _gumbel_sample_candidates_kernel,
    _local_gumbel_argmax_kernel,
    tp2_local_tree_winners,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree import DeviceDraftTree
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_kernels import murmur3_gumbel_cpu
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import TreeRound


class _MockShardIndices:
    def __init__(self, start: int, num_pad: int) -> None:
        self.org_vocab_start_index = start
        self.num_org_vocab_padding = num_pad


class _MockLMHead:
    def __init__(
        self,
        shard_logits: torch.Tensor,
        *,
        vocab_start: int,
        num_pad: int = 0,
        tp_size: int = 2,
    ) -> None:
        self._shard_logits = shard_logits
        self.shard_indices = _MockShardIndices(vocab_start, num_pad)
        self.tp_size = tp_size
        self.num_embeddings_per_partition = shard_logits.shape[-1]


class _MockLogitsProcessor:
    def __init__(
        self,
        org_vocab_size: int,
        *,
        scale: float = 1.0,
        soft_cap: float | None = None,
        logits_as_input: bool = False,
    ) -> None:
        self.org_vocab_size = org_vocab_size
        self.scale = scale
        self.soft_cap = soft_cap
        self.logits_as_input = logits_as_input

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        return lm_head._shard_logits.clone()

    def _mask_outside_vocab(self, logits: torch.Tensor, lm_head) -> None:
        si = lm_head.shard_indices
        if si.num_org_vocab_padding > 0:
            logits[..., -si.num_org_vocab_padding :] = -float("inf")
        cutoff = self.org_vocab_size - si.org_vocab_start_index
        if cutoff < logits.shape[-1]:
            logits[..., max(cutoff, 0) :] = -float("inf")


class _MockModel:
    def __init__(
        self,
        shard_logits: torch.Tensor,
        *,
        org_vocab_size: int,
        vocab_start: int,
        num_pad: int = 0,
        tp_size: int = 2,
        output_multiplier: float = 0.196116,
        final_logit_softcapping: float | None = 20.0,
        lp_scale: float = 1.0,
        lp_soft_cap: float | None = None,
    ) -> None:
        self.lm_head = _MockLMHead(
            shard_logits,
            vocab_start=vocab_start,
            num_pad=num_pad,
            tp_size=tp_size,
        )
        self.logits_processor = _MockLogitsProcessor(
            org_vocab_size, scale=lp_scale, soft_cap=lp_soft_cap
        )
        self.output_multiplier = output_multiplier
        self.final_logit_softcapping = final_logit_softcapping


def _make_mock_sampler(
    *,
    vocab_size: int,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    seed: int = 123456789,
    use_fp64: bool = False,
    use_logit_bias: bool = False,
    use_penalty: bool = False,
    use_bad_words: bool = False,
    use_thinking_budget: bool = False,
    custom_proc: bool = False,
):
    eff_top_k = vocab_size if (top_k <= 0 or top_k > vocab_size) else top_k

    class _Buf:
        def __init__(self, arr: np.ndarray, dtype: torch.dtype) -> None:
            self.np = arr
            self.gpu = torch.tensor(arr, dtype=dtype)

    ss = types.SimpleNamespace(
        vocab_size=vocab_size,
        temperature=_Buf(np.array([0.0, temperature], dtype=np.float32), torch.float32),
        top_k=_Buf(np.array([vocab_size, eff_top_k], dtype=np.int32), torch.int32),
        top_p=_Buf(np.array([1.0, top_p], dtype=np.float32), torch.float32),
        min_p=_Buf(np.array([0.0, min_p], dtype=np.float32), torch.float32),
        seeds=_Buf(np.array([0, seed], dtype=np.int64), torch.int64),
    )

    bias_state = object.__new__(LogitBiasState)
    bias_state.use_logit_bias = np.array([False, use_logit_bias], dtype=bool)
    pen_state = object.__new__(PenaltiesState)
    pen_state.use_penalty = np.array([False, use_penalty], dtype=bool)
    bw_state = object.__new__(BadWordsState)
    bw_state.num_bad_words = _Buf(
        np.array([0, 1 if use_bad_words else 0], dtype=np.int32), torch.int32
    )

    procs: list[object] = [bias_state, pen_state, bw_state]
    if custom_proc:
        procs.append(object())

    tb = types.SimpleNamespace(
        enabled=use_thinking_budget,
        use_thinking_budget=np.array([False, use_thinking_budget], dtype=bool),
    )
    return types.SimpleNamespace(
        sampling_states=ss,
        logits_processors=procs,
        thinking_budget_state=tb,
        use_fp64_gumbel=use_fp64,
    )


def _make_tree_and_batch(base_pos: int = 42, *, sampled: bool):
    rows = torch.arange(16, dtype=torch.int64)
    depths = torch.tensor(
        [0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9], dtype=torch.int64
    )
    tree = DeviceDraftTree(
        tokens=rows.clone(),
        parents=rows - 1,
        depths=depths,
        ancestors=(1 << (rows + 1)) - 1,
    )
    tree_round = TreeRound(tree=tree, sampled=sampled)
    batch = types.SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([1], dtype=torch.int64),
        idx_mapping_np=np.array([1], dtype=np.intp),
        positions=torch.arange(base_pos, base_pos + 16, dtype=torch.int64),
    )
    return tree_round, batch


def _run_two_rank(
    full_raw_bf16: torch.Tensor,
    *,
    org_vocab_size: int,
    pad_tail: int,
    tree_round: TreeRound,
    sampler,
    batch,
    output_multiplier: float = 0.196116,
    final_logit_softcapping: float | None = 20.0,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[int]]:
    """Run rank 0 and rank 1 with an exact simulated TP2 all_gather."""
    shard_vocab = full_raw_bf16.shape[-1] // 2
    assert full_raw_bf16.shape[-1] == 2 * shard_vocab
    r0_shard = full_raw_bf16[:, :shard_vocab]
    r1_shard = full_raw_bf16[:, shard_vocab:]

    m0 = _MockModel(
        r0_shard,
        org_vocab_size=org_vocab_size,
        vocab_start=0,
        num_pad=0,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )
    m1 = _MockModel(
        r1_shard,
        org_vocab_size=org_vocab_size,
        vocab_start=shard_vocab,
        num_pad=pad_tail,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )
    dummy_hidden = torch.zeros((full_raw_bf16.shape[0], 64), dtype=torch.bfloat16)

    # First pass collects rank payloads, second runs both ranks with real concat.
    captured: list[torch.Tensor] = []
    gathered_bytes: list[int] = []

    def _capture_only(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        captured.append(x.clone())
        # Dummy return of matching shape so rank 0 completes capture if needed.
        return torch.cat((x, x), dim=dim)

    r0_probe = tp2_local_tree_winners(
        m0, dummy_hidden, tree_round, sampler, batch, all_gather_fn=_capture_only
    )
    if r0_probe is None:
        r1_probe = tp2_local_tree_winners(
            m1, dummy_hidden, tree_round, sampler, batch, all_gather_fn=_capture_only
        )
        return None, r1_probe, []

    captured_r0 = captured[0]
    captured.clear()
    tp2_local_tree_winners(
        m1, dummy_hidden, tree_round, sampler, batch, all_gather_fn=_capture_only
    )
    captured_r1 = captured[0]
    assert captured_r0.shape == captured_r1.shape
    gathered_bytes.append(captured_r0.nbytes)

    def _real_all_gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.cat((captured_r0, captured_r1), dim=dim)

    w0 = tp2_local_tree_winners(
        m0, dummy_hidden, tree_round, sampler, batch, all_gather_fn=_real_all_gather
    )
    w1 = tp2_local_tree_winners(
        m1, dummy_hidden, tree_round, sampler, batch, all_gather_fn=_real_all_gather
    )
    return w0, w1, gathered_bytes


def _full_vocab_reference_winners(
    full_raw_bf16: torch.Tensor,
    *,
    org_vocab_size: int,
    tree_round: TreeRound,
    batch,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    seed: int = 123456789,
    use_fp64: bool = False,
    output_multiplier: float = 0.196116,
    final_logit_softcapping: float | None = 20.0,
) -> torch.Tensor:
    valid_raw = full_raw_bf16[:, :org_vocab_size]
    capped = scale_and_soft_cap(valid_raw, output_multiplier, final_logit_softcapping)
    if temperature <= 0.0:
        return capped.argmax(dim=-1).to(torch.int64)
    # Canonical full-vocab FP32 filter (matching GPU tree_sampling.py + stable
    # ascending token-ID tie-breaking on equal BF16 logits).
    processed = capped.float()
    if temperature != 1.0:
        processed = processed / float(temperature)
    if min_p > 0.0:
        row_max = processed.max(dim=-1, keepdim=True).values
        processed = processed.masked_fill(
            processed < row_max + float(np.log(min_p)), -float("inf")
        )
    if (0 < top_k < org_vocab_size) or (top_p < 1.0):
        logits_sort, logits_idx = processed.sort(dim=-1, descending=False, stable=True)
        if 0 < top_k < org_vocab_size:
            kth = logits_sort[:, org_vocab_size - top_k : org_vocab_size - top_k + 1]
            logits_sort = logits_sort.masked_fill(logits_sort < kth, -float("inf"))
        if top_p < 1.0:
            probs_sort = logits_sort.softmax(dim=-1)
            probs_sum = torch.cumsum(probs_sort, dim=-1)
            top_p_mask = probs_sum <= (1.0 - top_p)
            top_p_mask[:, -1] = False
            logits_sort = logits_sort.masked_fill(top_p_mask, -float("inf"))
        processed = processed.scatter(-1, logits_idx, logits_sort)
    positions = tree_round.tree.positions(batch.positions[0], capped.device)
    keys = torch.arange(org_vocab_size, dtype=torch.int64)
    work_dtype = torch.float64 if use_fp64 else torch.float32
    winners = torch.empty(16, dtype=torch.int64)
    for r in range(16):
        row_f = processed[r].to(work_dtype)
        g = murmur3_gumbel_cpu(seed, int(positions[r].item()), keys, use_fp64=use_fp64)
        noised = torch.where(
            torch.isfinite(row_f), row_f + g.to(work_dtype), -torch.inf
        )
        winners[r] = int(noised.argmax().item())
    return winners


def test_env_default_off_and_triton_kernels_not_specialized(monkeypatch):
    monkeypatch.delenv("VLLM_ROCM_GLIMMER_TP2_LOCAL_LM_HEAD", raising=False)
    assert envs.VLLM_ROCM_GLIMMER_TP2_LOCAL_LM_HEAD is False

    cand_fn = getattr(
        _gumbel_sample_candidates_kernel, "fn", _gumbel_sample_candidates_kernel
    )
    cand_src = inspect.getsource(cand_fn)
    loc_src = inspect.getsource(
        getattr(_local_gumbel_argmax_kernel, "fn", _local_gumbel_argmax_kernel)
    )
    assert "murmur3_uniform32" in cand_src
    assert "murmur3_uniform64" in cand_src
    assert "gumbel_noised_argmax" in loc_src
    assert "IS_DRAFTING=False" in loc_src


def test_mode1_greedy_bit_exact_including_saturation_ties_and_padding():
    torch.manual_seed(11)
    org_vocab = 1000
    pad_tail = 24
    raw = (torch.randn(16, org_vocab + pad_tail) * 4.0).to(torch.bfloat16)
    # Force huge positive values in padding columns (must be masked after softcap!).
    raw[:, org_vocab:] = torch.tensor(500.0, dtype=torch.bfloat16)
    # Row 0: exact saturation tie at +20.0 across rank 0 (id=7) and rank 1 (id=600).
    raw[0, 7] = torch.tensor(500.0, dtype=torch.bfloat16)
    raw[0, 600] = torch.tensor(800.0, dtype=torch.bfloat16)
    # Row 1: exact equal raw logit across ranks -> rank 0 (lower ID) must win.
    raw[1, :] = torch.tensor(-5.0, dtype=torch.bfloat16)
    raw[1, 123] = torch.tensor(3.5, dtype=torch.bfloat16)
    raw[1, 700] = torch.tensor(3.5, dtype=torch.bfloat16)
    # Row 2: rank 1 strictly wins.
    raw[2, 850] = torch.tensor(40.0, dtype=torch.bfloat16)

    tree_round, batch = _make_tree_and_batch(sampled=False)
    w0, w1, nbytes = _run_two_rank(
        raw,
        org_vocab_size=org_vocab,
        pad_tail=pad_tail,
        tree_round=tree_round,
        sampler=None,
        batch=batch,
    )
    ref = _full_vocab_reference_winners(
        raw,
        org_vocab_size=org_vocab,
        tree_round=tree_round,
        batch=batch,
        temperature=0.0,
    )
    assert w0 is not None and w1 is not None
    assert torch.equal(w0, w1)
    assert torch.equal(w0, ref)
    # Row 0 saturated tie must pick lower global ID 7 (matching full-vocab softcap!).
    assert int(w0[0].item()) == 7
    assert int(w0[1].item()) == 123
    assert int(w0[2].item()) == 850
    # 16 rows * 2 int32 = 128 bytes gathered per rank!
    assert nbytes == [128]


@pytest.mark.parametrize(
    ("temperature", "top_k", "top_p", "min_p", "use_fp64"),
    [
        # BetterBench exact regime
        (0.7, 20, 0.95, 0.0, False),
        # BetterBench with min_p + FP64 Gumbel
        (0.7, 20, 0.95, 0.05, True),
        # Larger top_k (Strata/coding top_k=64, top_p=0.95)
        (1.0, 64, 0.95, 0.0, False),
        # top_k only (top_p=1.0)
        (0.8, 16, 1.0, 0.0, False),
    ],
)
def test_mode2_sampled_topk_bit_exact(
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    use_fp64: bool,
):
    torch.manual_seed(200 + top_k)
    org_vocab = 1000
    pad_tail = 24
    raw = (torch.randn(16, org_vocab + pad_tail) * 3.5).to(torch.bfloat16)
    raw[:, org_vocab:] = torch.tensor(500.0, dtype=torch.bfloat16)

    for seed in (42, -9876543210123, 123456789):
        sampler = _make_mock_sampler(
            vocab_size=org_vocab,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            seed=seed,
            use_fp64=use_fp64,
        )
        tree_round, batch = _make_tree_and_batch(base_pos=77, sampled=True)
        w0, w1, nbytes = _run_two_rank(
            raw,
            org_vocab_size=org_vocab,
            pad_tail=pad_tail,
            tree_round=tree_round,
            sampler=sampler,
            batch=batch,
        )
        ref = _full_vocab_reference_winners(
            raw,
            org_vocab_size=org_vocab,
            tree_round=tree_round,
            batch=batch,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            seed=seed,
            use_fp64=use_fp64,
        )
        assert w0 is not None and w1 is not None
        assert torch.equal(w0, w1)
        assert torch.equal(w0, ref)
        # 2 tensors * 16 rows * k * 4 bytes = 128 * k bytes (2,560 B at k=20).
        assert nbytes == [128 * top_k]


@pytest.mark.parametrize(
    ("temperature", "use_fp64"),
    [
        (1.0, False),
        (0.7, False),
        (1.0, True),
    ],
)
def test_mode3_full_vocab_gumbel_bit_exact(temperature: float, use_fp64: bool):
    torch.manual_seed(55)
    org_vocab = 1000
    pad_tail = 24
    raw = (torch.randn(16, org_vocab + pad_tail) * 3.0).to(torch.bfloat16)
    raw[:, org_vocab:] = torch.tensor(500.0, dtype=torch.bfloat16)

    for seed in (7, -11223344556677):
        sampler = _make_mock_sampler(
            vocab_size=org_vocab,
            temperature=temperature,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            seed=seed,
            use_fp64=use_fp64,
        )
        tree_round, batch = _make_tree_and_batch(base_pos=256, sampled=True)
        w0, w1, nbytes = _run_two_rank(
            raw,
            org_vocab_size=org_vocab,
            pad_tail=pad_tail,
            tree_round=tree_round,
            sampler=sampler,
            batch=batch,
        )
        ref = _full_vocab_reference_winners(
            raw,
            org_vocab_size=org_vocab,
            tree_round=tree_round,
            batch=batch,
            temperature=temperature,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            seed=seed,
            use_fp64=use_fp64,
        )
        assert w0 is not None and w1 is not None
        assert torch.equal(w0, w1)
        assert torch.equal(w0, ref)
        assert nbytes == [256 if use_fp64 else 128]


def test_fail_closed_fallbacks():
    org_vocab = 1000
    raw = torch.randn(16, 1024).to(torch.bfloat16)
    tree_round, batch = _make_tree_and_batch(sampled=True)

    # 1. Active logit_bias, penalties, bad_words, thinking_budget, custom proc.
    for kw in (
        {"use_logit_bias": True},
        {"use_penalty": True},
        {"use_bad_words": True},
        {"use_thinking_budget": True},
        {"custom_proc": True},
        # top_p < 1.0 without top_k <= 128
        {"top_k": 0, "top_p": 0.95},
        {"top_k": 256, "top_p": 0.95},
        # min_p > 0 without top_k <= 128
        {"top_k": 0, "top_p": 1.0, "min_p": 0.05},
    ):
        sampler = _make_mock_sampler(vocab_size=org_vocab, temperature=0.7, **kw)
        w0, w1, _ = _run_two_rank(
            raw,
            org_vocab_size=org_vocab,
            pad_tail=24,
            tree_round=tree_round,
            sampler=sampler,
            batch=batch,
        )
        assert w0 is None and w1 is None

    # 2. tp_size != 2 fails closed.
    m_tp1 = _MockModel(raw[:, :512], org_vocab_size=org_vocab, vocab_start=0, tp_size=1)
    assert (
        tp2_local_tree_winners(
            m_tp1,
            torch.zeros((16, 64), dtype=torch.bfloat16),
            TreeRound(tree=tree_round.tree, sampled=False),
            None,
            batch,
        )
        is None
    )


def _make_multi_req_sampler(
    *,
    vocab_size: int,
    temperatures: list[float],
    top_ks: list[int],
    top_ps: list[float],
    min_ps: list[float],
    seeds: list[int],
    use_fp64: bool = False,
    logprobs: bool = False,
    prefill_lens: list[int] | None = None,
):
    n = len(temperatures)
    eff_ks = [vocab_size if (k <= 0 or k > vocab_size) else k for k in top_ks]

    class _Buf:
        def __init__(self, vals, dtype):
            self.np = np.array(vals)
            self.gpu = torch.tensor(vals, dtype=dtype)

    pf = prefill_lens if prefill_lens is not None else [1] * n
    ss = types.SimpleNamespace(
        temperature=_Buf(temperatures, torch.float32),
        top_k=_Buf(eff_ks, torch.int32),
        top_p=_Buf(top_ps, torch.float32),
        min_p=_Buf(min_ps, torch.float32),
        seeds=_Buf(seeds, torch.int64),
        vocab_size=vocab_size,
    )
    return types.SimpleNamespace(
        sampling_states=ss,
        logits_processors=[],
        thinking_budget_state=types.SimpleNamespace(
            enabled=False, use_thinking_budget=np.zeros(n, dtype=bool)
        ),
        use_fp64_gumbel=use_fp64,
        compute_nans=False,
        return_sampling_mask=False,
        trace_replay_state=None,
        get_logprobs_dims=lambda _idx: (5, 5) if logprobs else None,
        req_states=types.SimpleNamespace(
            prefill_len=types.SimpleNamespace(gpu=torch.tensor(pf, dtype=torch.int32))
        ),
    )


def _full_vocab_reference_rows(
    full_raw: torch.Tensor,
    *,
    org_vocab_size: int,
    row_req_idx: list[int],
    positions: torch.Tensor,
    temperatures: list[float],
    top_ks: list[int],
    top_ps: list[float],
    min_ps: list[float],
    seeds: list[int],
    use_fp64: bool = False,
) -> torch.Tensor:
    capped = scale_and_soft_cap(full_raw[:, :org_vocab_size].clone(), 0.196116, 20.0)
    keys = torch.arange(org_vocab_size, dtype=torch.int64)
    work_dtype = torch.float64 if use_fp64 else torch.float32
    winners = torch.empty(full_raw.shape[0], dtype=torch.int64)
    for r in range(full_raw.shape[0]):
        qi = row_req_idx[r]
        t = temperatures[qi]
        if t <= 0.0:
            winners[r] = int(capped[r].argmax().item())
            continue
        row = capped[r].float() / t
        mp = min_ps[qi]
        if mp > 0.0:
            row = row.masked_fill(row < row.max() + float(np.log(mp)), -float("inf"))
        tk = top_ks[qi]
        tp = top_ps[qi]
        if (0 < tk < org_vocab_size) or tp < 1.0:
            s_vals, s_idx = row.sort(descending=False, stable=True)
            if 0 < tk < org_vocab_size:
                kth = s_vals[org_vocab_size - tk]
                s_vals = s_vals.masked_fill(s_vals < kth, -float("inf"))
            if tp < 1.0:
                probs = s_vals.softmax(dim=-1)
                csum = probs.cumsum(dim=-1)
                mask = csum <= (1.0 - tp)
                mask[-1] = False
                s_vals = s_vals.masked_fill(mask, -float("inf"))
            row = row.scatter(0, s_idx, s_vals)
        row_w = row.to(work_dtype)
        g = murmur3_gumbel_cpu(
            seeds[qi], int(positions[r].item()), keys, use_fp64=use_fp64
        ).to(work_dtype)
        noised = torch.where(torch.isfinite(row_w), row_w + g, -torch.inf)
        winners[r] = int(noised.argmax().item())
    return winners


@pytest.mark.parametrize("use_fp64", [False, True])
def test_multi_req_dynamic_tree_homogeneous_and_mixed_bit_exact(use_fp64: bool):
    """TP2 local lm_head matches full-vocab all-gather bit-for-bit on c=4
    dynamic batched trees (homogeneous BetterBench AND mixed greedy+sampled)."""
    torch.manual_seed(909)
    org_vocab = 1000
    pad_tail = 24
    counts = [12, 8, 7, 5]
    total_rows = sum(counts)
    offsets = [0, 12, 20, 27, 32]
    raw = (torch.randn(total_rows, org_vocab + pad_tail) * 3.0).to(torch.bfloat16)
    raw[:, org_vocab:] = torch.tensor(100.0, dtype=torch.bfloat16)

    depths = torch.cat([torch.arange(c, dtype=torch.int64) for c in counts])
    parents = torch.cat([torch.arange(-1, c - 1, dtype=torch.int64) for c in counts])
    ancestors = torch.cat(
        [
            torch.tensor([(1 << (u + 1)) - 1 for u in range(c)], dtype=torch.int64)
            for c in counts
        ]
    )
    tree = DeviceDraftTree(
        tokens=torch.arange(total_rows, dtype=torch.int64),
        parents=parents,
        depths=depths,
        ancestors=ancestors,
        num_reqs=4,
        rows_per_req=max(counts),
        row_offsets=torch.tensor(offsets, dtype=torch.int32),
        row_counts=torch.tensor(counts, dtype=torch.int32),
        row_seg_starts=torch.cat(
            [
                torch.full((c,), offsets[i], dtype=torch.int32)
                for i, c in enumerate(counts)
            ]
        ),
        row_seg_lens=torch.cat(
            [torch.full((c,), c, dtype=torch.int32) for c in counts]
        ),
    )
    tree_round = TreeRound(tree=tree, sampled=True, num_reqs=4, rows_per_req=12)
    row_req = [i for i, c in enumerate(counts) for _ in range(c)]
    anchor_pos = torch.tensor([10, 40, 80, 120], dtype=torch.int64)
    batch_pos = torch.cat(
        [
            anchor_pos[i] + torch.arange(c, dtype=torch.int64)
            for i, c in enumerate(counts)
        ]
    )
    batch = types.SimpleNamespace(
        num_reqs=4,
        idx_mapping=torch.arange(4, dtype=torch.int64),
        idx_mapping_np=np.arange(4, dtype=np.int64),
        expanded_idx_mapping=torch.tensor(row_req, dtype=torch.int64),
        positions=batch_pos,
    )
    tree_pos = tree.positions(anchor_pos, torch.device("cpu"))

    # Case A: Homogeneous BetterBench (T=0.7, top_p=0.95, top_k=20) on c=4!
    temps_a = [0.7, 0.7, 0.7, 0.7]
    ks_a = [20, 20, 20, 20]
    ps_a = [0.95, 0.95, 0.95, 0.95]
    mps_a = [0.0, 0.0, 0.0, 0.0]
    seeds_a = [11, 22, 33, 44]
    sampler_a = _make_multi_req_sampler(
        vocab_size=org_vocab,
        temperatures=temps_a,
        top_ks=ks_a,
        top_ps=ps_a,
        min_ps=mps_a,
        seeds=seeds_a,
        use_fp64=use_fp64,
    )
    w0, w1, nbytes = _run_two_rank(
        raw,
        org_vocab_size=org_vocab,
        pad_tail=pad_tail,
        tree_round=tree_round,
        sampler=sampler_a,
        batch=batch,
    )
    ref_a = _full_vocab_reference_rows(
        raw,
        org_vocab_size=org_vocab,
        row_req_idx=row_req,
        positions=tree_pos,
        temperatures=temps_a,
        top_ks=ks_a,
        top_ps=ps_a,
        min_ps=mps_a,
        seeds=seeds_a,
        use_fp64=use_fp64,
    )
    assert w0 is not None and w1 is not None
    assert torch.equal(w0, w1) and torch.equal(w0, ref_a)
    assert nbytes == [2 * total_rows * 20 * 4]  # 5.12 KB vs 12.9 MB full gather!

    # Case B: Heterogeneous mixed batch (greedy + different top_k/top_p/min_p).
    temps_b = [0.0, 0.7, 0.9, 0.8]
    ks_b = [0, 20, 10, 32]
    ps_b = [1.0, 0.95, 1.0, 0.9]
    mps_b = [0.0, 0.0, 0.05, 0.0]
    seeds_b = [101, 202, 303, 404]
    sampler_b = _make_multi_req_sampler(
        vocab_size=org_vocab,
        temperatures=temps_b,
        top_ks=ks_b,
        top_ps=ps_b,
        min_ps=mps_b,
        seeds=seeds_b,
        use_fp64=use_fp64,
    )
    wb0, wb1, nb_b = _run_two_rank(
        raw,
        org_vocab_size=org_vocab,
        pad_tail=pad_tail,
        tree_round=tree_round,
        sampler=sampler_b,
        batch=batch,
    )
    ref_b = _full_vocab_reference_rows(
        raw,
        org_vocab_size=org_vocab,
        row_req_idx=row_req,
        positions=tree_pos,
        temperatures=temps_b,
        top_ks=ks_b,
        top_ps=ps_b,
        min_ps=mps_b,
        seeds=seeds_b,
        use_fp64=use_fp64,
    )
    assert wb0 is not None and wb1 is not None
    assert torch.equal(wb0, wb1) and torch.equal(wb0, ref_b)
    assert nb_b == [2 * total_rows * 32 * 4]


def test_tp2_local_sample_ar_and_greedy_chain_and_packed_drafter_topk(monkeypatch):
    """Non-tree AR/prefill, greedy chain verify, and drafter 1-gather top-k."""
    from vllm.model_executor.layers import logits_processor as lp_mod
    from vllm.v1.worker.gpu.spec_decode.dflash2 import tp2_local_lm_head as mod
    from vllm.v1.worker.gpu.spec_decode.dflash2.tp2_local_lm_head import (
        tp2_local_sample,
    )

    monkeypatch.delenv("VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS", raising=False)
    assert envs.VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS is False

    torch.manual_seed(777)
    org_vocab = 1000
    pad_tail = 24
    shard_size = (org_vocab + pad_tail) // 2

    # 1. AR / prefill final-token sampling (c=4, BetterBench T=0.7 top_k=20 top_p=0.95).
    raw_ar = (torch.randn(4, org_vocab + pad_tail) * 3.0).to(torch.bfloat16)
    m0 = _MockModel(raw_ar[:, :shard_size], org_vocab_size=org_vocab, vocab_start=0)
    m1 = _MockModel(
        raw_ar[:, shard_size:],
        org_vocab_size=org_vocab,
        vocab_start=shard_size,
        num_pad=pad_tail,
    )
    temps = [0.7, 0.7, 0.7, 0.7]
    ks = [20, 20, 20, 20]
    ps = [0.95, 0.95, 0.95, 0.95]
    mps = [0.0, 0.0, 0.0, 0.0]
    seeds = [7, 8, 9, 10]
    sampler = _make_multi_req_sampler(
        vocab_size=org_vocab,
        temperatures=temps,
        top_ks=ks,
        top_ps=ps,
        min_ps=mps,
        seeds=seeds,
        prefill_lens=[5, 5, 5, 10],  # req 3 is mid-chunked-prefill -> num_sampled=0!
    )
    batch_ar = types.SimpleNamespace(
        num_reqs=4,
        num_draft_tokens=0,
        idx_mapping=torch.arange(4, dtype=torch.int64),
        idx_mapping_np=np.arange(4, dtype=np.int64),
        expanded_idx_mapping=torch.arange(4, dtype=torch.int64),
        positions=torch.tensor([12, 24, 36, 4], dtype=torch.int64),
        logits_indices=torch.arange(4, dtype=torch.int64),
        seq_lens=torch.tensor([13, 25, 37, 5], dtype=torch.int32),
        cu_num_logits=torch.arange(5, dtype=torch.int32),
    )

    def _run_sample_two_rank(m_a, m_b, samp, b, rs=None):
        h = torch.zeros((m_a.lm_head._shard_logits.shape[0], 64), dtype=torch.bfloat16)
        r0_buf: list[torch.Tensor] = []
        r1_buf: list[torch.Tensor] = []
        nbytes: list[int] = []

        def _ag_probe(t, dim=0):
            r0_buf.append(t.clone())
            return torch.cat([t, t], dim=dim)

        def _ag_r1(t, dim=0):
            r1_buf.append(t.clone())
            return torch.cat([r0_buf[len(r1_buf) - 1], t], dim=dim)

        def _ag_r0(t, dim=0):
            nbytes.append(t.numel() * t.element_size())
            return torch.cat([t, r1_buf[len(nbytes) - 1]], dim=dim)

        p0 = tp2_local_sample(m_a, h, samp, b, rs, all_gather_fn=_ag_probe)
        if p0 is None:
            p1 = tp2_local_sample(m_b, h, samp, b, rs, all_gather_fn=_ag_probe)
            assert p1 is None
            return None, None, []
        o1 = tp2_local_sample(m_b, h, samp, b, rs, all_gather_fn=_ag_r1)
        o0 = tp2_local_sample(m_a, h, samp, b, rs, all_gather_fn=_ag_r0)
        return o0, o1, nbytes

    def _fake_num_sampled_and_rejected(
        num_s, seq_lens, cu, idx_map, pf, single_token=False
    ):
        done = seq_lens >= pf[idx_map]
        base = torch.ones_like(seq_lens) if single_token else num_s
        ns = torch.where(done, base, torch.zeros_like(seq_lens)).to(torch.int32)
        if single_token:
            nr = torch.zeros_like(seq_lens, dtype=torch.int32)
        else:
            nr = ((cu[1:] - cu[:-1]) - ns).to(torch.int32)
        return ns, nr

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.input_batch.get_num_sampled_and_rejected",
        _fake_num_sampled_and_rejected,
    )

    out0, out1, nb_ar = _run_sample_two_rank(m0, m1, sampler, batch_ar)
    ref_ar = _full_vocab_reference_rows(
        raw_ar,
        org_vocab_size=org_vocab,
        row_req_idx=[0, 1, 2, 3],
        positions=batch_ar.positions,
        temperatures=temps,
        top_ks=ks,
        top_ps=ps,
        min_ps=mps,
        seeds=seeds,
    )
    assert out0 is not None and out1 is not None
    assert torch.equal(out0.sampled_token_ids.squeeze(-1), ref_ar)
    assert torch.equal(out0.sampled_token_ids, out1.sampled_token_ids)
    assert out0.num_sampled.tolist() == [1, 1, 1, 0]
    assert nb_ar == [2 * 4 * 20 * 4]

    # Logprobs requested -> fails closed!
    sampler_lp = _make_multi_req_sampler(
        vocab_size=org_vocab,
        temperatures=temps,
        top_ks=ks,
        top_ps=ps,
        min_ps=mps,
        seeds=seeds,
        logprobs=True,
    )
    lp0, lp1, _ = _run_sample_two_rank(m0, m1, sampler_lp, batch_ar)
    assert lp0 is None and lp1 is None

    # 2. Greedy drafted linear chain verification (c=2, K=7 -> 16 rows).
    raw_ch = (torch.randn(16, org_vocab + pad_tail) * 3.0).to(torch.bfloat16)
    ch0 = _MockModel(raw_ch[:, :shard_size], org_vocab_size=org_vocab, vocab_start=0)
    ch1 = _MockModel(
        raw_ch[:, shard_size:],
        org_vocab_size=org_vocab,
        vocab_start=shard_size,
        num_pad=pad_tail,
    )
    ref_ch = scale_and_soft_cap(raw_ch[:, :org_vocab].clone(), 0.196116, 20.0).argmax(
        dim=-1
    )
    # Req 0 matches 3 drafts then diverges at draft 3 -> num_sampled = 4.
    # Req 1 matches all 7 drafts -> num_sampled = 8 (full + bonus).
    draft_s = torch.full((16,), 999999, dtype=torch.int32)
    draft_s[0] = 5
    draft_s[1:4] = ref_ch[0:3].to(torch.int32)
    draft_s[8] = 6
    draft_s[9:16] = ref_ch[8:15].to(torch.int32)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler.gather_draft_sampled",
        lambda *_a, **_kw: (draft_s, torch.arange(16, dtype=torch.int64)),
    )
    sampler_g = _make_multi_req_sampler(
        vocab_size=org_vocab,
        temperatures=[0.0, 0.0],
        top_ks=[0, 0],
        top_ps=[1.0, 1.0],
        min_ps=[0.0, 0.0],
        seeds=[1, 2],
        prefill_lens=[1, 1],
    )
    batch_ch = types.SimpleNamespace(
        num_reqs=2,
        num_draft_tokens=14,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
        idx_mapping_np=np.array([0, 1], dtype=np.int64),
        expanded_idx_mapping=torch.tensor([0] * 8 + [1] * 8, dtype=torch.int64),
        expanded_local_pos=torch.tensor(list(range(8)) * 2, dtype=torch.int32),
        input_ids=draft_s,
        positions=torch.arange(16, dtype=torch.int64),
        logits_indices=torch.arange(16, dtype=torch.int64),
        seq_lens=torch.tensor([20, 20], dtype=torch.int32),
        cu_num_logits=torch.tensor([0, 8, 16], dtype=torch.int32),
    )
    rs = types.SimpleNamespace(
        num_speculative_steps=7,
        watermark_key=None,
        fly_window_size=0,
        synthetic_conditional_rates=None,
    )
    co0, co1, nb_ch = _run_sample_two_rank(ch0, ch1, sampler_g, batch_ch, rs=rs)
    assert co0 is not None and co1 is not None
    assert nb_ch == [16 * 8]  # 128 B instead of 6.47 MB!
    assert co0.num_sampled.tolist() == [4, 8]
    assert co0.num_rejected.tolist() == [4, 0]
    assert torch.equal(co0.sampled_token_ids[0, :4], ref_ch[0:4])
    assert torch.equal(co0.sampled_token_ids[1, :8], ref_ch[8:16])

    # Sampled drafted chain fails closed cleanly!
    sampler_s = _make_multi_req_sampler(
        vocab_size=org_vocab,
        temperatures=[0.7, 0.7],
        top_ks=[20, 20],
        top_ps=[0.95, 0.95],
        min_ps=[0.0, 0.0],
        seeds=[1, 2],
    )
    sc0, sc1, _ = _run_sample_two_rank(ch0, ch1, sampler_s, batch_ch, rs=rs)
    assert sc0 is None and sc1 is None

    # 3. Drafter LogitsProcessor.get_top_k_tokens 1-gather packed path vs 2-gather!
    raw_d = (torch.randn(15, org_vocab + pad_tail) * 2.5).to(torch.bfloat16)
    lp = object.__new__(lp_mod.LogitsProcessor)
    lp.org_vocab_size = org_vocab
    lp.vocab_size = org_vocab + pad_tail
    lp.scale = 0.25
    lp.soft_cap = 20.0
    lp.logits_as_input = False
    lp.head_dtype = None
    lp.allow_quantized_head = False
    lm0 = _MockLMHead(raw_d[:, :shard_size], vocab_start=0, tp_size=2)
    lm1 = _MockLMHead(
        raw_d[:, shard_size:], vocab_start=shard_size, num_pad=pad_tail, tp_size=2
    )
    lp._apply_head = lambda lm, _h, _b: lm._shard_logits.clone()

    def _run_drafter_topk(packed_flag: bool):
        monkeypatch.setattr(
            envs, "VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS", packed_flag
        )
        r0_calls: list[torch.Tensor] = []
        r1_calls: list[torch.Tensor] = []
        count = [0]

        def _ag0_probe(t, dim=-1):
            r0_calls.append(t.clone())
            return torch.cat([t, t], dim=dim)

        def _ag1(t, dim=-1):
            r1_calls.append(t.clone())
            return torch.cat([r0_calls[len(r1_calls) - 1], t], dim=dim)

        def _ag0(t, dim=-1):
            count[0] += 1
            return torch.cat([t, r1_calls[count[0] - 1]], dim=dim)

        h = torch.zeros((15, 64), dtype=torch.bfloat16)
        monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", _ag0_probe)
        lp.get_top_k_tokens(lm0, h, 16)
        monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", _ag1)
        ids1, vals1 = lp.get_top_k_tokens(lm1, h, 16)
        monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", _ag0)
        ids0, vals0 = lp.get_top_k_tokens(lm0, h, 16)
        assert torch.equal(ids0, ids1) and torch.equal(vals0, vals1)
        return ids0, vals0, count[0]

    ids_old, vals_old, calls_old = _run_drafter_topk(False)
    ids_new, vals_new, calls_new = _run_drafter_topk(True)
    assert calls_old == 2 and calls_new == 1
    assert torch.equal(ids_new, ids_old)
    assert torch.equal(vals_new, vals_old)
    assert mod._chain_accept_from_winners_kernel is not None


def test_real_sampler_and_logits_processor_states_no_attr_errors(monkeypatch):
    """Regression for xtx-g1-78: instantiate the REAL `Sampler`, `RequestState`,
    `BadWordsState`, `LogitBiasState`, `PenaltiesState`, and
    `ThinkingBudgetState` (zero mocks!) and verify `_has_active_token_processors`
    and `_classify_batch_sampling` match every real attribute cleanly."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu import buffer_utils as buf_mod
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.dflash2.tp2_local_lm_head import (
        _classify_batch_sampling,
        _has_active_token_processors,
    )
    from vllm.v1.worker.gpu.states import RequestState

    # Allow UvaBuffer to run on CPU-only test runners without pinned memory.
    real_zeros = torch.zeros

    def _cpu_zeros(*args, **kwargs):
        kwargs["pin_memory"] = False
        if kwargs.get("device") == "":
            kwargs["device"] = "cpu"
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(buf_mod.torch, "zeros", _cpu_zeros)
    monkeypatch.setattr(
        buf_mod,
        "get_uva_tensor",
        lambda t: t,
        raising=False,
    )
    def _cpu_uva_init(self, size, dtype):
        self.cpu = real_zeros(size, dtype=dtype, device="cpu")
        self.np = self.cpu.numpy()

    monkeypatch.setattr(buf_mod, "is_uva_available", lambda: False)
    monkeypatch.setattr(buf_mod.UvaBuffer, "__init__", _cpu_uva_init)
    monkeypatch.setattr(buf_mod.UvaBuffer, "uva", lambda self: self.cpu)

    req_states = RequestState(
        max_num_reqs=8,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=15,
        vocab_size=1024,
        device=torch.device("cpu"),
    )
    reasoning_cfg = types.SimpleNamespace(
        reasoning_start_token_ids=[10],
        natural_reasoning_end_token_ids=[11],
        reasoning_end_token_ids=[12],
    )
    vcfg = types.SimpleNamespace(
        speculative_config=None,
        reasoning_config=reasoning_cfg,
    )
    sampler = Sampler(
        vcfg,
        max_num_reqs=8,
        vocab_size=1024,
        device=torch.device("cpu"),
        req_states=req_states,
    )

    # Clean greedy (slot 0) and BetterBench sampled (slot 1): pass!
    sampler.add_request(0, SamplingParams(temperature=0.0))
    sampler.add_request(1, SamplingParams(temperature=0.7, top_k=20, top_p=0.95))
    assert not _has_active_token_processors(sampler, np.array([0, 1]))
    cls_g = _classify_batch_sampling(sampler, np.array([0]))
    assert cls_g is not None and cls_g[0] == "greedy"
    cls_bb = _classify_batch_sampling(sampler, np.array([1]))
    assert cls_bb is not None and cls_bb[0] == "topk" and cls_bb[1] == 20
    cls_mix = _classify_batch_sampling(sampler, np.array([0, 1]))
    assert cls_mix is not None and cls_mix[0] == "topk" and cls_mix[1] == 20

    # Real BadWordsState active (slot 2): fails closed cleanly!
    sp_bw = SamplingParams(temperature=0.7, top_k=20)
    sp_bw._bad_words_token_ids = [[5, 6]]
    sampler.add_request(2, sp_bw)
    assert _has_active_token_processors(sampler, np.array([2]))
    assert _classify_batch_sampling(sampler, np.array([2])) is None
    assert not _has_active_token_processors(sampler, np.array([0, 1]))

    # Real LogitBiasState active (slot 3): fails closed cleanly!
    sampler.add_request(
        3, SamplingParams(temperature=0.7, top_k=20, logit_bias={3: 1.5})
    )
    assert _has_active_token_processors(sampler, np.array([3]))
    assert _classify_batch_sampling(sampler, np.array([3])) is None

    # Real PenaltiesState active (slot 4): fails closed cleanly!
    sampler.add_request(
        4, SamplingParams(temperature=0.7, top_k=20, repetition_penalty=1.1)
    )
    assert _has_active_token_processors(sampler, np.array([4]))
    assert _classify_batch_sampling(sampler, np.array([4])) is None

    # Real ThinkingBudgetState active (slot 5): fails closed cleanly!
    sp_tb = SamplingParams(temperature=0.7, top_k=20)
    sp_tb.thinking_token_budget = 64
    sampler.add_request(5, sp_tb)
    assert _has_active_token_processors(sampler, np.array([5]))
    assert _classify_batch_sampling(sampler, np.array([5])) is None


@pytest.mark.parametrize("use_fp64", [False, True])
def test_reduce_tp2_val_id_zero_sync_and_exact_tie_nan(monkeypatch, use_fp64: bool):
    """Regression for cr97-g0-63 greedy chat sync stall: `_reduce_tp2_val_id`
    must NEVER evaluate a tensor as Python bool (no `if has_nan.any():` sync!)
    and must break ties & NaNs identically to full-vocab argmax."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.tp2_local_lm_head import (
        _reduce_tp2_val_id,
    )

    dt = torch.float64 if use_fp64 else torch.float32
    v0 = torch.tensor(
        [5.0, 5.0, 4.0, float("nan"), 1.0, float("nan"), -float("inf")], dtype=dt
    )
    v1 = torch.tensor(
        [5.0, 6.0, 3.0, 100.0, float("nan"), float("nan"), -float("inf")], dtype=dt
    )
    i0 = torch.tensor([10, 11, 12, 13, 14, 15, 16], dtype=torch.int64)
    i1 = torch.tensor([1010, 1011, 1012, 1013, 1014, 1015, 1016], dtype=torch.int64)
    # Expected winners:
    #   row 0: tie 5.0==5.0 -> rank 0 (10)
    #   row 1: 6.0 > 5.0    -> rank 1 (1011)
    #   row 2: 4.0 > 3.0    -> rank 0 (12)
    #   row 3: NaN vs 100   -> rank 0 (13)
    #   row 4: 1.0 vs NaN   -> rank 1 (1014)
    #   row 5: NaN vs NaN   -> rank 0 (15)
    #   row 6: -inf == -inf -> rank 0 (16)
    expected = torch.tensor([10, 1011, 12, 13, 1014, 15, 16], dtype=torch.int64)

    def _forbid_bool(_self):
        raise AssertionError("Hidden GPU->CPU sync via Tensor.__bool__!")

    monkeypatch.setattr(torch.Tensor, "__bool__", _forbid_bool)

    def _ag(packed, dim=0):
        # Simulate rank 0 (packed) + rank 1 (built from v1, i1).
        if use_fp64:
            p1 = torch.stack((v1.view(torch.int64), i1), dim=-1).contiguous()
        else:
            p1 = torch.stack(
                (v1.view(torch.int32), i1.to(torch.int32)), dim=-1
            ).contiguous()
        return torch.cat([packed, p1], dim=dim)

    got = _reduce_tp2_val_id(v0, i0, _ag, tp_size=2, use_fp64=use_fp64)
    assert torch.equal(got, expected)
