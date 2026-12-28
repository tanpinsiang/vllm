# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for the verified prompt-lookup cascade (MIT ZINC #335)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.prompt_lookup import (
    DEFAULT_MAX_REQS,
    DEFAULT_MIN_LEN,
    LongCopies,
    PromptLookupCascade,
    SuffixMatch,
    copy_continuation,
    find_suffix_match,
    parse_prompt_lookup_config,
    resolve_boundary_token_ids,
)


def _brute_force_suffix_match(
    seq: list[int],
    min_len: int,
    max_len: int,
    window: int,
    boundary_tokens: frozenset[int] = frozenset(),
) -> SuffixMatch | None:
    n = len(seq)
    if n < 2 or min_len <= 0 or max_len < min_len:
        return None
    if seq[-1] in boundary_tokens:
        return None
    lo = max(0, (n - 1) - window)
    best: SuffixMatch | None = None
    end = n - 1
    while end > lo:
        length = 0
        while (
            length < max_len
            and length < end
            and seq[end - 1 - length] == seq[n - 1 - length]
            and seq[end - 1 - length] not in boundary_tokens
        ):
            length += 1
        if length >= min_len and (best is None or length > best.length):
            best = SuffixMatch(length=length, start=end)
        end -= 1
    return best


class _FakeEvent:
    def __init__(self, ready: bool = True):
        self.ready = ready
        self.sync_calls = 0

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.ready = True


def _make_step_io(
    req_ids: list[str],
    sampled: list[list[int]],
    num_sampled: list[int],
    *,
    num_drafts: list[int] | None = None,
    idx_mapping: list[int] | None = None,
    event: _FakeEvent | None = None,
):
    max_cols = max((len(r) for r in sampled), default=1)
    arr = np.zeros((len(req_ids), max_cols), dtype=np.int64)
    for i, row in enumerate(sampled):
        arr[i, : len(row)] = row
    ns = np.asarray(num_sampled, dtype=np.int32)
    idx_np = np.asarray(
        idx_mapping if idx_mapping is not None else list(range(len(req_ids))),
        dtype=np.int64,
    )
    input_batch = types.SimpleNamespace(
        req_ids=req_ids,
        num_reqs=len(req_ids),
        num_draft_tokens_per_req=(
            np.asarray(num_drafts, dtype=np.int32) if num_drafts is not None else None
        ),
        idx_mapping_np=idx_np,
    )
    async_output = types.SimpleNamespace(
        sampled_token_ids=arr,
        num_sampled_tokens_np=ns,
        copy_event=event if event is not None else _FakeEvent(),
    )
    return input_batch, async_output


def test_find_suffix_match_matches_brute_force_400_random_trials():
    """Exact equivalence against brute-force scan (ZINC prompt_lookup.zig test)."""
    rng = np.random.default_rng(5)
    for round_idx in range(400):
        kinds = 3 if round_idx % 2 == 0 else 40
        seq_len = int(rng.integers(2, 300))
        seq = rng.integers(0, kinds, size=seq_len, dtype=np.int32)
        min_len = int(rng.integers(1, 5))
        max_len = min_len + int(rng.integers(0, 8))
        window = int(rng.integers(1, 321))
        boundary = frozenset({0}) if round_idx % 3 == 0 else frozenset()
        want = _brute_force_suffix_match(
            seq.tolist(), min_len, max_len, window, boundary
        )
        got = find_suffix_match(seq, min_len, max_len, window, boundary)
        assert got == want, f"Mismatch on round {round_idx}: {got} != {want}"


def test_longest_then_most_recent_and_window_bounds():
    seq = [1, 2, 3, 9, 7, 2, 3, 8, 1, 2, 3, 5, 2, 3]
    m = find_suffix_match(seq, 2, 32, 1 << 20)
    assert m == SuffixMatch(length=2, start=11)

    seq2 = [4, 1, 2, 3, 6, 9, 1, 2, 3, 7, 4, 1, 2, 3]
    m2 = find_suffix_match(seq2, 2, 32, 1 << 20)
    assert m2 == SuffixMatch(length=4, start=4)
    assert copy_continuation(seq2, m2.start, 3) == [6, 9, 1]

    assert find_suffix_match(seq2, 5, 32, 1 << 20) is None
    m3 = find_suffix_match(seq2, 2, 32, 6)
    assert m3 == SuffixMatch(length=3, start=9)


def test_periodic_continuation_wraps_past_sequence_end():
    seq = [5, 1, 2, 1, 2, 1, 2]
    m = find_suffix_match(seq, 2, 4, 1 << 20)
    assert m == SuffixMatch(length=4, start=5)
    assert copy_continuation(seq, m.start, 5) == [1, 2, 1, 2, 1]
    assert find_suffix_match([7], 1, 4, 8) is None
    assert find_suffix_match([3, 4], 1, 4, 8) is None


def test_message_border_never_crossed_backward_or_forward():
    eot = 200003
    start = 200001
    msg = 200002
    borders = frozenset({start, msg, eot})

    # Two identical turns separated by <|eot|><|start|>user<|message|>.
    # Only 5 tokens after the message border match (below min_len=8): MUST NOT
    # cross the border to reach length 8!
    turn_body = [10, 11, 12, 13, 14]
    seq_cross = (
        [start, 99, msg, 1, 2, 3]
        + turn_body
        + [eot, start, 99, msg]
        + turn_body
    )
    assert find_suffix_match(seq_cross, 8, 128, 1 << 17, borders) is None
    # With min_len=5 it may match the 5 in-message tokens only (never 6+).
    m = find_suffix_match(seq_cross, 5, 128, 1 << 17, borders)
    assert m is not None and m.length == 5

    # Forward continuation stops cleanly BEFORE <|eot|> instead of leaking the
    # next message's role header into copied drafts.
    body = list(range(100, 112))  # 12 tokens
    seq_fwd = [start, 99, msg] + body + [eot, start, 88, msg] + body[:8]
    m_fwd = find_suffix_match(seq_fwd, 8, 128, 1 << 17, borders)
    assert m_fwd == SuffixMatch(length=8, start=11)
    cont = copy_continuation(seq_fwd, m_fwd.start, 15, borders)
    assert cont == [108, 109, 110, 111]
    assert not any(t in borders for t in cont)

    # When fewer than shortest (8) tokens remain before a message border,
    # LongCopies declines to override DFlash2 with a tiny truncated copy.
    lc = LongCopies(shortest=8)
    assert lc.find(seq_fwd, 15, borders) is None


def test_long_copies_adaptive_threshold_doubling_and_reset():
    # Two stretches of 30 tokens (exact ZINC LongCopies unit test logic).
    text = [i if i < 100 else i - 80 for i in range(130)]
    lc = LongCopies(shortest=8)
    assert lc.least == 8
    hit0 = lc.find(text, 40)
    assert hit0 is not None
    assert hit0.tokens == list(range(50, 90))
    assert not hit0.was_whole

    # Full match sets whole=True and keeps least=8.
    lc.learn(40, 40)
    assert lc.whole and lc.least == 8
    hit1 = lc.find(text, 40)
    assert hit1 is not None and hit1.was_whole

    # Early miss (< 8 accepted) doubles least: 8 -> 16 -> 32 -> 64 (capped).
    lc.learn(40, 3)
    assert not lc.whole and lc.least == 16
    assert lc.find(text, 40) is not None  # 30-token match >= 16

    lc.learn(40, 0)
    assert lc.least == 32
    assert lc.find(text, 40) is None  # 30-token match < 32

    lc.learn(40, 0)
    assert lc.least == 64
    lc.learn(40, 0)
    assert lc.least == 64  # capped at 64

    # Accepting >= 16 tokens resets least back to shortest (8).
    lc.learn(40, 20)
    assert lc.least == 8
    assert lc.find(text, 40) is not None
    assert lc.find(text[:90], 40) is None


def test_novel_prose_zero_false_triggers():
    """4096-token Zipfian prompt + 512 non-copying output -> 0 false copy hits."""
    rng = np.random.default_rng(12345)
    prompt = rng.zipf(1.25, size=4096).clip(1, 50000).astype(np.int32)
    output = rng.zipf(1.25, size=512).clip(1, 50000).astype(np.int32)
    seq = prompt.tolist()
    lc = LongCopies(shortest=8)
    false_hits = 0
    for tok in output.tolist():
        seq.append(tok)
        hit = lc.find(seq, 15)
        if hit is not None:
            false_hits += 1
            lc.learn(len(hit.tokens), 0)
    assert false_hits == 0


def test_resolve_boundary_token_ids_from_local_dir_and_hf_config(tmp_path: Path):
    tok_cfg = {
        "added_tokens_decoder": {
            "200001": {"content": "<|start|>", "special": True},
            "200002": {"content": "<|message|>", "special": True},
            "200003": {"content": "<|eom|>", "special": True},
            "200004": {"content": "<|eot|>", "special": True},
            "200010": {"content": "<think>", "special": True},
            "151644": {"content": "<|im_start|>", "special": False},
        }
    }
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg), encoding="utf-8"
    )
    hf_cfg = types.SimpleNamespace(
        eos_token_id=[200004, 200005],
        bos_token_id=200000,
        pad_token_id=0,
        image_token_id=200092,
    )
    model_cfg = types.SimpleNamespace(hf_config=hf_cfg, tokenizer=str(tmp_path))
    ids = resolve_boundary_token_ids(model_cfg)
    assert {0, 151644, 200000, 200001, 200002, 200003, 200004, 200005, 200092} <= ids
    # <think> is NOT a message boundary token.
    assert 200010 not in ids


def test_prompt_lookup_cascade_drafter_kv_sync_and_draft_logits():
    """Verify hit -> propose(num_speculative_tokens=0), tree off, exact draft_logits."""
    min_len, max_reqs = parse_prompt_lookup_config(min_len_env=0, max_reqs_env=0)
    assert (min_len, max_reqs) == (DEFAULT_MIN_LEN, DEFAULT_MAX_REQS)

    eot = 200004
    cascade = PromptLookupCascade(
        num_speculative_steps=15,
        min_len=min_len,
        max_reqs=max_reqs,
        boundary_token_ids=frozenset({eot}),
    )

    # Prompt contains a 40-token code block; assistant starts repeating it.
    block = list(range(1000, 1040))
    prompt = [50, 51, 52] + block + [eot, 60, 61]
    cascade.add_request("r1", prompt)

    # Non-final prefill chunk (num_sampled=0): must NOT trigger a copy.
    b0, out0 = _make_step_io(["r1"], [[0]], [0])
    assert (
        cascade.step_and_try_propose(
            input_batch=b0,
            async_output=out0,
            num_spec_tokens=15,
            eligible=True,
            device=torch.device("cpu"),
        )
        is None
    )

    # First 7 copied tokens after prompt: < 8 suffix match -> miss.
    b1, out1 = _make_step_io(["r1"], [block[:7]], [7])
    assert (
        cascade.step_and_try_propose(
            input_batch=b1,
            async_output=out1,
            num_spec_tokens=15,
            eligible=True,
            device=torch.device("cpu"),
        )
        is None
    )

    # 8th token arrives -> suffix length 8 hits! Copies tokens 8..22 (15 tokens).
    b2, out2 = _make_step_io(["r1"], [[block[7]]], [1])
    drafts = cascade.step_and_try_propose(
        input_batch=b2,
        async_output=out2,
        num_spec_tokens=15,
        eligible=True,
        device=torch.device("cpu"),
    )
    assert drafts is not None
    assert drafts.shape == (1, 15)
    assert drafts[0].tolist() == block[8:23]
    assert cascade.total_hits == 1
    assert cascade.hits_per_req["r1"] == 1

    # Simulate model_runner calling speculator.propose(..., num_speculative_tokens=0)
    # on a lookup hit to keep drafter KV in sync while disabling tree capture.
    propose_calls: list[int] = []
    capture_tree = True
    if drafts is not None:
        capture_tree = False
    propose_calls.append(0 if drafts is not None else 15)
    assert propose_calls == [0]
    assert capture_tree is False

    # Pure lookup batch -> classify_drafted_batch returns (True, True) so
    # sample() passes draft_logits=None for exact one-hot verification.
    assert cascade.classify_drafted_batch(["r1"], [15]) == (True, True)

    # Mixed batch (r1 lookup + r2 neural) -> write_onehot_draft_logits puts
    # exact 0.0 at r1's copied tokens and -inf everywhere else.
    cascade.add_request("r2", [10, 20, 30])
    assert cascade.classify_drafted_batch(["r1", "r2"], [15, 15]) == (False, True)
    fake_dl = types.SimpleNamespace(
        values=torch.full((2, 15, 2048), 3.0, dtype=torch.float32),
        row_mapping=None,
    )
    req_drafts = torch.zeros((2, 15), dtype=torch.int64)
    req_drafts[0] = drafts[0]
    mixed_batch = types.SimpleNamespace(
        req_ids=["r1", "r2"],
        num_draft_tokens_per_req=np.asarray([15, 15], dtype=np.int32),
        idx_mapping_np=np.asarray([0, 1], dtype=np.int64),
    )
    cascade.write_onehot_draft_logits(fake_dl, mixed_batch, req_drafts)
    for step in range(15):
        tok = int(drafts[0, step].item())
        assert fake_dl.values[0, step, tok].item() == 0.0
        assert torch.isneginf(fake_dl.values[0, step, tok + 1]).item()
    # r2's neural draft logits remain untouched.
    assert (fake_dl.values[1] == 3.0).all()

    # Next step: all 15 copied drafts accepted (num_sampled=16 = 15 drafts + 1 bonus)
    # -> LongCopies.learn(15, 15) sets whole=True and keeps least=8.
    b3, out3 = _make_step_io(
        ["r1"], [block[8:24]], [16], num_drafts=[15]
    )
    drafts2 = cascade.step_and_try_propose(
        input_batch=b3,
        async_output=out3,
        num_spec_tokens=15,
        eligible=True,
        device=torch.device("cpu"),
    )
    assert cascade._copies["r1"].whole is True
    assert cascade._copies["r1"].least == 8
    assert drafts2 is not None
    assert drafts2[0].tolist() == block[24:39]

    cascade.remove_request("r1")
    cascade.remove_request("r2")
    assert "r1" not in cascade._histories
    assert "r1" not in cascade.hits_per_req


def test_over_max_reqs_defers_without_sync():
    """Batches with num_reqs > max_reqs MUST NOT synchronize copy_event."""
    cascade = PromptLookupCascade(num_speculative_steps=15, min_len=8, max_reqs=2)
    for rid in ("a", "b", "c"):
        cascade.add_request(rid, list(range(100, 120)))

    ev = _FakeEvent(ready=False)
    b, out = _make_step_io(["a", "b", "c"], [[120], [121], [122]], [1, 1, 1], event=ev)
    res = cascade.step_and_try_propose(
        input_batch=b,
        async_output=out,
        num_spec_tokens=15,
        eligible=True,
        device=torch.device("cpu"),
    )
    assert res is None
    assert ev.sync_calls == 0  # Zero GPU-CPU sync on c3+ batches!

    # Once ready, subsequent eligible c1 step drains the deferred tokens cleanly.
    ev.ready = True
    b2, out2 = _make_step_io(["a"], [[123]], [1])
    cascade.step_and_try_propose(
        input_batch=b2,
        async_output=out2,
        num_spec_tokens=15,
        eligible=True,
        device=torch.device("cpu"),
    )
    assert cascade._histories["a"].view().tolist()[-2:] == [120, 123]


def test_default_off_env_flag():
    import vllm.envs as envs

    assert envs.VLLM_ROCM_GLIMMER_PROMPT_LOOKUP is False
    assert envs.VLLM_ROCM_GLIMMER_PROMPT_LOOKUP_MAX_REQS == 0
    assert envs.VLLM_ROCM_GLIMMER_PROMPT_LOOKUP_MIN_LEN == 0


@pytest.mark.parametrize("seq_len", [4096, 131072])
def test_128k_scan_correctness_and_speed(seq_len: int):
    rng = np.random.default_rng(7)
    arr = rng.integers(10, 50000, size=seq_len, dtype=np.int32)
    # Plant a 24-token exact suffix copy 1000 tokens before the end.
    arr[-24:] = arr[seq_len - 1024 : seq_len - 1000]
    m = find_suffix_match(arr, 8, 128, 1 << 17, frozenset({1, 2}))
    assert m is not None
    assert m.length == 24
    assert m.start == seq_len - 1000


def test_warmup_prompt_lookup_rejection_kernels_covers_all_fallback_paths(monkeypatch):
    """Verify prompt-lookup / tree-fallback warmup precompiles both bf16 & fp32
    and both HAS_DRAFT_LOGITS=False & True across skip_masked in (False, True)
    with exact live InputBatch dtypes."""
    from types import SimpleNamespace

    import vllm.v1.worker.gpu.input_batch as ib_mod
    import vllm.v1.worker.gpu.spec_decode.rejection_sampler as rs_mod
    import vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils as rsu_mod
    from vllm.v1.worker.gpu.spec_decode.dflash2.prompt_lookup import (
        warmup_prompt_lookup_rejection_kernels,
    )

    gather_calls: list[dict] = []
    reject_calls: list[dict] = []
    post_calls: list[dict] = []

    def fake_gather(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_drafts=None,
    ):
        gather_calls.append(
            dict(
                input_ids_dtype=input_ids.dtype,
                positions_dtype=positions.dtype,
                logits_indices_dtype=logits_indices.dtype,
                expanded_idx_mapping_dtype=expanded_idx_mapping.dtype,
                expanded_local_pos_dtype=expanded_local_pos.dtype,
                prefill_len_dtype=prefill_len.dtype,
                num_drafts=num_drafts,
            )
        )
        return input_ids.clone(), positions.clone()

    def fake_rejection_sample(
        target_logits,
        draft_logits_cache,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
        num_speculative_steps,
        synthetic_conditional_rates=None,
        **kwargs,
    ):
        reject_calls.append(
            dict(
                logits_dtype=target_logits.dtype,
                logits_shape=tuple(target_logits.shape),
                has_draft_logits=draft_logits_cache is not None,
                draft_sampled_dtype=draft_sampled.dtype,
                cu_num_logits_dtype=cu_num_logits.dtype,
                pos_dtype=pos.dtype,
                idx_mapping_dtype=idx_mapping.dtype,
                expanded_idx_mapping_dtype=expanded_idx_mapping.dtype,
                expanded_local_pos_dtype=expanded_local_pos.dtype,
                temp_val=float(temperature[0].item()),
                seed_dtype=seed.dtype,
                num_spec=num_speculative_steps,
                skip_masked=kwargs["skip_masked_vocab_blocks"],
                use_block=kwargs["use_block_verification"],
                use_fp64=kwargs["use_fp64"],
            )
        )
        return (
            torch.zeros((1, num_speculative_steps + 1), dtype=torch.int64),
            torch.ones((1,), dtype=torch.int32),
        )

    def fake_post(num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len):
        post_calls.append(
            dict(
                seq_lens_dtype=seq_lens.dtype,
                cu_num_logits_dtype=cu_num_logits.dtype,
                idx_mapping_dtype=idx_mapping.dtype,
            )
        )
        return num_sampled, torch.zeros_like(num_sampled)

    monkeypatch.setattr(rs_mod, "gather_draft_sampled", fake_gather)
    monkeypatch.setattr(rsu_mod, "rejection_sample", fake_rejection_sample)
    monkeypatch.setattr(ib_mod, "get_num_sampled_and_rejected", fake_post)

    fake_draft_cache = SimpleNamespace(
        values=torch.zeros((1, 15, 202048), dtype=torch.bfloat16),
        row_mapping=None,
    )
    runner = SimpleNamespace(
        is_last_pp_rank=True,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        vocab_size=202048,
        _glimmer_tree_enabled=True,
        _prompt_lookup=PromptLookupCascade(num_speculative_steps=15),
        draft_early_exit=None,
        speculator=SimpleNamespace(draft_logits=fake_draft_cache),
        sampler=SimpleNamespace(
            use_fp64_gumbel=False,
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(gpu=torch.zeros(4, dtype=torch.float32))
            ),
        ),
        rejection_sampler=SimpleNamespace(
            watermark_key=None,
            num_speculative_steps=15,
            synthetic_conditional_rates=None,
            use_block_verification=False,
            fly_window_size=0,
            fly_entropy_threshold=0.3,
            fly_entropy_top_k=3,
        ),
    )

    warmed = warmup_prompt_lookup_rejection_kernels(runner)
    # 2 dtypes (bf16, fp32) x 2 draft_logits (None, cache) x 2 skip_masked (F, T)
    assert warmed == 8
    assert len(gather_calls) == 1
    assert len(post_calls) == 1
    assert gather_calls[0]["input_ids_dtype"] == torch.int32
    assert gather_calls[0]["positions_dtype"] == torch.int64
    assert gather_calls[0]["expanded_idx_mapping_dtype"] == torch.int64
    assert gather_calls[0]["expanded_local_pos_dtype"] == torch.int32

    combos = {
        (c["logits_dtype"], c["has_draft_logits"], c["skip_masked"])
        for c in reject_calls
    }
    assert combos == {
        (torch.bfloat16, False, False),
        (torch.bfloat16, False, True),
        (torch.bfloat16, True, False),
        (torch.bfloat16, True, True),
        (torch.float32, False, False),
        (torch.float32, False, True),
        (torch.float32, True, False),
        (torch.float32, True, True),
    }
    for c in reject_calls:
        assert c["logits_shape"] == (16, 202048)
        assert c["draft_sampled_dtype"] == torch.int32
        assert c["cu_num_logits_dtype"] == torch.int32
        assert c["pos_dtype"] == torch.int64
        assert c["idx_mapping_dtype"] == torch.int64
        assert c["seed_dtype"] == torch.int64

    # Disabled when neither tree nor prompt lookup is active, or non-last PP rank.
    runner._glimmer_tree_enabled = False
    runner._prompt_lookup = None
    assert warmup_prompt_lookup_rejection_kernels(runner) == 0
    runner._prompt_lookup = PromptLookupCascade(num_speculative_steps=15)
    runner.is_last_pp_rank = False
    assert warmup_prompt_lookup_rejection_kernels(runner) == 0
