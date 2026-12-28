# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for dynamic confidence-weighted batched trees (MIT ZINC)."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

import vllm.envs as envs
from vllm.v1.worker.gpu.spec_decode.dflash2.tree import (
    DEFAULT_TRUST_TABLE,
    DeviceDraftTree,
    follow_device_path,
    follow_dynamic_device_path,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_dynamic import (
    DYNAMIC_TREE_MAX_TOTAL_ROWS,
    DynamicBatchedTreeBuffers,
    DynamicBudgetChooser,
    batched_dynamic_graph_paths,
    parse_dynamic_tree_budget,
    stage_varlen_linear_paths,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
    TreeRound,
    parse_batched_tree_max_reqs,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_sampling import (
    apply_tree_penalties,
    apply_tree_thinking_budget,
    sample_tree_winners,
)
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler


def _make_heterogeneous_lattice(
    sharpness_per_req: list[float],
    max_steps: int = 15,
    seed: int = 42,
    vocab: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build lattices where high-sharpness requests are confident and
    low-sharpness requests have flat/uncertain distributions."""
    b = len(sharpness_per_req)
    g = torch.Generator().manual_seed(seed)
    ids = torch.empty((b, max_steps, 16), dtype=torch.int64)
    scores = torch.zeros((b, max_steps, 16, 16), dtype=torch.float32)
    anchors = torch.arange(10, 10 + b, dtype=torch.int64)
    for req, sharp in enumerate(sharpness_per_req):
        for s in range(max_steps):
            ids[req, s] = torch.randperm(vocab - 20, generator=g)[:16] + 20
            # Candidate 0 is dominant when sharp is high; near-uniform when low.
            base = torch.randn((16, 16), generator=g, dtype=torch.float32) * 0.2
            base[:, 0] += sharp
            scores[req, s] = base
    return ids, scores, anchors


@pytest.mark.parametrize("budget", [32, 48])
def test_confident_requests_receive_more_rows_and_beat_uniform(budget: int):
    """Confident requests get up to 16 rows while uncertain ones get fewer."""
    # c4: req 0 & 1 highly confident (sharp=8.0, 5.0), req 2 & 3 uncertain (0.0).
    ids, scores, anchors = _make_heterogeneous_lattice([8.0, 5.0, 0.0, 0.0], seed=11)
    buf = DynamicBatchedTreeBuffers(
        torch.device("cpu"), max_reqs=8, fixed_budget=budget
    )
    alloc = buf.allocate(ids, scores, anchors, num_reqs=4)

    counts = alloc.row_counts_cpu
    assert sum(counts) == budget
    assert all(1 <= c <= 16 for c in counts)
    # Confident requests strictly out-allocate uncertain requests!
    assert counts[0] > counts[2] and counts[0] > counts[3]
    assert counts[1] > counts[2] and counts[1] > counts[3]
    assert counts[0] == 16  # maxed out at per-request cap

    # Verify prefix-closed topology (parent < node) for every request.
    tree = alloc.tree
    assert tree.is_dynamic
    offs = alloc.row_offsets_cpu
    assert offs[0] == 0 and offs[-1] == budget
    for req in range(4):
        r0, r1 = offs[req], offs[req + 1]
        assert r1 - r0 == counts[req]
        assert int(tree.parents[r0].item()) == -1
        assert int(tree.depths[r0].item()) == 0
        for u in range(1, counts[req]):
            p = int(tree.parents[r0 + u].item())
            assert 0 <= p < u
            got_d = int(tree.depths[r0 + u].item())
            assert got_d == int(tree.depths[r0 + p].item()) + 1

    # Compare expected accepted tokens against uniform (budget // 4 per req).
    uniform_r = budget // 4
    w = scores.float().log_softmax(-1)
    uniform_exp = 0.0
    for req in range(4):
        # Greedy best-first expected tokens for uniform_r rows on req.
        sub_buf = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=1)
        sub_alloc = sub_buf.allocate(
            ids[req : req + 1],
            scores[req : req + 1],
            anchors[req : req + 1],
            num_reqs=1,
            fixed_budget=uniform_r,
        )
        uniform_exp += sub_alloc.expected_tokens
    assert w.shape[0] == 4
    assert alloc.expected_tokens > uniform_exp + 1.0


def test_c8_sharing_64_rows_allocates_variably_across_8_requests():
    """8 concurrent users share 64 rows dynamically (each 1..16, sum == 64)."""
    sharpness = [8.0, 6.0, 4.0, 2.0, 0.5, 0.2, 0.0, 0.0]
    ids, scores, anchors = _make_heterogeneous_lattice(sharpness, seed=22)
    buf = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=64)
    alloc = buf.allocate(ids, scores, anchors, num_reqs=8)

    counts = alloc.row_counts_cpu
    assert len(counts) == 8
    assert sum(counts) == 64
    assert all(1 <= c <= 16 for c in counts)
    # Most confident user gets strictly more rows than uncertain users.
    assert counts[0] >= 12
    assert counts[0] > counts[-1]
    assert counts[1] > counts[-2]


def test_zinc_size_choose_and_learn_buckets():
    """Verify MIT ZINC Size.choose() picks rate-optimal bucket & Size.learn() EMA."""
    chooser = DynamicBudgetChooser(
        buckets=(16, 32, 48, 64),
        initial_ms=(1.0, 1.15, 1.32, 1.50),
    )
    # High marginal probs for first 40 drafts, then near-zero -> chooses 48!
    probs = [0.9] * 40 + [0.001] * 20
    reqs = [i % 4 for i in range(60)]
    budget, counts, exp_toks = chooser.choose(4, probs, reqs)
    assert budget == 48
    assert sum(counts) == 48
    assert exp_toks > 36.0

    # All near-zero marginal probs -> stays at smallest bucket 16!
    low_probs = [0.001] * 60
    budget_low, counts_low, _ = chooser.choose(4, low_probs, reqs)
    assert budget_low == 16
    assert sum(counts_low) == 16

    # EMA learn updates matching bucket, ignores >2x stall outliers.
    ms_before = chooser.ms[1]
    chooser.learn(32, 1.31)
    assert chooser.ms[1] > ms_before
    ms_after = chooser.ms[1]
    chooser.learn(32, 10.0)  # stall > 2*known -> ignored
    assert chooser.ms[1] == ms_after


@pytest.mark.parametrize("rng_mode", ["f5", "ze"])
def test_dynamic_stage_restore_accept_compaction_and_rng_coupling(rng_mode: str):
    """End-to-end dynamic allocate -> stage/restore -> accept -> compact + RNG."""
    ids, scores, anchors = _make_heterogeneous_lattice([6.0, 3.0, 0.5, 0.0], seed=33)
    temps = torch.tensor([0.0, 0.7, 1.0, 0.7], dtype=torch.float32)
    seeds = torch.tensor([111, 222, 333, 444], dtype=torch.int64)
    idx_map = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    base_pos = torch.tensor([20, 60, 100, 200], dtype=torch.int64)

    buf = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=32)
    alloc = buf.allocate(
        ids,
        scores,
        anchors,
        num_reqs=4,
        temperatures=temps,
        trust_table=DEFAULT_TRUST_TABLE,
        seeds=seeds,
        idx_mapping=idx_map,
        base_pos=base_pos,
        rng_scale=0.70,
        rng_max_depth=5,
        rng_mode=rng_mode,
        ze_beta=0.25,
    )
    tree = alloc.tree
    total = alloc.total_rows
    counts = alloc.row_counts_cpu
    offs = alloc.row_offsets_cpu
    assert total == 32

    # Verify 65-row zero-OOB guard in batched_dynamic_graph_paths!
    paths = batched_dynamic_graph_paths(torch.device("cpu")).clone()
    assert paths.shape == (DYNAMIC_TREE_MAX_TOTAL_ROWS + 1, 17)
    assert (paths[DYNAMIC_TREE_MAX_TOTAL_ROWS] == 0).all()

    # Build varlen linear positions & input_ids matching row_offsets.
    orig_pos = torch.cat(
        [
            base_pos[req] + torch.arange(counts[req], dtype=torch.int64)
            for req in range(4)
        ]
    )
    orig_ids = torch.arange(100, 100 + total, dtype=torch.int32)
    positions = orig_pos.clone()
    input_ids = orig_ids.clone()

    buf.stage(positions, input_ids, paths, restore=False, stage_ids=True)
    assert torch.equal(positions, tree.positions(base_pos, torch.device("cpu")))
    assert torch.equal(input_ids.long(), tree.tokens)
    assert torch.equal(paths[:total], tree.rowwise_paths())

    buf.stage(positions, input_ids, paths, restore=True, stage_ids=True)
    assert torch.equal(positions, orig_pos)
    assert torch.equal(input_ids, orig_ids)

    # Also verify non-tree stage_varlen_linear_paths writes exact local chains.
    assert tree.row_offsets is not None
    stage_varlen_linear_paths(tree.row_offsets, paths, 4)
    for req in range(4):
        r0, r1 = offs[req], offs[req + 1]
        r_b = counts[req]
        assert paths[r0:r1, 0].tolist() == list(range(r_b))

    # Craft winners along distinct paths per request and verify accept & compaction.
    winners = torch.full((total,), 9999, dtype=torch.int64)
    expected_paths: list[list[int]] = []
    expected_counts: list[int] = []
    for req in range(4):
        r0, r1 = offs[req], offs[req + 1]
        r_b = counts[req]
        seg_p = tree.parents[r0:r1].tolist()
        seg_t = tree.tokens[r0:r1].tolist()
        at = 0
        path = [0]
        for _ in range(min(3, r_b - 1)):
            children = [u for u in range(1, r_b) if seg_p[u] == at]
            if not children:
                break
            nxt = children[-1]
            winners[r0 + at] = seg_t[nxt]
            at = nxt
            path.append(nxt)
        winners[r0 + at] = 7000 + req
        expected_paths.append(path)
        expected_counts.append(len(path))

    emitted, cnt = buf.accept(winners=winners)
    assert cnt.tolist() == expected_counts
    assert tree.row_counts is not None
    num_rejected = tree.row_counts - cnt
    assert num_rejected.tolist() == [counts[i] - expected_counts[i] for i in range(4)]

    # Cross-check against single-request follow_device_path per request.
    rows_ref, toks_ref, cnt_ref = follow_dynamic_device_path(tree, winners)
    assert torch.equal(emitted, toks_ref)
    assert torch.equal(cnt, cnt_ref)
    for req in range(4):
        r0, r1 = offs[req], offs[req + 1]
        sub = DeviceDraftTree(
            tree.tokens[r0:r1],
            tree.parents[r0:r1],
            tree.depths[r0:r1],
            tree.ancestors[r0:r1],
            num_reqs=1,
            rows_per_req=counts[req],
        )
        r1_ref, t1_ref, c1_ref = follow_device_path(sub, winners[r0:r1])
        assert int(c1_ref.item()) == expected_counts[req]
        assert torch.equal(emitted[req, : counts[req]], t1_ref)
        assert torch.equal(rows_ref[r0:r1].long(), r1_ref)

    # Disjoint KV page & hidden compaction (BF16-exact tags <= 128).
    page_size = 16
    pages = torch.zeros((6, page_size, 2, 8), dtype=torch.bfloat16)
    slots = torch.arange(total, dtype=torch.int64) + 16
    hidden = torch.zeros((total, 8), dtype=torch.bfloat16)
    for req in range(4):
        r0 = offs[req]
        for local_r in range(counts[req]):
            g_row = r0 + local_r
            tag = float(req * 32 + local_r + 1)
            hidden[g_row].fill_(tag)
            sl = int(slots[g_row].item())
            pages[sl // page_size, sl % page_size].fill_(tag)

    tr = TreeRound(
        tree=tree,
        caches=[(pages, slots)],
        buffers=None,
        num_reqs=4,
        rows_per_req=tree.rows_per_req,
    )
    out_toks, out_cnt = tr.commit(None, hidden, None, winners=winners)
    assert torch.equal(out_toks, emitted)
    assert torch.equal(out_cnt, cnt)
    for req in range(4):
        r0 = offs[req]
        for dst, src_local in enumerate(expected_paths[req]):
            g_dst = r0 + dst
            want_tag = float(req * 32 + src_local + 1)
            assert float(hidden[g_dst, 0].item()) == want_tag
            sl = int(slots[g_dst].item())
            got_tag = float(pages[sl // page_size, sl % page_size, 0, 0].item())
            assert got_tag == want_tag

    # force_rejection keeps each request's variable-offset root winner.
    tr_fr = TreeRound(
        tree=tree, caches=[], buffers=None, num_reqs=4, rows_per_req=tree.rows_per_req
    )
    fr_toks, fr_cnt = tr_fr.commit(
        None, hidden.clone(), None, force_rejection=True, winners=winners
    )
    assert fr_cnt.tolist() == [1, 1, 1, 1]
    assert fr_toks[:, 0].tolist() == [int(winners[offs[i]].item()) for i in range(4)]


def test_dynamic_penalties_thinking_budget_and_sampling_isolation():
    """Variable-length dynamic segments isolate penalties, budget, & sampling."""
    ids, scores, anchors = _make_heterogeneous_lattice(
        [7.0, 2.5, 0.5, 0.0], seed=55, vocab=64
    )
    buf = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=32)
    alloc = buf.allocate(ids, scores, anchors, num_reqs=4)
    tree = alloc.tree
    counts = alloc.row_counts_cpu
    offs = alloc.row_offsets_cpu
    total = alloc.total_rows
    vocab = 64

    g = torch.Generator().manual_seed(77)
    logits = torch.randn((total, vocab), generator=g, dtype=torch.float32)
    exp_idx = torch.cat(
        [torch.full((counts[i],), i, dtype=torch.int64) for i in range(4)]
    )
    rep = torch.tensor([1.0, 1.3, 1.0, 1.2], dtype=torch.float32)
    freq = torch.tensor([0.0, 0.2, 0.5, 0.1], dtype=torch.float32)
    pres = torch.tensor([0.0, 0.4, 0.0, 0.3], dtype=torch.float32)
    prompt_mask = torch.zeros((4, (vocab + 31) // 32), dtype=torch.int32)
    out_counts = torch.zeros((4, vocab), dtype=torch.int32)

    dyn_logits = logits.clone()
    apply_tree_penalties(
        dyn_logits,
        exp_idx,
        tree.tokens,
        tree.ancestors,
        rep,
        freq,
        pres,
        prompt_mask,
        out_counts,
        row_seg_starts=tree.row_seg_starts,
        row_seg_lens=tree.row_seg_lens,
    )
    for req in range(4):
        r0, r1 = offs[req], offs[req + 1]
        ref_logits = logits[r0:r1].clone()
        apply_tree_penalties(
            ref_logits,
            torch.full((counts[req],), req, dtype=torch.int64),
            tree.tokens[r0:r1],
            tree.ancestors[r0:r1],
            rep,
            freq,
            pres,
            prompt_mask,
            out_counts,
            rows_per_req=counts[req],
        )
        assert torch.allclose(dyn_logits[r0:r1], ref_logits, atol=1e-6)

    # Thinking budget on req 1 only (use reserved special IDs 61/62 > max draft ID 59).
    ids_tb, scores_tb, anchors_tb = _make_heterogeneous_lattice(
        [7.0, 2.5, 0.5, 0.0], seed=55, vocab=60
    )
    buf_tb = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=32)
    alloc_tb = buf_tb.allocate(ids_tb, scores_tb, anchors_tb, num_reqs=4)
    tree_tb = alloc_tb.tree
    offs_tb = alloc_tb.row_offsets_cpu
    exp_tb = torch.cat(
        [
            torch.full((alloc_tb.row_counts_cpu[i],), i, dtype=torch.int64)
            for i in range(4)
        ]
    )
    all_toks = torch.zeros((4, 32), dtype=torch.int32)
    all_toks[1, :4] = torch.tensor([61, 11, 12, 13], dtype=torch.int32)
    tb = types.SimpleNamespace(
        enabled=True,
        use_thinking_budget=np.array([False, True, False, False]),
        thinking_token_budget=types.SimpleNamespace(
            gpu=torch.tensor([-1, 3, -1, -1], dtype=torch.int32)
        ),
        req_states=types.SimpleNamespace(
            all_token_ids=types.SimpleNamespace(gpu=all_toks),
            total_len=types.SimpleNamespace(
                gpu=torch.tensor([4, 4, 4, 4], dtype=torch.int32)
            ),
        ),
        reasoning_start_token_ids=torch.tensor([61], dtype=torch.int32),
        natural_reasoning_end_token_ids=torch.tensor([62], dtype=torch.int32),
        reasoning_end_token_ids=torch.tensor([62], dtype=torch.int32),
    )
    tb_logits = logits.clone()
    apply_tree_thinking_budget(
        tb_logits, tree_tb, tb, torch.arange(4, dtype=torch.int64), exp_tb
    )
    assert (tb_logits[offs_tb[1] : offs_tb[2], 62] == 1.0e9).all()
    assert torch.equal(
        tb_logits[offs_tb[0] : offs_tb[1]], logits[offs_tb[0] : offs_tb[1]]
    )
    assert torch.equal(tb_logits[offs_tb[2] :], logits[offs_tb[2] :])

    # sample_tree_winners matches single-request sampling per variable segment.
    temps = torch.tensor([0.0, 0.7, 1.0, 0.8], dtype=torch.float32)
    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
    base_pos = torch.tensor([20, 40, 60, 80], dtype=torch.int64)
    varlen_pos = torch.cat(
        [
            base_pos[req] + torch.arange(counts[req], dtype=torch.int64)
            for req in range(4)
        ]
    )

    def _apply_temp(x, exp, _np):
        t_row = temps[exp].unsqueeze(-1)
        x.copy_(torch.where(t_row > 0.0, x / t_row.clamp_min(1e-4), x))

    sampler = types.SimpleNamespace(
        needs_logits_processing=np.array([False, True, True, True]),
        logits_processors=[],
        penalties_state=types.SimpleNamespace(
            use_penalty=np.array([False, True, True, True]),
            repetition_penalty=types.SimpleNamespace(gpu=rep),
            frequency_penalty=types.SimpleNamespace(gpu=freq),
            presence_penalty=types.SimpleNamespace(gpu=pres),
            prompt_bin_mask=prompt_mask,
            output_bin_counts=out_counts,
        ),
        thinking_budget_state=types.SimpleNamespace(enabled=False),
        sampling_states=types.SimpleNamespace(
            temperature=types.SimpleNamespace(gpu=temps),
            seeds=types.SimpleNamespace(gpu=seeds),
            apply_temperature=_apply_temp,
            apply_min_p=lambda *a, **kw: None,
            apply_top_k_top_p=lambda x, *a, **kw: x,
        ),
        use_fp64_gumbel=False,
    )
    batch = types.SimpleNamespace(
        idx_mapping=torch.arange(4, dtype=torch.int64),
        idx_mapping_np=np.arange(4, dtype=np.int64),
        expanded_idx_mapping=exp_idx,
        positions=varlen_pos,
        seq_lens_cpu_upper_bound=torch.full((4,), 128, dtype=torch.int32),
    )
    w_dyn = sample_tree_winners(tree, logits.clone(), sampler, batch)
    for req in range(4):
        r0, r1 = offs[req], offs[req + 1]
        sub_tree = DeviceDraftTree(
            tree.tokens[r0:r1],
            tree.parents[r0:r1],
            tree.depths[r0:r1],
            tree.ancestors[r0:r1],
            num_reqs=1,
            rows_per_req=counts[req],
        )
        sub_batch = types.SimpleNamespace(
            idx_mapping=torch.tensor([req], dtype=torch.int64),
            idx_mapping_np=np.array([req], dtype=np.int64),
            expanded_idx_mapping=torch.full((counts[req],), req, dtype=torch.int64),
            positions=varlen_pos[r0:r1],
            seq_lens_cpu_upper_bound=torch.tensor([128], dtype=torch.int32),
        )
        w_single = sample_tree_winners(
            sub_tree, logits[r0:r1].clone(), sampler, sub_batch
        )
        assert torch.equal(w_dyn[r0:r1], w_single)


def test_draft_tokens_handler_per_req_widths_and_env_defaults():
    assert envs.VLLM_GLIMMER_BATCHED_TREE_DYNAMIC_BUDGET is False
    assert envs.VLLM_GLIMMER_BATCHED_TREE_BUDGET == 0
    assert parse_dynamic_tree_budget(0) == 0
    assert parse_dynamic_tree_budget(48) == 48
    with pytest.raises(ValueError):
        parse_dynamic_tree_budget(40)
    assert parse_batched_tree_max_reqs(0, dynamic=False) == 4
    assert parse_batched_tree_max_reqs(0, dynamic=True) == 8
    assert parse_batched_tree_max_reqs(16, dynamic=True) == 8

    handler = DraftTokensHandler(device=None)
    batch = types.SimpleNamespace(
        has_structured_output_reqs=False,
        req_ids=["r0", "r1", "r2", "r3"],
    )
    handler.set_draft_tokens(
        batch,
        torch.zeros((4, 15), dtype=torch.int64),
        num_draft_tokens_per_req=[15, 11, 4, 0],
    )
    got = handler.get_draft_tokens()
    assert got is not None
    assert got.req_ids == ["r0", "r1", "r2", "r3"]
    assert [len(x) for x in got.draft_token_ids] == [15, 11, 4, 0]


def test_dynamic_warmup_no_negative_draft_tokens_and_varlen_bounds():
    """Guard against warmup `F.embedding(-1)` HSA trap & OOB varlen staging."""
    # 1. Non-negative draft_tokens retained when dynamic widths < 15:
    #    scheduler slices to [:w_i], while warmup.py copies all 15 columns.
    draft_tokens = torch.arange(60, dtype=torch.int64).reshape(4, 15) + 10
    handler = DraftTokensHandler(device=None)
    batch = types.SimpleNamespace(
        has_structured_output_reqs=False,
        req_ids=["r0", "r1", "r2", "r3"],
    )
    handler.set_draft_tokens(
        batch,
        draft_tokens,
        num_draft_tokens_per_req=[7, 7, 7, 7],
    )
    assert int(draft_tokens.min().item()) >= 0
    got = handler.get_draft_tokens()
    assert got is not None
    assert [len(x) for x in got.draft_token_ids] == [7, 7, 7, 7]

    # 2. Eager varlen linear staging overwrites stale multi-row paths and
    #    safely ignores prefill spans (> 16 tokens or > 64 total rows).
    paths = batched_dynamic_graph_paths(torch.device("cpu")).clone()
    paths[1, 0] = 1  # Stale depth from prior 16-row linear/tree step
    qsl_eager = torch.tensor([0, 1, 2], dtype=torch.int32)
    stage_varlen_linear_paths(qsl_eager, paths, 2)
    assert int(paths[0, 0].item()) == 0
    assert int(paths[1, 0].item()) == 0
    assert int(paths[1, 1].item()) == 0

    # Prefill span (r_b = 32 > 16) and overflow span (r1 = 96 > 64) are no-ops.
    snap = paths.clone()
    qsl_prefill = torch.tensor([0, 32, 96], dtype=torch.int32)
    stage_varlen_linear_paths(qsl_prefill, paths, 2)
    assert torch.equal(paths, snap)
    assert torch.equal(paths[64], torch.zeros(17, dtype=torch.int32))


def test_c4_budget32_and_c8_budget64_nonzero_draft_trees():
    """Regression for mi-g2-77: c=4 BUDGET=32/48/0 & c=8 BUDGET=64 allocate full
    draft budgets (never collapsing to 1 anchor/req, 0 drafts)."""
    # c=4, BUDGET=32: sum(alloc) == 32, every request gets a valid draft tree!
    ids4, scores4, anchors4 = _make_heterogeneous_lattice(
        [4.5, 4.0, 3.5, 3.0], seed=101
    )
    buf4 = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=32)
    alloc4 = buf4.allocate(ids4, scores4, anchors4, num_reqs=4)
    assert len(alloc4.row_counts_cpu) == 4
    assert sum(alloc4.row_counts_cpu) == 32
    assert alloc4.total_rows == 32
    assert all(c >= 2 for c in alloc4.row_counts_cpu)
    widths4 = [c - 1 for c in alloc4.row_counts_cpu]
    assert sum(widths4) == 28

    # c=4, BUDGET=48 and BUDGET=0 (ZINC auto-choose).
    alloc4_48 = buf4.allocate(ids4, scores4, anchors4, num_reqs=4, fixed_budget=48)
    assert sum(alloc4_48.row_counts_cpu) == 48
    assert all(c >= 2 for c in alloc4_48.row_counts_cpu)

    alloc4_auto = buf4.allocate(ids4, scores4, anchors4, num_reqs=4, fixed_budget=0)
    assert sum(alloc4_auto.row_counts_cpu) in (16, 32, 48, 64)
    assert sum(alloc4_auto.row_counts_cpu) >= 16
    assert all(c >= 2 for c in alloc4_auto.row_counts_cpu)

    # c=8, BUDGET=64: sum(alloc) == 64, sum(draft_widths) == 56!
    ids8, scores8, anchors8 = _make_heterogeneous_lattice(
        [5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5], seed=202
    )
    buf8 = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=64)
    alloc8 = buf8.allocate(ids8, scores8, anchors8, num_reqs=8)
    assert len(alloc8.row_counts_cpu) == 8
    assert sum(alloc8.row_counts_cpu) == 64
    assert alloc8.total_rows == 64
    assert all(c >= 2 for c in alloc8.row_counts_cpu)
    assert sum(c - 1 for c in alloc8.row_counts_cpu) == 56


@pytest.mark.parametrize(
    "sharpness,budget",
    [
        ([8.0, 4.0, 2.0, 0.5], 32),  # unequal counts -> sort_batch_req_ids reorders
        ([0.5, 8.0, 1.5, 0.5], 32),  # one request hits 16 -> jumps to front
        ([8.0, 7.0, 0.0, 0.0], 32),  # mixed high-conf + 1-row requests
        ([8.0, 6.0, 4.0, 2.5, 1.5, 1.0, 0.5, 0.0], 64),  # c=8 dynamic
    ],
)
def test_dynamic_reorder_matches_sort_batch_req_ids_and_preserves_trees(
    sharpness: list[float], budget: int
):
    """Dynamic allocation repacked into `sort_batch_req_ids` order stays
    bit-exact for every request's tree topology, staging, and acceptance."""
    from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids

    n = len(sharpness)
    req_ids = tuple(f"req-{i}" for i in range(n))
    ids, scores, anchors = _make_heterogeneous_lattice(sharpness, seed=303 + n)
    buf = DynamicBatchedTreeBuffers(
        torch.device("cpu"), max_reqs=8, fixed_budget=budget
    )
    alloc_orig = buf.allocate(ids, scores, anchors, num_reqs=n)
    orig_counts = alloc_orig.row_counts_cpu
    orig_offs = alloc_orig.row_offsets_cpu
    orig_toks = [
        alloc_orig.tree.tokens[orig_offs[i] : orig_offs[i + 1]].clone()
        for i in range(n)
    ]
    orig_pars = [
        alloc_orig.tree.parents[orig_offs[i] : orig_offs[i + 1]].clone()
        for i in range(n)
    ]
    orig_deps = [
        alloc_orig.tree.depths[orig_offs[i] : orig_offs[i + 1]].clone()
        for i in range(n)
    ]
    orig_ancs = [
        alloc_orig.tree.ancestors[orig_offs[i] : orig_offs[i + 1]].clone()
        for i in range(n)
    ]

    widths = [c - 1 for c in orig_counts]
    sorted_ids = tuple(
        sort_batch_req_ids(
            dict(zip(req_ids, orig_counts)),
            {rid: ([-1] * w) if w > 0 else [] for rid, w in zip(req_ids, widths)},
            decode_query_len=16,
        )
    )
    pos_by_id = {rid: i for i, rid in enumerate(req_ids)}
    perm = [pos_by_id[rid] for rid in sorted_ids]

    alloc_sorted = buf.reorder(alloc_orig, perm)
    assert alloc_sorted.total_rows == budget
    assert alloc_sorted.row_counts_cpu == tuple(orig_counts[i] for i in perm)
    new_offs = alloc_sorted.row_offsets_cpu
    assert new_offs[0] == 0 and new_offs[-1] == budget
    assert alloc_sorted.tree.row_seg_starts is not None
    assert alloc_sorted.tree.row_seg_lens is not None
    for dst_i, src_i in enumerate(perm):
        r0, r1 = new_offs[dst_i], new_offs[dst_i + 1]
        assert r1 - r0 == orig_counts[src_i]
        assert torch.equal(alloc_sorted.tree.tokens[r0:r1], orig_toks[src_i])
        assert torch.equal(alloc_sorted.tree.parents[r0:r1], orig_pars[src_i])
        assert torch.equal(alloc_sorted.tree.depths[r0:r1], orig_deps[src_i])
        assert torch.equal(alloc_sorted.tree.ancestors[r0:r1], orig_ancs[src_i])
        assert (alloc_sorted.tree.row_seg_starts[r0:r1] == r0).all()
        assert (alloc_sorted.tree.row_seg_lens[r0:r1] == orig_counts[src_i]).all()

    # Verify accept() on reordered tree matches original request-by-request.
    winners_reordered = torch.full((budget,), 9000, dtype=torch.int64)
    for dst_i in range(n):
        r0, r1 = new_offs[dst_i], new_offs[dst_i + 1]
        if r1 - r0 >= 2:
            winners_reordered[r0] = alloc_sorted.tree.tokens[r0 + 1]
            winners_reordered[r0 + 1] = 8000 + dst_i
        else:
            winners_reordered[r0] = 8000 + dst_i
    emitted, cnt = buf.accept(winners=winners_reordered)
    for dst_i, src_i in enumerate(perm):
        want_n = 2 if orig_counts[src_i] >= 2 else 1
        assert int(cnt[dst_i].item()) == want_n
        assert int(emitted[dst_i, want_n - 1].item()) == 8000 + dst_i

    # Round-trip back to original order via inverse permutation.
    inv_perm = [0] * n
    for dst_i, src_i in enumerate(perm):
        inv_perm[src_i] = dst_i
    alloc_rt = buf.reorder(alloc_sorted, inv_perm)
    assert alloc_rt.row_counts_cpu == orig_counts
    assert alloc_rt.row_offsets_cpu == orig_offs


def test_rocm_aiter_fa_varlen_decode_max_query_len_and_routing(monkeypatch):
    """Regression for mi-g2-77 Bug #1 & #2: varlen_decode capture builds
    decode_max_query_len = min(16, N) and routes N<=64 to gfx950 shared-KV
    dynamic tree attention instead of row_attention(rows_per_req=1) or
    AITER_UNIFIED_VERIFY."""
    from vllm.v1.attention.backends import rocm_aiter_fa as fa_mod
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata
    from vllm.v1.attention.ops import (
        glimmer_gfx950_shared_kv_attn_flydsl as shared_kv_mod,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash2 import tree_runtime as tree_rt

    builder = object.__new__(fa_mod.AiterFlashAttentionMetadataBuilder)
    builder.reorder_batch_threshold = 16
    builder.fp8_extend_query = False
    builder.kv_sharing_workspace = None
    builder._swa_block_table = None
    builder._swa_seq_lens = None
    builder._swa_block_offsets = None
    builder.aot_sliding_window = None
    builder._verify_map_buffers = None
    builder._verify_kv_heads = None
    builder.k_scale = {}
    builder.v_scale = {}
    builder._build_asm_kv_scale_tables = lambda: None

    # 1. Varlen decode capture dummies: query_start_loc = [0, 1, ..., N],
    #    common_attn_metadata.max_query_len = 16.
    for n_tokens in (1, 2, 4, 8, 16, 32, 48, 64, 128):
        qsl = torch.arange(n_tokens + 1, dtype=torch.int32)
        cam = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=torch.ones(n_tokens, dtype=torch.int32),
            num_reqs=n_tokens,
            num_actual_tokens=n_tokens,
            max_query_len=16,
            max_seq_len=2048,
            block_table_tensor=torch.zeros((n_tokens, 4), dtype=torch.int32),
            slot_mapping=torch.zeros(n_tokens, dtype=torch.int64),
            causal=True,
        )
        md = builder.build(0, cam)
        assert md.decode_metadata is not None
        assert md.decode_metadata.max_query_len == min(16, n_tokens)

    # 2. Uniform decode graphs stay exact (AR q=1 -> 1, Chain q=8 -> 8, q=16 -> 16).
    for num_reqs, qlen in ((1, 1), (1, 16), (4, 8)):
        qsl = torch.arange(num_reqs + 1, dtype=torch.int32) * qlen
        cam = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=torch.full((num_reqs,), qlen, dtype=torch.int32),
            num_reqs=num_reqs,
            num_actual_tokens=num_reqs * qlen,
            max_query_len=qlen,
            max_seq_len=2048,
            block_table_tensor=torch.zeros((num_reqs, 4), dtype=torch.int32),
            slot_mapping=torch.zeros(num_reqs * qlen, dtype=torch.int64),
            causal=True,
        )
        md = builder.build(0, cam)
        assert md.decode_metadata is not None
        assert md.decode_metadata.max_query_len == qlen

    # 3. Verify forward() routing priority for dynamic varlen decode N in 1..64
    #    vs unified_attention for N > 64.
    import sys

    monkeypatch.setattr(envs, "VLLM_GLIMMER_TREE_DRAFT", True)
    monkeypatch.setattr(envs, "VLLM_GLIMMER_BATCHED_TREE", True)
    monkeypatch.setattr(envs, "VLLM_GLIMMER_BATCHED_TREE_DYNAMIC_BUDGET", True)
    monkeypatch.setattr(envs, "VLLM_GLIMMER_BATCHED_TREE_MAX_REQS", 8)
    monkeypatch.setattr(envs, "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY", True)
    monkeypatch.setattr(
        envs, "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH", 16
    )
    monkeypatch.setattr(envs, "VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_ATTN", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_MIN_BATCH", 96)
    fake_rocm_mod = types.ModuleType("vllm.platforms.rocm")
    fake_rocm_mod.on_gfx950 = lambda: True
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm_mod)
    monkeypatch.setattr(tree_rt, "gfx950_tree_graph", lambda: True)
    monkeypatch.setattr(
        fa_mod.rocm_aiter_ops, "is_shuffle_kv_cache_enabled", lambda: False
    )

    shared_calls: list[dict] = []

    def _fake_shared_kv(
        q, k, v, seq_lens, bt, out, **kwargs
    ) -> None:
        shared_calls.append({"rows": q.shape[0], "reqs": seq_lens.numel(), **kwargs})

    monkeypatch.setattr(
        shared_kv_mod, "gfx950_shared_kv_attention", _fake_shared_kv
    )

    impl = object.__new__(fa_mod.AiterFlashAttentionImpl)
    impl.num_heads = 32
    impl.num_kv_heads = 2
    impl.head_size = 128
    impl.scale = 128**-0.5
    impl.sliding_window = (-1, -1)
    impl.alibi_slopes = None
    impl.logits_soft_cap = None
    impl.sinks = None
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.supports_row_attention_cache = lambda kv: True

    kv_cache = torch.zeros((2, 2, 16, 2, 128), dtype=torch.bfloat16)
    impl._split_kv_cache = lambda kv, use_typed=True: (kv[0], kv[1])
    dummy_layer = types.SimpleNamespace(_k_scale=None, _v_scale=None, _q_scale=None)

    for n_tokens, want_splits in ((1, 128), (4, 128), (16, 64), (32, 32), (64, 16)):
        shared_calls.clear()
        qsl = torch.arange(n_tokens + 1, dtype=torch.int32)
        cam = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=torch.ones(n_tokens, dtype=torch.int32),
            num_reqs=n_tokens,
            num_actual_tokens=n_tokens,
            max_query_len=16,
            max_seq_len=2048,
            block_table_tensor=torch.zeros((n_tokens, 4), dtype=torch.int32),
            slot_mapping=torch.zeros(n_tokens, dtype=torch.int64),
            causal=True,
        )
        md = builder.build(0, cam)
        q = torch.zeros((n_tokens, 32, 128), dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        impl.forward(dummy_layer, q, None, None, kv_cache, md, output=out)
        assert len(shared_calls) == 1
        call = shared_calls[0]
        assert call["rows"] == n_tokens
        assert call["max_query_len"] == min(16, n_tokens)
        assert call["paths"] is not None
        assert call["query_starts"] is not None
        assert call["num_splits"] == want_splits

    # SWA layer (window=2047) also routes to shared-KV with splits >= 4 (> 1).
    impl.sliding_window = (2047, 0)
    for n_tokens, want_swa_splits in ((32, 8), (64, 4)):
        shared_calls.clear()
        qsl = torch.arange(n_tokens + 1, dtype=torch.int32)
        cam = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens=torch.ones(n_tokens, dtype=torch.int32),
            num_reqs=n_tokens,
            num_actual_tokens=n_tokens,
            max_query_len=16,
            max_seq_len=2048,
            block_table_tensor=torch.zeros((n_tokens, 4), dtype=torch.int32),
            slot_mapping=torch.zeros(n_tokens, dtype=torch.int64),
            causal=True,
        )
        md = builder.build(0, cam)
        q = torch.zeros((n_tokens, 32, 128), dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        impl.forward(dummy_layer, q, None, None, kv_cache, md, output=out)
        assert len(shared_calls) == 1
        assert shared_calls[0]["num_splits"] == want_swa_splits

    # N = 128 (> 64) bypasses dynamic_tree_shape and routes to AITER unified verify.
    unified_calls: list[dict] = []
    fake_unified_mod = types.ModuleType("aiter.ops.triton.unified_attention")
    fake_unified_mod.unified_attention = lambda **kw: unified_calls.append(kw)
    monkeypatch.setitem(sys.modules, "aiter", types.ModuleType("aiter"))
    monkeypatch.setitem(sys.modules, "aiter.ops", types.ModuleType("aiter.ops"))
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton", types.ModuleType("aiter.ops.triton")
    )
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.unified_attention", fake_unified_mod
    )
    impl.sliding_window = (-1, -1)
    shared_calls.clear()
    qsl128 = torch.arange(129, dtype=torch.int32)
    cam128 = CommonAttentionMetadata(
        query_start_loc=qsl128,
        query_start_loc_cpu=qsl128,
        seq_lens=torch.ones(128, dtype=torch.int32),
        num_reqs=128,
        num_actual_tokens=128,
        max_query_len=16,
        max_seq_len=2048,
        block_table_tensor=torch.zeros((128, 4), dtype=torch.int32),
        slot_mapping=torch.zeros(128, dtype=torch.int64),
        causal=True,
    )
    md128 = builder.build(0, cam128)
    q128 = torch.zeros((128, 32, 128), dtype=torch.bfloat16)
    out128 = torch.zeros_like(q128)
    impl.forward(dummy_layer, q128, None, None, kv_cache, md128, output=out128)
    assert len(shared_calls) == 0
    assert len(unified_calls) == 1
    assert unified_calls[0]["max_seqlen_q"] == 16


def test_gfx950_shared_kv_scratch_zeroed_and_warmup_all_m_tree_mode1(monkeypatch):
    """Scratch buffers are zero-initialized and warmup covers tm=1 for m<16."""
    from vllm.v1.attention.ops import (
        glimmer_gfx950_shared_kv_attn_flydsl as shared_kv_mod,
    )

    shared_kv_mod._SCRATCH_CACHE.clear()
    o_part, m_part, l_part = shared_kv_mod._get_scratch(
        torch.device("cpu"), total_rows=32, num_q_heads=32, num_splits=16
    )
    assert (o_part == 0).all()
    assert (m_part == 0).all()
    assert (l_part == 0).all()
    shared_kv_mod._SCRATCH_CACHE.clear()

    seen: list[tuple[int, int, int]] = []

    def _rec(q, k, v, seq, bt, out, **kwargs):
        tm = 1 if kwargs.get("paths") is not None else (
            2 if kwargs.get("tree_rows") is not None else 0
        )
        seen.append((q.shape[0], tm, int(kwargs["num_splits"])))

    monkeypatch.setattr(shared_kv_mod, "gfx950_shared_kv_attention", _rec)

    shared_kv_mod.warm_up_gfx950_shared_kv_attention(
        torch.device("cpu"),
        page_sizes=(16,),
        windows=(-1,),
        m_list=(1, 4, 8, 16),
        tree_modes=(0, 1, 2),
        include_direct=True,
        all_m_tree_mode1=False,
    )
    assert {(m, tm) for m, tm, _ in seen if tm == 1} == {(16, 1)}

    seen.clear()
    shared_kv_mod.warm_up_gfx950_shared_kv_attention(
        torch.device("cpu"),
        page_sizes=(16,),
        windows=(-1,),
        m_list=(1, 4, 8, 16),
        tree_modes=(0, 1, 2),
        include_direct=True,
        all_m_tree_mode1=True,
    )
    assert {(m, tm) for m, tm, _ in seen if tm == 1} == {
        (1, 1),
        (4, 1),
        (8, 1),
        (16, 1),
    }
    assert all(ns != 1 for _, tm, ns in seen if tm == 1)


@pytest.mark.parametrize(
    "dec_lens,window",
    [
        ([10], (-1, -1)),  # r97-g1-71 bb4-b32-s1 Full: q_len=10, nseq=1
        ([10], (2047, 0)),  # r97-g1-71 bb4-b32-s1 SWA: q_len=10, nseq=1
        ([3, 3], (2047, 0)),  # r97-g1-71 bb4-b0-s1 SWA: q_len=3, nseq=2
        ([2, 5, 11], (-1, -1)),  # ragged dynamic decode + prefill Full
        ([2, 5, 11], (2047, 0)),  # ragged dynamic decode + prefill SWA
    ],
)
def test_rdna_serve_mixed_routes_ragged_and_non_pow2_to_shared_kv(
    monkeypatch, dec_lens: list[int], window: tuple[int, int]
):
    """Regression for r97-g1-71: _serve_mixed routes ragged or non-pow2 dynamic
    decode spans (q_len=3, 10, etc.) to FlyDSL shared-KV without calling
    _prepare() (zero forbidden Triton fallback logs!)."""
    from vllm.v1.attention.backends import rocm_rdna_attn as rdna_mod
    from vllm.v1.kv_cache_interface import KVQuantMode

    monkeypatch.setattr(envs, "VLLM_GLIMMER_BATCHED_TREE", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    impl = object.__new__(rdna_mod.RocmRdnaAttentionImpl)
    impl._glimmer_join_native = False
    impl._kv_quant_mode = KVQuantMode.NONE
    impl.head_size = 128
    impl.num_heads = 32
    impl.num_kv_heads = 2
    impl.sliding_window = window
    impl.alibi_slopes = None
    impl.chunk_lookback = -1

    prepare_called = [0]
    shared_v2_calls: list[dict] = []
    shared_v1_calls: list[dict] = []
    prefill_ran = [0]

    def _fail_prepare(*_a, **_kw):
        prepare_called[0] += 1
        raise AssertionError("_prepare must not be called for ragged/non-pow2 decodes")

    def _fake_v2(kv, args, **kw):
        if window[0] >= 0:
            return False
        shared_v2_calls.append({"q_rows": args["q"].shape[0], **kw})
        return True

    def _fake_v1(kv, args, **kw):
        shared_v1_calls.append({"q_rows": args["q"].shape[0], **kw})
        return True

    impl._prepare = _fail_prepare
    impl._serve_rdna_shared_kv_v2 = _fake_v2
    impl._serve_rdna_shared_kv = _fake_v1
    impl._prepare_prefill = lambda *_a, **_kw: (
        lambda: prefill_ran.__setitem__(0, prefill_ran[0] + 1)
    )

    nd = len(dec_lens)
    ndt = sum(dec_lens)
    prefill_len = 80
    total = ndt + prefill_len
    qsl = torch.tensor(
        [0, *np.cumsum(dec_lens).tolist(), total], dtype=torch.int32
    )
    md = types.SimpleNamespace(
        num_decodes=nd,
        num_decode_tokens=ndt,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        max_seq_len=2048,
    )
    kv_cache = torch.zeros((4, 2, 64, 256), dtype=torch.bfloat16)
    kwargs = {
        "q": torch.zeros((total, 32, 128), dtype=torch.bfloat16),
        "out": torch.zeros((total, 32, 128), dtype=torch.bfloat16),
        "seqused_k": torch.full((nd + 1,), 128, dtype=torch.int32),
        "block_table": torch.zeros((nd + 1, 4), dtype=torch.int32),
        "causal": True,
        "mm_ranges_decode": None,
        "mm_future_keys": False,
        "window_size": window,
    }
    assert impl._serve_mixed(kv_cache, md, kwargs) is True
    assert prepare_called[0] == 0
    assert prefill_ran[0] == 1
    if window[0] < 0:
        assert len(shared_v2_calls) == 1
        assert shared_v2_calls[0]["q_rows"] == ndt
        assert shared_v2_calls[0]["force_batched_tree"] is True
        if len(set(dec_lens)) > 1:
            assert shared_v2_calls[0]["query_starts"] is not None
    else:
        assert len(shared_v1_calls) == 1
        assert shared_v1_calls[0]["q_rows"] == ndt
        assert shared_v1_calls[0]["force_batched_tree"] is True


def test_tp2_tree_parallel_sync_dynamic_allocation_and_batched_path():
    """TP2 TreeTensorParallel broadcasts rank-0 dynamic allocation and committed
    paths so both ranks stay bit-identical on c=4/c=8 dynamic batched trees."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
        TreeTensorParallel,
    )

    shared_wire: list[torch.Tensor] = []

    class _FakeGroup:
        def __init__(self, rank: int):
            self.rank_in_group = rank
            self.ranks = [0, 1]
            self.cpu_group = None

        def broadcast(self, t: torch.Tensor, src: int = 0):
            assert src == 0
            if self.rank_in_group == 0:
                shared_wire.append(t.clone())
            else:
                t.copy_(shared_wire.pop(0))
            return t

    tp0 = TreeTensorParallel(_FakeGroup(0), torch.device("cpu"))
    tp1 = TreeTensorParallel(_FakeGroup(1), torch.device("cpu"))

    # c=8 BUDGET=64: rank 0 and rank 1 start with completely different scores!
    ids0, scores0, anchors0 = _make_heterogeneous_lattice(
        [8.0, 6.0, 4.0, 2.0, 1.0, 0.5, 0.2, 0.0], seed=401
    )
    ids1, scores1, anchors1 = _make_heterogeneous_lattice(
        [0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0], seed=402
    )
    buf0 = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=64)
    buf1 = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=8, fixed_budget=64)
    alloc0_raw = buf0.allocate(ids0, scores0, anchors0, num_reqs=8)
    alloc1_raw = buf1.allocate(ids1, scores1, anchors1, num_reqs=8)
    assert alloc0_raw.row_counts_cpu != alloc1_raw.row_counts_cpu

    alloc0 = tp0.sync_dynamic_allocation(buf0, alloc0_raw)
    alloc1 = tp1.sync_dynamic_allocation(buf1, alloc1_raw)
    assert alloc0.total_rows == 64 and alloc1.total_rows == 64
    assert alloc0.row_counts_cpu == alloc1.row_counts_cpu
    assert alloc0.row_offsets_cpu == alloc1.row_offsets_cpu
    assert torch.equal(alloc0.tree.tokens, alloc1.tree.tokens)
    assert torch.equal(alloc0.tree.parents, alloc1.tree.parents)
    assert torch.equal(alloc0.tree.depths, alloc1.tree.depths)
    assert torch.equal(alloc0.tree.ancestors, alloc1.tree.ancestors)

    # Commit with different local winners -> rank 0 broadcasts path so both
    # ranks emit & compact identically!
    winners0 = torch.full((64,), 7777, dtype=torch.int64)
    for req in range(8):
        r0 = alloc0.row_offsets_cpu[req]
        if alloc0.row_counts_cpu[req] >= 2:
            winners0[r0] = alloc0.tree.tokens[r0 + 1]
    winners1 = torch.full((64,), 1111, dtype=torch.int64)  # Deliberately different

    h0 = torch.arange(64 * 4, dtype=torch.bfloat16).reshape(64, 4)
    h1 = h0.clone()
    tr0 = TreeRound(
        tree=alloc0.tree,
        caches=[],
        buffers=buf0,
        parallel=tp0,
        num_reqs=8,
        rows_per_req=alloc0.tree.rows_per_req,
    )
    tr1 = TreeRound(
        tree=alloc1.tree,
        caches=[],
        buffers=buf1,
        parallel=tp1,
        num_reqs=8,
        rows_per_req=alloc1.tree.rows_per_req,
    )
    toks0, cnt0 = tr0.commit(None, h0, None, winners=winners0)
    toks1, cnt1 = tr1.commit(None, h1, None, winners=winners1)
    assert torch.equal(toks0, toks1)
    assert torch.equal(cnt0, cnt1)
    assert torch.equal(h0, h1)


def test_rdna_shared_kv_v2_batched_tree_swa_and_splits(monkeypatch):
    """Regression for r97-g0-16 (+7.41 ms/rnd): batched/dynamic trees route all
    39 SWA layers to fast FlyDSL shared-KV v2 (never slow 26%-BW v1) with
    CU-matched split-K scaling, while non-tree SWA keeps native HIP decode."""
    import sys

    from vllm.models.muse_glimmer.amd import warmup_rdna_common as warmup_mod
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends import rocm_rdna_attn as rdna_mod
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.attention.ops import shared_kv_rdna_v2_flydsl as v2_mod
    from vllm.v1.kv_cache_interface import KVQuantMode

    monkeypatch.setattr(envs, "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2_MIN_SEQ", 4096)
    monkeypatch.setattr(envs, "VLLM_GLIMMER_BATCHED_TREE", True)

    fake_rocm = types.ModuleType("vllm.platforms.rocm")
    fake_rocm.on_gfx1100 = lambda: False
    fake_rocm.on_gfx1151 = lambda: False
    fake_rocm.on_gfx1201 = lambda: True
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm)
    monkeypatch.setattr(v2_mod, "detect_rdna_arch", lambda dev=None: "gfx1201")

    v2_calls: list[dict] = []

    def _fake_v2(q, k, v, seq, bt, out, **kw):
        v2_calls.append({"nseq": seq.shape[0], "kv_heads": k.shape[2], **kw})

    monkeypatch.setattr(v2_mod, "shared_kv_rdna_v2_attention", _fake_v2)

    impl = object.__new__(rdna_mod.RocmRdnaAttentionImpl)
    impl.head_size = 128

    def _make_args(nseq: int, kv_heads: int, win: tuple[int, int]):
        q_heads = kv_heads * 16
        q = torch.zeros((nseq * 8, q_heads, 128), dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        kv = torch.zeros((4, kv_heads, 16, 256), dtype=torch.bfloat16)
        args = {
            "q": q,
            "out": out,
            "seqused_k": torch.full((nseq,), 512, dtype=torch.int32),
            "block_table": torch.zeros((nseq, 4), dtype=torch.int32),
            "max_seqlen_q": 8,
            "softmax_scale": 128**-0.5,
            "causal": True,
            "window_size": win,
            "alibi_slopes": None,
            "sinks": None,
            "softcap": 0.0,
            "mm_future_keys": False,
            "mm_ranges_decode": None,
            "rswa_prefix_lens": None,
            "chunk_lookback": -1,
            "kv_quant_mode": KVQuantMode.NONE,
        }
        return kv, args

    # Non-tree SWA still returns False so uniform non-tree decode stays on HIP.
    kv, args = _make_args(4, 2, (2047, 0))
    assert not impl._serve_rdna_shared_kv_v2(
        kv, args, max_seq_len=512, force_batched_tree=False
    )
    assert len(v2_calls) == 0

    # Batched/dynamic tree SWA routes to v2 with window=2047 and splits=4 (c=4 TP1).
    assert impl._serve_rdna_shared_kv_v2(
        kv, args, max_seq_len=512, force_batched_tree=True
    )
    assert len(v2_calls) == 1
    assert v2_calls[0]["window"] == 2047
    assert v2_calls[0]["num_splits"] == 4

    # Batched/dynamic tree Full routes to v2 with window=-1 and splits=8 (c=4 TP1).
    v2_calls.clear()
    kv_full, args_full = _make_args(4, 2, (-1, -1))
    assert impl._serve_rdna_shared_kv_v2(
        kv_full, args_full, max_seq_len=512, force_batched_tree=True
    )
    assert len(v2_calls) == 1
    assert v2_calls[0]["window"] == -1
    assert v2_calls[0]["num_splits"] == 8

    # TP2 (kv_heads=1) at c=8 scales to splits=8 (Full) / 4 (SWA) -> 1 WG/CU.
    v2_calls.clear()
    kv_tp2, args_tp2_full = _make_args(8, 1, (-1, -1))
    assert impl._serve_rdna_shared_kv_v2(
        kv_tp2, args_tp2_full, max_seq_len=512, force_batched_tree=True
    )
    assert v2_calls[0]["num_splits"] == 8
    v2_calls.clear()
    kv_tp2_swa, args_tp2_swa = _make_args(8, 1, (2047, 0))
    assert impl._serve_rdna_shared_kv_v2(
        kv_tp2_swa, args_tp2_swa, max_seq_len=512, force_batched_tree=True
    )
    assert v2_calls[0]["num_splits"] == 4

    # c=1 keeps num_splits=None (default_num_splits_v2).
    v2_calls.clear()
    kv_c1, args_c1 = _make_args(1, 2, (2047, 0))
    assert impl._serve_rdna_shared_kv_v2(
        kv_c1, args_c1, max_seq_len=512, force_batched_tree=True
    )
    assert v2_calls[0]["num_splits"] is None

    # Verify _warmup_rdna_shared_kv_v2 warms BOTH Full and SWA when batched tree is ON.
    warm_calls: list[dict] = []
    monkeypatch.setattr(
        v2_mod,
        "warm_up_shared_kv_rdna_v2",
        lambda dev, **kw: warm_calls.append(kw),
    )
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)

    def _fake_layer(win):
        im = object.__new__(TritonAttentionImpl)
        im.attn_type = AttentionType.DECODER
        im._kv_quant_mode = KVQuantMode.NONE
        im.head_size = 128
        im.num_heads = 32
        im.num_kv_heads = 2
        im.sliding_window = win
        im.logits_soft_cap = 0.0
        im.sinks = None
        return types.SimpleNamespace(
            impl=im, kv_cache=torch.zeros((2, 2, 16, 256), dtype=torch.bfloat16)
        )

    runner = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(
            static_forward_context={
                "swa": _fake_layer((2047, 0)),
                "full": _fake_layer((-1, -1)),
            }
        ),
        attn_groups=[[types.SimpleNamespace(layer_names=["swa", "full"])]],
    )
    warmup_mod._warmup_rdna_shared_kv_v2(runner)
    warm_windows = {c["windows"] for c in warm_calls}
    assert warm_windows == {(2047,), (-1,)}
    assert all(c["all_m_tree_mode1"] is True for c in warm_calls)


def test_dynamic_sort_key_matches_sort_batch_req_ids():
    """Bit-packed GPU sort key matches Python `sort_batch_req_ids` across ties,
    no-draft requests (`c=1`), and `c == decode_query_len` priority."""
    import random

    from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_dynamic import dynamic_sort_key

    rng = random.Random(2026)
    for _ in range(500):
        nr = rng.randint(1, 8)
        dq_len = rng.choice([1, 8, 12, 16])
        counts = [rng.choice([1, 2, 3, 4, 7, 8, 12, 15, 16]) for _ in range(nr)]
        req_ids = [f"r{i}" for i in range(nr)]
        want = sort_batch_req_ids(
            dict(zip(req_ids, counts)),
            {r: ([-1] * (c - 1)) if c > 1 else [] for r, c in zip(req_ids, counts)},
            dq_len,
        )
        got_perm = sorted(
            range(nr), key=lambda i: dynamic_sort_key(counts[i], i, dq_len)
        )
        got = [req_ids[i] for i in got_perm]
        assert got == want, (
            f"Mismatch for counts={counts}, dq={dq_len}: {got} != {want}"
        )


def test_pending_dynamic_allocation_and_draft_tokens_handler():
    """`PendingDynamicAllocation` defers sync to `DraftTokensHandler.get_draft_tokens`
    and resolves sorted request order + DeviceDraftTree without extra copies."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_dynamic import (
        _DYNAMIC_META_LEN,
        PendingDynamicAllocation,
    )
    from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

    buf = DynamicBatchedTreeBuffers(torch.device("cpu"), max_reqs=4, fixed_budget=32)
    orig_req_ids = ("req-a", "req-b", "req-c", "req-d")
    # Suppose orig counts = (4, 16, 1, 11) with decode_query_len=16 ->
    # sorted order: req-b (16), req-a (4), req-d (11), req-c (1) -> perm=(1, 0, 3, 2).
    meta = torch.zeros(_DYNAMIC_META_LEN, dtype=torch.int32)
    meta[0:4] = torch.tensor([4, 16, 1, 11], dtype=torch.int32)
    meta[8:12] = torch.tensor([16, 4, 11, 1], dtype=torch.int32)
    meta[16:20] = torch.tensor([1, 0, 3, 2], dtype=torch.int32)
    meta[24] = 32
    meta[25] = 18_500_000  # 18.5 expected tokens
    buf._row_counts[:4] = meta[8:12]
    buf._row_offsets[:5] = torch.tensor([0, 16, 20, 31, 32], dtype=torch.int32)

    sync_calls = 0

    class _FakeEvent:
        def synchronize(self):
            nonlocal sync_calls
            sync_calls += 1

    pending = PendingDynamicAllocation(buf, orig_req_ids, meta, _FakeEvent())
    handler = DraftTokensHandler(device=None)
    fake_batch = types.SimpleNamespace(
        req_ids=list(orig_req_ids), has_structured_output_reqs=False
    )
    handler.set_draft_tokens(
        fake_batch, torch.empty((4, 15)), pending_dynamic_widths=pending
    )
    # Zero sync during set_draft_tokens!
    assert sync_calls == 0

    drafts = handler.get_draft_tokens()
    assert drafts is not None
    assert sync_calls == 1
    assert drafts.req_ids == list(orig_req_ids)
    assert [len(d) for d in drafts.draft_token_ids] == [3, 15, 0, 10]

    # Resolve reuses cached sync without synchronizing again.
    sorted_rids, alloc = pending.resolve()
    assert sync_calls == 1
    assert sorted_rids == ("req-b", "req-a", "req-d", "req-c")
    assert alloc.row_counts_cpu == (16, 4, 11, 1)
    assert alloc.row_offsets_cpu == (0, 16, 20, 31, 32)
    assert alloc.total_rows == 32
    assert abs(alloc.expected_tokens - 18.5) < 1e-6
    assert alloc.tree.rows_per_req == 16
    assert buf.tree is alloc.tree


def test_device_draft_tree_positions_uses_output_size(monkeypatch):
    """`DeviceDraftTree.positions()` passes `output_size` to `repeat_interleave`
    so GPU dynamic sampling avoids a hidden synchronous D2H `.sum().item()`."""
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree import DeviceDraftTree

    seen_output_sizes: list[int | None] = []
    real_ri = torch.repeat_interleave

    def _spy_ri(*args, **kwargs):
        seen_output_sizes.append(kwargs.get("output_size"))
        return real_ri(*args, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", _spy_ri)

    counts = torch.tensor([3, 1, 4], dtype=torch.int32)
    offsets = torch.tensor([0, 3, 4, 8], dtype=torch.int32)
    depths = torch.tensor([0, 1, 2, 0, 0, 1, 1, 2], dtype=torch.int64)
    tree = DeviceDraftTree(
        tokens=torch.zeros(8, dtype=torch.int64),
        parents=torch.full((8,), -1, dtype=torch.int64),
        depths=depths,
        ancestors=torch.ones(8, dtype=torch.int64),
        num_reqs=3,
        rows_per_req=4,
        row_offsets=offsets,
        row_counts=counts,
    )
    pos = tree.positions(torch.tensor([100, 200, 300]), torch.device("cpu"))
    assert seen_output_sizes == [8]
    assert pos.tolist() == [100, 101, 102, 200, 300, 301, 301, 302]


def test_mi355x_batch_verify_warmup_covers_c4_splits32_and_num_warps1(monkeypatch):
    """Regression for mi-g4-59: warmup_glimmer_aiter_unified_verify warms
    batch=4 (SPLITS=32, ROWS in {2,4,8,16}) so `_verify_prefix`/`_merge_prefix`
    never late-JIT during dynamic c=4 runs, and `_select_dynamic_joint_gpu_kernel`
    launches with `num_warps=1` (0 s_barrier) and `do_not_specialize`."""
    import inspect
    import sys

    from vllm.models.muse_glimmer.amd import warmup_mi355x as mi_warm
    from vllm.v1.attention.backends import rocm_aiter_fa as fa_mod
    from vllm.v1.attention.ops import glimmer_batch_verify as bv_mod
    from vllm.v1.worker.gpu.spec_decode.dflash2 import tree_dynamic as td_mod

    # 1. Verify num_warps=1 and do_not_specialize on GPU dynamic tree allocator.
    alloc_src = inspect.getsource(td_mod.DynamicBatchedTreeBuffers.allocate_async)
    assert "num_warps=1" in alloc_src
    td_src = inspect.getsource(td_mod)
    assert '"num_reqs"' in td_src and "do_not_specialize" in td_src

    # 2. Verify warmup_glimmer_aiter_unified_verify calls batch_verify(batch=4,
    #    query_len=8) -> SPLITS=32, ROWS=8!
    monkeypatch.setattr(envs, "VLLM_ROCM_GLIMMER_BATCH_VERIFY", True)
    monkeypatch.setattr(envs, "VLLM_GLIMMER_BATCHED_TREE", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY", False)

    fake_rocm = types.ModuleType("vllm.platforms.rocm")
    fake_rocm.on_gfx950 = lambda: True
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", fake_rocm)

    fake_aiter_ua = types.ModuleType("aiter.ops.triton.unified_attention")
    fake_aiter_ua.unified_attention = lambda **kw: None
    fake_aiter_tk = types.ModuleType(
        "aiter.ops.triton._triton_kernels.attention.unified_attention"
    )
    fake_aiter_tk.reduce_segments = lambda **kw: None
    for mod_name in (
        "aiter",
        "aiter.ops",
        "aiter.ops.triton",
        "aiter.ops.triton._triton_kernels",
        "aiter.ops.triton._triton_kernels.attention",
    ):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.unified_attention", fake_aiter_ua
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.triton._triton_kernels.attention.unified_attention",
        fake_aiter_tk,
    )

    bv_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        bv_mod,
        "batch_verify",
        lambda q, k, v, out, starts, lengths, pages, max_q, scale: bv_calls.append(
            (int(lengths.numel()), int(max_q))
        ),
    )

    impl = object.__new__(fa_mod.AiterFlashAttentionImpl)
    impl.sliding_window = (-1, -1)
    impl.num_heads = 32
    impl.scale = 128**-0.5
    impl.logits_soft_cap = 0.0
    impl.sinks = None
    impl.supports_row_attention_cache = lambda kv: True
    kv_cache = torch.zeros((2, 2, 16, 2, 128), dtype=torch.bfloat16)
    impl._split_kv_cache = lambda kv, use_typed=True: (kv[0], kv[1])
    table = torch.zeros((16, 8), dtype=torch.int32)

    runner = types.SimpleNamespace(
        max_num_reqs=4,
        compilation_config=types.SimpleNamespace(
            static_forward_context={
                "full0": types.SimpleNamespace(impl=impl, kv_cache=kv_cache)
            }
        ),
        block_tables=types.SimpleNamespace(input_block_tables=[table]),
        attn_groups=[
            [types.SimpleNamespace(kernel_block_table=None, layer_names=["full0"])]
        ],
        kv_cache_config=types.SimpleNamespace(group_id_by_layer={"full0": 0}),
    )
    mi_warm.warmup_glimmer_aiter_unified_verify(runner)
    assert (4, 8) in bv_calls
    assert (4, 4) in bv_calls
    assert (4, 16) in bv_calls
    assert (4, 2) in bv_calls
    # batch=32 skipped safely when table.shape[0] == 16 < 32.
    assert all(b <= 16 for b, _ in bv_calls)
