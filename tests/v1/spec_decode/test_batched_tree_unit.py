# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for segmented batched draft trees (B in 1..4, R in 8/12/16)."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

import vllm.envs as envs
from vllm.v1.worker.gpu.spec_decode.dflash2.tree import (
    DEFAULT_TRUST_TABLE,
    DeviceDraftTree,
    build_device_tree,
    calibrate_tree_log_probs,
    calibrate_tree_log_probs_batched,
    follow_batched_device_path,
    follow_device_path,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_attention import (
    compact_batched_hidden_rows,
    compact_batched_paged_rows,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_kernels import (
    BatchedTreeBuffers,
    apply_rng_gumbel_weights,
    apply_rng_gumbel_weights_batched,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
    BATCHED_TREE_MAX_TOTAL_ROWS,
    TreeRound,
    batched_rowwise_graph_paths,
    parse_batched_tree_max_reqs,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_sampling import (
    apply_tree_penalties,
    apply_tree_thinking_budget,
    sample_tree_winners,
)


def _make_random_lattice(
    b: int,
    rows_per_req: int,
    seed: int = 42,
    vocab: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    steps = rows_per_req - 1
    # DFlash2 top-k emits 16 distinct candidate token IDs per (req, step).
    ids = torch.empty((b, steps, 16), dtype=torch.int64)
    for req in range(b):
        for s in range(steps):
            ids[req, s] = torch.randperm(vocab - 10, generator=g)[:16] + 10
    scores = torch.randn((b, steps, 16, 16), generator=g, dtype=torch.float32) * 2.0
    anchors = torch.randint(10, vocab, (b,), generator=g, dtype=torch.int64)
    chain = torch.randint(
        10, vocab, (b * rows_per_req,), generator=g, dtype=torch.int32
    )
    for req in range(b):
        chain[req * rows_per_req] = anchors[req].to(torch.int32)
    return ids, scores, anchors, chain


@pytest.mark.parametrize("rows_per_req", [8, 12, 16])
def test_batched_selection_matches_independent_single_trees_and_paths(
    rows_per_req: int,
):
    """4 independent requests produce independent segmented trees and paths."""
    b = 4
    ids, scores, anchors, chain = _make_random_lattice(
        b, rows_per_req, seed=100 + rows_per_req
    )
    buf = BatchedTreeBuffers(torch.device("cpu"), max_reqs=4)
    tree = buf.select(
        ids, scores, anchors, chain, num_reqs=b, rows_per_req=rows_per_req
    )

    assert tree.num_reqs == b
    assert tree.rows_per_req == rows_per_req
    assert tree.tokens.shape == (b * rows_per_req,)
    assert tree.parents.shape == (b * rows_per_req,)
    assert tree.depths.shape == (b * rows_per_req,)
    assert tree.ancestors.shape == (b * rows_per_req,)

    # For R=16, every request segment must match build_device_tree bit-for-bit!
    if rows_per_req == 16:
        for req in range(b):
            off = req * 16
            ref = build_device_tree(
                ids[req], scores[req], anchors[req], chain[off : off + 16]
            )
            assert torch.equal(tree.tokens[off : off + 16], ref.tokens)
            assert torch.equal(tree.parents[off : off + 16], ref.parents)
            assert torch.equal(tree.depths[off : off + 16], ref.depths)
            assert torch.equal(tree.ancestors[off : off + 16], ref.ancestors)

    # Verify per-request rowwise_paths() stays strictly local to [0..R-1].
    paths = tree.rowwise_paths()
    assert paths.shape == (b * rows_per_req, 17)
    for req in range(b):
        off = req * rows_per_req
        for u in range(rows_per_req):
            depth = int(tree.depths[off + u].item())
            assert int(paths[off + u, 0].item()) == depth
            ancestor_rows = paths[off + u, 1 : 2 + depth].tolist()
            assert ancestor_rows[0] == 0
            assert ancestor_rows[-1] == u
            assert all(0 <= r < rows_per_req for r in ancestor_rows)
            # Reconstruct bitmask from ancestor_rows and verify exact match.
            mask = 0
            for r in ancestor_rows:
                mask |= 1 << r
            assert mask == int(tree.ancestors[off + u].item())

    # Check per-request anchor position offset.
    base_pos = torch.tensor([100, 500, 1024, 4096], dtype=torch.int64)
    pos = tree.positions(base_pos, torch.device("cpu"))
    for req in range(b):
        off = req * rows_per_req
        expected = base_pos[req] + tree.depths[off : off + rows_per_req]
        assert torch.equal(pos[off : off + rows_per_req], expected)


@pytest.mark.parametrize("rows_per_req", [8, 12, 16])
def test_batched_stage_and_restore_roundtrip(rows_per_req: int):
    b = 4
    total = b * rows_per_req
    ids, scores, anchors, chain = _make_random_lattice(
        b, rows_per_req, seed=200 + rows_per_req
    )
    buf = BatchedTreeBuffers(torch.device("cpu"), max_reqs=4)
    tree = buf.select(
        ids, scores, anchors, chain, num_reqs=b, rows_per_req=rows_per_req
    )

    base = torch.tensor([10, 50, 90, 130], dtype=torch.int64)
    orig_pos = (
        base[:, None] + torch.arange(rows_per_req, dtype=torch.int64)[None, :]
    ).reshape(total)
    positions = orig_pos.clone()
    input_ids = chain.clone()
    paths_full, linear_full = batched_rowwise_graph_paths(
        torch.device("cpu"), rows_per_req
    )
    paths = paths_full[:total].clone()
    linear = linear_full[:total].clone()

    buf.stage(positions, input_ids, paths, restore=False, stage_ids=True)
    assert torch.equal(positions, tree.positions(base, torch.device("cpu")))
    assert torch.equal(input_ids.long(), tree.tokens)
    assert torch.equal(paths, tree.rowwise_paths())

    buf.stage(positions, input_ids, paths, restore=True, stage_ids=True)
    assert torch.equal(positions, orig_pos)
    assert torch.equal(input_ids, chain)
    assert torch.equal(paths, linear)


@pytest.mark.parametrize("rows_per_req", [8, 12, 16])
def test_batched_accept_num_rejected_and_disjoint_compaction(rows_per_req: int):
    """Verify per-request walk, num_rejected, and isolated KV/hidden compaction."""
    b = 4
    total = b * rows_per_req
    ids, scores, anchors, chain = _make_random_lattice(
        b, rows_per_req, seed=300 + rows_per_req
    )
    buf = BatchedTreeBuffers(torch.device("cpu"), max_reqs=4)
    tree = buf.select(
        ids, scores, anchors, chain, num_reqs=b, rows_per_req=rows_per_req
    )

    # Craft winners so each request follows a DIFFERENT depth (1, 2, 3, 4+ steps).
    winners = torch.full((total,), 9999, dtype=torch.int64)
    expected_counts = []
    expected_paths = []
    for req in range(b):
        off = req * rows_per_req
        seg_p = tree.parents[off : off + rows_per_req].tolist()
        seg_t = tree.tokens[off : off + rows_per_req].tolist()
        target_depth = min(req + 1, rows_per_req - 1)
        at = 0
        path = [0]
        for _ in range(target_depth):
            children = [u for u in range(1, rows_per_req) if seg_p[u] == at]
            if not children:
                break
            nxt = children[-1]  # pick a non-trivial child index (often > depth!)
            winners[off + at] = seg_t[nxt]
            at = nxt
            path.append(nxt)
        # Bonus token does not match any child of `at` -> stops here.
        winners[off + at] = 7000 + req
        expected_paths.append(path)
        expected_counts.append(len(path))

    emitted, count = buf.accept(winners=winners)
    assert emitted.shape == (b, rows_per_req)
    assert count.tolist() == expected_counts
    num_rejected = rows_per_req - count
    assert num_rejected.tolist() == [rows_per_req - c for c in expected_counts]

    # Cross-check against follow_batched_device_path and single-req follow_device_path.
    rows_ref, toks_ref, cnt_ref = follow_batched_device_path(tree, winners)
    assert torch.equal(buf.accepted[:total], rows_ref)
    assert torch.equal(emitted, toks_ref)
    assert torch.equal(count, cnt_ref)
    for req in range(b):
        off = req * rows_per_req
        sub_tree = DeviceDraftTree(
            tree.tokens[off : off + rows_per_req],
            tree.parents[off : off + rows_per_req],
            tree.depths[off : off + rows_per_req],
            tree.ancestors[off : off + rows_per_req],
            num_reqs=1,
            rows_per_req=rows_per_req,
        )
        r1, t1, c1 = follow_device_path(sub_tree, winners[off : off + rows_per_req])
        assert int(c1.item()) == expected_counts[req]
        assert torch.equal(emitted[req], t1)
        assert torch.equal(rows_ref[off : off + rows_per_req].long(), r1)

    # Disjoint KV page & hidden compaction: tag every slot/row uniquely with
    # (req * 1000 + local_row) and verify each request's compacted prefix has
    # its exact accepted path and NEVER leaks another request's tag!
    page_size = 16
    num_pages = 8
    pages = torch.zeros((num_pages, page_size, 2, 8), dtype=torch.bfloat16)
    # Assign disjoint physical slots in reversed page order across requests.
    slots = torch.arange(total, dtype=torch.int64) + 16  # skip page 0
    hidden = torch.zeros((total, 8), dtype=torch.bfloat16)
    for req in range(b):
        for local_r in range(rows_per_req):
            g_row = req * rows_per_req + local_r
            tag = float(req * 32 + local_r + 1)
            hidden[g_row].fill_(tag)
            sl = int(slots[g_row].item())
            pages[sl // page_size, sl % page_size].fill_(tag)

    tr = TreeRound(
        tree=tree,
        caches=[(pages, slots)],
        buffers=None,
        num_reqs=b,
        rows_per_req=rows_per_req,
    )
    out_toks, out_cnt = tr.commit(None, hidden, None, winners=winners)
    assert torch.equal(out_toks, emitted)
    assert torch.equal(out_cnt, count)

    for req in range(b):
        path = expected_paths[req]
        for dst, src_local in enumerate(path):
            g_dst = req * rows_per_req + dst
            want_tag = float(req * 32 + src_local + 1)
            assert float(hidden[g_dst, 0].item()) == want_tag
            sl = int(slots[g_dst].item())
            got_tag = float(pages[sl // page_size, sl % page_size, 0, 0].item())
            assert got_tag == want_tag

    # Also test force_rejection=True keeps every request's root winner & count=1.
    tr_fr = TreeRound(
        tree=tree,
        caches=[],
        buffers=None,
        num_reqs=b,
        rows_per_req=rows_per_req,
    )
    fr_toks, fr_cnt = tr_fr.commit(
        None, hidden.clone(), None, force_rejection=True, winners=winners
    )
    assert fr_cnt.tolist() == [1] * b
    assert fr_toks[:, 0].tolist() == winners[:total:rows_per_req].tolist()
    assert (fr_toks[:, 1:] == -1).all()


@pytest.mark.parametrize("rng_mode", ["f5", "ze"])
@pytest.mark.parametrize("use_fp64", [False, True])
def test_batched_mixed_greedy_and_rng_coupled_matches_single_bit_exact(
    rng_mode: str, use_fp64: bool
):
    """Mixed c4 batch (T=0.0 greedy + T=0.7/1.0 RNG-coupled f5/ze) matches
    independent single-request calibration & tree selection bit-for-bit."""
    b = 4
    r = 16
    ids, scores, anchors, chain = _make_random_lattice(b, r, seed=777)
    temps = torch.tensor([0.0, 0.7, 1.0, 0.7], dtype=torch.float32)
    seeds = torch.tensor([111, 222, 333, 444], dtype=torch.int64)
    idx_map = torch.tensor([3, 1, 0, 2], dtype=torch.int64)
    base_pos = torch.tensor([12, 45, 88, 256], dtype=torch.int64)

    w_batched = calibrate_tree_log_probs_batched(scores, temps, DEFAULT_TRUST_TABLE)
    w_batched = apply_rng_gumbel_weights_batched(
        w_batched,
        ids,
        seeds,
        idx_map,
        base_pos,
        temps,
        rng_scale=0.70,
        rng_max_depth=5,
        rng_mode=rng_mode,
        ze_beta=0.25,
        use_fp64=use_fp64,
        log_once=False,
    )
    for req in range(b):
        t = float(temps[req].item())
        w_ref = calibrate_tree_log_probs(scores[req], t, DEFAULT_TRUST_TABLE)
        if t > 0.0:
            w_ref = apply_rng_gumbel_weights(
                w_ref,
                ids[req],
                seeds,
                idx_map[req : req + 1],
                base_pos[req : req + 1],
                rng_scale=0.70,
                rng_max_depth=5,
                rng_mode=rng_mode,
                ze_beta=0.25,
                use_fp64=use_fp64,
                log_once=False,
            )
        assert torch.allclose(w_batched[req], w_ref, atol=1e-6, rtol=1e-6)

    # Full end-to-end BatchedTreeBuffers.select must match build_device_tree per req!
    buf = BatchedTreeBuffers(torch.device("cpu"), max_reqs=4)
    tree = buf.select(
        ids,
        scores,
        anchors,
        chain,
        num_reqs=b,
        rows_per_req=r,
        temperatures=temps,
        trust_table=DEFAULT_TRUST_TABLE,
        seeds=seeds,
        idx_mapping=idx_map,
        base_pos=base_pos,
        use_fp64=use_fp64,
        rng_scale=0.70,
        rng_max_depth=5,
        rng_mode=rng_mode,
        ze_beta=0.25,
    )
    for req in range(b):
        off = req * r
        t = float(temps[req].item())
        ref = build_device_tree(
            ids[req],
            scores[req],
            anchors[req],
            chain[off : off + r],
            temperature=t,
            trust_table=DEFAULT_TRUST_TABLE,
            seeds=seeds,
            idx_mapping=idx_map[req : req + 1],
            base_pos=base_pos[req : req + 1],
            use_fp64=use_fp64,
            rng_scale=0.70 if t > 0.0 else 0.0,
            rng_max_depth=5,
            rng_mode=rng_mode,
            ze_beta=0.25 if t > 0.0 else 0.0,
        )
        assert torch.equal(tree.tokens[off : off + r], ref.tokens)
        assert torch.equal(tree.parents[off : off + r], ref.parents)
        assert torch.equal(tree.depths[off : off + r], ref.depths)
        assert torch.equal(tree.ancestors[off : off + r], ref.ancestors)


def test_batched_penalties_thinking_budget_and_sampling_isolation():
    """Per-request penalties, thinking budget, and Gumbel draws stay isolated."""
    b = 4
    r = 8
    total = b * r
    vocab = 64
    ids, scores, anchors, chain = _make_random_lattice(b, r, seed=909, vocab=vocab)
    buf = BatchedTreeBuffers(torch.device("cpu"), max_reqs=4)
    tree = buf.select(ids, scores, anchors, chain, num_reqs=b, rows_per_req=r)

    g = torch.Generator().manual_seed(123)
    logits = torch.randn((total, vocab), generator=g, dtype=torch.float32)
    exp_idx = torch.arange(b, dtype=torch.int64).repeat_interleave(r)
    rep = torch.tensor([1.0, 1.3, 1.0, 1.2], dtype=torch.float32)
    freq = torch.tensor([0.0, 0.0, 0.5, 0.2], dtype=torch.float32)
    pres = torch.tensor([0.0, 0.4, 0.0, 0.3], dtype=torch.float32)
    prompt_mask = torch.zeros((b, (vocab + 31) // 32), dtype=torch.int32)
    out_counts = torch.zeros((b, vocab), dtype=torch.int32)

    batched_logits = logits.clone()
    apply_tree_penalties(
        batched_logits,
        exp_idx,
        tree.tokens,
        tree.ancestors,
        rep,
        freq,
        pres,
        prompt_mask,
        out_counts,
        rows_per_req=r,
    )
    # Compare each segment against independent single-request penalty call.
    for req in range(b):
        off = req * r
        single_logits = logits[off : off + r].clone()
        apply_tree_penalties(
            single_logits,
            torch.full((r,), req, dtype=torch.int64),
            tree.tokens[off : off + r],
            tree.ancestors[off : off + r],
            rep,
            freq,
            pres,
            prompt_mask,
            out_counts,
            rows_per_req=r,
        )
        assert torch.allclose(batched_logits[off : off + r], single_logits, atol=1e-6)

    # Thinking budget isolation: req 1 hits budget (forced end token 60),
    # req 0/2/3 have budget=-1 (untouched).
    all_toks = torch.zeros((b, 32), dtype=torch.int32)
    all_toks[1, :4] = torch.tensor([50, 11, 12, 13], dtype=torch.int32)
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
        reasoning_start_token_ids=torch.tensor([50], dtype=torch.int32),
        natural_reasoning_end_token_ids=torch.tensor([60], dtype=torch.int32),
        reasoning_end_token_ids=torch.tensor([60], dtype=torch.int32),
    )
    tb_logits = logits.clone()
    apply_tree_thinking_budget(
        tb_logits,
        tree,
        tb,
        torch.arange(b, dtype=torch.int64),
        exp_idx,
    )
    assert (tb_logits[r : 2 * r, 60] == 1.0e9).all()
    assert torch.equal(tb_logits[:r], logits[:r])
    assert torch.equal(tb_logits[2 * r :], logits[2 * r :])

    # End-to-end sample_tree_winners matches independent single-request calls!
    temps = torch.tensor([0.0, 0.7, 1.0, 0.8], dtype=torch.float32)
    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
    base_pos = torch.tensor([20, 40, 60, 80], dtype=torch.int64)
    linear_pos = (
        base_pos[:, None] + torch.arange(r, dtype=torch.int64)[None, :]
    ).reshape(total)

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
        idx_mapping=torch.arange(b, dtype=torch.int64),
        idx_mapping_np=np.arange(b, dtype=np.int64),
        expanded_idx_mapping=exp_idx,
        positions=linear_pos,
        seq_lens_cpu_upper_bound=torch.full((b,), 128, dtype=torch.int32),
    )
    winners_batched = sample_tree_winners(tree, logits.clone(), sampler, batch)
    assert winners_batched.shape == (total,)
    for req in range(b):
        off = req * r
        sub_tree = DeviceDraftTree(
            tree.tokens[off : off + r],
            tree.parents[off : off + r],
            tree.depths[off : off + r],
            tree.ancestors[off : off + r],
            num_reqs=1,
            rows_per_req=r,
        )
        sub_batch = types.SimpleNamespace(
            idx_mapping=torch.tensor([req], dtype=torch.int64),
            idx_mapping_np=np.array([req], dtype=np.int64),
            expanded_idx_mapping=torch.full((r,), req, dtype=torch.int64),
            positions=linear_pos[off : off + r],
            seq_lens_cpu_upper_bound=torch.tensor([128], dtype=torch.int32),
        )
        w_single = sample_tree_winners(
            sub_tree, logits[off : off + r].clone(), sampler, sub_batch
        )
        assert torch.equal(winners_batched[off : off + r], w_single)


def test_batched_tree_limits_and_default_off():
    assert envs.VLLM_GLIMMER_BATCHED_TREE is False
    assert envs.VLLM_GLIMMER_BATCHED_TREE_MAX_REQS == 0
    assert parse_batched_tree_max_reqs(0) == 4
    assert parse_batched_tree_max_reqs(2) == 2
    assert parse_batched_tree_max_reqs(16) == 4  # capped at 4 (M <= 64)

    buf = BatchedTreeBuffers(torch.device("cpu"), max_reqs=4)
    ids, scores, anchors, chain = _make_random_lattice(5, 16, seed=1)
    # Exceeding max_reqs (5 > 4) or total_rows (80 > 64) is cleanly rejected.
    with pytest.raises(ValueError):
        buf.select(ids, scores, anchors, chain, num_reqs=5, rows_per_req=16)
    with pytest.raises(ValueError):
        buf.select(
            ids[:1], scores[:1], anchors[:1], chain[:10], num_reqs=1, rows_per_req=10
        )
    assert BATCHED_TREE_MAX_TOTAL_ROWS == 64

    # Verify compact_batched_paged_rows / compact_batched_hidden_rows skip PAD (-1).
    pages = torch.arange(32 * 4, dtype=torch.bfloat16).view(2, 16, 1, 4)
    orig_pages = pages.clone()
    pad_slots = torch.full((16,), -1, dtype=torch.int64)
    local_rows = torch.arange(8, dtype=torch.int32).repeat(2)
    compact_batched_paged_rows(pages, pad_slots, local_rows, num_reqs=2, rows_per_req=8)
    assert torch.equal(pages, orig_pages)
    hid = torch.arange(16 * 4, dtype=torch.bfloat16).view(16, 4)
    compact_batched_hidden_rows(hid, local_rows, num_reqs=2, rows_per_req=8)
    assert hid.shape == (16, 4)


def test_batched_rng_couple_noncontiguous_base_pos_stride():
    """Regression test: strided base_pos slice (batch.positions[:total:R]) must
    preserve per-request anchor positions in both Triton launcher and CPU path."""
    import ast
    import inspect

    from vllm.v1.worker.gpu.spec_decode.dflash2 import tree_kernels

    b, d, r = 4, 15, 8
    total = b * r
    # Build linear positions matching model_runner.py:2557 layout where each
    # request occupies r contiguous rows with divergent anchors.
    anchors = [100, 250, 1024, 4096]
    positions = torch.zeros(total, dtype=torch.int64)
    for req, a in enumerate(anchors):
        positions[req * r : (req + 1) * r] = torch.arange(a, a + r, dtype=torch.int64)
    strided_base_pos = positions[:total:r]
    assert strided_base_pos.stride(0) == r
    assert strided_base_pos.tolist() == anchors

    # Also test non-contiguous idx_mapping slice.
    idx_backing = torch.tensor([3, 99, 1, 99, 0, 99, 2, 99], dtype=torch.int64)
    strided_idx = idx_backing[::2]
    assert strided_idx.stride(0) == 2

    seeds = torch.tensor([111, 222, 333, 444], dtype=torch.int64)
    temps = torch.tensor([0.7, 9.0, 1.0, 9.0, 0.0, 9.0, 0.8, 9.0])[::2]

    g = torch.Generator().manual_seed(17)
    base_weights = torch.randn((b, d, 16, 16), generator=g, dtype=torch.float32)
    ids = torch.randint(0, 50000, (b, d, 16), generator=g, dtype=torch.int32)

    for use_fp64 in (False, True):
        for rng_mode in ("ze", "f5"):
            out_batched = tree_kernels.apply_rng_gumbel_weights_batched(
                base_weights.clone(),
                ids,
                seeds,
                strided_idx,
                strided_base_pos,
                temps,
                rng_max_depth=d,
                rng_mode=rng_mode,
                ze_beta=0.25,
                use_fp64=use_fp64,
                log_once=False,
            )
            for req in range(b):
                if float(temps[req].item()) <= 0.0:
                    assert torch.equal(out_batched[req], base_weights[req])
                    continue
                ref = tree_kernels.apply_rng_gumbel_weights(
                    base_weights[req].clone(),
                    ids[req],
                    seeds,
                    strided_idx[req : req + 1],
                    torch.tensor([anchors[req]], dtype=torch.int64),
                    rng_max_depth=d,
                    rng_mode=rng_mode,
                    ze_beta=0.25,
                    use_fp64=use_fp64,
                    log_once=False,
                )
                assert torch.equal(out_batched[req], ref)

    # Verify the Triton kernel signature & body explicitly honor strides.
    module_source = inspect.getsource(tree_kernels)
    kernel = next(
        node
        for node in ast.parse(module_source).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_apply_rng_gumbel_weights_batched_kernel"
    )
    src = ast.get_source_segment(module_source, kernel)
    assert src is not None
    assert "base_pos_stride" in src
    assert "req * base_pos_stride" in src
    assert "idx_mapping_stride" in src
    assert "req * idx_mapping_stride" in src
    caller_src = inspect.getsource(tree_kernels.apply_rng_gumbel_weights_batched)
    assert "base_pos.stride(0)" in caller_src
    assert "idx_mapping.stride(0)" in caller_src
