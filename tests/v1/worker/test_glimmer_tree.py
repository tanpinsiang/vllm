# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.tree import (
    DEFAULT_TRUST_TABLE,
    DeviceDraftTree,
    DraftTree,
    build_device_tree,
    build_tree,
    calibrate_tree_log_probs,
    follow_device_path,
    follow_path,
    greedy_device_path,
    greedy_path,
    parse_trust_table,
    tree_allowed,
    trusted_probability,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_attention import (
    compact_hidden_rows,
    compact_paged_rows,
    paged_rows,
    tree_attention,
    visibility,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
    TreeRound,
    plain_greedy,
    sampled_tree_supported,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_sampling import (
    apply_tree_penalties,
    filter_tree_logits_pytorch,
)


def test_best_first_tree_descends_runner_up_and_emits_bonus():
    candidates = [[10, 11], [12, 13]]
    scores = [[[1.2, 1.0], [1.2, 1.0]], [[10.0, 0.0], [0.0, 10.0]]]
    tree = build_tree(candidates, scores, anchor_token=1, budget=4)
    assert tree.tokens == (1, 10, 12, 11, 13)
    assert tree.parents == (-1, 0, 1, 0, 3)
    assert tree.depths == (0, 1, 2, 1, 2)
    assert tree.ancestors == (1, 3, 7, 9, 25)
    assert greedy_path(tree, [11, 12, 777, 13, 42]) == ([0, 3, 4], [11, 13, 42])
    assert greedy_path(tree, [99, 12, 777, 13, 42]) == ([0], [99])
    assert greedy_path(tree, [10, 12, 777, 13, 42]) == ([0, 1, 2], [10, 12, 777])


def test_duplicate_candidates_collapse_to_unique_siblings():
    tree = build_tree([[10, 10, 11]], [[[0.0, 2.0, 1.0]]], 1)
    assert tree.tokens == (1, 10, 11)
    assert tree.parents == (-1, 0, 0)


def test_greedy_and_single_request_require_the_switch():
    assert tree_allowed(1, 0.0, True)
    assert not tree_allowed(1, 0.0, False)
    assert not tree_allowed(2, 0.0, True)
    assert not tree_allowed(1, 1.0, True)


def test_sliding_mask_uses_depth_instead_of_physical_row():
    tree = DraftTree((1, 2, 3, 4), (-1, 0, 1, 0), (0, 1, 2, 1), (1, 3, 7, 9))
    mask = visibility(tree, 2, 3, torch.device("cpu"))
    assert mask.int().tolist() == [
        [1, 1, 1, 0, 0, 0],
        [0, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0],
        [0, 1, 1, 0, 0, 1],
    ]
    assert tree.positions(8, torch.device("cpu")).tolist() == [8, 9, 10, 9]


def test_paged_attention_matches_serial_ancestor_lists():
    torch.manual_seed(42)
    tree = DraftTree((1, 2, 3, 4), (-1, 0, 1, 0), (0, 1, 2, 1), (1, 3, 7, 9))
    table = torch.tensor([2, 0, 1])
    query = torch.randn(4, 4, 8)
    key = torch.randn(3, 2, 2, 8)
    value = torch.randn_like(key)
    serial_key = key[table].flatten(0, 1).repeat_interleave(2, 1)
    serial_value = value[table].flatten(0, 1).repeat_interleave(2, 1)
    scale = 8**-0.5
    got = tree_attention(query, key, value, table, 2, tree, scale, window=3)
    for i, indices in enumerate(([0, 1, 2], [1, 2, 3], [2, 3, 4], [1, 2, 5])):
        k, v = serial_key[indices], serial_value[indices]
        wanted = ((k * query[i]).sum(-1) * scale).softmax(0)
        wanted = (wanted[..., None] * v).sum(0)
        torch.testing.assert_close(got[i], wanted)


def test_branch_commit_compacts_cache_and_taps_in_physical_page_order():
    tree = DraftTree(
        (1, 2, 3, 4, 5), (-1, 0, 1, 0, 3), (0, 1, 2, 1, 2), (1, 3, 7, 9, 25)
    )
    pages = torch.arange(64).reshape(4, 4, 4)
    saved = pages.clone()
    slots = torch.tensor([7, 0, 1, 2, 3])
    h = torch.arange(20).reshape(5, 4)
    tap = h.clone().mul_(3)
    logits = torch.zeros(5, 10)
    logits[0, 4] = logits[3, 5] = logits[4, 9] = 1
    device_tree = DeviceDraftTree(
        *(
            torch.tensor(t)
            for t in (tree.tokens, tree.parents, tree.depths, tree.ancestors)
        )
    )
    verify = TreeRound(device_tree, [(pages, slots)])
    emitted, count = verify.commit(logits, h, [tap])
    assert emitted.tolist() == [[4, 5, 9, -1, -1]]
    assert count.tolist() == [3]
    assert torch.equal(
        h[:3], torch.tensor([[0, 1, 2, 3], [12, 13, 14, 15], [16, 17, 18, 19]])
    )
    assert torch.equal(tap[:3], h[:3] * 3)
    assert torch.equal(pages[0, 0], saved[0, 2])
    assert torch.equal(pages[0, 1], saved[0, 3])
    assert torch.equal(pages[1, 3], saved[1, 3])


def test_compaction_handles_overlapping_source_and_destination():
    pages = torch.arange(24).reshape(3, 4, 2)
    source = pages.clone()
    slots = torch.tensor([0, 1, 2, 3, 4])
    path = torch.tensor([0, 2, 3, 4])
    compact_paged_rows(pages, slots, path)
    assert torch.equal(pages.flatten(0, 1)[:4], source.flatten(0, 1)[path])
    hidden = torch.arange(24).reshape(12, 2)
    expected = hidden[path]
    compact_hidden_rows(hidden, path)
    assert torch.equal(hidden[:4], expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_token_36_path_retains_all_kv_layers_and_five_drafter_taps(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    parents = torch.tensor([-1, 0, 1, 1, 2, 4, 1, 6, 7, 5, 3, 8, 11, 12, 13, 14])
    depths = torch.tensor([0, 1, 2, 2, 3, 4, 2, 3, 4, 5, 3, 5, 6, 7, 8, 9])
    ancestors = torch.tensor(
        [1, 3, 7, 11, 23, 55, 67, 195, 451, 567, 1035, 2499, 6595, 14787, 31171, 63939]
    )
    # Use small distinct token IDs while retaining the observed row topology.
    tree = DeviceDraftTree(
        torch.arange(16, device=device),
        parents.to(device),
        depths.to(device),
        ancestors.to(device),
    )
    accepted = torch.tensor([0, 1, 6, 7, 8, 11, 12])
    slots = torch.tensor(
        [28, 29, 30, 31, *range(16, 24), 12, 13, 14, 15], device=device
    )
    caches = [
        ((torch.arange(512, device=device).reshape(8, 4, 2, 8) + 512 * layer), slots)
        for layer in range(52)
    ]
    expected = [paged_rows(cache, slots[accepted]) for cache, slots in caches]
    hidden = torch.arange(4096, device=device).view(16, 256)
    taps = [hidden * (layer + 1) for layer in range(5)]
    expected_hidden = hidden[accepted]
    expected_taps = [tap[accepted] for tap in taps]
    logits = torch.zeros((16, 17), device=device)
    logits[accepted[:-1], accepted[1:]] = 1
    logits[accepted[-1], 16] = 1
    emitted, count = TreeRound(tree, caches).commit(logits, hidden, taps)
    assert count.tolist() == [7]
    assert emitted[0, :7].tolist() == [1, 6, 7, 8, 11, 12, 16]
    for keep, (cache, slots) in zip(expected, caches, strict=True):
        torch.testing.assert_close(paged_rows(cache, slots[:7]), keep)
    torch.testing.assert_close(hidden[:7], expected_hidden)
    for tap, keep in zip(taps, expected_taps, strict=True):
        torch.testing.assert_close(tap[:7], keep)


def test_forced_tree_rejection_keeps_only_the_target_root_token():
    tokens = torch.arange(16)
    tree = DeviceDraftTree(tokens, tokens - 1, tokens, (1 << (tokens + 1)) - 1)
    logits = torch.zeros((16, 20))
    logits[0, 1] = 1
    logits[1, 2] = 1
    hidden = torch.arange(64).view(16, 4)
    emitted, count = TreeRound(tree).commit(logits, hidden, None, force_rejection=True)
    assert count.tolist() == [1]
    assert emitted.tolist() == [[1] + [-1] * 15]
    torch.testing.assert_close(hidden, torch.arange(64).view(16, 4))


def test_rowwise_ancestry_and_compaction_cross_64_token_pages():
    parents = torch.tensor([-1, 0, 0, 1, 2, 4, 3, 6, 6, 8, 9, 10, 11, 12, 13, 14])
    depths = torch.zeros_like(parents)
    bits = torch.ones_like(parents)
    for row in range(1, len(parents)):
        parent = parents[row]
        depths[row] = depths[parent] + 1
        bits[row] = bits[parent] | (1 << row)
    tree = DeviceDraftTree(torch.arange(16), parents, depths, bits)
    path = torch.tensor([0, 1, 3, 6, 8, 9, 10])
    encoded = tree.rowwise_paths()
    assert encoded[10, 0].item() == 6
    torch.testing.assert_close(encoded[10, 1:8].long(), path)
    # Logical positions 60..75 use unrelated physical pages 3 and 1.
    slots = torch.cat((torch.arange(252, 256), torch.arange(64, 76)))
    pages = torch.arange(4 * 64 * 2).reshape(4, 64, 2)
    before = pages.clone()
    keep = paged_rows(before, slots[path])
    gather = torch.cat((path, torch.arange(len(path), len(slots))))
    compact_paged_rows(pages, slots, gather)
    torch.testing.assert_close(paged_rows(pages, slots[: len(path)]), keep)
    torch.testing.assert_close(
        paged_rows(pages, slots[len(path) :]), paged_rows(before, slots[len(path) :])
    )


@pytest.mark.parametrize("widths", [(4, 4), (1, 7)])
def test_gfx950_row_attention_batches_match_separate_requests(widths):
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    from vllm.platforms.rocm import _ON_GFX950

    if not _ON_GFX950:
        pytest.skip("requires gfx950")
    from vllm.v1.attention.ops.glimmer_row_attention import row_attention

    data = {"device": "cuda", "dtype": torch.bfloat16}
    rng = torch.Generator(device="cuda").manual_seed(512)
    k, v = torch.randn((2, 8, 32, 2, 128), generator=rng, **data).unbind()
    q = torch.randn((8, 8, 128), generator=rng, **data)
    seq_lens = torch.tensor([78, 109], device="cuda", dtype=torch.int32)
    table = torch.tensor([[7, 1, 2, 0], [3, 4, 6, 5]], device="cuda", dtype=torch.int32)
    expected = torch.empty_like(q)
    output = torch.empty_like(q)
    for i in range(2):
        rows = slice(sum(widths[:i]), sum(widths[: i + 1]))
        row_attention(
            q[rows],
            k,
            v,
            seq_lens[i : i + 1],
            table[i],
            expected[rows],
            128**-0.5,
            63,
            0,
            None,
        )
    starts = (
        torch.tensor([0, widths[0], sum(widths)], device="cuda", dtype=torch.int32)
        if widths[0] != widths[1]
        else None
    )
    row_attention(
        q,
        k,
        v,
        seq_lens,
        table,
        output,
        128**-0.5,
        63,
        0,
        None,
        query_starts=starts,
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("window", [-1, 63])
@pytest.mark.parametrize("context", [60, 253, 511])
def test_gfx950_tree_attention_is_bit_identical_to_serial(window, context):
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    from vllm.platforms.rocm import _ON_GFX950

    if not _ON_GFX950:
        pytest.skip("requires gfx950")
    from vllm.v1.attention.ops.glimmer_row_attention import row_attention

    parents = [-1, 0, 0, 1, 2, 4, 3, 6, 6, 8, 9, 10, 11, 12, 13, 14]
    paths = [[0]]
    for row, parent in enumerate(parents[1:], 1):
        paths.append([*paths[parent], row])
    encoded = torch.tensor(
        [[len(path) - 1, *path, *([16] * (16 - len(path)))] for path in paths],
        dtype=torch.int32,
        device="cuda",
    )
    rng = torch.Generator(device="cuda").manual_seed(1234)
    table = torch.randperm(10, generator=rng, device="cuda", dtype=torch.int32)
    slots = table[:, None].long() * 64 + torch.arange(64, device="cuda")
    slots = slots.flatten()
    k, v = torch.randn(
        (2, 10, 64, 2, 128), dtype=torch.bfloat16, device="cuda", generator=rng
    ).unbind()
    q = torch.randn((16, 8, 128), dtype=torch.bfloat16, device="cuda", generator=rng)
    length = torch.tensor([context + 16], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    def tree_forward():
        row_attention(q, k, v, length, table, out, 128**-0.5, window, 0, None, encoded)

    tree_forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tree_forward()
    graph.replay()
    for row, path in enumerate(paths):
        src = slots[context + torch.tensor(path, device="cuda")]
        dst = slots[context : context + len(path)]
        serial_k, serial_v = k.clone(), v.clone()
        serial_k[dst // 64, dst % 64] = k[src // 64, src % 64]
        serial_v[dst // 64, dst % 64] = v[src // 64, src % 64]
        serial_out = torch.empty_like(q[row : row + 1])
        row_attention(
            q[row : row + 1],
            serial_k,
            serial_v,
            length - 16 + len(path),
            table,
            serial_out,
            128**-0.5,
            window,
            0,
            None,
        )
        assert torch.equal(
            out[row : row + 1].view(torch.int16), serial_out.view(torch.int16)
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
def test_device_topology_and_verification_match_host_reference(device, input_dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    generator = torch.Generator().manual_seed(651)
    scores = torch.randn((15, 16, 16), generator=generator) * 3
    ids = torch.arange(15 * 16).view(15, 16) + 50
    original = torch.arange(16, dtype=input_dtype)
    reference = build_tree(ids.tolist(), scores.tolist(), 0)
    ids, scores, original = ids.to(device), scores.to(device), original.to(device)
    tree = build_device_tree(ids, scores, original[0], original)
    assert tree.tokens.tolist() == list(reference.tokens)
    assert tree.parents.tolist() == list(reference.parents)
    assert tree.depths.tolist() == list(reference.depths)
    target = torch.full((16,), 1000, device=device)
    for row in range(1, 16):
        target[tree.parents[row]] = tree.tokens[row]
    path, emitted = greedy_path(reference, target.tolist())
    rows, tokens, count = greedy_device_path(tree, target)
    assert count.tolist() == [len(emitted)]
    assert rows[: len(path)].tolist() == path
    assert tokens[: len(path)].tolist() == emitted

    stale = build_device_tree(ids, scores, original[0] + 1, original)
    assert torch.equal(stale.tokens, original)
    assert torch.equal(stale.parents, original - 1)


def test_sampled_tree_eligibility_and_trust_table_parsing():
    assert tree_allowed(1, 0.7, True, sampled=True)
    assert tree_allowed(1, 1.0, True, sampled=True)
    assert tree_allowed(1, 0.0, True, sampled=True)
    assert not tree_allowed(2, 0.7, True, sampled=True)
    assert not tree_allowed(1, 0.7, False, sampled=True)
    assert not tree_allowed(1, 0.7, True, sampled=False)

    base = SimpleNamespace(
        temperature=0.7,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        min_tokens=0,
        logit_bias=None,
        allowed_token_ids=None,
        bad_words=None,
        logprobs=None,
        prompt_logprobs=None,
        thinking_token_budget=None,
        structured_outputs=None,
        watermarking=None,
    )
    assert not plain_greedy(base)
    assert sampled_tree_supported(base)
    with_budget = SimpleNamespace(**vars(base) | {"thinking_token_budget": 0})
    assert sampled_tree_supported(with_budget)
    with_bad_words = SimpleNamespace(**vars(base) | {"bad_words": ["nope"]})
    assert not sampled_tree_supported(with_bad_words)
    with_logprobs = SimpleNamespace(**vars(base) | {"logprobs": 1})
    assert not sampled_tree_supported(with_logprobs)

    assert parse_trust_table("") == DEFAULT_TRUST_TABLE
    assert parse_trust_table("citri") == DEFAULT_TRUST_TABLE
    assert parse_trust_table("1.0") == DEFAULT_TRUST_TABLE
    assert parse_trust_table("off") is None
    assert parse_trust_table("0.0") is None
    interp_half = parse_trust_table("0.5")
    assert interp_half is not None and len(interp_half) == 2
    assert interp_half[0][0] == pytest.approx(0.475**0.5)
    assert interp_half[0][1] == pytest.approx(1.0 + 0.5 * (0.695 - 1.0))
    assert interp_half[1][0] == pytest.approx(0.343**0.5)
    assert interp_half[1][1] == pytest.approx(1.0 + 0.5 * (0.642 - 1.0))
    assert parse_trust_table("0.475,0.695;0.343,0.642") == DEFAULT_TRUST_TABLE
    assert parse_trust_table("[[0.4, 0.7], [0.3, 0.6]]") == ((0.4, 0.7), (0.3, 0.6))
    with pytest.raises(ValueError):
        parse_trust_table("-0.5")
    with pytest.raises(ValueError):
        parse_trust_table("-0.5,0.7")


def test_trust_calibration_matches_citri_and_device_tree_matches_host():
    # Verify exact odds power scaling & citri/Neon-3 anchor lookup values.
    for depth, (scale, power) in enumerate(DEFAULT_TRUST_TABLE):
        p = 0.85
        odds = scale * (p / (1.0 - p)) ** power
        expected = odds / (1.0 + odds)
        got = trusted_probability(p, depth, DEFAULT_TRUST_TABLE)
        assert abs(got - expected) < 1e-12
    assert trusted_probability(0.43, 1, DEFAULT_TRUST_TABLE) == pytest.approx(
        0.2225, abs=1e-4
    )
    assert trusted_probability(0.91, 1, DEFAULT_TRUST_TABLE) == pytest.approx(
        0.6024, abs=1e-4
    )
    assert trusted_probability(0.99, 1, DEFAULT_TRUST_TABLE) == pytest.approx(
        0.8676, abs=1e-4
    )

    generator = torch.Generator().manual_seed(909)
    scores = torch.randn((15, 16, 16), generator=generator) * 2.5
    ids = torch.arange(15 * 16).view(15, 16) + 100
    original = torch.arange(16, dtype=torch.int64)
    host = build_tree(
        ids.tolist(),
        scores.tolist(),
        0,
        temperature=0.7,
        trust_table=DEFAULT_TRUST_TABLE,
    )
    dev = build_device_tree(
        ids,
        scores,
        original[0],
        original,
        temperature=0.7,
        trust_table=DEFAULT_TRUST_TABLE,
    )
    assert dev.tokens.tolist() == list(host.tokens)
    assert dev.parents.tolist() == list(host.parents)
    assert dev.depths.tolist() == list(host.depths)
    assert dev.ancestors.tolist() == list(host.ancestors)

    # Greedy (T == 0.0) MUST ignore TRUST calibration (zero over-branching).
    torch.testing.assert_close(
        calibrate_tree_log_probs(
            scores, temperature=0.0, trust_table=DEFAULT_TRUST_TABLE
        ),
        scores.float().log_softmax(-1),
    )

    # Uncalibrated identity matches log_softmax exactly.
    torch.testing.assert_close(
        calibrate_tree_log_probs(scores, temperature=1.0, trust_table=None),
        scores.float().log_softmax(-1),
    )


def test_sampled_tree_commit_and_tree_aware_penalties():
    tree = DraftTree(
        (1, 2, 3, 4, 5), (-1, 0, 1, 0, 3), (0, 1, 2, 1, 2), (1, 3, 7, 9, 25)
    )
    device_tree = DeviceDraftTree(
        *(
            torch.tensor(t, dtype=torch.int64)
            for t in (tree.tokens, tree.parents, tree.depths, tree.ancestors)
        )
    )
    # Sampled draws pick branch 0 -> 3 -> 4, emitting bonus token 8.
    winners = torch.tensor([4, 9, 9, 5, 8], dtype=torch.int64)
    path_host, emitted_host = follow_path(tree, winners.tolist())
    rows_dev, emitted_dev, count_dev = follow_device_path(device_tree, winners)
    assert path_host == [0, 3, 4]
    assert emitted_host == [4, 5, 8]
    assert count_dev.item() == 3
    assert rows_dev[:3].tolist() == [0, 3, 4]
    assert emitted_dev[:3].tolist() == [4, 5, 8]

    pages = torch.arange(64).reshape(4, 4, 4)
    saved = pages.clone()
    slots = torch.tensor([7, 0, 1, 2, 3])
    hidden = torch.arange(20).reshape(5, 4)
    logits = torch.zeros((5, 10))
    verify = TreeRound(device_tree, [(pages, slots)], sampled=True)
    emitted, count = verify.commit(logits, hidden, None, winners=winners)
    assert count.tolist() == [3]
    assert emitted.tolist() == [[4, 5, 8, -1, -1]]
    assert torch.equal(pages[0, 0], saved[0, 2])
    assert torch.equal(pages[0, 1], saved[0, 3])

    # Tree-aware penalties: row 3 has ancestor {3} (not sibling 2!);
    # row 2 has ancestors {2, 3}; row 4 has ancestors {4, 5}.
    raw_logits = torch.full((5, 10), 2.0, dtype=torch.float32)
    out_counts = torch.zeros((1, 10), dtype=torch.int32)
    out_counts[0, 1] = 1  # committed anchor token 1
    prompt_mask = torch.zeros((1, 1), dtype=torch.int32)
    pen_logits = raw_logits.clone()
    apply_tree_penalties(
        pen_logits,
        torch.zeros(5, dtype=torch.int64),
        device_tree.tokens,
        device_tree.ancestors,
        torch.tensor([1.0]),
        torch.tensor([0.5]),
        torch.tensor([1.0]),
        prompt_mask,
        out_counts,
    )
    ref_logits = filter_tree_logits_pytorch(
        raw_logits,
        temperature=0.0,
        repetition_penalty=1.0,
        presence_penalty=1.0,
        frequency_penalty=0.5,
        output_token_counts=out_counts[0],
        tree=tree,
    ).float()
    torch.testing.assert_close(pen_logits, ref_logits)
    # Row 3 (token 4, parent 0) must NOT penalize sibling token 2.
    assert pen_logits[3, 2].item() == pytest.approx(2.0)
    assert pen_logits[3, 4].item() == pytest.approx(0.5)
    # Row 4 (token 5, parent 3) penalizes tokens 4 and 5, NOT 2 or 3.
    assert pen_logits[4, 2].item() == pytest.approx(2.0)
    assert pen_logits[4, 4].item() == pytest.approx(0.5)
    assert pen_logits[4, 5].item() == pytest.approx(0.5)


def test_tree_buffers_rdna_flydsl_accept_uses_sampled_winners(monkeypatch):
    import sys
    import types

    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_kernels import TreeBuffers

    captured: list[torch.Tensor] = []

    def fake_accept(parents, tokens, winners, accepted, emitted, count):
        captured.append(winners)

    fake_mod = types.ModuleType(
        "vllm.v1.worker.gpu.spec_decode.dflash2.tree_rdna_flydsl"
    )
    fake_mod.is_rdna_tree_flydsl_enabled = lambda _dev: True
    fake_mod.rdna_tree_accept = fake_accept
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX", "1")
    monkeypatch.setitem(sys.modules, fake_mod.__name__, fake_mod)

    buffers = TreeBuffers(torch.device("cpu"))
    sampled = torch.arange(16, dtype=torch.int32)
    buffers.accept(winners=sampled)
    assert len(captured) == 1
    assert captured[0].dtype == torch.int64
    assert torch.equal(captured[0], sampled.to(torch.int64))
