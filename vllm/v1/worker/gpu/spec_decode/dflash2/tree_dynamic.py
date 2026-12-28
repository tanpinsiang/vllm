# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Confidence-weighted multi-request row budgeting and joint best-first tree
# allocation are adapted from ZINC's draft tree allocator
# (src/compute/draft_tree.zig: Tree, Size.choose, Size.learn):
#   MIT License — Copyright (c) 2025 ZINC Contributors
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
"""Dynamic confidence-weighted segmented batched draft trees (`1 <= B <= 8`).

Allocates a shared verification row budget (`total_rows` in `{16, 32, 48, 64}`,
at most 16 rows per request so every request fits the existing FlyDSL
shared-KV attention kernels) via joint best-first marginal probability
expansion across all active requests simultaneously:

- Every active request receives at least 1 row (its anchor/root token).
- Remaining rows are awarded greedily to whichever `(req, parent, choice)` has
  the highest marginal calibrated (and optionally RNG-coupled `f5`/`ze`)
  expected acceptance probability, so confident requests automatically get up
  to 16 rows while uncertain requests use fewer rows.
- Optional ZINC `DynamicBudgetChooser` (`Size.choose()`) picks the
  rate-optimal total bucket in `{16, 32, 48, 64}` maximizing
  `expected_accepted_tokens / cycle_ms`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from .tree import (
    DeviceDraftTree,
    TrustTable,
    calibrate_tree_log_probs_batched,
    follow_dynamic_device_path,
)
from .tree_kernels import (
    DEFAULT_RNG_MAX_DEPTH,
    DEFAULT_RNG_MODE,
    PackedTreeRows,
    apply_rng_gumbel_weights_batched,
)

logger = init_logger(__name__)

DYNAMIC_TREE_MAX_REQS = 8
DYNAMIC_TREE_MAX_ROWS_PER_REQ = 16
DYNAMIC_TREE_MAX_TOTAL_ROWS = 64
DYNAMIC_TREE_BUCKETS: tuple[int, ...] = (16, 32, 48, 64)
_DEFAULT_BUCKET_MS: tuple[float, ...] = (1.0, 1.15, 1.32, 1.50)
_COPY_TILE = 128
# Packed int32 metadata written by `_select_dynamic_joint_gpu_kernel`:
#   [0..7]   orig_counts (unsorted, matches `orig_req_ids`)
#   [8..15]  sorted_counts (matches `sort_batch_req_ids` order)
#   [16..23] perm (`sorted_req_ids[pos] = orig_req_ids[perm[pos]]`)
#   [24]     total_rows
#   [25]     round(expected_tokens * 1_000_000)
_DYNAMIC_META_LEN = 26


def dynamic_sort_key(count: int, req_idx: int, decode_query_len: int) -> int:
    """Exact bit-packed integer key matching `sort_batch_req_ids` (incl. ties)."""
    no_draft = 1 if count <= 1 else 0
    not_dq = 1 if count != decode_query_len else 0
    return (no_draft << 16) | (not_dq << 12) | (count << 4) | req_idx


def parse_dynamic_tree_budget(env_val: int = 0) -> int:
    """Return fixed target row budget (16/32/48/64) or 0 for ZINC auto-choose."""
    if env_val <= 0:
        return 0
    if env_val not in DYNAMIC_TREE_BUCKETS:
        raise ValueError(
            f"VLLM_GLIMMER_BATCHED_TREE_BUDGET must be 0 or one of "
            f"{DYNAMIC_TREE_BUCKETS}, got {env_val}"
        )
    return int(env_val)


@cache
def batched_dynamic_graph_paths(
    device: torch.device,
    max_rows: int = DYNAMIC_TREE_MAX_TOTAL_ROWS,
) -> torch.Tensor:
    """Static `[max_rows + 1, 17]` paths buffer captured by varlen decode graphs.

    Allocates an extra guard row at index `max_rows` (zero-initialized) so
    padded requests (`req_m == 0`, `req_row0 == max_rows`) in RDNA FlyDSL
    shared-KV kernels never perform an out-of-bounds read on `p_tree`.
    """
    paths = torch.zeros((max_rows + 1, 17), dtype=torch.int32, device=device)
    rows = torch.arange(min(16, max_rows), dtype=torch.int32, device=device)
    for base in range(0, max_rows, 16):
        end = min(base + 16, max_rows)
        n = end - base
        paths[base:end, 0] = rows[:n]
        paths[base:end, 1 : 1 + n] = rows[:n].expand(n, n)
    return paths


class DynamicBudgetChooser:
    """Rate-optimal total row bucket chooser (MIT ZINC `Size.choose` / `learn`).

    Given the monotonic marginal probability stream produced by joint
    best-first expansion across `num_reqs` requests, selects the bucket
    `C in (16, 32, 48, 64)` that maximizes `expected_tokens(C) / cycle_ms(C)`.
    """

    def __init__(
        self,
        buckets: Sequence[int] = DYNAMIC_TREE_BUCKETS,
        initial_ms: Sequence[float] = _DEFAULT_BUCKET_MS,
    ):
        assert len(buckets) == len(initial_ms) and len(buckets) > 0
        self.buckets: tuple[int, ...] = tuple(int(b) for b in buckets)
        self.ms: list[float] = [float(m) for m in initial_ms]

    def choose(
        self,
        num_reqs: int,
        marginal_probs: Sequence[float],
        chosen_reqs: Sequence[int],
        *,
        fixed_budget: int = 0,
    ) -> tuple[int, list[int], float]:
        """Choose total row budget and per-request counts from a joint expansion.

        Returns `(chosen_budget, row_counts[num_reqs], expected_tokens)`.
        """
        assert 1 <= num_reqs <= DYNAMIC_TREE_MAX_REQS
        max_avail = num_reqs + len(marginal_probs)
        if fixed_budget > 0:
            budget = min(fixed_budget, max_avail)
            counts = [1] * num_reqs
            exp_toks = float(num_reqs)
            take = max(0, budget - num_reqs)
            for idx in range(min(take, len(chosen_reqs))):
                p = float(marginal_probs[idx])
                req = int(chosen_reqs[idx])
                if req < 0 or p <= 0.0:
                    break
                counts[req] += 1
                exp_toks += p
            return sum(counts), counts, exp_toks

        best_rate = -1.0
        best_take = 0
        best_exp_toks = float(num_reqs)
        cur_tokens = float(num_reqs)
        used = num_reqs
        step = 0
        total_steps = len(marginal_probs)

        for bucket, ms in zip(self.buckets, self.ms):
            if num_reqs > bucket:
                continue
            while used < bucket and step < total_steps:
                p = float(marginal_probs[step])
                req = int(chosen_reqs[step])
                if req < 0 or p <= 0.0:
                    break
                cur_tokens += p
                used += 1
                step += 1
            rate = cur_tokens / max(ms, 1e-6)
            if rate > best_rate:
                best_rate = rate
                best_take = step
                best_exp_toks = cur_tokens

        counts = [1] * num_reqs
        for idx in range(best_take):
            req = int(chosen_reqs[idx])
            if 0 <= req < num_reqs:
                counts[req] += 1
        return sum(counts), counts, best_exp_toks

    def learn(self, used_rows: int, elapsed_ms: float) -> None:
        """EMA cycle-time update matching MIT ZINC `Size.learn`."""
        if elapsed_ms <= 0.0:
            return
        for idx, bucket in enumerate(self.buckets):
            if used_rows <= bucket:
                if elapsed_ms < 2.0 * self.ms[idx]:
                    self.ms[idx] += (elapsed_ms - self.ms[idx]) / 16.0
                return


_ReqTreeSlice = tuple[
    tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
]


@dataclass(frozen=True, slots=True)
class DynamicAllocationResult:
    """Output of joint confidence-weighted dynamic tree allocation."""

    tree: DeviceDraftTree
    row_counts_cpu: tuple[int, ...]
    row_offsets_cpu: tuple[int, ...]
    total_rows: int
    expected_tokens: float
    _req_trees_cpu: tuple[_ReqTreeSlice, ...] = ()


def _pack_dynamic_trees_to_device(
    req_trees_cpu: Sequence[_ReqTreeSlice],
    *,
    tokens_out: torch.Tensor,
    parents_out: torch.Tensor,
    depths_out: torch.Tensor,
    ancestors_out: torch.Tensor,
    row_counts_out: torch.Tensor,
    row_offsets_out: torch.Tensor,
    row_seg_starts_out: torch.Tensor,
    row_seg_lens_out: torch.Tensor,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Pack per-request prefix-closed trees contiguously into device buffers."""
    num_reqs = len(req_trees_cpu)
    counts: list[int] = []
    offsets = [0]
    flat_toks: list[int] = []
    flat_pars: list[int] = []
    flat_deps: list[int] = []
    flat_ancs: list[int] = []
    flat_seg_starts: list[int] = []
    flat_seg_lens: list[int] = []
    for toks, pars, deps, ancs in req_trees_cpu:
        r_b = len(toks)
        r0 = offsets[-1]
        counts.append(r_b)
        offsets.append(r0 + r_b)
        flat_toks.extend(toks)
        flat_pars.extend(pars)
        flat_deps.extend(deps)
        flat_ancs.extend(ancs)
        flat_seg_starts.extend([r0] * r_b)
        flat_seg_lens.extend([r_b] * r_b)

    total_rows = offsets[-1]
    # Use synchronous H2D copies from temporary pageable CPU tensors (<= 64
    # elements) so GC cannot reclaim backing memory mid-DMA.
    tokens_out[:total_rows].copy_(
        torch.tensor(flat_toks, dtype=torch.int64), non_blocking=False
    )
    parents_out[:total_rows].copy_(
        torch.tensor(flat_pars, dtype=torch.int64), non_blocking=False
    )
    depths_out[:total_rows].copy_(
        torch.tensor(flat_deps, dtype=torch.int64), non_blocking=False
    )
    ancestors_out[:total_rows].copy_(
        torch.tensor(flat_ancs, dtype=torch.int64), non_blocking=False
    )
    row_counts_out[:num_reqs].copy_(
        torch.tensor(counts, dtype=torch.int32), non_blocking=False
    )
    row_offsets_out[: num_reqs + 1].copy_(
        torch.tensor(offsets, dtype=torch.int32), non_blocking=False
    )
    row_seg_starts_out[:total_rows].copy_(
        torch.tensor(flat_seg_starts, dtype=torch.int32), non_blocking=False
    )
    row_seg_lens_out[:total_rows].copy_(
        torch.tensor(flat_seg_lens, dtype=torch.int32), non_blocking=False
    )
    return tuple(counts), tuple(offsets), total_rows


def _select_dynamic_joint_cpu(
    candidates: torch.Tensor,
    weights: torch.Tensor,
    anchors: torch.Tensor,
    *,
    num_reqs: int,
    max_total_rows: int,
    max_rows_per_req: int,
    budget_chooser: DynamicBudgetChooser | None,
    fixed_budget: int,
    tokens_out: torch.Tensor,
    parents_out: torch.Tensor,
    depths_out: torch.Tensor,
    ancestors_out: torch.Tensor,
    row_counts_out: torch.Tensor,
    row_offsets_out: torch.Tensor,
    row_seg_starts_out: torch.Tensor,
    row_seg_lens_out: torch.Tensor,
) -> tuple[tuple[int, ...], tuple[int, ...], int, float, tuple[_ReqTreeSlice, ...]]:
    """Exact joint best-first marginal probability allocation across `B` requests."""
    max_steps = min(int(candidates.shape[1]), max_rows_per_req - 1)
    cap_per_req = min(max_rows_per_req, max_steps + 1)
    max_expand = min(max_total_rows, num_reqs * cap_per_req)

    # Per-request staging arrays [B, cap_per_req].
    req_tokens = [[0] * cap_per_req for _ in range(num_reqs)]
    req_parents = [[-1] * cap_per_req for _ in range(num_reqs)]
    req_depths = [[0] * cap_per_req for _ in range(num_reqs)]
    req_ancestors = [[1] * cap_per_req for _ in range(num_reqs)]
    counts = [1] * num_reqs

    # Joint frontier tensor of shape [B, cap_per_req, 16].
    w_cpu = weights[:num_reqs, :max_steps].detach().float().cpu()
    w_cpu = w_cpu.nan_to_num(nan=-torch.inf, neginf=-torch.inf)
    cand_cpu = candidates[:num_reqs, :max_steps].detach().to(torch.int64).cpu()
    anch_cpu = anchors[:num_reqs].detach().to(torch.int64).cpu()

    frontier = torch.full((num_reqs, cap_per_req, 16), -torch.inf, dtype=torch.float32)
    for req in range(num_reqs):
        req_tokens[req][0] = int(anch_cpu[req].item())
        if max_steps > 0 and cap_per_req > 1:
            frontier[req, 0, :] = w_cpu[req, 0, 0, :]

    marginal_probs: list[float] = []
    chosen_reqs: list[int] = []
    flat_frontier = frontier.view(-1)
    stride_req = cap_per_req * 16

    for _ in range(max(0, max_expand - num_reqs)):
        best_flat = int(flat_frontier.argmax().item())
        best_cost = float(flat_frontier[best_flat].item())
        if not math.isfinite(best_cost):
            break
        req = best_flat // stride_req
        rem = best_flat % stride_req
        parent = rem // 16
        choice = rem % 16
        flat_frontier[best_flat] = -torch.inf

        node = counts[req]
        if node >= cap_per_req:
            frontier[req].fill_(-torch.inf)
            continue
        depth = req_depths[req][parent] + 1
        tok = int(cand_cpu[req, depth - 1, choice].item())
        if tok < 0:
            continue

        req_tokens[req][node] = tok
        req_parents[req][node] = parent
        req_depths[req][node] = depth
        req_ancestors[req][node] = req_ancestors[req][parent] | (1 << node)
        counts[req] = node + 1
        marginal_probs.append(math.exp(best_cost))
        chosen_reqs.append(req)

        if counts[req] >= cap_per_req:
            frontier[req].fill_(-torch.inf)
        elif depth < max_steps:
            frontier[req, node, :] = best_cost + w_cpu[req, depth, choice, :]

    chooser = budget_chooser if budget_chooser is not None else DynamicBudgetChooser()
    total_rows, final_counts, exp_tokens = chooser.choose(
        num_reqs,
        marginal_probs,
        chosen_reqs,
        fixed_budget=fixed_budget,
    )

    # Pack prefix-closed per-request trees contiguously into flat [total_rows].
    req_trees_cpu: tuple[_ReqTreeSlice, ...] = tuple(
        (
            tuple(req_tokens[req][: final_counts[req]]),
            tuple(req_parents[req][: final_counts[req]]),
            tuple(req_depths[req][: final_counts[req]]),
            tuple(req_ancestors[req][: final_counts[req]]),
        )
        for req in range(num_reqs)
    )
    packed_counts, packed_offsets, packed_total = _pack_dynamic_trees_to_device(
        req_trees_cpu,
        tokens_out=tokens_out,
        parents_out=parents_out,
        depths_out=depths_out,
        ancestors_out=ancestors_out,
        row_counts_out=row_counts_out,
        row_offsets_out=row_offsets_out,
        row_seg_starts_out=row_seg_starts_out,
        row_seg_lens_out=row_seg_lens_out,
    )
    assert packed_total == total_rows
    return packed_counts, packed_offsets, packed_total, exp_tokens, req_trees_cpu


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "c_stride_b",
            "c_stride_d",
            "c_stride_k",
            "w_stride_b",
            "w_stride_d",
            "w_stride_p",
            "w_stride_k",
            "a_stride",
            "num_reqs",
            "max_steps",
            "cap_per_req",
            "max_expand",
            "fixed_budget",
            "decode_query_len",
        ]
    )
    def _select_dynamic_joint_gpu_kernel(
        candidates_ptr,
        weights_ptr,
        anchors_ptr,
        tokens_out,
        parents_out,
        depths_out,
        ancestors_out,
        row_counts_out,
        row_offsets_out,
        row_seg_starts_out,
        row_seg_lens_out,
        meta_out,
        c_stride_b,
        c_stride_d,
        c_stride_k,
        w_stride_b,
        w_stride_d,
        w_stride_p,
        w_stride_k,
        a_stride,
        num_reqs,
        max_steps,
        cap_per_req,
        max_expand,
        fixed_budget,
        decode_query_len,
        ms0,
        ms1,
        ms2,
        ms3,
        MAX_B: tl.constexpr,
        FRONTIER_SIZE: tl.constexpr,
    ):
        b_idx = tl.arange(0, MAX_B)
        node_idx = tl.arange(0, MAX_B * 16)
        req_of_node = node_idx // 16
        slot_of_node = node_idx % 16
        zero_n = tl.zeros([MAX_B * 16], tl.int32)
        m_idx = tl.arange(0, 64)
        f_idx = tl.arange(0, FRONTIER_SIZE)
        f_req = f_idx // 256
        f_rem = f_idx % 256
        f_parent = f_rem // 16
        f_choice = f_rem % 16
        neg_inf = float("-inf")
        pos_inf = float("inf")

        anch_mask = (req_of_node < num_reqs) & (slot_of_node == 0)
        anch_val = tl.load(
            anchors_ptr + req_of_node * a_stride, mask=anch_mask, other=0
        ).to(tl.int32)
        req_tokens = tl.where(anch_mask, anch_val, 0)
        req_parents = tl.full([MAX_B * 16], -1, tl.int32)
        req_depths = tl.zeros([MAX_B * 16], tl.int32)
        req_ancestors = tl.full([MAX_B * 16], 1, tl.int32)
        req_counts = tl.where(b_idx < num_reqs, 1, 0)

        w0_mask = (f_parent == 0) & (f_req < num_reqs)
        if (max_steps > 0) & (cap_per_req > 1):
            w0 = tl.load(
                weights_ptr + f_req * w_stride_b + f_choice * w_stride_k,
                mask=w0_mask,
                other=neg_inf,
            ).to(tl.float32)
            w0 = tl.where(w0 == w0, w0, neg_inf)
            frontier = tl.where(w0_mask, w0, neg_inf)
        else:
            frontier = tl.full([FRONTIER_SIZE], neg_inf, tl.float32)

        marg_probs = tl.zeros([64], tl.float32)
        chosen_reqs = tl.full([64], -1, tl.int32)
        num_reqs_i = tl.cast(num_reqs, tl.int32)
        max_expand_i = tl.cast(max_expand, tl.int32)
        fixed_budget_i = tl.cast(fixed_budget, tl.int32)
        n_added = tl.cast(0, tl.int32)
        active = tl.where(num_reqs_i > 0, tl.cast(1, tl.int32), tl.cast(0, tl.int32))
        n_iters = tl.maximum(max_expand_i - num_reqs_i, 0)

        for _ in range(n_iters):
            best_flat = tl.argmax(frontier, axis=0)
            best_cost = tl.max(frontier, axis=0)
            is_finite = (
                (best_cost == best_cost)
                & (best_cost > neg_inf)
                & (best_cost < pos_inf)
            )
            active = tl.where(is_finite, active, 0)
            do_step = active != 0

            req = best_flat // 256
            rem = best_flat % 256
            parent = rem // 16
            choice = rem % 16
            frontier = tl.where(do_step & (f_idx == best_flat), neg_inf, frontier)

            node = tl.sum(tl.where(b_idx == req, req_counts, 0), axis=0)
            can_add = do_step & (node < cap_per_req)

            parent_flat = req * 16 + parent
            parent_depth = tl.sum(
                tl.where(node_idx == parent_flat, req_depths, 0), axis=0
            )
            parent_anc = tl.sum(
                tl.where(node_idx == parent_flat, req_ancestors, 0), axis=0
            )
            depth = parent_depth + 1
            safe_d = tl.where(can_add, depth - 1, 0)
            tok = tl.load(
                candidates_ptr
                + req * c_stride_b
                + safe_d * c_stride_d
                + choice * c_stride_k,
                mask=can_add,
                other=-1,
            ).to(tl.int32)
            valid_add = can_add & (tok >= 0)

            target_flat = req * 16 + node
            is_target = valid_add & (node_idx == target_flat)
            req_tokens = tl.where(is_target, tok, req_tokens)
            req_parents = tl.where(is_target, parent, req_parents)
            req_depths = tl.where(is_target, depth, req_depths)
            req_ancestors = tl.where(
                is_target, parent_anc | (1 << node), req_ancestors
            )

            new_count = node + 1
            req_counts = tl.where(valid_add & (b_idx == req), new_count, req_counts)

            prob = tl.exp(tl.where(valid_add, best_cost, -100.0))
            is_m = valid_add & (m_idx == n_added)
            marg_probs = tl.where(is_m, prob, marg_probs)
            chosen_reqs = tl.where(is_m, req, chosen_reqs)
            n_added = tl.where(valid_add, n_added + 1, n_added)

            clear_req = (do_step & (node >= cap_per_req)) | (
                valid_add & (new_count >= cap_per_req)
            )
            frontier = tl.where(clear_req & (f_req == req), neg_inf, frontier)

            expand_child = valid_add & (new_count < cap_per_req) & (depth < max_steps)
            f_match = tl.where(
                expand_child, (f_req == req) & (f_parent == node), False
            )
            safe_exp_d = tl.where(expand_child, depth, 0)
            w_child = tl.load(
                weights_ptr
                + req * w_stride_b
                + safe_exp_d * w_stride_d
                + choice * w_stride_p
                + f_choice * w_stride_k,
                mask=f_match,
                other=neg_inf,
            ).to(tl.float32)
            w_child = tl.where(w_child == w_child, w_child, neg_inf)
            frontier = tl.where(f_match, best_cost + w_child, frontier)

        # Exact ZINC `DynamicBudgetChooser.choose()` in-kernel.
        valid_m = (m_idx < n_added) & (chosen_reqs >= 0) & (marg_probs > 0.0)
        prefix_valid = tl.cumsum((~valid_m).to(tl.int32), axis=0) == 0
        n_valid = tl.sum(prefix_valid.to(tl.int32), axis=0)
        num_reqs_f = tl.cast(num_reqs_i, tl.float32)

        fix_take = tl.minimum(tl.maximum(fixed_budget_i - num_reqs_i, 0), n_valid)
        fix_exp = num_reqs_f + tl.sum(
            tl.where(m_idx < fix_take, marg_probs, 0.0), axis=0
        )

        # Bucket 16 (ms0)
        t0 = tl.minimum(tl.maximum(16 - num_reqs_i, 0), n_valid)
        e0 = num_reqs_f + tl.sum(tl.where(m_idx < t0, marg_probs, 0.0), axis=0)
        r0 = tl.where(
            num_reqs_i <= 16, e0 / tl.maximum(tl.cast(ms0, tl.float32), 1e-6), -2.0
        )
        best_rate = tl.where(r0 > -1.0, r0, -1.0)
        auto_take = tl.where(r0 > -1.0, t0, 0)
        auto_exp = tl.where(r0 > -1.0, e0, num_reqs_f)

        # Bucket 32 (ms1)
        t1 = tl.minimum(tl.maximum(32 - num_reqs_i, 0), n_valid)
        e1 = num_reqs_f + tl.sum(tl.where(m_idx < t1, marg_probs, 0.0), axis=0)
        r1 = tl.where(
            num_reqs_i <= 32, e1 / tl.maximum(tl.cast(ms1, tl.float32), 1e-6), -2.0
        )
        u1 = r1 > best_rate
        best_rate = tl.where(u1, r1, best_rate)
        auto_take = tl.where(u1, t1, auto_take)
        auto_exp = tl.where(u1, e1, auto_exp)

        # Bucket 48 (ms2)
        t2 = tl.minimum(tl.maximum(48 - num_reqs_i, 0), n_valid)
        e2 = num_reqs_f + tl.sum(tl.where(m_idx < t2, marg_probs, 0.0), axis=0)
        r2 = tl.where(
            num_reqs_i <= 48, e2 / tl.maximum(tl.cast(ms2, tl.float32), 1e-6), -2.0
        )
        u2 = r2 > best_rate
        best_rate = tl.where(u2, r2, best_rate)
        auto_take = tl.where(u2, t2, auto_take)
        auto_exp = tl.where(u2, e2, auto_exp)

        # Bucket 64 (ms3)
        t3 = tl.minimum(tl.maximum(64 - num_reqs_i, 0), n_valid)
        e3 = num_reqs_f + tl.sum(tl.where(m_idx < t3, marg_probs, 0.0), axis=0)
        r3 = tl.where(
            num_reqs_i <= 64, e3 / tl.maximum(tl.cast(ms3, tl.float32), 1e-6), -2.0
        )
        u3 = r3 > best_rate
        auto_take = tl.where(u3, t3, auto_take)
        auto_exp = tl.where(u3, e3, auto_exp)

        best_take = tl.where(fixed_budget_i > 0, fix_take, auto_take)
        best_exp = tl.where(fixed_budget_i > 0, fix_exp, auto_exp)

        final_counts = tl.zeros([MAX_B], tl.int32)
        for r in tl.static_range(MAX_B):
            c_r = tl.where(
                r < num_reqs,
                1
                + tl.sum(
                    ((m_idx < best_take) & (chosen_reqs == r)).to(tl.int32), axis=0
                ),
                0,
            )
            final_counts = tl.where(b_idx == r, c_r, final_counts)

        # Write unsorted orig_counts into meta_out[0..7].
        tl.store(meta_out + b_idx, final_counts)
        if MAX_B < 8:
            z4 = tl.zeros([MAX_B], tl.int32)
            tl.store(meta_out + 4 + b_idx, z4)
            tl.store(meta_out + 12 + b_idx, z4)
            tl.store(meta_out + 20 + b_idx, z4)

        # Sort requests directly into `sort_batch_req_ids` order and pack
        # contiguous device arrays (zero `reorder()` H2D copy!).
        no_draft = (final_counts <= 1).to(tl.int32)
        not_dq = (final_counts != decode_query_len).to(tl.int32)
        sort_keys = tl.where(
            b_idx < num_reqs,
            (no_draft << 16) | (not_dq << 12) | (final_counts << 4) | b_idx,
            0x7FFFFFFF,
        )
        cur_off = tl.cast(0, tl.int32)
        for pos in tl.static_range(MAX_B):
            best_r = tl.argmin(sort_keys, axis=0)
            sort_keys = tl.where(b_idx == best_r, 0x7FFFFFFF, sort_keys)
            active_pos = pos < num_reqs_i
            c_pos = tl.where(
                active_pos,
                tl.sum(tl.where(b_idx == best_r, final_counts, 0), axis=0),
                0,
            )
            if pos < num_reqs_i:
                tl.store(row_counts_out + pos, c_pos)
                tl.store(row_offsets_out + pos, cur_off)
                tl.store(meta_out + 8 + pos, c_pos)
                tl.store(meta_out + 16 + pos, best_r)
                store_mask = (req_of_node == best_r) & (slot_of_node < c_pos)
                dst_idx = cur_off + slot_of_node
                tl.store(tokens_out + dst_idx, req_tokens.to(tl.int64), mask=store_mask)
                tl.store(
                    parents_out + dst_idx, req_parents.to(tl.int64), mask=store_mask
                )
                tl.store(depths_out + dst_idx, req_depths.to(tl.int64), mask=store_mask)
                tl.store(
                    ancestors_out + dst_idx, req_ancestors.to(tl.int64), mask=store_mask
                )
                tl.store(
                    row_seg_starts_out + dst_idx, zero_n + cur_off, mask=store_mask
                )
                tl.store(row_seg_lens_out + dst_idx, zero_n + c_pos, mask=store_mask)
                cur_off += c_pos
            else:
                tl.store(meta_out + 8 + pos, 0)
                tl.store(meta_out + 16 + pos, 0)

        tl.store(row_offsets_out + num_reqs_i, cur_off)
        tl.store(meta_out + 24, cur_off)
        tl.store(meta_out + 25, tl.cast(best_exp * 1000000.0 + 0.5, tl.int32))

    @triton.jit
    def _stage_or_restore_dynamic_kernel(
        tokens,
        depth,
        bits,
        row_offsets,
        row_counts,
        positions,
        ids,
        paths,
        saved_positions,
        saved_ids,
        RESTORE: tl.constexpr,
        STAGE_IDS: tl.constexpr,
    ):
        req = tl.program_id(0).to(tl.int64)
        base_row = tl.load(row_offsets + req).to(tl.int64)
        r_b = tl.load(row_counts + req).to(tl.int32)
        row = tl.arange(0, 16)
        rmask = row < r_b
        col = tl.arange(0, 16)
        cmask = col < r_b
        if RESTORE:
            tl.store(
                positions + base_row + row,
                tl.load(saved_positions + base_row + row, mask=rmask, other=0),
                mask=rmask,
            )
            if STAGE_IDS:
                tl.store(
                    ids + base_row + row,
                    tl.load(saved_ids + base_row + row, mask=rmask, other=0),
                    mask=rmask,
                )
            tl.store(paths + (base_row + row) * 17, row, mask=rmask)
            tl.store(
                paths + (base_row + row[:, None]) * 17 + 1 + col[None, :],
                tl.where(cmask[None, :], col[None, :], r_b),
                mask=rmask[:, None],
            )
        else:
            pos = tl.load(positions + base_row + row, mask=rmask, other=0)
            base = tl.load(positions + base_row)
            depth_v = tl.load(depth + base_row + row, mask=rmask, other=0)
            tl.store(saved_positions + base_row + row, pos, mask=rmask)
            tl.store(positions + base_row + row, base + depth_v, mask=rmask)
            if STAGE_IDS:
                tl.store(
                    saved_ids + base_row + row,
                    tl.load(ids + base_row + row, mask=rmask, other=0),
                    mask=rmask,
                )
                tl.store(
                    ids + base_row + row,
                    tl.load(tokens + base_row + row, mask=rmask, other=0),
                    mask=rmask,
                )
            bits_v = tl.load(bits + base_row + row, mask=rmask, other=1)
            visible = ((bits_v[:, None] & (1 << col[None, :])) != 0) & cmask[None, :]
            rank = tl.cumsum(visible.to(tl.int32), axis=1)
            tl.store(paths + (base_row + row) * 17, depth_v, mask=rmask)
            tl.store(
                paths + (base_row + row[:, None]) * 17 + rank,
                col[None, :],
                mask=rmask[:, None] & visible,
            )

    @triton.jit
    def _stage_varlen_linear_paths_kernel(query_start_loc, paths):
        req = tl.program_id(0).to(tl.int64)
        r0 = tl.load(query_start_loc + req).to(tl.int64)
        r1 = tl.load(query_start_loc + req + 1).to(tl.int64)
        r_b = (r1 - r0).to(tl.int32)
        if r_b <= 0 or r_b > 16 or r0 < 0 or r1 > 64:
            return
        row = tl.arange(0, 16)
        rmask = row < r_b
        col = tl.arange(0, 16)
        cmask = col < r_b
        tl.store(paths + (r0 + row) * 17, row, mask=rmask)
        tl.store(
            paths + (r0 + row[:, None]) * 17 + 1 + col[None, :],
            tl.where(cmask[None, :], col[None, :], r_b),
            mask=rmask[:, None],
        )

    @triton.jit
    def _accept_dynamic_kernel(
        parents,
        tokens,
        row_offsets,
        row_counts,
        winners,
        accepted,
        emitted,
        emitted_stride,
        count,
    ):
        req = tl.program_id(0).to(tl.int64)
        base_row = tl.load(row_offsets + req).to(tl.int64)
        r_b = tl.load(row_counts + req).to(tl.int32)
        row = tl.arange(0, 16)
        rmask = row < r_b
        parent_v = tl.load(parents + base_row + row, mask=rmask, other=-2)
        tokens_v = tl.load(tokens + base_row + row, mask=rmask, other=-1)
        at = 0
        n = 0
        for i in range(16):
            if i < r_b:
                if at < r_b:
                    token = tl.load(winners + base_row + at)
                    tl.store(accepted + base_row + i, at)
                    tl.store(emitted + req * emitted_stride + i, token)
                    at = tl.min(
                        tl.where(
                            rmask & (parent_v == at) & (tokens_v == token), row, r_b
                        ),
                        0,
                    )
                    n += 1
                else:
                    tl.store(accepted + base_row + i, i)
                    tl.store(emitted + req * emitted_stride + i, -1)
            else:
                tl.store(emitted + req * emitted_stride + i, -1)
        tl.store(count + req, n)

    @triton.jit
    def _compact_dynamic_kernel(
        table,
        row_offsets,
        accepted,
        count,
        TILE: tl.constexpr,
    ):
        info = table + tl.program_id(0) * 8
        req = tl.program_id(1).to(tl.int64)
        values = tl.load(info).to(tl.pointer_type(tl.uint16))
        slots = tl.load(info + 1).to(tl.pointer_type(tl.int64))
        page_stride = tl.load(info + 2)
        row_stride = tl.load(info + 3)
        head_stride = tl.load(info + 4)
        width = tl.load(info + 5)
        columns = tl.load(info + 6)
        page_size = tl.load(info + 7)
        col = tl.program_id(2) * TILE + tl.arange(0, TILE)
        if tl.program_id(2) * TILE < columns:
            offset = col // width * head_stride + col % width
            base_row = tl.load(row_offsets + req).to(tl.int64)
            n = tl.load(count + req)
            for dst in range(1, n):
                src = tl.load(accepted + base_row + dst)
                if src != dst:
                    if page_size > 0:
                        dst_slot = tl.load(slots + base_row + dst)
                        src_slot = tl.load(slots + base_row + src)
                        if dst_slot >= 0 and src_slot >= 0:
                            src_base = src_slot // page_size * page_stride
                            src_base += src_slot % page_size * row_stride
                            dst_base = dst_slot // page_size * page_stride
                            dst_base += dst_slot % page_size * row_stride
                            data = tl.load(
                                values + src_base + offset, col < columns, 0
                            )
                            tl.store(values + dst_base + offset, data, col < columns)
                    else:
                        data = tl.load(
                            values + (base_row + src) * row_stride + offset,
                            col < columns,
                            0,
                        )
                        tl.store(
                            values + (base_row + dst) * row_stride + offset,
                            data,
                            col < columns,
                        )


def stage_varlen_linear_paths(
    query_start_loc: torch.Tensor,
    paths: torch.Tensor,
    num_reqs: int,
) -> None:
    """Fill `paths` with exact linear causal chains matching `query_start_loc`.

    Called on non-tree replays of a varlen decode FULL graph so attention reads
    exact causal ancestry for arbitrary per-request query lengths.
    """
    if num_reqs <= 0:
        return
    if paths.is_cuda and HAS_TRITON:
        _stage_varlen_linear_paths_kernel[(num_reqs,)](query_start_loc, paths)
        return
    qsl = query_start_loc[: num_reqs + 1].tolist()
    max_rows = int(paths.shape[0]) - 1
    for req in range(num_reqs):
        r0, r1 = int(qsl[req]), int(qsl[req + 1])
        r_b = r1 - r0
        if r_b <= 0 or r_b > 16 or r0 < 0 or r1 > max_rows:
            continue
        local = torch.arange(r_b, dtype=torch.int32, device=paths.device)
        paths[r0:r1, 0] = local
        paths[r0:r1, 1 : 1 + r_b] = local.expand(r_b, r_b)
        if r_b < 16:
            paths[r0:r1, 1 + r_b :] = r_b


class PendingDynamicAllocation:
    """Async handle for GPU-selected dynamic batched trees.

    Defers synchronizing the tiny 104-byte pinned D2H metadata copy until
    `DraftTokensHandler.get_draft_tokens()` (after `AsyncOutput` / CPU
    postprocessing has overlapped with `DFlash2`) or `_dynamic_tree_candidate`.
    """

    __slots__ = (
        "_buffers",
        "_orig_req_ids",
        "_meta_cpu",
        "_copy_event",
        "_resolved_widths",
        "_resolved_alloc",
    )

    def __init__(
        self,
        buffers: DynamicBatchedTreeBuffers,
        orig_req_ids: tuple[str, ...],
        meta_cpu: torch.Tensor,
        copy_event: torch.Event | None,
    ) -> None:
        self._buffers = buffers
        self._orig_req_ids = orig_req_ids
        self._meta_cpu = meta_cpu
        self._copy_event = copy_event
        self._resolved_widths: list[int] | None = None
        self._resolved_alloc: (
            tuple[tuple[str, ...], DynamicAllocationResult] | None
        ) = None

    def _sync(self) -> None:
        if self._copy_event is not None:
            self._copy_event.synchronize()
            self._copy_event = None

    def wait_widths(self) -> list[int]:
        if self._resolved_widths is not None:
            return self._resolved_widths
        self._sync()
        num_reqs = len(self._orig_req_ids)
        meta = self._meta_cpu.tolist()
        self._resolved_widths = [max(0, int(meta[i]) - 1) for i in range(num_reqs)]
        return self._resolved_widths

    def resolve(self) -> tuple[tuple[str, ...], DynamicAllocationResult]:
        if self._resolved_alloc is not None:
            return self._resolved_alloc
        self._sync()
        num_reqs = len(self._orig_req_ids)
        meta = self._meta_cpu.tolist()
        sorted_counts = tuple(int(meta[8 + i]) for i in range(num_reqs))
        perm = tuple(int(meta[16 + i]) for i in range(num_reqs))
        total_rows = int(meta[24])
        exp_tokens = float(meta[25]) / 1_000_000.0
        offsets: list[int] = [0]
        for c in sorted_counts:
            offsets.append(offsets[-1] + c)
        offsets_t = tuple(offsets)
        sorted_req_ids = tuple(self._orig_req_ids[p] for p in perm)
        max_r = max(sorted_counts) if sorted_counts else 1
        buf = self._buffers
        tree = DeviceDraftTree(
            tokens=buf._tokens[:total_rows],
            parents=buf._parents[:total_rows],
            depths=buf._depths[:total_rows],
            ancestors=buf._ancestors[:total_rows],
            num_reqs=num_reqs,
            rows_per_req=max_r,
            row_offsets=buf._row_offsets[: num_reqs + 1],
            row_counts=buf._row_counts[:num_reqs],
            row_seg_starts=buf._row_seg_starts[:total_rows],
            row_seg_lens=buf._row_seg_lens[:total_rows],
        )
        buf.tree = tree
        alloc = DynamicAllocationResult(
            tree=tree,
            row_counts_cpu=sorted_counts,
            row_offsets_cpu=offsets_t,
            total_rows=total_rows,
            expected_tokens=exp_tokens,
            _req_trees_cpu=(),
        )
        self._resolved_alloc = (sorted_req_ids, alloc)
        return self._resolved_alloc


class DynamicBatchedTreeBuffers:
    """Device-side buffers for confidence-weighted dynamic batched trees."""

    def __init__(
        self,
        device: torch.device,
        *,
        max_reqs: int = DYNAMIC_TREE_MAX_REQS,
        max_total_rows: int = DYNAMIC_TREE_MAX_TOTAL_ROWS,
        fixed_budget: int = 0,
    ):
        self.device = device
        self.max_reqs = min(max(1, int(max_reqs)), DYNAMIC_TREE_MAX_REQS)
        self.max_total_rows = min(
            max(16, int(max_total_rows)), DYNAMIC_TREE_MAX_TOTAL_ROWS
        )
        self.fixed_budget = parse_dynamic_tree_budget(fixed_budget)
        self.budget_chooser = DynamicBudgetChooser()

        self._tokens = torch.empty(
            self.max_total_rows, dtype=torch.int64, device=device
        )
        self._parents = torch.empty(
            self.max_total_rows, dtype=torch.int64, device=device
        )
        self._depths = torch.empty(
            self.max_total_rows, dtype=torch.int64, device=device
        )
        self._ancestors = torch.empty(
            self.max_total_rows, dtype=torch.int64, device=device
        )
        self._row_counts = torch.empty(self.max_reqs, dtype=torch.int32, device=device)
        self._row_offsets = torch.empty(
            self.max_reqs + 1, dtype=torch.int32, device=device
        )
        self._row_seg_starts = torch.empty(
            self.max_total_rows, dtype=torch.int32, device=device
        )
        self._row_seg_lens = torch.empty(
            self.max_total_rows, dtype=torch.int32, device=device
        )
        self.accepted = torch.empty(
            self.max_total_rows, dtype=torch.int32, device=device
        )
        self._emitted = torch.empty(
            (self.max_reqs, DYNAMIC_TREE_MAX_ROWS_PER_REQ),
            dtype=torch.int64,
            device=device,
        )
        self._count = torch.empty(self.max_reqs, dtype=torch.int32, device=device)
        self.saved_positions = torch.empty(
            self.max_total_rows, dtype=torch.int64, device=device
        )
        self.saved_ids = torch.empty(
            self.max_total_rows, dtype=torch.int32, device=device
        )
        # 4-slot pinned host/device ring for zero-sync async H2D temperatures
        # and async 104-byte D2H tree allocation metadata.
        self._ring_slots = 4
        self._ring_idx = 0
        self._gpu_meta = torch.zeros(
            (self._ring_slots, _DYNAMIC_META_LEN), dtype=torch.int32, device=device
        )
        self._temps_gpu = torch.zeros(
            (self._ring_slots, self.max_reqs), dtype=torch.float32, device=device
        )
        pin = device.type == "cuda"
        self._cpu_meta_ring = [
            torch.zeros(_DYNAMIC_META_LEN, dtype=torch.int32, pin_memory=pin)
            for _ in range(self._ring_slots)
        ]
        self._temps_cpu_ring = [
            torch.zeros(self.max_reqs, dtype=torch.float32, pin_memory=pin)
            for _ in range(self._ring_slots)
        ]
        self._ring_events: list[torch.Event | None] = [None] * self._ring_slots
        self._compactors: dict[tuple[int, ...], PackedTreeRows] = {}
        self.tree: DeviceDraftTree | None = None

    def _prepare_weights(
        self,
        ids: torch.Tensor,
        scores: torch.Tensor,
        anchors: torch.Tensor,
        *,
        num_reqs: int,
        max_rows_per_req: int,
        temperatures: Sequence[float] | torch.Tensor | None,
        trust_table: TrustTable | None,
        seeds: torch.Tensor | None,
        idx_mapping: torch.Tensor | None,
        base_pos: torch.Tensor | None,
        use_fp64: bool,
        rng_scale: float,
        rng_max_depth: int,
        rng_mode: str,
        ze_beta: float,
        ring_slot: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        if not (1 <= num_reqs <= self.max_reqs):
            raise ValueError(
                f"Dynamic tree num_reqs={num_reqs} outside 1..{self.max_reqs}"
            )
        cap_r = min(max_rows_per_req, DYNAMIC_TREE_MAX_ROWS_PER_REQ)
        max_steps = min(int(ids.shape[1]), cap_r - 1)
        ids_s = ids[:num_reqs, :max_steps]
        scores_s = scores[:num_reqs, :max_steps]
        anchors_s = anchors[:num_reqs]

        rng_param = ze_beta if rng_mode == "ze" else rng_scale
        if temperatures is None:
            weights = scores_s.float().log_softmax(-1)
            temps_t = None
            use_rng = False
        else:
            if isinstance(temperatures, torch.Tensor):
                temps_t = temperatures.to(
                    device=scores_s.device, dtype=torch.float32
                ).reshape(num_reqs)
            elif ring_slot is not None:
                t_cpu = self._temps_cpu_ring[ring_slot][:num_reqs]
                for idx, val in enumerate(temperatures):
                    t_cpu[idx] = float(val)
                temps_t = self._temps_gpu[ring_slot][:num_reqs]
                temps_t.copy_(t_cpu, non_blocking=self.device.type == "cuda")
            else:
                temps_t = torch.tensor(
                    list(temperatures), dtype=torch.float32, device=scores_s.device
                ).reshape(num_reqs)
            use_rng = (
                rng_param > 0.0
                and rng_max_depth > 0
                and seeds is not None
                and idx_mapping is not None
                and base_pos is not None
            )
            eff_trust = None if (use_rng and rng_mode == "ze") else trust_table
            weights = calibrate_tree_log_probs_batched(scores_s, temps_t, eff_trust)

        if use_rng and temps_t is not None:
            weights = apply_rng_gumbel_weights_batched(
                weights,
                ids_s,
                seeds,
                idx_mapping,
                base_pos,
                temps_t,
                rng_scale=rng_scale,
                rng_max_depth=rng_max_depth,
                rng_mode=rng_mode,
                ze_beta=ze_beta,
                use_fp64=use_fp64,
            )
        return ids_s, weights, anchors_s, cap_r, max_steps

    def allocate_async(
        self,
        ids: torch.Tensor,
        scores: torch.Tensor,
        anchors: torch.Tensor,
        *,
        orig_req_ids: tuple[str, ...],
        decode_query_len: int,
        copy_stream: torch.Stream | None = None,
        num_reqs: int | None = None,
        max_rows_per_req: int = DYNAMIC_TREE_MAX_ROWS_PER_REQ,
        temperatures: Sequence[float] | torch.Tensor | None = None,
        trust_table: TrustTable | None = None,
        seeds: torch.Tensor | None = None,
        idx_mapping: torch.Tensor | None = None,
        base_pos: torch.Tensor | None = None,
        use_fp64: bool = False,
        rng_scale: float = 0.0,
        rng_max_depth: int = DEFAULT_RNG_MAX_DEPTH,
        rng_mode: str = DEFAULT_RNG_MODE,
        ze_beta: float = 0.0,
        fixed_budget: int | None = None,
    ) -> PendingDynamicAllocation:
        """Select, budget, sort, and pack dynamic trees entirely on GPU.

        Performs zero host synchronization in `sample_tokens()`: launches the
        single-WG `_select_dynamic_joint_gpu_kernel` on the current stream and
        enqueues a 104-byte async D2H copy onto `copy_stream`.
        """
        nr = len(orig_req_ids) if num_reqs is None else int(num_reqs)
        slot = self._ring_idx % self._ring_slots
        self._ring_idx += 1
        prev_ev = self._ring_events[slot]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()

        ids_s, weights, anchors_s, cap_r, max_steps = self._prepare_weights(
            ids,
            scores,
            anchors,
            num_reqs=nr,
            max_rows_per_req=max_rows_per_req,
            temperatures=temperatures,
            trust_table=trust_table,
            seeds=seeds,
            idx_mapping=idx_mapping,
            base_pos=base_pos,
            use_fp64=use_fp64,
            rng_scale=rng_scale,
            rng_max_depth=rng_max_depth,
            rng_mode=rng_mode,
            ze_beta=ze_beta,
            ring_slot=slot,
        )
        eff_budget = self.fixed_budget if fixed_budget is None else fixed_budget
        cap_per_req = min(cap_r, max_steps + 1)
        max_expand = min(self.max_total_rows, nr * cap_per_req)
        ms = self.budget_chooser.ms
        max_b = 4 if nr <= 4 else 8
        gpu_meta = self._gpu_meta[slot]
        cpu_meta = self._cpu_meta_ring[slot]

        _select_dynamic_joint_gpu_kernel[(1,)](
            ids_s,
            weights,
            anchors_s,
            self._tokens,
            self._parents,
            self._depths,
            self._ancestors,
            self._row_counts,
            self._row_offsets,
            self._row_seg_starts,
            self._row_seg_lens,
            gpu_meta,
            ids_s.stride(0),
            ids_s.stride(1),
            ids_s.stride(2),
            weights.stride(0),
            weights.stride(1),
            weights.stride(2),
            weights.stride(3),
            anchors_s.stride(0),
            nr,
            max_steps,
            cap_per_req,
            max_expand,
            int(eff_budget),
            int(decode_query_len),
            float(ms[0]),
            float(ms[1]),
            float(ms[2]),
            float(ms[3]),
            MAX_B=max_b,
            FRONTIER_SIZE=max_b * 256,
            # Single-WG kernel: num_warps=1 eliminates all cross-wave s_barrier
            # and LDS reduction overhead (0 barriers, 0B spills, 0B LDS on
            # gfx950/gfx1201/gfx1100/gfx1151 for both MAX_B=4 and MAX_B=8).
            num_warps=1,
        )

        from vllm.v1.worker.gpu.async_utils import stream as stream_ctx

        copy_event = torch.Event(blocking=True)
        current_stream = torch.accelerator.current_stream(self.device)
        if copy_stream is not None:
            copy_stream.wait_stream(current_stream)
            with stream_ctx(copy_stream, current_stream):
                cpu_meta.copy_(gpu_meta, non_blocking=True)
                copy_event.record()
        else:
            cpu_meta.copy_(gpu_meta, non_blocking=True)
            copy_event.record()
        self._ring_events[slot] = copy_event
        return PendingDynamicAllocation(self, orig_req_ids, cpu_meta, copy_event)

    def allocate(
        self,
        ids: torch.Tensor,
        scores: torch.Tensor,
        anchors: torch.Tensor,
        *,
        num_reqs: int,
        max_rows_per_req: int = DYNAMIC_TREE_MAX_ROWS_PER_REQ,
        temperatures: Sequence[float] | torch.Tensor | None = None,
        trust_table: TrustTable | None = None,
        seeds: torch.Tensor | None = None,
        idx_mapping: torch.Tensor | None = None,
        base_pos: torch.Tensor | None = None,
        use_fp64: bool = False,
        rng_scale: float = 0.0,
        rng_max_depth: int = DEFAULT_RNG_MAX_DEPTH,
        rng_mode: str = DEFAULT_RNG_MODE,
        ze_beta: float = 0.0,
        fixed_budget: int | None = None,
    ) -> DynamicAllocationResult:
        ids_s, weights, anchors_s, cap_r, _ = self._prepare_weights(
            ids,
            scores,
            anchors,
            num_reqs=num_reqs,
            max_rows_per_req=max_rows_per_req,
            temperatures=temperatures,
            trust_table=trust_table,
            seeds=seeds,
            idx_mapping=idx_mapping,
            base_pos=base_pos,
            use_fp64=use_fp64,
            rng_scale=rng_scale,
            rng_max_depth=rng_max_depth,
            rng_mode=rng_mode,
            ze_beta=ze_beta,
        )

        eff_budget = self.fixed_budget if fixed_budget is None else fixed_budget
        (
            counts_cpu,
            offsets_cpu,
            total_rows,
            exp_toks,
            req_trees_cpu,
        ) = _select_dynamic_joint_cpu(
            ids_s,
            weights,
            anchors_s,
            num_reqs=num_reqs,
            max_total_rows=self.max_total_rows,
            max_rows_per_req=cap_r,
            budget_chooser=self.budget_chooser,
            fixed_budget=eff_budget,
            tokens_out=self._tokens,
            parents_out=self._parents,
            depths_out=self._depths,
            ancestors_out=self._ancestors,
            row_counts_out=self._row_counts,
            row_offsets_out=self._row_offsets,
            row_seg_starts_out=self._row_seg_starts,
            row_seg_lens_out=self._row_seg_lens,
        )
        max_r = max(counts_cpu)
        tree = DeviceDraftTree(
            tokens=self._tokens[:total_rows],
            parents=self._parents[:total_rows],
            depths=self._depths[:total_rows],
            ancestors=self._ancestors[:total_rows],
            num_reqs=num_reqs,
            rows_per_req=max_r,
            row_offsets=self._row_offsets[: num_reqs + 1],
            row_counts=self._row_counts[:num_reqs],
            row_seg_starts=self._row_seg_starts[:total_rows],
            row_seg_lens=self._row_seg_lens[:total_rows],
        )
        self.tree = tree
        return DynamicAllocationResult(
            tree=tree,
            row_counts_cpu=counts_cpu,
            row_offsets_cpu=offsets_cpu,
            total_rows=total_rows,
            expected_tokens=exp_toks,
            _req_trees_cpu=req_trees_cpu,
        )

    def reorder(
        self,
        alloc: DynamicAllocationResult,
        perm: Sequence[int],
    ) -> DynamicAllocationResult:
        """Repack an allocation into a new request order (e.g. `sort_batch_req_ids`)."""
        num_reqs = len(alloc.row_counts_cpu)
        perm_list = [int(i) for i in perm]
        if len(perm_list) != num_reqs or sorted(perm_list) != list(range(num_reqs)):
            raise ValueError(
                f"Expected permutation of 0..{num_reqs - 1}, got {perm_list}"
            )
        if perm_list == list(range(num_reqs)):
            return alloc
        if len(alloc._req_trees_cpu) == num_reqs:
            src_trees = alloc._req_trees_cpu
        else:
            toks_cpu = alloc.tree.tokens.detach().cpu().tolist()
            pars_cpu = alloc.tree.parents.detach().cpu().tolist()
            deps_cpu = alloc.tree.depths.detach().cpu().tolist()
            ancs_cpu = alloc.tree.ancestors.detach().cpu().tolist()
            src_trees = tuple(
                (
                    tuple(
                        toks_cpu[
                            alloc.row_offsets_cpu[i] : alloc.row_offsets_cpu[i + 1]
                        ]
                    ),
                    tuple(
                        pars_cpu[
                            alloc.row_offsets_cpu[i] : alloc.row_offsets_cpu[i + 1]
                        ]
                    ),
                    tuple(
                        deps_cpu[
                            alloc.row_offsets_cpu[i] : alloc.row_offsets_cpu[i + 1]
                        ]
                    ),
                    tuple(
                        ancs_cpu[
                            alloc.row_offsets_cpu[i] : alloc.row_offsets_cpu[i + 1]
                        ]
                    ),
                )
                for i in range(num_reqs)
            )
        reordered_trees: tuple[_ReqTreeSlice, ...] = tuple(
            src_trees[src_idx] for src_idx in perm_list
        )
        counts_cpu, offsets_cpu, total_rows = _pack_dynamic_trees_to_device(
            reordered_trees,
            tokens_out=self._tokens,
            parents_out=self._parents,
            depths_out=self._depths,
            ancestors_out=self._ancestors,
            row_counts_out=self._row_counts,
            row_offsets_out=self._row_offsets,
            row_seg_starts_out=self._row_seg_starts,
            row_seg_lens_out=self._row_seg_lens,
        )
        max_r = max(counts_cpu)
        tree = DeviceDraftTree(
            tokens=self._tokens[:total_rows],
            parents=self._parents[:total_rows],
            depths=self._depths[:total_rows],
            ancestors=self._ancestors[:total_rows],
            num_reqs=num_reqs,
            rows_per_req=max_r,
            row_offsets=self._row_offsets[: num_reqs + 1],
            row_counts=self._row_counts[:num_reqs],
            row_seg_starts=self._row_seg_starts[:total_rows],
            row_seg_lens=self._row_seg_lens[:total_rows],
        )
        self.tree = tree
        return DynamicAllocationResult(
            tree=tree,
            row_counts_cpu=counts_cpu,
            row_offsets_cpu=offsets_cpu,
            total_rows=total_rows,
            expected_tokens=alloc.expected_tokens,
            _req_trees_cpu=reordered_trees,
        )

    def load_req_trees(
        self,
        req_trees_cpu: Sequence[_ReqTreeSlice],
        expected_tokens: float = 0.0,
    ) -> DynamicAllocationResult:
        """Load rank-0 broadcast per-request dynamic trees into device buffers."""
        req_trees_t = tuple(req_trees_cpu)
        num_reqs = len(req_trees_t)
        if not (1 <= num_reqs <= self.max_reqs):
            raise ValueError(
                f"Dynamic tree num_reqs={num_reqs} outside 1..{self.max_reqs}"
            )
        counts_cpu, offsets_cpu, total_rows = _pack_dynamic_trees_to_device(
            req_trees_t,
            tokens_out=self._tokens,
            parents_out=self._parents,
            depths_out=self._depths,
            ancestors_out=self._ancestors,
            row_counts_out=self._row_counts,
            row_offsets_out=self._row_offsets,
            row_seg_starts_out=self._row_seg_starts,
            row_seg_lens_out=self._row_seg_lens,
        )
        max_r = max(counts_cpu)
        tree = DeviceDraftTree(
            tokens=self._tokens[:total_rows],
            parents=self._parents[:total_rows],
            depths=self._depths[:total_rows],
            ancestors=self._ancestors[:total_rows],
            num_reqs=num_reqs,
            rows_per_req=max_r,
            row_offsets=self._row_offsets[: num_reqs + 1],
            row_counts=self._row_counts[:num_reqs],
            row_seg_starts=self._row_seg_starts[:total_rows],
            row_seg_lens=self._row_seg_lens[:total_rows],
        )
        self.tree = tree
        return DynamicAllocationResult(
            tree=tree,
            row_counts_cpu=counts_cpu,
            row_offsets_cpu=offsets_cpu,
            total_rows=total_rows,
            expected_tokens=expected_tokens,
            _req_trees_cpu=req_trees_t,
        )

    def stage(
        self,
        positions: torch.Tensor,
        ids: torch.Tensor,
        paths: torch.Tensor,
        *,
        restore: bool = False,
        stage_ids: bool = True,
    ) -> None:
        assert self.tree is not None and self.tree.is_dynamic
        assert self.tree.row_offsets is not None and self.tree.row_counts is not None
        b = self.tree.num_reqs
        total = self.tree.tokens.numel()
        if positions.is_cuda and HAS_TRITON:
            _stage_or_restore_dynamic_kernel[(b,)](
                self._tokens,
                self._depths,
                self._ancestors,
                self.tree.row_offsets,
                self.tree.row_counts,
                positions,
                ids,
                paths,
                self.saved_positions,
                self.saved_ids,
                RESTORE=restore,
                STAGE_IDS=stage_ids,
                num_warps=4,
            )
            return
        if restore:
            positions[:total].copy_(self.saved_positions[:total])
            if stage_ids:
                ids[:total].copy_(self.saved_ids[:total])
            stage_varlen_linear_paths(self.tree.row_offsets, paths, b)
        else:
            self.saved_positions[:total].copy_(positions[:total])
            anchor_pos = positions.index_select(0, self.tree.row_offsets[:-1].long())
            positions[:total].copy_(self.tree.positions(anchor_pos, positions.device))
            if stage_ids:
                self.saved_ids[:total].copy_(ids[:total])
                ids[:total].copy_(self.tree.tokens.to(ids.dtype))
            paths[:total].copy_(self.tree.rowwise_paths())

    def accept(
        self,
        logits: torch.Tensor | None = None,
        *,
        winners: torch.Tensor | None = None,
        num_reqs: int | None = None,
        rows_per_req: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rows_per_req
        assert self.tree is not None and self.tree.is_dynamic
        assert self.tree.row_offsets is not None and self.tree.row_counts is not None
        b = self.tree.num_reqs if num_reqs is None else num_reqs
        total = self.tree.tokens.numel()
        max_r = self.tree.rows_per_req
        if winners is None:
            assert logits is not None
            winners = logits[:total].argmax(dim=-1)
        out_emitted = self._emitted[:b, :max_r]
        out_count = self._count[:b]
        if winners.is_cuda and HAS_TRITON:
            _accept_dynamic_kernel[(b,)](
                self._parents,
                self._tokens,
                self.tree.row_offsets,
                self.tree.row_counts,
                winners,
                self.accepted,
                self._emitted,
                self._emitted.stride(0),
                self._count,
                num_warps=1,
            )
            return out_emitted, out_count
        rows, tokens, count = follow_dynamic_device_path(self.tree, winners[:total])
        self.accepted[:total].copy_(rows)
        out_emitted.copy_(tokens)
        out_count.copy_(count)
        return out_emitted, out_count

    def compact(
        self,
        caches,
        hidden_states: torch.Tensor,
        auxiliary,
        *,
        num_reqs: int | None = None,
        rows_per_req: int | None = None,
    ) -> bool:
        del rows_per_req
        assert self.tree is not None and self.tree.is_dynamic
        assert self.tree.row_offsets is not None
        b = self.tree.num_reqs if num_reqs is None else num_reqs
        if not (hidden_states.is_cuda and HAS_TRITON):
            return False
        hidden = (hidden_states, *(auxiliary or ()))
        if any(
            t.ndim != 2 or t.stride(-1) != 1 or t.element_size() != 2 for t in hidden
        ) or any(
            p.ndim != 4 or p.stride(-1) != 1 or p.element_size() != 2 for p, _ in caches
        ):
            return False
        key = (
            b,
            hidden_states.data_ptr(),
            *(a.data_ptr() for a in (auxiliary or ())),
            *(s.data_ptr() for _, s in caches[:1]),
        )
        compactor = self._compactors.get(key)
        if compactor is None:
            if len(self._compactors) >= 16:
                self._compactors.clear()
            compactor = PackedTreeRows(caches, hidden)
            self._compactors[key] = compactor
        table, width = compactor.descriptors
        _compact_dynamic_kernel[(table.size(0), b, triton.cdiv(width, _COPY_TILE))](
            table,
            self.tree.row_offsets,
            self.accepted,
            self._count,
            TILE=_COPY_TILE,
            num_warps=4,
        )
        return True

    def warmup(self) -> None:
        """Precompile all dynamic batched tree Triton kernels before JIT checks."""
        if not (self.device.type == "cuda" and HAS_TRITON):
            return
        b = min(self.max_reqs, 4)
        positions = torch.arange(
            self.max_total_rows, device=self.device, dtype=torch.int64
        )
        chain = positions.int()
        paths = batched_dynamic_graph_paths(self.device, self.max_total_rows)
        max_warm_b = self.max_reqs
        anchors = torch.zeros(max_warm_b, device=self.device, dtype=torch.int64)
        scores = torch.zeros((max_warm_b, 15, 16, 16), device=self.device)
        ids = torch.zeros((max_warm_b, 15, 16), dtype=torch.int64, device=self.device)
        # Precompile GPU joint allocator for MAX_B=4 (and MAX_B=8 if enabled).
        warm_bs = (b,) if max_warm_b <= 4 else (b, max_warm_b)
        for wb in warm_bs:
            pending = self.allocate_async(
                ids[:wb],
                scores[:wb],
                anchors[:wb],
                orig_req_ids=tuple(f"warm-{i}" for i in range(wb)),
                decode_query_len=16,
                num_reqs=wb,
                fixed_budget=min(32, wb * 16),
            )
            pending.resolve()
        self.allocate(
            ids[:b],
            scores[:b],
            anchors[:b],
            num_reqs=b,
            fixed_budget=min(32, b * 16),
        )
        assert self.tree is not None and self.tree.row_offsets is not None
        for write_ids in (False, True):
            self.stage(positions, chain, paths, stage_ids=write_ids)
            self.stage(positions, chain, paths, restore=True, stage_ids=write_ids)
        stage_varlen_linear_paths(self.tree.row_offsets, paths, b)
        self.accept(
            torch.zeros((self.tree.tokens.numel(), 16), device=self.device),
            num_reqs=b,
        )
        hidden = torch.zeros(
            (self.max_total_rows, 128), dtype=torch.bfloat16, device=self.device
        )
        compactor = PackedTreeRows((), (hidden,))
        table, width = compactor.descriptors
        _compact_dynamic_kernel[(table.size(0), b, triton.cdiv(width, _COPY_TILE))](
            table,
            self.tree.row_offsets,
            self.accepted,
            self._count,
            TILE=_COPY_TILE,
            num_warps=4,
        )
