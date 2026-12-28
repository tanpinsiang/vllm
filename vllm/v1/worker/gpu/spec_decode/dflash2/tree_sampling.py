# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mathematically exact per-row target sampling for Glimmer draft trees.

Every tree row `u` receives the target logits conditioned on `u`'s exact
ancestor prefix. Applying the request's sampling filter (logit bias, tree-aware
penalties, tree-aware thinking budget, temperature, min_p, top_k, top_p) and
drawing one independent token `y_u ~ p_u` per row via Gumbel-max keyed by
`(seed, base_pos + depth_u)` guarantees:

1. Exact marginal and multi-step joint target distribution (zero bias) for ANY
   draft tree topology or drafter calibration.
2. Strictly distinct PRNG positions along every root-to-leaf path, producing
   independent noise draws and exact pathwise coupling with non-speculative
   autoregressive decoding under the same request seed.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext
from vllm.v1.worker.gpu.sample.topk_topp_sampler import (
    apply_top_k_top_p,
    apply_top_k_top_p_pytorch,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState

    from .tree import DeviceDraftTree, DraftTree


if HAS_TRITON:

    @triton.heuristics({"BLOCK_SIZE": lambda args: 8192})
    @triton.jit
    def _tree_penalties_kernel(
        logits_ptr,
        logits_stride,
        expanded_idx_mapping_ptr,
        tree_tokens_ptr,
        ancestors_ptr,
        repetition_penalty_ptr,
        frequency_penalty_ptr,
        presence_penalty_ptr,
        prompt_bin_mask_ptr,
        prompt_bin_mask_stride,
        output_bin_counts_ptr,
        output_bin_counts_stride,
        row_seg_starts_ptr,
        row_seg_lens_ptr,
        vocab_size,
        NUM_ROWS: tl.constexpr,
        HAS_SEGMENTS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        token_idx = tl.program_id(0).to(tl.int64)
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
        rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)
        freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)
        pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)

        use_rep_penalty = rep_penalty != 1.0
        use_freq_penalty = freq_penalty != 0.0
        use_pres_penalty = pres_penalty != 0.0
        use_penalty = (use_rep_penalty or use_freq_penalty) or use_pres_penalty
        if not use_penalty:
            return

        block_idx = tl.program_id(1)
        block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
        logits = logits.to(tl.float32)

        output_bin_counts = tl.load(
            output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + block,
            mask=mask,
            other=0,
        )

        # Row 0 of each request's segment is the anchor, already accounted for
        # in `output_bin_counts`. Count every uncommitted ancestor `v >= 1`
        # within this request's own segment.
        if HAS_SEGMENTS:
            req_base = tl.load(row_seg_starts_ptr + token_idx).to(tl.int64)
            seg_len = tl.load(row_seg_lens_ptr + token_idx).to(tl.int32)
        else:
            req_base = (token_idx // NUM_ROWS) * NUM_ROWS
            seg_len = NUM_ROWS
        anc = tl.load(ancestors_ptr + token_idx).to(tl.int64)
        block_i64 = block.to(tl.int64)
        for v in tl.static_range(1, NUM_ROWS):
            if (v < seg_len) and (((anc >> v) & 1) != 0):
                prev_token = tl.load(tree_tokens_ptr + req_base + v).to(tl.int64)
                output_bin_counts = output_bin_counts + (block_i64 == prev_token).to(
                    tl.int32
                )
        output_bin_mask = output_bin_counts > 0

        if use_rep_penalty:
            packed_block = block_idx * BLOCK_SIZE // 32 + tl.arange(
                0, BLOCK_SIZE // 32
            )
            packed_mask = tl.load(
                prompt_bin_mask_ptr
                + req_state_idx * prompt_bin_mask_stride
                + packed_block,
                mask=packed_block < tl.cdiv(vocab_size, 32),
                other=0,
            )
            prompt_bin_mask = (packed_mask[:, None] >> (tl.arange(0, 32)[None, :])) & 1
            prompt_bin_mask = prompt_bin_mask.to(tl.int1).reshape(BLOCK_SIZE)
            scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
            logits *= tl.where(logits > 0, 1.0 / scale, scale)

        logits -= freq_penalty * output_bin_counts
        logits -= pres_penalty * output_bin_mask
        tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)

    @triton.jit
    def _load_effective_tree_token(
        all_token_ids_ptr,
        all_token_ids_stride,
        tree_tokens_ptr,
        tree_paths_ptr,
        tree_paths_stride,
        row_seg_starts_ptr,
        token_idx,
        req_state_idx,
        total_len,
        pos,
        ROWS_PER_REQ: tl.constexpr,
        HAS_SEGMENTS: tl.constexpr,
    ):
        if pos < total_len:
            return tl.load(
                all_token_ids_ptr + req_state_idx * all_token_ids_stride + pos
            ).to(tl.int32)
        # tree_paths[u, 0] = depth, tree_paths[u, 1] = 0 (anchor, already in
        # all_token_ids), tree_paths[u, 2 + k] = k-th uncommitted ancestor row.
        ancestor_row = tl.load(
            tree_paths_ptr + token_idx * tree_paths_stride + 2 + (pos - total_len)
        ).to(tl.int64)
        if HAS_SEGMENTS:
            req_base = tl.load(row_seg_starts_ptr + token_idx).to(tl.int64)
        else:
            req_base = (token_idx // ROWS_PER_REQ) * ROWS_PER_REQ
        return tl.load(tree_tokens_ptr + req_base + ancestor_row).to(tl.int32)

    @triton.jit(do_not_specialize=["all_token_ids_stride"])
    def _tree_thinking_budget_kernel(
        logits_ptr,
        logits_stride,
        expanded_idx_mapping_ptr,
        thinking_token_budget_ptr,
        all_token_ids_ptr,
        all_token_ids_stride,
        total_len_ptr,
        tree_tokens_ptr,
        tree_paths_ptr,
        tree_paths_stride,
        row_seg_starts_ptr,
        cached_last_start_ptr,
        cached_last_end_ptr,
        reasoning_start_token_ids_ptr,
        natural_reasoning_end_token_ids_ptr,
        reasoning_end_token_ids_ptr,
        START_LEN: tl.constexpr,
        NATURAL_END_LEN: tl.constexpr,
        END_LEN: tl.constexpr,
        ROWS_PER_REQ: tl.constexpr,
        HAS_SEGMENTS: tl.constexpr,
    ):
        token_idx = tl.program_id(0).to(tl.int64)
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
        budget = tl.load(thinking_token_budget_ptr + req_state_idx)
        if budget < 0:
            return

        local_pos = tl.load(tree_paths_ptr + token_idx * tree_paths_stride)
        total_len = tl.load(total_len_ptr + req_state_idx)
        effective_len = total_len + local_pos

        last_start = tl.load(cached_last_start_ptr + req_state_idx)
        last_end = tl.load(cached_last_end_ptr + req_state_idx)

        start_lo = total_len - START_LEN + 1
        if start_lo < 0:
            start_lo = 0
        for i in tl.range(start_lo, effective_len - START_LEN + 1):
            start_match = True
            for j in tl.static_range(0, START_LEN):
                expected = tl.load(reasoning_start_token_ids_ptr + j)
                actual = _load_effective_tree_token(
                    all_token_ids_ptr,
                    all_token_ids_stride,
                    tree_tokens_ptr,
                    tree_paths_ptr,
                    tree_paths_stride,
                    row_seg_starts_ptr,
                    token_idx,
                    req_state_idx,
                    total_len,
                    i + j,
                    ROWS_PER_REQ=ROWS_PER_REQ,
                    HAS_SEGMENTS=HAS_SEGMENTS,
                )
                start_match = start_match & (actual == expected)
            if start_match:
                last_start = i

        end_lo = total_len - NATURAL_END_LEN + 1
        if end_lo < 0:
            end_lo = 0
        for i in tl.range(end_lo, effective_len - NATURAL_END_LEN + 1):
            end_match = True
            for j in tl.static_range(0, NATURAL_END_LEN):
                expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                actual = _load_effective_tree_token(
                    all_token_ids_ptr,
                    all_token_ids_stride,
                    tree_tokens_ptr,
                    tree_paths_ptr,
                    tree_paths_stride,
                    row_seg_starts_ptr,
                    token_idx,
                    req_state_idx,
                    total_len,
                    i + j,
                    ROWS_PER_REQ=ROWS_PER_REQ,
                    HAS_SEGMENTS=HAS_SEGMENTS,
                )
                end_match = end_match & (actual == expected)
            if end_match:
                last_end = i

        if last_start < 0 or last_start <= last_end:
            return

        reasoning_start = last_start + START_LEN
        num_reasoning_tokens = effective_len - reasoning_start
        if num_reasoning_tokens < budget:
            return

        end_prefix_len = 0
        max_prefix_len = END_LEN - 1
        if effective_len < max_prefix_len:
            max_prefix_len = effective_len

        for prefix_len in tl.static_range(1, END_LEN):
            if prefix_len <= max_prefix_len:
                prefix_match = True
                suffix_start = effective_len - prefix_len
                for j in tl.static_range(0, END_LEN):
                    if j < prefix_len:
                        expected = tl.load(reasoning_end_token_ids_ptr + j)
                        actual = _load_effective_tree_token(
                            all_token_ids_ptr,
                            all_token_ids_stride,
                            tree_tokens_ptr,
                            tree_paths_ptr,
                            tree_paths_stride,
                            row_seg_starts_ptr,
                            token_idx,
                            req_state_idx,
                            total_len,
                            suffix_start + j,
                            ROWS_PER_REQ=ROWS_PER_REQ,
                            HAS_SEGMENTS=HAS_SEGMENTS,
                        )
                        prefix_match = prefix_match & (actual == expected)
                if prefix_match:
                    end_prefix_len = prefix_len

        force_token_id = tl.load(reasoning_end_token_ids_ptr + end_prefix_len)
        tl.store(logits_ptr + token_idx * logits_stride + force_token_id, 1.0e9)


def apply_tree_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    tree_tokens: torch.Tensor,
    tree_ancestors: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    *,
    rows_per_req: int | None = None,
    row_seg_starts: torch.Tensor | None = None,
    row_seg_lens: torch.Tensor | None = None,
) -> None:
    """Apply repetition/frequency/presence penalties along each node's ancestry."""
    num_tokens, vocab_size = logits.shape
    has_segments = row_seg_starts is not None and row_seg_lens is not None
    if has_segments:
        r = 16
    elif rows_per_req is not None:
        r = int(rows_per_req)
    else:
        r = num_tokens
    if (
        logits.is_cuda
        and HAS_TRITON
        and (has_segments or (r in (8, 12, 16) and num_tokens % r == 0))
    ):
        grid = lambda meta: (num_tokens, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
        seg_starts = row_seg_starts if has_segments else tree_ancestors
        seg_lens = row_seg_lens if has_segments else tree_ancestors
        _tree_penalties_kernel[grid](
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            tree_tokens,
            tree_ancestors,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            prompt_bin_mask.stride(0),
            output_bin_counts,
            output_bin_counts.stride(0),
            seg_starts,
            seg_lens,
            vocab_size,
            NUM_ROWS=16 if has_segments else r,
            HAS_SEGMENTS=has_segments,
        )
        return

    # Pure PyTorch fallback for CPU / non-standard test trees.
    seg_starts_list = row_seg_starts.tolist() if has_segments else None
    seg_lens_list = row_seg_lens.tolist() if has_segments else None
    for row in range(num_tokens):
        req_idx = int(expanded_idx_mapping[row].item())
        rep = float(repetition_penalty[req_idx].item())
        freq = float(frequency_penalty[req_idx].item())
        pres = float(presence_penalty[req_idx].item())
        if rep == 1.0 and freq == 0.0 and pres == 0.0:
            continue
        counts = output_bin_counts[req_idx, :vocab_size].to(torch.int32).clone()
        if seg_starts_list is not None and seg_lens_list is not None:
            req_base = int(seg_starts_list[row])
            seg_len = int(seg_lens_list[row])
        else:
            req_base = (row // r) * r
            seg_len = r
        anc = int(tree_ancestors[row].item())
        for v in range(1, seg_len):
            if (anc >> v) & 1:
                tok = int(tree_tokens[req_base + v].item())
                if 0 <= tok < vocab_size:
                    counts[tok] += 1
        out_mask = counts > 0
        row_logits = logits[row].float()
        if rep != 1.0:
            bits = prompt_bin_mask[req_idx]
            word_idx = torch.arange(vocab_size, device=logits.device) // 32
            bit_idx = torch.arange(vocab_size, device=logits.device) % 32
            prompt_mask = ((bits[word_idx] >> bit_idx) & 1).bool()
            penalized = prompt_mask | out_mask
            row_logits = torch.where(
                penalized,
                torch.where(row_logits > 0, row_logits / rep, row_logits * rep),
                row_logits,
            )
        if freq != 0.0:
            row_logits = row_logits - freq * counts.float()
        if pres != 0.0:
            row_logits = row_logits - pres * out_mask.float()
        logits[row] = row_logits.to(logits.dtype)


def apply_tree_thinking_budget(
    logits: torch.Tensor,
    tree: DeviceDraftTree,
    thinking_budget_state: ThinkingBudgetState,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
) -> None:
    """Apply per-request thinking token budget along each node's ancestor path."""
    if not thinking_budget_state.enabled:
        return
    tree_paths = tree.rowwise_paths().contiguous()
    if logits.is_cuda and HAS_TRITON:
        from vllm.v1.worker.gpu.sample.thinking_budget import (
            _COLD_SCAN_BLOCK,
            _update_committed_marker_cache_kernel,
        )

        start_len = thinking_budget_state.reasoning_start_token_ids.shape[0]
        natural_end_len = thinking_budget_state.natural_reasoning_end_token_ids.shape[0]
        end_len = thinking_budget_state.reasoning_end_token_ids.shape[0]
        _update_committed_marker_cache_kernel[(idx_mapping.shape[0],)](
            idx_mapping,
            thinking_budget_state.thinking_token_budget.gpu,
            thinking_budget_state.req_states.all_token_ids.gpu,
            thinking_budget_state.req_states.all_token_ids.gpu.stride(0),
            thinking_budget_state.req_states.total_len.gpu,
            thinking_budget_state.cached_last_start,
            thinking_budget_state.cached_last_end,
            thinking_budget_state.cached_scan_pos,
            thinking_budget_state.reasoning_start_token_ids,
            thinking_budget_state.natural_reasoning_end_token_ids,
            START_LEN=start_len,
            NATURAL_END_LEN=natural_end_len,
            MAX_LEN=max(start_len, natural_end_len),
            BLOCK=_COLD_SCAN_BLOCK,
        )
        has_segments = tree.row_seg_starts is not None
        seg_starts = tree.row_seg_starts if has_segments else tree.ancestors
        _tree_thinking_budget_kernel[(logits.shape[0],)](
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            thinking_budget_state.thinking_token_budget.gpu,
            thinking_budget_state.req_states.all_token_ids.gpu,
            thinking_budget_state.req_states.all_token_ids.gpu.stride(0),
            thinking_budget_state.req_states.total_len.gpu,
            tree.tokens,
            tree_paths,
            tree_paths.stride(0),
            seg_starts,
            thinking_budget_state.cached_last_start,
            thinking_budget_state.cached_last_end,
            thinking_budget_state.reasoning_start_token_ids,
            thinking_budget_state.natural_reasoning_end_token_ids,
            thinking_budget_state.reasoning_end_token_ids,
            START_LEN=start_len,
            NATURAL_END_LEN=natural_end_len,
            END_LEN=end_len,
            ROWS_PER_REQ=16 if has_segments else tree.rows_per_req,
            HAS_SEGMENTS=has_segments,
        )
        return

    # Pure PyTorch CPU reference for tree thinking budget.
    start_ids = thinking_budget_state.reasoning_start_token_ids.tolist()
    nat_end_ids = thinking_budget_state.natural_reasoning_end_token_ids.tolist()
    end_ids = thinking_budget_state.reasoning_end_token_ids.tolist()
    start_len, nat_end_len, end_len = len(start_ids), len(nat_end_ids), len(end_ids)
    tokens_list = tree.tokens.tolist()
    paths_list = tree_paths.tolist()
    seg_starts_list = (
        tree.row_seg_starts.tolist() if tree.row_seg_starts is not None else None
    )
    r = tree.rows_per_req
    for row in range(logits.shape[0]):
        req_idx = int(expanded_idx_mapping[row].item())
        budget = int(thinking_budget_state.thinking_token_budget.gpu[req_idx].item())
        if budget < 0:
            continue
        total_len = int(thinking_budget_state.req_states.total_len.gpu[req_idx].item())
        committed = thinking_budget_state.req_states.all_token_ids.gpu[
            req_idx, :total_len
        ].tolist()
        depth = paths_list[row][0]
        req_base = (
            int(seg_starts_list[row])
            if seg_starts_list is not None
            else (row // r) * r
        )
        seq = committed + [
            tokens_list[req_base + paths_list[row][2 + k]] for k in range(depth)
        ]
        last_start = -1
        for i in range(len(seq) - start_len + 1):
            if seq[i : i + start_len] == start_ids:
                last_start = i
        last_end = -1
        for i in range(len(seq) - nat_end_len + 1):
            if seq[i : i + nat_end_len] == nat_end_ids:
                last_end = i
        if last_start < 0 or last_start <= last_end:
            continue
        if len(seq) - (last_start + start_len) < budget:
            continue
        end_prefix_len = 0
        for prefix_len in range(1, min(end_len, len(seq) + 1)):
            if seq[-prefix_len:] == end_ids[:prefix_len]:
                end_prefix_len = prefix_len
        logits[row, end_ids[end_prefix_len]] = 1.0e9


def _splitmix64_seed(seed: int, pos: int) -> int:
    """Derive a deterministic 63-bit torch.Generator seed from (seed, pos)."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    x = ((seed & mask64) ^ ((pos & mask64) * 0x9E3779B97F4A7C15)) & mask64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
    x = (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF
    return x


def _cpu_gumbel_sample_rows(
    processed_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Exact per-row Gumbel-max on CPU keyed by `(seed, pos)`."""
    num_rows = processed_logits.shape[0]
    winners = torch.empty(num_rows, dtype=torch.int64, device=processed_logits.device)
    for row in range(num_rows):
        req_idx = int(expanded_idx_mapping[row].item())
        temp = float(temperature[req_idx].item())
        row_logits = processed_logits[row].to(torch.float64)
        if temp == 0.0:
            winners[row] = int(row_logits.argmax().item())
            continue
        seed = int(seeds[req_idx].item())
        pos = int(positions[row].item())
        gen = torch.Generator(device=processed_logits.device)
        gen.manual_seed(_splitmix64_seed(seed, pos))
        u = torch.rand(
            row_logits.shape,
            generator=gen,
            device=processed_logits.device,
            dtype=torch.float64,
        )
        u = u.clamp(1e-15, 1.0 - 1e-15)
        gumbel = -torch.log(-torch.log1p(-u))
        winners[row] = int((row_logits + gumbel).argmax().item())
    return winners


def filter_tree_logits_pytorch(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    prompt_token_ids: list[int] | None = None,
    output_token_counts: torch.Tensor | None = None,
    tree: DraftTree | DeviceDraftTree | None = None,
) -> torch.Tensor:
    """Exact reference per-row target logits filter matching vLLM's Sampler order.

    Order: penalties (tree-ancestor aware) -> temperature -> min_p -> top_k -> top_p.
    Returns an FP64 (or FP32 if non-CPU) tensor of filtered log-unnormalized
    scores whose softmax is the exact target distribution `p_u` at every row `u`.
    """
    dtype = torch.float64 if not logits.is_cuda else torch.float32
    processed = logits.to(dtype=dtype).clone()
    num_rows, vocab_size = processed.shape

    use_pen = (
        repetition_penalty != 1.0
        or presence_penalty != 0.0
        or frequency_penalty != 0.0
    )
    if use_pen:
        base_counts = (
            torch.zeros(vocab_size, dtype=torch.int32, device=logits.device)
            if output_token_counts is None
            else output_token_counts.to(device=logits.device, dtype=torch.int32).clone()
        )
        prompt_mask = torch.zeros(vocab_size, dtype=torch.bool, device=logits.device)
        if prompt_token_ids:
            for tid in prompt_token_ids:
                if 0 <= tid < vocab_size:
                    prompt_mask[tid] = True
        for row in range(num_rows):
            counts = base_counts.clone()
            if tree is not None:
                anc = int(tree.ancestors[row])
                for v in range(1, len(tree.tokens)):
                    if (anc >> v) & 1:
                        tok = int(tree.tokens[v])
                        if 0 <= tok < vocab_size:
                            counts[tok] += 1
            out_mask = counts > 0
            rl = processed[row]
            if repetition_penalty != 1.0:
                penalized = prompt_mask | out_mask
                rl = torch.where(
                    penalized,
                    torch.where(
                        rl > 0,
                        rl / repetition_penalty,
                        rl * repetition_penalty,
                    ),
                    rl,
                )
            if frequency_penalty != 0.0:
                rl = rl - frequency_penalty * counts.to(dtype)
            if presence_penalty != 0.0:
                rl = rl - presence_penalty * out_mask.to(dtype)
            processed[row] = rl

    if temperature == 0.0:
        return processed

    if temperature != 1.0:
        processed = processed / float(temperature)

    if min_p > 0.0:
        row_max = processed.max(dim=-1, keepdim=True).values
        threshold = row_max + math.log(float(min_p))
        processed = processed.masked_fill(processed < threshold, -float("inf"))

    k_tensor = (
        torch.full((num_rows,), int(top_k), dtype=torch.int32, device=logits.device)
        if 0 < top_k < vocab_size
        else None
    )
    p_tensor = (
        torch.full((num_rows,), float(top_p), dtype=dtype, device=logits.device)
        if 0.0 < top_p < 1.0
        else None
    )
    if k_tensor is not None or p_tensor is not None:
        processed = apply_top_k_top_p_pytorch(processed, k_tensor, p_tensor)

    return processed


def sample_tree_tokens_pytorch(
    filtered_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw one independent token per tree row via exact Gumbel-max (or argmax)."""
    if temperature == 0.0:
        return filtered_logits.argmax(dim=-1).to(torch.int64)
    logits_f64 = filtered_logits.to(torch.float64)
    u = torch.rand(
        logits_f64.shape,
        generator=generator,
        device=logits_f64.device,
        dtype=torch.float64,
    )
    u = u.clamp(1e-15, 1.0 - 1e-15)
    gumbel = -torch.log(-torch.log1p(-u))
    return (logits_f64 + gumbel).argmax(dim=-1).to(torch.int64)


def sample_tree_winners(
    tree: DeviceDraftTree,
    logits: torch.Tensor,
    sampler: Sampler,
    input_batch: InputBatch,
) -> torch.Tensor:
    """Filter target tree logits and draw one independent target token per row.

    Uses vLLM's fused Triton sampling kernels on GPU (zero host-device syncs)
    and exact PyTorch equivalents on CPU.
    """
    idx_mapping = input_batch.idx_mapping
    idx_mapping_np = input_batch.idx_mapping_np
    expanded_idx_mapping = input_batch.expanded_idx_mapping
    if tree.is_dynamic:
        assert tree.row_offsets is not None
        anchor_pos = input_batch.positions.index_select(
            0, tree.row_offsets[:-1].long()
        )
    elif tree.num_reqs > 1:
        total = tree.num_reqs * tree.rows_per_req
        anchor_pos = input_batch.positions[: total : tree.rows_per_req]
    else:
        anchor_pos = input_batch.positions[0]
    tree_positions = tree.positions(anchor_pos, logits.device)
    seq_lens_upper_bound_np = input_batch.seq_lens_cpu_upper_bound.numpy()

    if np.any(sampler.needs_logits_processing[idx_mapping_np]):
        processed = torch.empty_like(
            logits, dtype=torch.float32, memory_format=torch.contiguous_format
        ).copy_(logits)

        ctx = LogitsContext(
            expanded_idx_mapping=expanded_idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_local_pos=tree.depths.to(torch.int32),
            input_ids=tree.tokens,
            pos=tree_positions,
            seq_lens_upper_bound_np=seq_lens_upper_bound_np,
        )

        # 1. Row-independent logit bias / allowed_token_ids / min_tokens.
        for processor in sampler.logits_processors:
            if isinstance(processor, LogitBiasState):
                processed = processor.apply(processed, ctx)

        # 2. Tree-ancestor-aware repetition / presence / frequency penalties.
        penalties = sampler.penalties_state
        if np.any(penalties.use_penalty[idx_mapping_np]):
            apply_tree_penalties(
                processed,
                expanded_idx_mapping,
                tree.tokens,
                tree.ancestors,
                penalties.repetition_penalty.gpu,
                penalties.frequency_penalty.gpu,
                penalties.presence_penalty.gpu,
                penalties.prompt_bin_mask,
                penalties.output_bin_counts,
                rows_per_req=tree.rows_per_req,
                row_seg_starts=tree.row_seg_starts,
                row_seg_lens=tree.row_seg_lens,
            )

        # 3. Tree-ancestor-aware thinking token budget.
        tb = sampler.thinking_budget_state
        if tb.enabled and np.any(tb.use_thinking_budget[idx_mapping_np]):
            apply_tree_thinking_budget(
                processed,
                tree,
                tb,
                idx_mapping,
                expanded_idx_mapping,
            )

        # 4. Temperature, min_p, top_k / top_p (purely row-independent).
        sampler.sampling_states.apply_temperature(
            processed, expanded_idx_mapping, idx_mapping_np
        )
        sampler.sampling_states.apply_min_p(
            processed, expanded_idx_mapping, idx_mapping_np
        )
        processed = sampler.sampling_states.apply_top_k_top_p(
            processed, expanded_idx_mapping, idx_mapping_np
        )
    else:
        processed = logits

    if processed.is_cuda and HAS_TRITON:
        return gumbel_sample(
            processed,
            expanded_idx_mapping,
            sampler.sampling_states.temperature.gpu,
            sampler.sampling_states.seeds.gpu,
            tree_positions,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=sampler.use_fp64_gumbel,
        )
    return _cpu_gumbel_sample_rows(
        processed,
        expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        tree_positions,
    )


@torch.inference_mode()
def warmup_sampled_tree(model_runner: GPUModelRunner) -> None:
    """Precompile sampled-tree kernels before vLLM enables its JIT monitor."""
    if not (
        model_runner._glimmer_tree_enabled
        and model_runner._glimmer_sampled_tree_enabled
        and model_runner.device.type == "cuda"
        and HAS_TRITON
    ):
        return

    from .tree import DeviceDraftTree, calibrate_tree_log_probs
    from .tree_runtime import gfx950_tree_graph

    device = model_runner.device
    vocab_size = model_runner.vocab_size

    # Pre-populate cached trust tensors on device and compile gfx950 weighted build.
    scores = torch.zeros((15, 16, 16), dtype=torch.float32, device=device)
    weights = calibrate_tree_log_probs(
        scores, 0.7, model_runner._sampled_tree_trust_table
    )
    if gfx950_tree_graph():
        from .tree_gfx950 import warmup_weighted

        warmup_weighted(device)

    if model_runner.sampler is None or vocab_size <= 1:
        return

    # Warm up 16-row tree penalties, thinking budget, top-k/top-p, and Gumbel.
    rows = torch.arange(16, dtype=torch.int64, device=device)
    dummy_tree = DeviceDraftTree(
        tokens=rows.clone(),
        parents=rows - 1,
        depths=rows.clone(),
        ancestors=(1 << (rows + 1)) - 1,
    )
    expanded_idx = torch.zeros(16, dtype=torch.int64, device=device)
    temp = torch.tensor([0.7], dtype=torch.float32, device=device)
    seeds = torch.tensor([12345], dtype=torch.int64, device=device)
    positions = rows.clone()

    rng_param = (
        model_runner._sampled_tree_ze_beta
        if model_runner._sampled_tree_rng_mode == "ze"
        else model_runner._sampled_tree_rng_scale
    )
    if (
        model_runner._sampled_tree_rng_couple
        and rng_param > 0.0
        and model_runner._sampled_tree_rng_max_depth > 0
    ):
        from .tree_kernels import apply_rng_gumbel_weights

        idx_mapping = torch.zeros(1, dtype=torch.int64, device=device)
        use_fp64_rng = model_runner.sampler.use_fp64_gumbel
        for ids_dtype in (torch.int32, torch.int64):
            dummy_ids = torch.zeros((15, 16), dtype=ids_dtype, device=device)
            apply_rng_gumbel_weights(
                weights.clone(),
                dummy_ids,
                seeds,
                idx_mapping,
                positions,
                rng_scale=model_runner._sampled_tree_rng_scale,
                rng_max_depth=model_runner._sampled_tree_rng_max_depth,
                rng_mode=model_runner._sampled_tree_rng_mode,
                ze_beta=model_runner._sampled_tree_ze_beta,
                use_fp64=use_fp64_rng,
                log_once=False,
            )

    logits_f32 = torch.zeros((16, vocab_size), dtype=torch.float32, device=device)
    rep = torch.tensor([1.1], dtype=torch.float32, device=device)
    freq = torch.tensor([0.1], dtype=torch.float32, device=device)
    pres = torch.tensor([0.1], dtype=torch.float32, device=device)
    prompt_mask = torch.zeros(
        (1, (vocab_size + 31) // 32), dtype=torch.int32, device=device
    )
    out_counts = torch.zeros((1, vocab_size), dtype=torch.int32, device=device)
    apply_tree_penalties(
        logits_f32,
        expanded_idx,
        dummy_tree.tokens,
        dummy_tree.ancestors,
        rep,
        freq,
        pres,
        prompt_mask,
        out_counts,
    )

    tb = model_runner.sampler.thinking_budget_state
    if tb.enabled:
        tree_paths = dummy_tree.rowwise_paths().contiguous()
        dummy_budget = torch.tensor([0], dtype=torch.int32, device=device)
        dummy_all_tokens = torch.zeros((1, 32), dtype=torch.int32, device=device)
        dummy_total_len = torch.tensor([16], dtype=torch.int32, device=device)
        dummy_last_start = torch.tensor([-1], dtype=torch.int32, device=device)
        dummy_last_end = torch.tensor([-1], dtype=torch.int32, device=device)
        _tree_thinking_budget_kernel[(16,)](
            logits_f32,
            logits_f32.stride(0),
            expanded_idx,
            dummy_budget,
            dummy_all_tokens,
            dummy_all_tokens.stride(0),
            dummy_total_len,
            dummy_tree.tokens,
            tree_paths,
            tree_paths.stride(0),
            dummy_tree.ancestors,
            dummy_last_start,
            dummy_last_end,
            tb.reasoning_start_token_ids,
            tb.natural_reasoning_end_token_ids,
            tb.reasoning_end_token_ids,
            START_LEN=tb.reasoning_start_token_ids.shape[0],
            NATURAL_END_LEN=tb.natural_reasoning_end_token_ids.shape[0],
            END_LEN=tb.reasoning_end_token_ids.shape[0],
            ROWS_PER_REQ=16,
            HAS_SEGMENTS=False,
        )

    if getattr(model_runner, "_glimmer_batched_tree_enabled", False):
        _warmup_batched_sampled_tree(model_runner, device, vocab_size)

    top_k = torch.full((16,), min(20, vocab_size), dtype=torch.int32, device=device)
    top_p = torch.full((16,), 0.95, dtype=torch.float32, device=device)
    apply_top_k_top_p(logits_f32, top_k, top_p)
    use_fp64 = model_runner.sampler.use_fp64_gumbel
    gumbel_sample(
        logits_f32,
        expanded_idx,
        temp,
        seeds,
        positions,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=use_fp64,
    )
    if model_runner.dtype != torch.float32:
        logits_model = torch.zeros(
            (16, vocab_size), dtype=model_runner.dtype, device=device
        )
        gumbel_sample(
            logits_model,
            expanded_idx,
            temp,
            seeds,
            positions,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=use_fp64,
        )

    from .tp2_local_lm_head import warmup_tp2_local_lm_head

    warmup_tp2_local_lm_head(model_runner)


def _warmup_batched_sampled_tree(
    model_runner: GPUModelRunner, device: torch.device, vocab_size: int
) -> None:
    """Precompile segmented batched tree sampling & RNG-coupled kernels."""
    from .tree import DeviceDraftTree
    from .tree_kernels import apply_rng_gumbel_weights_batched

    assert model_runner.sampler is not None
    max_b = min(getattr(model_runner, "_glimmer_batched_tree_max_reqs", 4), 4)
    rng_param = (
        model_runner._sampled_tree_ze_beta
        if model_runner._sampled_tree_rng_mode == "ze"
        else model_runner._sampled_tree_rng_scale
    )
    use_rng = (
        model_runner._sampled_tree_rng_couple
        and rng_param > 0.0
        and model_runner._sampled_tree_rng_max_depth > 0
    )
    use_fp64 = model_runner.sampler.use_fp64_gumbel
    seeds = torch.full((max_b,), 12345, dtype=torch.int64, device=device)
    idx_map = torch.arange(max_b, dtype=torch.int64, device=device)
    base_pos = torch.zeros(max_b, dtype=torch.int64, device=device)
    temps = torch.full((max_b,), 0.7, dtype=torch.float32, device=device)

    if use_rng:
        w = torch.zeros((max_b, 15, 16, 16), dtype=torch.float32, device=device)
        for ids_dtype in (torch.int32, torch.int64):
            d_ids = torch.zeros((max_b, 15, 16), dtype=ids_dtype, device=device)
            apply_rng_gumbel_weights_batched(
                w.clone(),
                d_ids,
                seeds,
                idx_map,
                base_pos,
                temps,
                rng_scale=model_runner._sampled_tree_rng_scale,
                rng_max_depth=model_runner._sampled_tree_rng_max_depth,
                rng_mode=model_runner._sampled_tree_rng_mode,
                ze_beta=model_runner._sampled_tree_ze_beta,
                use_fp64=use_fp64,
                log_once=False,
            )

    rep = torch.full((max_b,), 1.1, dtype=torch.float32, device=device)
    freq = torch.full((max_b,), 0.1, dtype=torch.float32, device=device)
    pres = torch.full((max_b,), 0.1, dtype=torch.float32, device=device)
    prompt_mask = torch.zeros(
        (max_b, (vocab_size + 31) // 32), dtype=torch.int32, device=device
    )
    out_counts = torch.zeros((max_b, vocab_size), dtype=torch.int32, device=device)
    tb = model_runner.sampler.thinking_budget_state
    for r in (8, 12):
        b = min(max_b, 64 // r)
        total = b * r
        local = torch.arange(r, dtype=torch.int64, device=device)
        dummy_tree = DeviceDraftTree(
            tokens=local.repeat(b),
            parents=(local - 1).repeat(b),
            depths=local.repeat(b),
            ancestors=((1 << (local + 1)) - 1).repeat(b),
            num_reqs=b,
            rows_per_req=r,
        )
        exp_idx = torch.arange(b, dtype=torch.int64, device=device).repeat_interleave(r)
        logits_r = torch.zeros((total, vocab_size), dtype=torch.float32, device=device)
        apply_tree_penalties(
            logits_r,
            exp_idx,
            dummy_tree.tokens,
            dummy_tree.ancestors,
            rep,
            freq,
            pres,
            prompt_mask,
            out_counts,
            rows_per_req=r,
        )
        if tb.enabled:
            tp = dummy_tree.rowwise_paths().contiguous()
            d_budget = torch.zeros(b, dtype=torch.int32, device=device)
            d_all = torch.zeros((b, 32), dtype=torch.int32, device=device)
            d_tlen = torch.full((b,), r, dtype=torch.int32, device=device)
            d_ls = torch.full((b,), -1, dtype=torch.int32, device=device)
            d_le = torch.full((b,), -1, dtype=torch.int32, device=device)
            _tree_thinking_budget_kernel[(total,)](
                logits_r,
                logits_r.stride(0),
                exp_idx,
                d_budget,
                d_all,
                d_all.stride(0),
                d_tlen,
                dummy_tree.tokens,
                tp,
                tp.stride(0),
                dummy_tree.ancestors,
                d_ls,
                d_le,
                tb.reasoning_start_token_ids,
                tb.natural_reasoning_end_token_ids,
                tb.reasoning_end_token_ids,
                START_LEN=tb.reasoning_start_token_ids.shape[0],
                NATURAL_END_LEN=tb.natural_reasoning_end_token_ids.shape[0],
                END_LEN=tb.reasoning_end_token_ids.shape[0],
                ROWS_PER_REQ=r,
                HAS_SEGMENTS=False,
            )

    if getattr(model_runner, "_glimmer_batched_tree_dynamic", False):
        total = 32
        seg_starts = torch.zeros(total, dtype=torch.int32, device=device)
        seg_lens = torch.full((total,), 16, dtype=torch.int32, device=device)
        seg_starts[16:] = 16
        exp_dyn = torch.arange(2, dtype=torch.int64, device=device).repeat_interleave(
            16
        )
        local = torch.arange(16, dtype=torch.int64, device=device)
        dyn_tree = DeviceDraftTree(
            tokens=local.repeat(2),
            parents=(local - 1).repeat(2),
            depths=local.repeat(2),
            ancestors=((1 << (local + 1)) - 1).repeat(2),
            num_reqs=2,
            rows_per_req=16,
            row_offsets=torch.tensor([0, 16, 32], dtype=torch.int32, device=device),
            row_counts=torch.tensor([16, 16], dtype=torch.int32, device=device),
            row_seg_starts=seg_starts,
            row_seg_lens=seg_lens,
        )
        logits_d = torch.zeros((total, vocab_size), dtype=torch.float32, device=device)
        apply_tree_penalties(
            logits_d,
            exp_dyn,
            dyn_tree.tokens,
            dyn_tree.ancestors,
            rep,
            freq,
            pres,
            prompt_mask,
            out_counts,
            row_seg_starts=seg_starts,
            row_seg_lens=seg_lens,
        )
        if tb.enabled:
            tp_d = dyn_tree.rowwise_paths().contiguous()
            d_budget = torch.zeros(2, dtype=torch.int32, device=device)
            d_all = torch.zeros((2, 32), dtype=torch.int32, device=device)
            d_tlen = torch.full((2,), 16, dtype=torch.int32, device=device)
            d_ls = torch.full((2,), -1, dtype=torch.int32, device=device)
            d_le = torch.full((2,), -1, dtype=torch.int32, device=device)
            _tree_thinking_budget_kernel[(total,)](
                logits_d,
                logits_d.stride(0),
                exp_dyn,
                d_budget,
                d_all,
                d_all.stride(0),
                d_tlen,
                dyn_tree.tokens,
                tp_d,
                tp_d.stride(0),
                seg_starts,
                d_ls,
                d_le,
                tb.reasoning_start_token_ids,
                tb.natural_reasoning_end_token_ids,
                tb.reasoning_end_token_ids,
                START_LEN=tb.reasoning_start_token_ids.shape[0],
                NATURAL_END_LEN=tb.natural_reasoning_end_token_ids.shape[0],
                END_LEN=tb.reasoning_end_token_ids.shape[0],
                ROWS_PER_REQ=16,
                HAS_SEGMENTS=True,
            )
