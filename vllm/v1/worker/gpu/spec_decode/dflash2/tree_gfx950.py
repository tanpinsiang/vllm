# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-only lattice bookkeeping for one 16-row Glimmer verification round."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _log_probs(scores, parent, depth, cols):
    logits = tl.load(scores + (depth * 16 + parent) * 16 + cols)
    logits = logits.to(tl.float32)
    logits = logits - tl.max(logits, 0)
    log_probs = logits - tl.log(tl.sum(tl.exp(logits), 0))
    return tl.where(log_probs == log_probs, log_probs, -float("inf"))


@triton.jit
def _build(
    Candidates,
    Scores,
    Anchor,
    Chain,
    Tokens,
    Parents,
    Depths,
    Bits,
    PRECOMPUTED_WEIGHTS: tl.constexpr = False,
):
    rows = tl.arange(0, 16)
    edge = tl.arange(0, 256)
    root = tl.load(Anchor)
    chain = tl.load(Chain + rows).to(tl.int64)
    valid = root == tl.load(Chain)
    tokens = chain
    parents = tl.full((16,), -1, tl.int32)
    depths = tl.full((16,), 0, tl.int32)
    bits = tl.full((16,), 1, tl.int32)
    if PRECOMPUTED_WEIGHTS:
        first = tl.load(Scores + rows).to(tl.float32)
        first = tl.where(first == first, first, -float("inf"))
    else:
        first = _log_probs(Scores, 0, 0, rows)
    frontier = tl.where(edge < 16, tl.gather(first, edge % 16, 0), -float("inf"))
    for node in range(1, 16):
        index = tl.argmax(frontier, 0, tie_break_left=True)
        cost = tl.max(frontier, 0)
        parent = index // 16
        choice = index % 16
        depth = tl.sum(tl.where(rows == parent, depths, 0), 0) + 1
        ancestry = tl.sum(tl.where(rows == parent, bits, 0), 0) | (1 << node)
        token = tl.load(Candidates + (depth - 1) * 16 + choice).to(tl.int64)
        valid = valid & (cost > -float("inf")) & (token >= 0)
        tokens = tl.where(rows == node, token, tokens)
        parents = tl.where(rows == node, parent, parents)
        depths = tl.where(rows == node, depth, depths)
        bits = tl.where(rows == node, ancestry, bits)
        next_depth = tl.minimum(depth, 14)
        if PRECOMPUTED_WEIGHTS:
            following = tl.load(
                Scores + (next_depth * 16 + choice) * 16 + rows
            ).to(tl.float32)
            following = tl.where(following == following, following, -float("inf"))
        else:
            following = _log_probs(Scores, choice, next_depth, rows)
        following = tl.gather(following, edge % 16, 0) + cost
        frontier = tl.where(edge == index, -float("inf"), frontier)
        frontier = tl.where(
            edge // 16 == node,
            tl.where(depth < 15, following, -float("inf")),
            frontier,
        )
    tl.store(Tokens + rows, tl.where(valid, tokens, chain))
    tl.store(Parents + rows, tl.where(valid, parents, rows - 1))
    tl.store(Depths + rows, tl.where(valid, depths, rows))
    tl.store(Bits + rows, tl.where(valid, bits, (1 << (rows + 1)) - 1))


@triton.jit
def _commit(Tokens, Parents, Argmax, Rows, Emitted, Count):
    rows = tl.arange(0, 16)
    parents = tl.load(Parents + rows)
    candidates = tl.load(Tokens + rows)
    result_rows = rows
    emitted = tl.full((16,), -1, tl.int64)
    at = tl.full((), 0, tl.int32)
    count = tl.full((), 0, tl.int32)
    for pos in range(16):
        live = at < 16
        token = tl.load(Argmax + at, live, -1)
        result_rows = tl.where((rows == pos) & live, at, result_rows)
        emitted = tl.where((rows == pos) & live, token, emitted)
        count += live.to(tl.int32)
        matches = (parents == at) & (candidates == token) & live
        at = tl.min(tl.where(matches, rows, 16), 0)
    tl.store(Rows + rows, result_rows)
    tl.store(Emitted + rows, emitted)
    tl.store(Count, count)


def build(candidates, scores, anchor, chain_tokens):
    candidates, scores = candidates.contiguous(), scores.contiguous()
    outputs = [
        torch.empty(16, dtype=torch.long, device=candidates.device) for _ in range(4)
    ]
    _build[(1,)](
        candidates,
        scores,
        anchor,
        chain_tokens,
        *outputs,
        PRECOMPUTED_WEIGHTS=False,
        num_warps=4,
    )
    return outputs


def build_weighted(candidates, weights, anchor, chain_tokens):
    """Build the 16-row tree directly from pre-calibrated log-probabilities."""
    candidates = candidates.contiguous()
    weights = weights.float().contiguous()
    outputs = [
        torch.empty(16, dtype=torch.long, device=candidates.device) for _ in range(4)
    ]
    _build[(1,)](
        candidates,
        weights,
        anchor,
        chain_tokens,
        *outputs,
        PRECOMPUTED_WEIGHTS=True,
        num_warps=4,
    )
    return outputs


def warmup_weighted(device: torch.device) -> None:
    """Precompile the precomputed-weight tree builder for gfx950."""
    weights = torch.zeros((15, 16, 16), dtype=torch.float32, device=device)
    for chain_dtype in (torch.int32, torch.int64):
        chain = torch.arange(16, dtype=chain_dtype, device=device)
        anchor = chain[0].long()
        for ids_dtype in (torch.int32, torch.int64):
            ids = torch.zeros((15, 16), dtype=ids_dtype, device=device)
            build_weighted(ids, weights, anchor, chain)


def commit(tree, argmax):
    rows = torch.empty_like(argmax)
    tokens = torch.empty_like(argmax)
    count = torch.empty(1, dtype=torch.int32, device=argmax.device)
    _commit[(1,)](tree.tokens, tree.parents, argmax, rows, tokens, count, num_warps=1)
    return rows, tokens, count


@triton.jit
def _compact(
    Data,
    Slots,
    Rows,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STRIDE_PAGE: tl.constexpr,
    STRIDE_ROW: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    STRIDE_COL: tl.constexpr,
    HEAD_WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
    picked = tl.load(Rows + rows)
    if BLOCK_SIZE:
        source = tl.load(Slots + picked)
        dest = tl.load(Slots + rows)
        src_offset = (source // BLOCK_SIZE) * STRIDE_PAGE
        src_offset += (source % BLOCK_SIZE) * STRIDE_ROW
        dst_offset = (dest // BLOCK_SIZE) * STRIDE_PAGE
        dst_offset += (dest % BLOCK_SIZE) * STRIDE_ROW
    else:
        src_offset = picked * STRIDE_ROW
        dst_offset = rows * STRIDE_ROW
    offsets = (cols // HEAD_WIDTH) * STRIDE_HEAD + (cols % HEAD_WIDTH) * STRIDE_COL
    vals = tl.load(
        Data + src_offset[:, None] + offsets[None, :], cols[None, :] < WIDTH, 0
    )
    # Every CTA owns all 16 rows for its columns. Retain them before any write.
    tl.debug_barrier()
    tl.store(Data + dst_offset[:, None] + offsets[None, :], vals, cols[None, :] < WIDTH)


def compact(data, slots, picked):
    if slots is None:
        width = data.shape[1]
        layout = (0, 0, data.stride(0), 0, data.stride(1), width)
    else:
        width = data.shape[2] * data.shape[3]
        layout = (data.shape[1], *data.stride(), data.shape[3])
    _compact[(triton.cdiv(width, 64),)](
        data, slots, picked, width, *layout, 64, num_warps=4
    )
