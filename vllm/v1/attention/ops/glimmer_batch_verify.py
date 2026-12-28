# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-KV causal verification for batched Glimmer BF16 attention."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _verify_prefix(
    Q,
    K,
    V,
    Starts,
    Lengths,
    Pages,
    Partial,
    Stats,
    SplitCount,
    Q_TOKEN: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_BLOCK: tl.constexpr,
    K_TOKEN: tl.constexpr,
    K_HEAD: tl.constexpr,
    V_BLOCK: tl.constexpr,
    V_TOKEN: tl.constexpr,
    V_HEAD: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    KV_TILE: tl.constexpr,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
):
    req, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Starts + req)
    end = tl.load(Starts + req + 1)
    length = tl.load(Lengths + req)
    if end > start:
        tiles = tl.cdiv(length, KV_TILE)
        tiles_per_split = tl.maximum(tl.cdiv(tiles, SPLITS), 1)
        active_splits = tl.cdiv(tiles, tiles_per_split)
        if (split == 0) & (head == 0):
            token_rows = start + tl.arange(0, ROWS)
            tl.store(SplitCount + token_rows, active_splits, token_rows < end)
        if split < active_splits:
            first = split * tiles_per_split
            last = tl.minimum(first + tiles_per_split, tiles)
            r = tl.arange(0, ROWS * GROUP)
            d = tl.arange(0, D)
            j = tl.arange(0, KV_TILE)
            token = start + r // GROUP
            qhead = head * GROUP + r % GROUP
            pos = length - (end - start) + r // GROUP
            q = tl.load(
                Q + token[:, None] * Q_TOKEN + qhead[:, None] * Q_HEAD + d[None, :],
                token[:, None] < end,
                0,
            )
            hi = tl.full((ROWS * GROUP,), float("-inf"), tl.float32)
            den = tl.full((ROWS * GROUP,), 0, tl.float32)
            acc = tl.full((ROWS * GROUP, D), 0, tl.float32)
            for tile in range(first, last):
                t = tile * KV_TILE + j
                page = tl.load(
                    Pages + req * TABLE_STRIDE + t // PAGE, t < length, 0
                ).to(tl.int64)
                slot = t % PAGE
                k = tl.load(
                    K
                    + (page * K_BLOCK + slot * K_TOKEN + head * K_HEAD)[None, :]
                    + d[:, None],
                    t[None, :] < length,
                    0,
                )
                v = tl.load(
                    V
                    + (page * V_BLOCK + slot * V_TOKEN + head * V_HEAD)[:, None]
                    + d[None, :],
                    t[:, None] < length,
                    0,
                )
                logits = tl.dot(q, k) * SCALE_LOG2
                valid = (t[None, :] < length) & (t[None, :] <= pos[:, None])
                logits = tl.where(valid, logits, float("-inf"))
                peak = tl.maximum(hi, tl.max(logits, axis=1))
                safe_peak = tl.where(peak == float("-inf"), 0.0, peak)
                alpha = tl.exp2(hi - safe_peak)
                p = tl.exp2(logits - safe_peak[:, None])
                acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
                den = den * alpha + tl.sum(p, axis=1)
                hi = peak
            rows = (token * HEADS + qhead) * SPLITS + split
            tl.store(Stats + rows * 2, hi, token < end)
            tl.store(Stats + rows * 2 + 1, den, token < end)
            tl.store(
                Partial + rows[:, None] * D + d[None, :], acc, token[:, None] < end
            )


@triton.jit
def _merge_prefix(
    Partial,
    Stats,
    SplitCount,
    Out,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    OUT_TOKEN: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    SPLITS: tl.constexpr,
    Gate=None,
    GATE_STRIDE: tl.constexpr = 0,
):
    row = tl.program_id(0)
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    if Gate is not None:
        gate = tl.load(Gate + (row // HEADS) * GATE_STRIDE + (row % HEADS) * D + d)
    indices = row * SPLITS + s
    active = s < tl.load(SplitCount + row // HEADS)
    hi = tl.load(Stats + 2 * indices, active, float("-inf"))
    den = tl.load(Stats + 2 * indices + 1, active, 0)
    peak = tl.max(hi, axis=0)
    safe_peak = tl.where(peak == float("-inf"), 0.0, peak)
    a = tl.exp2(hi - safe_peak)
    p = tl.load(Partial + indices[:, None] * D + d[None, :], active[:, None], 0)
    y = tl.sum(p * a[:, None], axis=0)
    normalizer = tl.sum(den * a, axis=0)
    y = y / tl.where(normalizer > 0, normalizer, 1.0)
    if Gate is not None:
        # Preserve the BF16 output store and sigmoid before multiplying.
        weight = tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16)
        y = y.to(tl.bfloat16) * weight
    tl.store(Out + (row // HEADS) * OUT_TOKEN + (row % HEADS) * OUT_HEAD + d, y)


def batch_verify(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    pages: torch.Tensor,
    max_query_len: int,
    scale: float,
    gate: torch.Tensor | None = None,
) -> None:
    """Write a ragged decode batch, sharing each split's KV across its queries."""
    tokens, heads, dim = query.shape
    num_requests, kv_heads = lengths.numel(), key.shape[2]
    group = heads // kv_heads
    splits = min(32, max(4, triton.next_power_of_2(256 // (num_requests * kv_heads))))
    rows = triton.next_power_of_2(max_query_len)
    partial = torch.empty(
        (tokens, heads, splits, dim), dtype=torch.float32, device=query.device
    )
    stats = torch.empty(
        (tokens, heads, splits, 2), dtype=torch.float32, device=query.device
    )
    split_count = torch.empty(tokens, dtype=torch.int32, device=query.device)
    _verify_prefix[(num_requests, kv_heads, splits)](
        query,
        key,
        value,
        starts,
        lengths,
        pages,
        partial,
        stats,
        split_count,
        *query.stride()[:2],
        *key.stride()[:3],
        *value.stride()[:3],
        pages.stride(0),
        key.shape[1],
        32,
        heads,
        group,
        dim,
        rows,
        splits,
        scale * 1.4426950408889634,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    _merge_prefix[(tokens * heads,)](
        partial,
        stats,
        split_count,
        output,
        heads,
        dim,
        *output.stride()[:2],
        splits,
        Gate=gate,
        GATE_STRIDE=gate.stride(0) if gate is not None else 0,
        num_warps=4,
    )
