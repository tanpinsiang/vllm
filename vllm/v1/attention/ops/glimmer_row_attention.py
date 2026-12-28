# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal attention with a fixed reduction per query row."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _accumulate_tile(
    K,
    V,
    Pages,
    q,
    physical,
    valid,
    d,
    head,
    accumulator,
    maximum,
    denominator,
    PAGE: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    page = tl.load(Pages + physical // PAGE, valid, 0).to(tl.int64)
    offset = physical % PAGE
    k = tl.load(
        K + (page * KS0 + offset * KS1 + head * KS2)[None, :] + d[:, None],
        valid[None, :],
        0,
    )
    v = tl.load(
        V + (page * VS0 + offset * VS1 + head * VS2)[:, None] + d[None, :],
        valid[:, None],
        0,
    )
    score = tl.dot(q, k) * SCALE
    if SOFTCAP > 0:
        z = 2.0 * score / SOFTCAP
        score = SOFTCAP * (2.0 / (1.0 + tl.exp(-z)) - 1.0)
    score = tl.where(valid[None, :], score, float("-inf"))
    next_max = tl.maximum(maximum, tl.max(score, 1))
    decay = tl.exp(maximum - next_max)
    prob = tl.exp(score - next_max[:, None])
    denominator = denominator * decay + tl.sum(prob, 1)
    accumulator = tl.dot(prob.to(v.dtype), v, accumulator * decay[:, None])
    return accumulator, next_max, denominator


@triton.jit(do_not_specialize=["rows_per_req", "num_reqs"])
def _partial(
    Q,
    K,
    V,
    Length,
    QueryStarts,
    Pages,
    Paths,
    Sinks,
    Acc,
    Max,
    Den,
    rows_per_req,
    num_reqs,
    PAGE_TABLE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    HAS_PATHS: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    SEGMENTS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr = 0,
):
    row, head, segment = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if rows_per_req > 0:
        request, depth = row // rows_per_req, row % rows_per_req
        width = rows_per_req
    else:
        # Find the request owning this row even when drafts were trimmed.
        request, end = 0, num_reqs
        while request + 1 < end:
            mid = (request + end) // 2
            if tl.load(QueryStarts + mid) <= row:
                request = mid
            else:
                end = mid
        first_row = tl.load(QueryStarts + request)
        depth = row - first_row
        width = tl.load(QueryStarts + request + 1) - first_row
    prefix = tl.load(Length + request) - width
    Pages += request * PAGE_TABLE_STRIDE
    if HAS_PATHS:
        depth = tl.load(Paths + row * 17)
    stop = prefix + depth + 1
    start = tl.maximum(stop - WINDOW - 1, 0) if WINDOW >= 0 else 0
    # Every row chooses its own segment geometry, using its causal length only.
    blocks = tl.cdiv(stop - start, KV_TILE)
    span = tl.cdiv(blocks, SEGMENTS)
    first = start + segment * span * KV_TILE
    last = tl.minimum(first + span * KV_TILE, stop)
    h = tl.arange(0, HEAD_TILE)
    d = tl.arange(0, D)
    q = tl.load(
        Q + row * QS0 + (head * G + h[:, None]) * QS1 + d[None, :], h[:, None] < G, 0
    )
    if HAS_SINKS:
        sink = tl.load(Sinks + head * G + h, h < G, other=0.0).to(tl.float32)
        maximum = tl.where(segment == 0, sink, float("-inf"))
        denominator = tl.full((HEAD_TILE,), 0.0, tl.float32) + (segment == 0).to(
            tl.float32
        )
    else:
        maximum = tl.full((HEAD_TILE,), float("-inf"), tl.float32)
        denominator = tl.full((HEAD_TILE,), 0.0, tl.float32)
    accumulator = tl.zeros((HEAD_TILE, D), tl.float32)
    prefix_tiles_end = last
    if HAS_PATHS:
        full_prefix_tiles = tl.maximum(prefix - first, 0) // KV_TILE
        prefix_tiles_end = tl.minimum(last, first + full_prefix_tiles * KV_TILE)
    for base in range(first, prefix_tiles_end, KV_TILE):
        tokens = base + tl.arange(0, KV_TILE)
        accumulator, maximum, denominator = _accumulate_tile(
            K,
            V,
            Pages,
            q,
            tokens,
            tokens < last,
            d,
            head,
            accumulator,
            maximum,
            denominator,
            PAGE,
            KS0,
            KS1,
            KS2,
            VS0,
            VS1,
            VS2,
            SCALE,
            SOFTCAP,
        )
    if HAS_PATHS:
        # A tile containing speculative rows uses the serial logical key order
        # with a physical gather for those rows. Full prefix tiles stay on the
        # ordinary contiguous-cache loop, including at long context lengths.
        for base in range(prefix_tiles_end, last, KV_TILE):
            tokens = base + tl.arange(0, KV_TILE)
            valid = tokens < last
            in_suffix = tokens >= prefix
            ancestor = tl.load(
                Paths + row * 17 + 1 + tokens - prefix, valid & in_suffix, 0
            )
            physical = tl.where(in_suffix, prefix + ancestor, tokens)
            accumulator, maximum, denominator = _accumulate_tile(
                K,
                V,
                Pages,
                q,
                physical,
                valid,
                d,
                head,
                accumulator,
                maximum,
                denominator,
                PAGE,
                KS0,
                KS1,
                KS2,
                VS0,
                VS1,
                VS2,
                SCALE,
                SOFTCAP,
            )
    stride: tl.constexpr = PARTIAL_STRIDE or SEGMENTS
    index = (row * H + head * G + h) * stride + segment
    tl.store(Max + index, maximum, h < G)
    tl.store(Den + index, denominator, h < G)
    tl.store(Acc + index[:, None] * D + d[None, :], accumulator, h[:, None] < G)


@triton.jit
def _combine(
    Acc,
    Max,
    Den,
    Out,
    D: tl.constexpr,
    SEGMENTS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr = 0,
    Gate=None,
    GATE_STRIDE: tl.constexpr = 0,
    HEADS: tl.constexpr = 1,
    HAS_GATE: tl.constexpr = False,
):
    index = tl.program_id(0)
    segments = tl.arange(0, SEGMENTS)
    d = tl.arange(0, D)
    stride: tl.constexpr = PARTIAL_STRIDE or SEGMENTS
    offset = index * stride + segments
    if HAS_GATE:
        row = index // HEADS
        head = index % HEADS
        gate = tl.load(Gate + row * GATE_STRIDE + head * D + d)
    maxima = tl.load(Max + offset)
    weights = tl.exp(maxima - tl.max(maxima, 0))
    den = tl.sum(weights * tl.load(Den + offset), 0)
    values = tl.load(Acc + offset[:, None] * D + d[None, :])
    y = tl.sum(values * weights[:, None], 0) / den
    if HAS_GATE:
        # Preserve both the old output store and the packed sigmoid rounding.
        value = y.to(tl.bfloat16)
        weight = tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16)
        tl.store(Out + index * D + d, value * weight)
    else:
        tl.store(Out + index * D + d, y)


def row_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    seq_lengths: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    scale: float,
    window: int,
    softcap: float,
    sinks: torch.Tensor | None,
    paths: torch.Tensor | None = None,
    *,
    query_starts: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> None:
    rows, heads, dim = query.shape
    kv_heads = key_cache.shape[2]
    segments = 8
    shape = (rows, heads, segments)
    accumulator = query.new_empty((*shape, dim), dtype=torch.float32)
    maxima = query.new_empty(shape, dtype=torch.float32)
    denominator = torch.empty_like(maxima)
    _partial[(rows, kv_heads, segments)](
        query,
        key_cache,
        value_cache,
        seq_lengths,
        seq_lengths if query_starts is None else query_starts,
        block_table,
        paths if paths is not None else seq_lengths,
        sinks if sinks is not None else query,
        accumulator,
        maxima,
        denominator,
        rows // seq_lengths.numel() if query_starts is None else 0,
        seq_lengths.numel(),
        block_table.stride(0),
        heads,
        dim,
        heads // kv_heads,
        query.stride(0),
        query.stride(1),
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        key_cache.shape[1],
        window,
        scale,
        softcap,
        paths is not None,
        sinks is not None,
        segments,
        max(16, triton.next_power_of_2(heads // kv_heads)),
        32,
        num_warps=4,
    )
    _combine[(rows * heads,)](
        accumulator,
        maxima,
        denominator,
        output,
        dim,
        segments,
        Gate=gate,
        GATE_STRIDE=gate.stride(0) if gate is not None else 0,
        HEADS=heads if gate is not None else 1,
        HAS_GATE=gate is not None,
        num_warps=4,
    )
