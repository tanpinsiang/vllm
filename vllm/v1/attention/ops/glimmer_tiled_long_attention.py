# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-split full attention for a single Glimmer decode request."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2

from .glimmer_row_attention import _accumulate_tile, _combine, _partial

LONG_THRESHOLD = 8192
SPLIT_SIZE = 1024
# Leave room for verify rows within the 64K split budget.
SPLIT_32K_MAX_PREFIX = 65472
ROWS_PER_TILE = 16
KEY_TILE = 64


@triton.jit
def _logical_stop(Length, Paths, row, M, TREE: tl.constexpr):
    prefix = tl.load(Length) - M
    depth = tl.load(Paths + row * 17, row < M, 0) if TREE else row
    return prefix, prefix + depth + 1


@triton.jit(do_not_specialize=["M"])
def _shared_prefix(
    Q,
    K,
    V,
    Length,
    Pages,
    Paths,
    Sinks,
    Acc,
    Max,
    Den,
    M,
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
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    TREE: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT: tl.constexpr,
    SPLIT_32K: tl.constexpr,
    SPLIT_32K_MAX_PREFIX: tl.constexpr,
    THRESHOLD: tl.constexpr,
    GROUP: tl.constexpr,
    KEY_TILE: tl.constexpr,
):
    split, head, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    prefix = tl.load(Length) - M
    eff_split = (
        tl.where(prefix <= SPLIT_32K_MAX_PREFIX, SPLIT_32K, SPLIT)
        if SPLIT_32K > 0
        else SPLIT
    )
    # Only the last one or two splits can include speculative keys.
    if (split + 1) * eff_split > prefix or prefix + M <= THRESHOLD:
        return
    h = tl.arange(0, GROUP * G)
    qrow = group * GROUP + h // G
    _, stop = _logical_stop(Length, Paths, qrow, M, TREE)
    active = (qrow < M) & (stop > THRESHOLD)
    dim = tl.arange(0, D)
    qhead = head * G + h % G
    q = tl.load(
        Q + qrow[:, None] * QS0 + qhead[:, None] * QS1 + dim[None, :],
        active[:, None],
        0,
    )
    if HAS_SINKS:
        sink = tl.load(Sinks + qhead).to(tl.float32)
        maximum = tl.where(split == 0, sink, float("-inf"))
        denom = tl.full((GROUP * G,), 0.0, tl.float32) + (split == 0).to(tl.float32)
    else:
        maximum = tl.full((GROUP * G,), float("-inf"), tl.float32)
        denom = tl.zeros((GROUP * G,), tl.float32)
    accumulator = tl.zeros((GROUP * G, D), tl.float32)
    first = split * eff_split
    for base in range(first, first + eff_split, KEY_TILE):
        keys = base + tl.arange(0, KEY_TILE)
        accumulator, maximum, denom = _accumulate_tile(
            K,
            V,
            Pages,
            q,
            keys,
            keys < first + eff_split,
            dim,
            head,
            accumulator,
            maximum,
            denom,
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
    index = (qrow * H + qhead) * SPLITS + split
    tl.store(Max + index, maximum, active)
    tl.store(Den + index, denom, active)
    tl.store(Acc + index[:, None] * D + dim[None, :], accumulator, active[:, None])


@triton.jit(do_not_specialize=["M"])
def _ordered_tail(
    Q,
    K,
    V,
    Length,
    Pages,
    Paths,
    Sinks,
    Acc,
    Max,
    Den,
    M,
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
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    TREE: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT: tl.constexpr,
    SPLIT_32K: tl.constexpr,
    SPLIT_32K_MAX_PREFIX: tl.constexpr,
    THRESHOLD: tl.constexpr,
    KEY_TILE: tl.constexpr,
):
    row, head, suffix = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    prefix, stop = _logical_stop(Length, Paths, row, M, TREE)
    if stop <= THRESHOLD:
        # Short rows use the first eight slots of the same partials buffer.
        _partial(
            Q,
            K,
            V,
            Length,
            Length,
            Pages,
            Paths,
            Sinks,
            Acc,
            Max,
            Den,
            M,
            1,
            0,
            H,
            D,
            G,
            QS0,
            QS1,
            KS0,
            KS1,
            KS2,
            VS0,
            VS1,
            VS2,
            PAGE,
            -1,
            SCALE,
            SOFTCAP,
            TREE,
            HAS_SINKS,
            8,
            16,
            32,
            SPLITS,
        )
        return
    if suffix >= 2:
        return
    eff_split = (
        tl.where(prefix <= SPLIT_32K_MAX_PREFIX, SPLIT_32K, SPLIT)
        if SPLIT_32K > 0
        else SPLIT
    )
    split = prefix // eff_split + suffix
    first = split * eff_split
    if first >= stop:
        return
    last = tl.minimum(first + eff_split, stop)
    h = tl.arange(0, G)
    dim = tl.arange(0, D)
    qhead = head * G + h
    q = tl.load(Q + row * QS0 + qhead[:, None] * QS1 + dim[None, :])
    if HAS_SINKS:
        sink = tl.load(Sinks + qhead).to(tl.float32)
        maximum = tl.where(split == 0, sink, float("-inf"))
        denom = tl.zeros((G,), tl.float32) + (split == 0).to(tl.float32)
    else:
        maximum = tl.full((G,), float("-inf"), tl.float32)
        denom = tl.zeros((G,), tl.float32)
    accumulator = tl.zeros((G, D), tl.float32)
    for base in range(first, last, KEY_TILE):
        keys = base + tl.arange(0, KEY_TILE)
        valid = keys < last
        physical = keys
        if TREE:  # noqa: SIM102
            if base + KEY_TILE > prefix:
                tail = keys >= prefix
                ancestor = tl.load(
                    Paths + row * 17 + 1 + keys - prefix, valid & tail, 0
                )
                physical = tl.where(tail, prefix + ancestor, keys)
        accumulator, maximum, denom = _accumulate_tile(
            K,
            V,
            Pages,
            q,
            physical,
            valid,
            dim,
            head,
            accumulator,
            maximum,
            denom,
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
    index = (row * H + qhead) * SPLITS + split
    tl.store(Max + index, maximum)
    tl.store(Den + index, denom)
    tl.store(Acc + index[:, None] * D + dim[None, :], accumulator)


@triton.jit(do_not_specialize=["M"])
def _merge_long(
    Acc,
    Max,
    Den,
    Out,
    Length,
    Paths,
    M,
    H: tl.constexpr,
    D: tl.constexpr,
    TREE: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT: tl.constexpr,
    SPLIT_32K: tl.constexpr,
    SPLIT_32K_MAX_PREFIX: tl.constexpr,
    THRESHOLD: tl.constexpr,
    TILE: tl.constexpr,
):
    qh = tl.program_id(0)
    prefix, stop = _logical_stop(Length, Paths, qh // H, M, TREE)
    if stop <= THRESHOLD:
        # The short reduction writes the full head from the first output tile.
        if tl.program_id(1) == 0:
            _combine(Acc, Max, Den, Out, D, 8, SPLITS)
        return
    eff_split = (
        tl.where(prefix <= SPLIT_32K_MAX_PREFIX, SPLIT_32K, SPLIT)
        if SPLIT_32K > 0
        else SPLIT
    )
    splits = tl.arange(0, SPLITS)
    dim = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = splits < tl.cdiv(stop, eff_split)
    idx = qh * SPLITS + splits
    maxes = tl.load(Max + idx, valid, float("-inf"))
    weights = tl.exp(maxes - tl.max(maxes, 0))
    den = tl.sum(weights * tl.load(Den + idx, valid, 0.0), 0)
    values = tl.load(Acc + idx[:, None] * D + dim[None, :], valid[:, None], 0.0)
    out = tl.sum(values * weights[:, None], 0) / den
    tl.store(Out + qh * D + dim, out)


def tiled_long_attention(
    query,
    key,
    value,
    seq,
    pages,
    output,
    scale,
    softcap,
    sinks,
    paths,
    *,
    split_size=SPLIT_SIZE,
    split_32k: int = 0,
    split_128k: int = 0,
    threshold=LONG_THRESHOLD,
    group=ROWS_PER_TILE,
    key_tile=KEY_TILE,
    prefix_warps=8,
):
    """Use a shared-KV prefix and an ordered gather only for the last split."""
    rows, heads, dim = query.shape
    kv_heads = key.shape[2]
    q_per_head = heads // kv_heads
    if dim != 128 or q_per_head != 16 or not (1 <= rows <= 16):
        raise ValueError("Unsupported Glimmer tiled verify shape")
    if split_32k and (
        not key_tile <= split_32k <= split_size or split_32k % key_tile != 0
    ):
        raise ValueError(
            f"split_32k={split_32k} must be 0 or a multiple of key_tile={key_tile} "
            f"in [{key_tile}, {split_size}]"
        )
    if split_128k < 0 or split_128k % key_tile != 0:
        raise ValueError(
            f"split_128k={split_128k} must be 0 or a positive multiple of "
            f"key_tile={key_tile}"
        )
    short_split = split_32k or split_size
    long_split = split_128k or split_size
    tree = paths is not None
    path_arg = paths if tree else seq
    sink_arg = sinks if sinks is not None else query
    max_ctx = pages.numel() * key.shape[1]
    short_ctx = min(max_ctx, SPLIT_32K_MAX_PREFIX + rows)
    needed_splits = triton.cdiv(short_ctx, short_split)
    if max_ctx > short_ctx:
        needed_splits = max(needed_splits, triton.cdiv(max_ctx, long_split))
    split_32k = short_split if short_split != long_split else 0
    splits = max(8, next_power_of_2(needed_splits))
    acc = query.new_empty((rows, heads, splits, dim), dtype=torch.float32)
    maxima = query.new_empty((rows, heads, splits), dtype=torch.float32)
    den = torch.empty_like(maxima)
    shape = (
        rows,
        heads,
        dim,
        q_per_head,
        query.stride(0),
        query.stride(1),
        *key.stride()[:3],
        *value.stride()[:3],
        key.shape[1],
        scale,
        softcap,
        tree,
        sinks is not None,
    )
    args = (query, key, value, seq, pages, path_arg, sink_arg, acc, maxima, den, *shape)
    _shared_prefix[(splits, kv_heads, triton.cdiv(rows, group))](
        *args,
        splits,
        long_split,
        split_32k,
        SPLIT_32K_MAX_PREFIX,
        threshold,
        group,
        key_tile,
        num_warps=prefix_warps,
        matrix_instr_nonkdim=16,
    )
    _ordered_tail[(rows, kv_heads, 8)](
        *args,
        splits,
        long_split,
        split_32k,
        SPLIT_32K_MAX_PREFIX,
        threshold,
        key_tile,
        num_warps=4,
        matrix_instr_nonkdim=16,
    )
    _merge_long[(rows * heads, triton.cdiv(dim, 32))](
        acc,
        maxima,
        den,
        output,
        seq,
        path_arg,
        rows,
        heads,
        dim,
        tree,
        splits,
        long_split,
        split_32k,
        SPLIT_32K_MAX_PREFIX,
        threshold,
        32,
        num_warps=4,
    )
