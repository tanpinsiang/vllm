# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-batch BF16 MFMA using the checkpoint's exact BF16 dequantization."""

import torch

from vllm import envs
from vllm.triton_utils import tl, triton


@triton.jit
def _partial(
    X,
    W,
    S,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    tile, split = tl.program_id(0), tl.program_id(1)
    n = tile * BN + tl.arange(0, BN)
    m = tl.arange(0, 16)
    blocks = tl.cdiv(K // BK, SK)
    result = tl.zeros((16, BN), tl.float32)
    for block in range(split * blocks, tl.minimum((split + 1) * blocks, K // BK)):
        col = block * BK
        a = tl.load(
            X + m[:, None] * K + col + tl.arange(0, BK)[None, :], m[:, None] < M, 0
        )
        q = tl.load(
            W + n[:, None] * (K // 2) + col // 2 + tl.arange(0, BK // 2)[None, :],
            n[:, None] < N,
            0,
        )
        code = tl.interleave(q & 15, q >> 4).to(tl.float32)
        factor = n * (K // 256) + col // 256
        scale = tl.load(S + factor, n < N, 0).to(tl.float32)
        offset = tl.load(S + N * (K // 256) + factor, n < N, 0).to(tl.float32)
        b = ((code + offset[:, None]) * scale[:, None]).to(tl.bfloat16)
        result = tl.dot(a, tl.trans(b), result)
    tl.store(
        P + (split * M + m[:, None]) * N + n[None, :],
        result,
        (m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit
def _reduce(P, Y, SIZE: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    split = tl.arange(0, SPLITS)
    vals = tl.load(P + split[:, None] * SIZE + idx[None, :], idx[None, :] < SIZE, 0)
    tl.store(Y + idx, tl.sum(vals, 0), idx < SIZE)


def packed_w4a16(
    x: torch.Tensor, packed: torch.Tensor, scale_offset: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n = packed.shape[0]
    bn, splits = (128, 4) if n == 39936 else (64, 8)
    bk = 128
    if envs.VLLM_ROCM_GLIMMER_SKINNY_LONG_K and k in (19968, 33280):
        bn, bk, splits = 64, 256, 16
    partial = x.new_empty((splits, m, n), dtype=torch.float32)
    y = x.new_empty((m, n))
    _partial[(triton.cdiv(n, bn), splits)](
        x.contiguous(),
        packed,
        scale_offset,
        partial,
        m,
        n,
        k,
        bn,
        bk,
        splits,
        num_warps=4,
        enable_fp_fusion=False,
        num_stages=1,
    )
    _reduce[(triton.cdiv(m * n, 128),)](partial, y, m * n, splits, 128, num_warps=4)
    return y
