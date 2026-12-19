# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-row packed projections for gfx1151."""

import torch

from vllm.triton_utils import tl, triton

from .format import PackedWeight


@triton.jit
def _smd_pair(sm, d, e2, J: tl.constexpr):
    b: tl.constexpr = (2 * J) & 3
    sel: tl.constexpr = b | (b << 8) | ((b + 1) << 16) | ((b + 1) << 24)
    t = tl.inline_asm_elementwise(
        "v_perm_b32 $0,0,$1,$2",
        constraints="=v,v,v",
        args=[sm, sel],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    off = (d << (7 - 4 * J) if J < 2 else d >> (4 * J - 7)) & 0x07800780
    return (t & (0x807F807F - 2**32)) | (e2 - off)


@triton.jit
def _expand(P, E, Esc, row, start, K: tl.constexpr, BK: tl.constexpr):
    j = start // 8 + tl.arange(0, BK // 8)
    q = row[:, None] * (K // 8) + j[None, :]
    src = P + q * 3
    a = tl.load(src)
    b = tl.load(src + 1)
    d = tl.load(src + 2)
    e = tl.load(E + q // 8).to(tl.int32)
    scale = e * 0x00800080
    v = ()
    for i in tl.static_range(4):
        pair = _smd_pair(a if i < 2 else b, d, scale, i)
        z = tl.load(Esc + d * 32 + (q % 8) * 4 + i, mask=e == 255, other=pair)
        v += (z,)
    w = tl.reshape(tl.join(tl.join(v[0], v[2]), tl.join(v[1], v[3])), (16, BK // 2))
    halves = tl.join((w & 65535).to(tl.uint16), (w >> 16).to(tl.uint16))
    return tl.reshape(halves, (16, BK)).to(tl.bfloat16, bitcast=True)


@triton.jit
def _gemm(
    X,
    P,
    E,
    Esc,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    STAGGER: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    m = tl.arange(0, 16)
    n = m + tile * 16
    acc = tl.full((16, 16), 0, tl.float32)
    # Match hipBLASLt's staggered K start for GDP and linear order for FP32 logits.
    for i in range(K // BK):
        start = (i * BK + (tile % STAGGER) * 128) % K
        x = tl.load(X + (m % M)[:, None] * K + start + tl.arange(0, BK)[None, :])
        w = _expand(P, E, Esc, n, start, K, BK)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc, m[:, None] < M)


def wmma(x: torch.Tensor, pw: PackedWeight, *, head: bool) -> torch.Tensor:
    n, blocks = pw.e.shape
    k = blocks * 64
    stagger = 1 if head else (16 if k == 3072 else 8)
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32 if head else x.dtype)
    _gemm[(n // 16,)](
        x,
        pw.p0.view(torch.int32),
        pw.e,
        pw.esc.view(torch.int32),
        y,
        x.numel() // k,
        n,
        k,
        stagger,
        128,
        num_warps=2,
        num_stages=2,
    )
    return y
