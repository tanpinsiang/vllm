# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Approximate gfx1151 dot products for timing only. Both can change BF16 gates."""

import torch

from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4 import _activate, _perm, _scale
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _quantize(x, xq, scales):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    a = tl.reshape(tl.load(x + idx).to(tl.float32), (8, 32))
    sf = tl.maximum(tl.max(tl.abs(a), 1) / 127, 1e-12)
    tl.store(scales + tl.program_id(0) * 8 + tl.arange(0, 8), sf)
    q = tldevice.rint(a / sf[:, None]).to(tl.int8)
    # Group even and odd activations to match four low and four high nibbles.
    q = tl.permute(tl.reshape(q, (32, 4, 2)), (0, 2, 1))
    tl.store(xq + idx, tl.reshape(q, (256,)))


@triton.jit
def _int8_dot4(x, q, acc):
    # Signed 2 * E2M1, selected a byte at a time.
    pos = _perm(0x0C080604, 0x03020100, q & 0x07070707)
    neg = _perm(0xF4F8FAFC, 0xFDFEFF00, q & 0x07070707)
    mask = ((q >> 3) & 0x01010101) * 255
    w = (pos & ~mask) | (neg & mask)
    return tl.inline_asm_elementwise(
        "v_dot4_i32_iu8 $0, $1, $2, $3 neg_lo:[1,1,0]",
        constraints="=v,v,v,v",
        args=[x, w, acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bf16_pairs(q, HIGH: tl.constexpr):
    mag = ((q >> 4) if HIGH else q) & 0x07070707
    sign = (q if HIGH else (q << 4)) & 0x80808080
    hi = _perm(0x40404040, 0x3F3F3F00, mag) | sign
    lo = _perm(0xC0804000, 0xC0800000, mag)
    return _perm(hi, lo, 0x05010400), _perm(hi, lo, 0x07030602)


@triton.jit
def _bf16_dot8(x, q, BK: tl.constexpr):
    even = _bf16_pairs(q, False)
    odd = _bf16_pairs(q, True)
    xa, xb = tl.split(tl.reshape(x, (BK // 8, 2, 2)))
    x0, x2 = tl.split(xa)
    x1, x3 = tl.split(xb)
    acc = tl.full(q.shape, 0.0, tl.float32)
    for i in tl.static_range(4):
        sel = 0x05040100 if i % 2 == 0 else 0x07060302
        w = _perm(odd[i // 2], even[i // 2], sel)
        xx = (x0, x1, x2, x3)[i]
        acc = tl.inline_asm_elementwise(
            "v_dot2_f32_bf16 $0, $1, $2, $3",
            constraints="=v,v,v,v",
            args=[xx[None, :], w, acc],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    return acc


@triton.jit
def _dot_gemv(
    a,
    xs,
    w,
    scales,
    out,
    route_ids,
    weights,
    N: tl.constexpr,
    K: tl.constexpr,
    DOWN: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    slot = tl.program_id(1)
    row = slot if DOWN else slot // 10
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    wr = tl.load(route_ids + slot).to(tl.int64) * N + n
    acc = tl.zeros((BN, BK // 32), tl.float32)
    for start in range(0, K, BK):
        kw = start // 8 + tl.arange(0, BK // 8)
        q = tl.load(w + wr[:, None] * (K // 8) + kw[None, :])
        ks = start // 32 + tl.arange(0, BK // 32)
        sf = _scale(
            tl.load(scales + wr[:, None] * (K // 32) + ks[None, :]).to(tl.int32)
        )
        if xs is not None:
            x = tl.load(a + row * (K // 4) + start // 4 + tl.arange(0, BK // 4))
            x0, x1 = tl.split(tl.reshape(x, (BK // 8, 2)))
            v0 = _int8_dot4(x0[None, :], q, 0)
            v = _int8_dot4(x1[None, :], q >> 4, v0).to(tl.float32)
            sf *= 0.5 * tl.load(xs + row * (K // 32) + ks)[None, :]
        else:
            x = tl.load(a + row * (K // 2) + start // 2 + tl.arange(0, BK // 2))
            v = _bf16_dot8(x, q, BK)
        acc += tl.sum(tl.reshape(v, (BN, BK // 32, 4)), 2) * sf
    proj = tl.sum(acc, 1)
    result = proj * tl.load(weights + slot) if DOWN else _activate(proj, 16.0)
    tl.store(out + slot * N + n, result)


def _launch(a, xs, w, s, out, ids, weights, down):
    bn, bk, nw = (1, 4096, 2) if down else (4, 256, 1)
    n, k = w.shape[1], w.shape[2] * 2
    _dot_gemv[(n // bn, ids.numel())](
        a.view(torch.uint32),
        xs,
        w.view(torch.uint32),
        s,
        out,
        ids,
        weights,
        n,
        k,
        down,
        bn,
        bk,
        num_warps=nw,
    )


def bf16_dot(x, w, s, out, ids, weights, down):
    _launch(x, None, w, s, out, ids, weights, down)


def int8_dot(x, w, s, out, ids, weights, down):
    xq = torch.empty_like(x, dtype=torch.int8)
    sf = torch.empty(x.numel() // 32, dtype=torch.float32, device=x.device)
    _quantize[(x.numel() // 256,)](x, xq, sf, num_warps=1)
    _launch(xq, sf, w, s, out, ids, weights, down)
