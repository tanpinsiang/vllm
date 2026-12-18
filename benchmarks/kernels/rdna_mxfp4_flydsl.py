# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL comparison kernel for the gfx1151 Nano projection benchmark."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr


def _load(ptr, off, n, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dtype)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(n * dtype.width), dtype), view, frag)
    return frag.load()


def _store(ptr, off, val, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    frag.store(fx.Vector.from_elements([val], dtype))
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), frag, view)


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _dot(w, x, odd):
    mag = (w >> (4 * odd)) & 0x07070707
    sign = (w << (4 - 4 * odd)) & (0x80808080 - (1 << 32))
    hi = _perm(0x40404040, 0x3F3F3F00, mag) | sign
    lo = _perm(0xC0804000 - (1 << 32), 0xC0800000 - (1 << 32), mag)
    total = fx.Float32(0.0)
    for j in range_constexpr(4):
        v = _perm(hi, lo, 0x04000C0C + 0x01010000 * j).bitcast(fx.Float32)
        total += v * x[2 * j + odd].to(fx.Float32)
    return total


@functools.cache
def _build(N, K, TOPK, DOWN):
    LANES = 32 if DOWN else 8
    BN = 32 // LANES
    GROUPS = K // 32
    STEPS = GROUPS // LANES
    LOG = LANES.bit_length() - 1
    assert GROUPS % LANES == 0

    @flyc.kernel
    def rdna_mxfp4_gemv(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        weights: fx.Tensor,
        clamp: fx.Float32,
    ):
        x, q, sc, y, idx, p = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, w, s, out, ids, weights)
        ]
        slot = fx.block_idx.y
        tid = fx.thread_idx.x
        lane = tid % LANES
        n = fx.block_idx.x * BN + tid // LANES
        e = _load(idx, slot, 1, fx.Int32)[0]
        base = (fx.max(e, fx.Int32(0)) * N + n) * GROUPS
        row = slot // (1 if DOWN else TOPK)
        acc = fx.Float32(0.0)
        for step in range_constexpr(STEPS):
            g = lane + step * LANES
            word = _load(q, (base + g) * 4, 4, fx.Int32)
            scale = _load(sc, base + g, 1, fx.Uint8)[0].to(fx.Int32)
            sf = (
                (scale == 0).select(fx.Int32(0x400000), scale << 23).bitcast(fx.Float32)
            )
            total = fx.Float32(0.0)
            for j in range_constexpr(4):
                xx = _load(x, (row * GROUPS + g) * 32 + j * 8, 8, fx.BFloat16)
                total += _dot(word[j], xx, 0) + _dot(word[j], xx, 1)
            acc += sf * total
        for j in range_constexpr(LOG):
            acc += acc.shuffle_xor(1 << j, 32)
        if lane == 0:
            if const_expr(DOWN):
                value = acc * _load(p, slot, 1, fx.Float32)[0]
                _store(
                    y, slot * N + n, (e < 0).select(fx.Float32(0.0), value), fx.Float32
                )
            else:
                gate = acc.to(fx.BFloat16).to(fx.Float32)
                t = clamp * fx.math.tanh(gate / clamp)
                relu = t.to(fx.BFloat16).to(fx.Float32).maximumf(fx.Float32(0.0))
                _store(y, slot * N + n, (relu * relu).to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def run(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        weights: fx.Tensor,
        clamp: fx.Float32,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        rdna_mxfp4_gemv(a, w, s, out, ids, weights, clamp).launch(
            grid=(N // BN, routes), block=(32,), stream=stream
        )

    return run


def launch(a, w, s, out, ids, weights, down):
    run = _build(w.shape[1], a.shape[1], ids.shape[1], down)
    run(
        a.view(-1),
        w.view(torch.int32).view(-1),
        s.view(-1),
        out.view(-1),
        ids.view(-1),
        weights.view(-1),
        16.0,
        ids.numel(),
        torch.cuda.current_stream(),
    )
