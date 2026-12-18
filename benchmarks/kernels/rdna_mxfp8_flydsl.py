# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL comparison for the gfx1151 MXFP8 and output head benchmark."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr
from rdna_mxfp4_flydsl import _load, _store


def _decode(q, s):
    b = q.to(fx.Int32)
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    f = bits.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * 256.0
    value = ((b & 127) == 127).select(fx.Int32(0x7FC00000).bitcast(fx.Float32), f)
    return (value * s).to(fx.BFloat16).to(fx.Float32)


@functools.cache
def _build(M, N, K, MX):
    SW = K % 2048 == 0
    UNROLL = 2 if MX else (4 if M == 1 else 1)
    V = 16 if MX else 8
    STEPS = K // (32 * V)
    assert K % (32 * V) == 0 and STEPS % UNROLL == 0

    @flyc.kernel
    def lin(a: fx.Tensor, w: fx.Tensor, s: fx.Tensor, o: fx.Tensor):
        x, q, sc, y = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, w, s, o)
        ]
        n = fx.block_idx.x
        lane = fx.thread_idx.x
        acc = [fx.Float32(0.0) for _ in range(M * 4)]
        for st in range(STEPS // UNROLL):
            for u in range_constexpr(UNROLL):
                t = st * UNROLL + u
                off = ((n + t) % STEPS if SW else t) * (32 * V) + lane * V
                if const_expr(MX):
                    codes = _load(q, n * K + off, 16, fx.Uint8)
                    b = _load(sc, n * (K // 32) + off // 32, 1, fx.Uint8)[0].to(
                        fx.Int32
                    )
                    scale = (
                        (b == 0).select(fx.Int32(0x400000), b << 23).bitcast(fx.Float32)
                    )
                    vals = [_decode(codes[j], scale) for j in range(16)]
                else:
                    bf = _load(q, n * K + off, 8, fx.BFloat16)
                    vals = [bf[j].to(fx.Float32) for j in range(8)]
                for i in range_constexpr(M):
                    for j in range_constexpr(V // 8):
                        xx = _load(x, i * K + off + 8 * j, 8, fx.BFloat16)
                        for col in range_constexpr(8):
                            idx = i * 4 + col % 4
                            acc[idx] = acc[idx] + vals[8 * j + col] * xx[col].to(
                                fx.Float32
                            )
        for i in range_constexpr(M):
            total = (acc[4 * i] + acc[4 * i + 1]) + (acc[4 * i + 2] + acc[4 * i + 3])
            for j in range_constexpr(5):
                total += total.shuffle_xor(1 << j, 32)
            if lane == 0:
                if const_expr(MX):
                    _store(y, i * N + n, total.to(fx.BFloat16), fx.BFloat16)
                else:
                    _store(y, i * N + n, total, fx.Float32)

    @flyc.jit
    def run(a: fx.Tensor, w: fx.Tensor, s: fx.Tensor, o: fx.Tensor, stream: fx.Stream):
        lin(a, w, s, o).launch(grid=(N,), block=(32,), stream=stream)

    return run


def flydsl_gemv(x, w, s):
    m, k = x.shape
    n = w.shape[0]
    mx = s is not None
    out = torch.empty(
        (m, n), device=x.device, dtype=torch.bfloat16 if mx else torch.float32
    )
    _build(m, n, k, mx)(
        x.view(-1),
        w.view(torch.uint8).view(-1) if mx else w.view(-1),
        s.view(-1) if mx else x.view(-1),
        out.view(-1),
        torch.cuda.current_stream(),
    )
    return out
