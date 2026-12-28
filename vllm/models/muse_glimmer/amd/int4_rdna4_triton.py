# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton twins of the INT4 GEMMs in `int4_rdna4`, for A/B runs.

W4A8 uses the same INT32 group sums and FP32 order as the FlyDSL kernel.
Triton lowers the INT8 dot to `v_wmma_i32_16x16x16_iu8`, so
it has to unpack the weights to bytes.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["M"])
def _w4a8_kernel(
    qx_ptr,
    xs_ptr,
    sx_ptr,
    qw_ptr,
    ws_ptr,
    off_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    SEG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STRIPS: tl.constexpr,
):
    G: tl.constexpr = K // 256
    BLOCK_N: tl.constexpr = 32 * STRIPS
    strips = tl.program_id(0) * STRIPS + tl.arange(0, STRIPS)
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = rows < M
    row = tl.where(valid, rows, 0)
    outs = tl.arange(0, 32)
    k = tl.arange(0, 256)
    # Per K256 group: [strip, K32 block, output, word], and 32 factors a strip.
    word = (
        strips[:, None, None, None] * (K * 4)
        + tl.arange(0, 8)[None, :, None, None] * 128
        + outs[None, None, :, None] * 4
        + tl.arange(0, 4)[None, None, None, :]
    )
    factor = (strips[:, None] * (G * 32) + outs[None, :]).reshape(BLOCK_N)
    shifts = tl.arange(0, 8)
    # Nibble of code i of a word: 0, 2, 4, 6, 1, 3, 5, 7.
    shifts = (shifts % 4 * 2 + shifts // 4) * 4

    total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for seg in range(0, G // SEG):
        part = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g in range(seg * SEG, (seg + 1) * SEG):
            x = tl.load(qx_ptr + row[:, None] * K + g * 256 + k[None, :])
            w = tl.load(qw_ptr + word + g * 1024)
            w = tl.permute(w, 0, 2, 1, 3)[:, :, :, :, None]
            w = ((w >> shifts[None, None, None, None, :]) & 15).to(tl.int8)
            dot = tl.dot(x, tl.trans(w.reshape(BLOCK_N, 256)))
            scale = tl.load(ws_ptr + factor + g * 32).to(tl.float32)
            offset = tl.load(off_ptr + factor + g * 32).to(tl.float32)
            sums = tl.load(sx_ptr + row * G + g).to(tl.float32)
            value = tl.math.fma(offset[None, :], sums[:, None], dot.to(tl.float32))
            part = tl.math.fma(scale[None, :], value, part)
        total += part
    y = (total * tl.load(xs_ptr + row)[:, None]).to(tl.bfloat16)
    cols = (strips[:, None] * 32 + outs[None, :]).reshape(BLOCK_N)
    tl.store(out_ptr + row[:, None] * N + cols[None, :], y, mask=valid[:, None])


def w4a8_triton(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    segment: int,
    block_m: int = 16,
    strips: int = 1,
) -> torch.Tensor:
    m, k = qx.shape
    n = ws.shape[0]
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if not m:
        return out
    if n % (32 * strips):
        strips = 1
    grid = (n // (32 * strips), -(-m // block_m))
    _w4a8_kernel[grid](
        qx,
        xs,
        sx,
        qw.view(-1).view(torch.int32),
        ws,
        off,
        out,
        m,
        n,
        K=k,
        SEG=segment,
        BLOCK_M=block_m,
        STRIPS=strips,
    )
    return out


@triton.jit(do_not_specialize=["m"])
def _w4a16_kernel(
    x_ptr,
    qw_ptr,
    ws_ptr,
    off_ptr,
    out_ptr,
    m,
    n,
    K: tl.constexpr,
):
    strip = tl.program_id(0)
    rows = tl.program_id(1) * 16 + tl.arange(0, 16)
    cols = tl.arange(0, 32)
    lane = tl.arange(0, 32)
    shifts = (lane % 4 * 2 + lane % 8 // 4) * 4
    words = strip * (4 * K) + (lane // 8)[:, None] + cols[None, :] * 4
    factors = strip * (K // 256 * 32) + cols
    acc = tl.zeros((16, 32), dtype=tl.float32)
    for g in range(K // 256):
        scale = tl.load(ws_ptr + factors + g * 32).to(tl.float32)
        offset = tl.load(off_ptr + factors + g * 32).to(tl.float32)
        for b in tl.static_range(8):
            x = tl.load(
                x_ptr + rows[:, None] * K + g * 256 + b * 32 + lane[None, :],
                mask=rows[:, None] < m,
                other=0,
            )
            packed = tl.load(qw_ptr + words + g * 1024 + b * 128)
            codes = ((packed >> shifts[:, None]) & 15).to(tl.float32)
            w = ((codes + offset[None, :]) * scale[None, :]).to(tl.bfloat16)
            acc = tl.dot(x, w, acc)
    tl.store(
        out_ptr + rows[:, None] * n + (strip * 32 + cols[None, :]),
        acc.to(tl.bfloat16),
        mask=rows[:, None] < m,
    )


def w4a16_triton(  # unref: ignore[unused-function]
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n))
    if m:
        _w4a16_kernel[(n // 32, triton.cdiv(m, 16))](
            x.contiguous(), qw.view(-1).view(torch.int32), ws, off, out, m, n, K=k
        )
    return out
