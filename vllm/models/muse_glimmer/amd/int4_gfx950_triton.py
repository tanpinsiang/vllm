# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton twin of the gfx950 packed BF16 matrix product."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["total"])
def _dequant_cache(qw, scale, offset, out, total, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    valid = idx < total
    packed = tl.load(qw + idx // 2, valid, other=0).to(tl.uint32)
    code = ((packed >> ((idx & 1) * 4)) & 15).to(tl.float32)
    factor = tl.load(scale + idx // 256, valid, other=0).to(tl.float32)
    zero = tl.load(offset + idx // 256, valid, other=0).to(tl.float32)
    tl.store(out + idx, ((code + zero) * factor).to(tl.bfloat16), valid)


def dequant_bf16_cache(qw, scale, offset):
    """Materialize the original BF16 weights directly from checkpoint nibbles."""
    n, half = qw.shape
    out = torch.empty((n, 2 * half), dtype=torch.bfloat16, device=qw.device)
    if not all(t.is_contiguous() for t in (qw, scale, offset)):
        from vllm.model_executor.layers.quantization.fractional_q4 import dequantize

        for start in range(0, n, 4096):
            rows = slice(start, start + 4096)
            out[rows] = dequantize(qw[rows], scale[rows], offset[rows])
        return out
    _dequant_cache[(triton.cdiv(out.numel(), 4096),)](
        qw, scale, offset, out, out.numel(), 4096, num_warps=4, enable_fp_fusion=False
    )
    return out


@triton.jit(do_not_specialize=["total"])
def _pack_w4a8_bytes(qw, out, total, half: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    valid = idx < total
    tile = idx // (32 * half)
    column_block = (idx // 1024) % (half // 32)
    lane_half = (idx // 512) % 2
    row = (idx // 16) % 32
    step = (idx // 8) % 2
    byte = idx % 8
    original = (((tile * 32 + row) * (half // 32) + column_block) * 2
                + step) * 16 + lane_half * 8 + (byte // 4) * 4 + (byte % 4) // 2
    shift = (byte & 1) * 4
    lo = (tl.load(qw + original, valid, other=0).to(tl.uint32) >> shift) & 15
    hi = (tl.load(qw + original + 2, valid, other=0).to(tl.uint32) >> shift) & 15
    tl.store(out + idx, (lo | (hi << 4)).to(tl.uint8), valid)


def pack_w4a8_bytes(qw):
    out = torch.empty_like(qw)
    _pack_w4a8_bytes[(triton.cdiv(qw.numel(), 4096),)](
        qw, out, qw.numel(), qw.shape[1], 4096, num_warps=4
    )
    return out


@triton.jit(do_not_specialize=["m"])
def _w4a16(x, w, s, y, m, N: tl.constexpr, K: tl.constexpr, CHUNK: tl.constexpr):
    tile, block, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lane = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    rows = block * 16 + tl.arange(0, 16)
    acc = tl.zeros((16, 16), tl.float32)
    for g in range(split * CHUNK, (split + 1) * CHUNK):
        factor = ((tile * (K // 256) + g) * 16 + cols) * 2
        scale = tl.load(s + factor).to(tl.float32)
        offset = tl.load(s + factor + 1).to(tl.float32)
        for i in tl.static_range(8):
            kb = g * 8 + i
            a = tl.load(
                x + rows[:, None] * K + kb * 32 + lane[None, :], rows[:, None] < m, 0
            )
            word = tl.load(
                w + tile * K * 2 + kb * 64 + (lane // 8)[:, None] * 16 + cols[None, :]
            ).to(tl.uint32)
            code = ((word >> ((lane % 8)[:, None] * 4)) & 15).to(tl.float32)
            b = ((code + offset[None, :]) * scale[None, :]).to(tl.bfloat16)
            acc = tl.dot(a, b, acc)
    index = (split * m + rows[:, None]) * N + tile * 16 + cols[None, :]
    tl.store(y + index, acc, rows[:, None] < m)


def w4a16_triton(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    partial: torch.Tensor,
    chunk: int,
) -> None:
    m, k = x.shape
    n = ws.shape[0]
    _w4a16[(n // 16, triton.cdiv(m, 16), partial.shape[0])](
        x,
        qw.view(torch.int32),
        ws,
        partial,
        m,
        n,
        k,
        chunk,
        num_warps=1,
        enable_fp_fusion=False,
    )
