# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless bf16x12, B=64, interleaved sign/mantissa and exponent offsets.

Each 64-value block stores its largest exponent E. Each lane's 12-byte
record stores eight sign/mantissa bytes and one dword with E - e at bits
4j and 16 + 4j for pair j. If an offset exceeds 15 or E is 255, E is set
to 255 and all eight dwords index the same raw BF16 block in esc.
"""

from dataclasses import dataclass

import torch

BLOCK = 64
GROUP = 8
RAW = 0xFF
_NIB_SHIFT = [4 * (i // 2) + 16 * (i % 2) for i in range(GROUP)]


@dataclass
class PackedWeight:
    p0: torch.Tensor  # uint8 [rows, 3 * K / 2]
    e: torch.Tensor  # uint8 [rows, K / 64]
    esc: torch.Tensor  # int16 [blocks, 64], compact or backed by the dense weight
    n_raw: int

    def nbytes_read(self) -> int:
        return self.p0.nbytes + self.e.nbytes + self.n_raw * BLOCK * 2


def encode(
    w: torch.Tensor,
    chunk_rows: int = 4096,
    *,
    dense_escapes: bool = False,
    out: PackedWeight | None = None,
) -> PackedWeight:
    """By default emit the self-contained bf16x12 format. In serving, index
    raw blocks in the prefill weight so all graph addresses survive a reload.
    """
    if w.ndim != 2 or w.dtype != torch.bfloat16 or w.shape[1] % BLOCK:
        raise ValueError("expected a BF16 matrix with K divisible by 64")
    rows, k = w.shape
    if dense_escapes and (w.stride(1) != 1 or w.stride(0) % BLOCK):
        raise ValueError("expected block-aligned rows for dense escapes")
    if out is None:
        p0 = w.new_empty((rows, k * 3 // 2), dtype=torch.uint8)
        e = w.new_empty((rows, k // BLOCK), dtype=torch.uint8)
    else:
        p0, e = out.p0, out.e
    shifts = torch.tensor(_NIB_SHIFT, dtype=torch.int32, device=w.device)
    escapes = []
    n_raw = 0
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        u = w[start:stop].contiguous().view(torch.int16).view(-1, BLOCK)
        ex = (u >> 7) & 255
        base = ex.amax(-1)
        d = base[:, None] - ex
        raw = (d.amax(-1) > 15) | (base == RAW)
        sm = ((u >> 8) & 128) | (u & 127)
        dw = ((d.view(-1, BLOCK // GROUP, GROUP) & 15) << shifts).sum(
            -1, dtype=torch.int32
        )
        if dense_escapes:
            stride = w.stride(0) // BLOCK
            idx = torch.arange(
                start * stride, stop * stride, dtype=torch.int32, device=w.device
            )
            idx = idx.view(-1, stride)[:, : k // BLOCK].reshape(-1)
        else:
            idx = torch.cumsum(raw, 0, dtype=torch.int32) + (n_raw - 1)
            escapes.append(u[raw])
            n_raw += escapes[-1].shape[0]
        dw = torch.where(raw[:, None], idx[:, None], dw)
        sm.masked_fill_(raw[:, None], 0)
        rec = p0[start:stop].view(-1, 12)
        rec[:, :8] = sm.view(-1, GROUP)
        rec[:, 8:] = dw.view(torch.uint8).view(-1, 4)
        e[start:stop] = base.masked_fill(raw, RAW).view(-1, k // BLOCK)
    if dense_escapes:
        n_raw = int((e == RAW).sum())
        blocks = ((rows - 1) * w.stride(0) + k) // BLOCK
        esc = w.view(torch.int16).as_strided((blocks, BLOCK), (BLOCK, 1))
    else:
        esc = (
            torch.cat(escapes) if n_raw else w.new_zeros((1, BLOCK), dtype=torch.int16)
        )
    return PackedWeight(p0, e, esc, n_raw)


def decode(pw: PackedWeight) -> torch.Tensor:
    """Reference decoder for checking the BF16 bit patterns."""
    rows, blocks = pw.e.shape
    rec = pw.p0.view(rows, blocks, BLOCK // GROUP, 12)
    sm = rec[..., :8].reshape(rows, blocks, BLOCK).int()
    dw = rec[..., 8:].contiguous().view(torch.int32)
    shifts = torch.tensor(_NIB_SHIFT, dtype=torch.int32, device=sm.device)
    d = ((dw >> shifts) & 15).reshape_as(sm)
    bits = ((sm & 128) << 8) | ((pw.e[..., None] - d) << 7) | (sm & 127)
    bits = bits.short()
    if pw.n_raw:
        raw = pw.e == RAW
        bits[raw] = pw.esc[dw[..., 0, 0][raw].long()]
    return bits.view(rows, -1).view(torch.bfloat16)
