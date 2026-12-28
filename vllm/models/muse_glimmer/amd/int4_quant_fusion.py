# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused activation producers for the fractional Q4 projections."""

from functools import cache

import torch

from vllm.triton_utils import gl, gldevice, gluon, tl, triton

GROUP = 256
QuantizedRows = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@cache
def silu_bf16_table(device: torch.device) -> torch.Tensor:
    # The two BF16 rounding points must match the registered SiluAndMul op.
    gates = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    bf16 = gates.view(torch.bfloat16)
    return torch.nn.functional.silu(bf16)


@triton.jit
def _quantize_row(
    value,
    row,
    col,
    qx,
    xs,
    sx,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    TILED: tl.constexpr,
):
    scale = tl.max(tl.abs(value), 0) / 127.0
    scale = tl.maximum(scale, 5.960464477539063e-08).to(tl.float16).to(tl.float32)
    code = tl.extra.libdevice.rint(tl.div_rn(value, scale))
    code = tl.clamp(code, -127.0, 127.0).to(tl.int32)
    sums = tl.sum(tl.reshape(code, (BLOCK // 256, 256)), 1)
    group = tl.arange(0, BLOCK // 256)
    if TILED:
        # Match int4_gfx950, including compact tails of fewer than 32 rows.
        tile = row // 32 * 32
        count = tl.minimum(32, tl.num_programs(0) - tile)
        q_at = tile * K + (col // 16 * count + row % 32) * 16 + col % 16
        s_at = tile * (K // 256) + group * count + row % 32
    else:
        q_at = row * K + col
        s_at = row * (K // 256) + group
    tl.store(qx + q_at, code.to(tl.int8), col < K)
    tl.store(xs + row, scale)
    tl.store(sx + s_at, sums, group < K // 256)


@triton.jit
def _silu_quant(
    X,
    WEIGHT,
    QX,
    XS,
    SX,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    TILED: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    gate = tl.load(X + row * (2 * K) + col, col < K, other=0)
    up = tl.load(X + row * (2 * K) + K + col, col < K, other=0).to(tl.float32)
    gate_bits = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    lookup = tl.load(WEIGHT + gate_bits).to(tl.float32)
    value = lookup * up
    value = value.to(tl.bfloat16).to(tl.float32)
    _quantize_row(value, row, col, QX, XS, SX, K, BLOCK, TILED)


@gluon.jit
def _sandwich_quant(
    X,
    R,
    POST,
    PRE,
    QX,
    XS,
    SX,
    R_OUT,
    row_stride_x,
    row_stride_r,
    K: gl.constexpr,
    BLOCK: gl.constexpr,
    POST_EPS: gl.constexpr,
    PRE_EPS: gl.constexpr,
    TILED: gl.constexpr,
):
    row = gl.program_id(0)
    # Pin the unfused sandwich kernel's reduction layout on gfx950.
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    col = gl.arange(0, BLOCK, layout=layout)
    idx = row * K + col
    mask = col < K
    x = gl.load(X + row * row_stride_x + col, mask, other=0).to(gl.float32)
    r = gl.load(R + row * row_stride_r + col, mask, other=0).to(gl.float32)
    post = gl.load(POST + col, mask, other=0).to(gl.float32) + 1.0
    pre = gl.load(PRE + col, mask, other=0).to(gl.float32) + 1.0
    scale = gl.rsqrt(gl.sum(x * x, 0) / K + POST_EPS)
    value = x * scale * post + r
    gl.store(R_OUT + idx, value, mask)
    scale = gl.rsqrt(gl.sum(value * value, 0) / K + PRE_EPS)
    norm = (value * scale * pre).to(gl.bfloat16).to(gl.float32)
    scale = gl.maximum(gl.max(gl.abs(norm), 0) / 127.0, 5.960464477539063e-08)
    scale = scale.to(gl.float16).to(gl.float32)
    code = gldevice.rint(gl.div_rn(norm, scale))
    code = gl.clamp(code, -127.0, 127.0).to(gl.int32)
    sums = gl.sum(gl.reshape(code, (BLOCK // 256, 256)), 1)
    g_layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    groups = gl.arange(0, BLOCK // 256, layout=g_layout)
    sums = gl.convert_layout(sums, g_layout)
    if TILED:
        tile = row // 32 * 32
        count = gl.minimum(32, gl.num_programs(0) - tile)
        q_at = tile * K + (col // 16 * count + row % 32) * 16 + col % 16
        s_at = tile * (K // 256) + groups * count + row % 32
    else:
        q_at = row * K + col
        s_at = row * (K // 256) + groups
    gl.store(QX + q_at, code.to(gl.int8), mask)
    gl.store(XS + row, scale)
    gl.store(SX + s_at, sums, groups < K // 256)


def _outputs(x: torch.Tensor, k: int) -> QuantizedRows:
    m = x.shape[0]
    return (
        x.new_empty((m, k), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m, k // GROUP), dtype=torch.int32),
    )


def silu_and_mul_int4_act_quant(
    x: torch.Tensor, *, tiled: bool = False
) -> QuantizedRows:
    m, cols = x.shape
    k = cols // 2
    qx, xs, sx = _outputs(x, k)
    if m:
        _silu_quant[(m,)](
            x,
            silu_bf16_table(x.device),
            qx,
            xs,
            sx.view(torch.float32) if tiled else sx,
            k,
            triton.next_power_of_2(k),
            tiled,
            num_warps=8,
        )
    return qx, xs, sx


def sandwich_int4_act_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    tiled: bool = False,
) -> tuple[QuantizedRows, torch.Tensor]:
    m, k = x.shape
    qx, xs, sx = _outputs(x, k)
    r_out = x.new_empty((m, k))
    if m:
        _sandwich_quant[(m,)](
            x,
            residual,
            post,
            pre,
            qx,
            xs,
            sx.view(torch.float32) if tiled else sx,
            r_out,
            x.stride(0),
            residual.stride(0),
            k,
            triton.next_power_of_2(k),
            post_eps,
            pre_eps,
            tiled,
            num_warps=4,
        )
    return (qx, xs, sx), r_out


@triton.jit
def _gate_quant(X, Gate, QX, XS, SX, stride, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    gate = tl.load(Gate + row * stride + col, col < K, other=0)
    x = tl.load(X + row * K + col, col < K, other=0).to(tl.float32)
    weight = tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    value = (x * weight).to(tl.bfloat16).to(tl.float32)
    _quantize_row(value, row, col, QX, XS, SX, K, BLOCK, True)


def gate_int4_act_quant(x: torch.Tensor, gate: torch.Tensor) -> QuantizedRows:
    m, k = x.shape
    qx, xs, sx = _outputs(x, k)
    if m:
        _gate_quant[(m,)](
            x,
            gate,
            qx,
            xs,
            sx.view(torch.float32),
            gate.stride(0),
            k,
            triton.next_power_of_2(k),
            num_warps=4,
        )
    return qx, xs, sx


@cache
def sigmoid_bf16_table(device: torch.device) -> torch.Tensor:
    from vllm.models.muse_glimmer.common.kernels import apply_packed_gate

    # Match the rounded sigmoid of the original GPU kernel for every BF16 code.
    bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    gate = bits.view(torch.bfloat16).view(16, 4096)
    return apply_packed_gate(torch.ones_like(gate), gate).flatten()


@triton.jit
def _silu_tile_values(x, lut, row, col, K: tl.constexpr):
    gate = tl.load(x + row * (2 * K) + col, col < K, other=0)
    up = tl.load(x + row * (2 * K) + K + col, col < K, other=0).to(tl.float32)
    code = gate.to(tl.uint16, bitcast=True).to(tl.int32)
    return (tl.load(lut + code).to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _silu_tile_peak(x, lut, temp, K: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    col = block * B + tl.arange(0, B)
    tl.store(
        temp + row * T + block,
        tl.max(tl.abs(_silu_tile_values(x, lut, row, col, K)), 0),
    )


@triton.jit
def _silu_tile_quant(
    x,
    lut,
    temp,
    qx,
    xs,
    sx,
    K: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    RED: tl.constexpr,
):
    row, block = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, RED)
    mx = tl.max(tl.load(temp + row * T + lane, lane < T, other=0), 0)
    scale = tl.maximum(mx / 127.0, 2.0**-24).to(tl.float16).to(tl.float32)
    col = block * B + tl.arange(0, B)
    v = _silu_tile_values(x, lut, row, col, K)
    code = tl.clamp(tl.extra.libdevice.rint(tl.div_rn(v, scale)), -127.0, 127.0).to(
        tl.int32
    )
    sums = tl.sum(tl.reshape(code, (B // 256, 256)), 1)
    group = block * (B // 256) + tl.arange(0, B // 256)
    tile = row // 32 * 32
    count = tl.minimum(32, tl.num_programs(0) - tile)
    tl.store(
        qx + tile * K + (col // 16 * count + row % 32) * 16 + col % 16,
        code.to(tl.int8),
        col < K,
    )
    tl.store(sx + tile * (K // 256) + group * count + row % 32, sums, group < K // 256)
    if block == 0:
        tl.store(xs + row, scale)


def silu_tiled_act_quant(x: torch.Tensor) -> QuantizedRows:
    """Compute tile peaks in parallel, then quantize with one scale per row."""
    m, cols = x.shape
    k = cols // 2
    q, scale, sums = _outputs(x, k)
    width = 1024
    tiles = triton.cdiv(k, width)
    peaks = x.new_empty((m, tiles), dtype=torch.float32)
    lut = silu_bf16_table(x.device)
    _silu_tile_peak[(m, tiles)](x, lut, peaks, k, tiles, width, num_warps=4)
    _silu_tile_quant[(m, tiles)](
        x,
        lut,
        peaks,
        q,
        scale,
        sums.view(torch.float32),
        k,
        tiles,
        width,
        triton.next_power_of_2(tiles),
        num_warps=4,
    )
    return q, scale, sums
