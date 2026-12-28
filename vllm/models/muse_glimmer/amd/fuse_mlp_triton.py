# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton reference implementation of the fused Glimmer INT8 producers."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _fused(
    X,
    R,
    W,
    P,
    Q,
    S,
    GS,
    RO,
    Peaks,
    gate_stride,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    MODE: tl.constexpr,
    EPS: tl.constexpr,
    POST_EPS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_TRUNCATE: tl.constexpr,
    PEAK_ONLY: tl.constexpr,
    SHARED_PEAK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, GROUPS)[:, None] * 256 + tl.arange(0, 256)[None, :]
    valid = cols < K
    if MODE == 1 or MODE == 6:
        left = tl.load(X + row * (2 * K) + cols, valid, 0).to(tl.float32)
        right = tl.load(X + row * (2 * K) + K + cols, valid, 0).to(tl.float32)
        act = left / (1.0 + tl.exp(-left))
        if MODE == 1:
            act = act.to(tl.bfloat16).to(tl.float32)
        v = (act * right).to(tl.bfloat16).to(tl.float32)
    elif MODE == 7:
        x = tl.load(X + row * K + cols)
        gate = tl.load(R + row * GATE_STRIDE + cols)
        index = gate.to(tl.uint16, bitcast=True).to(tl.int32)
        weight = tl.load(W + index)
        if GATE_TRUNCATE:
            product = x.to(tl.float32) * weight.to(tl.float32)
            product_bits = product.to(tl.uint32, bitcast=True)
            v = (product_bits & 0xFFFF0000).to(tl.float32, bitcast=True)
        else:
            v = (x * weight).to(tl.bfloat16).to(tl.float32)
    else:
        v = tl.load(X + row * K + cols, valid, 0).to(tl.float32)
        if MODE == 4:
            index = row.to(tl.int64) * gate_stride + cols
            gate = tl.load(R + index, valid, 0).to(tl.float32)
            weight = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
            # The separate packed-gate kernel narrows its BF16 product toward zero.
            v = tl.cast(v * weight, tl.bfloat16, fp_downcast_rounding="rtz").to(
                tl.float32
            )
        elif MODE != 5:
            if MODE == 3:
                post = tl.load(P + cols, valid, 0).to(tl.float32) + 1
                v = v * tl.rsqrt(tl.sum(tl.sum(v * v, 1), 0) / K + POST_EPS) * post
            if MODE >= 2:
                v += tl.load(R + row * K + cols, valid, 0).to(tl.float32)
                tl.store(RO + row * K + cols, v, valid)
            w = tl.load(W + cols, valid, 0).to(tl.float32) + 1
            inv = tl.rsqrt(tl.sum(tl.sum(v * v, 1), 0) / K + EPS)
            v = (v * inv * w).to(tl.bfloat16).to(tl.float32)
    if SHARED_PEAK:
        peak = tl.maximum(tl.load(Peaks + row * 2), tl.load(Peaks + row * 2 + 1))
    else:
        peak = tl.max(tl.max(tl.abs(v), 1), 0)
    if PEAK_ONLY:
        tl.store(S + row, peak)
    else:
        scale = (
            tl.maximum(tl.div_rn(peak, 127.0), 2.0**-24).to(tl.float16).to(tl.float32)
        )
        codes = tl.minimum(
            tl.maximum(tl.extra.hip.libdevice.rint(tl.div_rn(v, scale)), -127), 127
        ).to(tl.int32)
        tl.store(Q + row * K + cols, codes.to(tl.int8), valid)
        group = tl.arange(0, GROUPS)
        tl.store(GS + row * (K // 256) + group, tl.sum(codes, 1), group < K // 256)
        tl.store(S + row, scale)


def run(
    x,
    residual,
    weight,
    post,
    q,
    scale,
    sums,
    residual_out,
    mode,
    eps,
    post_eps,
    peaks=None,
    peak_only=False,
):
    width = x.shape[1] // 2 if mode in (1, 6) else x.shape[1]
    _fused[(x.shape[0],)](
        x,
        residual,
        weight,
        post,
        q,
        scale,
        sums,
        residual_out,
        scale if peaks is None else peaks,
        residual.stride(0) if mode == 4 else 0,
        width,
        triton.next_power_of_2(width // 256),
        mode,
        eps,
        post_eps,
        0,
        False,
        peak_only,
        peaks is not None,
        num_warps=8,
        enable_fp_fusion=False,
    )


def gate_quant(
    x, gate, sigmoid, q, scale, sums, *, truncate=True, peaks=None, peak_only=False
):
    m, k = x.shape
    _fused[(m,)](
        x,
        gate,
        sigmoid,
        x,
        q,
        scale,
        sums,
        x,
        scale if peaks is None else peaks,
        gate.stride(0),
        k,
        k // 256,
        7,
        0.0,
        0.0,
        gate.stride(0),
        truncate,
        peak_only,
        peaks is not None,
        num_warps=8,
        enable_fp_fusion=False,
    )


def row_peaks(x, gate, mode):
    peaks = x.new_empty((x.shape[0], 1), dtype=torch.float32)
    run(
        x,
        x if gate is None else gate,
        x,
        x,
        x,
        peaks,
        x,
        x,
        mode,
        0.0,
        0.0,
        peak_only=True,
    )
    return peaks
