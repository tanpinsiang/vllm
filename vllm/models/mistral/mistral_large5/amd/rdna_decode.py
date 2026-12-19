# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA small-batch decode for NemoChonk-Nano."""

import torch

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton

RDNA4 = False
GFX1151 = False
GFX1201 = False
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201, on_rdna4

    RDNA4 = on_rdna4()
    GFX1151 = on_gfx1151()
    GFX1201 = on_gfx1201()

USE_FUSED_DECODE = RDNA4 or GFX1151


@triton.jit
def _gdp_step(
    QKV,
    Gates,
    A,
    Bias,
    State,
    Slots,
    Starts,
    Accepted,
    Out,
    stride_x,
    stride_g,
    stride_state,
    stride_slot,
    H: tl.constexpr,
    BV: tl.constexpr,
):
    seq = tl.program_id(1)
    h = tl.program_id(0) // (64 // BV)
    v = tl.program_id(0) % (64 // BV) * BV + tl.arange(0, BV)
    slots = Slots + seq * stride_slot
    if Accepted is None:
        start = seq
        length = 1
        slot = tl.load(slots).to(tl.int64)
    else:
        start = tl.load(Starts + seq)
        length = tl.load(Starts + seq + 1) - start
        if length <= 0:
            return
        slot = tl.load(slots + tl.load(Accepted + seq) - 1).to(tl.int64)
    if slot <= 0:
        if Accepted is None:
            tl.store(Out + (seq * H + h) * 64 + v, tl.full((BV,), 0.0, tl.float32))
        return

    d = tl.arange(0, 128)
    base = State + (h * 64 + v[:, None]) * 128 + d[None, :]
    state = tl.load(base + slot * stride_state).to(tl.float32)
    for step in range(length):
        t = start + step
        row = QKV + t * stride_x
        gates = Gates + t * stride_g
        state, result = _gdp_update(state, row, gates, A, Bias, h, d, v, H)
        if Accepted is not None:
            slot = tl.load(slots + step).to(tl.int64)
        if slot > 0:
            tl.store(base + slot * stride_state, state)
        tl.store(Out + (t * H + h) * 64 + v, result)


@triton.jit
def _gdp_update(state, row, gates, A, Bias, h, d, v, H: tl.constexpr):
    dt = tl.load(gates + h).to(tl.float32) + tl.load(Bias + h)
    softplus = tl.where(dt > 20.0, dt, tldevice.log1p(tl.exp(dt)))
    state *= exp(-tl.exp(tl.load(A + h)) * softplus)

    # The three Householder updates share a state. Only the final update
    # produces a query result and a persistent snapshot.
    for j in tl.static_range(3):
        i = h * 3 + j
        key = tl.load(row + (H + i) * 128 + d).to(tl.float32)
        key /= tl.sqrt(tl.sum(key * key, 0) + 1.0e-6)
        value = tl.load(row + H * 4 * 128 + i * 64 + v).to(tl.float32)
        beta = tl.sigmoid(tl.load(gates + H + i).to(tl.float32))
        delta = (value - tl.sum(state * key[None, :], 1)) * beta
        state += delta[:, None] * key[None, :]
    q = tl.load(row + h * 128 + d).to(tl.float32)
    q /= tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
    return state, tl.sum(state * (q * (128.0**-0.5))[None, :], 1)


def gdp_step(qkv, gates, a_log, dt_bias, state, slots, output, starts, accepted):
    if accepted is not None:
        output.zero_()  # Padded tokens beyond the packed windows.
    heads = a_log.numel()
    # Smaller V tiles expose more independent waves without splitting K.
    bv = 2 if GFX1151 else (4 if accepted is not None else 8)
    _gdp_step[(heads * (64 // bv), slots.shape[0])](
        qkv,
        gates,
        a_log,
        dt_bias,
        state,
        slots,
        starts,
        accepted,
        output,
        qkv.stride(0),
        gates.stride(0),
        state.stride(0),
        slots.stride(0),
        heads,
        bv,
        num_warps=1,
        waves_per_eu=2 if GFX1151 else 0,
    )


@triton.jit
def _route(Scores, Bias, Padding, Weights, Ids, scale):
    t = tl.program_id(0)
    experts = tl.arange(0, 512)
    keys = tl.load(Scores + t * 512 + experts) + tl.load(Bias + experts)
    ranks = tl.arange(0, 16)
    ids = tl.full((16,), 0, tl.int32)
    for i in tl.static_range(10):
        best = tl.argmax(keys, 0, tie_break_left=True)
        ids = tl.where(ranks == i, best, ids)
        keys = tl.where(experts == best, -float("inf"), keys)
    scores = tl.load(Scores + t * 512 + ids, ranks < 10, 0.0)
    weights = scores / tl.sum(scores, 0) * scale
    if Padding is not None:
        padded = tl.load(Padding + t)
        weights = tl.where(padded, 0.0, weights)
        ids = tl.where(padded, -1, ids)
    tl.store(Weights + t * 10 + ranks, weights, ranks < 10)
    tl.store(Ids + t * 10 + ranks, ids, ranks < 10)


def route(scores, bias, padding, scale):
    m = scores.shape[0]
    weights = scores.new_empty(m, 10)
    ids = scores.new_empty((m, 10), dtype=torch.int32)
    _route[(m,)](scores, bias, padding, weights, ids, scale, num_warps=1)
    return weights, ids
