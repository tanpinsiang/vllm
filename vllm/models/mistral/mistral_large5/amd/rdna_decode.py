# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm small-batch decode for NemoChonk-Nano."""

import functools

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton

RDNA4 = False
GFX1151 = False
GFX950 = False
GFX1201 = False
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx950, on_gfx1151, on_gfx1201, on_rdna4

    GFX950 = on_gfx950()
    RDNA4 = on_rdna4()
    GFX1151 = on_gfx1151()
    GFX1201 = on_gfx1201()

INVARIANT = GFX1201 and envs.VLLM_ROCM_RDNA_INVARIANT
USE_FUSED_DECODE = RDNA4 or GFX1151 or GFX950
MAX_DECODE_TOKENS = 160 if GFX950 else (48 if GFX1201 else 16)


@triton.jit(do_not_specialize=["tokens"])
def _gdp_step(
    QKV,
    Gates,
    A,
    Bias,
    State,
    Slots,
    Out,
    Starts,
    Accepted,
    tokens,
    stride_x,
    stride_g,
    stride_state,
    stride_slot,
    stride_step,
    H: tl.constexpr,
    BV: tl.constexpr,
):
    seq = tl.program_id(1)
    h = tl.program_id(0) // (64 // BV)
    v = tl.program_id(0) % (64 // BV) * BV + tl.arange(0, BV)
    dst = Out + h * 64 + v
    slots = Slots + seq * stride_slot
    if Accepted is None:
        start = seq
        length = 1
        slot = tl.load(slots).to(tl.int64)
        if slot <= 0:
            tl.store(dst + start * H * 64, 0.0)
            return
    else:
        # Speculative windows are packed. Graph padding owns no state slots.
        live = tl.load(Starts + tl.num_programs(1))
        for pad in range(live + seq, tokens, tl.num_programs(1)):
            tl.store(dst + pad * H * 64, 0.0)
        start = tl.load(Starts + seq)
        length = tl.load(Starts + seq + 1) - start
        if length == 0:
            return
        accepted = tl.load(Accepted + seq) - 1
        slot = tl.load(slots + accepted * stride_step).to(tl.int64)
        if slot <= 0:
            for t in range(start, start + length):
                tl.store(dst + t * H * 64, 0.0)
            return

    d = tl.arange(0, 128)
    ptr = State + (h * 64 + v[:, None]) * 128 + d[None, :]
    state = tl.load(ptr + slot * stride_state).to(tl.float32)
    for step in range(length):
        t = start + step
        gates = Gates + t * stride_g
        dt = tl.load(gates + h).to(tl.float32) + tl.load(Bias + h)
        softplus = tl.where(dt > 20.0, dt, tldevice.log1p(tl.exp(dt)))
        state *= exp(-tl.exp(tl.load(A + h)) * softplus)

        # The three Householder updates share a state. Only the final update
        # produces a query result and a persistent snapshot.
        row = QKV + t * stride_x
        for j in tl.static_range(3):
            i = h * 3 + j
            key = tl.load(row + (H + i) * 128 + d).to(tl.float32)
            key /= tl.sqrt(tl.sum(key * key, 0) + 1.0e-6)
            value = tl.load(row + H * 4 * 128 + i * 64 + v).to(tl.float32)
            beta = tl.sigmoid(tl.load(gates + H + i).to(tl.float32))
            delta = (value - tl.sum(state * key[None, :], 1)) * beta
            state += delta[:, None] * key[None, :]
        if Accepted is not None:
            slot = tl.load(slots + step * stride_step).to(tl.int64)
        if slot > 0:
            tl.store(ptr + slot * stride_state, state)
        q = tl.load(row + h * 128 + d).to(tl.float32)
        q /= tl.sqrt(tl.sum(q * q, 0) + 1.0e-6)
        tl.store(dst + t * H * 64, tl.sum(state * (q * (128.0**-0.5))[None, :], 1))


@functools.cache
def _flydsl_window():
    try:
        from vllm.models.mistral.mistral_large5.amd import gdp_flydsl
    except ImportError:
        return None
    return gdp_flydsl


def gdp_step(qkv, gates, a_log, dt_bias, state, slots, output, starts, accepted=None):
    if GFX950 and accepted is not None and slots.size(1) <= 4:
        window = _flydsl_window()
        if window is not None and window.supported(
            qkv, gates, state, slots, output, accepted
        ):
            window.gdp_step_window(
                qkv, gates, a_log, dt_bias, state, slots, output, starts, accepted
            )
            return
    heads = a_log.numel()
    # Smaller V tiles expose more independent waves without splitting K.
    if GFX1151 and accepted is not None:
        bv = 4 if qkv.shape[0] <= 32 else 8
    elif GFX1151 or (GFX950 and qkv.shape[0] <= 8):
        bv = 2
    else:
        bv = 4 if RDNA4 and accepted is not None else 8
    _gdp_step[(heads * (64 // bv), slots.size(0))](
        qkv,
        gates,
        a_log,
        dt_bias,
        state,
        slots,
        output,
        starts,
        accepted,
        qkv.size(0),
        qkv.stride(0),
        gates.stride(0),
        state.stride(0),
        slots.stride(0),
        slots.stride(-1),
        heads,
        bv,
        num_warps=1,
        waves_per_eu=2 if GFX1151 else 0,
    )


# torch.sigmoid(x) on this ROCm build is 1 / (1 + expf(-x)) with LLVM's
# accurate AMDGPU expf lowering (FMA split of x * log2(e), v_exp_f32, ldexp).
# `_torch_sigmoid_f32` repeats that sequence op for op (no FP contraction:
# launch with enable_fp_fusion=False) and patches the 14 fp32 inputs, all
# below -7.8, where the build's expf rounds differently. Verified bit-exact
# against torch.sigmoid over all 2**32 fp32 inputs on gfx950.
@triton.jit
def _torch_expf(x):
    LOG2E: tl.constexpr = 1.4426950216293335  # 0x1.715476p+0
    LOG2E_LO: tl.constexpr = 1.925963033500011e-08  # 0x1.4ae0bep-26
    ph = x * LOG2E
    pl = tl.fma(x, LOG2E_LO, tl.fma(x, LOG2E, -ph))
    e = tldevice.rint(ph)
    p = tl.math.exp2(pl + (ph - e))
    r = tldevice.ldexp(p, e.to(tl.int32))
    r = tl.where(x < -103.2789306640625, 0.0, r)  # -0x1.9d1da0p+6
    return tl.where(x > 88.72283935546875, float("inf"), r)  # 0x1.62e430p+6


@triton.jit
def _torch_sigmoid_f32(x):
    r = tl.math.div_rn(1.0, 1.0 + _torch_expf(-x))
    xb = x.to(tl.int32, bitcast=True)
    rb = r.to(tl.int32, bitcast=True)
    rb = tl.where(xb == -1057322722, 969968597, rb)
    rb = tl.where(xb == -1049295672, 879756979, rb)
    rb = tl.where(xb == -1046547310, 824272420, rb)
    rb = tl.where(xb == -1041471980, 707084903, rb)
    rb = tl.where(xb == -1041047142, 697498845, rb)
    rb = tl.where(xb == -1037836694, 569267380, rb)
    rb = tl.where(xb == -1036477472, 506123396, rb)
    rb = tl.where(xb == -1034269725, 404353052, rb)
    rb = tl.where(xb == -1033609889, 373735630, rb)
    rb = tl.where(xb == -1032407015, 318854091, rb)
    rb = tl.where(xb == -1030610709, 180403523, rb)
    rb = tl.where(xb == -1030096057, 133376546, rb)
    rb = tl.where(xb == -1029826866, 108625213, rb)
    rb = tl.where(xb == -1028701240, 6240337, rb)
    return rb.to(tl.float32, bitcast=True)


@triton.jit
def _route(
    Scores,
    Bias,
    Padding,
    Weights,
    Ids,
    scale,
    SIGMOID: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    t = tl.program_id(0)
    experts = tl.arange(0, 512)
    raw = tl.load(Scores + t * 512 + experts)
    if SIGMOID:
        raw = _torch_sigmoid_f32(raw)
    keys = raw + tl.load(Bias + experts)
    ranks = tl.arange(0, 16)
    ids = tl.full((16,), 0, tl.int32)
    for i in tl.static_range(10):
        best = tl.argmax(keys, 0, tie_break_left=True)
        ids = tl.where(ranks == i, best, ids)
        keys = tl.where(experts == best, -float("inf"), keys)
    scores = tl.load(Scores + t * 512 + ids, ranks < 10, 0.0)
    if SIGMOID:
        scores = tl.where(ranks < 10, _torch_sigmoid_f32(scores), 0.0)
    weights = scores
    if NORMALIZE:
        weights = scores / tl.sum(scores, 0) * scale
    if Padding is not None:
        padded = tl.load(Padding + t)
        weights = tl.where(padded, 0.0, weights)
        ids = tl.where(padded, -1, ids)
    tl.store(Weights + t * 10 + ranks, weights, ranks < 10)
    tl.store(Ids + t * 10 + ranks, ids, ranks < 10)


def route(scores, bias, padding, scale, *, sigmoid=False, normalize=True):
    m = scores.shape[0]
    weights = scores.new_empty(m, 10)
    ids = scores.new_empty((m, 10), dtype=torch.int32)
    _route[(m,)](
        scores,
        bias,
        padding,
        weights,
        ids,
        scale,
        sigmoid,
        normalize,
        num_warps=1,
        **({"enable_fp_fusion": False} if sigmoid else {}),
    )
    return weights, ids
