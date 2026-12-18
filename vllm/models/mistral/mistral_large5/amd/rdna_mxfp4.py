# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed W4A16 routed experts for Mistral Large 5 on RDNA."""

import torch

from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import (
    _e2m1_to_f32,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _unpack(packed, scales, BN: tl.constexpr, BK: tl.constexpr):
    # E8M0 exponent zero represents the FP32 subnormal 2**-127.
    bits = tl.where(scales == 0, 0x00400000, scales << 23)
    scale = bits.to(tl.float32, bitcast=True)
    scale = tl.reshape(
        tl.broadcast_to(scale[:, :, None], (BN, BK // 32, 16)), (BN, BK // 2)
    )
    lo = _e2m1_to_f32(packed & 15) * scale
    hi = _e2m1_to_f32(packed >> 4) * scale
    return tl.reshape(tl.join(lo, hi), (BN, BK))


@triton.jit(do_not_specialize=["num_routes"])
def _expert_matmul(
    a,
    w,
    scales,
    out,
    route_ids,
    weights,
    sorted_ids,
    expert_ids,
    num_padded,
    num_routes,
    clamp,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    DOWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    block = tl.program_id(0)
    if BM == 1:
        # Decode visits each route directly, without sorting or padding.
        routes = block.to(tl.int64) + tl.arange(0, BM)
        expert = tl.maximum(tl.load(route_ids + block), 0)
    else:
        if block * BM >= tl.load(num_padded):
            return
        routes = tl.load(sorted_ids + block * BM + tl.arange(0, BM)).to(tl.int64)
        expert = tl.load(expert_ids + block)
    live = routes < num_routes
    rows = routes if DOWN else routes // TOPK
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    wr = expert.to(tl.int64) * N + n
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(
            a + rows[:, None] * K + k[None, :],
            live[:, None] & (k[None, :] < K),
            other=0,
        )
        kw = start // 2 + tl.arange(0, BK // 2)
        packed = tl.load(
            w + wr[:, None] * (K // 2) + kw[None, :],
            (n[:, None] < N) & (kw[None, :] < K // 2),
            other=0,
        ).to(tl.int32)
        ks = start // 32 + tl.arange(0, BK // 32)
        s = tl.load(
            scales + wr[:, None] * (K // 32) + ks[None, :],
            (n[:, None] < N) & (ks[None, :] < K // 32),
            other=127,
        ).to(tl.int32)
        tile = _unpack(packed, s, BN, BK)
        if BM == 1:
            acc += tl.sum(tile * x.to(tl.float32), 1)[None, :]
        else:
            acc = tl.dot(x, tl.trans(tile.to(tl.bfloat16)), acc)

    if DOWN:
        weight = tl.load(weights + routes, live, other=0.0)
        valid = tl.load(route_ids + routes, live, other=-1) >= 0
        result = tl.where(valid[:, None], acc * weight[:, None], 0.0)
    else:
        # Match the BF16 gate and clamp rounding in clamped_relu2.
        gate = acc.to(tl.bfloat16).to(tl.float32)
        clamped = (clamp * tldevice.tanh(gate / clamp)).to(tl.bfloat16)
        relu = tl.maximum(clamped.to(tl.float32), 0.0)
        result = relu * relu
    tl.store(
        out + routes[:, None] * N + n[None, :], result, live[:, None] & (n[None, :] < N)
    )


def rdna_mxfp4_experts(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
) -> torch.Tensor:
    tokens, hidden = x.shape
    if not tokens:
        return torch.empty_like(x)
    topk = topk_ids.shape[1]
    routes = tokens * topk
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if tokens <= 16:
        bm, bn, bk = 1, 16, 128
        sorted_ids = expert_ids = num_padded = None
        blocks = routes
    else:
        bm, bn, bk = 16, 64, 64
        sorted_ids, expert_ids, num_padded = moe_align_block_size(
            topk_ids.clamp_min(0), bm, w1.shape[0], pad_sorted_ids=True
        )
        blocks = expert_ids.numel()

    def matmul(a, w, scales, down):
        n = w.shape[1]
        dtype = torch.float32 if down else x.dtype
        out = torch.empty((routes, n), device=x.device, dtype=dtype)
        _expert_matmul[(blocks, triton.cdiv(n, bn))](
            a,
            w,
            scales,
            out,
            topk_ids,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_padded,
            routes,
            clamp_scale,
            n,
            a.shape[1],
            topk,
            down,
            bm,
            bn,
            bk,
            num_warps=4,
        )
        return out

    act = matmul(x.contiguous(), w1, s1, False)
    down = matmul(act, w2, s2, True)
    return down.view(tokens, topk, hidden).sum(dim=1).to(x.dtype)
