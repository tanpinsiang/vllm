# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed W4A16 routed experts for Mistral Large 5 on RDNA."""

import functools

import torch

from vllm import envs
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import (
    _e2m1_to_f32,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.models.mistral.mistral_large5.amd import rdna_decode
from vllm.models.mistral.mistral_large5.amd.rdna_decode import (
    GFX1151,
    GFX1201,
    MAX_DECODE_TOKENS,
    RDNA4,
)
from vllm.triton_utils import tl, tldevice, triton


@functools.cache
def _flydsl_decode():
    if not (GFX1151 or GFX1201):
        return None
    try:
        from vllm.models.mistral.mistral_large5.amd.rdna_mxfp4_flydsl import (
            flydsl_decode_matmul,
        )
    except ImportError:
        return None
    return flydsl_decode_matmul


@functools.cache
def _flydsl_prefill():
    if not GFX1151:
        return None
    try:
        from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4_prefill
    except ImportError:
        return None
    return rdna_mxfp4_prefill


@functools.cache
def _flydsl_prefill_sorted():
    try:
        from .rdna_mxfp4_prefill_sorted import flydsl_prefill_sorted_experts
    except ImportError:
        return None
    return flydsl_prefill_sorted_experts


@triton.jit
def _scale(scales):
    # E8M0 exponent zero represents the FP32 subnormal 2**-127.
    bits = tl.where(scales == 0, 0x00400000, scales << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _perm(hi, lo, selectors):
    return tl.inline_asm_elementwise(
        "v_perm_b32 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[hi, lo, selectors],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _unpack(packed, scales, BN: tl.constexpr, BK: tl.constexpr, USE_PERM: tl.constexpr):
    scale = _scale(scales)
    scale = tl.reshape(
        tl.broadcast_to(scale[:, :, None], (BN, BK // 32, 16)), (BN, BK // 2)
    )
    if USE_PERM:
        # Spread both nibbles into the low bits of separate halfwords.
        pair = packed * 0x1001
        mag = pair & 0x00070007
        hi = _perm(0x40404040, 0x3F3F3F00, mag)
        lo = _perm(0xC0804000, 0xC0800000, mag)
        bits = _perm(hi, lo, 0x06020400) | ((pair & 0x00080008) << 12)
        even = (bits << 16).to(tl.float32, bitcast=True)
        odd = (bits & 0xFFFF0000).to(tl.float32, bitcast=True)
    else:
        even = _e2m1_to_f32(packed & 15)
        odd = _e2m1_to_f32(packed >> 4)
    return tl.reshape(tl.join(even * scale, odd * scale), (BN, BK))


@triton.jit
def _dot4(q, x, HIGH: tl.constexpr):
    # Four E2M1 magnitudes index the high and low BF16 bytes of
    # [0, .5, 1, 1.5, 2, 3, 4, 6] in parallel.
    mag = ((q >> 4) if HIGH else q) & 0x07070707
    sign = (q if HIGH else (q << 4)) & 0x80808080
    hi = _perm(0x40404040, 0x3F3F3F00, mag) | sign
    lo = _perm(0xC0804000, 0xC0800000, mag)
    acc = tl.full(q.shape, 0.0, tl.float32)
    for i in tl.static_range(4):
        # Selector 0x0c supplies zero for the low two FP32 bytes.
        bits = _perm(hi, lo, 0x04000C0C + i * 0x01010000)
        a = (x[i] & 0xFFFF0000) if HIGH else (x[i] << 16)
        activation = a.to(tl.float32, bitcast=True)
        acc += bits.to(tl.float32, bitcast=True) * activation[None, :]
    return acc


@triton.jit
def _activate(acc, clamp):
    # Match the BF16 gate and clamp rounding in clamped_relu2.
    gate = acc.to(tl.bfloat16).to(tl.float32)
    clamped = (clamp * tldevice.tanh(gate / clamp)).to(tl.bfloat16)
    relu = tl.maximum(clamped.to(tl.float32), 0.0)
    return relu * relu


@triton.jit
def _expert_gemv(
    a,
    w,
    scales,
    out,
    route_ids,
    weights,
    clamp,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    DOWN: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    slot = tl.program_id(1)
    expert = tl.load(route_ids + slot)
    dst = out + slot * N + n
    if expert < 0:
        tl.store(dst, 0.0, n < N)
        return

    row = slot if DOWN else slot // TOPK
    wr = expert.to(tl.int64) * N + n
    a32 = a.to(tl.pointer_type(tl.uint32)) + row * (K // 2)
    w32 = w.to(tl.pointer_type(tl.uint32)) + wr[:, None] * (K // 8)
    acc = tl.zeros((BN, BK // 32), tl.float32)
    for start in range(0, K, BK):
        # Each packed weight word corresponds to four consecutive BF16 pairs.
        k = start // 2 + tl.arange(0, BK // 2)
        x = tl.load(a32 + k, k < K // 2, other=0)
        even, odd = tl.split(tl.reshape(x, (BK // 8, 2, 2)))
        x0, x2 = tl.split(even)
        x1, x3 = tl.split(odd)
        pairs = (x0, x1, x2, x3)
        kw = start // 8 + tl.arange(0, BK // 8)
        q = tl.load(
            w32 + kw[None, :], (n[:, None] < N) & (kw[None, :] < K // 8), other=0
        )
        ks = start // 32 + tl.arange(0, BK // 32)
        s = tl.load(
            scales + wr[:, None] * (K // 32) + ks[None, :],
            (n[:, None] < N) & (ks[None, :] < K // 32),
            other=127,
        ).to(tl.int32)
        partial = _dot4(q, pairs, False) + _dot4(q, pairs, True)
        groups = tl.sum(tl.reshape(partial, (BN, BK // 32, 4)), 2)
        acc += groups * _scale(s)

    proj = tl.sum(acc, 1)
    result = proj * tl.load(weights + slot) if DOWN else _activate(proj, clamp)
    tl.store(dst, result, n < N)


@triton.jit
def _group_routes(Ids, Groups, routes, BLOCK: tl.constexpr):
    # Stable rank sort for short decode batches. Only the first route of
    # each expert carries a nonzero count. Keep original slots for scatter.
    slot = tl.program_id(0)
    expert = tl.load(Ids + slot)
    offsets = tl.arange(0, BLOCK)
    ids = tl.load(Ids + offsets, offsets < routes, 512)
    same = ids == expert
    earlier = same & (offsets < slot)
    rank = tl.sum(((ids < expert) | earlier).to(tl.int32), 0)
    count = tl.sum(same.to(tl.int32), 0)
    first = tl.min(tl.where(same, offsets, BLOCK), 0)
    tl.store(Groups + 2 * rank, (expert << 16) | tl.where(slot == first, count, 0))
    tl.store(Groups + 2 * rank + 1, slot)


def _decode_matmul(
    a,
    w,
    scales,
    out,
    ids,
    weights,
    clamp,
    down,
    *,
    groups=None,
    use_flydsl: bool = True,
):
    if (
        use_flydsl
        and (not GFX1201 or ids.shape[0] <= 4 or groups is not None)
        and (fn := _flydsl_decode()) is not None
        and fn(a, w, scales, out, ids, weights, clamp, down, groups)
    ):
        return
    k, n = a.shape[1], w.shape[1]
    # Read the full 2 KiB Nano down-projection row in one tile.
    if down and k >= 1024:
        bk = min(triton.next_power_of_2(k), 4096)
        bn, warps = 1, 2 if bk == 4096 else 1
    elif RDNA4 and not down and k == 768:
        bn, bk, warps = 2, 1024, 1
    else:
        bn, bk, warps = 4, 256, 1
    _expert_gemv[(triton.cdiv(n, bn), ids.numel())](
        a,
        w,
        scales,
        out,
        ids,
        weights,
        clamp,
        n,
        k,
        ids.shape[1],
        down,
        bn,
        bk,
        num_warps=warps,
    )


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
    N_FIRST: tl.constexpr,
    SCALED: tl.constexpr,
    ROTATE: tl.constexpr,
):
    # Neighboring N tiles share the same gathered activation rows.
    block = tl.program_id(1 if N_FIRST else 0)
    if block * BM >= tl.load(num_padded):
        return
    routes = tl.load(sorted_ids + block * BM + tl.arange(0, BM)).to(tl.int64)
    expert = tl.load(expert_ids + block)
    live = routes < num_routes
    rows = routes if DOWN else routes // TOPK
    n = tl.program_id(0 if N_FIRST else 1) * BN + tl.arange(0, BN)
    wr = expert.to(tl.int64) * N + n
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(0, K, BK):
        start = i
        if ROTATE:
            group = tl.program_id(0) * BN // 128
            start = (start + group * 256) % K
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
        )
        ks = start // 32 + tl.arange(0, BK // 32)
        s = tl.load(
            scales + wr[:, None] * (K // 32) + ks[None, :],
            (n[:, None] < N) & (ks[None, :] < K // 32),
            other=127,
        )
        if SCALED:
            acc = tl.dot_scaled(x, None, "bf16", tl.trans(packed), s, "e2m1", acc)
        else:
            tile = _unpack(packed.to(tl.int32), s.to(tl.int32), BN, BK, N_FIRST)
            acc = tl.dot(x, tl.trans(tile.to(tl.bfloat16)), acc)

    if DOWN:
        weight = tl.load(weights + routes, live, other=0.0)
        valid = tl.load(route_ids + routes, live, other=-1) >= 0
        result = tl.where(valid[:, None], acc * weight[:, None], 0.0)
    else:
        result = _activate(acc, clamp)
    tl.store(
        out + routes[:, None] * N + n[None, :], result, live[:, None] & (n[None, :] < N)
    )


@triton.jit
def _sum_top10(Down, Out, H: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = Down + t * 10 * H + col
    # Match torch.sum's four FP32 partial sums before the final BF16 store.
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(4):
        partial = tl.load(src + i * H) + tl.load(src + (i + 4) * H)
        if i < 2:
            partial += tl.load(src + (i + 8) * H)
        acc += partial
    tl.store(Out + t * H + col, acc)


def reduce_experts(down, x, topk, output, fuse):
    tokens, hidden = x.shape
    if fuse and topk == 10 and hidden == 768:
        if output is None:
            output = x.new_empty(x.shape)
        if output.is_contiguous() and output.dtype == x.dtype:
            block = 32 if GFX1151 or GFX1201 else 64
            _sum_top10[(hidden // block, tokens)](
                down, output, hidden, block, num_warps=1
            )
            return output
    result = down.view(tokens, topk, hidden).sum(dim=1).to(x.dtype)
    return result if output is None else output.copy_(result)


@functools.cache
def _gfx1201_prefill():
    try:
        from . import gfx1201_experts
    except ImportError:
        return None
    return gfx1201_experts


@functools.cache
def _gfx1201_compact_prefill():
    try:
        from .gfx1201_experts_v7 import compact_prefill
    except ImportError:
        return None
    return compact_prefill


def rdna_mxfp4_experts(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
    *,
    output: torch.Tensor | None = None,
    decode_w2: tuple[torch.Tensor, torch.Tensor] | None = None,
    w2_k_major: bool = False,
) -> torch.Tensor:
    tokens, hidden = x.shape
    if not tokens:
        return torch.empty_like(x) if output is None else output
    topk = topk_ids.shape[1]
    routes = tokens * topk
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if GFX1151 and tokens <= 48 and decode_w2 is not None:
        from .rdna_mxfp4_zskip_gfx1151 import rdna_mxfp4_experts_zskip_gfx1151

        return rdna_mxfp4_experts_zskip_gfx1151(
            x, w1, s1, *decode_w2, topk_ids, topk_weights, clamp_scale, output=output
        )
    if GFX1201 and w2_k_major:
        from .rdna_mxfp4_zskip_gfx1201 import rdna_mxfp4_experts_zskip_gfx1201

        return rdna_mxfp4_experts_zskip_gfx1201(
            x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale, output=output
        )
    nano_shape = (topk, hidden, w1.shape[0]) == (10, 768, 512)
    width = w1.shape[1]
    nano = GFX1201 and nano_shape and width in (2048, 4096)
    if (
        nano
        and width == 2048
        and (rdna_decode.INVARIANT or tokens >= 5)
        and tokens <= MAX_DECODE_TOKENS
        and clamp_scale > 0
        and x.dtype == torch.bfloat16
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and w2.shape == (512, hidden, width // 2)
        and w1.shape[2] == hidden // 2
        and s1.shape == (512, width, hidden // 32)
        and s2.shape == (512, hidden, width // 32)
        and all(t.dtype == torch.uint8 and t.is_contiguous() for t in (w1, s1, w2, s2))
        and _flydsl_decode() is not None
    ):
        from .rdna_mxfp4_wmma import grouped_wmma

        down = grouped_wmma(x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale)
        return reduce_experts(down, x, topk, output, True)

    if GFX1151 and 5 <= tokens <= 48 and _flydsl_decode() is not None:
        from .rdna_mxfp4_flydsl_gfx1151 import (
            rdna_mxfp4_experts_gfx1151_batch,
            supports_gfx1151_batch_moe,
        )

        if (
            output is None
            or (
                output.dtype == x.dtype
                and output.is_contiguous()
                and output.numel() == x.numel()
            )
        ) and supports_gfx1151_batch_moe(
            x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale
        ):
            return rdna_mxfp4_experts_gfx1151_batch(
                x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale, output=output
            )

    min_rows = 4 if width == 2048 else 3
    groups = None
    if (
        (
            (GFX1151 and nano_shape and width == 4096 and 2 <= tokens <= 48)
            or (nano and min_rows <= tokens <= MAX_DECODE_TOKENS)
        )
        and topk_ids.dtype == torch.int32
        and _flydsl_decode() is not None
    ):
        groups = topk_ids.new_empty((routes, 2))
        _group_routes[(routes,)](
            topk_ids, groups, routes, triton.next_power_of_2(routes), num_warps=1
        )
    decode = tokens <= 16 or groups is not None
    prefill = None
    if not decode:
        bm, bn, bk = 16, 64, 64
        if GFX1151:
            if routes >= 32 * w1.shape[0]:
                bm = 64
            elif routes >= 16 * w1.shape[0]:
                bm = 32
            if tokens >= 49 and clamp_scale > 0:
                prefill = _flydsl_prefill()
                if prefill is not None:
                    n = w1.shape[1]
                    tile = prefill.flydsl_prefill_block_size(n, hidden, w2.shape[1], n)
                    if tile is None:
                        prefill = None
                    else:
                        bm = tile
        elif nano and width == 2048 and tokens >= 2048:
            bm, bn, bk = 64, 128, 64
        elif nano:
            bn, bk = (16 if tokens <= 512 else 64), 128
        if (
            nano
            and width == 2048
            and (rdna_decode.INVARIANT or tokens >= 64)
            and w1.shape == (512, 2048, 384)
            and s1.shape == (512, 2048, 24)
            and w2.shape == (512, 768, 1024)
            and s2.shape == (512, 768, 64)
            and x.dtype == torch.bfloat16
            and clamp_scale > 0
        ):
            prefill = _gfx1201_prefill()
            if prefill is not None:
                bm = 64
                if (
                    64 < tokens <= 4096
                    and envs.VLLM_ROCM_ML5_GFX1201_DENSE_PREFILL
                    and not rdna_decode.INVARIANT
                    and not envs.VLLM_BATCH_INVARIANT
                    and (compact := _gfx1201_compact_prefill()) is not None
                ):
                    result = compact(
                        x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale, output
                    )
                    if result is not None:
                        return result
        if (
            GFX1151
            and tokens >= 2560
            and envs.VLLM_ROCM_RDNA_SORTED_PREFILL
            and prefill is not None
            and nano_shape
            and width == 4096
            and (sorted_prefill := _flydsl_prefill_sorted()) is not None
        ):
            result = sorted_prefill(
                x, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale, output
            )
            if result is not None:
                return result
        sorted_ids, expert_ids, num_padded = moe_align_block_size(
            topk_ids.clamp_min(0), bm, w1.shape[0], pad_sorted_ids=True
        )
        blocks = expert_ids.numel()

    def matmul(a, w, scales, down):
        n = w.shape[1]
        dtype = torch.float32 if down else x.dtype
        out = torch.empty((routes, n), device=x.device, dtype=dtype)
        if decode:
            _decode_matmul(
                a,
                w,
                scales,
                out,
                topk_ids,
                topk_weights,
                clamp_scale,
                down,
                groups=groups,
            )
            return out
        if prefill is not None and prefill.flydsl_prefill_matmul(
            a,
            w,
            scales,
            out,
            topk_ids,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_padded,
            clamp_scale,
            down,
        ):
            return out
        n_tiles = triton.cdiv(n, bn)
        n_first = (GFX1151 or nano) and blocks <= 65535
        grid = (n_tiles, blocks) if n_first else (blocks, n_tiles)
        _expert_matmul[grid](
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
            n_first,
            nano,
            rdna_decode.INVARIANT and nano and width == 2048 and down,
            num_warps=min(4, bn // 16),
        )
        return out

    act = matmul(x.contiguous(), w1, s1, False)
    down = matmul(act, w2, s2, True)
    if prefill is not None and topk == 10 and x.dtype == torch.bfloat16:
        if output is None:
            output = torch.empty_like(x) if GFX1201 else x.new_empty(x.shape)
        fits = output.numel() >= x.numel() if GFX1151 else output.shape == x.shape
        if fits and prefill.flydsl_sum_top10(down, tokens, hidden, output):
            return output
    return reduce_experts(down, x, topk, output, (GFX1151 or GFX1201) and decode)
