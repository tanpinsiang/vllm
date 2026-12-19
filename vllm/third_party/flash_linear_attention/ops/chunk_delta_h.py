# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

from typing import Any

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

from .index import prepare_chunk_indices, prepare_chunk_offsets
from .op import exp, exp2
from .utils import FLA_CHUNK_SIZE, use_cdna3_launchers, use_cuda_graph

NUM_WARPS = [2, 4, 8, 16]
# Triton's AMD backend fails to lower this kernel with num_stages=4.
# gfx1250 needs num_stages=1 on top of that: any deeper pipeline corrupts the
# recurrent state and accuracy drops to zero. Root cause not established.
if torch.version.hip:
    from vllm.platforms.rocm import on_gfx950, on_gfx1250

    _CHUNK_DELTA_H_NUM_STAGES = [1] if on_gfx1250() else [2, 3]
    _ON_GFX950 = on_gfx950()
else:
    _CHUNK_DELTA_H_NUM_STAGES = [2, 3, 4]
    _ON_GFX950 = False

# gfx950, K=128/V=64 (Mistral GDP): the recurrence is latency bound (one
# program per sequence, head and V block walks every chunk serially), so a
# narrow V block that spreads the state over more CUs wins while the grid fits
# the GPU; with many sequences the full V block wins. The autotuner keys only
# on (H, K, V, BT) and keeps whatever it picked at its first call (e.g. BV=64
# with 2 stages, ~1.8x slower on 8K-token prompts), so pick per launch. The
# config does not change the arithmetic (bit-exact).
_FWD_H_GFX950_PICKS = ((16, 4), (32, 2))  # (BV, num_warps) by preference


def _fwd_h_gfx950_config(V: int, num_seq_heads: int, device: int) -> dict:
    budget = num_compute_units(device) * 5 // 4
    for bv, nw in _FWD_H_GFX950_PICKS:
        if triton.cdiv(V, bv) * num_seq_heads <= budget:
            return {"BV": bv, "num_warps": nw, "num_stages": 3}
    return {"BV": 64, "num_warps": 4, "num_stages": 3}


def _prune_configs(configs, named_args, **kwargs):
    # Batch invariance: on sm100, num_warps=4 and num_warps=2 use different
    # MMA instructions that round differently. Cold prefills and prefix-cache
    # hits get separate autotune keys, so each could pick a different one.
    if envs.VLLM_BATCH_INVARIANT:
        return [c for c in configs if c.num_warps == 4]
    # With K > 64 the 2-warp BV=64 tile spills the recurrent state to local
    # memory. Benchmarking it on a cold autotune cache reserves about 1.4 GiB
    # of device memory (A100), which memory profiling takes from the KV cache.
    if current_platform.is_cuda() and {**named_args, **kwargs}["K"] > 64:
        return [c for c in configs if not (c.num_warps == 2 and c.kwargs["BV"] == 64)]
    return configs


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_CHECKPOINT": lambda args: args["checkpoint_offsets"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in _CHUNK_DELTA_H_NUM_STAGES
        for BV in [32, 64]
    ],
    key=["H", "K", "V", "BT"],
    prune_configs_by={"early_config_prune": _prune_configs},
    use_cuda_graph=use_cuda_graph,
)
@triton.jit(
    do_not_specialize=["T"],
    do_not_specialize_on_alignment=[
        "cu_seqlens",
        "chunk_offsets",
        "checkpoint_offsets",
    ],
)
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    checkpoint_state,
    checkpoint_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_CHECKPOINT: tl.constexpr,
    USE_EXP2: tl.constexpr,
    XCD_REMAP: tl.constexpr = False,
    PREFETCH_UG: tl.constexpr = False,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    if XCD_REMAP:
        # Workgroups are dealt round-robin over the 8 XCDs by linear id. Put
        # the V blocks of one (sequence, head) on the same XCD so they share
        # its L2 for the w/k tiles they all read. Needs N * H % 8 == 0.
        NV = tl.num_programs(0)
        lin = i_v + NV * i_nh
        i_v = (lin // 8) % NV
        i_nh = (lin // 8 // NV) * 8 + lin % 8
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BV, BK]
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # calculate offset
    # Cast before multiplying: the products overflow int32 for long batches.
    h += (boh * H + i_h).to(tl.int64) * V * K
    v += (bos * H + i_h).to(tl.int64) * V
    k += (bos * Hg + i_h // (H // Hg)).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h).to(tl.int64) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh.to(tl.int64) * V * K
    if STORE_FINAL_STATE:
        ht = ht + i_nh.to(tl.int64) * V * K
    if STORE_CHECKPOINT:
        # The state after o_c tokens is the one entering chunk o_c / BT. Only
        # offsets on a chunk boundary strictly inside the sequence are stored.
        o_c = tl.load(checkpoint_offsets + i_n).to(tl.int32)
        i_c = tl.where((o_c > 0) & (o_c % BT == 0) & (o_c < T), o_c // BT, -1)
        checkpoint_state = checkpoint_state + i_nh.to(tl.int64) * V * K

    # load initial state
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    if USE_INITIAL_STATE:
        p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
        m_h0_1 = m_v[:, None] & m_k1[None, :]
        b_h1 += tl.load(p_h0_1, mask=m_h0_1, other=0.0).to(tl.float32)
        if K > 64:
            p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
            m_h0_2 = m_v[:, None] & m_k2[None, :]
            b_h2 += tl.load(p_h0_2, mask=m_h0_2, other=0.0).to(tl.float32)
        if K > 128:
            p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
            m_h0_3 = m_v[:, None] & m_k3[None, :]
            b_h3 += tl.load(p_h0_3, mask=m_h0_3, other=0.0).to(tl.float32)
        if K > 192:
            p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
            m_h0_4 = m_v[:, None] & m_k4[None, :]
            b_h4 += tl.load(p_h0_4, mask=m_h0_4, other=0.0).to(tl.float32)

    if PREFETCH_UG:
        # u and g are not dot operands, so the pipeliner does not prefetch
        # them; load chunk i_t + 1's tiles while chunk i_t is processed.
        o_tn = tl.arange(0, BT).to(tl.int64)
        m_tn = o_tn < T
        b_u_nx = tl.load(
            v + o_tn[:, None] * stride_v + o_v[None, :],
            mask=m_tn[:, None] & m_v[None, :],
            other=0.0,
        )
        b_g_nx = tl.load(g + bos * H + i_h + o_tn * H, mask=m_tn, other=0.0)
        b_gl_nx = tl.load(
            g + bos * H + (min(BT, T) - 1) * H + i_h, mask=T > 0, other=0.0
        )

    # main recurrence
    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T
        if PREFETCH_UG:
            b_u_cur = b_u_nx
            b_g_cur = b_g_nx
            b_gl_cur = b_gl_nx
            o_tn = o_t + BT
            m_tn = o_tn < T
            b_u_nx = tl.load(
                v + o_tn[:, None] * stride_v + o_v[None, :],
                mask=m_tn[:, None] & m_v[None, :],
                other=0.0,
            )
            b_g_nx = tl.load(g + bos * H + i_h + o_tn * H, mask=m_tn, other=0.0)
            last_nx = min((i_t.to(tl.int64) + 2) * BT, T) - 1
            b_gl_nx = tl.load(g + bos * H + last_nx * H + i_h)
        p_h1 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :]
        m_h1 = m_v[:, None] & m_k1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :]
            m_h2 = m_v[:, None] & m_k2[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_h3 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k3[None, :]
            m_h3 = m_v[:, None] & m_k3[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_h4 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k4[None, :]
            m_h4 = m_v[:, None] & m_k4[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4)
        if STORE_CHECKPOINT:
            if i_t == i_c:
                # From the fp32 accumulator, unlike h.
                p_c = checkpoint_state + o_v[:, None] * K + o_k1[None, :]
                tl.store(p_c, b_h1.to(p_c.dtype.element_ty), mask=m_h1)
                if K > 64:
                    p_c = checkpoint_state + o_v[:, None] * K + o_k2[None, :]
                    tl.store(p_c, b_h2.to(p_c.dtype.element_ty), mask=m_h2)
                if K > 128:
                    p_c = checkpoint_state + o_v[:, None] * K + o_k3[None, :]
                    tl.store(p_c, b_h3.to(p_c.dtype.element_ty), mask=m_h3)
                if K > 192:
                    p_c = checkpoint_state + o_v[:, None] * K + o_k4[None, :]
                    tl.store(p_c, b_h4.to(p_c.dtype.element_ty), mask=m_h4)

        p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        if PREFETCH_UG:
            b_v = b_u_cur - b_v
        else:
            p_v = v + o_t[:, None] * stride_v + o_v[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        if SAVE_NEW_VALUE:
            p_v = v_new + o_t[:, None] * stride_v + o_v[None, :]
            tl.store(
                p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :]
            )

        last_idx = min((i_t.to(tl.int64) + 1) * BT, T) - 1
        if USE_G:
            if PREFETCH_UG:
                b_g_last = b_gl_cur
                b_g = b_g_cur
            else:
                b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
                p_g = g + bos * H + i_h + o_t * H
                b_g = tl.load(p_g, mask=m_t, other=0.0)
            if USE_EXP2:
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
            else:
                b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
                b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            if USE_EXP2:
                b_h1 *= exp2(b_gk_last1)[None, :]
            else:
                b_h1 *= exp(b_gk_last1)[None, :]
            if K > 64:
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_h2 *= exp(b_gk_last2)[None, :]
            if K > 128:
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_h3 *= exp(b_gk_last3)[None, :]
            if K > 192:
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_h4 *= exp(b_gk_last4)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 += tl.trans(tl.dot(b_k, b_v))
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 += tl.trans(tl.dot(b_k, b_v))
    # epilogue
    if STORE_FINAL_STATE:
        p_ht = ht + o_v[:, None] * K + o_k1[None, :]
        m_ht = m_v[:, None] & m_k1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 64:
            p_ht = ht + o_v[:, None] * K + o_k2[None, :]
            m_ht = m_v[:, None] & m_k2[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 128:
            p_ht = ht + o_v[:, None] * K + o_k3[None, :]
            m_ht = m_v[:, None] & m_k3[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 192:
            p_ht = ht + o_v[:, None] * K + o_k4[None, :]
            m_ht = m_v[:, None] & m_k4[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_ht)


# heuristics(autotune(jit)) -> heuristics(jit) for the fixed gfx950 launch
if _ON_GFX950:
    _fwd_h_kernel_gfx950 = triton.heuristics(
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64.values
    )(chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn.fn)


_FWD_H_GFX950_WARM: set[tuple] = set()


def _fwd_h_gfx950_warmup(grid: Any, args: dict, prefetch: bool) -> None:
    # Compile every config the picker can choose at the first call per key,
    # as the stock autotuner did, so later batch shapes do not JIT mid-serving.
    key = (
        args["H"],
        args["K"],
        args["V"],
        args["BT"],
        args["k"].dtype,
        args["h0"] is None,
        args["ht"] is None,
        args["cu_seqlens"] is None,
        prefetch,
    )
    if key in _FWD_H_GFX950_WARM:
        return
    _FWD_H_GFX950_WARM.add(key)
    for bv, nw in (*_FWD_H_GFX950_PICKS, (64, 4)):
        for remap in (False, True):
            _fwd_h_kernel_gfx950.warmup(
                grid=grid,
                **args,
                BV=bv,
                num_warps=nw,
                num_stages=3,
                XCD_REMAP=remap,
                PREFETCH_UG=prefetch,
            )


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = FLA_CHUNK_SIZE,
    save_new_value: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_exp2: bool = False,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    tune_gfx950: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run the chunk-state recurrence.

    Args:
        checkpoint_state: Contiguous `[N, H, V, K]` buffer; row `n` receives
            sequence `n`'s state after `checkpoint_offsets[n]` tokens.
        checkpoint_offsets: `[N]` token offset into each sequence; `0` for
            none. Only multiples of `chunk_size` below the sequence length are
            stored, and other rows are left untouched.

    Returns:
        The per-chunk states, the new values if `save_new_value`, and the final
        state if `output_final_state`.
    """
    # This kernel is slightly different from fla to support Q/K with different head numbers.
    # In fla, Q/K always have the same head number, so Hg is always equal to H.
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, V, K)
    final_state = (
        k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    args = dict(
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        USE_EXP2=use_exp2,
    )
    if use_cdna3_launchers:
        from .cdna3 import chunk_gated_delta_rule_fwd_h_cdna3

        chunk_gated_delta_rule_fwd_h_cdna3(grid, args, num_seq_heads=N * H)
    elif (
        tune_gfx950
        and _ON_GFX950
        and not envs.VLLM_BATCH_INVARIANT
        and (K, V) == (128, 64)
    ):
        prefetch = g is not None
        _fwd_h_gfx950_warmup(grid, args, prefetch)
        _fwd_h_kernel_gfx950[grid](
            **args,
            **_fwd_h_gfx950_config(V, N * H, k.device.index),
            XCD_REMAP=(N * H) % 8 == 0,
            PREFETCH_UG=prefetch,
        )
    else:
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](**args)
    return h, v_new, final_state
