# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill front end in one pass: causal conv1d (width 4) + SiLU, the
Householder expansion and the QK L2 norm.

Replaces `causal_conv1d_fn` -> split -> expand -> l2norm for prefill-only
batches. Each output element is computed with the same operations in the same
order as `_causal_conv1d_fwd_kernel` (bf16 tap products accumulated in fp32,
SiLU, rounding to bf16), and the norm uses the [32, 128] tile, warps and
reduction of `l2norm_fwd_kernel2`, so results are bit-identical. The conv
state update runs as a second small kernel after the main pass (the main pass
reads the old state for each sequence's first tokens).
"""

import torch

from vllm.triton_utils import tl, triton

_MBLOCK = 32
_NUM_WARPS = 4
# (tokens per program, warps) per mode q, k, v. q/k keep the l2norm tile.
LAUNCH = {0: (_MBLOCK, _NUM_WARPS), 1: (_MBLOCK, _NUM_WARPS), 2: (64, _NUM_WARPS)}
_STATE_BLOCK_N = 256


# sizes vary per batch: do not specialize on them (no runtime recompiles)
@triton.jit(do_not_specialize=["N", "T"])
def gdp_conv_prep_kernel(
    x,
    w,
    cs,
    cache_idx,
    has_init,
    qsl,
    dst,
    N,
    T,
    s_xt,
    s_idx,
    s_wd,
    s_ww,
    s_cs_seq,
    s_cs_dim,
    s_cs_tok,
    eps,
    Hs: tl.constexpr,
    U: tl.constexpr,
    D: tl.constexpr,
    CH0: tl.constexpr,
    BD: tl.constexpr,
    MBLOCK: tl.constexpr,
    MODE: tl.constexpr,  # 0: q (norm, last update), 1: k (norm), 2: v
    STATE_LEN: tl.constexpr,
):
    # One program: MBLOCK consecutive tokens x one D-channel group (a head, or
    # a head's update), so the four conv taps reuse the same cache lines and
    # each tap's weights are one row vector.
    i_g = tl.program_id(1)
    t = tl.program_id(0) * MBLOCK + tl.arange(0, MBLOCK)[:, None]
    xmask = t < T
    rindex = tl.arange(0, BD)[None, :]
    cmask = rindex < D
    mask = xmask & cmask
    ch = CH0 + i_g * D + rindex
    if MODE == 0:  # noqa: SIM108
        dst_row = t * Hs + i_g
    else:
        dst_row = (t * U + i_g % U) * Hs + i_g // U
    seq = tl.zeros([MBLOCK, 1], dtype=tl.int32)
    for i in range(1, N):
        seq += (t >= tl.load(qsl + i)).to(tl.int32)
    start = tl.load(qsl + seq, mask=xmask, other=0)
    pos = t - start
    p_x = x + t.to(tl.int64) * s_xt + ch
    acc = tl.zeros([MBLOCK, BD], dtype=tl.float32)
    if tl.min(tl.where(xmask, pos, STATE_LEN)) < STATE_LEN:
        # tile holds one of a sequence's first STATE_LEN tokens: earlier taps
        # come from the conv state (or zeros without an initial state)
        coord = tl.load(cache_idx + seq * s_idx, mask=xmask, other=0).to(tl.int64)
        hi = tl.load(has_init + seq, mask=xmask, other=0).to(tl.int1)
        p_s = cs + coord * s_cs_seq + ch * s_cs_dim
        for j in tl.static_range(4):
            sft = 3 - j
            w_j = tl.load(w + j * s_ww + ch * s_wd, mask=cmask, other=0.0)
            in_seq = (pos - sft) >= 0
            x_j = tl.load(p_x - sft * s_xt, mask=mask & in_seq, other=0.0)
            s_j = tl.load(
                p_s + (STATE_LEN + pos - sft) * s_cs_tok,
                mask=mask & (~in_seq) & hi,
                other=0.0,
            )
            x_j = tl.where(in_seq, x_j, s_j)
            # x * w rounded to the input dtype as in the conv kernel (the fp32
            # product is exact; one hardware RNE convert)
            acc += (x_j.to(tl.float32) * w_j.to(tl.float32)).to(x_j.dtype)
    else:
        for j in tl.static_range(4):
            sft = 3 - j
            w_j = tl.load(w + j * s_ww + ch * s_wd, mask=cmask, other=0.0)
            x_j = tl.load(p_x - sft * s_xt, mask=mask, other=0.0)
            acc += (x_j.to(tl.float32) * w_j.to(tl.float32)).to(x_j.dtype)
    acc = acc / (1 + tl.exp(-acc))
    xb = acc.to(dst.dtype.element_ty)
    dst_off = dst_row.to(tl.int64) * D
    if MODE == 2:
        tl.store(dst + (rindex + dst_off), xb, mask)
    else:
        xs = xb.to(tl.float32)
        square = tl.broadcast_to(xs * xs, [MBLOCK, BD])
        square_sum = tl.sum(tl.where(xmask, square, 0), 1)[:, None]
        rsqrt = tl.rsqrt(square_sum + eps)
        tl.store(dst + (rindex + dst_off), xs * rsqrt, mask)


@triton.jit(do_not_specialize=["dim"])
def gdp_conv_state_kernel(
    x,
    cs,
    cache_idx,
    has_init,
    qsl,
    dim,
    s_xt,
    s_idx,
    s_cs_seq,
    s_cs_dim,
    s_cs_tok,
    STATE_LEN: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Same update as _causal_conv1d_fwd_kernel's chunk_offset == 0 programs.
    idx_seq = tl.program_id(0)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    start = tl.load(qsl + idx_seq)
    seqlen = tl.load(qsl + idx_seq + 1) - start
    if seqlen <= 0:
        return
    coord = tl.load(cache_idx + idx_seq * s_idx).to(tl.int64)
    base = cs + coord * s_cs_seq + idx_feats * s_cs_dim
    x_base = x + start * s_xt + idx_feats
    idx_tok = tl.arange(0, NP2_STATELEN)
    m_f = idx_feats < dim
    m_tgt = (idx_tok < STATE_LEN)[:, None] & m_f[None, :]
    tgt = base[None, :] + (idx_tok * s_cs_tok)[:, None]
    if seqlen >= STATE_LEN:
        last = (seqlen - STATE_LEN) + idx_tok
        mx = (last >= 0)[:, None] & (last < seqlen)[:, None] & m_f[None, :]
        loaded = tl.load(x_base[None, :] + (last * s_xt)[:, None], mx, 0.0)
        tl.debug_barrier()
        tl.store(tgt, loaded, m_tgt)
    else:
        VAL = STATE_LEN - seqlen
        mx = (
            (idx_tok - VAL >= 0)[:, None]
            & (idx_tok - VAL < seqlen)[:, None]
            & m_f[None, :]
        )
        loaded_x = tl.load(x_base[None, :] + ((idx_tok - VAL) * s_xt)[:, None], mx, 0.0)
        if tl.load(has_init + idx_seq).to(tl.int1):
            ms = ((idx_tok + seqlen) < STATE_LEN)[:, None] & m_f[None, :]
            old = tl.load(
                base[None, :] + ((idx_tok + seqlen) * s_cs_tok)[:, None], ms, other=0.0
            )
            tl.debug_barrier()
            new = tl.where(ms, old, loaded_x)
        else:
            new = loaded_x
        tl.store(tgt, new, m_tgt)


def gdp_conv_prep_supported(
    x: torch.Tensor, weight: torch.Tensor, conv_states: torch.Tensor
) -> bool:
    return (
        weight.shape[1] == 4
        and x.stride(-1) == 1
        and x.dtype == conv_states.dtype == weight.dtype
        and conv_states.shape[2] >= 3
    )


def gdp_conv_prep(
    x: torch.Tensor,  # [T, conv_dim] pre-conv q|k|v (token stride free)
    weight: torch.Tensor,  # [conv_dim, 4]
    conv_states: torch.Tensor,  # [slots, conv_dim, >=3] view (as for causal_conv1d_fn)
    cache_indices: torch.Tensor,  # [N]
    has_initial_state: torch.Tensor,  # [N] bool
    query_start_loc: torch.Tensor,  # [N + 1] int32
    num_k_heads: int,
    num_v_heads: int,
    updates: int,
    k_dim: int,
    v_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write normalized token Q, expanded normalized K and expanded V."""
    T = x.shape[0]
    N = query_start_loc.numel() - 1
    Hg, H, U = num_k_heads, num_v_heads, updates
    qe = x.new_empty(T, Hg, k_dim)
    ke = x.new_empty(1, T * U, Hg, k_dim)
    ve = x.new_empty(1, T * U, H, v_dim)
    if T:
        # taps-major weights so each tap's row of channels is one vector load
        w_t = weight.t().contiguous()
        common = (
            x,
            w_t,
            conv_states,
            cache_indices,
            has_initial_state,
            query_start_loc,
        )
        strides = (
            x.stride(0),
            cache_indices.stride(0),
            w_t.stride(1),
            w_t.stride(0),
            conv_states.stride(0),
            conv_states.stride(1),
            conv_states.stride(2),
            eps,
        )
        for dst, groups, Hs, D, ch0, mode in (
            (qe, Hg, Hg, k_dim, 0, 0),
            (ke, Hg * U, Hg, k_dim, Hg * k_dim, 1),
            (ve, H * U, H, v_dim, Hg * k_dim * (1 + U), 2),
        ):
            mblock, nwarps = LAUNCH[mode]
            gdp_conv_prep_kernel[(triton.cdiv(T, mblock), groups)](
                *common,
                dst,
                N,
                T,
                *strides,
                Hs=Hs,
                U=U,
                D=D,
                CH0=ch0,
                BD=triton.next_power_of_2(D),
                MBLOCK=mblock,
                MODE=mode,
                STATE_LEN=3,
                num_warps=nwarps,
            )
        dim = x.shape[1]
        gdp_conv_state_kernel[(N, triton.cdiv(dim, _STATE_BLOCK_N))](
            x,
            conv_states,
            cache_indices,
            has_initial_state,
            query_start_loc,
            dim,
            x.stride(0),
            cache_indices.stride(0),
            conv_states.stride(0),
            conv_states.stride(1),
            conv_states.stride(2),
            STATE_LEN=3,
            NP2_STATELEN=4,
            BLOCK_N=_STATE_BLOCK_N,
        )
    return qe, ke, ve
