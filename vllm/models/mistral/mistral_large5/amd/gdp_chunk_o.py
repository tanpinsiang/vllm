# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP chunk output: FLA's chunk_fwd_kernel_o evaluated only at the GDN steps
that are read (the last of each token's `U` Householder updates).

GDP expands each token into U GDN steps and q is zero at all but the last, so
two thirds of chunk_fwd_o's rows are discarded. This kernel gathers the read
rows of each 64-step chunk (compact q, one row per token), computes the same
per-element products and sums as chunk_fwd_kernel_o, and writes the token
outputs straight into the [tokens, heads, V] result.
"""

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["T"])
def gdp_chunk_fwd_kernel_o(
    q,  # [tokens, Hg, K] compact
    k,  # [1, steps, Hg, K]
    v,  # [1, steps, H, V] (v_new)
    h,  # [1, NT, H, V, K]
    g,  # [1, steps, H] chunk-local cumsum
    o,  # [tokens, H, V]
    cu_seqlens,  # step offsets (token offsets * U)
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    U: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_t, i_h = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_tg = i_t
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
    )
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int32),
        tl.load(cu_seqlens + i_n + 1).to(tl.int32),
    )
    T = eos - bos
    tok0 = bos // U

    # read steps of this chunk: chunk positions p with (i_t * BT + p) % U == U - 1
    c0 = i_t * BT
    p0 = (U - 1 - c0 % U) % U
    s_q = c0 + p0 + U * tl.arange(0, BQ)
    m_q = (s_q < c0 + BT) & (s_q < T)
    tok = s_q // U

    q += (tok0 * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (tok0 * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    b_o = tl.zeros([BQ, BV], dtype=tl.float32)
    b_A = tl.zeros([BQ, BT], dtype=tl.float32)

    o_t = c0 + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_q = q + tok[:, None] * (Hg * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t[None, :] * (Hg * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        b_q = tl.load(p_q, mask=m_q[:, None] & m_k[None, :], other=0.0)
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_h = tl.load(p_h, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0)
        b_o += tl.dot(b_q, tl.trans(b_h))
        b_A += tl.dot(b_q, b_k)

    g += bos * H + i_h
    b_gq = tl.load(g + s_q * H, mask=m_q, other=0.0)
    b_gk = tl.load(g + o_t * H, mask=m_t, other=0.0)
    b_o = b_o * exp(b_gq)[:, None]
    b_A = b_A * exp(b_gq[:, None] - b_gk[None, :])

    m_A = (s_q[:, None] >= o_t[None, :]) & (m_q[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    p_o = o + tok[:, None] * (H * V) + o_v[None, :]
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v < V)[None, :])


LAUNCH = dict(BQ=64, BK=64, BV=64, num_warps=2, num_stages=2)


def gdp_chunk_fwd_o(
    q: torch.Tensor,  # [tokens, Hg, K]
    k: torch.Tensor,  # [1, steps, Hg, K]
    v: torch.Tensor,  # [1, steps, H, V]
    h: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    out: torch.Tensor,  # [tokens, H, V]
    updates: int,
    chunk_size: int = 64,
) -> torch.Tensor:
    _, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    NT = len(chunk_indices)
    cfg = dict(LAUNCH)
    BV = cfg.pop("BV")

    def grid(meta):
        return (triton.cdiv(V, BV), NT, H)

    gdp_chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        out,
        cu_seqlens,
        chunk_indices,
        scale,
        T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=chunk_size,
        BV=BV,
        U=updates,
        **cfg,
    )
    return out
