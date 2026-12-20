# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm sparse attention over selected BF16, E4M3 or Octave K4V4 [K | V] rows."""

import torch

from vllm import envs
from vllm.model_executor.kernels.linear.mxfp8.rdna import rdna_e4m3_to_float
from vllm.models.mistral.mistral_large5.amd import is_rdna
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX950, GFX1151, GFX1201
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    GROUP_SIZE,
    HEAD_SIZE,
)
from vllm.triton_utils import LOG2E, LOGE2, tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.ops.rocm_octave import LUT, LUT_ONE

_GFX1201 = tl.constexpr(GFX1201)
_BLOCK_H = 16
_BLOCK_N = 32
_D = tl.constexpr(HEAD_SIZE)
_GROUP = tl.constexpr(GROUP_SIZE)
_LN2 = tl.constexpr(LOGE2)
_LUT4_LO = tl.constexpr(int.from_bytes(bytes(LUT[4][8:12]), "little"))
_LUT4_HI = tl.constexpr(int.from_bytes(bytes(LUT[4][12:]), "little"))
_INV_LUT_ONE = tl.constexpr(1.0 / LUT_ONE)


@triton.jit
def _lut4(code):
    mag = tl.where(code < 8, 7 - code, code - 8)
    lut = tl.where(mag < 4, _LUT4_LO, _LUT4_HI)
    centroid = (lut >> (8 * (mag % 4))) & 255
    return tl.where(code < 8, -centroid, centroid)


@triton.jit
def _decode4(base, valid, d):
    packed = tl.load(base + (d // 8 * 4 + d % 4)[None, :], valid[:, None], 0)
    return _lut4((packed >> (4 * (d // 4 % 2))) & 15)


@triton.jit
def _paged_rows(
    pos,
    table,
    request,
    table_stride,
    max_blocks,
    num_blocks,
    page_size,
    block_stride,
    row_stride,
):
    block = pos // page_size
    page = tl.load(
        table + request * table_stride + block,
        (pos >= 0) & (block < max_blocks),
        -1,
    )
    valid = (page >= 0) & (page < num_blocks)
    row = page.to(tl.int64) * block_stride + pos % page_size * row_stride
    return row, valid


@triton.jit
def _read_half(
    cache,
    scale_ptr,
    row,
    cols,
    valid,
    V: tl.constexpr,
    FP8: tl.constexpr,
    K4V4: tl.constexpr,
    FAST_FP8: tl.constexpr = False,
):
    part = _D if V else 0
    addr = cache + row[:, None] + part + cols[None, :]
    if K4V4:
        # Two 128-byte planes followed by a half-precision scale for each.
        base = cache + row
        code = _decode4(base[:, None] + part // 2, valid, cols)
        scales = (base + _D).to(tl.pointer_type(tl.float16))
        scale = tl.load(scales + V, valid, 0).to(tl.float32) * _INV_LUT_ONE
        result = (code * scale[:, None]).to(tl.bfloat16)
    elif FP8:
        q = tl.load(addr, valid[:, None], 0)
        if FAST_FP8:
            x = rdna_e4m3_to_float(q)
        else:
            x = q.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scales = scale_ptr.to(tl.pointer_type(tl.float32)) + row[:, None] // 4
        scales += (2 * _D) // 4 + part // _GROUP
        if cols.shape[0] == _D:
            # Load one scale per group, then broadcast across its 128 columns.
            groups = tl.arange(0, _D // _GROUP)
            scale = tl.load(scales + groups[None, :], valid[:, None], 0.0)
            grouped = tl.reshape(x, (x.shape[0], _D // _GROUP, _GROUP))
            result = tl.reshape((grouped * scale[:, :, None]).to(tl.bfloat16), x.shape)
        else:
            scale = tl.load(scales + cols[None, :] // _GROUP, valid[:, None], 0.0)
            result = (x * scale).to(tl.bfloat16)
    else:
        result = tl.load(addr, valid[:, None], 0)
    return result


@triton.jit(
    do_not_specialize=(
        ["num_rows"] if GFX950 and envs.VLLM_MISTRAL_GFX950_MQA_DYNAMIC_ROWS else []
    )
)
def _sparse_mqa(
    q,
    cache,
    scale_ptr,
    indices,
    counts,
    out,
    max_out,
    lse_out,
    q_token_stride,
    q_head_stride,
    row_stride,
    index_stride,
    out_token_stride,
    out_head_stride,
    num_rows,
    num_heads,
    topk,
    scale_log2,
    table,
    token_to_req,
    table_stride,
    max_blocks,
    page_size,
    block_stride,
    FP8: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RDNA: tl.constexpr,
    FAST_FP8: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split = tl.program_id(2)
    head_mask = heads < num_heads
    cols = tl.arange(0, _D)
    q_rows = q + token * q_token_stride + heads[:, None] * q_head_stride
    if not RDNA:
        query = tl.load(q_rows + cols[None, :], head_mask[:, None], 0)
    max_logit = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    total = tl.full((BLOCK_H,), 0, tl.float32)
    acc = tl.full((BLOCK_H, _D), 0, tl.float32)
    chunk = tl.cdiv(topk, SPLITS * BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, topk)
    if HAS_COUNTS:
        hi = tl.minimum(hi, tl.load(counts + token))
    K4V4: tl.constexpr = table is not None
    if K4V4:
        request = tl.load(token_to_req + token)
    for pos in range(lo, hi, BLOCK_N):
        offs = pos + tl.arange(0, BLOCK_N)
        rows = tl.load(indices + token * index_stride + offs, offs < hi, -1)
        if K4V4:
            row, valid = _paged_rows(
                rows,
                table,
                request,
                table_stride,
                max_blocks,
                num_rows,
                page_size,
                block_stride,
                row_stride,
            )
        else:
            valid = (rows >= 0) & (rows < num_rows)
            row = rows.to(tl.int64) * row_stride
        if RDNA:
            # Tile the head dimension to bound register pressure on wave32.
            dot = tl.zeros((BLOCK_H, BLOCK_N), tl.float32)
            TILE: tl.constexpr = 64 if _GFX1201 and FP8 else 32
            for start in range(0, _D, TILE):
                d = start + tl.arange(0, TILE)
                query = tl.load(q_rows + d[None, :], head_mask[:, None], 0)
                k = _read_half(
                    cache, scale_ptr, row, d, valid, False, FP8, K4V4, FAST_FP8
                )
                dot = tl.dot(query, tl.trans(k), dot)
            logits = dot * scale_log2
        else:
            k = _read_half(cache, scale_ptr, row, cols, valid, False, FP8, K4V4)
            logits = tl.dot(query, tl.trans(k)) * scale_log2
        mask = head_mask[:, None] & valid[None, :]
        logits = tl.where(mask, logits, -float("inf"))
        next_max = tl.maximum(max_logit, tl.max(logits, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        rescale = tl.exp2(max_logit - safe_max)
        probs = tl.where(mask, tl.exp2(logits - safe_max[:, None]), 0.0)
        v = _read_half(cache, scale_ptr, row, cols, valid, True, FP8, K4V4, FAST_FP8)
        acc = acc * rescale[:, None] + tl.dot(probs.to(tl.bfloat16), v)
        total = total * rescale + tl.sum(probs, 1)
        max_logit = next_max

    nonempty = total > 0
    denom = tl.where(nonempty, total, 1.0)
    norm = acc / denom[:, None]
    lse = (max_logit + tl.log2(denom)) * _LN2
    max_logit *= _LN2
    if SPLITS == 1:
        dst = token * out_token_stride + heads[:, None] * out_head_stride
        lse = tl.where(nonempty, lse, float("inf"))
        scalar_dst = token * num_heads + heads
    else:
        scalar_dst = (token * num_heads + heads) * SPLITS + split
        dst = scalar_dst[:, None] * _D
    tl.store(out + dst + cols[None, :], norm, head_mask[:, None])
    tl.store(lse_out + scalar_dst, lse, head_mask)
    tl.store(max_out + scalar_dst, max_logit, head_mask)


@triton.jit
def _merge_splits(
    mid,
    mid_max,
    mid_lse,
    out,
    max_out,
    lse_out,
    num_heads,
    out_token_stride,
    out_head_stride,
    SPLITS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = token * num_heads + head
    splits = tl.arange(0, SPLITS)
    cols = tl.arange(0, _D)
    src = row * SPLITS + splits
    lse = tl.load(mid_lse + src)
    max_lse = tl.max(lse, 0)
    valid = max_lse != -float("inf")
    weights = tl.exp(lse - tl.where(valid, max_lse, 0.0))
    total = tl.sum(weights, 0)
    partial = tl.load(mid + src[:, None] * _D + cols[None, :])
    val = tl.sum(partial * weights[:, None], 0) / tl.where(valid, total, 1.0)
    tl.store(out + token * out_token_stride + head * out_head_stride + cols, val)
    tl.store(max_out + row, tl.max(tl.load(mid_max + src), 0))
    tl.store(lse_out + row, tl.where(valid, max_lse + tl.log(total), float("inf")))


def _run_sparse_mqa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    fp8: bool,
    k4v4_table: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if attn_sink is not None:
        raise NotImplementedError("AMD sparse MQA does not support attention sinks")
    assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.shape[-1] == HEAD_SIZE
    assert q.stride(-1) == 1
    tokens, heads, _ = q.shape
    if k4v4_table is not None:
        assert token_to_req is not None and token_to_req.stride(0) == 1
        assert k4v4_table.stride(1) == 1 and kv.dtype == torch.uint8
        assert kv.ndim == 4 and kv.shape[1] == 1 and kv.shape[3] == HEAD_SIZE + 4
    else:
        assert kv.shape[1:] == (1, FP8_ROW_BYTES if fp8 else 2 * HEAD_SIZE)
        assert kv.dtype == (torch.uint8 if fp8 else torch.bfloat16)
    assert kv.stride(-1) == 1
    assert indices.shape[:2] == (tokens, 1) and indices.stride(-1) == 1
    if topk_length is not None:
        assert topk_length.shape == (tokens,) and topk_length.is_contiguous()
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    assert out.shape == q.shape and out.stride(-1) == 1
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    if tokens == 0:
        return out, max_logits, lse
    topk = indices.shape[-1]
    groups = triton.cdiv(heads, _BLOCK_H)
    fast_fp8 = GFX1151 and fp8
    if num_splits is None:
        # Small wave32 workgroups need multiple resident splits per CU.
        units = num_compute_units(q.device.index)
        if GFX1201 and fp8:
            units *= 16
        target = units * (4 if fast_fp8 else 1) // (tokens * groups)
        target = min(target, topk // 128)
        num_splits = max(s for s in (1, 2, 4, 8, 16) if s <= max(target, 1))
    assert num_splits in (1, 2, 4, 8, 16)
    dst, dst_max, dst_lse = out, max_logits, lse
    if num_splits > 1:
        dst = torch.empty(
            (tokens, heads, num_splits, HEAD_SIZE), dtype=torch.float32, device=q.device
        )
        dst_lse = torch.empty(
            (tokens, heads, num_splits), dtype=torch.float32, device=q.device
        )
        dst_max = torch.empty_like(dst_lse)
    rdna = is_rdna()
    warps = 8 if rdna and not (GFX1201 and fp8) else 4
    if fast_fp8:
        warps = 4 if tokens <= 4 else 2
    _sparse_mqa[(tokens, groups, num_splits)](
        q,
        kv,
        kv,
        indices,
        topk_length,
        dst,
        dst_max,
        dst_lse,
        q.stride(0),
        q.stride(1),
        kv.stride(2) if k4v4_table is not None else kv.stride(0),
        indices.stride(0),
        out.stride(0),
        out.stride(1),
        kv.shape[0],
        heads,
        topk,
        sm_scale * LOG2E,
        k4v4_table,
        token_to_req,
        k4v4_table.stride(0) if k4v4_table is not None else 0,
        k4v4_table.shape[1] if k4v4_table is not None else 0,
        kv.shape[2],
        kv.stride(0),
        FP8=fp8,
        HAS_COUNTS=topk_length is not None,
        SPLITS=num_splits,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=16 if rdna else _BLOCK_N,
        RDNA=rdna,
        FAST_FP8=fast_fp8 or (GFX1201 and fp8),
        num_warps=warps,
        num_stages=1,
        matrix_instr_nonkdim=16,
    )
    if num_splits > 1:
        _merge_splits[(tokens, heads)](
            dst,
            dst_max,
            dst_lse,
            out,
            max_logits,
            lse,
            heads,
            out.stride(0),
            out.stride(1),
            SPLITS=num_splits,
            num_warps=4,
        )
    return out, max_logits, lse


def triton_sparse_mqa_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    *,
    k4v4_table: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        fp8=False,
        k4v4_table=k4v4_table,
        token_to_req=token_to_req,
    )


def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_sparse_mqa(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits, fp8=True
    )
