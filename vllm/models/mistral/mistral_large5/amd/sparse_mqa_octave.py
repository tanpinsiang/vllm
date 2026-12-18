# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MQA over Octave K|V rows, without rotary dimensions."""

import torch
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.models.mistral.common.layer_pattern import get_ml5_layer_specs
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_fp8_cache import HEAD_SIZE
from vllm.models.mistral.mistral_large5.amd.sparse_mqa_triton import (
    _decode4,
    _lut4,
    _paged_rows,
    triton_sparse_mqa_fwd,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.rocm_octave import LUT, LUT_MULT, LUT_ONE, OctaveFormat

# The block kernel stores the first 64 K coordinates at 4 bits even for NoPE.
OCTAVE_FORMATS = {
    "octave_k3v3_compact": OctaveFormat.from_cache_dtype(
        "octave_k3v3_compact", HEAD_SIZE, 0
    ),
    "octave_k4v4": OctaveFormat.from_cache_dtype("octave_k4v4", HEAD_SIZE, 0),
    "octave_k3v4": OctaveFormat.from_cache_dtype("octave_k3v4", HEAD_SIZE, 64),
}

# At most 128 MiB of BF16 K|V for top-2048, independent of context length.
_PREFILL_CHUNK = 64
_D = tl.constexpr(HEAD_SIZE)
_POSITIVE = tl.constexpr(int.from_bytes(bytes(LUT[3][4:]), "little"))
_MIDPOINTS = tl.constexpr(tuple((a + b) / 2 for a, b in zip(LUT[4], LUT[4][1:])))
_LUT_MULT = tl.constexpr(LUT_MULT[4])
_LUT_ONE = tl.constexpr(LUT_ONE)
_INV_LUT_ONE = tl.constexpr(1.0 / LUT_ONE)


def octave_fp8_layers(vllm_config: VllmConfig, config: PreTrainedConfig) -> set[int]:
    """Target decoder blocks whose sparse cache retains FP8 precision."""
    extra = vllm_config.additional_config
    if not isinstance(extra, dict) or "octave_fp8_layers" not in extra:
        return set()
    if vllm_config.cache_config.cache_dtype not in OCTAVE_FORMATS:
        raise ValueError("octave_fp8_layers requires an Octave sparse MQA cache")
    layers = extra["octave_fp8_layers"]
    sparse = {s.layer_idx for s in get_ml5_layer_specs(config) if s.use_sparse}
    if not isinstance(layers, list) or any(
        type(i) is not int or i not in sparse for i in layers
    ):
        raise ValueError(
            f"octave_fp8_layers must list decoder blocks from {sorted(sparse)}"
        )
    return set(layers)


@triton.jit
def _decode3(base, valid, d, DIM: tl.constexpr):
    lo = tl.load(base + (d // 16 * 4 + d % 4)[None, :], valid[:, None], 0)
    hi = tl.load(base + (DIM // 4 + d // 32 * 4 + d % 4)[None, :], valid[:, None], 0)
    code = ((lo >> (2 * (d // 4 % 4))) & 3) | (((hi >> (d // 4 % 8)) & 1) << 2)
    mag = tl.where(code < 4, 3 - code, code - 4)
    centroid = (_POSITIVE >> (8 * mag)) & 255
    return tl.where(code < 4, -centroid, centroid)


@triton.jit
def _store_k4v4(
    key,
    value,
    cache,
    slots,
    signs,
    key_stride,
    value_stride,
    page_size,
    block_stride,
    row_stride,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + token).to(tl.int64)
    if slot < 0:
        return
    dst = cache + slot // page_size * block_stride + slot % page_size * row_stride
    d = tl.arange(0, _D)
    neg = (tl.load(signs + d // 32) >> (d % 32)) & 1
    for part in tl.static_range(2):
        src = value + token * value_stride if part else key + token * key_stride
        x = tl.load(src + d).to(tl.float32)
        x = tl.where(neg != 0, -x, x)
        # Full-head Walsh-Hadamard butterfly in FP32 before code selection.
        for stage in tl.static_range(8):
            bit = 1 << stage
            other = tl.gather(x, d ^ bit, 0)
            x = other + tl.where((d & bit) == 0, x, -x)
        x *= 1.0 / 16
        ss = tl.sum(x * x, 0)
        y = x / tl.maximum(tl.sqrt(ss / _D), 1e-12) * _LUT_MULT
        code = tl.full((_D,), 0, tl.int32)
        for i in tl.static_range(15):
            code += (y > _MIDPOINTS[i]).to(tl.int32)
        dot = tl.sum(x * _lut4(code), 0)
        scale = tl.where(dot > 0, ss / tl.maximum(dot, 1e-30), 0.0) * _LUT_ONE
        tl.store((dst + _D).to(tl.pointer_type(tl.float16)) + part, scale)
        pairs = tl.reshape(code, (_D // 8, 2, 4))
        lo, hi = tl.split(tl.permute(pairs, (0, 2, 1)))
        packed = tl.reshape(lo | (hi << 4), (_D // 2,))
        tl.store(dst + part * (_D // 2) + tl.arange(0, _D // 2), packed)


def write_k4v4_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    signs: torch.Tensor,
) -> None:
    assert key.stride(-1) == value.stride(-1) == slots.stride(0) == 1
    assert cache.shape[-1] == OCTAVE_FORMATS["octave_k4v4"].slot_bytes
    assert cache.stride(-1) == 1
    if slots.numel():
        _store_k4v4[(slots.numel(),)](
            key,
            value,
            cache,
            slots,
            signs,
            key.stride(0),
            value.stride(0),
            cache.shape[2],
            cache.stride(0),
            cache.stride(2),
            num_warps=1,
        )


@triton.jit
def _expand_selected(
    cache,
    table,
    req,
    topk,
    rows,
    indices,
    block_stride,
    row_stride,
    table_stride,
    topk_stride,
    num_blocks,
    max_blocks,
    page_size,
    OFF_V: tl.constexpr,
    OFF_SCALES: tl.constexpr,
    COMPACT: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    pos = tl.load(topk + token * topk_stride + col, col < WIDTH, -1)
    request = tl.load(req + token)
    row, valid = _paged_rows(
        pos,
        table,
        request,
        table_stride,
        max_blocks,
        num_blocks,
        page_size,
        block_stride,
        row_stride,
    )
    src = cache + row
    dst = token * WIDTH + col
    tl.store(indices + dst, tl.where(valid, dst, -1), col < WIDTH)

    d = tl.arange(0, _D)
    scales = (src + OFF_SCALES).to(tl.pointer_type(tl.float16))
    for part in tl.static_range(2):
        base = src[:, None] + part * OFF_V
        if COMPACT:
            centroid = _decode3(base, valid, d, _D)
            scale = tl.load(scales + part, valid, 0)[:, None]
        elif part == 0:
            wide = _decode4(base, valid, d)
            narrow = _decode3(base + 32, valid, tl.maximum(d - 64, 0), _D - 64)
            centroid = tl.where(d[None, :] < 64, wide, narrow)
            scale = tl.load(scales[:, None] + d[None, :] // 64, valid[:, None], 0)
        else:
            centroid = _decode4(base, valid, d)
            scale = tl.load(scales + 4, valid, 0)[:, None]
        tl.store(
            rows + dst[:, None] * (2 * _D) + part * _D + d[None, :],
            centroid * (scale.to(tl.float32) * _INV_LUT_ONE),
            valid[:, None],
        )


def octave_sparse_mqa(
    query: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    req: torch.Tensor,
    topk: torch.Tensor,
    num_decode_tokens: int,
    signs: torch.Tensor,
    fmt: OctaveFormat,
    scale: float,
    output: torch.Tensor,
) -> torch.Tensor:
    """Use logical top-k positions for both native decode and tiled prefill."""
    if not len(query):
        return output
    if fmt == OCTAVE_FORMATS["octave_k4v4"]:
        q = query.clone()
        torch.ops._C.octave_rotate(q, signs, False, False)
        triton_sparse_mqa_fwd(
            q,
            cache,
            topk[:, None],
            scale,
            out=output,
            k4v4_table=table,
            token_to_req=req,
        )
        torch.ops._C.octave_rotate(output, signs, False, True)
        return output

    n = num_decode_tokens
    if n:
        # Both the portable and WMMA kernels support up to eight heads per KV.
        heads = min(query.shape[1], 8)
        splits = max(1, min(64, 1024 // n))
        mid = torch.empty(
            (n, heads, splits, HEAD_SIZE + 4), device=query.device, dtype=torch.float32
        )
        table = table.contiguous()
        for h in range(0, query.shape[1], heads):
            torch.ops._C.octave_decode_sparse(
                output[:n, h : h + heads],
                query[:n, h : h + heads],
                cache,
                table,
                req[:n],
                topk[:n],
                mid,
                signs,
                signs,
                scale,
                splits,
                fmt.kernel_code,
            )
    if n == len(query):
        return output

    q = query[n:].clone()
    torch.ops._C.octave_rotate(q, signs, not fmt.compact, False)
    width = topk.shape[1]
    chunk = min(_PREFILL_CHUNK, len(q))
    rows = torch.empty(
        (chunk * width, 1, 2 * HEAD_SIZE), device=q.device, dtype=q.dtype
    )
    indices = torch.empty((chunk, 1, width), device=q.device, dtype=torch.int32)
    tile = 8
    for i in range(0, len(q), chunk):
        start = n + i
        count = min(chunk, len(q) - i)
        _expand_selected[(count, triton.cdiv(width, tile))](
            cache,
            table,
            req[start:],
            topk[start:],
            rows,
            indices,
            cache.stride(0),
            cache.stride(2),
            table.stride(0),
            topk.stride(0),
            cache.shape[0],
            table.shape[1],
            cache.shape[2],
            OFF_V=fmt.off_v,
            OFF_SCALES=fmt.off_scales,
            COMPACT=fmt.compact,
            WIDTH=width,
            TILE=tile,
        )
        triton_sparse_mqa_fwd(
            q[i : i + count],
            rows,
            indices[:count],
            scale,
            out=output[start : start + count],
        )
    torch.ops._C.octave_rotate(output[n:], signs, False, True)
    return output
