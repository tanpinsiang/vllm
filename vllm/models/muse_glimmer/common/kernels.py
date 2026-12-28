# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels for the Muse Glimmer text decoder."""

from functools import cache

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _apply_gate_kernel(
    X,
    Gate,
    Out,
    stride,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    gate = tl.load(Gate + row * stride + col, mask, other=0)
    idx = row * width + col
    value = tl.load(X + idx, mask, other=0)
    # Match the rounding of torch.sigmoid on the packed gate.
    weight = tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Out + idx, value * weight, mask)


def apply_packed_gate(
    x: torch.Tensor, gate: torch.Tensor, *, inplace: bool = False
) -> torch.Tensor:
    """Read the strided gate directly from the packed QKVG projection."""
    if (
        not x.is_contiguous()
        or gate.stride(-1) != 1
        or x.dtype != torch.bfloat16
        or gate.dtype != x.dtype
    ):
        weight = torch.sigmoid(gate)
        return x.mul_(weight) if inplace else weight * x
    n, width = x.shape
    out = x if inplace else torch.empty_like(x)
    if n:
        block = 1024
        _apply_gate_kernel[(n, triton.cdiv(width, block))](
            x,
            gate,
            out,
            gate.stride(0),
            width,
            block,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return out


@triton.jit(do_not_specialize=["num_tokens", "num_slots"])
def _weightless_qk_norm_rope_kernel(
    qkv,
    positions,
    cos_sin_cache,
    q,
    k,
    num_tokens,
    qkv_stride,
    position_stride,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    eps: tl.constexpr,
    q_scale: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
    key_cache=None,
    value_cache=None,
    slots=None,
    num_slots=0,
    PAGE: tl.constexpr = 0,
    KS0: tl.constexpr = 0,
    KS1: tl.constexpr = 0,
    KS2: tl.constexpr = 0,
    VS0: tl.constexpr = 0,
    VS1: tl.constexpr = 0,
    VS2: tl.constexpr = 0,
    WRITE_K: tl.constexpr = True,
):
    # Each program handles the same head across a block of tokens.
    tokens = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1)
    cols = tl.arange(0, 64)
    active = tokens < num_tokens
    rows = tokens.to(tl.int64)
    src = qkv + rows[:, None] * qkv_stride + head * 128 + cols[None, :]
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(src, active[:, None], 0.0).to(tl.float32)
    y = tl.load(src + 64, active[:, None], 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x + y * y, axis=1) / 128 + eps)
    # Keep both BF16 rounding points in the unfused norm and query scale.
    x = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    y = (y * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    if head < num_q_heads:
        x = (x * q_scale).to(tl.bfloat16).to(tl.float32)
        y = (y * q_scale).to(tl.bfloat16).to(tl.float32)
        dst = q + (rows * num_q_heads + head)[:, None] * 128 + cols[None, :]
    else:
        row = rows * num_kv_heads + head - num_q_heads
        dst = k + row[:, None] * 128 + cols[None, :]

    if cos_sin_cache is not None:
        pos = tl.load(positions + rows * position_stride, active, 0).to(tl.int64)
        angles = cos_sin_cache + pos[:, None] * 128 + cols[None, :]
        cos = tl.load(angles).to(tl.float32)
        sin = tl.load(angles + 64).to(tl.float32)
        x, y = x * cos - y * sin, y * cos + x * sin

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    if head < num_q_heads or WRITE_K:
        tl.store(dst, x, active[:, None])
        tl.store(dst + 64, y, active[:, None])
    if slots is not None and head >= num_q_heads:
        slot = tl.load(slots + rows, active & (tokens < num_slots), -1).to(tl.int64)
        kv_head = head - num_q_heads
        block = slot // PAGE
        offset = slot % PAGE
        cache_col = cols[None, :]
        mask = (slot >= 0)[:, None]
        k_at = (block * KS0 + offset * KS1 + kv_head * KS2)[:, None] + cache_col
        v_at = (block * VS0 + offset * VS1 + kv_head * VS2)[:, None] + cache_col
        v_src = src + num_kv_heads * 128
        vx = tl.load(v_src, mask, 0)
        vy = tl.load(v_src + 64, mask, 0)
        tl.store(key_cache + k_at, x, mask)
        tl.store(key_cache + k_at + 64, y, mask)
        tl.store(value_cache + v_at, vx, mask)
        tl.store(value_cache + v_at + 64, vy, mask)


def fused_weightless_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize packed BF16 Q/K with 128-wide heads, scale Q and apply NeoX RoPE."""
    n = qkv.shape[0]
    q = qkv.new_empty((n, num_q_heads * 128))
    k = qkv.new_empty((n, num_kv_heads * 128))
    if n == 0:
        return q, k
    block = 8
    grid = (triton.cdiv(n, block), num_q_heads + num_kv_heads)
    _weightless_qk_norm_rope_kernel[grid](
        qkv,
        positions,
        cos_sin_cache,
        q,
        k,
        n,
        qkv.stride(0),
        positions.stride(0),
        num_q_heads,
        num_kv_heads,
        eps,
        q_scale,
        block,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return q, k


def weightless_qk_rope_cache(
    qkv,
    positions,
    cos_sin_cache,
    num_q_heads,
    num_kv_heads,
    eps,
    q_scale,
    key_cache,
    value_cache,
    slots,
    *,
    write_key=True,
):
    """Normalize packed Q/K and scatter the rounded K and unchanged V."""
    n = qkv.shape[0]
    q = qkv.new_empty((n, num_q_heads * 128))
    k = qkv.new_empty((n, num_kv_heads * 128))
    if n:
        block = 8
        _weightless_qk_norm_rope_kernel[
            (triton.cdiv(n, block), num_q_heads + num_kv_heads)
        ](
            qkv,
            positions,
            cos_sin_cache,
            q,
            k,
            n,
            qkv.stride(0),
            positions.stride(0),
            num_q_heads,
            num_kv_heads,
            eps,
            q_scale,
            block,
            False,
            key_cache,
            value_cache,
            slots,
            slots.numel(),
            key_cache.shape[1],
            *key_cache.stride()[:3],
            *value_cache.stride()[:3],
            write_key,
        )
    return q, k


def _glimmer_qk_cache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.attention.attention import get_attention_context

    _, layer, cache, slots = get_attention_context(layer_name)
    args = (qkv, positions, cos_sin_cache, num_q_heads, num_kv_heads, eps, q_scale)
    if slots is None:
        return fused_weightless_qk_norm_rope(*args)
    key, value = layer.impl._split_kv_cache(cache, use_typed=True)
    return weightless_qk_rope_cache(*args, key, value, slots)


def _glimmer_qk_cache_fake(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        qkv.new_empty((qkv.shape[0], num_q_heads * 128)),
        qkv.new_empty((qkv.shape[0], num_kv_heads * 128)),
    )


direct_register_custom_op(
    op_name="glimmer_qk_cache",
    op_func=_glimmer_qk_cache,
    fake_impl=_glimmer_qk_cache_fake,
)


def _rdna_target_qk_cache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
    layer_name: str,
) -> torch.Tensor:
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.models.muse_glimmer.amd.target_qknorm_rope_kv_flydsl import insert

    if num_q_heads != 16 * num_kv_heads:
        raise ValueError("RDNA Glimmer target requires 16 queries per KV head")
    _, _, kv, slots = get_attention_context(layer_name)
    return insert(qkv, positions, cos_sin_cache, num_q_heads, eps, q_scale, slots, kv)


def _rdna_target_qk_cache_fake(
    qkv, positions, cos_sin_cache, num_q_heads, num_kv_heads, eps, q_scale, layer_name
):
    return qkv.new_empty(qkv.shape[0], num_q_heads * 128)


direct_register_custom_op(
    op_name="glimmer_rdna_target_qk_cache",
    op_func=_rdna_target_qk_cache,
    fake_impl=_rdna_target_qk_cache_fake,
)


@cache
def _bf16_soft_cap_table(
    device: torch.device, scale: float, cap: float
) -> torch.Tensor:
    # The 128 KiB table preserves all four BF16 rounding steps, including tanh.
    bits = torch.arange(1 << 16, device=device, dtype=torch.int32)
    values = bits.to(torch.int16).view(torch.bfloat16)
    return cap * torch.tanh((values * scale) / cap)


@triton.jit(do_not_specialize=["n"])
def _soft_cap_kernel(x, table, out, n, BLOCK: tl.constexpr, launch_pdl: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    values = tl.load(x + offsets, offsets < n, other=0)
    index = values.to(tl.uint16, bitcast=True).to(tl.int32)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out + offsets, tl.load(table + index), offsets < n)


def scale_and_soft_cap(
    logits: torch.Tensor, scale: float, cap: float | None
) -> torch.Tensor:
    """Apply the model's output scale before soft-capping the logits."""
    if cap is None:
        return logits * scale
    if (
        HAS_TRITON
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.is_contiguous()
        and logits.numel() > 0
    ):
        table = _bf16_soft_cap_table(logits.device, scale, cap)
        out = torch.empty_like(logits)
        block = 2048
        _soft_cap_kernel[(triton.cdiv(logits.numel(), block),)](
            logits,
            table,
            out,
            logits.numel(),
            block,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
        return out
    return cap * torch.tanh((logits * scale) / cap)


@triton.jit
def _sandwich_norm_kernel(
    X,
    Residual,
    Post,
    Pre,
    Y,
    ResidualOut,
    x_stride,
    residual_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    POST_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    row = tl.program_id(0).to(tl.int64)
    idx = row * WIDTH + col
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * x_stride + col, mask, other=0.0).to(tl.float32)
    r = tl.load(Residual + row * residual_stride + col, mask, other=0.0).to(tl.float32)
    post = tl.load(Post + col, mask, other=0.0).to(tl.float32) + 1.0
    pre = tl.load(Pre + col, mask, other=0.0).to(tl.float32) + 1.0
    scale = tl.rsqrt(tl.sum(x * x, 0) / WIDTH + POST_EPS)
    # Keep the sum in FP32 for the next norm. Both stores round to BF16.
    value = x * scale * post + r
    tl.store(ResidualOut + idx, value, mask)
    scale = tl.rsqrt(tl.sum(value * value, 0) / WIDTH + PRE_EPS)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Y + idx, value * scale * pre, mask)


def fused_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x.shape
    assert 0 < width <= 8192 and x.shape == residual.shape
    assert x.stride(-1) == residual.stride(-1) == 1
    assert post_weight.shape == pre_weight.shape == (width,)
    assert post_weight.stride(0) == pre_weight.stride(0) == 1
    y = x.new_empty((rows, width))
    out = torch.empty_like(y)
    if rows:
        _sandwich_norm_kernel[(rows,)](
            x,
            residual,
            post_weight,
            pre_weight,
            y,
            out,
            x.stride(0),
            residual.stride(0),
            width,
            triton.next_power_of_2(width),
            post_eps,
            pre_eps,
            num_warps=4,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return y, out


@triton.jit
def _boundary_inv_rms(
    x,
    EPS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    THREADS: tl.constexpr,
    WAVE: tl.constexpr,
):
    # ATen's contiguous float mean (Reduce.cuh) uses four accumulators
    # per thread. Match its serial vector sums and then its shuffle order.
    parts = (x * x,)
    for i in tl.static_range(tl.constexpr((BLOCK // (4 * THREADS)).bit_length() - 1)):
        halves = ()
        for j in tl.static_range(len(parts)):
            halves += tl.split(tl.trans(tl.reshape(parts[j], (2, BLOCK >> (i + 1)))))
        parts = halves
    acc = parts[0]  # ty: ignore[index-out-of-bounds]
    for k in tl.static_range(1, tl.cdiv(WIDTH, 4 * THREADS)):
        acc += parts[k]
    ac, bd = tl.split(tl.reshape(acc, (THREADS, 2, 2)))
    a, c = tl.split(ac)
    b, d = tl.split(bd)
    sums = a + b + c + d
    for i in tl.static_range(tl.constexpr((THREADS // WAVE).bit_length() - 1)):
        lo, hi = tl.split(tl.trans(tl.reshape(sums, (2, THREADS >> (i + 1)))))
        sums = lo + hi
    for i in tl.static_range(tl.constexpr(WAVE.bit_length() - 1)):
        even, odd = tl.split(tl.reshape(sums, (WAVE >> (i + 1), 2)))
        sums = even + odd
    variance = tl.sum(sums, 0) * (1.0 / WIDTH)
    # The native FP32 rsqrt instruction can differ from torch.rsqrt by one ULP.
    return tl.rsqrt((variance + EPS).to(tl.float64)).to(tl.float32)


@triton.jit
def _boundary_norm_kernel(
    X,
    Weight,
    Residual,
    Final,
    State,
    Out,
    x_stride,
    residual_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FINAL_EPS: tl.constexpr,
    THREADS: tl.constexpr,
    WAVE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    idx = row * WIDTH + col
    x = tl.load(X + row * x_stride + col, mask, 0.0).to(tl.float32)
    weight = tl.load(Weight + col, mask, 0.0).to(tl.float32) + 1.0
    inv = _boundary_inv_rms(x, EPS, WIDTH, BLOCK, THREADS, WAVE)
    y = (x * inv * weight).to(tl.bfloat16)
    if Residual is not None:
        # Both post-FFN norm and residual add round before the final RMSNorm.
        r = tl.load(Residual + row * residual_stride + col, mask, 0.0)
        state = (y.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
        tl.store(State + idx, state, mask)
        z = state.to(tl.float32)
        scale = tl.load(Final + col, mask, 0.0).to(tl.float32)
        inv = _boundary_inv_rms(z, FINAL_EPS, WIDTH, BLOCK, THREADS, WAVE)
        y = (z * inv * scale).to(tl.bfloat16)
    tl.store(Out + idx, y, mask)


def boundary_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    final_weight: torch.Tensor | None = None,
    final_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the pre-norm draft tap and the normalized decoder input or output."""
    rows, width = x.shape
    out = x.new_empty((rows, width))
    state = x if residual is None else torch.empty_like(out)
    if rows:
        # ATen assigns up to 512 threads per block, at least one wave per row.
        wave = torch.cuda.get_device_properties(x.device).warp_size if x.is_cuda else 32
        block = max(triton.next_power_of_2(width), 4 * wave)
        threads = min(block // 4, max(wave, 512 >> (rows.bit_length() - 1)))
        _boundary_norm_kernel[(rows,)](
            x,
            weight,
            residual,
            final_weight,
            state,
            out,
            x.stride(0),
            residual.stride(0) if residual is not None else 0,
            width,
            block,
            eps,
            final_eps,
            threads,
            wave,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return state, out
