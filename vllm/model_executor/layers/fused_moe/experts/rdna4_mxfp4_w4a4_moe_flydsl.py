# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA4 W4A4 MoE prefill launch and workspace management."""

from dataclasses import replace
from functools import cache

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.experts import (
    rdna4_mxfp4_w4a4_moe_flydsl_kernels as kernels,
)
from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe_config import (
    DEFAULT_PREFILL_CONFIG,
    K_CHUNK,
    MAX_WEIGHT_EXPONENT_SPAN,
    MX_BLOCK_K,
    PrefillConfig,
    exact_down_config,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled


def chunk_major_weight_scales(scales: torch.Tensor) -> torch.Tensor:
    """Group neighboring columns' block scales within each K chunk."""
    experts, columns, blocks = scales.shape
    blocks_per_chunk = K_CHUNK // MX_BLOCK_K
    if blocks % blocks_per_chunk:
        blocks_per_chunk //= 2
    return (
        scales.view(experts, columns, blocks // blocks_per_chunk, blocks_per_chunk)
        .transpose(1, 2)
        .contiguous()
    )


@cache
def silu_lookup_table(device: torch.device) -> torch.Tensor:
    table = torch.empty(1 << 16, dtype=torch.bfloat16, device=device)
    stream = torch.cuda.current_stream(device)
    _run_compiled(kernels.compile_silu_lookup(), table, stream)
    return table


def bf8_gate_chunk_flags(scales: torch.Tensor) -> torch.Tensor | None:
    """Mark chunks with full-scale E5M2 weights and nonincreasing K32 factors."""
    blocks_per_chunk = K_CHUNK // MX_BLOCK_K
    experts, columns, blocks = scales.shape
    if blocks % blocks_per_chunk:
        return None
    grouped = scales.view(
        experts, columns, blocks // blocks_per_chunk, blocks_per_chunk
    )
    safe = ((grouped >= 114) & (grouped <= 121)).all(-1).all(1)
    # Dense wide-scale selection was measured with two fallback chunks per expert.
    if not bool(((~safe).sum(-1) <= 2).all()):
        return None
    return safe.to(torch.int32).contiguous()


def w_fold_ref(w_scale: torch.Tensor) -> torch.Tensor | None:
    """Choose the weight exponent reference per expert/output column.

    With a shared exponent R, each block fits in E4M3 as code * 2**(scale - R)
    when the relative exponent is in [-5, 6]. Return None to scale by K32
    if any column is outside that range. Call once at weight load.
    """
    s = w_scale.to(torch.int32)
    ref = (s.amax(-1) - 6).clamp_(min=1)
    if not bool(((s.amin(-1) - ref) >= MAX_WEIGHT_EXPONENT_SPAN - 16).all()):
        return None
    return ref.to(torch.uint8).contiguous()


def bf8_fold_gate_references(scales: torch.Tensor) -> torch.Tensor | None:
    """Select the shared column exponent for the supported wide weight scales."""
    if not bool(((scales >= 108) & (scales <= 122)).all()):
        return None
    return (scales.amax(dim=-1) - 6).contiguous()


def whole_k_activation_limit(weight_scales: torch.Tensor) -> int:
    """Bound the activation norm for exact FP32 sums without expanding weights."""
    bounds = []
    for scales in weight_scales.split(8):
        biased = scales.to(torch.int32)
        relative = biased - biased.amin(dim=-1, keepdim=True)
        shift = (2 * relative.clamp(max=11)).to(torch.int64)
        per_block = (MX_BLOCK_K * 12**2) << shift
        bounds.append(
            torch.where(
                relative.amax(dim=-1) <= 11, per_block.sum(dim=-1), 1 << 48
            ).amax()
        )
    # Every FP32 partial sum is exact when the squared norms multiply
    # to at most 2^48. Cap the activation limit to keep its int32 sum safe.
    return min((1 << 48) // int(torch.stack(bounds).amax().item()), 1 << 28)


def _expand_gate_weights(
    weights: torch.Tensor,
    scales: torch.Tensor,
    references: torch.Tensor,
    destination: torch.Tensor,
    stream: torch.cuda.Stream,
    *,
    bf8: bool = False,
) -> None:
    """Populate an FP8 tile buffer in the gate/up lane layout."""
    groups = scales.numel()
    hidden = scales.size(-1) * MX_BLOCK_K
    expand = kernels.compile_expand_gate_weights(hidden, bf8=bf8)
    _run_compiled(
        expand,
        weights.view(torch.int32).view(-1), scales.view(-1), references.view(-1),
        destination, 2 * groups, cdiv(2 * groups, 256), stream,
    )  # fmt: skip


def _workspace_layout(
    M: int, top_k: int, H: int, inter: int, config: PrefillConfig
) -> list[tuple[int, int, torch.dtype]]:
    """(byte offset, elements, dtype) of the flat scratch tensors of
    `mxfp4_moe` in its workspace: the bf16 slot rows, the MXFP4 codes (int32
    words of eight) and scales of the input and of the SiLU-and-mul output,
    and the arrival counters."""
    rows = M * top_k
    guarded_gate = config.gate_up_pipeline.guarded_gate
    expanded = config.preexpand_gate_activations and not guarded_gate
    parts = [
        (rows * H, torch.bfloat16),
        (M * H // (4 if expanded else 8), torch.int32),
        (M * H // MX_BLOCK_K, torch.int32 if expanded else torch.uint8),
        (rows * inter // 8, torch.int32),
        (rows * inter // MX_BLOCK_K, torch.uint8),
        (config.down_groups(H) * M if config.fuse_down_reduce else 0, torch.int32),
    ]
    if config.gate_weight_cache_experts:
        expanded_words = config.gate_weight_cache_experts * (2 * inter) * H // 4
        parts.append((expanded_words, torch.int32))
    if guarded_gate:
        parts.extend(((M, torch.uint8), (1, torch.int32), (M * H // 4, torch.int32)))
    if config.down_pipeline.scale_only_exact_down:
        parts.extend(((rows, torch.uint8), (rows, torch.uint8)))
    layout, off = [], 0
    for n, dtype in parts:
        layout.append((off, n, dtype))
        off = round_up(off + n * dtype.itemsize, 256)
    return layout


def workspace_bytes(
    M: int,
    top_k: int,
    H: int,
    inter: int,
    *,
    config: PrefillConfig = DEFAULT_PREFILL_CONFIG,
) -> int:
    """Bytes of workspace `mxfp4_moe` needs for M tokens."""
    off, n, dtype = _workspace_layout(M, top_k, H, inter, config)[-1]
    return off + n * dtype.itemsize


def mxfp4_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    w13_ref: torch.Tensor | None,
    w2_ref: torch.Tensor | None,
    *,
    config: PrefillConfig = DEFAULT_PREFILL_CONFIG,
    gate_bf8_chunks: torch.Tensor | None = None,
    gate_silu_table: torch.Tensor | None = None,
    gate_whole_k_norm_limit: int | None = None,
    gate_bf8_fold_refs: torch.Tensor | None = None,
    down_whole_k_norm_limit: int | None = None,
) -> None:
    """The routed experts of a W4A4 MXFP4 MoE with SiLU-and-mul into
    output [M, H], as the OCP MX emulation computes them: MXFP4-quantized x,
    gate_up, silu_and_mul, MXFP4 quantization, down weighted by the router,
    moe_sum.

    Every top-k id must name one of the w13.size(0) experts. workspace: at
    least workspace_bytes(M, top_k, H, I) bytes, not overlapping output.
    w13_ref / w2_ref: w_fold_ref of the weight scales.
    Each projection expects chunk-major scales when its pipeline requests them.
    The mixed BF8 and SiLU lookup schedules read metadata prepared at load time.
    """
    M, top_k = topk_ids.shape
    H, inter = x.size(1), w13.size(1) // 2
    if not config.supports_shape(H, inter):
        raise ValueError(f"unsupported prefill shape: hidden={H}, intermediate={inter}")
    mixed_gate = config.gate_up_pipeline.bf8_weight_chunks
    if mixed_gate and gate_bf8_chunks is None:
        raise ValueError("mixed BF8 gate/up requires prepared chunk flags")
    if config.gate_up_pipeline.silu_lookup and gate_silu_table is None:
        raise ValueError("gate/up lookup requires a prepared SiLU table")
    gate_pipeline = config.gate_up_pipeline
    guarded_gate = gate_pipeline.guarded_gate
    guarded_down = config.down_pipeline.scale_only_exact_down
    normalized_bf8 = gate_pipeline.normalized_bf8_blocks
    if normalized_bf8 and gate_bf8_fold_refs is None:
        raise ValueError("normalized BF8 gate/up requires prepared column references")
    if gate_pipeline.whole_k_chain and (
        gate_whole_k_norm_limit is None or not 0 < gate_whole_k_norm_limit <= 1 << 28
    ):
        raise ValueError("whole-K gate/up requires the prepared norm bound")
    if guarded_down and (
        w2_ref is None
        or down_whole_k_norm_limit is None
        or not 0 < down_whole_k_norm_limit <= 1 << 28
    ):
        raise ValueError(
            "whole-K down requires folded weights and the prepared norm bound"
        )
    cache_experts = config.gate_weight_cache_experts
    if cache_experts and cache_experts != w13.size(0):
        raise ValueError("gate weight cache size does not match the expert count")

    ws = workspace.view(-1).view(torch.uint8)
    slots, aq, a_scale, hq, h_scale, counters, *gate_workspace = [
        ws[off : off + n * dtype.itemsize].view(dtype)
        for off, n, dtype in _workspace_layout(M, top_k, H, inter, config)
    ]
    if guarded_down:
        *gate_workspace, down_exponents, down_flags = gate_workspace
    sorted_ids, expert_ids, num_post = moe_align_block_size(
        topk_ids, config.route_block_size, w13.size(0)
    )
    route_capacity = expert_ids.numel() * config.route_block_size
    gate_blocks = route_capacity // config.tile_m
    down_blocks = route_capacity // config.down_tile_m
    stream = torch.cuda.current_stream(x.device)
    expanded = None
    fallback_config = config
    if cache_experts:
        references = gate_bf8_fold_refs if normalized_bf8 else w13_ref
        if references is None:
            raise ValueError("expanded gate/up requires folded weights")
        expanded, *gate_workspace = gate_workspace
        _expand_gate_weights(
            w13, w13_scale, references, expanded, stream, bf8=normalized_bf8
        )
    packed_fallback = (
        normalized_bf8
        and gate_pipeline.weight_path in ("decoded_lds", "expanded_registers")
    ) or (H % K_CHUNK != 0 and expanded is not None)
    if packed_fallback:
        # Exceptional tiles still consume the original checkpoint codes.
        fallback_config = replace(
            config,
            gate_up_pipeline=replace(
                gate_pipeline,
                weight_path="lds",
                expanded_register_k32_group=0,
                merge_register_row_tiles=False,
            ),
            gate_weight_cache_experts=0,
        )
    w13, w2 = [t.view(torch.int32).view(-1) for t in (w13, w2)]
    gate_scale_dtype = torch.int16 if H % K_CHUNK else torch.int32
    down_scale_dtype = torch.int16 if inter % K_CHUNK else torch.int32
    w13_scale = w13_scale.view(gate_scale_dtype).view(-1)
    w2_scale = w2_scale.view(down_scale_dtype).view(-1)
    # Stand-in for the kernel arguments a variant does not read.
    unused = num_post

    quant_groups = M * (H // MX_BLOCK_K)
    routed_rows = M * top_k
    down_groups = config.down_groups(H)
    gate_up_groups = (2 * inter // config.tile_n) // config.gate_up_tiles(2 * inter)
    if guarded_gate:
        row_exponents, guard, exact_activations = gate_workspace
        # Gate/up borrows the slot buffer before down writes its BF16 values.
        tile_flags = slots.view(torch.int32)[:gate_blocks]
        guard.zero_()
        quant = kernels.compile_guarded_gate_quant(
            H, normalized_bf8_blocks=normalized_bf8
        )
        _run_compiled(
            quant,
            x.view(-1), aq, a_scale, exact_activations, row_exponents, guard,
            M, gate_whole_k_norm_limit or 0, cdiv(M, 4), stream,
        )  # fmt: skip
        check_tiles = kernels.compile_guarded_gate_tiles(config.tile_m, top_k)
        _run_compiled(
            check_tiles,
            sorted_ids, num_post, row_exponents, guard, tile_flags,
            routed_rows, gate_blocks, cdiv(gate_blocks, 4), stream,
        )  # fmt: skip
    else:
        row_exponents, guard, tile_flags = unused.view(torch.uint8), unused, unused
        quant = kernels.compile_quant(
            config.quant_threads,
            expand=config.preexpand_gate_activations,
            chain=config.preexpand_gate_activations
            and H % K_CHUNK == 0
            and config.chain_gate_up
            and w13_ref is not None
            and not mixed_gate,
        )
        _run_compiled(
            quant,
            x.view(-1), aq, a_scale, quant_groups,
            cdiv(quant_groups, config.quant_threads), stream,
        )  # fmt: skip
    gate_aux = gate_silu_table if config.gate_up_pipeline.silu_lookup else None
    gate_metadata = gate_bf8_chunks if mixed_gate else w13_ref
    flat_gate_metadata = (
        unused.view(torch.uint8) if gate_metadata is None else gate_metadata.view(-1)
    )
    for exact in (True, False) if guarded_gate else (False,):
        use_bf8_refs = exact and normalized_bf8
        gate_refs = flat_gate_metadata
        if use_bf8_refs:
            assert gate_bf8_fold_refs is not None
            gate_refs = gate_bf8_fold_refs.view(-1)
        gate_codes = (
            expanded if expanded is not None and (exact or not packed_fallback) else w13
        )
        gate_up = kernels.compile_gemm(
            N=2 * inter,
            K=H,
            top_k=top_k,
            gate_up=True,
            fold_weights=use_bf8_refs or (w13_ref is not None and not mixed_gate),
            config=config if exact else fallback_config,
            guarded_gate_fast=exact,
        )
        _run_compiled(
            gate_up,
            exact_activations if exact else aq, a_scale, gate_codes, w13_scale,
            sorted_ids, expert_ids, num_post, hq, h_scale,
            unused.view(torch.float32) if gate_aux is None else gate_aux, unused,
            gate_refs,
            row_exponents, guard, tile_flags,
            routed_rows, gate_blocks, gate_blocks * gate_up_groups, stream,
        )  # fmt: skip
    if config.fuse_down_reduce:
        counters.zero_()
    if guarded_down:
        check_down = kernels.compile_down_scale_guard(
            inter,
            config.down_tile_m,
            refine_norm=config.down_pipeline.refine_down_activation_norm,
        )
        _run_compiled(
            check_down,
            sorted_ids, num_post, hq, h_scale, down_exponents, down_flags,
            routed_rows, down_whole_k_norm_limit, down_blocks, stream,
        )  # fmt: skip
    else:
        down_exponents, down_flags = unused.view(torch.uint8), unused
    # The final short column group shares the ordered down slot buffer.
    tail_tiles = config.down_tail_tiles(H)
    full_groups = down_groups - int(tail_tiles > 0)
    exact_config = exact_down_config(config, H) if config.widen_exact_down else config
    for exact in (True, False) if guarded_down else (False,):
        for tail in (False, True) if tail_tiles else (False,):
            down = kernels.compile_gemm(
                N=H,
                K=inter,
                top_k=top_k,
                gate_up=False,
                fold_weights=w2_ref is not None,
                config=exact_config if exact else config,
                guarded_down_fast=exact,
                down_tail_group=tail,
            )
            group_count = 1 if tail else full_groups
            _run_compiled(
                down,
                hq, h_scale, w2, w2_scale, sorted_ids, expert_ids, num_post, slots,
                counters if config.fuse_down_reduce else unused,
                topk_weights.view(-1), output.view(-1),
                unused.view(torch.uint8) if w2_ref is None else w2_ref.view(-1),
                down_exponents, unused, down_flags,
                routed_rows, down_blocks, down_blocks * group_count, stream,
            )  # fmt: skip
    if not config.fuse_down_reduce:
        ops.moe_sum(slots.view(M, top_k, H), output)
