# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MI355X (gfx950) Glimmer kernel warmup routines."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _warmup_glimmer_mi355x_mxfp4_largem(model_runner: GPUModelRunner) -> None:
    if (
        not envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_LARGEM
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from vllm.models.muse_glimmer.amd.mxfp4_largem_flydsl import (
        warm_up_mxfp4_largem,
    )

    warm_up_mxfp4_largem(model_runner.model)


def _warmup_glimmer_mxfp4_fusions(model_runner: GPUModelRunner) -> None:
    if (
        not (
            envs.VLLM_ROCM_GLIMMER_FUSED_SILU_MXFP4_QUANT
            or envs.VLLM_ROCM_GLIMMER_FUSED_SANDWICH_MXFP4_QUANT
        )
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from vllm.models.muse_glimmer.amd.mxfp4_fusion_flydsl import (
        warm_up_mxfp4_fusions,
    )

    warm_up_mxfp4_fusions(model_runner.model)


def _warmup_glimmer_mi355x_mxfp4_m16(model_runner: GPUModelRunner) -> None:
    if (
        not envs.VLLM_ROCM_GLIMMER_MI355X_FLYDSL_MXFP4_M16
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from vllm.models.muse_glimmer.amd.mxfp4_m16_flydsl import warm_up_mxfp4_m16

    warm_up_mxfp4_m16(model_runner.model)


def _warmup_glimmer_mi355x_c1_sub5ms_v4(model_runner: GPUModelRunner) -> None:
    if torch.version.hip is None:
        return
    need_gu = envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GU_SILU_MXFP4_M16
    need_nv4 = envs.VLLM_ROCM_GLIMMER_MI355X_NVFP4_M16_V4
    need_gate_o = envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_GATE_O_PROJ
    need_dn2 = envs.VLLM_ROCM_GLIMMER_MI355X_DOWN_M16_V2
    if not (need_gu or need_nv4 or need_gate_o or need_dn2):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    if need_gu:
        from vllm.models.muse_glimmer.amd.mxfp4_m16_fused_gu_v2_flydsl import (
            warm_up_fused_gu_silu_mxfp4_m16,
        )

        warm_up_fused_gu_silu_mxfp4_m16(model_runner.model)
    if need_nv4:
        from vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl import (
            warm_up_nvfp4_m16_v4,
        )

        warm_up_nvfp4_m16_v4(model_runner.model)
    if need_gate_o:
        from vllm.models.muse_glimmer.amd.nvfp4_m16_v4_flydsl import (
            warm_up_nvfp4_m16_v4_gated,
        )

        warm_up_nvfp4_m16_v4_gated(model_runner.model)
    if need_dn2:
        from vllm.models.muse_glimmer.amd.mxfp4_down_m16_v2_flydsl import (
            warm_up_down_m16_v2,
        )

        warm_up_down_m16_v2(model_runner.model)


def _warmup_glimmer_flash_cache_update(model_runner: GPUModelRunner) -> None:
    """Compile the gfx950 drafter's BF16 cache write before mixed traffic."""
    if torch.version.hip is None or not envs.VLLM_ROCM_GLIMMER_WARMUP_MIXED:
        return
    from vllm.platforms.rocm import on_gfx950
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    if not on_gfx950():
        return

    warmed = set()
    for layer in model_runner.compilation_config.static_forward_context.values():
        impl = getattr(layer, "impl", None)
        cache = getattr(layer, "kv_cache", None)
        if (
            not isinstance(impl, TritonAttentionImpl)
            or impl.attn_type != AttentionType.DECODER
            or impl._is_per_token_head_quant
            or impl.kv_cache_dtype not in ("auto", "bfloat16")
            or not isinstance(cache, torch.Tensor)
            or cache.dtype != torch.bfloat16
            or cache.ndim != 4
            or cache.shape[1:] != (8, 64, 256)
            or cache.numel() == 0
        ):
            continue
        # The real cache keeps the AMD Triton pointer-range specialization.
        signature = (cache.device, cache.shape, cache.stride())
        if signature in warmed:
            continue
        warmed.add(signature)
        key = cache.new_empty((1, 8, 128))
        value = torch.empty_like(key)
        slots = torch.full((2,), -1, dtype=torch.int64, device=cache.device)
        # Mixed batches can slice the slot mapping at an odd token offset.
        # Both negative slots return before reading inputs or writing the cache.
        impl.do_kv_cache_update(layer, key, value, cache, slots[:1])
        impl.do_kv_cache_update(layer, key, value, cache, slots[1:])


def _warmup_glimmer_batched_verify(
    key: torch.Tensor,
    value: torch.Tensor,
    table: torch.Tensor,
    scale: float,
    max_num_reqs: int,
) -> None:
    from vllm.v1.attention.ops.glimmer_batch_verify import batch_verify

    # The first eligible batches for 32, 16, 8, and 4 splits at two KV heads
    # are 2, 8, 15, and 26 requests respectively.
    max_batch = min(max_num_reqs, table.shape[0])
    for batch in (2, 8, 15, 26):
        if batch > max_batch:
            break
        pages = torch.empty_strided(
            (batch, table.shape[1]),
            table.stride(),
            dtype=table.dtype,
            device=table.device,
        ).zero_()
        lengths = pages.new_full((batch,), 128)
        for query_len in (2, 4, 8):
            starts = (
                torch.arange(batch + 1, dtype=table.dtype, device=table.device)
                * query_len
            )
            query = key.new_zeros((batch * query_len, 32, 128))
            gates = [None]
            if envs.VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE:
                # Packed QKVG row with 32 Q and two KV heads.
                gates.append(query.new_zeros((len(query), 8704))[:, 4608:])
            for gate in gates:
                batch_verify(
                    query,
                    key,
                    value,
                    torch.empty_like(query),
                    starts,
                    lengths,
                    pages,
                    query_len,
                    scale,
                    gate,
                )


def warmup_glimmer_aiter_unified_verify(
    model_runner: GPUModelRunner, *, batched_only: bool = False
) -> None:
    """Warm the gfx950 split-KV verification and reduction specializations."""
    min_batch = max(16, envs.VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY_MIN_BATCH)
    unified = (
        not batched_only
        and envs.VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY
        and model_runner.max_num_reqs >= min_batch
    )
    batched = envs.VLLM_ROCM_GLIMMER_BATCH_VERIFY and (
        model_runner.max_num_reqs >= 32
        or envs.VLLM_GLIMMER_BATCHED_TREE
        or envs.VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE
    )
    if not (unified or batched):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from aiter.ops.triton._triton_kernels.attention.unified_attention import (
        reduce_segments,
    )
    from aiter.ops.triton.unified_attention import unified_attention

    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionImpl

    layers = model_runner.compilation_config.static_forward_context
    input_tables = model_runner.block_tables.input_block_tables
    tables = {}
    for groups, input_table in zip(model_runner.attn_groups, input_tables, strict=True):
        for group in groups:
            table = (
                group.kernel_block_table[0]
                if group.kernel_block_table is not None
                else input_table
            )
            tables.update(dict.fromkeys(group.layer_names, table))

    warmed = set()
    for name, layer in layers.items():
        impl = getattr(layer, "impl", None)
        if not isinstance(impl, AiterFlashAttentionImpl):
            continue
        cache = getattr(layer, "kv_cache", None)
        table = tables.get(name)
        if table is None:
            group_id = model_runner.kv_cache_config.group_id_by_layer.get(name)
            if group_id is not None:
                table = input_tables[group_id]
        eligible = isinstance(cache, torch.Tensor) and (
            impl.supports_row_attention_cache(cache)
        )
        if not eligible or table is None or table.ndim != 2 or table.stride(1) != 1:
            continue
        key, value = impl._split_kv_cache(cache, use_typed=True)
        signature = (
            key.shape,
            key.stride(),
            value.stride(),
            table.shape[1:],
            table.stride(),
            impl.num_heads,
            impl.scale,
            impl.logits_soft_cap,
            impl.sliding_window,
            impl.sinks is not None,
        )
        if signature in warmed:
            continue
        warmed.add(signature)
        full_attention = (
            impl.sliding_window[0] < 0
            and impl.num_heads == 32
            and key.shape[2:] == (2, 128)
            and key.dtype == torch.bfloat16
        )
        if batched and full_attention:
            _warmup_glimmer_batched_verify(
                key, value, table, impl.scale, model_runner.max_num_reqs
            )
        if not unified:
            continue
        # Match the live KV span and preserve table strides. The reserved null
        # block is read-only here and all outputs go to scratch.
        sliding_attention = (
            impl.sliding_window[0] == 2047
            and impl.num_heads == 32
            and key.shape[2:] == (2, 128)
            and key.dtype == torch.bfloat16
        )
        batches = (8, 16, 24, 32, 48, 63, 64, 96, 128)
        if sliding_attention:
            batches = (4, 8, 16, 24, 32, 48, 63, 64, 96, 128)
        for batch in batches:
            if batch > min(table.shape[0], model_runner.max_num_reqs):
                continue
            pages = torch.empty_strided(
                (batch, table.shape[1]),
                table.stride(),
                dtype=table.dtype,
                device=table.device,
            ).zero_()
            cu = pages.new_empty((batch + 1,))
            cu[0] = 0
            # Cover ragged and wide query shapes across FP4, BF16, and INT4.
            query_lengths = (2, 3, 4, 5, 8)
            for max_query_len in query_lengths:
                lengths = 1 + torch.arange(
                    batch, device=table.device, dtype=table.dtype
                ).remainder(2)
                num_queries = batch + batch // 2
                if max_query_len > 2:
                    # A single long row selects the wide query block without
                    # saturating the split heuristic's 2D launch grid.
                    lengths[0] = max_query_len
                    num_queries += max_query_len - 1
                density_cases = (False, True) if max_query_len == 8 else (False,)
                for dense in density_cases:
                    if dense:
                        lengths = max_query_len - torch.arange(
                            batch, device=table.device, dtype=table.dtype
                        ).remainder(2)
                        num_queries = batch * max_query_len - batch // 2
                    torch.cumsum(lengths, dim=0, dtype=table.dtype, out=cu[1:])
                    query = key.new_zeros((num_queries, impl.num_heads, impl.head_size))
                    output = torch.empty_like(query)
                    for kv_len in (256, 512, 1024, 2048, 4096):
                        length = min(kv_len, table.shape[1] * key.shape[1])
                        unified_attention(
                            q=query,
                            k=key,
                            v=value,
                            out=output,
                            cu_seqlens_q=cu,
                            max_seqlen_q=max_query_len,
                            seqused_k=pages.new_full((batch,), length),
                            max_seqlen_k=length,
                            softmax_scale=impl.scale,
                            causal=True,
                            window_size=impl.sliding_window,
                            block_table=pages,
                            softcap=float(impl.logits_soft_cap or 0.0),
                            q_descale=None,
                            k_descale=None,
                            v_descale=None,
                            sinks=impl.sinks,
                        )
        if impl.num_heads == 32 and key.dtype == torch.bfloat16:
            # The live 2- and 4-segment reductions are specialized on num_seqs
            # divisibility and window width. Warm all combinations up front.
            window = max(0, impl.sliding_window[0] + 1)
            for segments in (2, 4):
                for batch in (63, 64):
                    starts = torch.arange(
                        batch + 1, dtype=table.dtype, device=table.device
                    )
                    out = key.new_empty((batch, 32, 128))
                    partial = torch.zeros(
                        (batch, 32, segments, 128),
                        dtype=torch.float32,
                        device=key.device,
                    )
                    peak = partial.new_zeros((batch, 32, segments))
                    reduce_segments[(batch, 32, 1)](
                        output_ptr=out,
                        segm_output_ptr=partial,
                        segm_max_ptr=peak,
                        segm_expsum_ptr=torch.ones_like(peak),
                        seq_lens_ptr=starts.new_full((batch,), 128),
                        num_seqs=batch,
                        num_query_heads=32,
                        out_scale_ptr=None,
                        segm_tiles_ptr=None,
                        output_stride_0=out.stride(0),
                        output_stride_1=out.stride(1),
                        block_table_stride=table.stride(0),
                        HEAD_SIZE=128,
                        HEAD_SIZE_PADDED=128,
                        V_HEAD_SIZE=128,
                        V_HEAD_SIZE_PADDED=128,
                        query_start_len_ptr=starts,
                        NUM_SEGMENTS_PER_SEQ=segments,
                        TILE_SIZE=64,
                        SLIDING_WINDOW=window,
                        BLOCK_Q=None,
                        gate_ptr=None,
                        gate_stride_0=None,
                        rows_ptr=None,
                        BLOCK_D=0,
                        num_stages=1,
                        waves_per_eu=2,
                        num_warps=1,
                        enable_fp_fusion=True,
                    )
    if unified and warmed:
        logger.info("Warmed gfx950 AITER unified mixed-query verify.")
    elif unified:
        logger.warning("No eligible gfx950 AITER unified verify cache views at warmup.")


def _warmup_glimmer_tiled_long_attention(model_runner: GPUModelRunner) -> None:
    if not envs.VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return

    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionImpl
    from vllm.v1.attention.ops.glimmer_tiled_long_attention import (
        LONG_THRESHOLD,
        tiled_long_attention,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
        rowwise_graph_paths,
    )

    layers = model_runner.compilation_config.static_forward_context
    groups = model_runner.kv_cache_config.kv_cache_groups
    tables = model_runner.block_tables.input_block_tables
    warmed = set()
    for group, table in zip(groups, tables, strict=True):
        for name in group.layer_names:
            layer = layers[name]
            impl = getattr(layer, "impl", None)
            cache = getattr(layer, "kv_cache", None)
            if (
                not isinstance(impl, AiterFlashAttentionImpl)
                or not isinstance(cache, torch.Tensor)
                or not impl.supports_row_attention_cache(cache)
                or impl.sliding_window[0] != -1
                or impl.num_heads != 16 * impl.num_kv_heads
            ):
                continue
            key, value = impl._split_kv_cache(cache)
            sig = (
                key.shape[1:],
                key.stride(),
                value.stride(),
                table.shape[1],
                impl.scale,
                impl.logits_soft_cap,
                impl.sinks is not None,
            )
            if sig in warmed:
                continue
            warmed.add(sig)
            # Use the real table width and KV strides. Repeat the null block
            # to exercise a long decode without reserving live request pages.
            pages = torch.zeros_like(table[:1])
            length = min(LONG_THRESHOLD + 32, pages.numel() * key.shape[1])
            seq = pages.new_full((1,), length)
            query = key.new_zeros((16, impl.num_heads, 128))
            out = torch.empty_like(query)
            paths, _ = rowwise_graph_paths(query.device)
            for path in (None, paths):
                tiled_long_attention(
                    query,
                    key,
                    value,
                    seq,
                    pages,
                    out,
                    impl.scale,
                    impl.logits_soft_cap,
                    impl.sinks,
                    path,
                    split_32k=envs.VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_32K,
                    split_128k=envs.VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_128K,
                )


def _warmup_glimmer_batched_compact(model_runner: GPUModelRunner) -> None:
    if not envs.VLLM_ROCM_GLIMMER_BATCHED_COMPACT or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_compact_flydsl import (
        warm_up_batched_compact,
    )

    warm_up_batched_compact(model_runner.device)


def _warmup_glimmer_gfx950_shared_kv_attention(
    model_runner: GPUModelRunner,
) -> None:
    shared_kv = (
        envs.VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_ATTN or envs.VLLM_GLIMMER_BATCHED_TREE
    )
    if torch.version.hip is None or not (
        shared_kv or envs.VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_SWA_ONLY
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return

    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionImpl
    from vllm.v1.attention.ops.glimmer_gfx950_shared_kv_attn_flydsl import (
        warm_up_gfx950_shared_kv_attention,
    )

    layers = model_runner.compilation_config.static_forward_context
    groups = model_runner.kv_cache_config.kv_cache_groups
    warmed: set[tuple] = set()
    for group in groups:
        for name in group.layer_names:
            layer = layers[name]
            impl = getattr(layer, "impl", None)
            cache = getattr(layer, "kv_cache", None)
            if (
                not isinstance(impl, AiterFlashAttentionImpl)
                or not isinstance(cache, torch.Tensor)
                or cache.dtype != torch.bfloat16
                or cache.ndim != 4
                or impl.alibi_slopes is not None
                or impl.head_size != 128
                or impl.num_heads != 16 * impl.num_kv_heads
                or (not shared_kv and impl.sliding_window[0] < 0)
                or (impl.sliding_window[0] >= 0 and impl.sliding_window[1] != 0)
            ):
                continue
            key_cache, _ = impl._split_kv_cache(cache, use_typed=True)
            page_size = key_cache.shape[1]
            if page_size not in (16, 32, 64) or key_cache.dtype != torch.bfloat16:
                continue
            win = impl.sliding_window[0] if impl.sliding_window[0] >= 0 else -1
            sc = float(impl.logits_soft_cap or 0.0)
            sk_dt = impl.sinks.dtype if impl.sinks is not None else None
            sig = (impl.num_heads, impl.num_kv_heads, page_size, win, sc, sk_dt)
            if sig in warmed:
                continue
            warmed.add(sig)
            warm_up_gfx950_shared_kv_attention(
                cache.device,
                num_q_heads=impl.num_heads,
                num_kv_heads=impl.num_kv_heads,
                page_sizes=(page_size,),
                windows=(win,),
                softcaps=(sc,),
                sinks_dtypes=(sk_dt,),
                m_list=(1, 4, 8, 16),
                tree_modes=(0, 1, 2),
                include_direct=True,
                all_m_tree_mode1=bool(envs.VLLM_GLIMMER_BATCHED_TREE),
            )


def _warmup_glimmer_tree_bookkeeping(model_runner: GPUModelRunner) -> None:
    if not (envs.VLLM_GLIMMER_TREE_DRAFT and envs.VLLM_GLIMMER_TREE_DRAFT_SINGLETON):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionImpl
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree import (
        build_device_tree,
        greedy_device_path,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_gfx950 import _compact, compact

    device = model_runner.device
    rows = torch.arange(16, device=device, dtype=torch.int64)
    kv = torch.empty_strided(
        (1, 32, 2, 256),
        (16384, 256, 8192, 1),
        dtype=torch.bfloat16,
        device=device,
    )
    kv.zero_()
    compact(kv, rows.clone(), rows)
    hidden = torch.zeros((16, 6656), dtype=torch.bfloat16, device=device)
    compact(hidden, None, rows)

    # Live KV storage can exceed Triton's 32-bit pointer-range specialization.
    # Compile against the real views without modifying cache contents.
    warmed = set()
    for layer in model_runner.compilation_config.static_forward_context.values():
        impl = getattr(layer, "impl", None)
        cache = getattr(layer, "kv_cache", None)
        if not isinstance(impl, AiterFlashAttentionImpl) or not isinstance(
            cache, torch.Tensor
        ):
            continue
        if not impl.supports_row_attention_cache(cache):
            continue
        pages = cache.transpose(1, 2)
        if pages.ndim != 4 or pages.dtype != torch.bfloat16:
            continue
        signature = (pages.shape, pages.stride(), pages.storage_offset())
        if signature in warmed:
            continue
        warmed.add(signature)
        width = pages.shape[2] * pages.shape[3]
        _compact.warmup(
            pages,
            rows,
            rows,
            width,
            pages.shape[1],
            *pages.stride(),
            pages.shape[3],
            64,
            num_warps=4,
            grid=((width + 63) // 64,),
        )

    candidates = torch.zeros((15, 16), device=device, dtype=torch.int64)
    scores = torch.zeros((15, 16, 16), device=device, dtype=torch.float32)
    anchor = torch.zeros((), device=device, dtype=torch.int64)
    chain = torch.zeros(16, device=device, dtype=torch.int32)
    tree = build_device_tree(candidates, scores, anchor, chain)
    greedy_device_path(tree, candidates[0])


def _warmup_glimmer_sandwich_mxfp4_v2(model_runner: GPUModelRunner) -> None:
    if (
        not envs.VLLM_ROCM_GLIMMER_MI355X_FUSED_SANDWICH_MXFP4_V2
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from vllm.models.muse_glimmer.amd.sandwich_mxfp4_v2_flydsl import (
        warm_up_sandwich_mxfp4_v2,
    )

    warm_up_sandwich_mxfp4_v2(model_runner.model)


def _warmup_glimmer_mi355x_exact_topk16(model_runner: GPUModelRunner) -> None:
    if (
        not envs.VLLM_ROCM_GLIMMER_MI355X_EXACT_TOPK16
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    from vllm.models.muse_glimmer.amd.mi355x_exact_topk16_flydsl import (
        warm_up_mi355x_exact_topk16,
    )

    warm_up_mi355x_exact_topk16(model_runner.device)


def _warmup_glimmer_mi355x_int4_highm_i8(model_runner: GPUModelRunner) -> None:
    if torch.version.hip is None:
        return
    if not (
        envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8
        or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2
        or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3
        or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_FLYDSL
        or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_FLYDSL
        or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_i8_v3_flydsl import (
            warm_up_int4_midm_i8_v3,
        )

        warm_up_int4_midm_i8_v3(model_runner.device)
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_gfx950_flydsl import (
            warm_up_int4_highm_i8_v2,
        )

        warm_up_int4_highm_i8_v2(model_runner.device)
        if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER:
            from vllm.models.muse_glimmer.amd.last_layer_d12 import (
                warm_up_last_layer_d12,
            )

            warm_up_last_layer_d12(model_runner.device)
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
            warm_up_int4_highm_i8,
        )

        warm_up_int4_highm_i8(model_runner.device)
    if (
        envs.VLLM_ROCM_GLIMMER_MI355X_INT4_SANDWICH_QUANT_FLYDSL
        or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_GATE_QUANT_FLYDSL
        or envs.VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3
    ):
        from vllm.models.muse_glimmer.amd.int4_quant_gfx950_flydsl import (
            warm_up_int4_quant_gfx950,
        )

        warm_up_int4_quant_gfx950(model_runner.device)


def _warmup_glimmer_sampled_tree(model_runner: GPUModelRunner) -> None:
    if (
        getattr(model_runner, "_glimmer_tree_enabled", False)
        and getattr(model_runner, "_glimmer_sampled_tree_enabled", False)
    ):
        from vllm.v1.worker.gpu.spec_decode.dflash2.tree_sampling import (
            warmup_sampled_tree,
        )

        warmup_sampled_tree(model_runner)
    if (
        envs.VLLM_ROCM_GLIMMER_TP2_LOCAL_LM_HEAD
        or envs.VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS
    ):
        from vllm.v1.worker.gpu.spec_decode.dflash2.tp2_local_lm_head import (
            warmup_tp2_local_lm_head,
        )

        warmup_tp2_local_lm_head(model_runner)


def warmup(model_runner: GPUModelRunner) -> None:
    """Run all MI355X (gfx950) Glimmer pre-capture warmup routines."""
    _warmup_glimmer_batched_compact(model_runner)
    _warmup_glimmer_tree_bookkeeping(model_runner)
    _warmup_glimmer_sampled_tree(model_runner)
    _warmup_glimmer_sandwich_mxfp4_v2(model_runner)
    _warmup_glimmer_mxfp4_fusions(model_runner)
    _warmup_glimmer_mi355x_mxfp4_m16(model_runner)
    _warmup_glimmer_mi355x_mxfp4_largem(model_runner)
    _warmup_glimmer_mi355x_c1_sub5ms_v4(model_runner)
    _warmup_glimmer_mi355x_exact_topk16(model_runner)
    _warmup_glimmer_mi355x_int4_highm_i8(model_runner)
    _warmup_glimmer_gfx950_shared_kv_attention(model_runner)
    _warmup_glimmer_flash_cache_update(model_runner)
    _warmup_glimmer_tiled_long_attention(model_runner)
