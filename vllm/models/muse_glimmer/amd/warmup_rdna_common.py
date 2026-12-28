# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared RDNA (gfx1100 / gfx1151 / gfx1201) Glimmer kernel warmup routines."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.models.muse_glimmer.amd import supports_rdna_qk_cache_page_size

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _warmup_rdna_unified_attention(model_runner: GPUModelRunner) -> None:
    if (
        torch.version.hip is None
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1100, on_gfx1151, on_gfx1201

    if not (on_gfx1100() or on_gfx1151() or on_gfx1201()):
        return

    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionImpl,
        TritonAttentionMetadataBuilder,
    )
    from vllm.v1.attention.backends.utils import set_triton_ptr_range
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    layers = model_runner.compilation_config.static_forward_context
    warmed = set()
    for attn_groups, input_table in zip(
        model_runner.attn_groups,
        model_runner.block_tables.input_block_tables,
        strict=True,
    ):
        for attn_group in attn_groups:
            builder = (
                attn_group.metadata_builders[0]
                if attn_group.metadata_builders
                else None
            )
            if not isinstance(builder, TritonAttentionMetadataBuilder):
                continue
            table = (
                attn_group.kernel_block_table
                if attn_group.kernel_block_table is not None
                else input_table
            )
            for name in attn_group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                cache = getattr(layer, "kv_cache", None)
                if (
                    not isinstance(impl, TritonAttentionImpl)
                    or impl.attn_type != AttentionType.DECODER
                    or not isinstance(cache, torch.Tensor)
                    or impl._is_per_token_head_quant
                    or impl._kv_quant_mode != KVQuantMode.NONE
                    or cache.dtype not in (torch.float16, torch.bfloat16)
                ):
                    continue
                kv = cache.transpose(1, 2)
                key_cache, value_cache = kv.split(impl.head_size, dim=-1)
                if impl._set_kv_ptr_range:
                    set_triton_ptr_range(kv, key_cache, value_cache)
                sig = (
                    key_cache.shape[1:],
                    key_cache.stride(),
                    value_cache.stride(),
                    impl.num_heads,
                    impl.num_kv_heads,
                    impl.head_size,
                    impl.sliding_window,
                    impl.scale,
                    impl.logits_soft_cap,
                    impl.sinks is not None,
                    impl.alibi_slopes is not None,
                    impl.use_alibi_sqrt,
                    impl.chunk_lookback,
                    impl.use_td,
                )
                if sig in warmed:
                    continue
                warmed.add(sig)
                device = key_cache.device
                max_kv = min(
                    model_runner.max_model_len, table.shape[1] * key_cache.shape[1]
                )
                max_reqs = min(model_runner.max_num_reqs, table.shape[0])
                max_tokens = min(model_runner.max_num_tokens, max_kv)
                shapes: list[tuple[int, int]] = []
                # Cover RDNA 3D NUM_SEGMENTS_PER_SEQ tiers (c=1,2,4,8,16 at q=1)
                # and WINSEG=False at SW=2048 (c=1,4,16 at q=2).
                for c in (1, 2, 4, 8, 16):
                    if c <= max_reqs:
                        shapes.append((c, 1))
                for c in (1, 4, 16):
                    if c <= max_reqs and c * 2 <= model_runner.max_num_tokens:
                        shapes.append((c, 2))
                # Cover 2D prefill Band 1 (q=65) and Band 2 (q=4096).
                for q_len in (65, min(4096, max_tokens)):
                    if 1 < q_len <= max_tokens and max_reqs >= 1:
                        shapes.append((1, q_len))
                seen_shapes: set[tuple[int, int]] = set()
                for c, q_len in shapes:
                    if (c, q_len) in seen_shapes:
                        continue
                    seen_shapes.add((c, q_len))
                    seq_len = min(max_kv, max(2049, q_len))
                    if seq_len < q_len:
                        continue
                    pages = torch.zeros_like(table[:c])
                    cu_seqlens_q = torch.arange(
                        0, (c + 1) * q_len, q_len, dtype=torch.int32, device=device
                    )
                    seqused_k = torch.full(
                        (c,), seq_len, dtype=torch.int32, device=device
                    )
                    q = key_cache.new_zeros((c * q_len, impl.num_heads, impl.head_size))
                    out = torch.empty_like(q)
                    descale_shape = (c, key_cache.shape[2])
                    unified_attention(
                        q=q,
                        k=key_cache,
                        v=value_cache,
                        out=out,
                        cu_seqlens_q=cu_seqlens_q,
                        max_seqlen_q=q_len,
                        seqused_k=seqused_k,
                        max_seqlen_k=seq_len,
                        softmax_scale=impl.scale,
                        causal=True,
                        alibi_slopes=impl.alibi_slopes,
                        use_alibi_sqrt=impl.use_alibi_sqrt,
                        window_size=impl.sliding_window,
                        block_table=pages,
                        softcap=impl.logits_soft_cap,
                        q_descale=None,
                        k_descale=layer._k_scale.expand(descale_shape),
                        v_descale=layer._v_scale.expand(descale_shape),
                        seq_threshold_3D=builder.seq_threshold_3D,
                        num_par_softmax_segments=builder.num_par_softmax_segments,
                        softmax_segm_output=builder.softmax_segm_output,
                        softmax_segm_max=builder.softmax_segm_max,
                        softmax_segm_expsum=builder.softmax_segm_expsum,
                        sinks=impl.sinks,
                        kv_quant_mode=impl._kv_quant_mode,
                        chunk_lookback=impl.chunk_lookback,
                        use_td=impl.use_td,
                        mm_prefix_clamp_sliding_window=getattr(
                            layer, "mm_prefix_clamp_sliding_window", False
                        ),
                    )


def _warmup_rdna_shared_kv_attention(model_runner: GPUModelRunner) -> None:
    if (
        not (
            envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_ATTN
            or (envs.VLLM_GLIMMER_TREE_DRAFT and envs.VLLM_GLIMMER_BATCHED_TREE)
        )
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx1100, on_gfx1151, on_gfx1201

    if not (on_gfx1100() or on_gfx1151() or on_gfx1201()):
        return

    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.attention.ops.glimmer_rdna_shared_kv_attn_flydsl import (
        warm_up_rdna_shared_kv_attention,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    layers = model_runner.compilation_config.static_forward_context
    warmed: set[tuple] = set()
    for attn_groups in model_runner.attn_groups:
        for attn_group in attn_groups:
            for name in attn_group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                cache = getattr(layer, "kv_cache", None)
                if (
                    not isinstance(impl, TritonAttentionImpl)
                    or impl.attn_type != AttentionType.DECODER
                    or not isinstance(cache, torch.Tensor)
                    or impl._kv_quant_mode != KVQuantMode.NONE
                    or cache.dtype != torch.bfloat16
                    or impl.head_size != 128
                    or impl.num_heads != 16 * impl.num_kv_heads
                    or cache.ndim not in (4, 5)
                    or cache.shape[2] not in (16, 32, 64)
                ):
                    continue
                win = impl.sliding_window[0] if impl.sliding_window[0] >= 0 else -1
                sc = float(impl.logits_soft_cap or 0.0)
                sk_dt = impl.sinks.dtype if impl.sinks is not None else None
                sig = (
                    impl.num_heads,
                    impl.num_kv_heads,
                    cache.shape[2],
                    win,
                    sc,
                    sk_dt,
                )
                if sig in warmed:
                    continue
                warmed.add(sig)
                warm_up_rdna_shared_kv_attention(
                    cache.device,
                    num_q_heads=impl.num_heads,
                    num_kv_heads=impl.num_kv_heads,
                    page_sizes=(cache.shape[2],),
                    windows=(win,),
                    softcaps=(sc,),
                    sinks_dtypes=(sk_dt,),
                    m_list=(1, 4, 8, 16),
                    tree_modes=(0, 1, 2),
                    all_m_tree_mode1=bool(envs.VLLM_GLIMMER_BATCHED_TREE),
                )


def _warmup_rdna_shared_kv_v2(model_runner: GPUModelRunner) -> None:
    if not envs.VLLM_ROCM_GLIMMER_RDNA_SHARED_KV_V2 or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx1100, on_gfx1151, on_gfx1201

    if not (on_gfx1100() or on_gfx1151() or on_gfx1201()):
        return

    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.attention.ops.shared_kv_rdna_v2_flydsl import (
        warm_up_shared_kv_rdna_v2,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    layers = model_runner.compilation_config.static_forward_context
    warmed: set[tuple] = set()
    for attn_groups in model_runner.attn_groups:
        for attn_group in attn_groups:
            for name in attn_group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                cache = getattr(layer, "kv_cache", None)
                if (
                    not isinstance(impl, TritonAttentionImpl)
                    or impl.attn_type != AttentionType.DECODER
                    or not isinstance(cache, torch.Tensor)
                    or cache.ndim not in (4, 5)
                    or cache.dtype != torch.bfloat16
                    or impl._kv_quant_mode != KVQuantMode.NONE
                    or impl.head_size != 128
                    or impl.num_heads != 16 * impl.num_kv_heads
                    or cache.shape[2] not in (16, 32, 64)
                    or (
                        impl.sliding_window[0] >= 0
                        and not (
                            envs.VLLM_GLIMMER_BATCHED_TREE
                            and impl.sliding_window[1] == 0
                        )
                    )
                ):
                    continue
                win = impl.sliding_window[0] if impl.sliding_window[0] >= 0 else -1
                sc = float(impl.logits_soft_cap or 0.0)
                sk_dt = impl.sinks.dtype if impl.sinks is not None else None
                sig = (
                    impl.num_heads,
                    impl.num_kv_heads,
                    cache.shape[2],
                    win,
                    sc,
                    sk_dt,
                )
                if sig in warmed:
                    continue
                warmed.add(sig)
                warm_up_shared_kv_rdna_v2(
                    cache.device,
                    num_q_heads=impl.num_heads,
                    num_kv_heads=impl.num_kv_heads,
                    page_sizes=(cache.shape[2],),
                    windows=(win,),
                    softcaps=(sc,),
                    sinks_dtypes=(sk_dt,),
                    m_list=(1, 4, 8, 16),
                    tree_modes=(0, 1, 2) if win >= 0 else (0, 1, 2, 3),
                    all_m_tree_mode1=bool(envs.VLLM_GLIMMER_BATCHED_TREE),
                )


def _warmup_rdna_c1_launch_fusion(model_runner: GPUModelRunner) -> None:
    if torch.version.hip is None or not (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT
        or envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SANDWICH_QUANT_V2
    ):
        return
    if (
        getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.models.muse_glimmer.amd.rdna_c1_launch_fusion_flydsl import (
        is_rdna_c1_supported,
        warm_up_rdna_c1_launch_fusion,
    )

    device = model_runner.device
    if not is_rdna_c1_supported(device):
        return

    text_cfg = getattr(
        model_runner.model_config.hf_config,
        "text_config",
        model_runner.model_config.hf_config,
    )
    tp_size = model_runner.vllm_config.parallel_config.tensor_parallel_size
    num_q_heads = int(text_cfg.num_attention_heads) // tp_size
    num_kv_heads = max(1, int(text_cfg.num_key_value_heads) // tp_size)
    hidden_size = int(text_cfg.hidden_size)

    post_dtype = torch.bfloat16
    pre_dtype = torch.bfloat16
    for module in model_runner.model.modules():
        if hasattr(module, "post_attention_layernorm") and hasattr(
            module, "pre_feedforward_layernorm"
        ):
            post_dtype = module.post_attention_layernorm.weight.dtype
            pre_dtype = module.pre_feedforward_layernorm.weight.dtype
            break

    ar_ring_mask = 0
    ar_slot_stride_bytes = 0
    ar_rank = 0
    if tp_size == 2:
        from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm

        rdna_comm = _get_active_rdna_comm()
        if rdna_comm is not None:
            ar_ring_mask = int(getattr(rdna_comm, "ring_mask", 31))
            ar_slot_stride_bytes = int(getattr(rdna_comm, "slot_stride_bytes", 0))
            ar_rank = int(getattr(rdna_comm, "rank", 0))

    warm_up_rdna_c1_launch_fusion(
        device,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        hidden_size=hidden_size,
        tp_size=tp_size,
        post_dtype=post_dtype,
        pre_dtype=pre_dtype,
        ar_ring_mask=ar_ring_mask,
        ar_slot_stride_bytes=ar_slot_stride_bytes,
        ar_rank=ar_rank,
    )


def _warmup_rdna_tree_kernels(model_runner: GPUModelRunner) -> None:
    if (
        not envs.VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX
        or torch.version.hip is None
        or not model_runner._glimmer_tree_enabled
    ):
        return
    from vllm.platforms.rocm import _ON_GFX950

    if _ON_GFX950:
        return
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_rdna_flydsl import (
        warm_up_rdna_tree_kernels,
    )

    warm_up_rdna_tree_kernels(model_runner.device)


def _warmup_rdna_drafter_v3_ar_v2(model_runner: GPUModelRunner) -> None:
    """Pre-compile RDNA Drafter W4A16 v3 and TP2 P2P AR v2 -> 0 late JIT."""
    if torch.version.hip is None:
        return
    want_d1 = envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3
    want_d2 = envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2
    if not (want_d1 or want_d2):
        return
    from vllm.platforms.rocm import on_gfx1100, on_gfx1151, on_gfx1201

    is_g12 = on_gfx1201()
    is_g1100 = on_gfx1100()
    is_g1151 = on_gfx1151()
    if not (is_g12 or is_g1100 or is_g1151):
        return

    if want_d1:
        from vllm.model_executor.layers.quantization.fractional_q4 import (
            FractionalQ4LinearMethod,
        )
        from vllm.models.muse_glimmer.amd.int4_rdna_drafter_w4a16_v3_flydsl import (
            warm_up_drafter_w4a16_v3,
        )

        roots = [model_runner.model]
        spec = getattr(model_runner, "speculator", None)
        if spec is not None:
            for attr in ("model", "draft_model"):
                sub = getattr(spec, attr, None)
                if sub is not None:
                    roots.append(sub)
        seen_shapes: set[tuple[torch.device, int, int]] = set()
        for root in roots:
            if not isinstance(root, torch.nn.Module):
                continue
            for mod in root.modules():
                qm = getattr(mod, "quant_method", None)
                if not (
                    isinstance(qm, FractionalQ4LinearMethod)
                    and not qm.quantize_activations
                    and getattr(mod, "glimmer_native_int4", False)
                ):
                    continue
                qw = getattr(mod, "weight_packed", None)
                ws = getattr(mod, "weight_scale", None)
                off = getattr(mod, "weight_offset", None)
                if qw is None or ws is None or off is None or not qw.is_cuda:
                    continue
                sig = (qw.device, int(ws.shape[0]), int(qw.shape[1] * 2))
                if sig in seen_shapes:
                    continue
                seen_shapes.add(sig)
                warm_up_drafter_w4a16_v3(
                    qw.data,
                    ws.data,
                    off.data,
                    is_gfx12=is_g12,
                    centered=not is_g12,
                    is_strix=is_g1151,
                )

    if want_d2 and (is_g12 or is_g1100):
        from vllm.models.muse_glimmer.amd.fuse_mlp_serving import (
            _get_active_rdna_comm,
        )
        from vllm.models.muse_glimmer.amd.rdna_tp2_ar_v2_flydsl import (
            warm_up_rdna_tp2_ar_v2,
        )

        rdna_comm = _get_active_rdna_comm()
        if rdna_comm is not None and getattr(rdna_comm, "ar_v2_enabled", False):
            norm_sigs: set[tuple[torch.dtype, torch.dtype, float, float]] = set()
            for mod in model_runner.model.modules():
                post = getattr(mod, "post_attention_layernorm", None)
                pre = getattr(mod, "pre_feedforward_layernorm", None)
                if post is not None and pre is not None:
                    norm_sigs.add(
                        (
                            pre.weight.dtype,
                            post.weight.dtype,
                            float(post.variance_epsilon),
                            float(pre.variance_epsilon),
                        )
                    )
                post_ff = getattr(mod, "post_feedforward_layernorm", None)
                in_ln = getattr(mod, "input_layernorm", None)
                if post_ff is not None and in_ln is not None:
                    norm_sigs.add(
                        (
                            in_ln.weight.dtype,
                            post_ff.weight.dtype,
                            float(post_ff.variance_epsilon),
                            float(in_ln.variance_epsilon),
                        )
                    )
            if not norm_sigs:
                norm_sigs.add((torch.bfloat16, torch.bfloat16, 1e-8, 1e-5))
            for w_dt, p_dt, eps_p, eps_pre in norm_sigs:
                warm_up_rdna_tp2_ar_v2(
                    model_runner.device,
                    rank=rdna_comm.rank,
                    weight_dtype=w_dt,
                    post_dtype=p_dt,
                    eps_post=eps_p,
                    eps_pre=eps_pre,
                    arch=rdna_comm.arch,
                )


def _warmup_xtx_m16_v4(model_runner: GPUModelRunner) -> None:
    """Precompile gfx1100 M<=16 W4A8 & SwiGLU v4 kernels (`0` late JIT)."""
    if not envs.VLLM_ROCM_GLIMMER_XTX_M16_V4 or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx1100

    if not on_gfx1100():
        return
    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4LinearMethod,
    )
    from vllm.models.muse_glimmer.amd.int4_xtx_m16_v4_flydsl import (
        warm_up_xtx_m16_v4_swiglu,
        warm_up_xtx_m16_v4_w4a8,
    )

    tp_size = model_runner.vllm_config.parallel_config.tensor_parallel_size
    seen_w4: set[tuple[torch.device, int, int]] = set()
    seen_sw: set[tuple[torch.device, int, int, bool, bool]] = set()
    for mod in model_runner.model.modules():
        qm = getattr(mod, "quant_method", None)
        if not (
            isinstance(qm, FractionalQ4LinearMethod)
            and qm.quantize_activations
            and getattr(mod, "glimmer_native_int4", False)
        ):
            continue
        qw = getattr(mod, "weight_packed", None)
        ws = getattr(mod, "weight_scale", None)
        off = getattr(mod, "weight_offset", None)
        if qw is None or ws is None or off is None or not qw.is_cuda:
            continue
        n, k = int(ws.shape[0]), int(qw.shape[1] * 2)
        sig_w4 = (qw.device, n, k)
        if sig_w4 not in seen_w4:
            seen_w4.add(sig_w4)
            warm_up_xtx_m16_v4_w4a8(qw.data, ws.data, off.data)
        if n in (19968, 39936) and k == 6656:
            for parallel in ((False, True) if tp_size > 1 else (False,)):
                for sr in (False, True):
                    sig_sw = (qw.device, n, k, parallel, sr)
                    if sig_sw not in seen_sw:
                        seen_sw.add(sig_sw)
                        warm_up_xtx_m16_v4_swiglu(
                            qw.data,
                            ws.data,
                            off.data,
                            parallel=parallel,
                            single_round=sr,
                        )


def _warmup_rdna_sampled_tree(model_runner: GPUModelRunner) -> None:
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


def _warmup_rdna_tp2_fused_scale(model_runner: GPUModelRunner) -> None:
    """Pre-compile TP2 P2P fused shared-scale quantizers -> 0 late JIT."""
    if (
        not envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR
        or torch.version.hip is None
    ):
        return
    if (
        getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    tp_size = model_runner.vllm_config.parallel_config.tensor_parallel_size
    if tp_size != 2:
        return
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm
    from vllm.models.muse_glimmer.amd.rdna_tp2_fused_scale_flydsl import (
        is_rdna_tp2_fused_scale_supported,
        warm_up_rdna_tp2_fused_scale,
    )

    device = model_runner.device
    if not is_rdna_tp2_fused_scale_supported(device):
        return
    rdna_comm = _get_active_rdna_comm()
    if rdna_comm is None or not getattr(rdna_comm, "scale_p2p_enabled", False):
        return
    text_cfg = getattr(
        model_runner.model_config.hf_config,
        "text_config",
        model_runner.model_config.hf_config,
    )
    gate_width = (int(text_cfg.num_attention_heads) // tp_size) * int(
        getattr(text_cfg, "head_dim", 128)
    )
    mlp_width = int(text_cfg.intermediate_size) // tp_size
    warm_up_rdna_tp2_fused_scale(
        device,
        gate_width=gate_width,
        mlp_width=mlp_width,
        rank=rdna_comm.rank,
        arch=rdna_comm.arch,
    )


def _warmup_rdna_tp2_ar_v3(model_runner: GPUModelRunner) -> None:
    """Pre-compile TP2 P2P AR v3 kernels (reduce + 8w/13w swq) -> 0 late JIT."""
    if (
        not envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3
        or torch.version.hip is None
    ):
        return
    if (
        getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    if model_runner.vllm_config.parallel_config.tensor_parallel_size != 2:
        return
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm
    from vllm.models.muse_glimmer.amd.rdna_tp2_ar_v3_flydsl import (
        is_rdna_tp2_ar_v3_supported,
        warm_up_rdna_tp2_ar_v3,
    )

    device = model_runner.device
    if not is_rdna_tp2_ar_v3_supported(device):
        return
    rdna_comm = _get_active_rdna_comm()
    if rdna_comm is None or not getattr(rdna_comm, "ar_v3_enabled", False):
        return
    norm_sigs: set[tuple[torch.dtype, torch.dtype, float, float]] = set()
    for mod in model_runner.model.modules():
        post = getattr(mod, "post_attention_layernorm", None)
        pre = getattr(mod, "pre_feedforward_layernorm", None)
        if post is not None and pre is not None:
            norm_sigs.add(
                (
                    pre.weight.dtype,
                    post.weight.dtype,
                    float(post.variance_epsilon),
                    float(pre.variance_epsilon),
                )
            )
        post_ff = getattr(mod, "post_feedforward_layernorm", None)
        in_ln = getattr(mod, "input_layernorm", None)
        if post_ff is not None and in_ln is not None:
            norm_sigs.add(
                (
                    in_ln.weight.dtype,
                    post_ff.weight.dtype,
                    float(post_ff.variance_epsilon),
                    float(in_ln.variance_epsilon),
                )
            )
    if not norm_sigs:
        norm_sigs.add((torch.bfloat16, torch.bfloat16, 1e-8, 1e-5))
    for w_dt, p_dt, eps_p, eps_pre in norm_sigs:
        warm_up_rdna_tp2_ar_v3(
            device,
            rank=rdna_comm.rank,
            weight_dtype=w_dt,
            post_dtype=p_dt,
            eps_post=eps_p,
            eps_pre=eps_pre,
            arch=rdna_comm.arch,
        )


def _warmup_rdna_tp2_p2p_bcast(model_runner: GPUModelRunner) -> None:
    """Pre-compile TP2 P2P broadcast send/recv kernels -> 0 late JIT."""
    if (
        not envs.VLLM_ROCM_RDNA_TP2_P2P_BROADCAST
        or not envs.VLLM_GLIMMER_TREE_DRAFT
        or torch.version.hip is None
    ):
        return
    if (
        model_runner.vllm_config.scheduler_config.max_num_seqs != 1
        and not envs.VLLM_GLIMMER_BATCHED_TREE
    ):
        return
    if model_runner.vllm_config.parallel_config.tensor_parallel_size != 2:
        return
    from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
        warm_up_rdna_tp2_p2p_bcast,
    )
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm

    rdna_comm = _get_active_rdna_comm()
    if rdna_comm is None or not rdna_comm.ensure_bcast_p2p():
        return
    warm_up_rdna_tp2_p2p_bcast(model_runner.device, arch=rdna_comm.arch)


def _warmup_strix_m64_single_load(model_runner: GPUModelRunner) -> None:
    """Precompile Strix Halo M>=32 single-load paired-plane kernels (0 late JIT)."""
    if (
        not envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return

    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4LinearMethod,
    )
    from vllm.models.muse_glimmer.amd.int4_strix_m64_single_load_flydsl import (
        warm_up_strix_m64_swiglu,
        warm_up_strix_m64_w4a8,
    )

    seen_shapes: set[tuple[torch.device, int, int]] = set()
    for mod in model_runner.model.modules():
        qm = getattr(mod, "quant_method", None)
        if not (
            isinstance(qm, FractionalQ4LinearMethod)
            and qm.quantize_activations
            and getattr(mod, "glimmer_native_int4", False)
        ):
            continue
        qw = getattr(mod, "weight_packed", None)
        ws = getattr(mod, "weight_scale", None)
        off = getattr(mod, "weight_offset", None)
        if qw is None or ws is None or off is None or not qw.is_cuda:
            continue
        n, k = int(ws.shape[0]), int(qw.shape[1] * 2)
        sig = (qw.device, n, k)
        if sig in seen_shapes:
            continue
        seen_shapes.add(sig)
        if (n, k) == (39936, 6656):
            warm_up_strix_m64_swiglu(qw.data, ws.data, off.data)
        else:
            warm_up_strix_m64_w4a8(qw.data, ws.data, off.data)


def _warmup_xtx_long_decode_attn_v2(model_runner: GPUModelRunner) -> None:
    """Precompile gfx1100 long-context global decode attention v2 (0 late JIT)."""
    if (
        not envs.VLLM_ROCM_GLIMMER_XTX_LONG_DECODE_ATTN_V2
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx1100

    if not on_gfx1100():
        return
    from vllm.v1.attention.ops.xtx_long_decode_attn_v2_flydsl import (
        warm_up_xtx_long_decode_attn_v2,
    )

    layers = model_runner.compilation_config.static_forward_context
    seen: set[tuple[torch.device, int, int]] = set()
    for attn_groups in model_runner.attn_groups:
        for attn_group in attn_groups:
            for name in attn_group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                cache = getattr(layer, "kv_cache", None)
                if (
                    impl is None
                    or not isinstance(cache, torch.Tensor)
                    or cache.ndim != 4
                    or cache.dtype != torch.bfloat16
                    or getattr(impl, "head_size", 0) != 128
                ):
                    continue
                hkv = int(cache.shape[1])
                bs = int(cache.shape[2])
                if hkv not in (1, 2) or bs not in (16, 64):
                    continue
                sig = (cache.device, hkv, bs)
                if sig in seen:
                    continue
                seen.add(sig)
                warm_up_xtx_long_decode_attn_v2(
                    cache.device, num_kv_heads=hkv, block_sizes=(bs,)
                )
                full = envs.VLLM_ROCM_GLIMMER_XTX_DECODE_ATTN_V3
                swa = envs.VLLM_ROCM_GLIMMER_XTX_DECODE_ATTN_V3_SWA
                if hkv == 2 and bs == 16 and (full or swa):
                    from vllm.v1.attention.ops.xtx_decode_attn_v3_flydsl import (
                        FULL_PLANS,
                        warm_up_xtx_decode_v3,
                    )

                    warm_up_xtx_decode_v3(cache.device, FULL_PLANS[full], swa)


def _warmup_xtx_prefill_attn_v2(model_runner: GPUModelRunner) -> None:
    """Precompile gfx1100 chunked prefill attention v2 (0 late JIT)."""
    want_full = envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_ATTN_V2
    want_swa = envs.VLLM_ROCM_GLIMMER_XTX_PREFILL_SWA_V2
    if not (want_full or want_swa) or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx1100

    if not on_gfx1100():
        return
    from vllm.v1.attention.ops.xtx_prefill_attn_v2_flydsl import (
        warm_up_xtx_prefill_attn_v2,
    )

    layers = model_runner.compilation_config.static_forward_context
    seen: set[tuple[torch.device, int, int, int]] = set()
    for attn_groups in model_runner.attn_groups:
        for attn_group in attn_groups:
            for name in attn_group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                cache = getattr(layer, "kv_cache", None)
                if (
                    impl is None
                    or not isinstance(cache, torch.Tensor)
                    or cache.ndim != 4
                    or cache.dtype != torch.bfloat16
                    or getattr(impl, "head_size", 0) != 128
                ):
                    continue
                sw = getattr(impl, "sliding_window", (-1, -1))
                if sw[0] < 0:
                    if not want_full:
                        continue
                    win = 0
                elif sw[0] == 2047 and sw[1] == 0:
                    if not want_swa:
                        continue
                    win = 2048
                else:
                    continue
                hkv = int(cache.shape[1])
                bs = int(cache.shape[2])
                if hkv not in (1, 2) or bs not in (16, 64):
                    continue
                sig = (cache.device, hkv, bs, win)
                if sig in seen:
                    continue
                seen.add(sig)
                warm_up_xtx_prefill_attn_v2(
                    cache.device, num_kv_heads=hkv, block_size=bs, windows=(win,)
                )


def _warmup_strix_prefill_attn_v2(model_runner: GPUModelRunner) -> None:
    """Precompile Strix Halo FlyDSL prefill attention v2 kernels (0 late JIT)."""
    want_full = envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_ATTN_V2
    want_swa = envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_SWA_V2
    if not (want_full or want_swa) or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.attention.ops.strix_prefill_attn_v2_flydsl import (
        warm_up_strix_prefill_attn_v2,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    layers = model_runner.compilation_config.static_forward_context
    warmed: set[tuple[int, int, int]] = set()
    for attn_groups in model_runner.attn_groups:
        for attn_group in attn_groups:
            for name in attn_group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                cache = getattr(layer, "kv_cache", None)
                if (
                    not isinstance(impl, TritonAttentionImpl)
                    or impl.attn_type != AttentionType.DECODER
                    or not isinstance(cache, torch.Tensor)
                    or cache.ndim != 4
                    or cache.dtype != torch.bfloat16
                    or impl._kv_quant_mode != KVQuantMode.NONE
                    or impl.head_size != 128
                    or impl.num_heads != 16 * impl.num_kv_heads
                    or impl.num_kv_heads not in (1, 2)
                    or cache.shape[2] not in (16, 64)
                ):
                    continue
                if impl.sliding_window[0] < 0:
                    if not want_full:
                        continue
                    win = 0
                elif impl.sliding_window[0] == 2047 and impl.sliding_window[1] == 0:
                    if not want_swa:
                        continue
                    win = 2048
                else:
                    continue
                sig = (int(impl.num_kv_heads), int(cache.shape[2]), win)
                if sig in warmed:
                    continue
                warmed.add(sig)
                warm_up_strix_prefill_attn_v2(
                    cache.device,
                    num_kv_heads=sig[0],
                    block_size=sig[1],
                    windows=(win,),
                )


def _warmup_strix_long_decode_attn_v2(model_runner: GPUModelRunner) -> None:
    """Precompile Strix Halo gfx1151 full & SWA decode v2 (0 late JIT)."""
    use_long = bool(envs.VLLM_ROCM_GLIMMER_STRIX_LONG_DECODE_ATTN_V2)
    use_swa = bool(envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2)
    if (not use_long and not use_swa) or torch.version.hip is None:
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return
    from vllm.v1.attention.ops.strix_long_decode_attn_v2_flydsl import (
        warm_up_strix_long_decode_attn_v2,
    )

    include_full = use_long or (
        use_swa and envs.VLLM_ROCM_GLIMMER_STRIX_SWA_DECODE_V2_FULL_MIN_SEQ >= 0
    )
    layers = model_runner.compilation_config.static_forward_context
    seen: set[tuple[torch.device, int, int]] = set()
    for attn_groups in model_runner.attn_groups:
        for attn_group in attn_groups:
            for name in attn_group.layer_names:
                layer = layers[name]
                impl = getattr(layer, "impl", None)
                cache = getattr(layer, "kv_cache", None)
                if (
                    impl is None
                    or not isinstance(cache, torch.Tensor)
                    or cache.ndim != 4
                    or cache.dtype != torch.bfloat16
                    or getattr(impl, "head_size", 0) != 128
                ):
                    continue
                hkv = int(cache.shape[1])
                bs = int(cache.shape[2])
                if hkv not in (1, 2) or bs not in (16, 64):
                    continue
                sig = (cache.device, hkv, bs)
                if sig in seen:
                    continue
                seen.add(sig)
                warm_up_strix_long_decode_attn_v2(
                    cache.device,
                    num_kv_heads=hkv,
                    block_sizes=(bs,),
                    include_full=include_full,
                    include_swa=use_swa,
                )


def _warmup_strix_midm_iu8_v2(model_runner: GPUModelRunner) -> None:
    """Precompile Strix Halo M=32..511 iu8 W4A8 and fused SwiGLU kernels."""
    if (
        not (
            envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
            or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
        )
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return

    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4LinearMethod,
    )
    from vllm.models.muse_glimmer.amd.int4_strix_midm_iu8_v2_flydsl import (
        warm_up_strix_midm_iu8_v2_swiglu,
        warm_up_strix_midm_iu8_v2_w4a8,
    )

    seen_shapes: set[tuple[torch.device, int, int]] = set()
    for mod in model_runner.model.modules():
        qm = getattr(mod, "quant_method", None)
        if not (
            isinstance(qm, FractionalQ4LinearMethod)
            and qm.quantize_activations
            and getattr(mod, "glimmer_native_int4", False)
        ):
            continue
        qw = getattr(mod, "weight_packed", None)
        ws = getattr(mod, "weight_scale", None)
        off = getattr(mod, "weight_offset", None)
        if qw is None or ws is None or off is None or not qw.is_cuda:
            continue
        n, k = int(ws.shape[0]), int(qw.shape[1] * 2)
        sig = (qw.device, n, k)
        if sig in seen_shapes:
            continue
        seen_shapes.add(sig)
        if (n, k) == (39936, 6656):
            warm_up_strix_midm_iu8_v2_swiglu(qw.data, ws.data, off.data)
        else:
            warm_up_strix_midm_iu8_v2_w4a8(qw.data, ws.data, off.data)


def _warmup_strix_midm_v1(model_runner: GPUModelRunner) -> None:
    """Precompile Strix Halo M=32..256 single-load mid-M kernels (0 late JIT)."""
    if (
        not envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return

    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4LinearMethod,
    )
    from vllm.models.muse_glimmer.amd.int4_strix_midm_flydsl import (
        warm_up_strix_midm_swiglu,
        warm_up_strix_midm_w4a8,
    )

    seen_shapes: set[tuple[torch.device, int, int]] = set()
    for mod in model_runner.model.modules():
        qm = getattr(mod, "quant_method", None)
        if not (
            isinstance(qm, FractionalQ4LinearMethod)
            and qm.quantize_activations
            and getattr(mod, "glimmer_native_int4", False)
        ):
            continue
        qw = getattr(mod, "weight_packed", None)
        ws = getattr(mod, "weight_scale", None)
        off = getattr(mod, "weight_offset", None)
        if qw is None or ws is None or off is None or not qw.is_cuda:
            continue
        n, k = int(ws.shape[0]), int(qw.shape[1] * 2)
        sig = (qw.device, n, k)
        if sig in seen_shapes:
            continue
        seen_shapes.add(sig)
        if (n, k) == (39936, 6656):
            warm_up_strix_midm_swiglu(qw.data, ws.data, off.data)
        else:
            warm_up_strix_midm_w4a8(qw.data, ws.data, off.data)


def _warmup_strix_prefill_w4a8_v1(model_runner: GPUModelRunner) -> None:
    """Precompile Strix Halo M>=512 zero-planes single-load W4A8/SwiGLU v1."""
    if (
        not envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1
        or torch.version.hip is None
    ):
        return
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        return

    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4LinearMethod,
    )
    from vllm.models.muse_glimmer.amd.int4_strix_prefill_w4a8_v1_flydsl import (
        warm_up_strix_prefill_swiglu,
        warm_up_strix_prefill_w4a8,
    )

    seen_shapes: set[tuple[torch.device, int, int]] = set()
    for mod in model_runner.model.modules():
        qm = getattr(mod, "quant_method", None)
        if not (
            isinstance(qm, FractionalQ4LinearMethod)
            and qm.quantize_activations
            and getattr(mod, "glimmer_native_int4", False)
        ):
            continue
        qw = getattr(mod, "weight_packed", None)
        ws = getattr(mod, "weight_scale", None)
        off = getattr(mod, "weight_offset", None)
        if qw is None or ws is None or off is None or not qw.is_cuda:
            continue
        n, k = int(ws.shape[0]), int(qw.shape[1] * 2)
        sig = (qw.device, n, k)
        if sig in seen_shapes:
            continue
        seen_shapes.add(sig)
        if (n, k) == (39936, 6656):
            warm_up_strix_prefill_swiglu(qw.data, ws.data, off.data)
        else:
            warm_up_strix_prefill_w4a8(qw.data, ws.data, off.data)


def warmup_rdna_target_qk_cache(model_runner: GPUModelRunner) -> None:
    for layer in model_runner.model.modules():
        if getattr(layer, "fuse_rdna_qk_cache", False) and (
            supports_rdna_qk_cache_page_size(layer.attn.kv_cache)
        ):
            from vllm.models.muse_glimmer.amd.target_qknorm_rope_kv_flydsl import (
                warmup,
            )

            warmup(
                model_runner.device,
                layer.num_heads,
                layer.qk_norm.variance_epsilon,
                layer.scale_query_by,
            )
            break


def warmup_rdna_common(model_runner: GPUModelRunner) -> None:
    """Run warmups shared across RDNA3 / Strix Halo / RDNA4 chips."""
    _warmup_rdna_unified_attention(model_runner)
    _warmup_rdna_shared_kv_attention(model_runner)
    _warmup_rdna_shared_kv_v2(model_runner)
    _warmup_xtx_long_decode_attn_v2(model_runner)
    _warmup_xtx_prefill_attn_v2(model_runner)
    _warmup_strix_prefill_attn_v2(model_runner)
    _warmup_strix_long_decode_attn_v2(model_runner)
    _warmup_rdna_c1_launch_fusion(model_runner)
    _warmup_rdna_tree_kernels(model_runner)
    _warmup_rdna_drafter_v3_ar_v2(model_runner)
    _warmup_rdna_tp2_fused_scale(model_runner)
    _warmup_rdna_tp2_ar_v3(model_runner)
    _warmup_rdna_tp2_p2p_bcast(model_runner)
    _warmup_xtx_m16_v4(model_runner)
    _warmup_strix_m64_single_load(model_runner)
    _warmup_strix_midm_iu8_v2(model_runner)
    _warmup_strix_midm_v1(model_runner)
    _warmup_strix_prefill_w4a8_v1(model_runner)
    _warmup_rdna_sampled_tree(model_runner)
