# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA4 (gfx1201 / Radeon AI PRO R9700) Glimmer kernel warmup routines."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.models.muse_glimmer.amd.warmup_rdna_common import warmup_rdna_common

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _warmup_rdna4_w4a8_v3(model_runner: GPUModelRunner) -> None:
    if (
        torch.version.hip is None
        or not envs.VLLM_ROCM_GLIMMER_RDNA4_W4A8_V3
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.models.muse_glimmer.amd import int4_rdna4_v3_flydsl

    warmed: set[tuple[int, int]] = set()
    for module in model_runner.model.modules():
        if not getattr(module, "glimmer_int4_native_w4a8", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if sig in warmed:
            continue
        warmed.add(sig)
        if envs.VLLM_ROCM_GLIMMER_INT4_TP:
            int4_rdna4_v3_flydsl.warm_up_v3_pins(qw, ws, off)
        else:
            int4_rdna4_v3_flydsl.warm_up_pinned_v3(qw, ws, off)


def _warmup_rdna4_iu4_swiglu_v3(model_runner: GPUModelRunner) -> None:
    if (
        torch.version.hip is None
        or not envs.VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3
        or not envs.VLLM_ROCM_GLIMMER_INT4_TP
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.models.muse_glimmer.amd import int4_rdna4_iu4_swiglu_flydsl

    warmed: set[tuple[int, int]] = set()
    for module in model_runner.model.modules():
        if not getattr(module, "glimmer_rdna4_swiglu_v2", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if sig != (19968, 6656) or sig in warmed:
            continue
        warmed.add(sig)
        int4_rdna4_iu4_swiglu_flydsl.warm_up_iu4_swiglu_v3(qw, ws, off)


def _warmup_rdna4_v4_flydsl(model_runner: GPUModelRunner) -> None:
    use_m16 = envs.VLLM_ROCM_GLIMMER_RDNA4_W4A8_M16_V4
    use_c16 = envs.VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4
    if (
        torch.version.hip is None
        or not (use_m16 or use_c16)
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return

    warmed_m16: set[tuple[int, int]] = set()
    warmed_w4a8: set[tuple[int, int]] = set()
    warmed_sw: set[tuple[int, int, bool]] = set()
    for module in model_runner.model.modules():
        if not getattr(module, "glimmer_rdna4_native_w4a8", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if use_m16 and sig not in warmed_m16:
            from vllm.models.muse_glimmer.amd import int4_rdna4_m16_v4_flydsl

            warmed_m16.add(sig)
            int4_rdna4_m16_v4_flydsl.warm_up_m16_v4(qw, ws, off)
        if use_c16 and sig not in warmed_w4a8:
            from vllm.models.muse_glimmer.amd import int4_rdna4_c16_prefill_v4_flydsl

            warmed_w4a8.add(sig)
            int4_rdna4_c16_prefill_v4_flydsl.warm_up_w4a8_v4(qw, ws, off)
        if use_c16 and getattr(module, "glimmer_rdna4_c16_prefill_v4_swiglu", False):
            from vllm.models.muse_glimmer.amd import int4_rdna4_c16_prefill_v4_flydsl

            par = getattr(module, "tp_size", 1) == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP
            sw_sig = (sig[0], sig[1], par)
            if sw_sig not in warmed_sw:
                warmed_sw.add(sw_sig)
                for parallel in (False, True) if par else (False,):
                    int4_rdna4_c16_prefill_v4_flydsl.warm_up_swiglu_v4(
                        qw, ws, off, parallel=parallel, single_round=None
                    )


def _warmup_r9700_v5_flydsl(model_runner: GPUModelRunner) -> None:
    use_sw5 = envs.VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5
    use_w5 = envs.VLLM_ROCM_GLIMMER_R9700_W4A8_V5
    if (
        torch.version.hip is None
        or not (use_sw5 or use_w5)
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return

    warmed_w5: set[tuple[int, int]] = set()
    warmed_sw5: set[tuple[int, int, bool]] = set()
    for module in model_runner.model.modules():
        if not getattr(module, "glimmer_rdna4_native_w4a8", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if use_w5 and sig not in warmed_w5:
            from vllm.models.muse_glimmer.amd import int4_r9700_w4a8_v5_flydsl

            warmed_w5.add(sig)
            int4_r9700_w4a8_v5_flydsl.warm_up_w4a8_v5(qw, ws, off)
        if use_sw5 and getattr(module, "glimmer_r9700_swiglu_quant_v5", False):
            from vllm.models.muse_glimmer.amd import int4_r9700_swiglu_quant_v5_flydsl

            par = getattr(module, "tp_size", 1) == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP
            sw_sig = (sig[0], sig[1], par)
            if sw_sig not in warmed_sw5:
                warmed_sw5.add(sw_sig)
                int4_r9700_swiglu_quant_v5_flydsl.warm_up_swiglu_quant_v5(
                    qw, ws, off, parallel=par, single_round=None
                )


def _warmup_rdna4_prefill_attn_v2(model_runner: GPUModelRunner) -> None:
    want_full = envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2
    want_swa = envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2
    if (
        torch.version.hip is None
        or not (want_full or want_swa)
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.attention.ops.rdna4_prefill_attn_v2_flydsl import (
        warm_up_rdna4_prefill_attn_v2,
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
                sig = (impl.num_kv_heads, cache.shape[2], win)
                if sig in warmed:
                    continue
                warmed.add(sig)
                warm_up_rdna4_prefill_attn_v2(
                    cache.device,
                    num_kv_heads=impl.num_kv_heads,
                    block_size=cache.shape[2],
                    windows=(win,),
                )


def _warmup_r9700_largem_v6(model_runner: GPUModelRunner) -> None:
    use_all = envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6
    use_gu = envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6
    if (
        torch.version.hip is None
        or not (use_all or use_gu)
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.models.muse_glimmer.amd import int4_r9700_largem_gu_v6_flydsl as v6

    warmed_gu: set[tuple[int, int]] = set()
    warmed_lin: set[tuple[int, int]] = set()
    for module in model_runner.model.modules():
        if not getattr(module, "glimmer_rdna4_native_w4a8", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        is_gu = bool(getattr(module, "glimmer_rdna4_swiglu_v2", False))
        # Cache hit if already built at weight-load time; ensures 0 lazy packing!
        v6.prepack_layer_v6(qw, ws, off, is_gate_up=is_gu)
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if is_gu and sig not in warmed_gu:
            warmed_gu.add(sig)
            v6.warm_up_largem_gu_v6(qw, ws, off)
        elif use_all and not is_gu and sig not in warmed_lin:
            warmed_lin.add(sig)
            v6.warm_up_largem_lin_v6(qw, ws, off)


def _warmup_r9700_bw_midm_v1_flydsl(model_runner: GPUModelRunner) -> None:
    if (
        torch.version.hip is None
        or not envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.models.muse_glimmer.amd import int4_r9700_bw_midm_flydsl

    warmed_w: set[tuple[int, int]] = set()
    warmed_sw: set[tuple[int, int, bool]] = set()
    warmed_w4a16_sw: set[tuple[int, int]] = set()
    for module in model_runner.model.modules():
        if getattr(module, "glimmer_r9700_bw_midm_w4a16_swiglu", False):
            qw = getattr(module, "weight_packed", None)
            ws = getattr(module, "weight_scale", None)
            off = getattr(module, "weight_offset", None)
            if qw is not None and ws is not None and off is not None:
                sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
                if sig not in warmed_w4a16_sw:
                    warmed_w4a16_sw.add(sig)
                    int4_r9700_bw_midm_flydsl.warm_up_r9700_bw_midm_w4a16_swiglu(
                        qw, ws, off
                    )
        if not getattr(module, "glimmer_rdna4_native_w4a8", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if sig not in warmed_w:
            warmed_w.add(sig)
            int4_r9700_bw_midm_flydsl.warm_up_r9700_bw_midm_w4a8(qw, ws, off)
        if getattr(module, "glimmer_r9700_bw_midm_v1_swiglu", False):
            par = getattr(module, "tp_size", 1) == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP
            sw_sig = (sig[0], sig[1], par)
            if sw_sig not in warmed_sw:
                warmed_sw.add(sw_sig)
                int4_r9700_bw_midm_flydsl.warm_up_r9700_bw_midm_swiglu(
                    qw, ws, off, parallel=par, single_rounds=(False, True)
                )


def _warmup_r9700_midm_v1_flydsl(model_runner: GPUModelRunner) -> None:
    if (
        torch.version.hip is None
        or not envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.models.muse_glimmer.amd import int4_r9700_midm_flydsl

    warmed_w: set[tuple[int, int]] = set()
    warmed_sw: set[tuple[int, int, bool]] = set()
    for module in model_runner.model.modules():
        if not getattr(module, "glimmer_rdna4_native_w4a8", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if sig not in warmed_w:
            warmed_w.add(sig)
            int4_r9700_midm_flydsl.warm_up_r9700_midm_w4a8(qw, ws, off)
        if getattr(module, "glimmer_r9700_midm_v1_swiglu", False):
            par = getattr(module, "tp_size", 1) == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP
            sw_sig = (sig[0], sig[1], par)
            if sw_sig not in warmed_sw:
                warmed_sw.add(sw_sig)
                int4_r9700_midm_flydsl.warm_up_r9700_midm_swiglu(
                    qw, ws, off, parallel=par, single_rounds=(False, True)
                )


def _warmup_r9700_largem_v6b(model_runner: GPUModelRunner) -> None:
    if (
        torch.version.hip is None
        or not envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B
        or getattr(model_runner.model_config.hf_config, "model_type", None)
        != "muse_glimmer"
    ):
        return
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return
    from vllm.models.muse_glimmer.amd import int4_r9700_largem_gu_v6_flydsl as v6
    from vllm.models.muse_glimmer.amd import int4_r9700_largem_v6b_flydsl as v6b

    warmed_gu: set[tuple[int, int, bool]] = set()
    warmed_lin: set[tuple[int, int]] = set()
    for module in model_runner.model.modules():
        if not getattr(module, "glimmer_rdna4_native_w4a8", False):
            continue
        qw = getattr(module, "weight_packed", None)
        ws = getattr(module, "weight_scale", None)
        off = getattr(module, "weight_offset", None)
        if qw is None or ws is None or off is None:
            continue
        is_gu = bool(getattr(module, "glimmer_rdna4_swiglu_v2", False))
        # Ensure FP32 factor sidecar is cached for every layer (0 lazy packing!)
        if 256 <= int(ws.shape[0]) <= 65536 and int(ws.shape[0]) % 32 == 0:
            v6.get_f32_factor_sidecar(ws, off)
        sig = (int(ws.shape[0]), int(qw.shape[1] * 2))
        if is_gu:
            par = getattr(module, "tp_size", 1) == 2 and envs.VLLM_ROCM_GLIMMER_INT4_TP
            gu_sig = (sig[0], sig[1], par)
            if gu_sig not in warmed_gu:
                warmed_gu.add(gu_sig)
                v6b.warm_up_largem_gu_v6b(
                    qw, ws, off, parallel=par, single_rounds=(False, True)
                )
        elif sig not in warmed_lin:
            warmed_lin.add(sig)
            v6b.warm_up_largem_lin_v6b(qw, ws, off)


def warmup(model_runner: GPUModelRunner) -> None:
    """Run all RDNA4 (gfx1201) Glimmer pre-capture warmup routines."""
    warmup_rdna_common(model_runner)
    _warmup_rdna4_w4a8_v3(model_runner)
    _warmup_rdna4_iu4_swiglu_v3(model_runner)
    _warmup_rdna4_v4_flydsl(model_runner)
    _warmup_r9700_v5_flydsl(model_runner)
    _warmup_r9700_bw_midm_v1_flydsl(model_runner)
    _warmup_r9700_midm_v1_flydsl(model_runner)
    _warmup_rdna4_prefill_attn_v2(model_runner)
    _warmup_r9700_largem_v6(model_runner)
    _warmup_r9700_largem_v6b(model_runner)
