# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact MI355X (gfx950) INT4 D12 final-layer slab-pruning planner & runner.

On MI355X INT4 prefill (8K/32K/128K), layer 51's MLP (`gate_up` + `peak_quant`
+ `down_proj`) runs at full `M = 8192` even though only the sampled logit
row(s) (e.g., row `8191`) are consumed by `lm_head`.

Rather than substituting a small-M GEMM (which changes reduction order and
fails byte-exactness), this module keeps the EXACT full-M D12 `burst32` /
`burst40` kernels, K-rotation, XCD swizzle coordinates, and `peak_quant`
configuration, launching ONLY the workgroups covering the required 256-row
slab(s) (`31/32` of layer-51 MLP skipped -> `~2.7–3.1 ms` saved per 8K chunk,
100% bit-exact!).

Strictly gated OFF by default behind `VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.muse_glimmer.amd.int4 import (
    fused_gate_up_swiglu_enabled,
    has_cached_bf16_route,
)
from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d12_gfx950_flydsl import (
    D12_FUSED_SWIGLU_TILES,
    D12_STANDALONE_TILES,
    d12_tile_supports_slab_prune,
    int4_highm_i8_d12_swiglu_slab,
    int4_highm_i8_d12_w4a8_slab,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.common.kernels import boundary_norm
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.models.muse_glimmer.common.model import MuseGlimmerMLP, MuseGlimmerModel
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

logger = init_logger(__name__)
_D12_SPANS_KEY = "glimmer_mi355x_int4_d12_last_layer_spans"


def extract_needed_row_spans(batch: InputBatch) -> tuple[tuple[int, int], ...] | None:
    """Derive exact `[start, end)` row spans indexed by `logits_indices` on CPU.

    Uses `query_start_loc_np` and `cu_num_logits_np` directly (ZERO GPU sync!).
    Returns `None` if metadata is unavailable or inconsistent.
    """
    num_reqs = int(batch.num_reqs)
    q_loc = batch.query_start_loc_np
    cu_logits = batch.cu_num_logits_np
    if (
        num_reqs <= 0
        or q_loc is None
        or cu_logits is None
        or len(q_loc) < num_reqs + 1
        or len(cu_logits) < num_reqs + 1
    ):
        return None
    spans: list[tuple[int, int]] = []
    for r in range(num_reqs):
        n_log = int(cu_logits[r + 1] - cu_logits[r])
        if n_log <= 0:
            continue
        q_end = int(q_loc[r + 1])
        q_start = q_end - n_log
        if q_start < 0:
            return None
        spans.append((q_start, q_end))
    return tuple(spans)


def prepare_last_layer_d12(runner: GPUModelRunner, batch: InputBatch) -> None:
    """Publish CPU-computed logit row spans for D12 last-layer slab pruning."""
    if (
        not envs.VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER
        or not current_platform.is_rocm()
        or not batch.has_prefill
        or batch.decode_graph_eligible
        or batch.num_draft_tokens
        or not runner.is_last_pp_rank
        or runner.is_pooling_model
        or runner.aux_output_connector is not None
        or runner.pcp_manager is not None
        or runner.use_dcp
        or runner.lora_config is not None
        or runner.fast_prefill is not None
        or (runner.adaptive_verification is not None and batch.num_draft_tokens)
    ):
        return
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    if runner.speculator is not None and not (
        runner.use_aux_hidden_state_outputs
        and getattr(runner.speculator, "_speculator_name", None) == "DFlash2"
    ):
        return
    scoring: PromptLogprobsWorker | None = runner.prompt_logprobs_worker
    if scoring is not None and (
        scoring.uses_prompt_logprobs[batch.idx_mapping_np].any()
        or scoring.token_id_scores
    ):
        return
    spans = extract_needed_row_spans(batch)
    if spans is None:
        return
    if is_forward_context_available():
        get_forward_context().additional_kwargs[_D12_SPANS_KEY] = (
            spans,
            runner.speculator is not None,
        )


def get_last_layer_d12_spans(
    model: MuseGlimmerModel, rows: int
) -> tuple[tuple[int, int], ...] | None:
    """Return published needed row spans if final-layer D12 pruning is safe."""
    if (
        rows < 512
        or not envs.VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER
        or not envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2
        or not current_platform.is_rocm()
        or not is_forward_context_available()
        or not get_pp_group().is_last_rank
        or model.end_layer in model.aux_hidden_state_layers
    ):
        return None
    ctx = get_forward_context()
    if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return None
    payload = ctx.additional_kwargs.get(_D12_SPANS_KEY)
    if payload is None:
        return None
    spans, needs_aux = payload
    if needs_aux and not any(
        0 <= i < model.end_layer for i in model.aux_hidden_state_layers
    ):
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    return spans


def compute_d12_slabs(
    needed_spans: tuple[tuple[int, int], ...],
    m_rows: int,
    bm_gu: int,
    bm_dn: int,
) -> list[tuple[int, int, int, int]] | None:
    """Compute merged `(gu_start, gu_end, dn_start, dn_end)` slabs covering all
    `needed_spans`.

    Guarantees:
      - `dn_start % bm_dn == 0` and `dn_end = min(m_rows, k * bm_dn)`
      - `gu_start % bm_gu == 0`, `gu_start <= dn_start`, `gu_end >= dn_end`
      - Every slab satisfies `dn_end - dn_start >= 16` (preserving `boundary_norm`
        `THREADS=64` reduction invariance even on ragged trailing `m_rows`!)
      - Returns `[]` if `needed_spans` is empty (0 rows needed).
      - Returns `None` if total GU rows exceed `m_rows // 2` (fallback to full M).
    """
    if not needed_spans:
        return []
    raw_dn: list[tuple[int, int]] = []
    for s, e in needed_spans:
        if e <= s:
            continue
        if s < 0 or e > m_rows:
            return None
        dn_s = (s // bm_dn) * bm_dn
        dn_e = min(m_rows, (((e - 1) // bm_dn) + 1) * bm_dn)
        # Keep `dn_e - dn_s >= 16` so `boundary_norm` uses identical THREADS=64.
        if dn_e - dn_s < 16 and dn_s >= bm_dn:
            dn_s -= bm_dn
        if dn_e - dn_s < 16:
            return None
        raw_dn.append((dn_s, dn_e))
    if not raw_dn:
        return []
    raw_dn.sort()
    merged_dn: list[list[int]] = [[raw_dn[0][0], raw_dn[0][1]]]
    for s, e in raw_dn[1:]:
        if s <= merged_dn[-1][1]:
            merged_dn[-1][1] = max(merged_dn[-1][1], e)
        else:
            merged_dn.append([s, e])

    slabs: list[tuple[int, int, int, int]] = []
    total_gu_rows = 0
    for dn_s, dn_e in merged_dn:
        gu_s = (dn_s // bm_gu) * bm_gu
        gu_e = min(m_rows, (((dn_e - 1) // bm_gu) + 1) * bm_gu)
        # Merge overlapping GU spans too so each GU M-block runs at most once.
        if slabs and gu_s <= slabs[-1][1]:
            p_gs, p_ge, p_ds, p_de = slabs[-1]
            total_gu_rows -= p_ge - p_gs
            n_gs, n_ge = p_gs, max(p_ge, gu_e)
            n_ds, n_de = p_ds, max(p_de, dn_e)
            slabs[-1] = (n_gs, n_ge, n_ds, n_de)
            total_gu_rows += n_ge - n_gs
        else:
            slabs.append((gu_s, gu_e, dn_s, dn_e))
            total_gu_rows += gu_e - gu_s

    if total_gu_rows > m_rows // 2:
        return None
    return slabs


def resolve_d12_last_layer_tiles(
    m_rows: int, gate_up_proj: torch.nn.Module, down_proj: torch.nn.Module
) -> tuple[str, str] | None:
    """Resolve active D12 `(gu_tile, dn_tile)` matching `int4_gfx950` precedence.

    Returns `None` unless BOTH `gate_up_proj` and `down_proj` dispatch strictly
    to slab-prunable D12 stage-3 (`burst32`/`burst40`, `sk=1`) tiles at `m_rows`.
    """
    if not (
        envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2
        and getattr(gate_up_proj, "tp_size", 1) == 1
        and getattr(down_proj, "tp_size", 1) == 1
        and getattr(gate_up_proj, "bias", None) is None
        and getattr(down_proj, "bias", None) is None
        and fused_gate_up_swiglu_enabled(gate_up_proj, down_proj, m_rows)
        and not has_cached_bf16_route(gate_up_proj, m_rows)
        and not has_cached_bf16_route(down_proj, m_rows)
    ):
        return None
    gu_n, gu_half_k = gate_up_proj.weight_packed.shape
    dn_n, dn_half_k = down_proj.weight_packed.shape
    k_in = 2 * gu_half_k
    n_half = gu_n // 2
    if 2 * dn_half_k != n_half or dn_n != k_in:
        return None

    # Mirror `int4_gfx950.py` exact precedence: Mid-M V5/V4/V3 override High-M V2.
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
            select_v5_fused_swiglu_tile,
            select_v5_gemm_tile,
        )

        if (
            select_v5_fused_swiglu_tile(m_rows, n_half, k_in) is not None
            or select_v5_gemm_tile(m_rows, dn_n, n_half) is not None
        ):
            return None
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
            select_v4_fused_swiglu_tile,
            select_v4_gemm_tile,
        )

        if (
            select_v4_fused_swiglu_tile(m_rows, n_half, k_in) is not None
            or select_v4_gemm_tile(m_rows, dn_n, n_half) is not None
        ):
            return None
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_i8_v3_flydsl import (
            select_v3_fused_swiglu_tile,
            select_v3_gemm_tile,
        )

        if (
            select_v3_fused_swiglu_tile(m_rows, n_half, k_in) is not None
            or select_v3_gemm_tile(m_rows, dn_n, n_half) is not None
        ):
            return None

    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_gfx950_flydsl import (
        select_v2_fused_swiglu_tile,
        select_v2_gemm_tile,
    )

    gu_tile = select_v2_fused_swiglu_tile(m_rows, n_half, k_in)
    dn_tile = select_v2_gemm_tile(m_rows, dn_n, n_half)
    if gu_tile is None or dn_tile is None:
        return None
    if not (
        d12_tile_supports_slab_prune(gu_tile, swiglu=True)
        and d12_tile_supports_slab_prune(dn_tile, swiglu=False)
    ):
        return None
    return gu_tile, dn_tile


def _quantize_slab_with_full_m_policy(
    h_dn: torch.Tensor,
    peaks_dn: torch.Tensor,
    m_rows_full: int,
    *,
    preload: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the EXACT same peak-quantizer kernel that full-M D12 uses."""
    n_half = h_dn.shape[1]
    groups_out = n_half // 256
    if m_rows_full >= 1024:
        if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_PEAK_QUANT_V3 and n_half == 19968:
            from vllm.models.muse_glimmer.amd.int4_quant_gfx950_flydsl import (
                peak_quant_v3_gfx950,
                select_peak_quant_v3_name,
            )

            pq_name = select_peak_quant_v3_name(m_rows_full)
            if pq_name is not None:
                return peak_quant_v3_gfx950(
                    h_dn, peaks_dn, config_name=pq_name, preload=preload
                )
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import (
            peak_quant_highm_v2,
            select_peak_quant_v2_chunks,
        )

        kc = select_peak_quant_v2_chunks(m_rows_full, groups_out)
        return peak_quant_highm_v2(h_dn, peaks_dn, k_chunks=kc, preload=preload)

    from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
        build_peak_quant_highm,
    )
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_d4_gfx950_flydsl import _run

    m_slab = h_dn.shape[0]
    out_qx = h_dn.new_empty((m_slab, n_half), dtype=torch.int8)
    out_xs = h_dn.new_empty((m_slab,), dtype=torch.float32)
    out_sx = h_dn.new_empty((m_slab, groups_out), dtype=torch.int32)
    pq = build_peak_quant_highm(n_half, peaks_dn.shape[1], preload=preload)
    _run(
        pq,
        h_dn.data_ptr(),
        peaks_dn.data_ptr(),
        out_qx.data_ptr(),
        out_xs.data_ptr(),
        out_sx.data_ptr(),
        m_slab,
        device=h_dn.device,
    )
    return out_qx, out_xs, out_sx


def run_d12_slab_mlp_single(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    gu_qw: torch.Tensor,
    gu_ws: torch.Tensor,
    dn_qw: torch.Tensor,
    dn_ws: torch.Tensor,
    *,
    gu_tile: str,
    dn_tile: str,
    gu_start: int,
    gu_end: int,
    dn_start: int,
    dn_end: int,
    preload: bool | None = None,
) -> torch.Tensor:
    """Execute one bit-exact slab `(gu -> peak_quant -> dn)` returning `y_slab [dn_rows, N]`."""
    m_rows_full = qx.shape[0]
    bm_gu = D12_FUSED_SWIGLU_TILES[gu_tile][0]
    bm_dn = D12_STANDALONE_TILES[dn_tile][0]
    use_pre = preload_enabled() if preload is None else preload

    gu_m_start = gu_start // bm_gu
    gu_m_run = -(-(gu_end - gu_start) // bm_gu)
    h_gu, peaks_gu = int4_highm_i8_d12_swiglu_slab(
        qx,
        xs,
        sx,
        gu_qw,
        gu_ws,
        m_rows_full=m_rows_full,
        m_block_start=gu_m_start,
        m_blocks_run=gu_m_run,
        in_row_base=0,
        out_row_base=gu_start,
        tile_name=gu_tile,
        preload=use_pre,
    )

    rel_s = dn_start - gu_start
    rel_e = dn_end - gu_start
    h_dn = h_gu[rel_s:rel_e].contiguous() if rel_s != 0 or rel_e != h_gu.shape[0] else h_gu
    peaks_dn = (
        peaks_gu[rel_s:rel_e].contiguous()
        if rel_s != 0 or rel_e != peaks_gu.shape[0]
        else peaks_gu
    )
    dn_qx, dn_xs, dn_sx = _quantize_slab_with_full_m_policy(
        h_dn, peaks_dn, m_rows_full, preload=use_pre
    )

    dn_m_start = dn_start // bm_dn
    dn_m_run = -(-(dn_end - dn_start) // bm_dn)
    return int4_highm_i8_d12_w4a8_slab(
        dn_qx,
        dn_xs,
        dn_sx,
        dn_qw,
        dn_ws,
        m_rows_full=m_rows_full,
        m_block_start=dn_m_start,
        m_blocks_run=dn_m_run,
        in_row_base=dn_start,
        out_row_base=dn_start,
        tile_name=dn_tile,
        preload=use_pre,
    )


def try_run_last_layer_d12_mlp_and_norm(
    mlp: MuseGlimmerMLP,
    mlp_input: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    residual: torch.Tensor,
    post_ffn_norm: torch.nn.Module,
    next_input_norm: torch.nn.Module | None,
    needed_spans: tuple[tuple[int, int], ...],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run bit-exact slab-pruned D12 MLP + post-FFN/final norm on Layer 51.

    Returns `(hidden_states, normalized_or_residual)` matching
    `MuseGlimmerDecoderLayer.forward`, or `None` to fall back cleanly to full M.
    """
    if not (isinstance(mlp_input, tuple) and len(mlp_input) == 3):
        return None
    if next_input_norm is not None and not isinstance(next_input_norm, RMSNorm):
        return None
    qx, xs, sx = mlp_input
    m_rows = qx.shape[0]
    resolved = resolve_d12_last_layer_tiles(m_rows, mlp.gate_up_proj, mlp.down_proj)
    if resolved is None:
        return None
    gu_tile, dn_tile = resolved
    bm_gu = D12_FUSED_SWIGLU_TILES[gu_tile][0]
    bm_dn = D12_STANDALONE_TILES[dn_tile][0]
    slabs = compute_d12_slabs(needed_spans, m_rows, bm_gu, bm_dn)
    if slabs is None:
        return None

    is_boundary = isinstance(next_input_norm, RMSNorm)
    if not slabs:
        logger.info_once(
            "Glimmer MI355X INT4 D12 last-layer slab pruning active: "
            "M=%d slabs=[] (0 logit rows, 100.0%% MLP skipped)",
            m_rows,
        )
        if is_boundary:
            return residual, residual.new_empty(residual.shape)
        return torch.zeros_like(residual), residual

    gu_rows = sum(ge - gs for gs, ge, _, _ in slabs)
    saved_pct = 100.0 * (1.0 - gu_rows / m_rows)
    logger.info_once(
        "Glimmer MI355X INT4 D12 last-layer slab pruning active: "
        "M=%d slabs=%s gu=%s dn=%s (saved %.1f%%)",
        m_rows,
        tuple((ds, de) for _, _, ds, de in slabs),
        gu_tile,
        dn_tile,
        saved_pct,
    )

    out_buf = (
        residual.new_empty(residual.shape)
        if is_boundary
        else torch.zeros_like(residual)
    )
    gu_qw, gu_ws = mlp.gate_up_proj.weight_packed, mlp.gate_up_proj.weight_scale
    dn_qw, dn_ws = mlp.down_proj.weight_packed, mlp.down_proj.weight_scale

    for gu_s, gu_e, dn_s, dn_e in slabs:
        y_slab = run_d12_slab_mlp_single(
            qx,
            xs,
            sx,
            gu_qw,
            gu_ws,
            dn_qw,
            dn_ws,
            gu_tile=gu_tile,
            dn_tile=dn_tile,
            gu_start=gu_s,
            gu_end=gu_e,
            dn_start=dn_s,
            dn_end=dn_e,
        )
        res_slab = residual[dn_s:dn_e]
        if is_boundary:
            assert isinstance(next_input_norm, RMSNorm)
            _, norm_slab = boundary_norm(
                y_slab,
                post_ffn_norm.weight,
                post_ffn_norm.variance_epsilon,
                res_slab,
                next_input_norm.weight,
                next_input_norm.variance_epsilon,
            )
            out_buf[dn_s:dn_e].copy_(norm_slab)
        else:
            out_buf[dn_s:dn_e].copy_(res_slab + post_ffn_norm(y_slab))

    if is_boundary:
        return residual, out_buf
    return out_buf, residual


def warm_up_last_layer_d12(
    device: torch.device,
    m_buckets: tuple[int, ...] = (1024, 2048, 4096, 8192),
) -> int:
    """Precompile active D12 `slab_prune=True` GU & DN kernels (0 late JIT!)."""
    if not (
        envs.VLLM_ROCM_GLIMMER_MI355X_INT4_D12_LAST_LAYER
        and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2
    ):
        return 0
    from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_gfx950_flydsl import (
        select_v2_fused_swiglu_tile,
        select_v2_gemm_tile,
    )

    use_pre = preload_enabled()
    compiled = 0
    seen_gu: set[str] = set()
    seen_dn: set[str] = set()

    for m in m_buckets:
        gu_tile = select_v2_fused_swiglu_tile(m, 19968, 6656)
        if (
            gu_tile is not None
            and gu_tile not in seen_gu
            and d12_tile_supports_slab_prune(gu_tile, swiglu=True)
        ):
            bm_gu, bn_h, _, _, _, _, _ = D12_FUSED_SWIGLU_TILES[gu_tile]
            qx = torch.zeros((bm_gu, 6656), dtype=torch.int8, device=device)
            xs = torch.ones((bm_gu,), dtype=torch.float32, device=device)
            sx = torch.zeros((bm_gu, 6656 // 256), dtype=torch.int32, device=device)
            qw = torch.zeros((2 * bn_h, 6656 // 2), dtype=torch.uint8, device=device)
            ws = torch.zeros(
                (2 * bn_h, 6656 // 256, 2), dtype=torch.float16, device=device
            )
            int4_highm_i8_d12_swiglu_slab(
                qx,
                xs,
                sx,
                qw,
                ws,
                m_rows_full=bm_gu,
                m_block_start=0,
                m_blocks_run=1,
                in_row_base=0,
                out_row_base=0,
                tile_name=gu_tile,
                preload=use_pre,
            )
            seen_gu.add(gu_tile)
            compiled += 1

        dn_tile = select_v2_gemm_tile(m, 6656, 19968)
        if (
            dn_tile is not None
            and dn_tile not in seen_dn
            and d12_tile_supports_slab_prune(dn_tile, swiglu=False)
        ):
            bm_dn, bn_dn, _, _, _, _, _ = D12_STANDALONE_TILES[dn_tile]
            qx = torch.zeros((bm_dn, 19968), dtype=torch.int8, device=device)
            xs = torch.ones((bm_dn,), dtype=torch.float32, device=device)
            sx = torch.zeros((bm_dn, 19968 // 256), dtype=torch.int32, device=device)
            qw = torch.zeros((bn_dn, 19968 // 2), dtype=torch.uint8, device=device)
            ws = torch.zeros(
                (bn_dn, 19968 // 256, 2), dtype=torch.float16, device=device
            )
            int4_highm_i8_d12_w4a8_slab(
                qx,
                xs,
                sx,
                qw,
                ws,
                m_rows_full=bm_dn,
                m_block_start=0,
                m_blocks_run=1,
                in_row_base=0,
                out_row_base=0,
                tile_name=dn_tile,
                preload=use_pre,
            )
            seen_dn.add(dn_tile)
            compiled += 1
    return compiled
