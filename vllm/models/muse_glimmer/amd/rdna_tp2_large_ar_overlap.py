# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""2-stream row-subtile pipelined overlap for large-row RDNA TP2 prefill/vision.

Between `self.attn` and `next.self.attn`, every Muse Glimmer layer operation
(`o_proj`, `AR_o`, post-attn/pre-ffn sandwich norm + INT8 quant, `gate_up`,
SwiGLU + shared peak gather + INT8 quant, `down_proj`, `AR_d`, post-ffn/next-in
sandwich norm + INT8 quant, `next.qkv_proj`) is strictly row-independent.

Splitting `M >= min_m` (e.g. `M=2048 -> 1024 + 1024`) across two row tiles
and launching `RdnaAllReduce.reduce_large_on_stream` (ARC-coded P2P, default
`8` CUs on a high-priority comm stream) hides both `o_proj` and `down_proj`
PCIe P2P transfers behind the concurrent INT4 GEMMs on the compute stream:

- Mode 1 (`VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP=1`): overlaps `AR_o[0:m0]` with
  `o_proj[m0:M]`, `AR_o[m0:M]` with `MLP[0:m0]`, and `AR_d[0:m0]` with
  `MLP[m0:M]` (plus `AR_d[m0:M]` with `norm_d[0:m0]`).
- Mode 2 (`VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP=2`): also overlaps `AR_d[m0:M]`
  with `norm_d[0:m0] + next.qkv_proj[0:m0]`, completing full BF16
  `hidden_states` before `MuseGlimmerModel._maybe_add_hidden_state` runs so all
  5 drafter taps stay bit-exact and untouched.

Deadlock freedom:
- `large_p2p_push_kernel` has zero cross-workgroup barriers; each block `b`
  advances independent `(my_flags[b], peer_flags[b], local_seq[b])` state.
- Both ranks enqueue the exact same 4 FIFO subtile ARs on `comm_stream` with
  identical `(n16, blocks)`.
- Any mid-MLP peak `all_gather` runs on the disjoint `bufs`/`state` small ring
  using <= 4 CUs alongside `<= blocks` CUs on `comm_stream` (`<< 64/96` CUs).
- Strictly disabled during HIP/CUDA graph capture so decode graphs are untouched.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from vllm import envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.platforms import current_platform

from .fuse_mlp import GlimmerInt8Input
from .fuse_mlp_serving import (
    _get_active_rdna_comm,
    apply_int4_input,
    backend_for,
)

logger = init_logger(__name__)

_HIDDEN_SIZE = 6656
_GROUP = 256
_ROW_BYTES_BF16 = _HIDDEN_SIZE * 2  # 13,312 B (exact multiple of 512 B)


class PrecomputedQKV(NamedTuple):
    """Carry pre-computed `[M, QKVG]` BF16 projections across layer boundaries."""

    qkv: torch.Tensor


def slice_int8_input(x: GlimmerInt8Input, start: int, end: int) -> GlimmerInt8Input:
    """Zero-copy contiguous row slice of a `GlimmerInt8Input` triple."""
    return GlimmerInt8Input(
        x.codes[start:end],
        x.scale[start:end],
        x.sums[start:end],
    )


def choose_split_row(
    m: int,
    *,
    min_bytes: int,
    split_pct: int = 50,
) -> int | None:
    """Pick a 64-row-aligned split `m0` so both tiles exceed `min_bytes`."""
    if m < 128:
        return None
    min_rows = (min_bytes // _ROW_BYTES_BF16) + 1
    min_rows = max(64, ((min_rows + 63) // 64) * 64)
    if m < 2 * min_rows:
        return None
    target = (m * max(10, min(90, int(split_pct)))) // 100
    m0 = (target // 64) * 64
    if m0 < min_rows:
        m0 = min_rows
    if m - m0 < min_rows:
        m0 = ((m - min_rows) // 64) * 64
    if m0 < min_rows or (m - m0) < min_rows:
        return None
    return m0


def rdna_tp2_large_ar_overlap_enabled(
    layer: torch.nn.Module,
    rows: int,
    *,
    residual: torch.Tensor | None,
    next_input_norm: torch.nn.Module | None,
    next_qkv_proj: torch.nn.Module | None,
    next_input_quant: bool = False,
    mode_override: int | None = None,
    min_m_override: int | None = None,
) -> int:
    """Return active overlap mode (`0`=off, `1`=o+MLP, `2`=o+MLP+next_qkv)."""
    mode = (
        int(envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP)
        if mode_override is None
        else int(mode_override)
    )
    if mode <= 0:
        return 0
    mode = 2 if mode >= 2 else 1

    min_m = (
        max(128, int(envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M))
        if min_m_override is None
        else max(128, int(min_m_override))
    )
    if rows < min_m:
        return 0

    if not (
        envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
        and current_platform.is_rocm()
        and residual is not None
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape[0] == rows
        and residual.shape[1] == _HIDDEN_SIZE
        and residual.is_contiguous()
        and (residual.data_ptr() % 16) == 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        return 0

    attn = layer.self_attn
    mlp = layer.mlp
    o_proj = attn.o_proj
    down_proj = mlp.down_proj
    gate_up_proj = mlp.gate_up_proj
    if not (
        attn.output_gate_proj is None
        and isinstance(o_proj, RowParallelLinear)
        and o_proj.tp_size == 2
        and o_proj.reduce_results
        and getattr(o_proj, "bias", None) is None
        and getattr(o_proj, "glimmer_native_int4", False)
        and not getattr(o_proj, "requires_unquantized_input", False)
        and isinstance(down_proj, RowParallelLinear)
        and down_proj.tp_size == 2
        and down_proj.reduce_results
        and getattr(down_proj, "bias", None) is None
        and getattr(down_proj, "glimmer_native_int4", False)
        and not getattr(down_proj, "requires_unquantized_input", False)
        and getattr(gate_up_proj, "glimmer_native_int4", False)
        and getattr(gate_up_proj, "bias", None) is None
    ):
        return 0

    from vllm.platforms.rocm import on_gfx1100, on_gfx1201

    from .int4 import has_cached_bf16_route
    from .int4_rdna3 import _has_flydsl

    if (
        not _has_flydsl()
        or not (on_gfx1100() or on_gfx1201())
        or has_cached_bf16_route(o_proj, rows)
        or has_cached_bf16_route(gate_up_proj, rows)
        or has_cached_bf16_route(down_proj, rows)
    ):
        return 0

    rdna_comm = _get_active_rdna_comm()
    if (
        rdna_comm is None
        or not getattr(rdna_comm, "large_enabled", False)
        or not getattr(rdna_comm, "large_mode", 0)
    ):
        return 0

    m0 = choose_split_row(rows, min_bytes=rdna_comm.large_min_bytes)
    if m0 is None:
        return 0
    if max(m0, rows - m0) * _ROW_BYTES_BF16 > rdna_comm.max_bytes:
        return 0

    if mode == 2 and (
        next_input_norm is None
        or next_qkv_proj is None
        or next_input_quant
        or getattr(next_qkv_proj, "bias", None) is not None
        or not getattr(next_qkv_proj, "glimmer_native_int4", False)
        or getattr(next_qkv_proj, "requires_unquantized_input", False)
        or has_cached_bf16_route(next_qkv_proj, m0)
        or has_cached_bf16_route(next_qkv_proj, rows - m0)
    ):
        # Cleanly downgrade final layer / non-native next_qkv to Mode 1.
        return 1
    return mode


def _sandwich_norm_quant_into(
    x_slice: torch.Tensor,
    res_slice: torch.Tensor,
    post: torch.nn.Module,
    pre: torch.nn.Module,
    target_proj: torch.nn.Module,
    q_out: torch.Tensor,
    s_out: torch.Tensor,
    sx_out: torch.Tensor,
    res_out: torch.Tensor,
    *,
    backend_override: str | None = None,
) -> GlimmerInt8Input:
    """Fused post-norm + residual add + pre-norm + exact INT8 quant into slices."""
    backend = (
        backend_for(target_proj, x_slice, _HIDDEN_SIZE)
        if backend_override is None
        else backend_override
    )
    if backend == "flydsl":
        from .fuse_mlp_flydsl import run as run_flydsl

        run_flydsl(
            x_slice,
            res_slice,
            pre.weight,
            post.weight,
            q_out,
            s_out,
            sx_out,
            res_out,
            3,
            pre.variance_epsilon,
            post.variance_epsilon,
        )
        return GlimmerInt8Input(q_out, s_out, sx_out)
    if backend == "triton":
        from .fuse_mlp_triton import run as run_triton

        run_triton(
            x_slice,
            res_slice,
            pre.weight,
            post.weight,
            q_out,
            s_out,
            sx_out,
            res_out,
            3,
            pre.variance_epsilon,
            post.variance_epsilon,
        )
        return GlimmerInt8Input(q_out, s_out, sx_out)

    # Generic fallback (CPU unit tests or non-fused backend).
    from vllm.models.muse_glimmer.common.kernels import fused_sandwich_norm

    normed, res_new = fused_sandwich_norm(
        x_slice,
        res_slice,
        post.weight,
        pre.weight,
        post.variance_epsilon,
        pre.variance_epsilon,
    )
    res_out.copy_(res_new)
    quant_fn, _, _ = target_proj.fractional_q4_ops
    q_tmp, s_tmp, sx_tmp = quant_fn(normed)
    q_out.copy_(q_tmp)
    s_out.copy_(s_tmp)
    sx_out.copy_(sx_tmp)
    return GlimmerInt8Input(q_out, s_out, sx_out)


def _launch_ar_subtile(
    rdna_comm,
    part: torch.Tensor,
    out_slice: torch.Tensor,
    *,
    compute_stream: torch.cuda.Stream,
    comm_stream: torch.cuda.Stream,
    blocks: int,
) -> torch.cuda.Event | None:
    """Enqueue `part` -> `out_slice` large P2P AR on `comm_stream`."""
    ev_ready = torch.cuda.Event()
    ev_ready.record(compute_stream)
    part.record_stream(comm_stream)
    out_slice.record_stream(comm_stream)
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ev_ready)
        res = rdna_comm.reduce_large_on_stream(
            part,
            stream=comm_stream,
            blocks=blocks,
            out=out_slice,
        )
        if res is None:
            # Unexpected guard miss: fall back synchronously on compute_stream.
            ev_fail = torch.cuda.Event()
            ev_fail.record(comm_stream)
            compute_stream.wait_event(ev_fail)
            out_slice.copy_(tensor_model_parallel_all_reduce(part))
            return None
        ev_done = torch.cuda.Event()
        ev_done.record(comm_stream)
        return ev_done


def run_overlap_post_attn_block(
    o_in: GlimmerInt8Input,
    residual: torch.Tensor,
    *,
    o_proj: torch.nn.Module,
    post_attn_norm: torch.nn.Module,
    pre_ffn_norm: torch.nn.Module,
    mlp: torch.nn.Module,
    post_ffn_norm: torch.nn.Module,
    next_input_norm: torch.nn.Module | None = None,
    next_qkv_proj: torch.nn.Module | None = None,
    mode: int = 2,
    blocks: int | None = None,
    split_pct: int = 50,
    rdna_comm=None,
    backend_override: str | None = None,
) -> tuple[torch.Tensor, GlimmerInt8Input | PrecomputedQKV | None]:
    """Execute `o_proj -> AR_o -> norm -> MLP -> AR_d -> norm [-> next_qkv]`
    with 2-stream row-subtile overlap.

    Returns `(hidden_states, normalized_or_precomputed_qkv)`:
    - If `next_input_norm is None`: `(hidden_states, None)`.
    - If `mode == 1`: `(hidden_states, GlimmerInt8Input)` for next layer QKV.
    - If `mode == 2`: `(hidden_states, PrecomputedQKV)` for next layer attn.
    """
    m = o_in.codes.shape[0]
    if rdna_comm is None:
        rdna_comm = _get_active_rdna_comm()
    assert rdna_comm is not None
    m0 = choose_split_row(m, min_bytes=rdna_comm.large_min_bytes, split_pct=split_pct)
    assert m0 is not None
    ov_blocks = (
        int(envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS)
        if blocks is None
        else int(blocks)
    )
    ov_blocks = max(1, min(rdna_comm.large_max_blocks, ov_blocks))

    logger.info_once(
        "RDNA TP2 large-AR 2-stream overlap active: mode=%d m=%d split=(%d,%d) "
        "blocks=%d",
        mode,
        m,
        m0,
        m - m0,
        ov_blocks,
    )

    compute_stream = torch.cuda.current_stream()
    comm_stream = rdna_comm.get_overlap_stream()

    o_in_0 = slice_int8_input(o_in, 0, m0)
    o_in_1 = slice_int8_input(o_in, m0, m)

    # Preallocate contiguous reduction & output buffers so all tiles write
    # in-place into contiguous row slices (zero torch.cat for AR/norm/residual).
    o_sum = residual.new_empty((m, _HIDDEN_SIZE))
    res_mid = residual.new_empty((m, _HIDDEN_SIZE))
    down_sum = residual.new_empty((m, _HIDDEN_SIZE))
    hidden_out = residual.new_empty((m, _HIDDEN_SIZE))

    mlp_q = residual.new_empty((m, _HIDDEN_SIZE), dtype=torch.int8)
    mlp_s = residual.new_empty((m,), dtype=torch.float32)
    mlp_sx = residual.new_empty((m, _HIDDEN_SIZE // _GROUP), dtype=torch.int32)

    if next_input_norm is not None:
        next_q = residual.new_empty((m, _HIDDEN_SIZE), dtype=torch.int8)
        next_s = residual.new_empty((m,), dtype=torch.float32)
        next_sx = residual.new_empty((m, _HIDDEN_SIZE // _GROUP), dtype=torch.int32)
    else:
        next_q = next_s = next_sx = None

    # ---- Phase 1: o_proj[0:m0] -> launch AR_o[0:m0] || o_proj[m0:m] ----
    o_part_0 = apply_int4_input(o_proj, o_in_0, reduce_results=False)
    ev_aro0 = _launch_ar_subtile(
        rdna_comm,
        o_part_0,
        o_sum[:m0],
        compute_stream=compute_stream,
        comm_stream=comm_stream,
        blocks=ov_blocks,
    )

    o_part_1 = apply_int4_input(o_proj, o_in_1, reduce_results=False)
    ev_aro1 = _launch_ar_subtile(
        rdna_comm,
        o_part_1,
        o_sum[m0:],
        compute_stream=compute_stream,
        comm_stream=comm_stream,
        blocks=ov_blocks,
    )

    # ---- Phase 2: MLP[0:m0] (hides AR_o[m0:m]!) -> launch AR_d[0:m0] ----
    if ev_aro0 is not None:
        compute_stream.wait_event(ev_aro0)
    mlp_in_0 = _sandwich_norm_quant_into(
        o_sum[:m0],
        residual[:m0],
        post_attn_norm,
        pre_ffn_norm,
        mlp.gate_up_proj,
        mlp_q[:m0],
        mlp_s[:m0],
        mlp_sx[:m0],
        res_mid[:m0],
        backend_override=backend_override,
    )
    down_part_0 = mlp(mlp_in_0, reduce_output=False)
    ev_ard0 = _launch_ar_subtile(
        rdna_comm,
        down_part_0,
        down_sum[:m0],
        compute_stream=compute_stream,
        comm_stream=comm_stream,
        blocks=ov_blocks,
    )

    # ---- Phase 3: MLP[m0:m] (hides AR_d[0:m0]!) -> launch AR_d[m0:m] ----
    if ev_aro1 is not None:
        compute_stream.wait_event(ev_aro1)
    mlp_in_1 = _sandwich_norm_quant_into(
        o_sum[m0:],
        residual[m0:],
        post_attn_norm,
        pre_ffn_norm,
        mlp.gate_up_proj,
        mlp_q[m0:],
        mlp_s[m0:],
        mlp_sx[m0:],
        res_mid[m0:],
        backend_override=backend_override,
    )
    down_part_1 = mlp(mlp_in_1, reduce_output=False)
    ev_ard1 = _launch_ar_subtile(
        rdna_comm,
        down_part_1,
        down_sum[m0:],
        compute_stream=compute_stream,
        comm_stream=comm_stream,
        blocks=ov_blocks,
    )

    # ---- Phase 4: post-FFN norm [+ next.qkv[0:m0] hiding AR_d[m0:m]!] ----
    if next_input_norm is None:
        if ev_ard0 is not None:
            compute_stream.wait_event(ev_ard0)
        hidden_out[:m0].copy_(res_mid[:m0] + post_ffn_norm(down_sum[:m0]))
        if ev_ard1 is not None:
            compute_stream.wait_event(ev_ard1)
        hidden_out[m0:].copy_(res_mid[m0:] + post_ffn_norm(down_sum[m0:]))
        # Keep references alive until after all comm events are awaited.
        del o_part_0, o_part_1, down_part_0, down_part_1
        return hidden_out, None

    assert next_q is not None and next_s is not None and next_sx is not None
    assert next_qkv_proj is not None

    if ev_ard0 is not None:
        compute_stream.wait_event(ev_ard0)
    next_in_0 = _sandwich_norm_quant_into(
        down_sum[:m0],
        res_mid[:m0],
        post_ffn_norm,
        next_input_norm,
        next_qkv_proj,
        next_q[:m0],
        next_s[:m0],
        next_sx[:m0],
        hidden_out[:m0],
        backend_override=backend_override,
    )

    if mode == 2:
        # Run next layer's qkv_proj[0:m0] concurrently with AR_d[m0:m]!
        qkv_0 = apply_int4_input(next_qkv_proj, next_in_0)
        if ev_ard1 is not None:
            compute_stream.wait_event(ev_ard1)
        next_in_1 = _sandwich_norm_quant_into(
            down_sum[m0:],
            res_mid[m0:],
            post_ffn_norm,
            next_input_norm,
            next_qkv_proj,
            next_q[m0:],
            next_s[m0:],
            next_sx[m0:],
            hidden_out[m0:],
            backend_override=backend_override,
        )
        qkv_1 = apply_int4_input(next_qkv_proj, next_in_1)
        next_qkv = torch.cat((qkv_0, qkv_1), dim=0)
        del o_part_0, o_part_1, down_part_0, down_part_1
        return hidden_out, PrecomputedQKV(next_qkv)

    # Mode 1: AR_d[m0:m] overlapped with norm_d[0:m0]; return full GlimmerInt8Input.
    if ev_ard1 is not None:
        compute_stream.wait_event(ev_ard1)
    _sandwich_norm_quant_into(
        down_sum[m0:],
        res_mid[m0:],
        post_ffn_norm,
        next_input_norm,
        next_qkv_proj,
        next_q[m0:],
        next_s[m0:],
        next_sx[m0:],
        hidden_out[m0:],
        backend_override=backend_override,
    )
    del o_part_0, o_part_1, down_part_0, down_part_1
    return hidden_out, GlimmerInt8Input(next_q, next_s, next_sx)
