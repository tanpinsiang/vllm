# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact TP2 local lm_head filtering for Glimmer tree, chain, and AR decode.

Opt-in behind `VLLM_ROCM_GLIMMER_TP2_LOCAL_LM_HEAD=1` (tree verify) or
`VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS=1` (tree + batched tree + AR/prefill +
greedy chain verify + packed drafter top-k; both default OFF).

Eliminates the full-vocabulary `[M, 101024]` BF16 AllGather (`3.23 MB` per
rank at `M=16`, `12.93 MB` per rank at `M=64`) on TP2 Glimmer verification by
performing monotonic soft-capping and local filtering on each rank's vocabulary
shard, then exchanging only:
  - Mode 1 (greedy, `T == 0`): `8 * M` bytes (`128 B` at `M=16`) -> global argmax.
  - Mode 2 (sampled, `0 < top_k <= 128`, optional `min_p`/`top_p`, including
    heterogeneous multi-request / mixed greedy+sampled batches):
    `8 * M * k` bytes (`2.56 KB` at `M=16, top_k=20`) -> exact merged top-k,
    temperature, min_p, top_p, and Murmur3 Gumbel-max over `2 * k` candidates.
  - Mode 3 (sampled, full-vocab `top_k == V, top_p == 1.0, min_p == 0.0`):
    `8 * M` B (FP32) / `16 * M` B (FP64) -> shard-local Murmur3 Gumbel-max keyed
    by `vocab_start + local_col`, then global rank reduction.

Fails closed (returns `None` to run standard full-vocab `compute_sample_logits`)
whenever unsupported processors (logit_bias, penalties, thinking_budget, custom
logits processors), logprobs/grammar/masks, `top_p < 1.0` without
`top_k <= 128`, non-greedy drafted chains, or `tp_size != 2` are active.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm import envs
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    gumbel_noised_argmax,
    murmur3_uniform32,
    murmur3_uniform64,
)

from .tree_kernels import murmur3_gumbel_cpu

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    from .tree_runtime import TreeRound

logger = init_logger(__name__)

_MAX_LOCAL_TOPK = 128
_WARMUP_CAND_KPADS = (16, 32, 64, 128, 256)
_LOCAL_GUMBEL_BLOCK = 1024
_SENTINEL_TOK_ID = tl.constexpr((1 << 62) - 1)


@triton.jit(do_not_specialize=["num_cands"])
def _gumbel_sample_candidates_kernel(
    vals_ptr,
    vals_stride,
    ids_ptr,
    ids_stride,
    seeds_ptr,
    temp_ptr,
    expanded_idx_mapping_ptr,
    pos_ptr,
    out_ptr,
    num_cands,
    K_PAD: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Exact Gumbel-max over `[M, num_cands]` filtered candidate logits & global IDs."""
    row = tl.program_id(0).to(tl.int64)
    req_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    is_valid_req = req_idx >= 0
    seed = tl.load(seeds_ptr + req_idx, mask=is_valid_req, other=0).to(tl.int64)
    temp = tl.load(temp_ptr + req_idx, mask=is_valid_req, other=0.0).to(tl.float32)
    pos = tl.load(pos_ptr + row).to(tl.int64)

    cols = tl.arange(0, K_PAD)
    mask = cols < num_cands
    vals = tl.load(
        vals_ptr + row * vals_stride + cols,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    tok_ids = tl.load(
        ids_ptr + row * ids_stride + cols,
        mask=mask,
        other=0,
    ).to(tl.int64)

    if USE_FP64:
        vals_work = vals.to(tl.float64)
        u = murmur3_uniform64(seed, pos, tok_ids)
        g = -tl.log(-tl.log(u))
    else:
        vals_work = vals
        u = murmur3_uniform32(seed, pos, tok_ids)
        g = -tl.log(-_log1p_neg_stable(u))

    noised = tl.where(
        mask & (vals_work > -float("inf")),
        tl.where(temp > 0.0, vals_work + g, vals_work),
        -float("inf"),
    )
    # Match full-vocab argmax tie-break: first NaN (lowest token ID), else
    # lowest global token ID achieving the maximum noised logit.
    is_nan = mask & (noised != noised)
    nan_id = tl.min(tl.where(is_nan, tok_ids, _SENTINEL_TOK_ID), axis=0)
    if nan_id < _SENTINEL_TOK_ID:
        winner = nan_id
    else:
        max_val = tl.max(noised, axis=0)
        winner = tl.min(
            tl.where(mask & (noised == max_val), tok_ids, _SENTINEL_TOK_ID), axis=0
        )
    tl.store(out_ptr + row, winner)


@triton.jit(do_not_specialize=["vocab_start", "shard_vocab_size"])
def _local_gumbel_argmax_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    vocab_start,
    shard_vocab_size,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Block-wise shard-local Gumbel-max keyed by `vocab_start + local_col`."""
    row = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < shard_vocab_size
    logits = tl.load(
        logits_ptr + row * logits_stride + block,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)

    req_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    is_valid_req = req_idx >= 0
    temp = tl.load(temp_ptr + req_idx, mask=is_valid_req, other=0.0).to(tl.float32)
    seed = tl.load(seeds_ptr + req_idx, mask=is_valid_req, other=0).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int64)

    vstart = tl.cast(vocab_start, tl.int64)
    keys = vstart + block.to(tl.int64)
    value, idx = gumbel_noised_argmax(
        logits,
        keys,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=True,
    )
    global_id = vstart + block_idx.to(tl.int64) * BLOCK_SIZE + idx
    tl.store(local_argmax_ptr + row * local_argmax_stride + block_idx, global_id)
    tl.store(local_max_ptr + row * local_max_stride + block_idx, value)


@triton.jit
def _chain_accept_from_winners_kernel(
    winners_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    MAX_STEPS: tl.constexpr,
):
    """Walk linear chains accepting drafts matching target winners (greedy)."""
    req = tl.program_id(0).to(tl.int64)
    start = tl.load(cu_num_logits_ptr + req).to(tl.int64)
    end = tl.load(cu_num_logits_ptr + req + 1).to(tl.int64)
    row_len = (end - start).to(tl.int32)
    verifying = row_len > 0
    accepted = 0
    for i in range(MAX_STEPS):
        if i < row_len:
            if verifying:
                win = tl.load(winners_ptr + start + i).to(tl.int64)
                tl.store(sampled_ptr + req * sampled_stride + i, win)
                accepted += 1
                if i + 1 < row_len:
                    draft_tok = tl.load(draft_sampled_ptr + start + i + 1).to(tl.int64)
                    verifying = (draft_tok >= 0) & (win == draft_tok)
                else:
                    verifying = False
            else:
                tl.store(sampled_ptr + req * sampled_stride + i, -1)
        else:
            tl.store(sampled_ptr + req * sampled_stride + i, -1)
    tl.store(num_sampled_ptr + req, accepted)


@triton.jit
def _local_gumbel_combine_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    out_val_ptr,
    out_id_ptr,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = block < num_blocks
    values = tl.load(
        local_max_ptr + row * local_max_stride + block,
        mask=mask,
        other=-float("inf"),
    )
    nan_block = tl.min(tl.where(values != values, block, PADDED_NUM_BLOCKS), axis=0)
    if nan_block < PADDED_NUM_BLOCKS:
        winner = nan_block
    else:
        maximum = tl.max(values, axis=0)
        winner = tl.min(
            tl.where(mask & (values == maximum), block, PADDED_NUM_BLOCKS), axis=0
        )
    best_val = tl.load(local_max_ptr + row * local_max_stride + winner)
    best_id = tl.load(local_argmax_ptr + row * local_argmax_stride + winner)
    tl.store(out_val_ptr + row, best_val)
    tl.store(out_id_ptr + row, best_id)


def _sample_candidates_gumbel(
    vals: torch.Tensor,
    cand_ids: torch.Tensor,
    seeds: torch.Tensor,
    temperature: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    positions: torch.Tensor,
    *,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Draw exact Gumbel-max winner per row from `[M, N]` filtered candidates."""
    num_rows, num_cands = vals.shape
    if vals.is_cuda and HAS_TRITON:
        vals_c = vals.float().contiguous()
        ids_c = cand_ids.to(torch.int64).contiguous()
        out = torch.empty(num_rows, dtype=torch.int64, device=vals.device)
        k_pad = max(16, triton.next_power_of_2(num_cands))
        _gumbel_sample_candidates_kernel[(num_rows,)](
            vals_c,
            vals_c.stride(0),
            ids_c,
            ids_c.stride(0),
            seeds,
            temperature,
            expanded_idx_mapping,
            positions,
            out,
            num_cands,
            K_PAD=k_pad,
            USE_FP64=use_fp64,
            num_warps=2 if k_pad <= 64 else 4,
        )
        return out

    # Exact CPU path mirroring Triton Murmur3 Gumbel + lowest-global-ID tie-break.
    out = torch.empty(num_rows, dtype=torch.int64, device=vals.device)
    work_dtype = torch.float64 if use_fp64 else torch.float32
    for r in range(num_rows):
        req_idx = int(expanded_idx_mapping[r].item())
        seed = int(seeds[req_idx].item()) if req_idx >= 0 else 0
        temp = float(temperature[req_idx].item()) if req_idx >= 0 else 0.0
        pos = int(positions[r].item())
        row_ids = cand_ids[r].to(torch.int64)
        row_vals = vals[r].to(work_dtype)
        if temp > 0.0:
            g = murmur3_gumbel_cpu(seed, pos, row_ids, use_fp64=use_fp64).to(
                device=vals.device, dtype=work_dtype
            )
            noised = torch.where(
                torch.isfinite(row_vals),
                row_vals + g,
                torch.full_like(row_vals, -math.inf),
            )
        else:
            noised = row_vals
        is_nan = torch.isnan(noised)
        if is_nan.any():
            out[r] = row_ids[is_nan].min()
        else:
            max_v = noised.max()
            out[r] = row_ids[noised == max_v].min()
    return out


def _local_gumbel_argmax(
    local_logits: torch.Tensor,
    vocab_start: int,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    use_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute shard-local Gumbel-max `(best_val, best_global_id)` per row."""
    num_rows, shard_vocab = local_logits.shape
    val_dtype = torch.float64 if use_fp64 else torch.float32
    if local_logits.is_cuda and HAS_TRITON:
        logits_c = local_logits.contiguous()
        num_blocks = triton.cdiv(shard_vocab, _LOCAL_GUMBEL_BLOCK)
        local_argmax = local_logits.new_empty((num_rows, num_blocks), dtype=torch.int64)
        local_max = local_logits.new_empty((num_rows, num_blocks), dtype=val_dtype)
        _local_gumbel_argmax_kernel[(num_rows, num_blocks)](
            local_argmax,
            local_argmax.stride(0),
            local_max,
            local_max.stride(0),
            logits_c,
            logits_c.stride(0),
            expanded_idx_mapping,
            seeds,
            positions,
            temperature,
            vocab_start,
            shard_vocab,
            BLOCK_SIZE=_LOCAL_GUMBEL_BLOCK,
            USE_FP64=use_fp64,
        )
        best_val = local_logits.new_empty(num_rows, dtype=val_dtype)
        best_id = local_logits.new_empty(num_rows, dtype=torch.int64)
        _local_gumbel_combine_kernel[(num_rows,)](
            local_argmax,
            local_argmax.stride(0),
            local_max,
            local_max.stride(0),
            best_val,
            best_id,
            num_blocks,
            PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        )
        return best_val, best_id

    # Exact CPU reference matching Triton FP32/FP64 Murmur3 Gumbel-max.
    keys = torch.arange(
        vocab_start, vocab_start + shard_vocab, dtype=torch.int64, device="cpu"
    )
    best_val = torch.empty(num_rows, dtype=val_dtype, device=local_logits.device)
    best_id = torch.empty(num_rows, dtype=torch.int64, device=local_logits.device)
    for r in range(num_rows):
        req_idx = int(expanded_idx_mapping[r].item())
        temp = float(temperature[req_idx].item()) if req_idx >= 0 else 0.0
        seed = int(seeds[req_idx].item()) if req_idx >= 0 else 0
        row_logits = local_logits[r].to(torch.float32)
        if temp != 0.0:
            row_logits = row_logits / temp
        row_work = row_logits.to(val_dtype)
        if temp != 0.0:
            g = murmur3_gumbel_cpu(
                seed, int(positions[r].item()), keys, use_fp64=use_fp64
            ).to(device=local_logits.device, dtype=val_dtype)
            noised = torch.where(
                torch.isfinite(row_work),
                row_work + g,
                torch.full_like(row_work, -math.inf),
            )
        else:
            noised = row_work
        is_nan = torch.isnan(noised)
        if is_nan.any():
            win_local = int(is_nan.to(torch.int32).argmax().item())
            best_val[r] = float("nan")
            best_id[r] = vocab_start + win_local
        else:
            val, idx = noised.max(dim=0)
            best_val[r] = val
            best_id[r] = vocab_start + int(idx.item())
    return best_val, best_id


def _chain_accept_from_winners(
    winners: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_spec_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept linear chain drafts matching target winners (greedy verify)."""
    num_reqs = int(cu_num_logits.shape[0]) - 1
    max_cols = num_spec_steps + 1
    sampled = winners.new_full((num_reqs, max_cols), -1, dtype=torch.int64)
    num_sampled = winners.new_empty(num_reqs, dtype=torch.int32)
    if winners.is_cuda and HAS_TRITON:
        _chain_accept_from_winners_kernel[(num_reqs,)](
            winners,
            draft_sampled,
            cu_num_logits,
            sampled,
            sampled.stride(0),
            num_sampled,
            MAX_STEPS=max_cols,
            num_warps=1,
        )
        return sampled, num_sampled

    cu = cu_num_logits.tolist()
    for req in range(num_reqs):
        start, end = int(cu[req]), int(cu[req + 1])
        row_len = end - start
        accepted = 0
        for i in range(min(row_len, max_cols)):
            win = int(winners[start + i].item())
            sampled[req, i] = win
            accepted += 1
            if i + 1 >= row_len:
                break
            draft_tok = int(draft_sampled[start + i + 1].item())
            if draft_tok < 0 or win != draft_tok:
                break
        num_sampled[req] = accepted
    return sampled, num_sampled


def _reduce_tp2_val_id(
    local_val: torch.Tensor,
    local_id: torch.Tensor,
    all_gather_fn: Callable[..., torch.Tensor],
    *,
    tp_size: int = 2,
    use_fp64: bool = False,
) -> torch.Tensor:
    """All-gather `(val, global_id)` pairs via 1 zero-copy dim-0 gather & pick max."""
    num_rows = local_val.shape[0]
    if use_fp64:
        packed = torch.stack(
            (local_val.to(torch.float64).view(torch.int64), local_id.to(torch.int64)),
            dim=-1,
        ).contiguous()
        gathered = all_gather_fn(packed, dim=0).view(tp_size, num_rows, 2)
        vals = gathered[:, :, 0].view(torch.float64)
        idxs = gathered[:, :, 1]
    else:
        packed = torch.stack(
            (local_val.to(torch.float32).view(torch.int32), local_id.to(torch.int32)),
            dim=-1,
        ).contiguous()
        gathered = all_gather_fn(packed, dim=0).view(tp_size, num_rows, 2)
        vals = gathered[:, :, 0].view(torch.float32)
        idxs = gathered[:, :, 1].to(torch.int64)

    # Pure branchless GPU reduction with NaN-first and lower-rank (lower global
    # ID) tie-break (ZERO `if has_nan.any():` host-device synchronization!).
    if tp_size == 2:
        v0, v1 = vals[0], vals[1]
        pick_r1 = (~torch.isnan(v0)) & (torch.isnan(v1) | (v1 > v0))
        return torch.where(pick_r1, idxs[1], idxs[0])
    has_nan = torch.isnan(vals)
    nan_rank = has_nan.to(torch.int32).argmax(dim=0)
    val_rank = torch.nan_to_num(vals, nan=-float("inf")).argmax(dim=0)
    best_rank = torch.where(has_nan.any(dim=0), nan_rank, val_rank)
    return idxs.gather(0, best_rank.unsqueeze(0)).squeeze(0)


def _has_active_token_processors(
    sampler: Sampler, idx_mapping_np: np.ndarray
) -> bool:
    """Return True if any processor incompatible with local filtering is active."""
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

    tb = sampler.thinking_budget_state
    if tb.enabled and np.any(tb.use_thinking_budget[idx_mapping_np]):
        return True
    for proc in sampler.logits_processors:
        if isinstance(proc, LogitBiasState):
            if np.any(proc.use_logit_bias[idx_mapping_np]):
                return True
        elif isinstance(proc, PenaltiesState):
            if np.any(proc.use_penalty[idx_mapping_np]):
                return True
        elif isinstance(proc, BadWordsState):
            if np.any(proc.num_bad_words.np[idx_mapping_np] > 0):
                return True
        else:
            # Any custom logits processor requires full-vocab logits.
            return True
    return False


def _row_idx_mapping(
    input_batch: InputBatch, num_rows: int
) -> torch.Tensor:
    exp = getattr(input_batch, "expanded_idx_mapping", None)
    if exp is not None and exp.numel() >= num_rows:
        return exp[:num_rows]
    idx = input_batch.idx_mapping
    if idx.numel() == num_rows:
        return idx
    return idx[:1].expand(num_rows).contiguous()


def _classify_batch_sampling(
    sampler: Sampler | None,
    idx_mapping_np: np.ndarray,
    *,
    force_greedy: bool = False,
) -> tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Classify TP2 local filtering mode across all requests in a batch.

    Returns `(mode, k_gather, temps, top_ks, top_ps, min_ps)` or `None` to fail
    closed to standard full-vocab logits.
    """
    n = int(idx_mapping_np.shape[0])
    if force_greedy:
        zeros = np.zeros(n, dtype=np.float32)
        ones = np.ones(n, dtype=np.float32)
        return "greedy", 1, zeros, np.ones(n, dtype=np.int64), ones, zeros
    if sampler is None or n == 0:
        return None
    if _has_active_token_processors(sampler, idx_mapping_np):
        return None
    ss = sampler.sampling_states
    temps = np.asarray(ss.temperature.np[idx_mapping_np], dtype=np.float32)
    if not np.any(temps > 0.0):
        zeros = np.zeros(n, dtype=np.float32)
        ones = np.ones(n, dtype=np.float32)
        return "greedy", 1, zeros, np.ones(n, dtype=np.int64), ones, zeros

    top_ks = np.asarray(ss.top_k.np[idx_mapping_np], dtype=np.int64)
    top_ps = np.asarray(ss.top_p.np[idx_mapping_np], dtype=np.float32)
    min_ps = np.asarray(ss.min_p.np[idx_mapping_np], dtype=np.float32)
    vocab_size = int(ss.vocab_size)

    sampled_mask = temps > 0.0
    s_top_ks = top_ks[sampled_mask]
    s_top_ps = top_ps[sampled_mask]
    s_min_ps = min_ps[sampled_mask]

    if bool(
        np.all(
            (s_top_ks > 0) & (s_top_ks <= _MAX_LOCAL_TOPK) & (s_top_ks < vocab_size)
        )
    ):
        k_gather = int(s_top_ks.max())
        return "topk", k_gather, temps, top_ks, top_ps, min_ps
    if bool(
        np.all((s_top_ks >= vocab_size) & (s_top_ps >= 1.0) & (s_min_ps == 0.0))
    ):
        return "full_gumbel", 0, temps, top_ks, top_ps, min_ps
    return None


def _expand_req_values_to_rows(
    values_np: np.ndarray,
    row_req_pos: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.as_tensor(values_np[row_req_pos], dtype=dtype, device=device)


def _tp2_local_winners(
    model: Any,
    sample_hidden: torch.Tensor,
    *,
    mode: str,
    k_gather: int,
    temps_np: np.ndarray,
    top_ks_np: np.ndarray,
    top_ps_np: np.ndarray,
    min_ps_np: np.ndarray,
    sampler: Sampler | None,
    expanded_idx_mapping: torch.Tensor,
    positions: torch.Tensor | None,
    row_req_pos: np.ndarray | None,
    path_tag: str,
    all_gather_fn: Callable[..., torch.Tensor] = tensor_model_parallel_all_gather,
) -> torch.Tensor | None:
    """Compute exact `[M]` global winners using shard-local TP2 `lm_head`."""
    lm_head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    if lm_head is None or lp is None:
        return None
    tp_size = getattr(lm_head, "tp_size", 1)
    if tp_size != 2:
        return None
    if lp.soft_cap is not None or lp.scale != 1.0 or lp.logits_as_input:
        return None
    out_scale = float(getattr(model, "output_multiplier", 1.0))
    soft_cap = getattr(model, "final_logit_softcapping", None)
    if out_scale <= 0.0 or (soft_cap is not None and float(soft_cap) <= 0.0):
        return None

    from vllm.models.muse_glimmer.common.kernels import scale_and_soft_cap

    local_logits = lp._apply_head(lm_head, sample_hidden, None)
    local_logits = scale_and_soft_cap(local_logits, out_scale, soft_cap)
    lp._mask_outside_vocab(local_logits, lm_head)
    vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
    num_rows = int(local_logits.shape[0])

    if mode == "greedy":
        logger.info_once(
            "Glimmer TP2 local lm_head filter is active "
            "(path=%s, mode=greedy, rows=%d, gather=%dB).",
            path_tag,
            num_rows,
            num_rows * 8,
        )
        local_vals, local_idx = local_logits.max(dim=-1)
        global_idx = local_idx.to(torch.int64) + vocab_start
        return _reduce_tp2_val_id(
            local_vals, global_idx, all_gather_fn, tp_size=tp_size, use_fp64=False
        )

    assert sampler is not None and positions is not None
    use_fp64 = sampler.use_fp64_gumbel

    if mode == "topk":
        k = k_gather
        if local_logits.shape[-1] < k:
            return None
        logger.info_once(
            "Glimmer TP2 local lm_head filter is active "
            "(path=%s, mode=topk, rows=%d, k=%d, gather=%dB).",
            path_tag,
            num_rows,
            k,
            tp_size * num_rows * k * 4,
        )
        local_vals, local_idx = torch.topk(
            local_logits, k, dim=-1, largest=True, sorted=True
        )
        global_ids = local_idx.to(torch.int32) + vocab_start
        packed = torch.stack(
            (local_vals.float().view(torch.int32), global_ids), dim=0
        ).contiguous()
        gathered = all_gather_fn(packed, dim=0).view(tp_size, 2, num_rows, k)
        cand_vals = (
            gathered[:, 0]
            .view(torch.float32)
            .permute(1, 0, 2)
            .reshape(num_rows, tp_size * k)
        )
        cand_ids = (
            gathered[:, 1]
            .to(torch.int64)
            .permute(1, 0, 2)
            .reshape(num_rows, tp_size * k)
        )
        id_order = cand_ids.argsort(dim=-1)
        cand_ids = cand_ids.gather(-1, id_order)
        cand_vals = cand_vals.gather(-1, id_order)
        vals_asc, order = cand_vals.sort(dim=-1, descending=False, stable=True)
        ids_asc = cand_ids.gather(-1, order)

        homogeneous = (
            temps_np.shape[0] == 1
            or (
                np.all(temps_np == temps_np[0])
                and np.all(top_ks_np == top_ks_np[0])
                and np.all(top_ps_np == top_ps_np[0])
                and np.all(min_ps_np == min_ps_np[0])
            )
        )
        if homogeneous:
            temp_val = float(temps_np[0])
            min_p_val = float(min_ps_np[0])
            top_p_val = float(top_ps_np[0])
            if temp_val != 1.0:
                vals_asc = vals_asc / temp_val
            if min_p_val > 0.0:
                row_max = vals_asc[:, -1:]
                vals_asc = vals_asc.masked_fill(
                    vals_asc < row_max + math.log(min_p_val), -float("inf")
                )
            kth_val = vals_asc[:, (tp_size - 1) * k : (tp_size - 1) * k + 1]
            vals_asc = vals_asc.masked_fill(vals_asc < kth_val, -float("inf"))
            if top_p_val < 1.0:
                probs_sort = vals_asc.softmax(dim=-1)
                probs_sum = torch.cumsum(probs_sort, dim=-1)
                top_p_mask = probs_sum <= (1.0 - top_p_val)
                top_p_mask[:, -1] = False
                vals_asc = vals_asc.masked_fill(top_p_mask, -float("inf"))
        else:
            assert row_req_pos is not None
            dev = vals_asc.device
            total_c = tp_size * k
            row_temps = _expand_req_values_to_rows(
                temps_np, row_req_pos, dev, torch.float32
            )
            eff_ks_np = np.where(temps_np > 0.0, top_ks_np, 1)
            row_ks = _expand_req_values_to_rows(
                eff_ks_np, row_req_pos, dev, torch.int64
            )
            eff_min_ps_np = np.where(temps_np > 0.0, min_ps_np, 0.0)
            row_min_ps = _expand_req_values_to_rows(
                eff_min_ps_np, row_req_pos, dev, torch.float32
            )
            eff_top_ps_np = np.where(temps_np > 0.0, top_ps_np, 1.0)
            row_top_ps = _expand_req_values_to_rows(
                eff_top_ps_np, row_req_pos, dev, torch.float32
            )

            is_sampled = row_temps > 0.0
            vals_asc = torch.where(
                is_sampled.unsqueeze(-1),
                vals_asc / row_temps.clamp_min(1e-8).unsqueeze(-1),
                vals_asc,
            )
            if bool(np.any(eff_min_ps_np > 0.0)):
                row_max = vals_asc[:, -1:]
                min_p_thr = row_max + torch.log(
                    row_min_ps.clamp_min(1e-38)
                ).unsqueeze(-1)
                vals_asc = vals_asc.masked_fill(
                    (row_min_ps > 0.0).unsqueeze(-1) & (vals_asc < min_p_thr),
                    -float("inf"),
                )
            kth_col = (total_c - row_ks).clamp(0, total_c - 1).unsqueeze(-1)
            kth_val = vals_asc.gather(-1, kth_col)
            vals_asc = vals_asc.masked_fill(vals_asc < kth_val, -float("inf"))
            if bool(np.any(eff_top_ps_np < 1.0)):
                probs_sort = vals_asc.softmax(dim=-1)
                probs_sum = torch.cumsum(probs_sort, dim=-1)
                top_p_mask = (row_top_ps < 1.0).unsqueeze(-1) & (
                    probs_sum <= (1.0 - row_top_ps).unsqueeze(-1)
                )
                top_p_mask[:, -1] = False
                vals_asc = vals_asc.masked_fill(top_p_mask, -float("inf"))

        return _sample_candidates_gumbel(
            vals_asc,
            ids_asc,
            sampler.sampling_states.seeds.gpu,
            sampler.sampling_states.temperature.gpu,
            expanded_idx_mapping,
            positions,
            use_fp64=use_fp64,
        )

    # mode == "full_gumbel"
    logger.info_once(
        "Glimmer TP2 local lm_head filter is active "
        "(path=%s, mode=full_gumbel, rows=%d, gather=%dB).",
        path_tag,
        num_rows,
        num_rows * (16 if use_fp64 else 8),
    )
    local_vals, local_ids = _local_gumbel_argmax(
        local_logits,
        vocab_start,
        expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        positions,
        use_fp64=use_fp64,
    )
    return _reduce_tp2_val_id(
        local_vals, local_ids, all_gather_fn, tp_size=tp_size, use_fp64=use_fp64
    )


def _tree_row_positions_and_req_pos(
    tree_round: TreeRound, input_batch: InputBatch, device: torch.device
) -> tuple[torch.Tensor, np.ndarray]:
    tree = tree_round.tree
    if tree.is_dynamic:
        assert tree.row_offsets is not None
        anchor_pos = input_batch.positions.index_select(
            0, tree.row_offsets[:-1].long()
        )
        positions = tree.positions(anchor_pos, device)
        counts = (
            tree.row_counts.detach().cpu().numpy()
            if tree.row_counts is not None
            else np.diff(tree.row_offsets.detach().cpu().numpy())
        )
        row_req_pos = np.repeat(np.arange(tree.num_reqs, dtype=np.int64), counts)
        return positions, row_req_pos
    if tree.num_reqs > 1:
        r = tree.rows_per_req
        anchor_pos = input_batch.positions[: tree.num_reqs * r : r]
        positions = tree.positions(anchor_pos, device)
        row_req_pos = np.repeat(np.arange(tree.num_reqs, dtype=np.int64), r)
        return positions, row_req_pos
    positions = tree.positions(input_batch.positions[0], device)
    row_req_pos = np.zeros(int(tree.tokens.numel()), dtype=np.int64)
    return positions, row_req_pos


def tp2_local_tree_winners(
    model: Any,
    sample_hidden: torch.Tensor,
    tree_round: TreeRound,
    sampler: Sampler | None,
    input_batch: InputBatch,
    *,
    all_gather_fn: Callable[..., torch.Tensor] = tensor_model_parallel_all_gather,
) -> torch.Tensor | None:
    """Compute exact tree winners using shard-local TP2 `lm_head` filtering.

    Supports both singleton (`num_reqs == 1`, `M == 16`) and batched/dynamic
    trees (`num_reqs >= 1`, `M <= 64`). Returns `[M]` `int64` global token IDs
    on eligible TP2 Glimmer steps, or `None` to fall back cleanly to full-vocab
    `compute_sample_logits`.
    """
    lm_head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    if lm_head is None or lp is None or getattr(lm_head, "tp_size", 1) != 2:
        return None
    if lp.soft_cap is not None or lp.scale != 1.0 or lp.logits_as_input:
        return None
    out_scale = float(getattr(model, "output_multiplier", 1.0))
    soft_cap = getattr(model, "final_logit_softcapping", None)
    if out_scale <= 0.0 or (soft_cap is not None and float(soft_cap) <= 0.0):
        return None

    idx_mapping_np = np.asarray(input_batch.idx_mapping_np)
    classified = _classify_batch_sampling(
        sampler, idx_mapping_np, force_greedy=not tree_round.sampled
    )
    if classified is None:
        return None
    mode, k_gather, temps_np, top_ks_np, top_ps_np, min_ps_np = classified

    num_rows = int(tree_round.tree.tokens.numel())
    expanded_idx = _row_idx_mapping(input_batch, num_rows)
    positions: torch.Tensor | None = None
    row_req_pos: np.ndarray | None = None
    if mode != "greedy":
        positions, row_req_pos = _tree_row_positions_and_req_pos(
            tree_round, input_batch, sample_hidden.device
        )
    return _tp2_local_winners(
        model,
        sample_hidden,
        mode=mode,
        k_gather=k_gather,
        temps_np=temps_np,
        top_ks_np=top_ks_np,
        top_ps_np=top_ps_np,
        min_ps_np=min_ps_np,
        sampler=sampler,
        expanded_idx_mapping=expanded_idx,
        positions=positions,
        row_req_pos=row_req_pos,
        path_tag="tree",
        all_gather_fn=all_gather_fn,
    )


def tp2_local_sample(
    model: Any,
    sample_hidden: torch.Tensor,
    sampler: Sampler | None,
    input_batch: InputBatch,
    rejection_sampler: Any | None = None,
    *,
    num_drafts: torch.Tensor | None = None,
    all_gather_fn: Callable[..., torch.Tensor] = tensor_model_parallel_all_gather,
) -> Any | None:
    """Compute exact non-tree `SamplerOutput` using shard-local TP2 `lm_head`.

    Covers AR/prefill final-token sampling (greedy, `top_k <= 128` + `top_p`/
    `min_p`, and full-vocab Gumbel-max) AND greedy drafted linear chain
    verification (Prompt Lookup / K=7/15 Chain). Fails closed (`None`) whenever
    logprobs, penalties, logit_bias, bad_words, thinking_budget, trace replay,
    NaN counting, sampling masks, watermarking, synthetic/fly rejection, or
    sampled drafted chains are active.
    """
    if sampler is None or input_batch.num_reqs == 0:
        return None
    lm_head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    if lm_head is None or lp is None or getattr(lm_head, "tp_size", 1) != 2:
        return None
    if lp.soft_cap is not None or lp.scale != 1.0 or lp.logits_as_input:
        return None
    out_scale = float(getattr(model, "output_multiplier", 1.0))
    soft_cap = getattr(model, "final_logit_softcapping", None)
    if out_scale <= 0.0 or (soft_cap is not None and float(soft_cap) <= 0.0):
        return None

    idx_mapping_np = np.asarray(input_batch.idx_mapping_np)
    if (
        getattr(sampler, "compute_nans", False)
        or getattr(sampler, "return_sampling_mask", False)
        or getattr(sampler, "trace_replay_state", None) is not None
        or sampler.get_logprobs_dims(idx_mapping_np) is not None
    ):
        return None

    is_drafted = (
        input_batch.num_draft_tokens > 0 and rejection_sampler is not None
    )
    if is_drafted and (
        getattr(rejection_sampler, "watermark_key", None) is not None
        or getattr(rejection_sampler, "fly_window_size", 0) > 0
        or getattr(rejection_sampler, "synthetic_conditional_rates", None) is not None
    ):
        return None

    classified = _classify_batch_sampling(sampler, idx_mapping_np)
    if classified is None:
        return None
    mode, k_gather, temps_np, top_ks_np, top_ps_np, min_ps_np = classified

    # Sampled drafted chains use Leviathan/Sun probabilistic rejection over
    # full/draft distributions; fail closed to standard RejectionSampler.
    if is_drafted and mode != "greedy":
        return None

    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    num_rows = int(sample_hidden.shape[0])
    expanded_idx = _row_idx_mapping(input_batch, num_rows)

    if not is_drafted:
        positions: torch.Tensor | None = None
        row_req_pos: np.ndarray | None = None
        if mode != "greedy":
            positions = input_batch.positions[input_batch.logits_indices]
            row_req_pos = np.arange(input_batch.num_reqs, dtype=np.int64)
        winners = _tp2_local_winners(
            model,
            sample_hidden,
            mode=mode,
            k_gather=k_gather,
            temps_np=temps_np,
            top_ks_np=top_ks_np,
            top_ps_np=top_ps_np,
            min_ps_np=min_ps_np,
            sampler=sampler,
            expanded_idx_mapping=expanded_idx,
            positions=positions,
            row_req_pos=row_req_pos,
            path_tag="ar",
            all_gather_fn=all_gather_fn,
        )
        if winners is None:
            return None
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_empty(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
            single_token=True,
        )
        return SamplerOutput(
            sampled_token_ids=winners.view(-1, 1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    # Greedy drafted linear chain verification.
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

    draft_sampled, _ = gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        sampler.req_states.prefill_len.gpu,
        num_drafts,
    )
    winners = _tp2_local_winners(
        model,
        sample_hidden,
        mode="greedy",
        k_gather=1,
        temps_np=temps_np,
        top_ks_np=top_ks_np,
        top_ps_np=top_ps_np,
        min_ps_np=min_ps_np,
        sampler=sampler,
        expanded_idx_mapping=expanded_idx,
        positions=None,
        row_req_pos=None,
        path_tag="chain",
        all_gather_fn=all_gather_fn,
    )
    if winners is None:
        return None
    sampled, raw_num_sampled = _chain_accept_from_winners(
        winners,
        draft_sampled,
        input_batch.cu_num_logits,
        rejection_sampler.num_speculative_steps,
    )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        raw_num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        sampler.req_states.prefill_len.gpu,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )


@torch.inference_mode()
def warmup_tp2_local_lm_head(model_runner: GPUModelRunner) -> None:
    """Precompile TP2 local lm_head Triton kernels before JIT monitoring starts."""
    if not (
        (
            envs.VLLM_ROCM_GLIMMER_TP2_LOCAL_LM_HEAD
            or envs.VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS
        )
        and model_runner.parallel_config.tensor_parallel_size == 2
        and model_runner.device.type == "cuda"
        and HAS_TRITON
        and model_runner.sampler is not None
    ):
        return

    device = model_runner.device
    use_fp64 = model_runner.sampler.use_fp64_gumbel
    expanded_idx = torch.zeros(16, dtype=torch.int64, device=device)
    seeds = torch.tensor([12345], dtype=torch.int64, device=device)
    positions = torch.arange(16, dtype=torch.int64, device=device)
    temp = torch.tensor([1.0], dtype=torch.float32, device=device)

    for k_pad in _WARMUP_CAND_KPADS:
        vals = torch.zeros((16, k_pad), dtype=torch.float32, device=device)
        ids = torch.arange(k_pad, dtype=torch.int64, device=device).expand(16, -1)
        _sample_candidates_gumbel(
            vals, ids, seeds, temp, expanded_idx, positions, use_fp64=use_fp64
        )

    lm_head = getattr(model_runner.model, "lm_head", None)
    part_vocab = getattr(lm_head, "num_embeddings_per_partition", None)
    shard_vocab = (
        int(part_vocab)
        if part_vocab is not None
        else max(1, (model_runner.vocab_size + 1) // 2)
    )
    dummy_logits = torch.zeros(
        (16, shard_vocab), dtype=model_runner.dtype, device=device
    )
    _local_gumbel_argmax(
        dummy_logits,
        0,
        expanded_idx,
        temp,
        seeds,
        positions,
        use_fp64=use_fp64,
    )

    if envs.VLLM_ROCM_GLIMMER_TP2_LOCAL_TOPK_LOGITS:
        spec_steps = max(1, int(getattr(model_runner, "num_speculative_steps", 15)))
        winners = torch.zeros(spec_steps + 1, dtype=torch.int64, device=device)
        draft_sampled = torch.zeros(spec_steps + 1, dtype=torch.int32, device=device)
        cu = torch.tensor([0, spec_steps + 1], dtype=torch.int32, device=device)
        _chain_accept_from_winners(winners, draft_sampled, cu, spec_steps)
