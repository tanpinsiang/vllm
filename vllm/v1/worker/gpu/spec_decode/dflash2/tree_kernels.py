# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Device-side selection, staging and commit for the 16-row Glimmer tree."""

from functools import cached_property

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    murmur3_uniform64,
)

from .tree import (
    DeviceDraftTree,
    TrustTable,
    calibrate_tree_log_probs,
    calibrate_tree_log_probs_batched,
    follow_batched_device_path,
)

logger = init_logger(__name__)

_TREE_ROWS = 16
_BATCHED_MAX_REQS = 4
_BATCHED_MAX_TOTAL_ROWS = 64
_BATCHED_SUPPORTED_ROWS = (8, 12, 16)
_COPY_TILE = 128
_M32 = 0xFFFFFFFF
DEFAULT_RNG_MODE = "f5"
DEFAULT_RNG_SCALE = 0.70
DEFAULT_RNG_MAX_DEPTH = 15
DEFAULT_ZE_BETA = 0.25


def parse_rng_tree_config(
    *,
    mode_spec: str | None = None,
    scale_spec: str | None = None,
    max_depth_spec: str | None = None,
    ze_beta_spec: str | None = None,
) -> tuple[str, float, int, float]:
    """Parse RNG-coupled tree env specs into `(mode, rng_scale, max_depth, ze_beta)`."""
    raw_mode = (mode_spec or "").strip().lower()
    mode = raw_mode or DEFAULT_RNG_MODE
    if mode not in ("f5", "f5_safe", "ze"):
        raise ValueError(
            "VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE must be 'f5', 'f5_safe', or 'ze', "
            f"got {mode_spec!r}"
        )
    raw_scale = (scale_spec or "").strip()
    rng_scale = DEFAULT_RNG_SCALE if not raw_scale else float(raw_scale)
    if not torch.isfinite(torch.tensor(rng_scale)) or rng_scale < 0.0:
        raise ValueError(
            "VLLM_GLIMMER_SAMPLED_TREE_RNG_SCALE must be finite and >= 0, "
            f"got {scale_spec!r}"
        )
    raw_depth = (max_depth_spec or "").strip()
    max_depth = DEFAULT_RNG_MAX_DEPTH if not raw_depth else int(raw_depth)
    if max_depth < 0:
        raise ValueError(
            "VLLM_GLIMMER_SAMPLED_TREE_RNG_MAX_DEPTH must be >= 0, "
            f"got {max_depth_spec!r}"
        )
    raw_beta = (ze_beta_spec or "").strip()
    ze_beta = DEFAULT_ZE_BETA if not raw_beta else float(raw_beta)
    if not torch.isfinite(torch.tensor(ze_beta)) or ze_beta < 0.0:
        raise ValueError(
            "VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA must be finite and >= 0, "
            f"got {ze_beta_spec!r}"
        )
    return mode, rng_scale, max_depth, ze_beta


def _rotl32_py(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (32 - shift))) & _M32


def _murmur3_mix_py(h: int, key: int) -> int:
    key = (key * 0xCC9E2D51) & _M32
    key = _rotl32_py(key, 15)
    key = (key * 0x1B873593) & _M32
    h ^= key
    h = _rotl32_py(h, 13)
    return (h * 5 + 0xE6546B64) & _M32


def _murmur3_fmix32_py(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _M32
    return (h ^ (h >> 16)) & _M32


def _murmur3_hash32_py(seed: int, pos: int, offset: int, domain: int = 0) -> int:
    h = domain & _M32
    h = _murmur3_mix_py(h, seed & _M32)
    h = _murmur3_mix_py(h, (seed >> 32) & _M32)
    h = _murmur3_mix_py(h, pos & _M32)
    h = _murmur3_mix_py(h, offset & _M32)
    return _murmur3_fmix32_py(h ^ 16)


def murmur3_gumbel_cpu(
    seed: int,
    pos: int,
    token_ids: torch.Tensor,
    *,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Bit-exact CPU mirror of `vllm.v1.worker.gpu.sample.gumbel` Murmur3 Gumbel."""
    flat_ids = token_ids.reshape(-1).tolist()
    if use_fp64:
        r53 = []
        for tid in flat_ids:
            lo = _murmur3_hash32_py(seed, pos, int(tid), domain=0)
            hi = _murmur3_hash32_py(seed, pos, int(tid), domain=0x9E3779B9)
            r53.append(((hi << 32) | lo) >> 11)
        r53_t = torch.tensor(r53, dtype=torch.float64)
        u = (r53_t + 0.5) * 1.1102230246251565e-16
        u = torch.where(u == 1.0, u - 1.1102230246251565e-16, u)
        g = (-torch.log(-torch.log(u))).to(torch.float32)
    else:
        r32 = [_murmur3_hash32_py(seed, pos, int(tid), domain=0) for tid in flat_ids]
        hi16 = torch.tensor([v >> 16 for v in r32], dtype=torch.float32)
        lo16 = torch.tensor([v & 0xFFFF for v in r32], dtype=torch.float32)
        u = hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10
        poly = torch.full_like(u, 1.0 / 8.0)
        poly = (1.0 / 7.0) + u * poly
        poly = (1.0 / 6.0) + u * poly
        poly = (1.0 / 5.0) + u * poly
        poly = (1.0 / 4.0) + u * poly
        poly = (1.0 / 3.0) + u * poly
        poly = (1.0 / 2.0) + u * poly
        poly = 1.0 + u * poly
        series = -u * poly
        direct = torch.log(torch.clamp(1.0 - u, min=5.960464477539063e-08))
        log1m = torch.where(u < 0.25, series, direct)
        g = -torch.log(-log1m)
    return g.reshape(token_ids.shape)


@triton.jit
def _apply_rng_gumbel_weights_kernel(
    weights_ptr,
    w_stride_0,
    w_stride_1,
    ids_ptr,
    ids_stride_0,
    seeds_ptr,
    idx_mapping_ptr,
    base_pos_ptr,
    rng_param,
    USE_FP64: tl.constexpr,
    USE_ZE: tl.constexpr,
    GATE_TAIL: tl.constexpr,
):
    d = tl.program_id(0).to(tl.int64)
    req_idx = tl.load(idx_mapping_ptr).to(tl.int64)
    if req_idx < 0:
        return
    seed = tl.load(seeds_ptr + req_idx).to(tl.int64)
    pos = tl.load(base_pos_ptr).to(tl.int64) + d

    c = tl.arange(0, 16)
    tok_ids = tl.load(ids_ptr + d * ids_stride_0 + c).to(tl.int64)
    valid_tok = tok_ids >= 0
    safe_ids = tl.where(valid_tok, tok_ids, 0)

    if USE_FP64:
        u = murmur3_uniform64(seed, pos, safe_ids)
        e = (-tl.log(u)).to(tl.float32)
    else:
        u = murmur3_uniform32(seed, pos, safe_ids)
        e = -_log1p_neg_stable(u)
    g = -tl.log(e)
    g = tl.where(valid_tok, g, 0.0)
    e = tl.where(valid_tok, e, 1.0)

    p = tl.arange(0, 16)
    w_offs = d * w_stride_0 + p[:, None] * w_stride_1 + c[None, :]
    w = tl.load(weights_ptr + w_offs).to(tl.float32)
    w = tl.where(w == w, w, -float("inf"))

    # Preserve TRUST's sub-1.0 row log-mass (depth shrinkage); for normalized
    # log-probs (`sum(exp(w)) == 1`), `base_log_mass == 0.0`.
    base_max = tl.max(w, axis=1)
    base_finite = base_max > -float("inf")
    base_safe = tl.where(base_finite, base_max, 0.0)
    base_lse = base_safe + tl.log(tl.sum(tl.exp(w - base_safe[:, None]), axis=1))
    base_log_mass = tl.minimum(tl.where(base_finite, base_lse, 0.0), 0.0)

    param = tl.cast(rng_param, tl.float32)
    if USE_ZE:
        q = tl.maximum(tl.exp(w), 1.0e-12)
        vals = tl.where(
            w > -float("inf"),
            -param * e[None, :] / q,
            -float("inf"),
        )
    elif GATE_TAIL:
        # Suppress Gumbel boost on dead tail candidates (p < ~5%) that top_p
        # filtering frequently masks out in target verification.
        g_eff = tl.where(w >= -3.0, g[None, :], 0.0)
        vals = w + param * g_eff
    else:
        vals = w + param * g[None, :]
    row_max = tl.max(vals, axis=1)
    has_finite = row_max > -float("inf")
    safe_max = tl.where(has_finite, row_max, 0.0)
    shifted = vals - safe_max[:, None]
    lse = safe_max + tl.log(tl.sum(tl.exp(shifted), axis=1))
    if USE_ZE:
        out = tl.where(has_finite[:, None], vals - lse[:, None], -float("inf"))
    else:
        out = tl.where(
            has_finite[:, None],
            vals - lse[:, None] + base_log_mass[:, None],
            -float("inf"),
        )
    tl.store(weights_ptr + w_offs, out)


def apply_rng_gumbel_weights(
    weights: torch.Tensor,
    ids: torch.Tensor,
    seeds: torch.Tensor,
    idx_mapping: torch.Tensor,
    base_pos: torch.Tensor,
    *,
    rng_scale: float = DEFAULT_RNG_SCALE,
    rng_max_depth: int = DEFAULT_RNG_MAX_DEPTH,
    rng_mode: str = DEFAULT_RNG_MODE,
    ze_beta: float = DEFAULT_ZE_BETA,
    use_fp64: bool = False,
    log_once: bool = True,
) -> torch.Tensor:
    """Apply target-coupled Murmur3 Gumbel noise to `[D, 16, 16]` log-probs.

    Supports three scoring modes over the exact target Gumbel draw
    `G_c = gumbel(seed, base_pos + d, ids[d, c], is_drafting=False)`
    (with exponential `E_c = exp(-G_c)`):
      - `f5`: `log_softmax(weights[d, p, :] + rng_scale * G) + base_log_mass`
      - `f5_safe`: same as `f5`, gating `G` to 0 where `weights < -3.0` (`p < ~5%`)
      - `ze`: `log_softmax(-ze_beta * E / max(exp(weights[d, p, :]), 1e-12))`
    """
    use_ze = rng_mode == "ze"
    gate_tail = rng_mode == "f5_safe"
    param = float(ze_beta if use_ze else rng_scale)
    num_depths = min(int(weights.shape[0]), int(rng_max_depth))
    if param <= 0.0 or num_depths <= 0:
        return weights
    if log_once:
        if use_ze:
            logger.info_once(
                "Glimmer RNG-coupled sampled tree selection is active "
                "(mode=ze, beta=%.3f, max_depth=%d).",
                param,
                num_depths,
            )
        else:
            logger.info_once(
                "Glimmer RNG-coupled sampled tree selection is active "
                "(mode=%s, scale=%.2f, max_depth=%d).",
                rng_mode,
                param,
                num_depths,
            )
    if weights.is_cuda and HAS_TRITON:
        if weights.stride(-1) != 1:
            weights = weights.contiguous()
        if ids.stride(-1) != 1:
            ids = ids.contiguous()
        _apply_rng_gumbel_weights_kernel[(num_depths,)](
            weights,
            weights.stride(0),
            weights.stride(1),
            ids,
            ids.stride(0),
            seeds,
            idx_mapping,
            base_pos,
            param,
            USE_FP64=use_fp64,
            USE_ZE=use_ze,
            GATE_TAIL=gate_tail,
            num_warps=4,
        )
        return weights

    req_idx = int(idx_mapping.reshape(-1)[0].item())
    if req_idx < 0:
        return weights
    seed = int(seeds[req_idx].item())
    pos0 = int(base_pos.reshape(-1)[0].item())
    for d in range(num_depths):
        tok_ids = ids[d].to(torch.int64)
        valid_tok = tok_ids >= 0
        g = murmur3_gumbel_cpu(
            seed,
            pos0 + d,
            torch.where(valid_tok, tok_ids, torch.zeros_like(tok_ids)),
            use_fp64=use_fp64,
        )
        g = torch.where(valid_tok, g, torch.zeros_like(g)).to(
            device=weights.device, dtype=torch.float32
        )
        w = weights[d].float()
        w = torch.where(torch.isnan(w), torch.full_like(w, -torch.inf), w)
        base_max = w.max(dim=-1, keepdim=True).values
        base_finite = torch.isfinite(base_max)
        base_safe = torch.where(base_finite, base_max, torch.zeros_like(base_max))
        base_lse = base_safe + torch.log(
            torch.exp(w - base_safe).sum(dim=-1, keepdim=True)
        )
        base_log_mass = torch.clamp(
            torch.where(base_finite, base_lse, torch.zeros_like(base_lse)), max=0.0
        )
        if use_ze:
            e = torch.where(valid_tok, torch.exp(-g), torch.ones_like(g))
            q = torch.clamp(torch.exp(w), min=1.0e-12)
            vals = torch.where(
                torch.isfinite(w),
                -param * e.unsqueeze(0) / q,
                torch.full_like(w, -torch.inf),
            )
        elif gate_tail:
            g_eff = torch.where(w >= -3.0, g.unsqueeze(0), torch.zeros_like(w))
            vals = w + param * g_eff
        else:
            vals = w + param * g.unsqueeze(0)
        row_max = vals.max(dim=-1, keepdim=True).values
        has_finite = torch.isfinite(row_max)
        safe_max = torch.where(has_finite, row_max, torch.zeros_like(row_max))
        shifted = vals - safe_max
        lse = safe_max + torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
        if use_ze:
            out = torch.where(has_finite, vals - lse, torch.full_like(vals, -torch.inf))
        else:
            out = torch.where(
                has_finite,
                vals - lse + base_log_mass,
                torch.full_like(vals, -torch.inf),
            )
        weights[d].copy_(out.to(weights.dtype))
    return weights


@triton.jit(do_not_specialize=["idx_mapping_stride", "base_pos_stride"])
def _apply_rng_gumbel_weights_batched_kernel(
    weights_ptr,
    w_stride_b,
    w_stride_d,
    w_stride_p,
    ids_ptr,
    ids_stride_b,
    ids_stride_d,
    seeds_ptr,
    idx_mapping_ptr,
    idx_mapping_stride,
    base_pos_ptr,
    base_pos_stride,
    temps_ptr,
    rng_param,
    USE_FP64: tl.constexpr,
    USE_ZE: tl.constexpr,
    GATE_TAIL: tl.constexpr,
    USE_INPUT_STRIDES: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1).to(tl.int64)
    temp = tl.load(temps_ptr + req).to(tl.float32)
    if temp <= 0.0:
        return
    idx_offset = req * idx_mapping_stride if USE_INPUT_STRIDES else req
    req_idx = tl.load(idx_mapping_ptr + idx_offset).to(tl.int64)
    if req_idx < 0:
        return
    seed = tl.load(seeds_ptr + req_idx).to(tl.int64)
    pos_offset = req * base_pos_stride if USE_INPUT_STRIDES else req
    pos = tl.load(base_pos_ptr + pos_offset).to(tl.int64) + d

    c = tl.arange(0, 16)
    tok_ids = tl.load(ids_ptr + req * ids_stride_b + d * ids_stride_d + c).to(tl.int64)
    valid_tok = tok_ids >= 0
    safe_ids = tl.where(valid_tok, tok_ids, 0)

    if USE_FP64:
        u = murmur3_uniform64(seed, pos, safe_ids)
        e = (-tl.log(u)).to(tl.float32)
    else:
        u = murmur3_uniform32(seed, pos, safe_ids)
        e = -_log1p_neg_stable(u)
    g = -tl.log(e)
    g = tl.where(valid_tok, g, 0.0)
    e = tl.where(valid_tok, e, 1.0)

    p = tl.arange(0, 16)
    w_offs = req * w_stride_b + d * w_stride_d + p[:, None] * w_stride_p + c[None, :]
    w = tl.load(weights_ptr + w_offs).to(tl.float32)
    w = tl.where(w == w, w, -float("inf"))

    base_max = tl.max(w, axis=1)
    base_finite = base_max > -float("inf")
    base_safe = tl.where(base_finite, base_max, 0.0)
    base_lse = base_safe + tl.log(tl.sum(tl.exp(w - base_safe[:, None]), axis=1))
    base_log_mass = tl.minimum(tl.where(base_finite, base_lse, 0.0), 0.0)

    param = tl.cast(rng_param, tl.float32)
    if USE_ZE:
        q = tl.maximum(tl.exp(w), 1.0e-12)
        vals = tl.where(
            w > -float("inf"),
            -param * e[None, :] / q,
            -float("inf"),
        )
    elif GATE_TAIL:
        g_eff = tl.where(w >= -3.0, g[None, :], 0.0)
        vals = w + param * g_eff
    else:
        vals = w + param * g[None, :]
    row_max = tl.max(vals, axis=1)
    has_finite = row_max > -float("inf")
    safe_max = tl.where(has_finite, row_max, 0.0)
    shifted = vals - safe_max[:, None]
    lse = safe_max + tl.log(tl.sum(tl.exp(shifted), axis=1))
    if USE_ZE:
        out = tl.where(has_finite[:, None], vals - lse[:, None], -float("inf"))
    else:
        out = tl.where(
            has_finite[:, None],
            vals - lse[:, None] + base_log_mass[:, None],
            -float("inf"),
        )
    tl.store(weights_ptr + w_offs, out)


def apply_rng_gumbel_weights_batched(
    weights: torch.Tensor,
    ids: torch.Tensor,
    seeds: torch.Tensor,
    idx_mapping: torch.Tensor,
    base_pos: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    rng_scale: float = DEFAULT_RNG_SCALE,
    rng_max_depth: int = DEFAULT_RNG_MAX_DEPTH,
    rng_mode: str = DEFAULT_RNG_MODE,
    ze_beta: float = DEFAULT_ZE_BETA,
    use_fp64: bool = False,
    log_once: bool = True,
) -> torch.Tensor:
    """Apply target-coupled Murmur3 Gumbel noise to `[B, D, 16, 16]` log-probs.

    Requests with `temperatures[req] <= 0.0` (greedy) are left untouched.
    """
    use_ze = rng_mode == "ze"
    gate_tail = rng_mode == "f5_safe"
    param = float(ze_beta if use_ze else rng_scale)
    b_size = int(weights.shape[0])
    num_depths = min(int(weights.shape[1]), int(rng_max_depth))
    if b_size <= 0 or param <= 0.0 or num_depths <= 0:
        return weights
    temps = temperatures.to(device=weights.device, dtype=torch.float32).reshape(b_size)
    if log_once:
        if use_ze:
            logger.info_once(
                "Glimmer RNG-coupled sampled tree selection is active "
                "(mode=ze, beta=%.3f, max_depth=%d).",
                param,
                num_depths,
            )
        else:
            logger.info_once(
                "Glimmer RNG-coupled sampled tree selection is active "
                "(mode=%s, scale=%.2f, max_depth=%d).",
                rng_mode,
                param,
                num_depths,
            )
    if weights.is_cuda and HAS_TRITON:
        use_input_strides = torch.version.hip is not None
        if use_input_strides:
            temps = temps.contiguous()
        if weights.stride(-1) != 1:
            weights = weights.contiguous()
        if ids.stride(-1) != 1:
            ids = ids.contiguous()
        _apply_rng_gumbel_weights_batched_kernel[(b_size, num_depths)](
            weights,
            weights.stride(0),
            weights.stride(1),
            weights.stride(2),
            ids,
            ids.stride(0),
            ids.stride(1),
            seeds,
            idx_mapping,
            idx_mapping.stride(0) if use_input_strides else 1,
            base_pos,
            base_pos.stride(0) if use_input_strides else 1,
            temps,
            param,
            USE_FP64=use_fp64,
            USE_ZE=use_ze,
            GATE_TAIL=gate_tail,
            USE_INPUT_STRIDES=use_input_strides,
            num_warps=4,
        )
        return weights

    for req in range(b_size):
        if float(temps[req].item()) <= 0.0:
            continue
        apply_rng_gumbel_weights(
            weights[req],
            ids[req],
            seeds,
            idx_mapping[req : req + 1],
            base_pos[req : req + 1],
            rng_scale=rng_scale,
            rng_max_depth=num_depths,
            rng_mode=rng_mode,
            ze_beta=ze_beta,
            use_fp64=use_fp64,
            log_once=False,
        )
    return weights


@triton.jit
def _select(candidates, weights, anchor, chain, tokens, parents, depths, ancestors):
    lanes = tl.arange(0, 256)
    row = tl.arange(0, 16)
    scores = tl.load(weights + lanes, lanes < 16, other=-float("inf"))
    scores = tl.where(scores == scores, scores, -float("inf"))
    ids = tl.load(chain + row).to(tl.int64)
    parents_v = tl.full((16,), -1, tl.int32)
    depths_v = tl.full((16,), 0, tl.int32)
    bits_v = tl.full((16,), 1, tl.int32)
    valid = tl.load(anchor) == tl.load(chain)

    for node in range(1, 16):
        edge = tl.argmax(scores, 0, tie_break_left=True)
        parent = edge // 16
        choice = edge % 16
        depth = tl.sum(tl.where(row == parent, depths_v, 0), 0) + 1
        bits = tl.sum(tl.where(row == parent, bits_v, 0), 0) | (1 << node)
        cost = tl.max(scores, 0)
        token = tl.load(candidates + (depth - 1) * 16 + choice).to(tl.int64)
        valid = valid & (cost > -float("inf")) & (token >= 0)

        ids = tl.where(row == node, token, ids)
        parents_v = tl.where(row == node, parent, parents_v)
        depths_v = tl.where(row == node, depth, depths_v)
        bits_v = tl.where(row == node, bits, bits_v)
        next_scores = tl.load(
            weights + (depth * 16 + choice) * 16 + lanes % 16,
            (lanes // 16 == node) & (depth < 15),
            other=-float("inf"),
        )
        next_scores = tl.where(next_scores == next_scores, next_scores, -float("inf"))
        scores = tl.where(lanes == edge, -float("inf"), scores)
        scores = tl.where(lanes // 16 == node, cost + next_scores, scores)

    tl.store(tokens + row, tl.where(valid, ids, tl.load(chain + row)))
    tl.store(parents + row, tl.where(valid, parents_v, row - 1))
    tl.store(depths + row, tl.where(valid, depths_v, row))
    tl.store(ancestors + row, tl.where(valid, bits_v, (1 << (row + 1)) - 1))


@triton.jit
def _stage_or_restore(
    tokens,
    depth,
    bits,
    positions,
    ids,
    paths,
    saved_positions,
    saved_ids,
    RESTORE: tl.constexpr,
    STAGE_IDS: tl.constexpr,
):
    row = tl.arange(0, 16)
    if RESTORE:
        tl.store(positions + row, tl.load(saved_positions + row))
        if STAGE_IDS:
            tl.store(ids + row, tl.load(saved_ids + row))
        tl.store(paths + row * 17, row)
        tl.store(paths + row[:, None] * 17 + 1 + row[None, :], row[None, :])
    else:
        pos = tl.load(positions + row)
        base = tl.load(positions)
        depth_v = tl.load(depth + row)
        tl.store(saved_positions + row, pos)
        tl.store(positions + row, base + depth_v)
        if STAGE_IDS:
            tl.store(saved_ids + row, tl.load(ids + row))
            tl.store(ids + row, tl.load(tokens + row))
        visible = (tl.load(bits + row)[:, None] & (1 << row[None, :])) != 0
        rank = tl.cumsum(visible.to(tl.int32), axis=1)
        tl.store(paths + row * 17, depth_v)
        tl.store(paths + row[:, None] * 17 + rank, row[None, :], visible)


@triton.jit
def _accept(parents, tokens, winners, accepted, emitted, count):
    row = tl.arange(0, 16)
    parent_v = tl.load(parents + row)
    tokens_v = tl.load(tokens + row)
    at = 0
    n = 0
    for i in range(16):
        if at < 16:
            token = tl.load(winners + at)
            tl.store(accepted + i, at)
            tl.store(emitted + i, token)
            at = tl.min(tl.where((parent_v == at) & (tokens_v == token), row, 16), 0)
            n += 1
        else:
            tl.store(accepted + i, i)
            tl.store(emitted + i, -1)
    tl.store(count, n)


@triton.jit
def _compact(table, accepted, count, TILE: tl.constexpr):
    info = table + tl.program_id(0) * 8
    values = tl.load(info).to(tl.pointer_type(tl.uint16))
    slots = tl.load(info + 1).to(tl.pointer_type(tl.int64))
    page_stride = tl.load(info + 2)
    row_stride = tl.load(info + 3)
    head_stride = tl.load(info + 4)
    width = tl.load(info + 5)
    columns = tl.load(info + 6)
    page_size = tl.load(info + 7)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    if tl.program_id(1) * TILE < columns:
        offset = col // width * head_stride + col % width
        n = tl.load(count)
        # Each program owns a disjoint column tile. Accepted indices increase
        # strictly, so an earlier destination cannot clobber a future source.
        for dst in range(1, n):
            src = tl.load(accepted + dst)
            if src != dst:
                if page_size > 0:
                    dst_slot = tl.load(slots + dst)
                    src_slot = tl.load(slots + src)
                    # PAD_SLOT_ID is negative. It has no physical cache row.
                    if dst_slot >= 0 and src_slot >= 0:
                        src_base = src_slot // page_size * page_stride
                        src_base += src_slot % page_size * row_stride
                        dst_base = dst_slot // page_size * page_stride
                        dst_base += dst_slot % page_size * row_stride
                        data = tl.load(values + src_base + offset, col < columns, 0)
                        tl.store(values + dst_base + offset, data, col < columns)
                else:
                    data = tl.load(values + src * row_stride + offset, col < columns, 0)
                    tl.store(values + dst * row_stride + offset, data, col < columns)


class TreeBuffers:
    def __init__(self, device: torch.device):
        self.device = device
        self.tree = DeviceDraftTree(
            *(
                torch.empty(_TREE_ROWS, dtype=torch.int64, device=device)
                for _ in range(4)
            )
        )
        self.accepted = torch.empty(_TREE_ROWS, dtype=torch.int32, device=device)
        self.emitted = torch.empty((1, _TREE_ROWS), dtype=torch.int64, device=device)
        self.count = torch.empty(1, dtype=torch.int32, device=device)
        self.saved_positions = torch.empty(_TREE_ROWS, dtype=torch.int64, device=device)
        self.saved_ids = torch.empty(_TREE_ROWS, dtype=torch.int32, device=device)
        self.compactor = None

    def select(
        self,
        ids,
        scores,
        anchor,
        chain,
        *,
        temperature: float = 1.0,
        trust_table: TrustTable | None = None,
        seeds: torch.Tensor | None = None,
        idx_mapping: torch.Tensor | None = None,
        base_pos: torch.Tensor | None = None,
        use_fp64: bool = False,
        rng_scale: float = 0.0,
        rng_max_depth: int = DEFAULT_RNG_MAX_DEPTH,
        rng_mode: str = DEFAULT_RNG_MODE,
        ze_beta: float = 0.0,
    ):
        # Retain the reference normalization and lower-index tie break.
        # Greedy (temperature <= 0.0) always skips TRUST calibration and RNG coupling.
        rng_param = ze_beta if rng_mode == "ze" else rng_scale
        use_rng = (
            temperature > 0.0
            and rng_param > 0.0
            and rng_max_depth > 0
            and seeds is not None
            and idx_mapping is not None
            and base_pos is not None
        )
        # Zero Entropy (`ze`) computes `-beta * E_c / q_c` over raw
        # `softmax(scores / T)` probabilities; TRUST odds-power flattening
        # inflates low-probability tails by 5-7x and distorts `E_c / q_c`.
        eff_trust = None if (use_rng and rng_mode == "ze") else trust_table
        if temperature <= 0.0 or (eff_trust is None and temperature == 1.0):
            weights = scores.float().log_softmax(-1)
        else:
            weights = calibrate_tree_log_probs(scores, temperature, eff_trust)
        if use_rng:
            weights = apply_rng_gumbel_weights(
                weights,
                ids,
                seeds,
                idx_mapping,
                base_pos,
                rng_scale=rng_scale,
                rng_max_depth=rng_max_depth,
                rng_mode=rng_mode,
                ze_beta=ze_beta,
                use_fp64=use_fp64,
            )
        tree = self.tree
        if envs.VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX:
            from .tree_rdna_flydsl import (
                is_rdna_tree_flydsl_enabled,
                rdna_tree_select,
            )

            if is_rdna_tree_flydsl_enabled(self.device):
                rdna_tree_select(
                    ids,
                    weights,
                    anchor,
                    chain,
                    tree.tokens,
                    tree.parents,
                    tree.depths,
                    tree.ancestors,
                )
                return tree
        _select[(1,)](
            ids,
            weights,
            anchor,
            chain,
            tree.tokens,
            tree.parents,
            tree.depths,
            tree.ancestors,
            num_warps=4,
        )
        return tree

    def stage(self, positions, ids, paths, *, restore=False, stage_ids=True):
        tree = self.tree
        if envs.VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX:
            from .tree_rdna_flydsl import (
                is_rdna_tree_flydsl_enabled,
                rdna_tree_stage_restore,
            )

            if is_rdna_tree_flydsl_enabled(self.device):
                rdna_tree_stage_restore(
                    tree.tokens,
                    tree.depths,
                    tree.ancestors,
                    positions,
                    ids,
                    paths,
                    self.saved_positions,
                    self.saved_ids,
                    restore=restore,
                    stage_ids=stage_ids,
                )
                return
        _stage_or_restore[(1,)](
            tree.tokens,
            tree.depths,
            tree.ancestors,
            positions,
            ids,
            paths,
            self.saved_positions,
            self.saved_ids,
            restore,
            stage_ids,
            num_warps=4,
        )

    def accept(
        self,
        logits: torch.Tensor | None = None,
        *,
        winners: torch.Tensor | None = None,
    ):
        if winners is None:
            assert logits is not None
            winners = logits.argmax(dim=-1)
        tree = self.tree
        if envs.VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX:
            from .tree_rdna_flydsl import (
                is_rdna_tree_flydsl_enabled,
                rdna_tree_accept,
            )

            if is_rdna_tree_flydsl_enabled(self.device):
                if winners.dtype != torch.int64:
                    winners = winners.to(torch.int64)
                rdna_tree_accept(
                    tree.parents,
                    tree.tokens,
                    winners,
                    self.accepted,
                    self.emitted,
                    self.count,
                )
                return self.emitted, self.count
        _accept[(1,)](
            tree.parents,
            tree.tokens,
            winners,
            self.accepted,
            self.emitted,
            self.count,
            num_warps=1,
        )
        return self.emitted, self.count

    def compact(self, caches, hidden_states, auxiliary):
        if self.compactor is None:
            hidden = (hidden_states, *(auxiliary or ()))
            if any(
                t.ndim != 2 or t.stride(-1) != 1 or t.element_size() != 2
                for t in hidden
            ):
                return False
            self.compactor = PackedTreeRows(caches, hidden)
        self.compactor(self.accepted, self.count)
        return True

    def warmup(self):
        """Compile the new kernels before vLLM enables its runtime JIT monitor."""
        if envs.VLLM_ROCM_GLIMMER_RDNA_TREE_GRAPH_FIX:
            from .tree_rdna_flydsl import (
                is_rdna_tree_flydsl_enabled,
                warm_up_rdna_tree_kernels,
            )

            if is_rdna_tree_flydsl_enabled(self.device):
                warm_up_rdna_tree_kernels(self.device)
                return
        positions = torch.arange(16, device=self.device, dtype=torch.int64)
        chain = positions.int()
        paths = torch.empty((16, 17), device=self.device, dtype=torch.int32)
        scores = torch.zeros((15, 16, 16), device=self.device)
        anchor = chain[0].long()
        for dtype in (torch.int32, torch.int64):
            ids = torch.zeros((15, 16), dtype=dtype, device=self.device)
            self.select(ids, scores, anchor, chain)
        for write_ids in (False, True):
            self.stage(positions, chain, paths, stage_ids=write_ids)
            self.stage(positions, chain, paths, restore=True, stage_ids=write_ids)
        self.accept(torch.zeros((16, 16), device=self.device))
        hidden = torch.zeros((16, 128), dtype=torch.bfloat16, device=self.device)
        PackedTreeRows((), (hidden,))(self.accepted, self.count)


class PackedTreeRows:
    """Stable device addresses for packed K+V planes and the drafter taps."""

    def __init__(self, caches, hidden_states):
        self.caches = tuple(caches)
        self.hidden_states = tuple(hidden_states)

    @cached_property
    def descriptors(self):
        rows = []
        for pages, slots in self.caches:
            # The cache view is [page, token, head, packed K+V].
            page_stride, token_stride, head_stride, _ = pages.stride()
            width = pages.size(-1)
            rows.append(
                (
                    pages.data_ptr(),
                    slots.data_ptr(),
                    page_stride,
                    token_stride,
                    head_stride,
                    width,
                    pages.size(2) * width,
                    pages.size(1),
                )
            )
        for hidden in self.hidden_states:
            rows.append(
                (
                    hidden.data_ptr(),
                    0,
                    0,
                    hidden.stride(0),
                    0,
                    hidden.size(1),
                    hidden.size(1),
                    0,
                )
            )
        like = self.hidden_states[0]
        table = torch.tensor(rows, dtype=torch.int64, device="cpu", pin_memory=True)
        return table.to(like.device, non_blocking=True), max(r[6] for r in rows)

    def __call__(self, accepted, count):
        table, width = self.descriptors
        from vllm import envs

        from .tree_rdna_flydsl import is_rdna_tree_flydsl_enabled, rdna_tree_compact

        if is_rdna_tree_flydsl_enabled(table.device):
            rdna_tree_compact(table, width, accepted, count)
            return
        if envs.VLLM_ROCM_GLIMMER_BATCHED_COMPACT and torch.version.hip is not None:
            from vllm.platforms.rocm import _ON_GFX950

            if _ON_GFX950:
                from .tree_compact_flydsl import launch_table_compact

                launch_table_compact(table, width, accepted, count)
                return
        _compact[(table.size(0), triton.cdiv(width, _COPY_TILE))](
            table,
            accepted,
            count,
            _COPY_TILE,
            num_warps=4,
        )

    def compact_batched(
        self,
        accepted: torch.Tensor,
        count: torch.Tensor,
        num_reqs: int,
        rows_per_req: int,
    ) -> None:
        table, width = self.descriptors
        _compact_batched[(table.size(0), num_reqs, triton.cdiv(width, _COPY_TILE))](
            table,
            accepted,
            count,
            ROWS=rows_per_req,
            TILE=_COPY_TILE,
            num_warps=4,
        )


@triton.jit
def _select_batched(
    candidates,
    cand_stride_b,
    cand_stride_d,
    weights,
    w_stride_b,
    w_stride_d,
    w_stride_p,
    anchors,
    chain,
    tokens,
    parents,
    depths,
    ancestors,
    ROWS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    base_row = req * ROWS
    cand_base = candidates + req * cand_stride_b
    w_base = weights + req * w_stride_b

    lanes = tl.arange(0, 256)
    row = tl.arange(0, 16)
    rmask = row < ROWS
    scores = tl.load(w_base + lanes, lanes < 16, other=-float("inf"))
    scores = tl.where(scores == scores, scores, -float("inf"))
    chain_v = tl.load(chain + base_row + row, mask=rmask, other=0).to(tl.int64)
    ids = chain_v
    parents_v = tl.full((16,), -1, tl.int32)
    depths_v = tl.full((16,), 0, tl.int32)
    bits_v = tl.full((16,), 1, tl.int32)
    valid = tl.load(anchors + req).to(tl.int64) == tl.load(chain + base_row).to(
        tl.int64
    )

    for node in range(1, ROWS):
        edge = tl.argmax(scores, 0, tie_break_left=True)
        parent = edge // 16
        choice = edge % 16
        depth = tl.sum(tl.where(row == parent, depths_v, 0), 0) + 1
        bits = tl.sum(tl.where(row == parent, bits_v, 0), 0) | (1 << node)
        cost = tl.max(scores, 0)
        token = tl.load(cand_base + (depth - 1) * cand_stride_d + choice).to(tl.int64)
        valid = valid & (cost > -float("inf")) & (token >= 0)

        ids = tl.where(row == node, token, ids)
        parents_v = tl.where(row == node, parent, parents_v)
        depths_v = tl.where(row == node, depth, depths_v)
        bits_v = tl.where(row == node, bits, bits_v)
        next_scores = tl.load(
            w_base + depth * w_stride_d + choice * w_stride_p + (lanes % 16),
            (lanes // 16 == node) & (depth < MAX_DEPTH),
            other=-float("inf"),
        )
        next_scores = tl.where(next_scores == next_scores, next_scores, -float("inf"))
        scores = tl.where(lanes == edge, -float("inf"), scores)
        scores = tl.where(lanes // 16 == node, cost + next_scores, scores)

    tl.store(tokens + base_row + row, tl.where(valid, ids, chain_v), mask=rmask)
    tl.store(parents + base_row + row, tl.where(valid, parents_v, row - 1), mask=rmask)
    tl.store(depths + base_row + row, tl.where(valid, depths_v, row), mask=rmask)
    tl.store(
        ancestors + base_row + row,
        tl.where(valid, bits_v, (1 << (row + 1)) - 1),
        mask=rmask,
    )


@triton.jit
def _stage_or_restore_batched(
    tokens,
    depth,
    bits,
    positions,
    ids,
    paths,
    saved_positions,
    saved_ids,
    ROWS: tl.constexpr,
    RESTORE: tl.constexpr,
    STAGE_IDS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    base_row = req * ROWS
    row = tl.arange(0, 16)
    rmask = row < ROWS
    col = tl.arange(0, 16)
    cmask = col < ROWS
    if RESTORE:
        tl.store(
            positions + base_row + row,
            tl.load(saved_positions + base_row + row, mask=rmask, other=0),
            mask=rmask,
        )
        if STAGE_IDS:
            tl.store(
                ids + base_row + row,
                tl.load(saved_ids + base_row + row, mask=rmask, other=0),
                mask=rmask,
            )
        tl.store(paths + (base_row + row) * 17, row, mask=rmask)
        tl.store(
            paths + (base_row + row[:, None]) * 17 + 1 + col[None, :],
            tl.where(cmask[None, :], col[None, :], ROWS),
            mask=rmask[:, None],
        )
    else:
        pos = tl.load(positions + base_row + row, mask=rmask, other=0)
        base = tl.load(positions + base_row)
        depth_v = tl.load(depth + base_row + row, mask=rmask, other=0)
        tl.store(saved_positions + base_row + row, pos, mask=rmask)
        tl.store(positions + base_row + row, base + depth_v, mask=rmask)
        if STAGE_IDS:
            tl.store(
                saved_ids + base_row + row,
                tl.load(ids + base_row + row, mask=rmask, other=0),
                mask=rmask,
            )
            tl.store(
                ids + base_row + row,
                tl.load(tokens + base_row + row, mask=rmask, other=0),
                mask=rmask,
            )
        bits_v = tl.load(bits + base_row + row, mask=rmask, other=1)
        visible = ((bits_v[:, None] & (1 << col[None, :])) != 0) & cmask[None, :]
        rank = tl.cumsum(visible.to(tl.int32), axis=1)
        tl.store(paths + (base_row + row) * 17, depth_v, mask=rmask)
        tl.store(
            paths + (base_row + row[:, None]) * 17 + rank,
            col[None, :],
            mask=rmask[:, None] & visible,
        )


@triton.jit
def _accept_batched(
    parents,
    tokens,
    winners,
    accepted,
    emitted,
    emitted_stride,
    count,
    ROWS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    base_row = req * ROWS
    row = tl.arange(0, 16)
    rmask = row < ROWS
    parent_v = tl.load(parents + base_row + row, mask=rmask, other=-2)
    tokens_v = tl.load(tokens + base_row + row, mask=rmask, other=-1)
    at = 0
    n = 0
    for i in range(ROWS):
        if at < ROWS:
            token = tl.load(winners + base_row + at)
            tl.store(accepted + base_row + i, at)
            tl.store(emitted + req * emitted_stride + i, token)
            at = tl.min(
                tl.where(rmask & (parent_v == at) & (tokens_v == token), row, ROWS), 0
            )
            n += 1
        else:
            tl.store(accepted + base_row + i, i)
            tl.store(emitted + req * emitted_stride + i, -1)
    tl.store(count + req, n)


@triton.jit
def _compact_batched(
    table,
    accepted,
    count,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
):
    info = table + tl.program_id(0) * 8
    req = tl.program_id(1).to(tl.int64)
    values = tl.load(info).to(tl.pointer_type(tl.uint16))
    slots = tl.load(info + 1).to(tl.pointer_type(tl.int64))
    page_stride = tl.load(info + 2)
    row_stride = tl.load(info + 3)
    head_stride = tl.load(info + 4)
    width = tl.load(info + 5)
    columns = tl.load(info + 6)
    page_size = tl.load(info + 7)
    col = tl.program_id(2) * TILE + tl.arange(0, TILE)
    if tl.program_id(2) * TILE < columns:
        offset = col // width * head_stride + col % width
        base_row = req * ROWS
        n = tl.load(count + req)
        # Disjoint segments per request; accepted local indices increase strictly.
        for dst in range(1, n):
            src = tl.load(accepted + base_row + dst)
            if src != dst:
                if page_size > 0:
                    dst_slot = tl.load(slots + base_row + dst)
                    src_slot = tl.load(slots + base_row + src)
                    if dst_slot >= 0 and src_slot >= 0:
                        src_base = src_slot // page_size * page_stride
                        src_base += src_slot % page_size * row_stride
                        dst_base = dst_slot // page_size * page_stride
                        dst_base += dst_slot % page_size * row_stride
                        data = tl.load(values + src_base + offset, col < columns, 0)
                        tl.store(values + dst_base + offset, data, col < columns)
                else:
                    data = tl.load(
                        values + (base_row + src) * row_stride + offset,
                        col < columns,
                        0,
                    )
                    tl.store(
                        values + (base_row + dst) * row_stride + offset,
                        data,
                        col < columns,
                    )


def _select_batched_cpu(
    candidates: torch.Tensor,
    weights: torch.Tensor,
    anchors: torch.Tensor,
    chain: torch.Tensor,
    num_reqs: int,
    rows_per_req: int,
    tokens_out: torch.Tensor,
    parents_out: torch.Tensor,
    depths_out: torch.Tensor,
    ancestors_out: torch.Tensor,
) -> None:
    """Exact PyTorch CPU mirror of `_select_batched` for unit tests."""
    max_depth = rows_per_req - 1
    device = candidates.device
    local_rows = torch.arange(rows_per_req, device=device, dtype=torch.long)
    for req in range(num_reqs):
        off = req * rows_per_req
        seg_chain = chain[off : off + rows_per_req].to(torch.int64)
        seg_w = weights[req].float().nan_to_num(nan=-torch.inf, neginf=-torch.inf)
        seg_c = candidates[req]
        frontier = torch.full((rows_per_req * 16,), -torch.inf, device=device)
        frontier[:16] = seg_w[0, 0]
        toks = seg_chain.clone()
        pars = torch.full((rows_per_req,), -1, dtype=torch.int64, device=device)
        deps = torch.zeros((rows_per_req,), dtype=torch.int64, device=device)
        ancs = torch.ones((rows_per_req,), dtype=torch.int64, device=device)
        valid = int(anchors[req].item()) == int(seg_chain[0].item())
        for node in range(1, rows_per_req):
            edge = int(frontier.argmax().item())
            parent, choice = edge // 16, edge % 16
            cost = float(frontier[edge].item())
            depth = int(deps[parent].item()) + 1
            bits = int(ancs[parent].item()) | (1 << node)
            tok = int(seg_c[depth - 1, choice].item())
            valid = valid and torch.isfinite(torch.tensor(cost)).item() and tok >= 0
            toks[node] = tok
            pars[node] = parent
            deps[node] = depth
            ancs[node] = bits
            frontier[edge] = -torch.inf
            if depth < max_depth:
                frontier[node * 16 : (node + 1) * 16] = cost + seg_w[depth, choice]
            else:
                frontier[node * 16 : (node + 1) * 16] = -torch.inf
        if valid:
            tokens_out[off : off + rows_per_req].copy_(toks)
            parents_out[off : off + rows_per_req].copy_(pars)
            depths_out[off : off + rows_per_req].copy_(deps)
            ancestors_out[off : off + rows_per_req].copy_(ancs)
        else:
            tokens_out[off : off + rows_per_req].copy_(seg_chain)
            parents_out[off : off + rows_per_req].copy_(local_rows - 1)
            depths_out[off : off + rows_per_req].copy_(local_rows)
            ancestors_out[off : off + rows_per_req].copy_((1 << (local_rows + 1)) - 1)


class BatchedTreeBuffers:
    """Device-side buffers for uniform segmented batched trees (`1 <= B <= 4`,
    `R in {8, 12, 16}`, `B * R <= 64`)."""

    def __init__(
        self,
        device: torch.device,
        *,
        max_reqs: int = _BATCHED_MAX_REQS,
        max_total_rows: int = _BATCHED_MAX_TOTAL_ROWS,
    ):
        self.device = device
        self.max_reqs = max_reqs
        self.max_total_rows = max_total_rows
        self._tokens = torch.empty(max_total_rows, dtype=torch.int64, device=device)
        self._parents = torch.empty(max_total_rows, dtype=torch.int64, device=device)
        self._depths = torch.empty(max_total_rows, dtype=torch.int64, device=device)
        self._ancestors = torch.empty(max_total_rows, dtype=torch.int64, device=device)
        self.accepted = torch.empty(max_total_rows, dtype=torch.int32, device=device)
        self._emitted = torch.empty(
            (max_reqs, _TREE_ROWS), dtype=torch.int64, device=device
        )
        self._count = torch.empty(max_reqs, dtype=torch.int32, device=device)
        self.saved_positions = torch.empty(
            max_total_rows, dtype=torch.int64, device=device
        )
        self.saved_ids = torch.empty(max_total_rows, dtype=torch.int32, device=device)
        self._compactors: dict[tuple[int, ...], PackedTreeRows] = {}
        self.tree: DeviceDraftTree | None = None

    def select(
        self,
        ids: torch.Tensor,
        scores: torch.Tensor,
        anchors: torch.Tensor,
        chain: torch.Tensor,
        *,
        num_reqs: int,
        rows_per_req: int,
        temperatures: torch.Tensor | None = None,
        trust_table: TrustTable | None = None,
        seeds: torch.Tensor | None = None,
        idx_mapping: torch.Tensor | None = None,
        base_pos: torch.Tensor | None = None,
        use_fp64: bool = False,
        rng_scale: float = 0.0,
        rng_max_depth: int = DEFAULT_RNG_MAX_DEPTH,
        rng_mode: str = DEFAULT_RNG_MODE,
        ze_beta: float = 0.0,
    ) -> DeviceDraftTree:
        if rows_per_req not in _BATCHED_SUPPORTED_ROWS:
            raise ValueError(
                f"Unsupported batched rows_per_req={rows_per_req}; "
                f"expected one of {_BATCHED_SUPPORTED_ROWS}"
            )
        total_rows = num_reqs * rows_per_req
        if num_reqs < 1 or num_reqs > self.max_reqs or total_rows > self.max_total_rows:
            raise ValueError(
                f"Batched tree shape (B={num_reqs}, R={rows_per_req}) exceeds "
                f"limits (max_reqs={self.max_reqs}, max_rows={self.max_total_rows})"
            )
        num_steps = rows_per_req - 1
        ids_s = ids[:num_reqs, :num_steps]
        scores_s = scores[:num_reqs, :num_steps]
        anchors_s = anchors[:num_reqs]
        chain_s = chain[:total_rows]

        rng_param = ze_beta if rng_mode == "ze" else rng_scale
        if temperatures is None:
            weights = scores_s.float().log_softmax(-1)
            temps_t = None
            use_rng = False
        else:
            temps_t = temperatures.to(
                device=scores_s.device, dtype=torch.float32
            ).reshape(num_reqs)
            use_rng = (
                rng_param > 0.0
                and rng_max_depth > 0
                and seeds is not None
                and idx_mapping is not None
                and base_pos is not None
            )
            eff_trust = None if (use_rng and rng_mode == "ze") else trust_table
            weights = calibrate_tree_log_probs_batched(scores_s, temps_t, eff_trust)

        if use_rng and temps_t is not None:
            weights = apply_rng_gumbel_weights_batched(
                weights,
                ids_s,
                seeds,
                idx_mapping,
                base_pos,
                temps_t,
                rng_scale=rng_scale,
                rng_max_depth=rng_max_depth,
                rng_mode=rng_mode,
                ze_beta=ze_beta,
                use_fp64=use_fp64,
            )

        if weights.is_cuda and HAS_TRITON:
            if weights.stride(-1) != 1:
                weights = weights.contiguous()
            if ids_s.stride(-1) != 1:
                ids_s = ids_s.contiguous()
            _select_batched[(num_reqs,)](
                ids_s,
                ids_s.stride(0),
                ids_s.stride(1),
                weights,
                weights.stride(0),
                weights.stride(1),
                weights.stride(2),
                anchors_s,
                chain_s,
                self._tokens,
                self._parents,
                self._depths,
                self._ancestors,
                ROWS=rows_per_req,
                MAX_DEPTH=num_steps,
                num_warps=4,
            )
        else:
            _select_batched_cpu(
                ids_s,
                weights,
                anchors_s,
                chain_s,
                num_reqs,
                rows_per_req,
                self._tokens,
                self._parents,
                self._depths,
                self._ancestors,
            )

        self.tree = DeviceDraftTree(
            tokens=self._tokens[:total_rows],
            parents=self._parents[:total_rows],
            depths=self._depths[:total_rows],
            ancestors=self._ancestors[:total_rows],
            num_reqs=num_reqs,
            rows_per_req=rows_per_req,
        )
        return self.tree

    def stage(
        self,
        positions: torch.Tensor,
        ids: torch.Tensor,
        paths: torch.Tensor,
        *,
        restore: bool = False,
        stage_ids: bool = True,
    ) -> None:
        assert self.tree is not None
        b = self.tree.num_reqs
        r = self.tree.rows_per_req
        total = b * r
        if positions.is_cuda and HAS_TRITON:
            _stage_or_restore_batched[(b,)](
                self._tokens,
                self._depths,
                self._ancestors,
                positions,
                ids,
                paths,
                self.saved_positions,
                self.saved_ids,
                ROWS=r,
                RESTORE=restore,
                STAGE_IDS=stage_ids,
                num_warps=4,
            )
            return
        if restore:
            positions[:total].copy_(self.saved_positions[:total])
            if stage_ids:
                ids[:total].copy_(self.saved_ids[:total])
            local = torch.arange(r, device=paths.device, dtype=torch.int32)
            seg = torch.full((r, 17), r, device=paths.device, dtype=torch.int32)
            seg[:, 0] = local
            seg[:, 1 : 1 + r] = local.expand(r, r)
            paths[:total].copy_(seg.repeat(b, 1))
        else:
            self.saved_positions[:total].copy_(positions[:total])
            base = positions[:total:r].clone()
            positions[:total].copy_(self.tree.positions(base, positions.device))
            if stage_ids:
                self.saved_ids[:total].copy_(ids[:total])
                ids[:total].copy_(self.tree.tokens.to(ids.dtype))
            paths[:total].copy_(self.tree.rowwise_paths())

    def accept(
        self,
        logits: torch.Tensor | None = None,
        *,
        winners: torch.Tensor | None = None,
        num_reqs: int | None = None,
        rows_per_req: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.tree is not None
        b = self.tree.num_reqs if num_reqs is None else num_reqs
        r = self.tree.rows_per_req if rows_per_req is None else rows_per_req
        total = b * r
        if winners is None:
            assert logits is not None
            winners = logits[:total].argmax(dim=-1)
        out_emitted = self._emitted[:b, :r]
        out_count = self._count[:b]
        if winners.is_cuda and HAS_TRITON:
            _accept_batched[(b,)](
                self._parents,
                self._tokens,
                winners,
                self.accepted,
                self._emitted,
                self._emitted.stride(0),
                self._count,
                ROWS=r,
                num_warps=1,
            )
            return out_emitted, out_count
        rows, tokens, count = follow_batched_device_path(self.tree, winners[:total])
        self.accepted[:total].copy_(rows)
        out_emitted.copy_(tokens)
        out_count.copy_(count)
        return out_emitted, out_count

    def compact(
        self,
        caches,
        hidden_states: torch.Tensor,
        auxiliary,
        *,
        num_reqs: int | None = None,
        rows_per_req: int | None = None,
    ) -> bool:
        assert self.tree is not None
        b = self.tree.num_reqs if num_reqs is None else num_reqs
        r = self.tree.rows_per_req if rows_per_req is None else rows_per_req
        if not (hidden_states.is_cuda and HAS_TRITON):
            return False
        hidden = (hidden_states, *(auxiliary or ()))
        if any(
            t.ndim != 2 or t.stride(-1) != 1 or t.element_size() != 2 for t in hidden
        ) or any(
            p.ndim != 4 or p.stride(-1) != 1 or p.element_size() != 2 for p, _ in caches
        ):
            return False
        key = (
            b,
            r,
            hidden_states.data_ptr(),
            *(a.data_ptr() for a in (auxiliary or ())),
            *(s.data_ptr() for _, s in caches[:1]),
        )
        compactor = self._compactors.get(key)
        if compactor is None:
            if len(self._compactors) >= 16:
                self._compactors.clear()
            compactor = PackedTreeRows(caches, hidden)
            self._compactors[key] = compactor
        compactor.compact_batched(self.accepted, self._count, b, r)
        return True

    def warmup(self) -> None:
        """Precompile all batched tree Triton kernels before JIT monitoring."""
        if not (self.device.type == "cuda" and HAS_TRITON):
            return
        max_b = min(self.max_reqs, 4)
        positions = torch.arange(
            self.max_total_rows, device=self.device, dtype=torch.int64
        )
        chain = positions.int()
        paths = torch.empty(
            (self.max_total_rows, 17), device=self.device, dtype=torch.int32
        )
        anchors = torch.zeros(max_b, device=self.device, dtype=torch.int64)
        hidden = torch.zeros(
            (self.max_total_rows, 128), dtype=torch.bfloat16, device=self.device
        )
        compactor = PackedTreeRows((), (hidden,))
        for r in _BATCHED_SUPPORTED_ROWS:
            b = min(max_b, self.max_total_rows // r)
            steps = r - 1
            scores = torch.zeros((b, steps, 16, 16), device=self.device)
            for dtype in (torch.int32, torch.int64):
                ids = torch.zeros((b, steps, 16), dtype=dtype, device=self.device)
                self.select(ids, scores, anchors, chain, num_reqs=b, rows_per_req=r)
            for write_ids in (False, True):
                self.stage(positions, chain, paths, stage_ids=write_ids)
                self.stage(positions, chain, paths, restore=True, stage_ids=write_ids)
            self.accept(
                torch.zeros((b * r, 16), device=self.device),
                num_reqs=b,
                rows_per_req=r,
            )
            compactor.compact_batched(self.accepted, self._count, b, r)
