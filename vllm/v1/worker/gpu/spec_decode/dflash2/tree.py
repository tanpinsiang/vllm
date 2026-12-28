# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Confidence calibration (`DEFAULT_TRUST_TABLE`, odds power scaling) and
# target-draw tree walking (`follow_path` / `follow_device_path`) are adapted
# from citri (`lib/citri/engine/museglimmer15/rx7900xtx/dflash2.rb`), which is
# distributed under the MIT License:
#
#   MIT License
#   Copyright (c) 2026 Kazuho Oku
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
"""Best-first Glimmer lattice selection and exact greedy/sampled tree walk."""

import heapq
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

TrustTable = tuple[tuple[float, float], ...]

# Calibrated drafter odds scaling `(scale, power)` at depth 0 and depth >= 1:
#   odds' = scale * (p / (1 - p)) ** power,  trusted(p) = odds' / (1 + odds').
# Fitted in citri over 8,500 Muse Glimmer 1.5 rounds at temperatures 0 and 1.
DEFAULT_TRUST_TABLE: TrustTable = ((0.475, 0.695), (0.343, 0.642))

_TRUST_TENSOR_CACHE: dict[
    tuple[torch.device, int, TrustTable], tuple[torch.Tensor, torch.Tensor]
] = {}


def interpolate_trust_table(
    alpha: float, base: TrustTable = DEFAULT_TRUST_TABLE
) -> TrustTable | None:
    """Interpolate log-odds calibration between uncalibrated (alpha=0) and
    `base` (alpha=1):

        log p_trust(p, d) = logsigmoid(
            alpha * ln(s_d) + (1 + alpha * (gamma_d - 1)) * logit(p)
        )
    """
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(
            f"VLLM_GLIMMER_SAMPLED_TREE_TRUST_SCALE must be finite and >= 0, "
            f"got {alpha}"
        )
    if alpha == 0.0:
        return None
    if alpha == 1.0:
        return base
    pairs = tuple(
        (scale**alpha, 1.0 + alpha * (power - 1.0)) for scale, power in base
    )
    for scale, power in pairs:
        if not (
            math.isfinite(scale)
            and scale > 0.0
            and math.isfinite(power)
            and power > 0.0
        ):
            raise ValueError(
                f"Interpolated trust scale {alpha} produces non-positive "
                f"(scale, power)=({scale}, {power})"
            )
    return pairs


def parse_trust_table(spec: str | None) -> TrustTable | None:
    """Parse `VLLM_GLIMMER_SAMPLED_TREE_TRUST_SCALE` into a `(scale, power)` table.

    Accepted forms:
      - `""`, `"default"`, `"citri"`, `"1"`, `"1.0"` -> `DEFAULT_TRUST_TABLE` (alpha=1)
      - `"off"`, `"none"`, `"identity"`, `"0"`, `"0.0"` -> `None` (uncalibrated)
      - single float `"alpha"` (e.g. `"0.5"`, `"0.75"`) -> log-odds interpolation
        between uncalibrated (`alpha=0`) and `DEFAULT_TRUST_TABLE` (`alpha=1`)
      - `"s,p"` -> uniform `((s, p),)`
      - `"s0,p0,s1,p1,..."` or `"s0,p0;s1,p1;..."` -> per-depth `(scale, power)`
      - JSON `[[s0, p0], [s1, p1], ...]` -> per-depth `(scale, power)`
    """
    if spec is None:
        return DEFAULT_TRUST_TABLE
    raw = spec.strip()
    if not raw or raw.lower() in ("default", "citri"):
        return DEFAULT_TRUST_TABLE
    if raw.lower() in ("off", "none", "identity"):
        return None

    pairs: list[tuple[float, float]] = []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON for VLLM_GLIMMER_SAMPLED_TREE_TRUST_SCALE: {spec!r}"
            ) from exc
        if not isinstance(parsed, list) or not parsed:
            raise ValueError(
                f"Expected non-empty list in VLLM_GLIMMER_SAMPLED_TREE_TRUST_SCALE: "
                f"{spec!r}"
            )
        if all(isinstance(v, (int, float)) for v in parsed):
            if len(parsed) == 1:
                return interpolate_trust_table(float(parsed[0]))
            if len(parsed) % 2 == 0:
                pairs = [
                    (float(parsed[i]), float(parsed[i + 1]))
                    for i in range(0, len(parsed), 2)
                ]
            else:
                raise ValueError(
                    "Flat trust table must have 1 or an even number of entries: "
                    f"{spec!r}"
                )
        else:
            for item in parsed:
                if not isinstance(item, list) or len(item) != 2:
                    raise ValueError(
                        "Each trust table entry must be [scale, power]: "
                        f"{spec!r}"
                    )
                pairs.append((float(item[0]), float(item[1])))
    elif ";" in raw:
        for chunk in raw.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            vals = [float(x.strip()) for x in chunk.split(",") if x.strip()]
            if len(vals) == 1:
                pairs.append((vals[0], 1.0))
            elif len(vals) == 2:
                pairs.append((vals[0], vals[1]))
            else:
                raise ValueError(
                    "Each semicolon-delimited trust entry must be 'scale' or "
                    f"'scale,power': {spec!r}"
                )
    else:
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
        if len(vals) == 1:
            return interpolate_trust_table(vals[0])
        if len(vals) >= 2 and len(vals) % 2 == 0:
            pairs = [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
        else:
            raise ValueError(
                "Comma-delimited trust spec must have 1 or an even number of "
                f"floats: {spec!r}"
            )

    if not pairs:
        raise ValueError(f"Empty trust table: {spec!r}")
    for scale, power in pairs:
        if not (
            math.isfinite(scale)
            and scale > 0.0
            and math.isfinite(power)
            and power > 0.0
        ):
            raise ValueError(
                f"Trust scale and power must be finite and positive, got "
                f"({scale}, {power}) from {spec!r}"
            )
    if all(scale == 1.0 and power == 1.0 for scale, power in pairs):
        return None
    return tuple(pairs)


def trusted_log_probability(
    log_prob: float,
    depth: int,
    trust_table: TrustTable | None = DEFAULT_TRUST_TABLE,
) -> float:
    """Apply `citri`-style odds power calibration to a log-probability."""
    if not math.isfinite(log_prob):
        return -math.inf
    if trust_table is None:
        return log_prob
    if log_prob >= -1e-7:
        return 0.0
    scale, power = trust_table[min(depth, len(trust_table) - 1)]
    one_minus_p = -math.expm1(log_prob)
    if one_minus_p <= 0.0:
        return 0.0
    log_odds = log_prob - math.log(one_minus_p)
    z = math.log(scale) + power * log_odds
    if z >= 0.0:
        return -math.log1p(math.exp(-z))
    return z - math.log1p(math.exp(z))


def trusted_probability(
    prob: float,
    depth: int,
    trust_table: TrustTable | None = DEFAULT_TRUST_TABLE,
) -> float:
    """Apply `citri`-style odds power calibration to a probability in [0, 1]."""
    if prob <= 0.0:
        return 0.0
    if prob >= 1.0:
        return 1.0
    return math.exp(trusted_log_probability(math.log(prob), depth, trust_table))


def _trust_tensors(
    device: torch.device, num_depths: int, trust_table: TrustTable
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, num_depths, trust_table)
    cached = _TRUST_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    log_scales = [
        math.log(trust_table[min(d, len(trust_table) - 1)][0])
        for d in range(num_depths)
    ]
    powers = [
        trust_table[min(d, len(trust_table) - 1)][1] for d in range(num_depths)
    ]
    log_scale_t = torch.tensor(
        log_scales, dtype=torch.float32, device=device
    ).view(num_depths, 1, 1)
    power_t = torch.tensor(powers, dtype=torch.float32, device=device).view(
        num_depths, 1, 1
    )
    res = (log_scale_t, power_t)
    if len(_TRUST_TENSOR_CACHE) >= 32:
        _TRUST_TENSOR_CACHE.clear()
    _TRUST_TENSOR_CACHE[key] = res
    return res


def calibrate_tree_log_probs(
    scores: torch.Tensor,
    temperature: float = 1.0,
    trust_table: TrustTable | None = None,
) -> torch.Tensor:
    """Convert raw drafter lattice scores `[D, K, K]` into calibrated log-probs.

    Divides `scores` by `temperature` BEFORE applying `trust_table` (critical
    at `T != 1.0`, e.g. BetterBench `T = 0.7`), and forces `trust_table = None`
    for greedy (`temperature <= 0.0`) so greedy trees never over-branch.
    """
    is_sampled = temperature > 0.0
    eff_temp = max(float(temperature), 1e-4) if is_sampled else 1.0
    eff_trust = trust_table if is_sampled else None
    scaled = scores.float() if eff_temp == 1.0 else scores.float() / eff_temp
    log_p = scaled.log_softmax(dim=-1).nan_to_num(nan=-torch.inf, neginf=-torch.inf)
    if eff_trust is None:
        return log_p

    log_scale, power = _trust_tensors(log_p.device, log_p.shape[0], eff_trust)
    finite = torch.isfinite(log_p)
    near_one = finite & (log_p >= -1e-7)
    interior = finite & ~near_one
    safe_lp = torch.where(interior, log_p, torch.full_like(log_p, -1.0))
    one_minus_p = (-torch.expm1(safe_lp)).clamp_min(1e-30)
    log_odds = safe_lp - torch.log(one_minus_p)
    z = log_scale + power * log_odds
    log_trusted = F.logsigmoid(z)
    return torch.where(
        near_one,
        torch.zeros_like(log_trusted),
        torch.where(interior, log_trusted, torch.full_like(log_trusted, -torch.inf)),
    )


def calibrate_tree_log_probs_batched(
    scores: torch.Tensor,
    temperatures: torch.Tensor,
    trust_table: TrustTable | None = None,
) -> torch.Tensor:
    """Convert batched drafter lattice scores `[B, D, K, K]` into calibrated
    log-probs with per-request temperatures `[B]`.

    Requests with `temperature <= 0.0` (greedy) always use temperature 1.0 and
    skip `trust_table` calibration so mixed greedy/sampled batches never
    over-branch greedy requests.
    """
    b_size, num_depths = scores.shape[0], scores.shape[1]
    temps = temperatures.to(device=scores.device, dtype=torch.float32).reshape(b_size)
    is_sampled = temps > 0.0
    eff_temp = torch.where(
        is_sampled, temps.clamp_min(1e-4), torch.ones_like(temps)
    ).view(b_size, 1, 1, 1)
    scaled = scores.float() / eff_temp
    log_p = scaled.log_softmax(dim=-1).nan_to_num(nan=-torch.inf, neginf=-torch.inf)
    if trust_table is None or not bool(is_sampled.any().item()):
        return log_p

    log_scale, power = _trust_tensors(log_p.device, num_depths, trust_table)
    log_scale = log_scale.unsqueeze(0)
    power = power.unsqueeze(0)
    finite = torch.isfinite(log_p)
    near_one = finite & (log_p >= -1e-7)
    interior = finite & ~near_one
    safe_lp = torch.where(interior, log_p, torch.full_like(log_p, -1.0))
    one_minus_p = (-torch.expm1(safe_lp)).clamp_min(1e-30)
    log_odds = safe_lp - torch.log(one_minus_p)
    z = log_scale + power * log_odds
    log_trusted = F.logsigmoid(z)
    trusted = torch.where(
        near_one,
        torch.zeros_like(log_trusted),
        torch.where(interior, log_trusted, torch.full_like(log_trusted, -torch.inf)),
    )
    return torch.where(is_sampled.view(b_size, 1, 1, 1), trusted, log_p)


@dataclass(frozen=True, slots=True)
class DraftTree:
    # Row zero is the anchor. Every parent precedes its children.
    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    depths: tuple[int, ...]
    ancestors: tuple[int, ...]

    def positions(self, anchor_position: int, device: torch.device) -> torch.Tensor:
        return (
            torch.tensor(self.depths, dtype=torch.long, device=device) + anchor_position
        )


def build_tree(
    candidates: Sequence[Sequence[int]],
    scores: Sequence[Sequence[Sequence[float]]],
    anchor_token: int,
    budget: int = 15,
    *,
    temperature: float = 1.0,
    trust_table: TrustTable | None = None,
) -> DraftTree:
    """Select the highest-probability prefix-closed set using normalized edges.

    The lattice gives one score row for each previous candidate. When scores
    tie the lower candidate index has priority, matching the selector walk.
    Rows are numbered in best-first order; the heap tie-break is deterministic.
    When `trust_table` is supplied, candidate probabilities are scaled by the
    calibrated odds table before ranking nodes.
    """
    if not 1 <= budget <= 15 or len(candidates) != len(scores):
        raise ValueError("expected a matching lattice and a 1–15 draft row budget")
    is_sampled = temperature > 0.0
    eff_temp = max(float(temperature), 1e-4) if is_sampled else 1.0
    eff_trust = trust_table if is_sampled else None
    tokens = [anchor_token]
    parents = [-1]
    depths = [0]
    ancestors = [1]
    queued: list[tuple[float, int, int, int]] = []

    def push(parent: int, previous: int, neg_log_prefix: float) -> None:
        depth = depths[parent]
        if depth >= len(candidates):
            return
        logits = scores[depth][previous]
        scaled = [v / eff_temp for v in logits]
        peak = max(scaled, default=-math.inf)
        if not math.isfinite(peak):
            return
        log_mass = math.log(sum(math.exp(v - peak) for v in scaled))
        seen = set()
        # Repeated token IDs must not create indistinguishable sibling paths.
        for c in sorted(range(len(scaled)), key=lambda i: (-scaled[i], i)):
            token = candidates[depth][c]
            if token < 0 or token in seen or not math.isfinite(scaled[c]):
                continue
            seen.add(token)
            edge_log_p = (scaled[c] - peak) - log_mass
            edge_log_p = trusted_log_probability(edge_log_p, depth, eff_trust)
            cost = neg_log_prefix - edge_log_p
            heapq.heappush(queued, (cost, parent, c, token))

    push(0, 0, 0.0)
    while queued and len(tokens) <= budget:
        cost, parent, c, token = heapq.heappop(queued)
        node = len(tokens)
        tokens.append(token)
        parents.append(parent)
        depths.append(depths[parent] + 1)
        ancestors.append(ancestors[parent] | (1 << node))
        push(node, c, cost)
    return DraftTree(tuple(tokens), tuple(parents), tuple(depths), tuple(ancestors))


def follow_path(
    tree: DraftTree, target_tokens: Sequence[int]
) -> tuple[list[int], list[int]]:
    """Walk the tree by each row's target token (argmax or exact target sample).

    Returns committed physical rows and emitted tokens, including the bonus.
    Because each row's target token is drawn directly from the exact target
    distribution conditioned on that row's ancestor prefix, following the
    target's draws through the tree introduces zero distribution bias.
    """
    if len(target_tokens) != len(tree.tokens):
        raise ValueError("each speculative row needs its own target token")
    children = {
        (p, t): node
        for node, (p, t) in enumerate(zip(tree.parents, tree.tokens))
        if node != 0
    }
    path = [0]
    emitted = []
    while True:
        token = int(target_tokens[path[-1]])
        emitted.append(token)
        child = children.get((path[-1], token))
        if child is None:
            return path, emitted
        path.append(child)


def greedy_path(
    tree: DraftTree, target_argmax: Sequence[int]
) -> tuple[list[int], list[int]]:
    """Return committed physical rows and emitted tokens, including the bonus."""
    return follow_path(tree, target_argmax)


def tree_allowed(
    batch_size: int,
    temperature: float,
    flag: bool,
    sampled: bool = False,
) -> bool:
    if not flag or batch_size != 1:
        return False
    return temperature == 0.0 or (sampled and temperature > 0.0)


@dataclass(frozen=True, slots=True)
class DeviceDraftTree:
    tokens: torch.Tensor
    parents: torch.Tensor
    depths: torch.Tensor
    ancestors: torch.Tensor
    num_reqs: int = 1
    rows_per_req: int = 16
    row_offsets: torch.Tensor | None = None
    row_counts: torch.Tensor | None = None
    row_seg_starts: torch.Tensor | None = None
    row_seg_lens: torch.Tensor | None = None

    @property
    def is_dynamic(self) -> bool:
        return self.row_offsets is not None and self.row_counts is not None

    def positions(
        self, anchor_position: int | torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        if self.is_dynamic:
            assert self.row_counts is not None
            base = torch.as_tensor(
                anchor_position, dtype=self.depths.dtype, device=self.depths.device
            ).reshape(self.num_reqs)
            return self.depths + torch.repeat_interleave(
                base,
                self.row_counts.to(torch.long),
                output_size=int(self.depths.numel()),
            )
        if self.num_reqs == 1:
            return self.depths + anchor_position
        base = torch.as_tensor(
            anchor_position, dtype=self.depths.dtype, device=self.depths.device
        ).reshape(self.num_reqs)
        return self.depths + base.repeat_interleave(self.rows_per_req)

    def rowwise_paths(self) -> torch.Tensor:
        """Encode each node's logical depth and ancestry in causal key order.

        For batched segmented trees (`num_reqs` segments of `rows_per_req`
        rows) or dynamic variable-length trees (`row_offsets`/`row_counts`),
        returns `[total_rows, 17]` int32 where each row's ancestor entries are
        local `0..r_b-1` indices within its own request segment.
        """
        device = self.tokens.device
        if self.is_dynamic:
            assert self.row_offsets is not None and self.row_counts is not None
            total = self.tokens.numel()
            paths = torch.full((total, 17), 16, dtype=torch.int32, device=device)
            offs = self.row_offsets.tolist()
            for req in range(self.num_reqs):
                r0, r1 = int(offs[req]), int(offs[req + 1])
                r_b = r1 - r0
                if r_b <= 0:
                    continue
                local_rows = torch.arange(r_b, device=device)
                anc = self.ancestors[r0:r1]
                deps = self.depths[r0:r1]
                visible = (anc[:, None] & (1 << local_rows)) != 0
                ordered = torch.where(visible, local_rows, r_b).sort(dim=1).values
                paths[r0:r1, 0] = deps.to(torch.int32)
                paths[r0:r1, 1 : 1 + r_b] = ordered.to(torch.int32)
                if r_b < 16:
                    paths[r0:r1, 1 + r_b :] = r_b
            return paths

        if self.num_reqs == 1 and self.rows_per_req == 16 and self.tokens.numel() == 16:
            rows = torch.arange(16, device=device)
            visible = (self.ancestors[:, None] & (1 << rows)) != 0
            ordered = torch.where(visible, rows, 16).sort(dim=1).values
            return torch.cat((self.depths[:, None], ordered), dim=1).int()

        r = self.rows_per_req
        total = self.num_reqs * r
        local_rows = torch.arange(r, device=device)
        anc = self.ancestors[:total]
        depths = self.depths[:total]
        visible = (anc[:, None] & (1 << local_rows)) != 0
        ordered = torch.where(visible, local_rows, r).sort(dim=1).values
        paths = torch.full((total, 17), r, dtype=torch.int32, device=device)
        paths[:, 0] = depths.to(torch.int32)
        paths[:, 1 : 1 + r] = ordered.to(torch.int32)
        return paths


def build_device_tree(
    candidates: torch.Tensor,
    scores: torch.Tensor,
    anchor: torch.Tensor,
    chain_tokens: torch.Tensor,
    *,
    temperature: float = 1.0,
    trust_table: TrustTable | None = None,
    seeds: torch.Tensor | None = None,
    idx_mapping: torch.Tensor | None = None,
    base_pos: torch.Tensor | None = None,
    use_fp64: bool = False,
    rng_scale: float = 0.0,
    rng_max_depth: int = 15,
    rng_mode: str = "f5",
    ze_beta: float = 0.0,
) -> DeviceDraftTree:
    """The fixed 16-row lattice policy, with no host copies of model tensors."""
    is_sampled = temperature > 0.0
    rng_param = ze_beta if rng_mode == "ze" else rng_scale
    use_rng = (
        is_sampled
        and rng_param > 0.0
        and rng_max_depth > 0
        and seeds is not None
        and idx_mapping is not None
        and base_pos is not None
    )
    eff_trust = (
        None if (not is_sampled or (use_rng and rng_mode == "ze")) else trust_table
    )
    calibrated = eff_trust is not None or (is_sampled and temperature != 1.0) or use_rng
    if candidates.is_cuda and torch.version.hip is not None:
        from vllm.platforms.rocm import _ON_GFX950

        if _ON_GFX950:
            if not calibrated:
                from .tree_gfx950 import build

                return DeviceDraftTree(*build(candidates, scores, anchor, chain_tokens))
            from .tree_gfx950 import build_weighted

            weights = calibrate_tree_log_probs(scores, temperature, eff_trust)
            if use_rng:
                from .tree_kernels import apply_rng_gumbel_weights

                weights = apply_rng_gumbel_weights(
                    weights,
                    candidates,
                    seeds,
                    idx_mapping,
                    base_pos,
                    rng_scale=rng_scale,
                    rng_max_depth=rng_max_depth,
                    rng_mode=rng_mode,
                    ze_beta=ze_beta,
                    use_fp64=use_fp64,
                )
            return DeviceDraftTree(
                *build_weighted(candidates, weights, anchor, chain_tokens)
            )
    device = candidates.device
    rows = torch.arange(16, device=device, dtype=torch.long)
    frontier_rows = rows.repeat_interleave(16)
    frontier_cols = rows.repeat(16)
    weights = (
        calibrate_tree_log_probs(scores, temperature, eff_trust)
        if calibrated
        else scores.float()
        .log_softmax(-1)
        .nan_to_num(nan=-torch.inf, neginf=-torch.inf)
    )
    if use_rng:
        from .tree_kernels import apply_rng_gumbel_weights

        weights = apply_rng_gumbel_weights(
            weights,
            candidates,
            seeds,
            idx_mapping,
            base_pos,
            rng_scale=rng_scale,
            rng_max_depth=rng_max_depth,
            rng_mode=rng_mode,
            ze_beta=ze_beta,
            use_fp64=use_fp64,
        )
    frontier = torch.full((256,), -torch.inf, device=device)
    frontier[:16] = weights[0, 0]
    tokens = chain_tokens.long().clone()
    parents = torch.full_like(rows, -1)
    depths = torch.zeros_like(rows)
    ancestors = torch.ones_like(rows)
    valid = anchor == chain_tokens[0]
    for node in range(1, 16):
        index = frontier.argmax().reshape(1)
        parent, choice = index // 16, index % 16
        cost = frontier.gather(0, index)
        depth = depths.gather(0, parent) + 1
        bits = ancestors.gather(0, parent) | (1 << node)
        token = candidates.reshape(-1).gather(0, (depth - 1) * 16 + choice).long()
        tokens[node : node + 1] = token
        parents[node : node + 1] = parent
        depths[node : node + 1] = depth
        ancestors[node : node + 1] = bits
        valid = valid & torch.isfinite(cost) & (token >= 0)
        next_scores = (
            weights.reshape(240, 16)
            .index_select(0, (depth * 16 + choice).clamp_max(239))
            .reshape(16)
        )
        next_scores = torch.where(depth < 15, next_scores + cost, -torch.inf)
        frontier.scatter_(0, index, -torch.inf)
        frontier = torch.where(
            frontier_rows == node, next_scores[frontier_cols], frontier
        )
    return DeviceDraftTree(
        torch.where(valid, tokens, chain_tokens),
        torch.where(valid, parents, rows - 1),
        torch.where(valid, depths, rows),
        torch.where(valid, ancestors, (1 << (rows + 1)) - 1),
    )


def follow_device_path(
    tree: DeviceDraftTree, target_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a fixed-width gather, output IDs and the device-side commit count."""
    if (
        target_tokens.is_cuda
        and target_tokens.numel() == 16
        and torch.version.hip is not None
    ):
        from vllm.platforms.rocm import _ON_GFX950

        if _ON_GFX950:
            from .tree_gfx950 import commit

            return commit(tree, target_tokens)
    rows = torch.arange(target_tokens.numel(), device=target_tokens.device)
    at = rows[:1] * 0
    live = torch.ones_like(at, dtype=torch.bool)
    count = torch.zeros_like(at, dtype=torch.int32)
    indices = rows.clone()
    tokens = torch.full_like(target_tokens, -1)
    for i in range(target_tokens.numel()):
        token = target_tokens.gather(0, at)
        indices[i : i + 1] = torch.where(live, at, rows[i : i + 1])
        tokens[i : i + 1] = torch.where(live, token, -1)
        count += live
        matches = (tree.parents == at) & (tree.tokens == token) & live
        at = matches.to(torch.int32).argmax().reshape(1)
        live = matches.any().reshape(1)
    return indices, tokens, count


def follow_batched_device_path(
    tree: DeviceDraftTree, target_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Walk `B` segmented trees of `R` rows each independently on device/CPU.

    Returns:
      - `indices`: `[B * R]` int32 local physical row indices `0..R-1` per req
      - `tokens`: `[B, R]` int64 emitted tokens (`-1` past committed prefix)
      - `count`: `[B]` int32 number of committed tokens per request

    """
    b = tree.num_reqs
    r = tree.rows_per_req
    device = target_tokens.device
    indices = torch.empty(b * r, dtype=torch.int32, device=device)
    tokens = torch.full((b, r), -1, dtype=torch.int64, device=device)
    count = torch.zeros(b, dtype=torch.int32, device=device)
    local_rows = torch.arange(r, device=device, dtype=torch.int32)
    for req in range(b):
        off = req * r
        seg_parents = tree.parents[off : off + r]
        seg_tokens = tree.tokens[off : off + r]
        seg_winners = target_tokens[off : off + r]
        at = 0
        n = 0
        for i in range(r):
            if at < r:
                tok = int(seg_winners[at].item())
                indices[off + i] = at
                tokens[req, i] = tok
                matches = (seg_parents == at) & (seg_tokens == tok)
                if bool(matches.any().item()):
                    at = int(
                        torch.where(
                            matches,
                            local_rows,
                            torch.full_like(local_rows, r),
                        )
                        .min()
                        .item()
                    )
                else:
                    at = r
                n += 1
            else:
                indices[off + i] = i
        count[req] = n
    return indices, tokens, count


def follow_dynamic_device_path(
    tree: DeviceDraftTree, target_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Walk `B` variable-length segmented trees independently on device/CPU.

    Returns:
      - `indices`: `[total_rows]` int32 local physical row indices `0..r_b-1`
      - `tokens`: `[B, max_r]` int64 emitted tokens (`-1` past committed prefix)
      - `count`: `[B]` int32 number of committed tokens per request

    """
    assert tree.is_dynamic and tree.row_offsets is not None
    b = tree.num_reqs
    total = tree.tokens.numel()
    max_r = tree.rows_per_req
    device = target_tokens.device
    indices = torch.empty(total, dtype=torch.int32, device=device)
    tokens = torch.full((b, max_r), -1, dtype=torch.int64, device=device)
    count = torch.zeros(b, dtype=torch.int32, device=device)
    offs = tree.row_offsets.tolist()
    for req in range(b):
        r0, r1 = int(offs[req]), int(offs[req + 1])
        r_b = r1 - r0
        local_rows = torch.arange(r_b, device=device, dtype=torch.int32)
        seg_parents = tree.parents[r0:r1]
        seg_tokens = tree.tokens[r0:r1]
        seg_winners = target_tokens[r0:r1]
        at = 0
        n = 0
        for i in range(r_b):
            if at < r_b:
                tok = int(seg_winners[at].item())
                indices[r0 + i] = at
                tokens[req, i] = tok
                matches = (seg_parents == at) & (seg_tokens == tok)
                if bool(matches.any().item()):
                    at = int(
                        torch.where(
                            matches,
                            local_rows,
                            torch.full_like(local_rows, r_b),
                        )
                        .min()
                        .item()
                    )
                else:
                    at = r_b
                n += 1
            else:
                indices[r0 + i] = i
        count[req] = n
    return indices, tokens, count


def greedy_device_path(
    tree: DeviceDraftTree, argmax: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a fixed-width gather, output IDs and the device-side commit count."""
    return follow_device_path(tree, argmax)
