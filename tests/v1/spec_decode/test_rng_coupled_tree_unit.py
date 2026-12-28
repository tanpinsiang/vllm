# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for RNG-coupled sampled tree selection (Glimmer DFlash2)."""

from __future__ import annotations

import inspect
import math
import random

import pytest
import torch

from vllm import envs
from vllm.v1.worker.gpu.spec_decode.dflash2.tree import (
    DEFAULT_TRUST_TABLE,
    build_device_tree,
    calibrate_tree_log_probs,
    follow_device_path,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_kernels import (
    _apply_rng_gumbel_weights_kernel,
    apply_rng_gumbel_weights,
    murmur3_gumbel_cpu,
    parse_rng_tree_config,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_sampling import (
    filter_tree_logits_pytorch,
)

M32 = 0xFFFFFFFF


def _ref_rotl32(v: int, shift: int) -> int:
    return ((v << shift) | (v >> (32 - shift))) & M32


def _ref_mix(h: int, key: int) -> int:
    key = (key * 0xCC9E2D51) & M32
    key = _ref_rotl32(key, 15)
    key = (key * 0x1B873593) & M32
    h ^= key
    h = _ref_rotl32(h, 13)
    return (h * 5 + 0xE6546B64) & M32


def _ref_fmix(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    return (h ^ (h >> 16)) & M32


def _ref_murmur3_hash32(seed: int, pos: int, key: int, domain: int = 0) -> int:
    """Independent reference matching `vllm/v1/worker/gpu/sample/gumbel.py`."""
    h = domain & M32
    h = _ref_mix(h, seed & M32)
    h = _ref_mix(h, (seed >> 32) & M32)
    h = _ref_mix(h, pos & M32)
    h = _ref_mix(h, key & M32)
    return _ref_fmix(h ^ 16)


def _ref_gumbel_fp32(seed: int, pos: int, key: int) -> float:
    r32 = _ref_murmur3_hash32(seed, pos, key, domain=0)
    hi16 = r32 >> 16
    lo16 = r32 & 0xFFFF
    u = hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10
    if u < 0.25:
        poly = 1.0 / 8.0
        for denom in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
            poly = (1.0 / denom) + u * poly
        log1m = -u * poly
    else:
        log1m = math.log(max(1.0 - u, 5.960464477539063e-08))
    return -math.log(-log1m)


def _ref_gumbel_fp64(seed: int, pos: int, key: int) -> float:
    lo = _ref_murmur3_hash32(seed, pos, key, domain=0)
    hi = _ref_murmur3_hash32(seed, pos, key, domain=0x9E3779B9)
    r53 = ((hi << 32) | lo) >> 11
    u = (r53 + 0.5) * 1.1102230246251565e-16
    if u == 1.0:
        u = u - 1.1102230246251565e-16
    return -math.log(-math.log(u))


def _target_gumbel_winner(
    logits_1d: torch.Tensor,
    seed: int,
    pos: int,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    output_counts: torch.Tensor | None = None,
    use_fp64: bool = False,
) -> int:
    filtered = filter_tree_logits_pytorch(
        logits_1d.unsqueeze(0),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        output_token_counts=output_counts,
    )[0]
    if temperature == 0.0:
        return int(filtered.argmax().item())
    vocab = filtered.numel()
    keys = torch.arange(vocab, dtype=torch.int64)
    g = murmur3_gumbel_cpu(seed, pos, keys, use_fp64=use_fp64).to(torch.float64)
    noised = torch.where(torch.isfinite(filtered), filtered + g, -torch.inf)
    return int(noised.argmax().item())


def _synthetic_target_logits(
    prefix: tuple[int, ...], vocab: int, base_seed: int
) -> torch.Tensor:
    """Deterministic Markov target logits depending on the exact prefix."""
    h = (base_seed * 1315423911) ^ (len(prefix) * 2654435761)
    for tok in prefix[-4:]:
        h = ((h * 1103515245) + 12345 + tok * 16777619) & 0x7FFFFFFF
    gen = torch.Generator()
    gen.manual_seed(h)
    # Realistic peaked logits with a handful of plausible continuations.
    logits = torch.randn(vocab, generator=gen, dtype=torch.float32) * 1.1
    hot = torch.randint(0, vocab, (4,), generator=gen)
    logits[hot[0]] += 3.2
    logits[hot[1]] += 2.6
    logits[hot[2]] += 2.1
    logits[hot[3]] += 1.6
    return logits


def _synthetic_draft_lattice(
    anchor: int,
    prefix: tuple[int, ...],
    vocab: int,
    base_seed: int,
    *,
    noise_std: float = 0.65,
    rng_py: random.Random,
    adversarial: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a `[15, 16]` candidate IDs + `[15, 16, 16]` draft score lattice."""
    K = 16
    D = 15
    ids = torch.empty((D, K), dtype=torch.int64)
    scores = torch.empty((D, K, K), dtype=torch.float32)
    cur_prefix = prefix

    # Build top-K candidates at each depth along the draft's top-1 spine.
    spine_tokens: list[int] = [anchor]
    for d in range(D):
        tgt = _synthetic_target_logits(cur_prefix, vocab, base_seed)
        if adversarial:
            noisy = torch.tensor(
                [rng_py.gauss(0.0, 2.0) for _ in range(vocab)], dtype=torch.float32
            )
        else:
            noise = torch.tensor(
                [rng_py.gauss(0.0, noise_std) for _ in range(vocab)],
                dtype=torch.float32,
            )
            noisy = tgt + noise
        top_vals, top_idx = torch.topk(noisy, K)
        ids[d] = top_idx
        for p_idx in range(K):
            if d == 0:
                scores[d, p_idx] = top_vals
            else:
                prev_tok = int(ids[d - 1, p_idx].item())
                p_tgt = _synthetic_target_logits(
                    cur_prefix[:-1] + (prev_tok,), vocab, base_seed
                )
                if adversarial:
                    p_noisy = torch.tensor(
                        [rng_py.gauss(0.0, 2.0) for _ in range(K)],
                        dtype=torch.float32,
                    )
                else:
                    p_noise = torch.tensor(
                        [rng_py.gauss(0.0, noise_std) for _ in range(K)],
                        dtype=torch.float32,
                    )
                    p_noisy = p_tgt[top_idx] + p_noise
                scores[d, p_idx] = p_noisy
        next_tok = int(top_idx[0].item())
        spine_tokens.append(next_tok)
        cur_prefix = cur_prefix + (next_tok,)

    chain = torch.tensor(spine_tokens[:16], dtype=torch.int64)
    return ids, scores, chain


def test_env_defaults_and_kernel_reuses_gumbel_helpers(monkeypatch):
    for key in (
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_SCALE",
        "VLLM_GLIMMER_SAMPLED_TREE_RNG_MAX_DEPTH",
        "VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA",
    ):
        monkeypatch.delenv(key, raising=False)
    assert envs.VLLM_GLIMMER_SAMPLED_TREE_RNG_COUPLE is False
    assert envs.VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE == ""
    assert envs.VLLM_GLIMMER_SAMPLED_TREE_RNG_SCALE == ""
    assert envs.VLLM_GLIMMER_SAMPLED_TREE_RNG_MAX_DEPTH == ""
    assert envs.VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA == ""

    mode, scale, max_depth, ze_beta = parse_rng_tree_config(
        mode_spec=envs.VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE,
        scale_spec=envs.VLLM_GLIMMER_SAMPLED_TREE_RNG_SCALE,
        max_depth_spec=envs.VLLM_GLIMMER_SAMPLED_TREE_RNG_MAX_DEPTH,
        ze_beta_spec=envs.VLLM_GLIMMER_SAMPLED_TREE_ZE_BETA,
    )
    assert mode == "f5"
    assert math.isclose(scale, 0.70)
    assert max_depth == 15
    assert math.isclose(ze_beta, 0.25)

    # Explicit overrides including ze mode and zero sweep values.
    mode_z, scale_z, depth_z, beta_z = parse_rng_tree_config(
        mode_spec="ze", scale_spec="0", max_depth_spec="4", ze_beta_spec="0.125"
    )
    assert mode_z == "ze"
    assert scale_z == 0.0
    assert depth_z == 4
    assert math.isclose(beta_z, 0.125)

    with pytest.raises(ValueError, match="VLLM_GLIMMER_SAMPLED_TREE_RNG_MODE"):
        parse_rng_tree_config(mode_spec="invalid")

    # Verify kernel imports gumbel.py helpers directly (zero hash duplication,
    # zero _DRAFT_NOISE_SALT so draft aligns with target is_drafting=False).
    kernel_fn = getattr(
        _apply_rng_gumbel_weights_kernel, "fn", _apply_rng_gumbel_weights_kernel
    )
    src = inspect.getsource(kernel_fn)
    assert "murmur3_uniform32" in src
    assert "murmur3_uniform64" in src
    assert "_log1p_neg_stable" in src
    assert "_DRAFT_NOISE_SALT" not in src
    assert "USE_ZE" in src


def test_murmur3_gumbel_exact_match_fp32_and_fp64():
    seeds = [0, 1, 42, -1, -(1 << 62) - 987654321, (1 << 62) + 123456789]
    positions = [0, 1, 15, 255, 4096, 131071]
    token_ids = torch.tensor(
        [0, 1, 2, 17, 1023, 65535, 101024, 202047], dtype=torch.int64
    )

    for seed in seeds:
        for pos in positions:
            got32 = murmur3_gumbel_cpu(seed, pos, token_ids, use_fp64=False)
            exp32 = torch.tensor(
                [_ref_gumbel_fp32(seed, pos, int(t)) for t in token_ids.tolist()],
                dtype=torch.float32,
            )
            assert torch.allclose(got32, exp32, rtol=1e-6, atol=1e-6)

            got64 = murmur3_gumbel_cpu(seed, pos, token_ids, use_fp64=True)
            exp64 = torch.tensor(
                [_ref_gumbel_fp64(seed, pos, int(t)) for t in token_ids.tolist()],
                dtype=torch.float32,
            )
            assert torch.allclose(got64, exp64, rtol=1e-6, atol=1e-6)


def test_off_zero_scale_greedy_and_max_depth_semantics():
    rng = random.Random(123)
    ids, scores, chain = _synthetic_draft_lattice(
        5, (1, 2, 5), vocab=64, base_seed=77, rng_py=rng
    )
    anchor = chain[0]
    seeds = torch.tensor([999999, -424242], dtype=torch.int64)
    idx_mapping = torch.tensor([1], dtype=torch.int64)
    base_pos = torch.tensor([128], dtype=torch.int64)

    # 1. rng_scale=0.0 or rng_max_depth=0 or seeds=None -> bit-identical to uncoupled.
    t_uncoupled = build_device_tree(
        ids, scores, anchor, chain, temperature=0.7, trust_table=DEFAULT_TRUST_TABLE
    )
    t_scale0 = build_device_tree(
        ids,
        scores,
        anchor,
        chain,
        temperature=0.7,
        trust_table=DEFAULT_TRUST_TABLE,
        seeds=seeds,
        idx_mapping=idx_mapping,
        base_pos=base_pos,
        rng_scale=0.0,
    )
    t_depth0 = build_device_tree(
        ids,
        scores,
        anchor,
        chain,
        temperature=0.7,
        trust_table=DEFAULT_TRUST_TABLE,
        seeds=seeds,
        idx_mapping=idx_mapping,
        base_pos=base_pos,
        rng_scale=0.70,
        rng_max_depth=0,
    )
    for other in (t_scale0, t_depth0):
        assert torch.equal(t_uncoupled.tokens, other.tokens)
        assert torch.equal(t_uncoupled.parents, other.parents)
        assert torch.equal(t_uncoupled.depths, other.depths)
        assert torch.equal(t_uncoupled.ancestors, other.ancestors)

    # 2. Greedy (temperature=0.0) MUST ignore rng_scale & trust_table bit-identically.
    t_greedy_plain = build_device_tree(ids, scores, anchor, chain, temperature=0.0)
    t_greedy_coupled = build_device_tree(
        ids,
        scores,
        anchor,
        chain,
        temperature=0.0,
        trust_table=DEFAULT_TRUST_TABLE,
        seeds=seeds,
        idx_mapping=idx_mapping,
        base_pos=base_pos,
        rng_scale=0.70,
        rng_max_depth=15,
    )
    assert torch.equal(t_greedy_plain.tokens, t_greedy_coupled.tokens)
    assert torch.equal(t_greedy_plain.parents, t_greedy_coupled.parents)

    # 3. Shallow-only coupling (rng_max_depth=3) modifies ONLY depths 0..2.
    w_base = calibrate_tree_log_probs(scores, 0.7, DEFAULT_TRUST_TABLE)
    w_d3 = w_base.clone()
    apply_rng_gumbel_weights(
        w_d3,
        ids,
        seeds,
        idx_mapping,
        base_pos,
        rng_scale=0.70,
        rng_max_depth=3,
        log_once=False,
    )
    assert not torch.allclose(w_d3[:3], w_base[:3])
    assert torch.equal(w_d3[3:], w_base[3:])
    # Coupled rows preserve TRUST's sub-1.0 row mass (depth shrinkage).
    assert torch.allclose(
        w_d3[:3].exp().sum(dim=-1),
        w_base[:3].exp().sum(dim=-1).clamp(max=1.0),
        atol=1e-5,
        rtol=1e-5,
    )
    # Without TRUST (`sum(exp(w)) == 1`), coupled rows remain normalized to 1.
    w_raw = calibrate_tree_log_probs(scores, 0.7, None)
    w_raw_d3 = w_raw.clone()
    apply_rng_gumbel_weights(
        w_raw_d3,
        ids,
        seeds,
        idx_mapping,
        base_pos,
        rng_scale=0.70,
        rng_max_depth=3,
        log_once=False,
    )
    assert torch.allclose(
        w_raw_d3[:3].exp().sum(dim=-1), torch.ones(3, 16), atol=1e-5, rtol=1e-5
    )

    # 4. Edge-case safety (f5, f5_safe, ze): all -inf row, NaN entry, negative token ID.
    for mode_name, extra, expect_mass in (
        ("f5", {"rng_scale": 0.70}, float(w_base[0, 0].exp().sum().item())),
        (
            "f5_safe",
            {"rng_mode": "f5_safe", "rng_scale": 0.35},
            float(w_base[0, 0].exp().sum().item()),
        ),
        ("ze", {"rng_mode": "ze", "ze_beta": 0.25}, 1.0),
    ):
        w_edge = w_base.clone()
        w_edge[0, 3, :] = -torch.inf
        w_edge[1, 0, 2] = float("nan")
        ids_edge = ids.clone()
        ids_edge[0, 15] = -1
        apply_rng_gumbel_weights(
            w_edge,
            ids_edge,
            seeds,
            idx_mapping,
            base_pos,
            log_once=False,
            **extra,
        )
        assert not torch.isnan(w_edge).any(), f"NaN in {mode_name} mode"
        assert torch.isneginf(w_edge[0, 3]).all(), f"-inf row corrupted in {mode_name}"
        assert torch.allclose(
            w_edge[0, 0].exp().sum(),
            torch.tensor(expect_mass),
            atol=1e-5,
            rtol=1e-5,
        )

    # 5. Exact Zero Entropy (`ze`) formula check:
    #    log_softmax(-beta * E_i / max(q_i, 1e-12)).
    w_ze = w_base.clone()
    apply_rng_gumbel_weights(
        w_ze,
        ids,
        seeds,
        idx_mapping,
        base_pos,
        rng_mode="ze",
        ze_beta=0.25,
        rng_max_depth=2,
        log_once=False,
    )
    assert torch.equal(w_ze[2:], w_base[2:])
    g0 = murmur3_gumbel_cpu(int(seeds[1].item()), int(base_pos[0].item()), ids[0])
    e0 = torch.exp(-g0)
    q0 = torch.clamp(torch.exp(w_base[0]), min=1.0e-12)
    expected_ze0 = torch.log_softmax(-0.25 * e0.unsqueeze(0) / q0, dim=-1)
    assert torch.allclose(w_ze[0], expected_ze0, atol=1e-5, rtol=1e-5)

    w_neg_req = w_base.clone()
    apply_rng_gumbel_weights(
        w_neg_req,
        ids,
        seeds,
        torch.tensor([-1], dtype=torch.int64),
        base_pos,
        rng_scale=0.70,
        log_once=False,
    )
    assert torch.equal(w_neg_req, w_base)


@pytest.mark.parametrize(
    (
        "temperature",
        "top_k",
        "top_p",
        "rep_pen",
        "use_fp64",
        "rng_mode",
        "rng_scale",
        "ze_beta",
        "max_depth",
        "adversarial",
    ),
    [
        # BetterBench regime (T=0.7, top_k=20, top_p=0.95) - f5
        (0.7, 20, 0.95, 1.0, False, "f5", 0.70, 0.0, 15, False),
        # BetterBench regime - Zero Entropy (ze) exact
        (0.7, 20, 0.95, 1.0, False, "ze", 0.0, 0.25, 15, False),
        # BetterBench with repetition penalty + shallow max_depth=4
        (0.7, 20, 0.95, 1.1, False, "f5", 0.70, 0.0, 4, False),
        # Strata / MI355X T=1.0 full-vocab regime - f5 & ze
        (1.0, 0, 1.0, 1.0, False, "f5", 0.70, 0.0, 15, False),
        (1.0, 0, 1.0, 1.0, False, "ze", 0.0, 0.25, 15, False),
        # FP64 Gumbel path
        (0.7, 20, 0.95, 1.0, True, "f5", 0.70, 0.0, 15, False),
        # Adversarial random drafter proves exactness for ANY tree topology
        (1.0, 0, 1.0, 1.0, False, "f5", 0.85, 0.0, 15, True),
    ],
)
def test_pathwise_bit_exact_against_ar_gumbel_max(
    temperature: float,
    top_k: int,
    top_p: float,
    rep_pen: float,
    use_fp64: bool,
    rng_mode: str,
    rng_scale: float,
    ze_beta: float,
    max_depth: int,
    adversarial: bool,
):
    """Prove 100% token-for-token bit-exactness: AR == Uncoupled == RNG-Coupled."""
    vocab = 64
    num_seeds = 16
    target_steps = 12
    prompt = (3, 11, 7)

    for s_idx in range(num_seeds):
        req_seed = (s_idx * 0x9E3779B97F4A7C15 - 123456789) % (1 << 63)
        if s_idx % 2 == 1:
            req_seed = -req_seed
        model_seed = 1000 + s_idx

        # 1. Plain autoregressive Gumbel-Max reference.
        ar_tokens: list[int] = list(prompt)
        ar_counts = torch.zeros(vocab, dtype=torch.int32)
        for _step in range(target_steps):
            pos = len(ar_tokens) - 1
            logits = _synthetic_target_logits(tuple(ar_tokens), vocab, model_seed)
            nxt = _target_gumbel_winner(
                logits,
                req_seed,
                pos,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=rep_pen,
                output_counts=ar_counts,
                use_fp64=use_fp64,
            )
            ar_tokens.append(nxt)
            ar_counts[nxt] += 1

        # 2. Multi-round RNG-coupled tree decode under the exact same seed.
        tree_tokens: list[int] = list(prompt)
        tree_counts = torch.zeros(vocab, dtype=torch.int32)
        rng_py = random.Random(5000 + s_idx)
        seeds_t = torch.tensor([0, req_seed], dtype=torch.int64)
        idx_map_t = torch.tensor([1], dtype=torch.int64)

        while len(tree_tokens) - len(prompt) < target_steps:
            base_pos_val = len(tree_tokens) - 1
            anchor = tree_tokens[-1]
            ids, scores, chain = _synthetic_draft_lattice(
                anchor,
                tuple(tree_tokens),
                vocab,
                model_seed,
                rng_py=rng_py,
                adversarial=adversarial,
            )
            tree = build_device_tree(
                ids,
                scores,
                chain[0],
                chain,
                temperature=temperature,
                trust_table=DEFAULT_TRUST_TABLE,
                seeds=seeds_t,
                idx_mapping=idx_map_t,
                base_pos=torch.tensor([base_pos_val], dtype=torch.int64),
                use_fp64=use_fp64,
                rng_scale=rng_scale,
                rng_max_depth=max_depth,
                rng_mode=rng_mode,
                ze_beta=ze_beta,
            )
            # Evaluate target logits & exact Gumbel-Max winner at every tree row.
            winners = torch.empty(16, dtype=torch.int64)
            row_prefixes: list[tuple[int, ...]] = [tuple(tree_tokens)]
            for u in range(1, 16):
                p = int(tree.parents[u].item())
                row_prefixes.append(row_prefixes[p] + (int(tree.tokens[u].item()),))
            for u in range(16):
                row_counts = tree_counts.clone()
                anc = int(tree.ancestors[u].item())
                for v in range(1, 16):
                    if (anc >> v) & 1:
                        row_counts[int(tree.tokens[v].item())] += 1
                row_pos = base_pos_val + int(tree.depths[u].item())
                logits_u = _synthetic_target_logits(row_prefixes[u], vocab, model_seed)
                winners[u] = _target_gumbel_winner(
                    logits_u,
                    req_seed,
                    row_pos,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=rep_pen,
                    output_counts=row_counts,
                    use_fp64=use_fp64,
                )
            _, emitted, count = follow_device_path(tree, winners)
            n = int(count.item())
            for k in range(n):
                tok = int(emitted[k].item())
                tree_tokens.append(tok)
                tree_counts[tok] += 1
                if len(tree_tokens) - len(prompt) >= target_steps:
                    break

        assert tree_tokens[: len(prompt) + target_steps] == ar_tokens


@pytest.mark.parametrize(
    ("temperature", "top_k", "top_p", "rng_mode", "rng_scale", "ze_beta"),
    [
        (0.7, 20, 0.95, "f5", 0.70, 0.0),
        (1.0, 0, 1.0, "f5", 0.70, 0.0),
        (0.7, 20, 0.95, "ze", 0.0, 0.25),
        (1.0, 0, 1.0, "ze", 0.0, 0.25),
    ],
)
def test_rng_coupled_improves_acceptance_over_uncoupled_trust(
    temperature: float,
    top_k: int,
    top_p: float,
    rng_mode: str,
    rng_scale: float,
    ze_beta: float,
):
    """Verify RNG-coupled (`f5` & `ze`) beats uncoupled TRUST on acceptance length."""
    vocab = 64
    num_rounds = 100
    prompt = (2, 9, 14)
    uncoupled_total = 0
    coupled_total = 0

    for r in range(num_rounds):
        req_seed = 777000 + r * 31
        model_seed = 2000 + r
        base_pos_val = 50 + r
        rng_py = random.Random(9000 + r)
        ids, scores, chain = _synthetic_draft_lattice(
            prompt[-1], prompt, vocab, model_seed, noise_std=0.55, rng_py=rng_py
        )
        seeds_t = torch.tensor([req_seed], dtype=torch.int64)
        idx_map_t = torch.tensor([0], dtype=torch.int64)
        base_pos_t = torch.tensor([base_pos_val], dtype=torch.int64)

        t_unc = build_device_tree(
            ids,
            scores,
            chain[0],
            chain,
            temperature=temperature,
            trust_table=DEFAULT_TRUST_TABLE,
        )
        t_cpl = build_device_tree(
            ids,
            scores,
            chain[0],
            chain,
            temperature=temperature,
            trust_table=DEFAULT_TRUST_TABLE,
            seeds=seeds_t,
            idx_mapping=idx_map_t,
            base_pos=base_pos_t,
            rng_scale=rng_scale,
            rng_max_depth=15,
            rng_mode=rng_mode,
            ze_beta=ze_beta,
        )

        def eval_count(
            tree,
            _model_seed: int = model_seed,
            _req_seed: int = req_seed,
            _base_pos: int = base_pos_val,
        ) -> int:
            prefixes: list[tuple[int, ...]] = [prompt]
            for u in range(1, 16):
                p = int(tree.parents[u].item())
                prefixes.append(prefixes[p] + (int(tree.tokens[u].item()),))
            winners = torch.tensor(
                [
                    _target_gumbel_winner(
                        _synthetic_target_logits(prefixes[u], vocab, _model_seed),
                        _req_seed,
                        _base_pos + int(tree.depths[u].item()),
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    for u in range(16)
                ],
                dtype=torch.int64,
            )
            _, _, cnt = follow_device_path(tree, winners)
            return int(cnt.item())

        uncoupled_total += eval_count(t_unc)
        coupled_total += eval_count(t_cpl)

    unc_mean = uncoupled_total / num_rounds
    cpl_mean = coupled_total / num_rounds
    assert cpl_mean > unc_mean * 1.05, (
        f"Expected RNG-coupled acceptance ({cpl_mean:.3f}) > uncoupled ({unc_mean:.3f})"
    )


def test_ze_raw_softmax_f5_safe_tail_gate_and_negative_seed_alignment():
    """Verify ZE uses raw softmax(scores/T), f5_safe gates dead tails, and
    signed negative default seeds align bit-exact between select & verify."""
    mode, scale, max_d, beta = parse_rng_tree_config(
        mode_spec="f5_safe", scale_spec="0.35", max_depth_spec="15"
    )
    assert (mode, scale, max_d, beta) == ("f5_safe", 0.35, 15, 0.25)

    gen = torch.Generator().manual_seed(98765)
    ids = torch.randint(0, 50000, (15, 16), generator=gen, dtype=torch.int64)
    scores = torch.randn((15, 16, 16), generator=gen, dtype=torch.float32) * 1.5
    anchor = torch.tensor(42, dtype=torch.int64)
    chain = torch.cat([anchor.view(1), ids[:, 0]])
    # Negative signed int64 seed matching states.py seed=None random assignment.
    neg_seed = -7381975049123456789
    seeds = torch.tensor([neg_seed], dtype=torch.int64)
    idx_map = torch.tensor([0], dtype=torch.int64)
    base_pos = torch.tensor([317], dtype=torch.int64)

    # 1. ZE mode MUST ignore TRUST flattening (identical with trust vs None).
    t_ze_trust = build_device_tree(
        ids,
        scores,
        anchor,
        chain,
        temperature=0.7,
        trust_table=DEFAULT_TRUST_TABLE,
        seeds=seeds,
        idx_mapping=idx_map,
        base_pos=base_pos,
        rng_mode="ze",
        ze_beta=0.25,
    )
    t_ze_raw = build_device_tree(
        ids,
        scores,
        anchor,
        chain,
        temperature=0.7,
        trust_table=None,
        seeds=seeds,
        idx_mapping=idx_map,
        base_pos=base_pos,
        rng_mode="ze",
        ze_beta=0.25,
    )
    assert torch.equal(t_ze_trust.tokens, t_ze_raw.tokens)
    assert torch.equal(t_ze_trust.parents, t_ze_raw.parents)

    # 2. f5_safe gates dead tails (w < -3.0 -> g_eff = 0.0).
    w_tail = torch.full((1, 16, 16), -8.0, dtype=torch.float32)
    w_tail[:, :, 0] = -0.1
    w_tail[:, :, 1] = -2.4  # >= -3.0 (plausible contender)
    w_tail = w_tail.log_softmax(-1)
    w_safe = w_tail.clone()
    apply_rng_gumbel_weights(
        w_safe,
        ids[:1],
        seeds,
        idx_map,
        base_pos,
        rng_mode="f5_safe",
        rng_scale=0.50,
        rng_max_depth=1,
        log_once=False,
    )
    # Differences among gated tail entries (cols 2..15) must remain identically 0.
    tail_spread = (w_safe[0, 0, 2:] - w_safe[0, 0, 2]).abs().max().item()
    assert tail_spread < 1e-6, f"Dead tail cols were perturbed: spread={tail_spread}"

    # 3. Exact Gumbel alignment for negative signed int64 seeds (seed=None path).
    for d in range(15):
        g_sel = murmur3_gumbel_cpu(neg_seed, 317 + d, ids[d], use_fp64=False)
        g_ver = torch.tensor(
            [_ref_gumbel_fp32(neg_seed, 317 + d, int(t)) for t in ids[d].tolist()],
            dtype=torch.float32,
        )
        assert torch.allclose(g_sel, g_ver, atol=1e-6, rtol=1e-6)

    # 4. f5_safe pathwise bit-exactness against AR Gumbel-Max at BetterBench T=0.7.
    vocab = 64
    prompt = (3, 11, 27)
    rng_py = random.Random(2026)
    d_ids, d_scores, d_chain = _synthetic_draft_lattice(
        prompt[-1], prompt, vocab, 555, noise_std=0.6, rng_py=rng_py
    )
    t_safe = build_device_tree(
        d_ids,
        d_scores,
        d_chain[0],
        d_chain,
        temperature=0.7,
        trust_table=DEFAULT_TRUST_TABLE,
        seeds=seeds,
        idx_mapping=idx_map,
        base_pos=base_pos,
        rng_mode="f5_safe",
        rng_scale=0.35,
    )
    prefixes: list[tuple[int, ...]] = [prompt]
    for u in range(1, 16):
        p = int(t_safe.parents[u].item())
        prefixes.append(prefixes[p] + (int(t_safe.tokens[u].item()),))
    winners = torch.tensor(
        [
            _target_gumbel_winner(
                _synthetic_target_logits(prefixes[u], vocab, 555),
                neg_seed,
                317 + int(t_safe.depths[u].item()),
                temperature=0.7,
                top_k=20,
                top_p=0.95,
            )
            for u in range(16)
        ],
        dtype=torch.int64,
    )
    _, emitted, cnt = follow_device_path(t_safe, winners)
    n_acc = int(cnt.item())
    ar_prefix = list(prompt)
    ar_tokens = []
    for step in range(n_acc):
        tok = _target_gumbel_winner(
            _synthetic_target_logits(tuple(ar_prefix), vocab, 555),
            neg_seed,
            317 + step,
            temperature=0.7,
            top_k=20,
            top_p=0.95,
        )
        ar_tokens.append(tok)
        ar_prefix.append(tok)
    assert emitted[:n_acc].tolist() == ar_tokens
