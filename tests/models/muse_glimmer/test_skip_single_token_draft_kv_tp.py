# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from vllm import envs

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_RUNNER_PATH = REPO_ROOT / "vllm/v1/worker/gpu/model_runner.py"


def _extract_skip_predicate_expr() -> ast.expr:
    """Parse model_runner.py and return the exact AST expr for
    ``skip_single_token_context = (...)`` so unit tests evaluate the real code."""
    tree = ast.parse(MODEL_RUNNER_PATH.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id == "skip_single_token_context"
                ):
                    return node.value
    raise AssertionError("skip_single_token_context assignment not found")


def _eval_skip_predicate(
    *,
    tp_size: int = 2,
    dp_size: int = 1,
    num_spec_tokens: int = 0,
    speculator_name: str | None = "DFlash2",
    prefill_context_kv_only: bool = False,
    enable_prefix_caching: bool = False,
    use_noop_kv: bool = True,
    pp_handler: object = None,
    pcp_manager: object = None,
    prompt_lens: list[int] | None = None,
    max_seq_lens: list[int] | None = None,
) -> bool:
    from types import SimpleNamespace

    noop = object()
    p_lens = np.array(prompt_lens or [2048], dtype=np.int32)
    m_lens = np.array(
        max_seq_lens if max_seq_lens is not None else [x + 1 for x in p_lens],
        dtype=np.int32,
    )
    idx_np = np.arange(len(p_lens), dtype=np.int32)
    self_ns = SimpleNamespace(
        speculator=(
            None
            if speculator_name is None
            else SimpleNamespace(_speculator_name=speculator_name)
        ),
        speculative_config=SimpleNamespace(
            prefill_context_kv_only=prefill_context_kv_only
        ),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching)
        ),
        kv_connector=noop if use_noop_kv else object(),
        pp_handler=pp_handler,
        pcp_manager=pcp_manager,
        dp_size=dp_size,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        req_states=SimpleNamespace(
            max_seq_len=m_lens,
            prompt_len=SimpleNamespace(np=p_lens),
        ),
    )
    input_batch = SimpleNamespace(idx_mapping_np=idx_np)
    expr = ast.Expression(_extract_skip_predicate_expr())
    ast.fix_missing_locations(expr)
    code = compile(expr, str(MODEL_RUNNER_PATH), "eval")
    val = eval(
        code,
        {
            "envs": envs,
            "NO_OP_KV_CONNECTOR": noop,
            "getattr": getattr,
        },
        {
            "self": self_ns,
            "tp_size": tp_size,
            "num_spec_tokens": num_spec_tokens,
            "input_batch": input_batch,
        },
    )
    return bool(val)


def test_env_default_and_toggle(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(
        "VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP", raising=False
    )
    assert envs.VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP is False

    monkeypatch.setenv("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP", "1")
    assert envs.VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP is True

    monkeypatch.setenv("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP", "0")
    assert envs.VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP is False


def test_tp1_unchanged_and_tp2_default_off(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP", "0")
    assert _eval_skip_predicate(tp_size=1) is True
    assert _eval_skip_predicate(tp_size=2) is False


def test_tp2_opt_in_and_safety_guards(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV_TP", "1")

    # Single and batched max_tokens=1 requests (prefill & vision) skip cleanly on TP2.
    assert _eval_skip_predicate(tp_size=2, prompt_lens=[8192], max_seq_lens=[8193])
    assert _eval_skip_predicate(
        tp_size=2,
        prompt_lens=[2048, 4096],
        max_seq_lens=[2049, 4097],
    )

    # Every safety guard must stay fail-closed on TP2.
    assert not _eval_skip_predicate(tp_size=2, num_spec_tokens=15)
    assert not _eval_skip_predicate(
        tp_size=2, prompt_lens=[2048, 4096], max_seq_lens=[2049, 4352]
    )
    assert not _eval_skip_predicate(tp_size=2, enable_prefix_caching=True)
    assert not _eval_skip_predicate(tp_size=2, prefill_context_kv_only=True)
    assert not _eval_skip_predicate(tp_size=2, dp_size=2)
    assert not _eval_skip_predicate(tp_size=2, use_noop_kv=False)
    assert not _eval_skip_predicate(tp_size=2, pp_handler=object())
    assert not _eval_skip_predicate(tp_size=2, pcp_manager=object())
    assert not _eval_skip_predicate(tp_size=2, speculator_name="Eagle")

    # Base flag must still be required even when _TP=1.
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_SKIP_SINGLE_TOKEN_DRAFT_KV", "0")
    assert not _eval_skip_predicate(tp_size=2)
