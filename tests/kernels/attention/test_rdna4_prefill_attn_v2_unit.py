# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-safe unit tests for pure-FlyDSL RDNA4 (gfx1201) prefill attention v2."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from vllm import envs

_REPO = Path(__file__).resolve().parents[3]
_KERNEL_FILE = _REPO / "vllm/v1/attention/ops/rdna4_prefill_attn_v2_flydsl.py"
_PP_KERNEL_FILE = _REPO / "vllm/v1/attention/ops/rdna4_prefill_attn_v2_pp_flydsl.py"
_BACKEND_FILE = _REPO / "vllm/v1/attention/backends/rocm_rdna_attn.py"
_WARMUP_FILE = _REPO / "vllm/models/muse_glimmer/amd/warmup_rdna4.py"
_PRESETS_FILE = _REPO / "vllm/models/muse_glimmer/amd/presets.py"


def test_env_switches_default_off_and_preset_wiring() -> None:
    assert envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2 is False
    assert envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2 is False
    assert envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE == "auto"
    if _PRESETS_FILE.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_test_presets_prefill_v2", _PRESETS_FILE
        )
        assert spec is not None and spec.loader is not None
        presets = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(presets)
        for name, cfg in presets.GLIMMER_PRESETS.items():
            if name in ("r9700_tp1", "r9700_tp2"):
                assert cfg.get("VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2") == "1"
                assert (
                    cfg.get("VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2_MODE") == "auto"
                )
            else:
                assert "VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2" not in cfg


def test_pure_flydsl_ast_hygiene_and_compile_hints() -> None:
    forbidden = (
        "inline_asm",
        "s_load_b256",
        "permlanex16",
        "global_load_tr",
        "GLOBAL_LOAD_TR",
    )
    for kfile in (_KERNEL_FILE, _PP_KERNEL_FILE):
        src = kfile.read_text(encoding="utf-8")
        tree = ast.parse(src)

        doc_nodes: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(
                    node,
                    (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                )
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_nodes.add(id(node.body[0].value))

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_nodes
            ):
                for bad in forbidden:
                    assert bad not in node.value, (
                        f"Forbidden token {bad!r} in {kfile.name}: {node.value!r}"
                    )

        assert "functools.partial(_run_compiled, launch)" in src
        assert 'launch.compile_hints = {"waves_per_eu": 8}' in src

    src = _KERNEL_FILE.read_text(encoding="utf-8")
    assert "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16" in src
    assert "llvm.amdgcn.s.barrier.signal" in src
    assert "llvm.amdgcn.s.barrier.wait" in src


def test_backend_and_warmup_wiring_gated() -> None:
    backend_src = _BACKEND_FILE.read_text(encoding="utf-8")
    assert "envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2" in backend_src
    assert "envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2" in backend_src
    assert "rdna4_prefill_attn_v2" in backend_src

    warmup_src = _WARMUP_FILE.read_text(encoding="utf-8")
    assert "_warmup_rdna4_prefill_attn_v2" in warmup_src
    assert "envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_ATTN_V2" in warmup_src
    assert "envs.VLLM_ROCM_GLIMMER_RDNA4_PREFILL_SWA_V2" in warmup_src
    assert "warm_up_rdna4_prefill_attn_v2" in warmup_src


def test_module_imports_cleanly_on_cpu() -> None:
    from vllm.v1.attention.ops import rdna4_prefill_attn_v2_flydsl as mod

    assert callable(mod.rdna4_prefill_attn_v2)
    assert callable(mod.warm_up_rdna4_prefill_attn_v2)
    assert callable(mod.is_rdna4_prefill_attn_v2_supported)
    sig = inspect.signature(mod.rdna4_prefill_attn_v2)
    assert "variant" in sig.parameters
    assert "window" in sig.parameters
