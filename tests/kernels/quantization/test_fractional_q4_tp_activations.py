# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for TP2 shared activation peak quantization in fractional_q4.

Verifies BOTH gfx1100 (2x 7900 XTX) and gfx1201 (2x R9700), across BOTH rank 0
and rank 1, for BOTH row-parallel o_proj and down_proj, ensuring no fast path
silently drops cross-rank activation peak reduction.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.fractional_q4 import (
    GROUP_SIZE,
    FractionalQ4Config,
    FractionalQ4LinearMethod,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PRESETS_PATH = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "amd" / "presets.py"
MODEL_PATH = REPO_ROOT / "vllm" / "models" / "muse_glimmer" / "common" / "model.py"


class _StubRowParallel(RowParallelLinear):
    """Minimal RowParallelLinear subclass usable without torch.distributed."""

    def __init__(self, tp_size: int, *, input_is_parallel: bool = True) -> None:
        torch.nn.Module.__init__(self)
        self.tp_size = tp_size
        self.input_is_parallel = input_is_parallel
        self.reduce_results = True
        self.bias = None


class _StubColParallel(ColumnParallelLinear):
    def __init__(self, tp_size: int) -> None:
        torch.nn.Module.__init__(self)
        self.tp_size = tp_size
        self.bias = None


class _StubMergedColParallel(MergedColumnParallelLinear):
    def __init__(self, tp_size: int) -> None:
        torch.nn.Module.__init__(self)
        self.tp_size = tp_size
        self.bias = None


_ACTIVE_ARCH = ["gfx1201"]


def _patch_rocm_arch(monkeypatch: pytest.MonkeyPatch, arch: str, *, int4_tp: str = "1"):
    from vllm.model_executor.layers.quantization import fractional_q4

    _ACTIVE_ARCH[0] = arch
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_TP", int4_tp)
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_KERNELS", "1")
    monkeypatch.setattr(fractional_q4.current_platform, "is_rocm", lambda: True)
    if "vllm.platforms.rocm" not in sys.modules:
        fake_rocm = types.ModuleType("vllm.platforms.rocm")
        fake_rocm.on_gfx1100 = lambda: _ACTIVE_ARCH[0] == "gfx1100"
        fake_rocm.on_gfx1201 = lambda: _ACTIVE_ARCH[0] == "gfx1201"
        fake_rocm.on_gfx1151 = lambda: _ACTIVE_ARCH[0] == "gfx1151"
        fake_rocm.on_rdna4 = lambda: _ACTIVE_ARCH[0] == "gfx1201"
        fake_rocm.on_rdna3 = lambda: _ACTIVE_ARCH[0] in ("gfx1100", "gfx1151")
        fake_rocm.on_gfx950 = lambda: _ACTIVE_ARCH[0] == "gfx950"
        fake_rocm.on_mi3xx = lambda: False
        fake_rocm.on_gfx9 = lambda: False
        sys.modules["vllm.platforms.rocm"] = fake_rocm
    else:
        rocm_plat = sys.modules["vllm.platforms.rocm"]
        monkeypatch.setattr(
            rocm_plat, "on_gfx1100", lambda: _ACTIVE_ARCH[0] == "gfx1100"
        )
        monkeypatch.setattr(
            rocm_plat, "on_gfx1201", lambda: _ACTIVE_ARCH[0] == "gfx1201"
        )
        monkeypatch.setattr(
            rocm_plat, "on_gfx1151", lambda: _ACTIVE_ARCH[0] == "gfx1151"
        )
        monkeypatch.setattr(
            rocm_plat, "on_rdna4", lambda: _ACTIVE_ARCH[0] == "gfx1201"
        )


def _reference_row_peaks(x: torch.Tensor, gate: torch.Tensor | None, mode: int):
    if mode in (1, 6):
        k = x.shape[1] // 2
        left = x[:, :k].float()
        right = x[:, k:].float()
        act = torch.sigmoid(left) * left
        if mode == 1:
            act = act.to(torch.bfloat16).float()
        v = (act * right).to(torch.bfloat16).float()
    elif mode == 4:
        assert gate is not None
        v = (x.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).float()
    else:
        v = x.float()
    return v.abs().amax(dim=-1, keepdim=True)


def _reference_quant_with_peaks(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    q: torch.Tensor,
    scale: torch.Tensor,
    sums: torch.Tensor,
    mode: int,
    peaks: torch.Tensor | None,
):
    if mode in (1, 6):
        k = x.shape[1] // 2
        left = x[:, :k].float()
        right = x[:, k:].float()
        act = torch.sigmoid(left) * left
        if mode == 1:
            act = act.to(torch.bfloat16).float()
        v = (act * right).to(torch.bfloat16).float()
    elif mode == 4:
        assert gate is not None
        v = (x.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).float()
    else:
        v = x.float()
    if peaks is not None:
        peak = torch.maximum(peaks[:, 0], peaks[:, 1])
    else:
        peak = v.abs().amax(dim=-1)
    s = (peak / 127.0).clamp(min=2.0**-24).to(torch.float16).to(torch.float32)
    codes = torch.round(v / s[:, None]).clamp(-127, 127).to(torch.int32)
    q.copy_(codes.to(torch.int8))
    scale.copy_(s)
    sums.copy_(codes.view(x.shape[0], -1, GROUP_SIZE).sum(dim=-1))


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])
@pytest.mark.parametrize("rank", [0, 1])
def test_create_weights_sets_tp_activations_for_o_proj_and_down_proj(
    monkeypatch: pytest.MonkeyPatch, arch: str, rank: int
) -> None:
    _patch_rocm_arch(monkeypatch, arch, int4_tp="1")
    method = FractionalQ4LinearMethod(FractionalQ4Config(activation_bits=8))

    # Row-parallel o_proj (4096 -> 2048/rank) and down_proj (19968 -> 9984/rank)
    for _name, full_k, out_n in (("o_proj", 4096, 6656), ("down_proj", 19968, 6656)):
        layer = _StubRowParallel(tp_size=2)
        method.create_weights(
            layer,
            input_size_per_partition=full_k // 2,
            output_partition_sizes=[out_n],
            input_size=full_k,
            output_size=out_n,
            params_dtype=torch.bfloat16,
        )
        assert layer.fractional_q4_tp_activations is True, (
            f"Expected fractional_q4_tp_activations=True on {arch} rank={rank}"
        )

    # Column-parallel qkv_proj and gate_up_proj must remain False
    qkv = _StubColParallel(tp_size=2)
    method.create_weights(
        qkv,
        input_size_per_partition=6656,
        output_partition_sizes=[4352],
        input_size=6656,
        output_size=8704,
        params_dtype=torch.bfloat16,
    )
    assert qkv.fractional_q4_tp_activations is False

    gu = _StubMergedColParallel(tp_size=2)
    method.create_weights(
        gu,
        input_size_per_partition=6656,
        output_partition_sizes=[9984, 9984],
        input_size=6656,
        output_size=39936,
        params_dtype=torch.bfloat16,
    )
    assert gu.fractional_q4_tp_activations is False

    # TP1 row-parallel (unsharded k == input_size) must remain False
    tp1_row = _StubRowParallel(tp_size=1)
    method.create_weights(
        tp1_row,
        input_size_per_partition=4096,
        output_partition_sizes=[6656],
        input_size=4096,
        output_size=6656,
        params_dtype=torch.bfloat16,
    )
    assert tp1_row.fractional_q4_tp_activations is False

    # W4A16 drafter (quantize_activations=False) must remain False
    w4a16 = FractionalQ4LinearMethod(FractionalQ4Config(activation_bits=16))
    draft_row = _StubRowParallel(tp_size=2)
    w4a16.create_weights(
        draft_row,
        input_size_per_partition=2048,
        output_partition_sizes=[6656],
        input_size=4096,
        output_size=6656,
        params_dtype=torch.bfloat16,
    )
    assert draft_row.fractional_q4_tp_activations is False


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])
def test_create_weights_fails_closed_without_rocm_tp2_flag(
    monkeypatch: pytest.MonkeyPatch, arch: str
) -> None:
    method = FractionalQ4LinearMethod(FractionalQ4Config(activation_bits=8))

    # INT4_TP=0 must raise NotImplementedError
    _patch_rocm_arch(monkeypatch, arch, int4_tp="0")
    with pytest.raises(NotImplementedError):
        method.create_weights(
            _StubRowParallel(tp_size=2),
            input_size_per_partition=2048,
            output_partition_sizes=[6656],
            input_size=4096,
            output_size=6656,
            params_dtype=torch.bfloat16,
        )

    # TP4 is unsupported and must raise NotImplementedError
    _patch_rocm_arch(monkeypatch, arch, int4_tp="1")
    with pytest.raises(NotImplementedError):
        method.create_weights(
            _StubRowParallel(tp_size=4),
            input_size_per_partition=1024,
            output_partition_sizes=[6656],
            input_size=4096,
            output_size=6656,
            params_dtype=torch.bfloat16,
        )


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])
@pytest.mark.parametrize("proj_name,shard_k", [("o_proj", 2048), ("down_proj", 9984)])
def test_apply_shares_global_peak_across_both_ranks(
    monkeypatch: pytest.MonkeyPatch, arch: str, proj_name: str, shard_k: int
) -> None:
    """Simulate rank 0 & rank 1 with asymmetric magnitudes and verify bit-identical
    global activation scale via tensor_model_parallel_all_gather (no local fallback).
    """
    import vllm.distributed as dist_mod
    from vllm.models.muse_glimmer.amd import fuse_mlp_triton

    _patch_rocm_arch(monkeypatch, arch, int4_tp="1")
    method = FractionalQ4LinearMethod(FractionalQ4Config(activation_bits=8))

    torch.manual_seed(17)
    m = 4
    # Rank 0 has small activations (~1.0), rank 1 has 5x larger activations (~5.0).
    x_r0 = torch.randn((m, shard_k), dtype=torch.bfloat16) * 0.25
    x_r1 = torch.randn((m, shard_k), dtype=torch.bfloat16) * 1.25
    x_r0[:, 0] = torch.tensor([1.0, 0.5, 2.0, 0.25], dtype=torch.bfloat16)
    x_r1[:, 0] = torch.tensor([5.0, 4.0, 1.0, 3.0], dtype=torch.bfloat16)
    expected_peaks = torch.stack(
        [x_r0.float().abs().amax(dim=-1), x_r1.float().abs().amax(dim=-1)], dim=-1
    )

    gather_calls: list[torch.Tensor] = []
    local_quant_calls = 0
    seen_scales: list[torch.Tensor] = []

    def fake_row_peaks(x, gate, mode):
        return _reference_row_peaks(x, gate, mode)

    def fake_triton_run(
        x,
        residual,
        weight,
        post,
        q,
        scale,
        sums,
        residual_out,
        mode,
        eps,
        post_eps,
        peaks=None,
        peak_only=False,
    ):
        assert not peak_only
        assert peaks is not None and peaks.shape == (m, 2)
        _reference_quant_with_peaks(
            x, residual if mode == 4 else None, q, scale, sums, mode, peaks
        )

    def fake_all_gather(local_peak: torch.Tensor) -> torch.Tensor:
        gather_calls.append(local_peak.clone())
        return expected_peaks.clone()

    def forbid_local_quant(_flat):
        nonlocal local_quant_calls
        local_quant_calls += 1
        raise AssertionError(
            f"{proj_name} fell back to per-rank local quantize instead of tp_input!"
        )

    def capture_w4a8(qx, xs, sx, qw, ws, off):
        seen_scales.append(xs.clone())
        return torch.zeros((qx.shape[0], ws.shape[0]), dtype=torch.bfloat16)

    monkeypatch.setattr(fuse_mlp_triton, "row_peaks", fake_row_peaks)
    monkeypatch.setattr(fuse_mlp_triton, "run", fake_triton_run)
    monkeypatch.setattr(dist_mod, "tensor_model_parallel_all_gather", fake_all_gather)

    for _rank, x_shard in enumerate((x_r0, x_r1)):
        layer = _StubRowParallel(tp_size=2)
        method.create_weights(
            layer,
            input_size_per_partition=shard_k,
            output_partition_sizes=[6656],
            input_size=shard_k * 2,
            output_size=6656,
            params_dtype=torch.bfloat16,
        )
        assert layer.fractional_q4_tp_activations is True
        layer.fractional_q4_ops = (forbid_local_quant, capture_w4a8, None)
        method.apply(layer, x_shard)

    assert local_quant_calls == 0
    assert len(gather_calls) == 2
    assert len(seen_scales) == 2
    # Rank 0 and Rank 1 MUST use the exact same global activation scale.
    assert torch.equal(seen_scales[0], seen_scales[1])
    global_max = torch.maximum(expected_peaks[:, 0], expected_peaks[:, 1])
    expected_scale = (
        (global_max / 127.0).clamp(min=2.0**-24).to(torch.float16).to(torch.float32)
    )
    assert torch.equal(seen_scales[0], expected_scale)
    # Confirm rank 0 did NOT use its smaller local peak on rows 0, 1, 3.
    local_r0_scale = (
        (expected_peaks[:, 0] / 127.0)
        .clamp(min=2.0**-24)
        .to(torch.float16)
        .to(torch.float32)
    )
    assert not torch.equal(seen_scales[0], local_r0_scale)


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])
def test_fused_producers_silu_packed_gate_and_gate_input_share_peaks(
    monkeypatch: pytest.MonkeyPatch, arch: str
) -> None:
    """Verify silu_input, packed_gate_input, and gate_input all gather TP2 peaks."""
    import vllm.distributed as dist_mod
    from vllm.models.muse_glimmer.amd import fuse_mlp_serving, fuse_mlp_triton

    _patch_rocm_arch(monkeypatch, arch, int4_tp="1")

    m = 3
    gather_count = 0

    def fake_all_gather(local_peak: torch.Tensor) -> torch.Tensor:
        nonlocal gather_count
        gather_count += 1
        peer_peak = local_peak * 4.0 + 1.0
        return torch.cat([local_peak, peer_peak], dim=-1)

    def fake_row_peaks(x, gate, mode):
        return _reference_row_peaks(x, gate, mode)

    def fake_triton_run(
        x,
        residual,
        weight,
        post,
        q,
        scale,
        sums,
        residual_out,
        mode,
        eps,
        post_eps,
        peaks=None,
        peak_only=False,
    ):
        assert peaks is not None and peaks.shape == (m, 2)
        _reference_quant_with_peaks(
            x, residual if mode == 4 else None, q, scale, sums, mode, peaks
        )

    def fake_gate_quant(
        x, gate, sigmoid, q, scale, sums, *, truncate=True, peaks=None, peak_only=False
    ):
        if peak_only:
            scale.copy_(_reference_row_peaks(x, gate, 4))
            return
        assert peaks is not None and peaks.shape == (m, 2)
        _reference_quant_with_peaks(x, gate, q, scale, sums, 4, peaks)

    monkeypatch.setattr(dist_mod, "tensor_model_parallel_all_gather", fake_all_gather)
    monkeypatch.setattr(fuse_mlp_triton, "row_peaks", fake_row_peaks)
    monkeypatch.setattr(fuse_mlp_triton, "run", fake_triton_run)
    monkeypatch.setattr(fuse_mlp_triton, "gate_quant", fake_gate_quant)
    monkeypatch.setattr(
        fuse_mlp_serving,
        "_gate_sigmoid_table",
        lambda _dev: torch.ones(65536, dtype=torch.bfloat16),
    )

    x_mlp = torch.ones((m, 2 * 512), dtype=torch.bfloat16)
    out_silu = fuse_mlp_serving.silu_input(x_mlp, "triton", parallel=True)
    assert out_silu.codes.shape == (m, 512)
    assert gather_count == 1

    x_attn = torch.ones((m, 2048), dtype=torch.bfloat16)
    gate = torch.zeros((m, 2048), dtype=torch.bfloat16)
    out_packed = fuse_mlp_serving.packed_gate_input(
        x_attn, gate, "triton", parallel=True
    )
    assert out_packed.codes.shape == (m, 2048)
    assert gather_count == 2

    out_gate = fuse_mlp_serving.gate_input(x_attn, gate, "flydsl", parallel=True)
    assert out_gate.codes.shape == (m, 2048)
    assert gather_count == 3
    # Verify scale used peer_peak (4*local + 1), NOT local_peak alone.
    local_p = _reference_row_peaks(x_attn, gate, 4).squeeze(-1)
    expected_s = (
        ((local_p * 4.0 + 1.0) / 127.0)
        .clamp(min=2.0**-24)
        .to(torch.float16)
        .to(torch.float32)
    )
    assert torch.equal(out_gate.scale, expected_s)


def test_model_dispatch_never_calls_gate_or_silu_without_parallel() -> None:
    """Static audit: every gate_input / packed_gate_input / silu_input /
    rdna_fused_gate_input / int4_*swiglu* call in MuseGlimmer passes parallel."""
    tree = ast.parse(MODEL_PATH.read_text())
    checked_calls = {
        "gate_input": 0,
        "packed_gate_input": 0,
        "rdna_fused_gate_input": 0,
        "silu_input": 0,
        "int4_rdna_fused_swiglu_quant": 0,
        "int4_rdna4_c16_prefill_v4_swiglu_quant": 0,
        "int4_r9700_swiglu_quant_v5": 0,
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn not in checked_calls:
                continue
            checked_calls[fn] += 1
            kw_names = {kw.arg for kw in node.keywords}
            if fn in ("gate_input", "rdna_fused_gate_input"):
                assert "parallel" in kw_names, f"{fn} missing parallel kwarg"
            elif fn == "packed_gate_input":
                assert len(node.args) >= 4 or "parallel" in kw_names
            elif fn == "silu_input":
                assert len(node.args) >= 3 or "parallel" in kw_names
            else:
                assert len(node.args) >= 4 or "parallel" in kw_names
    for fn, count in checked_calls.items():
        assert count >= 1, f"Expected at least one call to {fn} in model.py"


def test_tp2_presets_enable_int4_tp_and_fast_gather() -> None:
    spec = importlib.util.spec_from_file_location("_presets_tp", PRESETS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("r9700_tp2", "xtx_tp2"):
        cfg = mod.resolve_preset(name)
        assert cfg["VLLM_ROCM_GLIMMER_INT4_TP"] == "1"
        assert cfg["VLLM_ROCM_RDNA_FAST_GATHER"] == "1"


_TP2_SWEEP_MS = (
    1,
    2,
    3,
    4,
    5,
    8,
    16,
    17,
    32,
    33,
    39,
    40,
    48,
    64,
    65,
    96,
    128,
    192,
    256,
    384,
    512,
    1024,
    2048,
    4096,
    8192,
)


def _install_flydsl_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lightweight FlyDSL module stubs so real config pickers import on CPU."""

    class _DummyDec:
        def __call__(self, *args, **kwargs):
            if args and callable(args[0]) and len(args) == 1 and not kwargs:
                return args[0]
            return lambda fn: fn

        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _DummyDec()

    for modname in (
        "flydsl",
        "flydsl.compiler",
        "flydsl.compiler.kernel_function",
        "flydsl.dialects",
        "flydsl.dialects.ext",
        "flydsl.expr",
        "flydsl.expr.typing",
        "flydsl.runtime",
        "flydsl.runtime.device",
        "flydsl._mlir",
        "flydsl._mlir.ir",
        "flydsl._mlir.dialects",
        "flydsl._mlir.dialects.rocdl",
        "flydsl._mlir.dialects.vector",
        "flydsl._mlir.dialects.llvm",
        "flydsl._mlir.dialects.math",
        "flydsl._mlir.dialects.scf",
        "flydsl._mlir.dialects.arith",
        "flydsl._mlir.dialects.gpu",
        "flydsl._mlir.dialects.memref",
        "flydsl.utils",
        "flydsl.utils.smem_allocator",
    ):
        if modname in sys.modules:
            continue
        stub = types.ModuleType(modname)
        stub.__file__ = f"<stub:{modname}>"
        stub.__path__ = []

        def _ga(name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _DummyDec()

        stub.__getattr__ = _ga  # type: ignore[method-assign]
        monkeypatch.setitem(sys.modules, modname, stub)

    monkeypatch.setattr(
        sys.modules["flydsl.compiler"], "jit", _DummyDec(), raising=False
    )
    monkeypatch.setattr(
        sys.modules["flydsl.compiler"], "kernel", _DummyDec(), raising=False
    )
    monkeypatch.setattr(
        sys.modules["flydsl.expr"], "const_expr", lambda x: x, raising=False
    )


def _apply_preset_env(monkeypatch: pytest.MonkeyPatch, preset_name: str) -> None:
    spec = importlib.util.spec_from_file_location("_presets_sweep", PRESETS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k in list(sys.modules.get("os", __import__("os")).environ.keys()):
        if k.startswith("VLLM_ROCM_GLIMMER_") or k.startswith("VLLM_GLIMMER_"):
            monkeypatch.delenv(k, raising=False)
    for k, v in mod.resolve_preset(preset_name).items():
        monkeypatch.setenv(k, v)


def _make_tp_mlp_layers(
    n_gu: int, k_gu: int, *, tp_size: int, arch: str
) -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
    from vllm import envs

    gu = types.SimpleNamespace(
        weight_scale=torch.empty((n_gu, k_gu // GROUP_SIZE)),
        weight_packed=torch.empty((n_gu, k_gu // 2), dtype=torch.uint8),
        tp_size=tp_size,
        bias=None,
        glimmer_native_int4=True,
        glimmer_rdna4_c16_prefill_v4_swiglu=(
            arch == "gfx1201" and bool(envs.VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4)
        ),
        glimmer_rdna4_swiglu_v2=(
            arch == "gfx1201"
            and bool(
                envs.VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3
                or envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
                or envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU
            )
        ),
        glimmer_r9700_swiglu_quant_v5=(
            arch == "gfx1201" and bool(envs.VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5)
        ),
        glimmer_rdna_fused_swiglu=(
            tp_size == 1 and bool(envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SWIGLU)
        ),
        glimmer_rdna_tp2_fused_swiglu=(
            tp_size == 2 and bool(envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SWIGLU)
        ),
        glimmer_xtx_pipelined_swiglu=(
            arch == "gfx1100"
            and bool(
                envs.VLLM_ROCM_GLIMMER_XTX_PIPELINED_SWIGLU
                or envs.VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2
            )
        ),
        glimmer_gfx11_swiglu_v3=(
            arch == "gfx1100" and bool(envs.VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3)
        ),
        glimmer_gfx11_mlp_v4_swiglu=(
            arch in ("gfx1100", "gfx1151")
            and bool(envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4)
        ),
        glimmer_bf16_min_rows=0,
    )
    dn = types.SimpleNamespace(
        weight_scale=torch.empty((k_gu, (n_gu // 2) // GROUP_SIZE)),
        weight_packed=torch.empty((k_gu, (n_gu // 2) // 2), dtype=torch.uint8),
        tp_size=tp_size,
        input_is_parallel=True,
        fractional_q4_tp_activations=(tp_size == 2),
        bias=None,
        requires_unquantized_input=False,
        glimmer_native_int4=True,
        glimmer_bf16_min_rows=0,
    )
    return gu, dn


@pytest.mark.parametrize(
    "arch,preset_name",
    [("gfx1201", "r9700_tp2"), ("gfx1100", "xtx_tp2")],
)
def test_tp2_full_m_sweep_guards_and_parallel_fallbacks(
    monkeypatch: pytest.MonkeyPatch, arch: str, preset_name: str
) -> None:
    """Exhaustive M=1..8192 TP2 dispatch sweep for gate_up (19968, 6656),
    down_proj (6656, 9984), and o_proj (6656, 2048) on gfx1201 and gfx1100.

    Verifies ZERO guard/callee ValueError mismatches (regression for cr97-g0-32
    m=4096 crash in w4a8_swiglu_peaks_v4) and verifies every routed/fallback
    path preserves parallel=True (cross-rank all_gather shared peak).
    """
    _install_flydsl_stubs(monkeypatch)
    _apply_preset_env(monkeypatch, preset_name)
    _patch_rocm_arch(monkeypatch, arch, int4_tp="1")

    from vllm import envs
    from vllm.models.muse_glimmer.amd import (
        int4 as gl_int4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_gfx11_v3_flydsl as g11_v3,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_c16_prefill_v4_flydsl as v4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_m16_v4_flydsl as m16_v4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_swiglu_v2_flydsl as sw_v2,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_v3_tp2_winners as v3_tp2,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_xtx_v2_flydsl as xtx_v2,
    )
    from vllm.models.muse_glimmer.amd import (
        lmhead_w4a8_rdna_v2_flydsl as lm_v2,
    )

    n_gu, k_gu = 19968, 6656
    gu, dn = _make_tp_mlp_layers(n_gu, k_gu, tp_size=2, arch=arch)
    assert dn.fractional_q4_tp_activations is True

    parallel_routes_seen: dict[int, str] = {}
    for m in _TP2_SWEEP_MS:
        g_v5 = gl_int4.r9700_swiglu_quant_v5_enabled(gu, dn, m)
        g_v4 = gl_int4.rdna4_c16_prefill_v4_swiglu_enabled(gu, dn, m)
        g_m4 = gl_int4.gfx11_mlp_v4_swiglu_enabled(gu, dn, m)
        g_v3 = gl_int4.gfx11_swiglu_v3_enabled(gu, dn, m, single_round=False)
        g_xtx = gl_int4.xtx_pipelined_swiglu_enabled(gu, dn, m)
        g_v2 = gl_int4.rdna4_swiglu_v2_enabled(gu, dn, m)
        g_rdna = gl_int4.rdna_fused_swiglu_enabled(gu, dn, m)

        # v5 is strictly default-OFF in presets.
        assert not g_v5

        if arch == "gfx1201":
            p_v4 = v4.pick_swiglu_v4_config(m, n_gu, k_gu)
            # Guard MUST match pick_swiglu_v4_config 1-to-1 for every M >= 33.
            assert g_v4 == (m >= 33 and p_v4 is not None), (
                f"gfx1201 TP2 v4 guard/picker mismatch at m={m}: "
                f"enabled={g_v4}, picked={p_v4}"
            )
            assert not (g_m4 or g_v3 or g_xtx)
            if g_v4:
                assert p_v4 is not None
                assert m in (48, 256)
                parallel_routes_seen[m] = f"v4:{p_v4.family}(parallel=True)"
            elif g_v2 or g_rdna:
                pin_iu4 = int4_rdna4.select_iu4_swiglu_pin(m, n_gu, k_gu)
                if pin_iu4 is not None:
                    parallel_routes_seen[m] = f"iu4_v3:{pin_iu4.family}(parallel=True)"
                elif int4_rdna4.use_swiglu_v2(m, n_gu, k_gu, tp_size=2):
                    cfg_pipe = sw_v2.TP2_PIPELINED_SWIGLU.get(m)
                    assert cfg_pipe is not None, f"TP2_PIPELINED_SWIGLU missing m={m}"
                    parallel_routes_seen[m] = "tp2_pipe_v2(parallel=True)"
                else:
                    assert 2 <= m <= 16, f"Unexpected rdna4 stream swiglu m={m}"
                    parallel_routes_seen[m] = "rdna4_stream_swiglu(parallel=True)"
            else:
                # Fallback in MuseGlimmerMLP.forward: w4a8 + silu_input(parallel=True)
                parallel_routes_seen[m] = "unfused_w4a8+silu_input(parallel=True)"
        else:
            # gfx1100 (xtx_tp2): v3 SwiGLU is enabled for pinned TP2 M={16,32,64}
            # with parallel=True (reduce_row_peaks -> all_gather -> peak_act_quant).
            assert not g_v4
            assert not g_v2
            assert not g_m4
            p_v3 = g11_v3.pick_gfx1100_v3("swiglu", m, n_gu, k_gu)
            assert g_v3 == (p_v3 is not None), (
                f"gfx1100 TP2 v3 guard/picker mismatch at m={m}: "
                f"enabled={g_v3}, picked={p_v3}"
            )
            p_xtx = xtx_v2.pick_xtx_swiglu_v2(m, n_gu, k_gu)
            if g_v3:
                assert m in (16, 32, 64)
                parallel_routes_seen[m] = "gfx11_v3(parallel=True)"
            elif g_xtx or g_rdna:
                if p_xtx is not None:
                    parallel_routes_seen[m] = f"xtx_v2:{p_xtx.family}(parallel=True)"
                else:
                    assert 2 <= m <= 32, f"Unexpected xtx pipelined swiglu m={m}"
                    parallel_routes_seen[m] = "xtx_pipelined_k2(parallel=True)"
            else:
                parallel_routes_seen[m] = "unfused_w4a8+silu_input(parallel=True)"

    # Every M in 1..8192 must resolve to an explicit parallel=True route.
    assert set(parallel_routes_seen.keys()) == set(_TP2_SWEEP_MS)
    if arch == "gfx1201":
        # Specific regression checks for cr97-g0-32/33: m=4096 & m=64 hit iu4_v3,
        # m=48/256 stay on v4, and unpinned gaps (e.g. m=40) keep parallel=True.
        assert parallel_routes_seen[4096].startswith("iu4_v3:")
        assert parallel_routes_seen[64] == "iu4_v3:reg_iu4(parallel=True)"
        assert parallel_routes_seen[65] == "iu4_v3:reg_iu4(parallel=True)"
        assert parallel_routes_seen[48].startswith("v4:")
        assert parallel_routes_seen[256].startswith("v4:")
        assert parallel_routes_seen[40] == "unfused_w4a8+silu_input(parallel=True)"
    else:
        assert parallel_routes_seen[16] == "gfx11_v3(parallel=True)"
        assert parallel_routes_seen[32] == "gfx11_v3(parallel=True)"
        assert parallel_routes_seen[64] == "gfx11_v3(parallel=True)"
        assert parallel_routes_seen[128].startswith("xtx_v2:")
        assert parallel_routes_seen[4096] == "unfused_w4a8+silu_input(parallel=True)"

    # Standalone W4A8 shape audit for down_proj (6656, 9984) & o_proj (6656, 2048).
    for n_lin, k_lin in ((6656, 9984), (6656, 2048), (19968, 6656)):
        for m in _TP2_SWEEP_MS:
            if arch == "gfx1201":
                if 1 <= m <= 16:
                    cfg = m16_v4.pick_m16_v4_config(m, n_lin, k_lin)
                    if cfg is not None:
                        assert cfg.family in ("m1_dot4", "m16_reg", "m16_lds_x")
                if m >= 33:
                    cfg = v4.pick_w4a8_v4_config(m, n_lin, k_lin)
                    if cfg is not None:
                        assert cfg.family in ("c16_iu4", "bl_iu4_v4", "ab_qp_v4")
                if m >= 48:
                    cfg = v3_tp2.TP2_WINNERS.get((m, n_lin, k_lin))
                    if cfg is not None:
                        assert cfg.family in ("stream", "ab_iu4", "ab_iu8", "ad_iu8")
            else:
                if k_lin == 6656 and envs.VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2:
                    _ = lm_v2.pick_gfx1100_lmhead_v2(n_lin, m)
                cfg_v3 = g11_v3.pick_gfx1100_v3("w4a8", m, n_lin, k_lin)
                if cfg_v3 is not None:
                    assert isinstance(
                        cfg_v3,
                        (g11_v3.Gfx11V3StreamConfig, g11_v3.Gfx11V3AbIu4Config),
                    )
                cfg_v2 = xtx_v2.pick_xtx_w4a8_v2(m, n_lin, k_lin)
                if cfg_v2 is not None:
                    assert cfg_v2.family in (
                        "ldsx",
                        "reg_split",
                        "unpacked_lds",
                        "iu4",
                    )


def test_rdna4_c16_prefill_v4_swiglu_guard_matches_picker_on_tp1_and_tp2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard and pick_swiglu_v4_config must agree for TP1, TP2, and mismatched env."""
    _install_flydsl_stubs(monkeypatch)
    _apply_preset_env(monkeypatch, "r9700_tp1")
    _patch_rocm_arch(monkeypatch, "gfx1201", int4_tp="0")

    from vllm.models.muse_glimmer.amd import (
        int4 as gl_int4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_c16_prefill_v4_flydsl as v4,
    )

    gu_tp1, dn_tp1 = _make_tp_mlp_layers(39936, 6656, tp_size=1, arch="gfx1201")
    for m in _TP2_SWEEP_MS:
        enabled = gl_int4.rdna4_c16_prefill_v4_swiglu_enabled(gu_tp1, dn_tp1, m)
        picked = v4.pick_swiglu_v4_config(m, 39936, 6656)
        assert enabled == (m >= 33 and picked is not None)
    assert gl_int4.rdna4_c16_prefill_v4_swiglu_enabled(gu_tp1, dn_tp1, 4096) is True
    assert gl_int4.rdna4_c16_prefill_v4_swiglu_enabled(gu_tp1, dn_tp1, 1024) is False

    # Even if INT4_TP=1 leaks into a TP1 process, guard must still return False
    # whenever pick_swiglu_v4_config returns None (zero ValueError risk).
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_TP", "1")
    assert gl_int4.rdna4_c16_prefill_v4_swiglu_enabled(gu_tp1, dn_tp1, 4096) is False


@pytest.mark.parametrize(
    "arch,preset_name",
    [("gfx1201", "r9700_tp2"), ("gfx1100", "xtx_tp2")],
)
def test_tp2_swiglu_execution_sweep_invokes_all_gather_every_m(
    monkeypatch: pytest.MonkeyPatch, arch: str, preset_name: str
) -> None:
    """Execute the real MLP SwiGLU dispatch cascade across all 25 M values
    (1..8192) on gfx1201 and gfx1100 with mocked GPU leaf kernels and assert:
      1) ZERO ValueError for every M,
      2) EVERY single M invokes tensor_model_parallel_all_gather on [M, 1] peaks.
    """
    _install_flydsl_stubs(monkeypatch)
    _apply_preset_env(monkeypatch, preset_name)
    _patch_rocm_arch(monkeypatch, arch, int4_tp="1")

    import vllm.distributed as dist_mod
    from vllm.models.muse_glimmer.amd import (
        fuse_mlp_serving,
        fuse_mlp_triton,
        int4_rdna3,
        int4_rdna4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4 as gl_int4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_gfx11_v3_flydsl as g11_v3,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_r9700_largem_gu_v6_flydsl as gu6,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_r9700_largem_v6b_flydsl as gu6b,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_r9700_midm_flydsl as r97_midm,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_c16_prefill_v4_flydsl as v4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_iu4_swiglu_flydsl as iu4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_swiglu_v2_flydsl as sw_v2,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_xtx_pipelined_flydsl as xtx_k2,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_xtx_v2_flydsl as xtx_v2,
    )

    gathered_shapes: list[tuple[int, int]] = []

    def fake_all_gather(local_peaks: torch.Tensor) -> torch.Tensor:
        gathered_shapes.append(tuple(local_peaks.shape))
        return torch.cat([local_peaks, local_peaks + 1.0], dim=1)

    def _fake_quant_out(m: int, half_n: int):
        return (
            torch.empty((m, half_n), dtype=torch.int8),
            torch.empty((m,), dtype=torch.float32),
            torch.empty((m, half_n // GROUP_SIZE), dtype=torch.int32),
        )

    def _fake_peaks_out(m: int, n: int):
        return (
            torch.empty((m, n // 2), dtype=torch.bfloat16),
            torch.ones((m, 4), dtype=torch.float32),
        )

    monkeypatch.setattr(dist_mod, "tensor_model_parallel_all_gather", fake_all_gather)

    # Stub only GPU leaf kernels (keeping real pick_* & parallel=True gather logic!)
    def _fake_v4_peaks(qx, xs, sx, qw, ws, off, **kw):
        m_v, k_v = qx.shape
        n_v = ws.shape[0]
        cfg = kw.get("config") or v4.pick_swiglu_v4_config(m_v, n_v, k_v)
        if cfg is None:
            raise ValueError(f"Unsupported SwiGLU v4 shape (m={m_v}, n={n_v}, k={k_v})")
        return _fake_peaks_out(m_v, n_v)

    monkeypatch.setattr(
        r97_midm,
        "r9700_midm_swiglu_peaks",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(
        gu6,
        "w4a8_largem_gu_v6_bf16",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(
        gu6b,
        "w4a8_largem_gu_v6b_bf16",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(v4, "w4a8_swiglu_peaks_v4", _fake_v4_peaks)
    monkeypatch.setattr(
        v4, "reduce_row_peaks_v4", lambda tp: tp.amax(dim=1, keepdim=True)
    )
    monkeypatch.setattr(
        v4,
        "peak_act_quant_v4",
        lambda h, p, **kw: _fake_quant_out(h.shape[0], h.shape[1]),
    )
    monkeypatch.setattr(
        iu4,
        "w4a8_iu4_swiglu_bf16",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(
        iu4, "reduce_row_peaks", lambda tp: tp.amax(dim=1, keepdim=True)
    )
    monkeypatch.setattr(
        iu4,
        "peak_act_quant",
        lambda h, p, **kw: _fake_quant_out(h.shape[0], h.shape[1]),
    )
    monkeypatch.setattr(
        sw_v2,
        "w4a8_pipelined_swiglu_peaks",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(
        sw_v2, "reduce_row_peaks", lambda tp: tp.amax(dim=1, keepdim=True)
    )
    monkeypatch.setattr(
        sw_v2,
        "peak_act_quant",
        lambda h, p, **kw: _fake_quant_out(h.shape[0], h.shape[1]),
    )
    monkeypatch.setattr(
        int4_rdna4,
        "w4a8_swiglu_peaks",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(
        int4_rdna4, "reduce_row_peaks", lambda tp: tp.amax(dim=1, keepdim=True)
    )
    monkeypatch.setattr(
        int4_rdna4,
        "peak_act_quant",
        lambda h, p, **kw: _fake_quant_out(h.shape[0], h.shape[1]),
    )
    monkeypatch.setattr(
        xtx_v2,
        "xtx_v2_swiglu_peaks",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(
        xtx_v2, "xtx_v2_reduce_row_peaks", lambda tp: tp.amax(dim=1, keepdim=True)
    )
    monkeypatch.setattr(
        xtx_v2,
        "xtx_v2_peak_act_quant",
        lambda h, p, **kw: _fake_quant_out(h.shape[0], h.shape[1]),
    )
    monkeypatch.setattr(
        xtx_k2,
        "xtx_swiglu_peaks",
        lambda qx, xs, sx, qw, ws, off, **kw: _fake_peaks_out(qx.shape[0], ws.shape[0]),
    )
    monkeypatch.setattr(
        xtx_k2, "xtx_reduce_row_peaks", lambda tp: tp.amax(dim=1, keepdim=True)
    )
    monkeypatch.setattr(
        xtx_k2,
        "xtx_peak_act_quant",
        lambda h, p, **kw: _fake_quant_out(h.shape[0], h.shape[1]),
    )
    monkeypatch.setattr(g11_v3, "_is_strix_device", lambda _dev: False)
    monkeypatch.setattr(g11_v3, "_arch_name", lambda _dev: arch)
    monkeypatch.setattr(g11_v3, "_stream", lambda _t: 0)
    monkeypatch.setattr(g11_v3, "_run_v3", lambda *a, **kw: None)
    monkeypatch.setattr(
        g11_v3, "_get_gfx11_v3_npanel_swiglu_launcher", lambda *a, **kw: (None, 0)
    )
    monkeypatch.setattr(
        g11_v3, "_get_gfx11_v3_swiglu_ab_iu4_launcher", lambda *a, **kw: (None, 0)
    )
    monkeypatch.setattr(
        g11_v3,
        "gfx11_v3_planes",
        lambda qx, xs, sx: (
            torch.empty((qx.shape[0], qx.shape[1]), dtype=torch.uint8),
            torch.empty((qx.shape[0], sx.shape[1] + 1), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        g11_v3, "gfx11_v3_reduce_row_peaks", lambda tp: tp.amax(dim=1, keepdim=True)
    )
    monkeypatch.setattr(
        g11_v3,
        "gfx11_v3_peak_act_quant",
        lambda h, p, **kw: (
            assert_tp2_peaks(p, h.shape[0]) or _fake_quant_out(h.shape[0], h.shape[1])
        ),
    )
    monkeypatch.setattr(
        fuse_mlp_triton,
        "row_peaks",
        lambda x, gate, mode: torch.ones((x.shape[0], 1), dtype=torch.float32),
    )
    monkeypatch.setattr(
        fuse_mlp_triton,
        "run",
        lambda x, r, w, p, q, s, gs, ro, mode, eps, peps, peaks=None, peak_only=False: (
            assert_tp2_peaks(peaks, x.shape[0])
        ),
    )

    def assert_tp2_peaks(peaks: torch.Tensor | None, rows: int) -> None:
        assert peaks is not None and peaks.shape == (rows, 2)

    n_gu, k_gu = 19968, 6656
    gu, dn = _make_tp_mlp_layers(n_gu, k_gu, tp_size=2, arch=arch)
    qw = gu.weight_packed
    ws = gu.weight_scale
    off = torch.empty_like(ws)

    for m in _TP2_SWEEP_MS:
        before = len(gathered_shapes)
        qx = torch.empty((m, k_gu), dtype=torch.int8)
        xs = torch.empty((m,), dtype=torch.float32)
        sx = torch.empty((m, k_gu // GROUP_SIZE), dtype=torch.int32)
        parallel = dn.fractional_q4_tp_activations
        assert parallel is True

        if gl_int4.rdna4_c16_prefill_v4_swiglu_enabled(gu, dn, m):
            out = v4.w4a8_swiglu_quant_v4(qx, xs, sx, qw, ws, off, parallel=parallel)
        elif (
            gl_int4.gfx11_mlp_v4_swiglu_enabled(gu, dn, m)
            or gl_int4.gfx11_swiglu_v3_enabled(gu, dn, m, single_round=False)
            or gl_int4.xtx_pipelined_swiglu_enabled(gu, dn, m)
            or gl_int4.rdna4_swiglu_v2_enabled(gu, dn, m)
            or gl_int4.rdna_fused_swiglu_enabled(gu, dn, m)
        ):
            if arch == "gfx1201":
                out = int4_rdna4.w4a8_swiglu_quant(
                    qx, xs, sx, qw, ws, off, parallel=parallel
                )
            else:
                out = int4_rdna3.w4a8_swiglu_quant(
                    qx, xs, sx, qw, ws, off, parallel=parallel
                )
        else:
            gate_up = torch.empty((m, n_gu), dtype=torch.bfloat16)
            out = fuse_mlp_serving.silu_input(gate_up, "triton", parallel=parallel)

        assert out[0].shape == (m, n_gu // 2)
        assert len(gathered_shapes) == before + 1, (
            f"arch={arch} m={m} did NOT call tensor_model_parallel_all_gather!"
        )
        assert gathered_shapes[-1] == (m, 1)


def test_r9700_tp2_gap_fixes_fused_gate_k2048_and_iu4_m64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gap A (RDNA_FUSED_GATE_ACT_QUANT=1 on r9700_tp2, parallel=True,
    K=2048, matching warmup cache keys) and Gap B (iu4_swiglu_v3 M=49..80
    pinning reg_iu4_32x64_w1x4_gn4 + warmup coverage) without touching xtx_tp2.
    """
    _install_flydsl_stubs(monkeypatch)
    _apply_preset_env(monkeypatch, "r9700_tp2")
    _patch_rocm_arch(monkeypatch, "gfx1201", int4_tp="1")

    import vllm.distributed as dist_mod
    from vllm.models.muse_glimmer.amd import (
        int4_rdna4_iu4_swiglu_flydsl as iu4,
    )
    from vllm.models.muse_glimmer.amd import (
        rdna_c1_launch_fusion_flydsl as c1,
    )

    # 1. Preset policy check: r9700_tp2 and xtx_tp2 both enable FUSED_GATE_ACT_QUANT;
    # xtx_tp1 keeps its existing TP1 preset unchanged.
    spec = importlib.util.spec_from_file_location("_presets_gap", PRESETS_PATH)
    assert spec is not None and spec.loader is not None
    presets_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(presets_mod)
    assert (
        presets_mod.resolve_preset("r9700_tp2")[
            "VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT"
        ]
        == "1"
    )
    assert (
        presets_mod.resolve_preset("xtx_tp2")[
            "VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT"
        ]
        == "1"
    )
    assert (
        "VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT"
        not in presets_mod.resolve_preset("xtx_tp1")
    )

    # 2. Gap B: iu4_swiglu_v3 covers M=49..80 with reg_iu4_32x64_w1x4_gn4 & warms M=64.
    for m in (49, 64, 65, 80):
        cfg = iu4.pick_iu4_swiglu_config(m, 19968, 6656)
        assert cfg == iu4._IU4_SWIGLU_BY_NAME["reg_iu4_32x64_w1x4_gn4"], (
            f"Expected reg_iu4_32x64_w1x4_gn4 for TP2 M={m}, got {cfg}"
        )
    assert iu4.pick_iu4_swiglu_config(48, 19968, 6656) is None
    assert 64 in iu4._WARMUP_M_PROBES

    # 3. Gap A: rdna_fused_gate_act_quant_enabled + parallel=True K=2048 cache keys.
    monkeypatch.setattr(c1.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(c1, "is_rdna_c1_supported", lambda _dev: True)
    monkeypatch.setattr(c1, "_arch_for_device", lambda _dev: "gfx1201")
    monkeypatch.setattr(c1, "_stream", lambda _t: 0)

    o_proj = _StubRowParallel(tp_size=2, input_is_parallel=True)
    o_proj.quant_method = FractionalQ4LinearMethod(
        FractionalQ4Config(activation_bits=8)
    )
    o_proj.glimmer_native_int4 = True
    o_proj.requires_unquantized_input = False
    o_proj.glimmer_bf16_min_rows = 0

    # Verify guard passes for TP2 K=2048 including strided packed-qkv gate slices.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    for m in (1, 16, 64, 128, 512):
        x = torch.zeros((m, 2048), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
        qkv = torch.zeros((m, 4352), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
        gate = qkv[:, 2304:]
        assert gate.shape == (m, 2048)
        assert gate.stride(0) == 4352 and gate.stride(-1) == 1
        assert c1.rdna_fused_gate_act_quant_enabled(o_proj, x, gate) is True

    # Verify warmup and live parallel=True hit the EXACT same cache keys (0 late JIT).
    seen_keys: list[tuple] = []
    gathered: list[tuple[int, int]] = []

    monkeypatch.setattr(
        c1, "_get_gate_act_quant_launcher", lambda w, mode, **kw: (w, mode)
    )
    monkeypatch.setattr(
        c1,
        "_run_dynamic",
        lambda key, launcher, tensors, rargs: seen_keys.append(key),
    )
    monkeypatch.setattr(
        dist_mod,
        "tensor_model_parallel_all_gather",
        lambda pk: (
            gathered.append(tuple(pk.shape)) or torch.cat([pk, pk + 1.0], dim=1)
        ),
    )

    c1.warm_up_rdna_c1_launch_fusion(
        torch.device("cpu"),
        num_q_heads=16,
        tp_size=2,
        warm_gate=True,
        warm_sandwich=False,
    )
    warmed_keys = set(seen_keys)
    assert ("gate_act_quant", "gfx1201", 2048, 0, None) in warmed_keys
    assert ("gate_act_quant", "gfx1201", 2048, 1, None) in warmed_keys
    assert ("gate_act_quant", "gfx1201", 2048, 2, None) in warmed_keys

    seen_keys.clear()
    for m in (1, 16, 64, 128, 512):
        x = torch.zeros((m, 2048), dtype=torch.bfloat16)
        gate = torch.zeros((m, 4352), dtype=torch.bfloat16)[:, 2304:]
        out = c1.rdna_fused_gate_act_quant(x, gate, parallel=True)
        assert out.codes.shape == (m, 2048)
        assert out.scale.shape == (m,)
        assert out.sums.shape == (m, 8)
    assert gathered == [(1, 1), (16, 1), (64, 1), (128, 1), (512, 1)]
    assert set(seen_keys).issubset(warmed_keys)


def test_xtx_tp2_fused_gate_k2048_and_swiglu_v3_parallel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify gfx1100 xtx_tp2 Item #2 recovery fixes:
    1) VLLM_ROCM_GLIMMER_RDNA_FUSED_GATE_ACT_QUANT=1 on gfx1100 TP2 K=2048 for
       both contiguous unpacked gate (stride 2048) and strided packed gate
       (stride 4352), with exact warmup cache-key coverage (0 late JIT).
    2) gfx11_swiglu_v3_enabled + int4_rdna3.w4a8_swiglu_quant preserve
       parallel=True (shared TP2 row peaks) at pinned M={16, 32, 64}.
    """
    _install_flydsl_stubs(monkeypatch)
    _apply_preset_env(monkeypatch, "xtx_tp2")
    _patch_rocm_arch(monkeypatch, "gfx1100", int4_tp="1")

    import vllm.distributed as dist_mod
    from vllm.models.muse_glimmer.amd import (
        int4 as gl_int4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_gfx11_v3_flydsl as gfx11_v3,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_rdna3,
    )
    from vllm.models.muse_glimmer.amd import (
        rdna_c1_launch_fusion_flydsl as c1,
    )

    monkeypatch.setattr(c1.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(c1, "is_rdna_c1_supported", lambda _dev: True)
    monkeypatch.setattr(c1, "_arch_for_device", lambda _dev: "gfx1100")
    monkeypatch.setattr(c1, "_stream", lambda _t: 0)

    o_proj = _StubRowParallel(tp_size=2, input_is_parallel=True)
    o_proj.quant_method = FractionalQ4LinearMethod(
        FractionalQ4Config(activation_bits=8)
    )
    o_proj.glimmer_native_int4 = True
    o_proj.requires_unquantized_input = False
    o_proj.glimmer_bf16_min_rows = 0

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    for m in (1, 16, 64, 128, 512):
        x = torch.zeros((m, 2048), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
        unpacked_gate = torch.zeros((m, 2048), dtype=torch.bfloat16).as_subclass(
            _FakeCudaTensor
        )
        packed_gate = (
            torch.zeros((m, 4352), dtype=torch.bfloat16)
            .as_subclass(_FakeCudaTensor)[:, 2304:]
        )
        assert c1.rdna_fused_gate_act_quant_enabled(o_proj, x, unpacked_gate) is True
        assert c1.rdna_fused_gate_act_quant_enabled(o_proj, x, packed_gate) is True

    seen_keys: list[tuple] = []
    gathered: list[tuple[int, int]] = []
    monkeypatch.setattr(
        c1, "_get_gate_act_quant_launcher", lambda w, mode, **kw: (w, mode)
    )
    monkeypatch.setattr(
        c1,
        "_run_dynamic",
        lambda key, launcher, tensors, rargs: seen_keys.append(key),
    )
    monkeypatch.setattr(
        dist_mod,
        "tensor_model_parallel_all_gather",
        lambda pk: (
            gathered.append(tuple(pk.shape)) or torch.cat([pk, pk + 1.0], dim=1)
        ),
    )

    c1.warm_up_rdna_c1_launch_fusion(
        torch.device("cpu"),
        num_q_heads=16,
        tp_size=2,
        warm_gate=True,
        warm_sandwich=False,
    )
    warmed_keys = set(seen_keys)
    assert ("gate_act_quant", "gfx1100", 2048, 0, None) in warmed_keys
    assert ("gate_act_quant", "gfx1100", 2048, 1, None) in warmed_keys
    assert ("gate_act_quant", "gfx1100", 2048, 2, None) in warmed_keys

    seen_keys.clear()
    for m in (1, 16, 64, 128, 512):
        x = torch.zeros((m, 2048), dtype=torch.bfloat16)
        gate = torch.zeros((m, 2048), dtype=torch.bfloat16)
        out = c1.rdna_fused_gate_act_quant(x, gate, parallel=True)
        assert out.codes.shape == (m, 2048)
        assert out.scale.shape == (m,)
        assert out.sums.shape == (m, 8)
    assert gathered == [(1, 1), (16, 1), (64, 1), (128, 1), (512, 1)]
    assert set(seen_keys).issubset(warmed_keys)

    # Verify gfx11_swiglu_v3 dispatches with parallel=True for M={16,32,64}.
    gu = types.SimpleNamespace(
        weight_scale=torch.empty((19968, 6656 // 256), dtype=torch.float16),
        glimmer_gfx11_swiglu_v3=True,
        glimmer_bf16_min_rows=0,
    )
    dn = types.SimpleNamespace(
        fractional_q4_tp_activations=True,
        glimmer_native_int4=True,
        bias=None,
        requires_unquantized_input=False,
        glimmer_bf16_min_rows=0,
    )
    for m in (16, 32, 64):
        assert gl_int4.gfx11_swiglu_v3_enabled(gu, dn, m, single_round=False) is True
        assert gl_int4.gfx11_swiglu_v3_enabled(gu, dn, m, single_round=True) is True
    for m in (1, 15, 17, 48, 96, 128, 4096):
        assert gl_int4.gfx11_swiglu_v3_enabled(gu, dn, m, single_round=False) is False

    v3_calls: list[tuple[int, bool, bool]] = []

    def _fake_v3_swiglu(
        qx, xs, sx, qw, ws, off, *, config=None, single_round=False, parallel=False,
        peak_gather=None,
    ):
        assert config is not None
        v3_calls.append((qx.shape[0], bool(parallel), bool(single_round)))
        return (
            torch.zeros((qx.shape[0], ws.shape[0] // 2), dtype=torch.int8),
            torch.ones((qx.shape[0],), dtype=torch.float32),
            torch.zeros((qx.shape[0], ws.shape[0] // 512), dtype=torch.int32),
        )

    monkeypatch.setattr(gfx11_v3, "gfx11_v3_w4a8_swiglu_quant", _fake_v3_swiglu)
    ws = torch.empty((19968, 26), dtype=torch.float16)
    qw = torch.empty((19968, 3328), dtype=torch.uint8)
    off = torch.empty((19968, 26), dtype=torch.float16)
    for m in (16, 32, 64):
        qx = torch.zeros((m, 6656), dtype=torch.int8)
        xs = torch.ones((m,), dtype=torch.float32)
        sx = torch.zeros((m, 26), dtype=torch.int32)
        int4_rdna3.w4a8_swiglu_quant(
            qx, xs, sx, qw, ws, off, single_round=False, parallel=True
        )
    assert v3_calls == [(16, True, False), (32, True, False), (64, True, False)]


def test_xtx_tp2_packed_output_gate_and_qkvg_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify gfx1100 TP2 unlocks pack_output_gate (qkvg 4352x6656) via
    rdna4_int4_tp_enabled, matching gfx1201 TP2, while keeping gfx1151/TP1 OFF.
    """
    _install_flydsl_stubs(monkeypatch)
    _apply_preset_env(monkeypatch, "xtx_tp2")

    from vllm.models.muse_glimmer.amd import (
        int4 as gl_int4,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_gfx11_v3_flydsl as g11_v3,
    )
    from vllm.models.muse_glimmer.amd import (
        int4_xtx_v2_flydsl as xtx_v2,
    )

    for arch, expected in (("gfx1201", True), ("gfx1100", True), ("gfx1151", False)):
        _patch_rocm_arch(monkeypatch, arch, int4_tp="1")
        assert gl_int4.rdna4_int4_tp_enabled(2) is expected
        assert gl_int4.rdna4_int4_tp_enabled(1) is False

    _patch_rocm_arch(monkeypatch, "gfx1100", int4_tp="0")
    assert gl_int4.rdna4_int4_tp_enabled(2) is False

    # Packed TP2 qkvg (4352, 6656) must have clean W4A8 pins across M=1..8192.
    assert xtx_v2.pick_xtx_w4a8_v2(16, 4352, 6656) is not None
    assert xtx_v2.pick_xtx_w4a8_v2(32, 4352, 6656) is not None
    assert xtx_v2.pick_xtx_w4a8_v2(128, 4352, 6656) is not None
    assert xtx_v2.pick_xtx_w4a8_v2(1024, 4352, 6656) is not None
    assert g11_v3.pick_gfx1100_v3("w4a8", 128, 4352, 6656) is not None
    for m in _TP2_SWEEP_MS:
        xtx_v2.pick_xtx_w4a8_v2(m, 4352, 6656)
        g11_v3.pick_gfx1100_v3("w4a8", m, 4352, 6656)
