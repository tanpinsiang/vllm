# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the AMD Qwen4Exp hyper-connection kernels."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.utils import opcheck
from vllm._aiter_ops import rocm_aiter_ops
from vllm.models.qwen4_exp.amd import hyperconnection  # noqa: F401
from vllm.models.qwen4_exp.amd.ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from vllm.models.qwen4_exp.amd.ops.hc_rdna4 import HC_RDNA4_MAX_TOKENS
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.rocm_octave_attn import _on_rdna4

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or not HAS_TRITON,
    reason="AMD HC kernels require ROCm and Triton",
)

HC = 4
EPS = 1e-6
NUM_TOKENS = [1, 17, 2048]


@dataclass(frozen=True)
class Shape:
    hidden: int
    lora_rank: int

    @property
    def hyper(self) -> int:
        return HC * self.hidden

    @property
    def down_n(self) -> int:
        # merged down+inject weight, 16-row padded
        return self.lora_rank + HC + (-(self.lora_rank + HC)) % 16


# (hidden_size, hc_lowrank) of Qwen4Exp and Qwen4MoE.
SHAPES = [Shape(2560, 320), Shape(2048, 256)]


@pytest.fixture(params=SHAPES, ids=lambda s: f"h{s.hidden}")
def shape(request: pytest.FixtureRequest) -> Shape:
    return request.param


def _norm_size(shape: Shape, per_branch: bool) -> int:
    # A [hidden] norm weight is shared by all streams; a [HC * hidden] one is per
    # branch (hc_per_branch_norm).
    return shape.hyper if per_branch else shape.hidden


def _randn(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


def _injection(shape: Shape, num_tokens: int) -> torch.Tensor:
    # A column slice of the merged down+inject output, as in the model.
    down = _randn(num_tokens, shape.down_n)
    return down[:, shape.lora_rank : shape.lora_rank + HC]


def _ref_grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hidden = x.shape[-1] // HC
    grouped = x.float().unflatten(-1, (HC, hidden))
    variance = grouped.square().mean(-1, keepdim=True)
    normed = grouped * torch.rsqrt(variance + EPS)
    weight = weight.float().reshape(-1, hidden)
    return (normed * (1.0 + weight)).flatten(-2).to(torch.bfloat16)


def _ref_hc_combine(
    residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor
) -> torch.Tensor:
    injection_weight = 2.0 * torch.sigmoid(injection.float() / HC)
    expected = residual.float().unflatten(-1, (HC, block_output.shape[-1]))
    expected = expected + block_output.float().unsqueeze(
        -2
    ) * injection_weight.unsqueeze(-1)
    return expected.flatten(-2).to(torch.bfloat16)


@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_grouped_gemma_rmsnorm(shape: Shape, num_tokens: int, per_branch: bool) -> None:
    set_random_seed(0)
    x = _randn(num_tokens, shape.hyper)
    weight = _randn(_norm_size(shape, per_branch))

    actual = grouped_gemma_rmsnorm(x, weight, EPS, HC)

    torch.testing.assert_close(actual, _ref_grouped_gemma_rmsnorm(x, weight))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_silu(shape: Shape, num_tokens: int) -> None:
    # lowrank is a column slice of the merged down+inject output, as in the model.
    set_random_seed(0)
    lowrank = _randn(num_tokens, shape.down_n)[:, : shape.lora_rank]

    actual = hc_silu(lowrank, HC)

    expected = F.silu(lowrank.float() / HC).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_gate_mix(shape: Shape, num_tokens: int) -> None:
    set_random_seed(0)
    x = _randn(num_tokens, shape.hyper)
    gate = _randn(num_tokens, shape.hyper)

    actual = hc_gate_mix(x, gate, HC)
    expected = (
        torch.sigmoid(gate.float().unflatten(-1, (HC, shape.hidden)))
        * x.float().unflatten(-1, (HC, shape.hidden))
    ).mean(-2)

    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_combine(shape: Shape, num_tokens: int) -> None:
    set_random_seed(0)
    block_output = _randn(num_tokens, shape.hidden)
    residual = _randn(num_tokens, shape.hyper)
    injection = _injection(shape, num_tokens)

    actual = hc_combine(residual, block_output, injection, HC)

    torch.testing.assert_close(
        actual, _ref_hc_combine(residual, block_output, injection)
    )


@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_combine_norm(shape: Shape, num_tokens: int, per_branch: bool) -> None:
    set_random_seed(0)
    block_output = _randn(num_tokens, shape.hidden)
    residual = _randn(num_tokens, shape.hyper)
    injection = _injection(shape, num_tokens)
    weight = _randn(_norm_size(shape, per_branch))

    actual, actual_norm = hc_combine_norm(
        residual, block_output, injection, weight, EPS, HC
    )

    expected = _ref_hc_combine(residual, block_output, injection)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual_norm, _ref_grouped_gemma_rmsnorm(expected, weight)
    )


@pytest.fixture
def aiter_enabled(monkeypatch: pytest.MonkeyPatch):
    # CI does not set VLLM_ROCM_USE_AITER, which gates the two-stage kernels.
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _assert_combine_and_mix_close(
    actual: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
) -> None:
    actual_out, actual_input, actual_injection = actual
    hidden, lora_rank = block_output.shape[-1], w_up.shape[-1]
    expected = _ref_hc_combine(residual, block_output, injection)
    xn = _ref_grouped_gemma_rmsnorm(expected, norm_weight).float()
    down = xn @ w_down_inject.float().T
    gate = F.silu(down[:, :lora_rank] / HC) @ w_up.float().T
    expected_input = (
        torch.sigmoid(gate.unflatten(-1, (HC, hidden))) * xn.unflatten(-1, (HC, hidden))
    ).mean(-2)
    torch.testing.assert_close(actual_out, expected)
    torch.testing.assert_close(
        actual_input, expected_input.to(torch.bfloat16), atol=3e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        actual_injection,
        down[:, lora_rank : lora_rank + HC].to(torch.bfloat16),
        atol=3e-2,
        rtol=2e-2,
    )


# Up to the cutoff (4) the op runs the two-stage skinny decode kernels; 5, 8 and
# 64 run the Triton chain.
@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 8, 64])
def test_hc_two_stage_combine_and_mix(
    aiter_enabled: None, shape: Shape, num_tokens: int, per_branch: bool
) -> None:
    if not rocm_aiter_ops.is_hc_two_stage_enabled():
        pytest.skip("AITER FlyDSL two-stage HC kernels are not supported here")
    set_random_seed(0)
    residual = _randn(num_tokens, shape.hyper)
    block_output = _randn(num_tokens, shape.hidden)
    injection = _injection(shape, num_tokens)
    norm_weight = _randn(_norm_size(shape, per_branch))
    w_down_inject = _randn(shape.down_n, shape.hyper) / shape.hyper**0.5
    w_up = _randn(shape.hyper, shape.lora_rank) / shape.lora_rank**0.5
    w_down_inject_folded = rocm_aiter_ops.hc_fold_norm_weight(
        w_down_inject, norm_weight, HC
    )
    max_tokens = rocm_aiter_ops.hc_two_stage_max_tokens(
        shape.hyper, shape.down_n, HC, shape.lora_rank
    )
    assert max_tokens == rocm_aiter_ops._HC_TWO_STAGE_MAX_TOKENS
    args = (
        residual,
        block_output,
        injection,
        norm_weight,
        w_down_inject,
        w_down_inject_folded,
        w_up,
        EPS,
        HC,
        shape.lora_rank,
        max_tokens,
    )
    op = torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix

    _assert_combine_and_mix_close(
        op(*args), residual, block_output, injection, norm_weight, w_down_inject, w_up
    )
    if num_tokens in (2, 5):
        opcheck(op, args)


# Covers the module wiring: the norm fold in process_weights_after_loading and
# the dispatch to the two-stage kernels at 1-4 tokens only.
@pytest.mark.parametrize("hc_per_branch_norm", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 4, 8])
def test_gated_residual_combine_and_mix(
    dist_init,
    aiter_enabled: None,
    monkeypatch: pytest.MonkeyPatch,
    shape: Shape,
    num_tokens: int,
    hc_per_branch_norm: bool,
) -> None:
    if not rocm_aiter_ops.is_hc_two_stage_enabled():
        pytest.skip("AITER FlyDSL two-stage HC kernels are not supported here")
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=shape.hidden,
        hc_lowrank=shape.lora_rank,
        rms_norm_eps=EPS,
        hc_per_branch_norm=hc_per_branch_norm,
    )
    with torch.device("cuda"):
        module = hyperconnection.GatedResidual(config)
    max_tokens = rocm_aiter_ops._HC_TWO_STAGE_MAX_TOKENS
    assert module.hc_two_stage_max_tokens == max_tokens

    set_random_seed(0)
    norm_weight = module.hc_norm.weight
    w_down_inject = module.input_mix_weight_down_block_inject.weight
    w_up = module.input_mix_weight_up.weight
    with torch.no_grad():
        norm_weight.copy_(_randn(norm_weight.numel()))
        w_down_inject.copy_(_randn(shape.down_n, shape.hyper) / shape.hyper**0.5)
        # Checkpoints leave the 16-row alignment padding zero.
        w_down_inject[shape.lora_rank + HC :] = 0
        w_up.copy_(_randn(shape.hyper, shape.lora_rank) / shape.lora_rank**0.5)
    module.process_weights_after_loading()

    calls: list[int] = []
    two_stage = rocm_aiter_ops.hc_two_stage_combine_and_mix

    def spy(**kwargs):
        calls.append(kwargs["residual"].shape[0])
        return two_stage(**kwargs)

    monkeypatch.setattr(rocm_aiter_ops, "hc_two_stage_combine_and_mix", spy)

    residual = _randn(num_tokens, shape.hyper)
    block_output = _randn(num_tokens, shape.hidden)
    injection = _injection(shape, num_tokens)
    with torch.no_grad():
        actual = module.combine_and_mix(residual, block_output, injection)

    assert calls == ([num_tokens] if num_tokens <= max_tokens else [])
    _assert_combine_and_mix_close(
        actual, residual, block_output, injection, norm_weight, w_down_inject, w_up
    )

    # A LoRA wrapper around a projection must keep the module chain, so its
    # delta is applied.
    class Wrapped(torch.nn.Module):
        def __init__(self, base: torch.nn.Module) -> None:
            super().__init__()
            self.base = base

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x)

    module.input_mix_weight_up = Wrapped(module.input_mix_weight_up)
    calls.clear()
    with torch.no_grad():
        actual = module.combine_and_mix(residual, block_output, injection)
    assert calls == []
    _assert_combine_and_mix_close(
        actual, residual, block_output, injection, norm_weight, w_down_inject, w_up
    )


def test_gated_residual_two_stage_needs_bf16(
    dist_init, aiter_enabled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not rocm_aiter_ops.is_hc_two_stage_enabled():
        pytest.skip("AITER FlyDSL two-stage HC kernels are not supported here")
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float16))
    monkeypatch.setattr(hyperconnection, "get_current_vllm_config", lambda: vllm_config)
    config = HyperConnectionConfig(
        hc_count=HC, hidden_size=2560, hc_lowrank=320, rms_norm_eps=EPS
    )
    with torch.device("cuda"):
        module = hyperconnection.GatedResidual(config)
    assert module.hc_two_stage_max_tokens == 0


rdna4_only = pytest.mark.skipif(
    not _on_rdna4(), reason="the fused HC kernels run on RDNA4"
)


def _ref_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 site math on the bf16 inputs: state, block input, down projection."""
    hidden, lora_rank = residual.shape[-1] // HC, w_up.shape[-1]
    state = residual
    if block_output is not None:
        assert injection is not None
        state = _ref_hc_combine(residual, block_output, injection)
    xn = _ref_grouped_gemma_rmsnorm(state, norm_weight).float()
    down = xn @ w_down.float().T
    gate = F.silu(down[:, :lora_rank] / HC) @ w_up.float().T
    block_input = (
        torch.sigmoid(gate.unflatten(-1, (HC, hidden))) * xn.unflatten(-1, (HC, hidden))
    ).mean(-2)
    return state, block_input, down


def _unfused_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel chain GatedResidual runs without the fused RDNA4 op."""
    lora_rank = w_up.shape[-1]
    if block_output is None:
        state = residual
        xn = grouped_gemma_rmsnorm(residual, norm_weight, EPS, HC)
    else:
        assert injection is not None
        state, xn = hc_combine_norm(
            residual, block_output, injection, norm_weight, EPS, HC
        )
    down = torch.ops.vllm.rocm_unquantized_gemm(xn, w_down, None)
    gate = torch.ops.vllm.rocm_unquantized_gemm(
        hc_silu(down[:, :lora_rank], HC), w_up, None
    )
    return state, hc_gate_mix(xn, gate, HC), down


# Up to HC_RDNA4_MAX_TOKENS the op runs the two fused kernels; above, the chain.
# The fused kernels round the normalized input before the rrms scale instead of
# after it, so they agree with the chain to bf16 rounding, not bit for bit.
@rdna4_only
@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("combine", [True, False], ids=["combine", "mix"])
@pytest.mark.parametrize("inject", [True, False], ids=["inject", "final"])
@pytest.mark.parametrize(
    "num_tokens", [1, 3, 4, 8, 16, 17, HC_RDNA4_MAX_TOKENS, HC_RDNA4_MAX_TOKENS + 1]
)
def test_hc_rdna4_combine_and_mix(
    workspace_init, num_tokens: int, combine: bool, inject: bool, per_branch: bool
) -> None:
    shape = Shape(2048, 256)
    lora_rank = shape.lora_rank
    down_rows = shape.down_n if inject else lora_rank
    set_random_seed(0)
    residual = _randn(num_tokens, shape.hyper)
    block_output = _randn(num_tokens, shape.hidden) if combine else None
    injection = _injection(shape, num_tokens) if combine else None
    norm_weight = _randn(_norm_size(shape, per_branch))
    w_down = _randn(down_rows, shape.hyper) / shape.hyper**0.5
    w_down[lora_rank + HC :] = 0
    w_up = _randn(shape.hyper, lora_rank) / lora_rank**0.5
    args = (residual, block_output, injection, norm_weight, w_down, w_up)
    op = torch.ops.vllm.qwen4_exp_hc_rdna4_combine_and_mix

    # A call on other inputs first: every call must leave its counters at zero.
    op(_randn(*residual.shape), *args[1:], EPS, HC, lora_rank)
    out, block_input, injection_out = op(*args, EPS, HC, lora_rank)

    num_inject = HC if inject else 0
    # Both paths hand the injection out as a column slice of [tokens, rows].
    assert injection_out.shape == (num_tokens, num_inject)
    assert injection_out.stride() == (down_rows, 1)
    exp_state, exp_input, exp_down = _unfused_mix(*args)
    exp_injection = exp_down[:, lora_rank : lora_rank + num_inject]
    if combine:
        torch.testing.assert_close(out, exp_state, atol=0, rtol=0)
    else:
        assert out.numel() == 0
    if num_tokens > HC_RDNA4_MAX_TOKENS:
        torch.testing.assert_close(block_input, exp_input, atol=0, rtol=0)
        torch.testing.assert_close(injection_out, exp_injection, atol=0, rtol=0)
    else:
        # Both differ from the chain by at most one bf16 step.
        torch.testing.assert_close(block_input, exp_input, atol=8e-3, rtol=8e-3)
        torch.testing.assert_close(injection_out, exp_injection, atol=1e-2, rtol=8e-3)

    # The fused block input is about as close to the fp32 math as the chain's.
    _, ref_input, ref_down = _ref_mix(*args)
    fused_err = (block_input.float() - ref_input).abs().mean()
    chain_err = (exp_input.float() - ref_input).abs().mean()
    assert fused_err <= 1.25 * chain_err + 1e-4
    torch.testing.assert_close(
        injection_out.float(),
        ref_down[:, lora_rank : lora_rank + num_inject],
        atol=3e-2,
        rtol=2e-2,
    )
    if num_tokens in (3, HC_RDNA4_MAX_TOKENS + 1):
        opcheck(op, (*args, EPS, HC, lora_rank))


# Module wiring: on RDNA4, mix and combine_and_mix, with and without inject rows,
# take the fused op; batch invariance, LoRA and other shapes keep the chain.
@rdna4_only
@pytest.mark.parametrize("mode", ["fused", "batch_invariant", "lora", "shape"])
@pytest.mark.parametrize("use_combine", [True, False])
def test_gated_residual_rdna4(
    dist_init,
    workspace_init,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    use_combine: bool,
) -> None:
    from vllm.config import LoRAConfig, VllmConfig, set_current_vllm_config
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

    shape = Shape(2560, 320) if mode == "shape" else Shape(2048, 256)
    if mode == "batch_invariant":
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    vllm_config = VllmConfig()
    if mode == "lora":
        # Set after construction: validating a LoRA config needs a model config.
        vllm_config.lora_config = LoRAConfig()
    config = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=shape.hidden,
        hc_lowrank=shape.lora_rank,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    with set_current_vllm_config(vllm_config), torch.device("cuda"):
        module = hyperconnection.GatedResidual(config, use_combine=use_combine)
    assert module.use_hc_rdna4 == (mode == "fused")
    if mode != "fused":
        return

    set_random_seed(0)
    w_down = (
        module.input_mix_weight_down_block_inject
        if use_combine
        else module.input_mix_weight_down
    ).weight
    w_up = module.input_mix_weight_up.weight
    with torch.no_grad():
        module.hc_norm.weight.copy_(_randn(shape.hyper))
        w_down.copy_(_randn(*w_down.shape) / shape.hyper**0.5)
        # Checkpoints leave the 16-row alignment padding zero.
        w_down[shape.lora_rank + HC :] = 0
        w_up.copy_(_randn(shape.hyper, shape.lora_rank) / shape.lora_rank**0.5)
    module.process_weights_after_loading()

    calls: list[int] = []
    fused_mix = hyperconnection.hc_rdna4_mix

    def spy(residual, *args):
        calls.append(residual.shape[0])
        return fused_mix(residual, *args)

    monkeypatch.setattr(hyperconnection, "hc_rdna4_mix", spy)

    num_tokens = 4
    residual = _randn(num_tokens, shape.hyper)
    block_output = _randn(num_tokens, shape.hidden)
    injection = _injection(shape, num_tokens)
    norm_weight = module.hc_norm.weight
    with torch.no_grad():
        mixed = module.combine_and_mix(residual, block_output, injection)
        plain = module.mix(residual)
    assert calls == [num_tokens] * 2

    for (state, block_input, injection_out), combine in ((mixed, True), (plain, False)):
        ref_state, ref_input, ref_down = _ref_mix(
            residual,
            block_output if combine else None,
            injection if combine else None,
            norm_weight,
            w_down,
            w_up,
        )
        torch.testing.assert_close(state, ref_state.to(torch.bfloat16))
        torch.testing.assert_close(
            block_input, ref_input.to(torch.bfloat16), atol=3e-2, rtol=2e-2
        )
        if use_combine:
            assert injection_out is not None
            torch.testing.assert_close(
                injection_out,
                ref_down[:, shape.lora_rank : shape.lora_rank + HC].to(torch.bfloat16),
                atol=3e-2,
                rtol=2e-2,
            )
        else:
            assert injection_out is None
