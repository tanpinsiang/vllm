# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`RDNA4Mxfp4W4A4Experts`, its `moe_mxfp4_decode_rdna4` decode kernel and its
FlyDSL prefill kernels against the OCP MX emulation experts they replace on
RDNA4.

On W4A4 MXFP4 layers the kernels must return the emulation's output bit for
bit. Both GEMMs multiply E2M1 values under power-of-two scales; with weight
scales in [2^-7, 2^-4] and these activations their sums fit in fp32's 24-bit
significand, so the order of summation does not change them, and what remains
are the bf16 and MXFP4 roundings the kernels reproduce. Where the sums do
round, the prefill kernels are checked against an exact model of their
summation order.
"""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
    OCP_MXQuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe_config import (
    GemmPipeline,
    exact_down_config,
    recommended_prefill_config,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    backend_to_kernel_cls,
)
from vllm.platforms import current_platform


def _on_rdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_rdna4

    return on_rdna4()


rdna4_only = pytest.mark.skipif(not _on_rdna4(), reason="Requires gfx1200/gfx1201")


def test_emulation_backend_lists_rdna4_experts_on_rdna4_only():
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )

    expected = [OCP_MXQuantizationEmulationTritonExperts]
    if _on_rdna4():
        expected.insert(0, RDNA4Mxfp4W4A4Experts)
    assert backend_to_kernel_cls(Mxfp4MoeBackend.EMULATION) == expected
    assert RDNA4Mxfp4W4A4Experts._supports_current_device() == _on_rdna4()


@rdna4_only
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_batch_invariant_mode_selects_the_emulation(
    batch_invariant, monkeypatch, default_vllm_config
):
    """The class switches kernels at 64 tokens, so its output depends on the
    batch size; VLLM_BATCH_INVARIANT=1 must select the emulation experts."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_mxfp4_moe_backend,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Dynamic,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    moe_config = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=256, intermediate_size=128
    )
    _, experts_cls = select_mxfp4_moe_backend(moe_config, activation_key=kMxfp4Dynamic)
    if batch_invariant:
        assert experts_cls is OCP_MXQuantizationEmulationTritonExperts
    else:
        assert experts_cls is RDNA4Mxfp4W4A4Experts


@pytest.mark.parametrize(
    ("shape", "tokens", "proof", "use_merged_gate"),
    [
        ((208, 3328, 576, 7), 8191, True, False),
        ((208, 3328, 576, 7), 8192, True, True),
        ((208, 3328, 576, 7), 8192, False, False),
        ((96, 2816, 512, 5), 9830, True, False),
        ((96, 2816, 512, 5), 9831, True, True),
        ((120, 3072, 512, 4), 15359, True, False),
        ((120, 3072, 512, 4), 15360, True, True),
        ((224, 3328, 512, 4), 14336, True, False),
    ],
)
def test_early_shared_gate_requires_routed_density(
    shape, tokens, proof, use_merged_gate
):
    experts, hidden, intermediate, top_k = shape
    config = recommended_prefill_config(
        rows=tokens,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=top_k,
        folded_weights=True,
        whole_k_gate_available=proof,
        whole_k_down_available=True,
    )
    assert (config.gate_up_pipeline.gate_hybrid_row_panels == 4) == use_merged_gate


@pytest.mark.parametrize(
    ("tokens", "proof", "use_exact_down"),
    [(7606, True, False), (7607, True, True), (7607, False, False)],
)
def test_earlier_odd_down_requires_prepared_proof(tokens, proof, use_exact_down):
    config = recommended_prefill_config(
        rows=tokens,
        hidden=3328,
        intermediate=576,
        experts=208,
        top_k=7,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=proof,
    )
    assert config.down_pipeline.scale_only_exact_down == use_exact_down


@pytest.mark.parametrize(
    ("tokens", "proof", "use_exact_down"),
    [(9557, True, False), (9558, True, True), (9558, False, False)],
)
def test_earlier_aligned_down_checks_routed_density(tokens, proof, use_exact_down):
    config = recommended_prefill_config(
        rows=tokens,
        hidden=3328,
        intermediate=512,
        experts=224,
        top_k=6,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=proof,
    )
    assert config.down_pipeline.scale_only_exact_down == use_exact_down


@pytest.mark.parametrize(
    ("intermediate", "tokens", "proof", "use_merged_gate"),
    [
        (512, 16384, True, False),
        (512, 16385, True, True),
        (512, 32769, True, True),
        (512, 65535, True, True),
        (512, 65536, True, False),
        (256, 8191, True, False),
        (256, 8192, True, True),
        (256, 16384, True, True),
        (256, 16385, True, True),
        (256, 32768, True, True),
        (256, 32769, True, True),
        (256, 65535, True, True),
        (256, 65536, True, False),
        (256, 8192, False, False),
    ],
)
def test_checkpoint_merged_gate_windows(intermediate, tokens, proof, use_merged_gate):
    config = recommended_prefill_config(
        rows=tokens,
        hidden=2048,
        intermediate=intermediate,
        experts=256,
        top_k=8,
        folded_weights=True,
        whole_k_gate_available=proof,
        whole_k_down_available=True,
    )
    assert (config.gate_up_pipeline.gate_hybrid_row_panels == 4) == use_merged_gate
    min_row_panels = 0
    if use_merged_gate and intermediate == 512:
        min_row_panels = 2
    elif use_merged_gate and tokens <= 16384:
        min_row_panels = 1
    assert config.gate_up_pipeline.gate_adaptive_row_panels == min_row_panels
    assert config.down_pipeline.scale_only_exact_down == (
        intermediate == 512 and 8192 <= tokens <= 65535
    )


@pytest.mark.parametrize(
    ("tokens", "proof", "adaptive"),
    [(8191, True, 0), (8192, True, 1), (8192, False, 0), (16385, True, 0)],
)
def test_adaptive_gate_tail_window(tokens, proof, adaptive):
    config = recommended_prefill_config(
        rows=tokens,
        hidden=3328,
        intermediate=576,
        experts=208,
        top_k=7,
        folded_weights=True,
        whole_k_gate_available=proof,
        whole_k_down_available=True,
    )
    assert config.gate_up_pipeline.gate_adaptive_row_panels == adaptive


@pytest.mark.parametrize(
    ("experts", "hidden", "intermediate", "tokens", "proof", "use_exact_down"),
    [
        (168, 2816, 640, 6143, True, False),
        (168, 2816, 640, 6144, True, True),
        (208, 3072, 512, 7607, True, True),
        (208, 3072, 512, 7607, False, False),
    ],
)
def test_earlier_aligned_down_requires_density_and_proof(
    experts, hidden, intermediate, tokens, proof, use_exact_down
):
    config = recommended_prefill_config(
        rows=tokens,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=7,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=proof,
    )
    assert config.down_pipeline.scale_only_exact_down == use_exact_down


@pytest.mark.parametrize(
    ("tokens", "proof", "merged", "adaptive"),
    [
        (5119, True, False, 0),
        (5120, False, False, 0),
        (5120, True, True, 1),
        (10239, True, True, 1),
        (10240, True, True, 1),
        (16384, True, True, 1),
        (16385, True, True, 0),
        (32768, True, True, 0),
        (32769, True, False, 0),
    ],
)
def test_wide_merged_gate_window(tokens, proof, merged, adaptive):
    config = recommended_prefill_config(
        rows=tokens,
        hidden=4608,
        intermediate=768,
        experts=320,
        top_k=8,
        folded_weights=True,
        whole_k_gate_available=proof,
    )
    gate = config.gate_up_pipeline
    assert (gate.gate_hybrid_row_panels == 4) == merged
    assert gate.gate_adaptive_row_panels == adaptive
    assert (config.down_waves or config.waves) == 4


@pytest.mark.parametrize(
    ("tokens", "proof", "enabled"),
    [
        (4095, True, False),
        (4096, True, True),
        (4096, False, False),
        (8191, True, True),
    ],
)
def test_wide_exact_down_window(tokens, proof, enabled):
    config = recommended_prefill_config(
        rows=tokens,
        hidden=4096,
        intermediate=640,
        experts=256,
        top_k=8,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=proof,
    )
    assert config.down_pipeline.scale_only_exact_down == enabled
    if enabled:
        assert config.down_tile_m == 64
        assert config.down_tile_n == 128
        assert config.down_group_tiles == 4


def test_wide_odd_exact_down_uses_the_short_k_stage():
    shape = dict(
        hidden=4352,
        intermediate=832,
        experts=240,
        top_k=7,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=True,
    )
    for rows in (3072, 4388):
        policy = recommended_prefill_config(rows=rows, **shape)
        assert not policy.down_pipeline.scale_only_exact_down

    config = recommended_prefill_config(rows=4389, **shape)
    assert config.down_pipeline.scale_only_exact_down
    assert config.down_pipeline.cooperative_down_weight_columns == 8
    assert config.down_tile_m == 64
    assert config.down_tile_n == 128
    assert config.down_tail_tiles(4352) == 2


def test_wider_exact_down_keeps_the_fallback_column_groups():
    shape = dict(
        hidden=4352,
        intermediate=832,
        experts=240,
        top_k=7,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=True,
    )
    assert not recommended_prefill_config(rows=8777, **shape).widen_exact_down
    config = recommended_prefill_config(rows=8778, **shape)
    assert config.widen_exact_down
    exact = exact_down_config(config, 4352)
    assert config.down_tile_n == 128 and exact.down_tile_n == 256
    assert config.down_tile_m == exact.down_tile_m == 64
    assert config.down_groups(4352) == exact.down_groups(4352) == 9
    assert config.down_tail_tiles(4352) == exact.down_tail_tiles(4352) == 2
    assert config.down_tail_tile_n == exact.down_tail_tile_n == 128


@pytest.mark.parametrize(
    ("hidden", "intermediate", "proof", "wide_down"),
    [
        (3840, 896, True, True),
        (3968, 704, True, True),
        (3968, 704, False, False),
        (3968, 768, True, True),
        (3968, 640, True, False),
    ],
)
def test_long_wide_down_window(hidden, intermediate, proof, wide_down):
    config = recommended_prefill_config(
        rows=32769,
        hidden=hidden,
        intermediate=intermediate,
        experts=192,
        top_k=6,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=proof,
    )
    assert config.down_pipeline.scale_only_exact_down == wide_down


@pytest.mark.parametrize(
    (
        "experts",
        "hidden",
        "intermediate",
        "top_k",
        "proof",
        "merged",
        "exact_down",
        "down_waves",
    ),
    [
        (192, 3968, 704, 6, True, True, True, 4),
        (240, 4352, 832, 7, True, True, True, 4),
        (208, 3840, 768, 6, True, True, True, 2),
        (192, 3968, 704, 6, False, False, True, 4),
        (241, 4352, 832, 7, True, False, False, 2),
    ],
)
def test_long_wide_gate_window(
    experts, hidden, intermediate, top_k, proof, merged, exact_down, down_waves
):
    config = recommended_prefill_config(
        rows=32769,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=top_k,
        folded_weights=True,
        whole_k_gate_available=proof,
        whole_k_down_available=True,
    )
    gate = config.gate_up_pipeline
    assert (gate.gate_hybrid_row_panels == 4) == merged
    assert gate.gate_adaptive_row_panels == 0
    assert config.down_pipeline.scale_only_exact_down == exact_down
    assert (config.down_waves or config.waves) == down_waves


@pytest.mark.parametrize(
    ("experts", "hidden", "intermediate", "top_k", "gate_tiles"),
    [
        (72, 2304, 576, 4, 4),
        (128, 3328, 640, 6, 8),
        (192, 3072, 576, 7, 8),
        (224, 3328, 640, 7, 8),
        (127, 3328, 640, 6, 1),
    ],
)
def test_dense_expert_long_prefill_window(
    experts, hidden, intermediate, top_k, gate_tiles
):
    config = recommended_prefill_config(
        rows=32769,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=top_k,
        folded_weights=True,
        whole_k_gate_available=True,
        whole_k_down_available=True,
    )
    assert config.gate_up_row_tiles == gate_tiles
    assert config.down_pipeline.scale_only_exact_down == (gate_tiles > 1)


def test_long_short_k_prefill_requires_projection_proofs():
    live_limit = (2**31 - 1) // (2 * 2112 * 4)
    for rows in (16385, 32769, 65535, 65536, live_limit, live_limit + 1):
        for proof in (False, True):
            config = recommended_prefill_config(
                rows=rows,
                hidden=2112,
                intermediate=448,
                experts=64,
                top_k=4,
                folded_weights=True,
                whole_k_gate_available=proof,
                whole_k_down_available=proof,
            )
            enabled = proof and rows <= live_limit
            assert config.gate_up_pipeline.guarded_gate == enabled
            assert config.down_pipeline.scale_only_exact_down == enabled


@pytest.mark.parametrize(
    ("experts", "hidden", "intermediate", "top_k", "first", "last", "groups"),
    [
        (32, 2688, 320, 3, 2048, 32768, 3),
        (48, 2560, 448, 4, 4096, 16384, 4),
        (56, 3072, 576, 5, 4096, 16384, 4),
    ],
)
def test_small_expert_exact_down_requires_folded_weights_and_measured_length(
    experts, hidden, intermediate, top_k, first, last, groups
):
    for rows in (first - 1, first, last, last + 1):
        for folded, proof in ((True, True), (True, False), (False, True)):
            config = recommended_prefill_config(
                rows=rows,
                hidden=hidden,
                intermediate=intermediate,
                experts=experts,
                top_k=top_k,
                folded_weights=folded,
                whole_k_gate_available=True,
                whole_k_down_available=proof,
            )
            exact = folded and proof and first <= rows <= last
            assert config.down_pipeline.scale_only_exact_down == exact
            if exact:
                assert (config.down_tile_m, config.down_tile_n) == (64, 128)
                assert config.down_group_tiles == groups


def _mxfp4_weights(E, rows, cols, gen):
    w = torch.randint(0, 256, (E, rows, cols // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(120, 124, (E, rows, cols // 32), dtype=torch.uint8, generator=gen)
    return w.cuda(), s.cuda()


@rdna4_only
def test_mixed_bf8_gate_requires_prepared_scale_flags():
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_config as policy,
    )
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_flydsl as flydsl,
    )

    scales = torch.full((2, 32, 12), 118, dtype=torch.uint8)
    scales[0, 0, 0] = 113
    scales[0, 0, 4] = 122
    scales[1, 0, 8] = 121
    flags = flydsl.bf8_gate_chunk_flags(scales)
    torch.testing.assert_close(
        flags, torch.tensor([[0, 0, 1], [1, 1, 1]], dtype=torch.int32)
    )
    scales[0, 0, 8] = 122
    assert flydsl.bf8_gate_chunk_flags(scales) is None

    shape = dict(rows=8192, hidden=3072, intermediate=640, experts=64, top_k=6)
    default = policy.recommended_prefill_config(**shape, folded_weights=False)
    prepared = policy.recommended_prefill_config(
        **shape,
        folded_weights=False,
        mixed_gate_weights=True,
        silu_lookup_available=True,
    )
    assert not default.gate_up_pipeline.bf8_weight_chunks
    assert prepared.gate_up_pipeline.bf8_weight_chunks
    assert prepared.gate_up_pipeline.silu_lookup


def _make_kernel(experts_cls, w4a4, E, s13, s2, top_k):
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
        ocp_mx_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        make_mxfp4_moe_kernel,
    )

    E_local, inter2, _ = s13.shape
    moe_config = FusedMoEConfig(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=s2.size(1),
        intermediate_size=inter2 // 2,
        num_local_experts=E_local,
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )
    # A fresh quant config per kernel: the experts null its weight scales.
    quant_config = (
        ocp_mx_moe_quant_config(
            "mxfp4", w1_scale=s13, w2_scale=s2, weight_dtype="mxfp4"
        )
        if w4a4
        else mxfp4_w4a16_moe_quant_config(w1_scale=s13, w2_scale=s2)
    )
    return make_mxfp4_moe_kernel(
        moe_quant_config=quant_config,
        moe_config=moe_config,
        mxfp4_backend=Mxfp4MoeBackend.EMULATION,
        experts_cls=experts_cls,
        routing_tables=None,
    )


def _apply(kernel, x, topk_w, topk_ids, w13, w2, expert_map, E):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return kernel.apply(
        hidden_states=x,
        w1=w13,
        w2=w2,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=E,
        expert_map=expert_map,
        apply_router_weight_on_input=False,
    )


def _run_moe(experts_cls, w4a4, x, topk_w, topk_ids, w13, s13, w2, s2, expert_map):
    from vllm.config import VllmConfig, set_current_vllm_config

    E = s13.size(0) if expert_map is None else expert_map.numel()
    with set_current_vllm_config(VllmConfig()):
        kernel = _make_kernel(experts_cls, w4a4, E, s13, s2, topk_ids.size(1))
        return _apply(kernel, x, topk_w, topk_ids, w13, w2, expert_map, E)


def _inputs(M, E, H, inter, top_k, routing, seed):
    gen = torch.Generator().manual_seed(seed)
    w13, s13 = _mxfp4_weights(E, 2 * inter, H, gen)
    w2, s2 = _mxfp4_weights(E, H, inter, gen)
    # Channels of different magnitudes, as in real activations.
    ch = torch.exp(0.5 * torch.randn(H, generator=gen))
    x = (torch.randn((M, H), generator=gen) * ch).to(torch.bfloat16).cuda()
    E_global = 2 * E if routing == "ep" else E
    logits = torch.randn((M, E_global), generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), top_k)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).cuda()
    topk_ids = topk_ids.cuda()
    expert_map = None
    if routing == "ep":
        expert_map = torch.full((E_global,), -1, dtype=torch.int32, device="cuda")
        expert_map[1::2] = torch.arange(E, dtype=torch.int32, device="cuda")
    if routing == "dup":
        # Every row names its first expert twice.
        topk_ids[:, 1] = topk_ids[:, 0]
    else:
        topk_ids = topk_ids.to(torch.int32)
    return x, topk_w, topk_ids, w13, s13, w2, s2, expert_map


def _spy_kernel(monkeypatch):
    calls = []
    kernel_op = torch.ops._rocm_C.moe_mxfp4_decode_rdna4

    def spy(*args):
        calls.append(args[1].size(0))
        return kernel_op(*args)

    monkeypatch.setattr(torch.ops._rocm_C, "moe_mxfp4_decode_rdna4", spy)
    return calls


def _spy_prefill(monkeypatch):
    from vllm.model_executor.layers.fused_moe.experts import rdna4_mxfp4_w4a4_moe_flydsl

    calls = []
    moe = rdna4_mxfp4_w4a4_moe_flydsl.mxfp4_moe

    def spy(*args, **kwargs):
        calls.append(args[0].size(0))
        return moe(*args, **kwargs)

    monkeypatch.setattr(rdna4_mxfp4_w4a4_moe_flydsl, "mxfp4_moe", spy)
    return calls


@rdna4_only
@pytest.mark.parametrize(
    "E,H,inter,top_k,routing",
    [
        # Qwen4-35B-A3B experts at TP 2, fewer of them.
        (64, 2048, 256, 8, "topk"),
        # Two 64-value slices per lane in both kernels.
        (32, 4096, 512, 8, "topk"),
        # Half the experts on another rank.
        (32, 2048, 256, 8, "ep"),
        # One slice per top-k slot; int64 ids naming an expert twice per row.
        (16, 1024, 64, 4, "dup"),
        # The same, with the prefill kernels above 64 tokens.
        (16, 1024, 128, 4, "dup"),
        # 32 slices per top-k slot.
        (16, 1024, 2048, 2, "topk"),
    ],
)
@pytest.mark.parametrize("M", [1, 2, 7, 16, 17, 33, 64, 65, 72, 80, 2491])
@torch.inference_mode()
def test_rdna4_mxfp4_experts_match_emulation(
    M, E, H, inter, top_k, routing, monkeypatch
):
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4_MXFP4_DECODE_MAX_TOKENS,
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.platforms.rocm import on_gfx1201
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(M, E, H, inter, top_k, routing, seed=M)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, True, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, True, *args)

    # gfx1201 can also launch the two-wave geometry with K64 chunks.
    h_tile, i_tile = (64, 64) if on_gfx1201() else (256, 128)
    prefill = H % h_tile == 0 and inter % i_tile == 0 and routing != "ep"
    decode = M <= RDNA4_MXFP4_DECODE_MAX_TOKENS
    assert calls == ([M] if decode else [])
    assert prefill_calls == ([M] if prefill and not decode else [])
    assert out.abs().amax() > 0
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@rdna4_only
@pytest.mark.parametrize("M", [1, 64, 65, 300])
@torch.inference_mode()
def test_rdna4_mxfp4_experts_keep_w4a16_on_emulation(M, monkeypatch):
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    args = _inputs(M, 64, 2048, 256, 8, "topk", seed=M)
    calls = _spy_kernel(monkeypatch)
    prefill_calls = _spy_prefill(monkeypatch)
    out = _run_moe(RDNA4Mxfp4W4A4Experts, False, *args)
    ref = _run_moe(OCP_MXQuantizationEmulationTritonExperts, False, *args)

    assert calls == prefill_calls == []
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@rdna4_only
@pytest.mark.parametrize(
    ("E", "H", "inter"),
    [
        pytest.param(64, 2048, 256, id="aligned"),
        pytest.param(16, 2816, 704, id="k64-down"),
    ],
)
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_in_cuda_graph_with_padding_rows(E, H, inter, monkeypatch):
    """A 72-token batch padded to an 80-row CUDA graph, replayed with new
    inputs: the real rows equal the emulation's whatever the padding rows hold
    (NaN here), and no replay sees the previous one's top-k arrival counts."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe import (
        RDNA4Mxfp4W4A4Experts,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    if inter % 128:
        from vllm.platforms.rocm import on_gfx1201

        if not on_gfx1201():
            pytest.skip("The K64 geometry is selected on gfx1201")
    init_workspace_manager(torch.accelerator.current_device_index())
    top_k, M, real = 8, 80, 72
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(M, E, H, inter, top_k, "topk", 0)
    prefill_calls = _spy_prefill(monkeypatch)
    with set_current_vllm_config(VllmConfig()):
        kernel = _make_kernel(RDNA4Mxfp4W4A4Experts, True, E, s13, s2, top_k)
        ref_kernel = _make_kernel(
            OCP_MXQuantizationEmulationTritonExperts, True, E, s13, s2, top_k
        )
        _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _apply(kernel, x, topk_w, topk_ids, w13, w2, None, E)
        for seed in (1, 2, 3):
            new = _inputs(M, E, H, inter, top_k, "topk", seed)
            for buf, val in zip((x, topk_w, topk_ids), new[:3]):
                buf.copy_(val)
            x[real:] = float("nan")
            graph.replay()
            ref = _apply(ref_kernel, x, topk_w, topk_ids, w13, w2, None, E)
            torch.testing.assert_close(out[:real], ref[:real], atol=0, rtol=0)
    assert prefill_calls == [M, M]


E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


@rdna4_only
@pytest.mark.parametrize("whole_k", [False, True])
@torch.inference_mode()
def test_transient_gate_expansion_reuses_workspace_during_graph_replay(whole_k):
    from dataclasses import replace

    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_config as prefill_config,
    )
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_flydsl as fly,
    )

    M, E, H, inter, top_k = 257, 8, 512, 128, 4
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(
        M, E, H, inter, top_k, "topk", 31
    )
    references = fly.w_fold_ref(s13), fly.w_fold_ref(s2)
    norm_limit = fly.whole_k_activation_limit(s13) if whole_k else None
    config = prefill_config.PrefillConfig(
        waves=2,
        lds_layout="swizzled",
        gate_up_pipeline=GemmPipeline(transpose_output=True),
    )
    expanded = replace(
        config,
        gate_up_pipeline=replace(
            config.gate_up_pipeline,
            weight_path="expanded_registers",
            whole_k_chain=whole_k,
        ),
        gate_weight_cache_experts=E,
    )
    nbytes = fly.workspace_bytes(M, top_k, H, inter, config=expanded)
    workspace = torch.empty(nbytes, dtype=torch.uint8, device=x.device)
    expected, actual = torch.empty_like(x), torch.empty_like(x)

    def run(schedule, output):
        fly.mxfp4_moe(
            x, w13, s13, w2, s2, topk_w, topk_ids, output, workspace,
            *references, config=schedule, gate_whole_k_norm_limit=norm_limit,
        )  # fmt: skip

    run(config, expected)
    run(expanded, actual)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(expanded, actual)
    for seed in (33, 34):
        next_inputs = _inputs(M, E, H, inter, top_k, "topk", seed)
        for target, source in zip((x, topk_w, topk_ids), next_inputs[:3]):
            target.copy_(source)
        if whole_k and seed == 33:
            x[0, 64:96] *= 2.0**30
            x[0, 128:160] *= 2.0**-25
        run(config, expected)
        graph.replay()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@rdna4_only
@pytest.mark.parametrize("force_down_fallback", [False, True])
@torch.inference_mode()
def test_wave_down_reduction_counts_routes_from_both_row_waves(force_down_fallback):
    from dataclasses import replace

    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_config as prefill_config,
    )
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_flydsl as fly,
    )

    M, E, H, inter, top_k = 257, 8, 448, 192, 3
    x, topk_w, topk_ids, w13, s13, w2, s2, _ = _inputs(
        M, E, H, inter, top_k, "topk", 71
    )
    references = fly.w_fold_ref(s13), fly.w_fold_ref(s2)
    norm_limit = 1 if force_down_fallback else fly.whole_k_activation_limit(s2)
    wave_config = prefill_config.PrefillConfig(
        waves=2,
        down_waves=2,
        down_wave_columns=32,
        down_row_tiles=2,
        down_group_tiles=4,
        wave_down_reduce=True,
        group_major_down_slots=True,
        down_pipeline=GemmPipeline(
            transpose_output=True,
            weight_path="decoded_lds",
            scale_only_exact_down=True,
            cooperative_down_weight_columns=8,
        ),
    )
    nbytes = fly.workspace_bytes(M, top_k, H, inter, config=wave_config)
    workspace = torch.empty(nbytes, dtype=torch.uint8, device=x.device)

    def run(config):
        output = torch.full_like(x, float("nan"))
        fly.mxfp4_moe(
            x, w13, s13, w2, s2, topk_w, topk_ids, output, workspace,
            *references, config=config, down_whole_k_norm_limit=norm_limit,
        )  # fmt: skip
        return output

    expected = run(replace(wave_config, wave_down_reduce=False))
    actual = run(wave_config)
    assert torch.isfinite(expected).all()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0
    )


def _dequant(w, s):
    lut = torch.tensor(E2M1, device=w.device, dtype=torch.float64)
    v = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], -1).flatten(-2)
    v = v.view(*v.shape[:-1], -1, 32) * torch.exp2(s.double() - 127)[..., None]
    return v.flatten(-2)


def _block_order_gemm(a, w, rows_tok, topk_ids, rot=0, chained=None):
    """fp32 output of the FlyDSL grouped GEMM, modelled exactly: each
    32-element block sum is exact (fp64 here) and the blocks are added in K
    order in fp32, starting at chunk (expert * rot) modulo the chunk count
    and wrapping around. chained [rows, N, chunks] (bool): the
    chunks whose four block sums are added as one exact sum."""
    E, N, KB = w.shape[0], w.shape[1], w.shape[2] // 32
    blocks_per_chunk = 2 if KB % 4 else 4
    chunks = KB // blocks_per_chunk
    out = torch.empty((rows_tok.numel(), N), dtype=torch.float32, device=a.device)
    for e in range(E):
        r = (topk_ids.reshape(-1) == e).nonzero().view(-1)
        xa = a[rows_tok[r]].view(r.numel(), KB, 32)
        bs = torch.einsum("rkj,nkj->rnk", xa, w[e].view(N, KB, 32))
        acc = torch.zeros((r.numel(), N), dtype=torch.float32, device=a.device)
        for j in range(chunks):
            c = (j + e * rot) % chunks
            start = c * blocks_per_chunk
            end = start + blocks_per_chunk
            seq = acc
            for kb in range(start, end):
                seq = (seq.double() + bs[:, :, kb]).float()
            if chained is not None:
                one = (acc.double() + bs[:, :, start:end].sum(-1)).float()
                seq = torch.where(chained[r][:, :, c], one, seq)
            acc = seq
        out[r] = acc
    return out


def _gate_up_chained(a_scale, w_scale, topk_ids, numel, top_k, config):
    """[numel, N, K/128] (bool): the 128-element K chunks gate_up adds as one
    chain. A workgroup chains a chunk when its rows' block exponents there
    (largest at least 7) span at most 9 together with its wave's 64 W columns
    (32 gate and the 32 matching up columns)."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    E, N, _ = w_scale.shape
    aligned_rows = config.route_block_size
    bm = config.tile_m // config.gate_up_row_tiles
    sorted_ids, expert_ids, _ = moe_align_block_size(
        topk_ids, aligned_rows, E, pad_sorted_ids=True
    )
    a4 = a_scale.to(torch.int32).view(a_scale.size(0), -1, 4)
    span = torch.where(a4.amax(-1) >= 7, a4.amax(-1) - a4.amin(-1), 99)
    sid = sorted_ids[: expert_ids.numel() * aligned_rows].view(-1, bm).long()
    blk_span = span[torch.where(sid < numel, sid // top_k, 0)].amax(1)
    w4 = w_scale.to(torch.int32).view(E, N, -1, 4)
    wspan = w4.amax(-1) - w4.amin(-1)
    grp = (torch.arange(N, device=w_scale.device) % (N // 2)) // 32
    wgrp = torch.stack([wspan[:, grp == g].amax(1) for g in range(N // 64)], 1)
    flat = sid.reshape(-1)
    ok = flat < numel
    pos = torch.empty(numel, dtype=torch.long, device=sid.device)
    pos[flat[ok]] = torch.arange(flat.numel(), device=sid.device)[ok]
    blk = pos // bm
    e = expert_ids.long()[blk // (aligned_rows // bm)]
    return (blk_span[blk][:, None, :] + wgrp[e][:, grp, :]) <= 9


@rdna4_only
@pytest.mark.parametrize(
    "shape,schedule",
    [
        pytest.param((2048, 256), {}, id="pr"),
        pytest.param((2048, 256), {"lds_layout": "swizzled"}, id="swizzled"),
        pytest.param(
            (2048, 256),
            {"lds_layout": "swizzled", "waves": 2, "down_wave_columns": 32},
            id="narrow-down",
        ),
        pytest.param(
            (2048, 256),
            {"lds_layout": "swizzled", "preexpand_gate_activations": True},
            id="expanded-gate",
        ),
        pytest.param(
            (2816, 704),
            {"lds_layout": "swizzled", "waves": 2},
            id="k64-down",
        ),
        pytest.param(
            (2880, 704),
            {"lds_layout": "swizzled", "waves": 2, "down_wave_columns": 32},
            id="k64-gate-and-down",
        ),
        pytest.param(
            (2880, 704),
            {
                "lds_layout": "swizzled",
                "waves": 2,
                "down_wave_columns": 32,
                "gate_up_pipeline": GemmPipeline(transpose_output=True),
                "down_pipeline": GemmPipeline(transpose_output=True),
                "group_major_down_slots": True,
                "wave_down_reduce": True,
            },
            id="transposed-k64-gate-and-down",
        ),
        pytest.param(
            (1920, 384),
            {
                "lds_layout": "swizzled",
                "waves": 2,
                "odd_down_groups": True,
                "wave_down_reduce": True,
                "down_reduction_stripes": 4,
            },
            id="interleaved-down-stripes",
        ),
        pytest.param(
            (1920, 384),
            {
                "lds_layout": "swizzled",
                "waves": 2,
                "gate_up_pipeline": GemmPipeline(
                    lds_buffers=2, skip_terminal_stage=True
                ),
                "down_pipeline": GemmPipeline(lds_buffers=2, skip_terminal_stage=True),
                "max_gate_up_tiles": 2,
            },
            id="odd-k-double-buffer",
        ),
        pytest.param(
            (2048, 256),
            {"lds_layout": "swizzled", "fuse_down_reduce": False},
            id="separate-reduce",
        ),
        pytest.param(
            (2048, 256),
            {
                "lds_layout": "swizzled",
                "down_wave_columns": 32,
                "down_pipeline": GemmPipeline(prefetch_next_chunk=False),
            },
            id="post-compute-load",
        ),
        pytest.param(
            (1920, 384),
            {
                "lds_layout": "swizzled",
                "waves": 2,
                "gate_up_pipeline": GemmPipeline(unroll_k32=False),
                "down_pipeline": GemmPipeline(unroll_k32=False),
            },
            id="k32-loop",
        ),
        pytest.param(
            (2048, 256),
            {
                "lds_layout": "swizzled",
                "down_pipeline": GemmPipeline(skip_terminal_stage=True),
                "reuse_down_activations": True,
                "wave_down_reduce": True,
                "pack_down_slots": True,
                "gate_activation_lut": True,
            },
            id="resident-k256-packed-slots",
        ),
        pytest.param(
            (2048, 128),
            {
                "lds_layout": "swizzled",
                "waves": 2,
                "down_wave_columns": 32,
                "max_down_groups": 8,
                "down_pipeline": GemmPipeline(skip_terminal_stage=True),
                "reuse_down_activations": True,
                "wave_down_reduce": True,
                "pack_down_slots": True,
                "gate_activation_lut": True,
            },
            id="resident-k128-packed-slots-eight-groups",
        ),
        pytest.param(
            (2048, 128),
            {
                "lds_layout": "swizzled",
                "waves": 2,
                "down_waves": 4,
                "down_wave_columns": 32,
                "max_down_groups": 8,
                "wave_down_reduce": True,
                "pack_down_slots": True,
            },
            id="shared-routing-with-smaller-gate-tiles",
        ),
        pytest.param(
            (2048, 256),
            {
                "lds_layout": "swizzled",
                "preexpand_gate_activations": True,
                "gate_up_pipeline": GemmPipeline(
                    prefetch_next_chunk=False,
                    weight_path="paired_registers",
                    chain_panel_group=2,
                ),
            },
            id="paired-weight-blocks",
        ),
        pytest.param(
            (2048, 128),
            {
                "lds_layout": "swizzled",
                "waves": 2,
                "down_waves": 4,
                "gate_up_row_tiles": 4,
                "down_wave_columns": 32,
                "max_down_groups": 8,
                "wave_down_reduce": True,
                "pack_down_slots": True,
                "preexpand_gate_activations": True,
                "gate_up_pipeline": GemmPipeline(weight_path="decoded_lds"),
            },
            id="decoded-shared-weight-tiles",
        ),
    ],
)
@pytest.mark.parametrize("w_span", [3, 11, 12])
@pytest.mark.parametrize("spread", [0, 24])
@torch.inference_mode()
def test_rdna4_mxfp4_prefill_matches_block_order_model(spread, w_span, shape, schedule):
    """The prefill kernels compute exactly this: activations quantized as
    Quark's qdq_mxfp4, exact 32-element block sums added in K order in fp32
    (gate_up from a rotated start, chaining a chunk where its exponents
    allow), bf16 rounding of gate_up, silu_and_mul, MXFP4 quantization of its
    output, the router weight and bf16 rounding of each slot, and moe_sum's
    slot-order fp32 sum. `spread` scales one 32-channel block of the input by
    2^spread, so the fp32 sums round. The weight scales span w_span
    exponents: 3 chains chunks, 11 folds the W scales without chaining, 12
    is past what w_fold_ref folds."""
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_config as prefill_config,
    )
    from vllm.model_executor.layers.fused_moe.experts import (
        rdna4_mxfp4_w4a4_moe_flydsl as fly,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        quant_dequant_mxfp4,
    )

    config = prefill_config.PrefillConfig(**schedule)
    H, inter = shape
    E, top_k, M = 16, 4, 301
    gen = torch.Generator().manual_seed(6)
    w13, s13 = _mxfp4_weights(E, 2 * inter, H, gen)
    w2, s2 = _mxfp4_weights(E, H, inter, gen)
    for s in (s13, s2):
        # Scales 124 - w_span .. 124, both ends in every fourth column.
        s.copy_((s.to(torch.int32) - 120) * w_span // 3 + 124 - w_span)
        s[:, ::4, 0], s[:, ::4, -1] = 124 - w_span, 124
    r13, r2 = fly.w_fold_ref(s13), fly.w_fold_ref(s2)
    assert (
        (r13 is None)
        == (r2 is None)
        == (w_span > prefill_config.MAX_WEIGHT_EXPONENT_SPAN)
    )
    ch = torch.exp(0.5 * torch.randn(H, generator=gen))
    ch[64:96] *= 2.0**spread
    x = (torch.randn((M, H), generator=gen) * ch).to(torch.bfloat16).cuda()
    logits = torch.randn((M, E), generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), top_k)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).cuda()
    topk_ids = topk_ids.to(torch.int32).cuda()

    out = torch.empty_like(x)
    nbytes = fly.workspace_bytes(M, top_k, H, inter, config=config)
    ws = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    fly.mxfp4_moe(
        x, w13, s13, w2, s2, topk_w, topk_ids, out, ws, r13, r2, config=config
    )

    rows = torch.arange(M * top_k, device="cuda")
    chained = None
    if r13 is not None and H % prefill_config.K_CHUNK == 0 and config.chain_gate_up:
        # E8M0 scales of x as Quark's "even" mode picks them: the block
        # maximum rounded to a power of two (up from a mantissa of 0.75) / 4.
        amax = x.view(M, -1, 32).abs().amax(-1).view(torch.int16).int() & 0xFFFF
        e = (((amax + 0x20) & 0x7F80) >> 7).clamp(min=2)
        a_scale = torch.where(e == 0xFF, 254, e - 2)
        chained = _gate_up_chained(
            a_scale,
            s13,
            topk_ids,
            M * top_k,
            top_k,
            config,
        )
        assert chained.any() == (w_span == 3)
    gate_up = _block_order_gemm(
        quant_dequant_mxfp4(x).double(), _dequant(w13, s13), rows // top_k, topk_ids,
        rot=config.gate_up_rotation, chained=chained,
    ).to(torch.bfloat16)  # fmt: skip
    h = torch.empty((M * top_k, inter), dtype=torch.bfloat16, device="cuda")
    torch.ops._C.silu_and_mul(h, gate_up)
    slots = _block_order_gemm(
        quant_dequant_mxfp4(h).double(), _dequant(w2, s2), rows, topk_ids
    )
    slots = (slots * topk_w.reshape(-1, 1)).to(torch.bfloat16)
    ref = torch.empty_like(x)
    ops.moe_sum(slots.view(M, top_k, H), ref)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
