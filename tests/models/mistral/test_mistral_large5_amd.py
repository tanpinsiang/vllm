# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend isolation and wide residual behavior for Mistral Large 5."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import fp8_scales
from vllm.models.mistral.mistral_large5.amd.model import map_ml5_weight_name
from vllm.models.mistral.mistral_large5.amd.mtp import (
    MistralLarge5MTP,
    _shard_eagle_inputs,
    map_ml5_mtp_weight_name,
)
from vllm.models.mistral.mistral_large5.amd.mxfp4_routed_experts import (
    MistralLarge5RocmQuantConfig,
)
from vllm.models.mistral.mistral_large5.amd.wide_residual import WideResidualConnection
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_rocm_entry_points_do_not_import_nvidia():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.models.mistral import mistral_large5 as ml5
from vllm.platforms import current_platform

for name in ml5.__all__:
    assert ".amd." in getattr(ml5, name).__module__, name
method = "mistral_large5"
current_platform.verify_quantization(method)
assert ".amd." in get_quantization_config(method).__module__
assert not any("mistral_large5.nvidia" in name for name in sys.modules)
""",
        ],
        check=True,
        timeout=120,
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize("quantization", [None, "int4_per_group_32_asym"])
def test_mtp_head_dtype_is_separate_from_target(monkeypatch, quantization):
    from vllm.config import ModelConfig
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.models.mistral.mistral_large5.amd import mtp
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

    target = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="pixtral", head_dtype="float32"),
        head_dtype=torch.float32,
        get_total_num_hidden_layers=lambda: 30,
        max_model_len=4096,
    )
    draft = ModelConfig.__new__(ModelConfig)
    draft.dtype = torch.bfloat16
    draft.runner_type = "draft"
    draft.hf_config = SimpleNamespace(
        model_type="mistral_large5_mtp",
        head_dtype=target.hf_config.head_dtype,
        vocab_size=4096,
        hidden_size=512,
        get_text_config=lambda: draft.hf_config,
    )
    spec = SimpleNamespace(
        target_model_config=target,
        draft_model_config=draft,
        draft_lm_head_quantization=QuantizationConfigArgs(lm_head=quantization).lm_head,
        num_speculative_tokens=1,
        index_share_for_mtp_iteration=None,
    )
    cfg = SimpleNamespace(
        model_config=target,
        speculative_config=spec,
        quant_config=None,
        additional_config={},
    )
    MTPSpeculatorConfig.adapt_draft_model_config(spec)
    MTPSpeculatorConfig.apply_options(spec)
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda _: None)
    monkeypatch.setattr(mtp, "MistralLarge5MTPModel", torch.nn.Identity)
    monkeypatch.setattr(mtp, "ParallelLMHead", torch.nn.Identity)
    monkeypatch.setattr(
        "vllm.model_executor.layers.logits_processor.get_current_vllm_config",
        lambda: cfg,
    )
    model = MistralLarge5MTP(vllm_config=cfg)
    assert model.logits_processor.head_dtype == (
        torch.bfloat16 if quantization else torch.float32
    )
    assert cfg.model_config is target
    assert target.hf_config.head_dtype == "float32"


def test_amd_checkpoint_weight_mapping():
    trunk_weight = "layers.5.attention.indexer.wq_b.qscale_weight"
    draft_weight = "mtp_layers.0.shortcut_moe_pre_norm.weight"
    assert (
        map_ml5_weight_name(trunk_weight, [0, 0, 1, 1, 2, 3])
        == "model.layers.3.self_attn.indexer.wq_b.qscale_weight"
    )
    assert map_ml5_weight_name(draft_weight, [0]) is None
    assert map_ml5_mtp_weight_name(trunk_weight, 52, latent_moe_shortcut=True) is None
    assert (
        map_ml5_mtp_weight_name(draft_weight, 52, latent_moe_shortcut=True)
        == "model.layers.52.mlp.shortcut_norm.weight"
    )


def test_amd_mxfp8_scale_discovery_for_trunk_and_draft(monkeypatch):
    raw = {"quant_method": "mistral_large5", "mxfp8_linears": True}
    hf_config = SimpleNamespace(
        hybrid_layer_pattern="M*",
        layer_types=["linear_attention", "full_attention"],
        quantization_config=raw,
        moe_latent_size=32,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config, model_weights=None, model="preview", revision=None
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        load_config=SimpleNamespace(load_format="mistral"),
        quant_config=None,
    )
    names = {
        "layers.0.attention.w_beta.weight",
        "layers.2.routed_expert_up_proj.weight",
        "layers.2.routed_expert_up_proj.qscale_weight",
        "mtp_layers.0.routed_expert_up_proj.weight",
    }
    monkeypatch.setattr(fp8_scales, "_read_tensor_names", lambda *_a: frozenset(names))
    fp8_scales.exclude_ml5_modules_without_fp8_scales(vllm_config)

    trunk = MistralLarge5RocmQuantConfig.from_config(raw)
    assert trunk.is_layer_excluded("model.layers.0.self_attn.w_beta")
    assert not trunk.is_layer_excluded("model.layers.1.mlp.routed_expert_up_proj")
    assert trunk.is_layer_excluded("model.layers.1.self_attn.indexer.wq_b")

    draft = MistralLarge5RocmQuantConfig.from_config(
        {**raw, "quantize_indexer_q_projection": True}
    )
    fp8_scales.exclude_ml5_draft_latent_projections_without_fp8_scales(
        draft, model_config, "mistral"
    )
    assert draft.is_layer_excluded("model.layers.52.mlp.routed_expert_up_proj")
    assert not draft.is_layer_excluded("model.layers.52.self_attn.indexer.wq_b")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wide_residual_writes_each_stream(dtype):
    connection = WideResidualConnection(num_residuals=3, max_forget=0.1)
    with torch.no_grad():
        connection.read_logit.copy_(torch.tensor([-1.0, 0.0, 1.0]))
        connection.write_logit.copy_(torch.tensor([0.5, 1.0, -0.5]))
        connection.retention_logit.copy_(torch.tensor([2.0, -1.0, 0.0]))
    streams = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    update = torch.tensor([[2, -3, 4, -5], [6, 7, -8, 9]], dtype=dtype)

    retention = (1 - 0.1 * torch.sigmoid(-connection.retention_logit)).to(dtype)
    write = (2 * torch.sigmoid(connection.write_logit)).to(dtype)
    written = connection.write(streams.flatten(-2), update)
    expected = torch.addcmul(
        streams * retention[None, :, None], update[:, None, :], write[None, :, None]
    )
    torch.testing.assert_close(written, expected.flatten(-2))
    expected_read = torch.einsum(
        "r,brd->bd", torch.sigmoid(connection.read_logit).to(dtype), expected
    )
    torch.testing.assert_close(connection.read(written), expected_read)


@pytest.mark.parametrize(
    "writes,store,dual",
    [
        (0, False, True),
        (1, False, False),
        (1, True, True),
        (2, True, True),
        (2, False, False),
    ],
)
@torch.inference_mode()
def test_gfx1151_wide_residual_prefill_replay(writes, store, dual):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151, GFX1201

    if not (GFX1151 or GFX1201):
        pytest.skip("requires gfx1151 or gfx1201")
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large5.amd.rdna_wide_residual import _step

    torch.manual_seed(42)
    with set_current_vllm_config(VllmConfig()), torch.cuda.stream(torch.cuda.Stream()):
        a, b = (WideResidualConnection(3, 0.125).cuda() for _ in range(2))
        u, v = (RMSNorm(3072, dtype=torch.bfloat16).cuda() for _ in range(2))
        for connection, norm in ((a, u), (b, v)):
            for p in connection.parameters():
                p.zero_()
            norm.weight.normal_()
        streams = torch.empty(257, 9216, device="cuda", dtype=torch.bfloat16)
        attn, routed, shared = (
            torch.randn(257, 3072, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        )
        pending = None
        if writes == 1:
            pending = (a, attn, None, None, None)
        elif writes == 2:
            pending = (a, attn, b, routed, shared)

        def run():
            return _step(
                streams,
                pending=pending,
                read0=a,
                norm0=u,
                read1=b if dual else None,
                norm1=v if dual else None,
                store_streams=store,
                round_streams_bf16=writes == 2,
            )

        streams.zero_()
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            written, first, second = run()
        streams.normal_()
        graph.replay()
        # Zero logits give exact read, write and retention factors.
        expected = streams.float().view(-1, 3, 3072)
        if writes:
            expected = expected * 0.9375 + attn.float()[:, None, :]
        if writes == 2:
            expected = expected * 0.9375 + (routed.float() + shared.float())[:, None, :]
        if store or writes == 2:
            expected = expected.bfloat16().float()
        if store:
            assert torch.equal(written, expected.flatten(1))
        mix = 0.5 * expected.sum(1)
        for out, norm in ((first, u), (second, v)):
            if out is None:
                assert not dual
                continue
            inv = torch.rsqrt(
                mix.square().mean(1, keepdim=True) + norm.variance_epsilon
            )
            ref = (mix * inv * norm.weight).bfloat16()
            # Different FP32 reduction trees can round to adjacent BF16 values.
            assert (
                out.view(torch.int16).int() - ref.view(torch.int16)
            ).abs().max() <= 1


@pytest.mark.parametrize("rows", [4, 32])
@torch.inference_mode()
def test_gfx950_paired_residual_norm_replay(rows):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX950
    from vllm.models.mistral.mistral_large5.amd.wide_residual import WideResidualReadout

    if not GFX950:
        pytest.skip("requires gfx950")

    torch.manual_seed(42)
    with set_current_vllm_config(VllmConfig()), torch.cuda.stream(torch.cuda.Stream()):
        a, b = (WideResidualReadout(3).cuda() for _ in range(2))
        u, v = (RMSNorm(3072, dtype=torch.bfloat16).cuda() for _ in range(2))
        for read, norm in ((a, u), (b, v)):
            read.read_logit.normal_()
            norm.weight.normal_()
        x = torch.randn(rows, 9216, device="cuda", dtype=torch.bfloat16)
        a.read_normed_pair(x, u, b, v)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = a.read_normed_pair(x, u, b, v)
        x.normal_()
        graph.replay()
        expected = a.read_normed(x, u), b.read_normed(x, v)
        torch.testing.assert_close(outputs, expected)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("precomputed", [False, True])
def test_mtp_embeddings_are_resolved_before_rank_local_projection(tp_size, precomputed):
    input_ids = torch.tensor([2, 3])
    embeds = torch.arange(16).reshape(2, 8)
    hidden = torch.arange(16, 32).reshape(2, 8)
    events = []

    class RankLocalModel(torch.nn.Module):
        def embed_input_ids(self, ids):
            events.append("embedding collective")
            torch.testing.assert_close(ids, input_ids)
            return embeds

        def forward(self, hidden_states, inputs_embeds):
            events.append("compiled projection")
            # The last rank never reads the embedding, but must still join
            # the vocabulary all-reduce when the caller provides token IDs.
            return _shard_eagle_inputs(
                inputs_embeds, hidden_states, tp_size - 1, tp_size
            )

    draft = MistralLarge5MTP.__new__(MistralLarge5MTP)
    torch.nn.Module.__init__(draft)
    draft.model = RankLocalModel()
    result = draft(input_ids, torch.arange(2), hidden, embeds if precomputed else None)
    expected_events = [] if precomputed else ["embedding collective"]
    assert events == [*expected_events, "compiled projection"]
    torch.testing.assert_close(result, hidden[:, -(16 // tp_size) :])


def test_mtp_prefill_row_selection(monkeypatch):
    from vllm.models.mistral.mistral_large5.amd import mtp

    model = mtp.MistralLarge5MTPModel.__new__(mtp.MistralLarge5MTPModel)
    torch.nn.Module.__init__(model)
    attn = torch.nn.Module()
    attn.layer_name = "draft"
    model.layer_offset = 40
    model.select_rows = True
    model.layers = {"40": SimpleNamespace(self_attn=SimpleNamespace(attn=attn))}
    rows = torch.tensor([2, 4, 0])
    model.set_prefill_rows(rows)
    model.topk_indices_buffer = torch.arange(12).reshape(6, 2)
    md = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 6, 6]),
        num_actual_tokens=6,
        token_to_req=torch.tensor([0, 0, 0, 1, 1, 1]),
    )
    context = SimpleNamespace(attn_metadata={"draft": md})
    monkeypatch.setattr(mtp, "get_forward_context", lambda: context)
    assert model._query_rows(3) is None
    selected, requests = model._query_rows(6)
    torch.testing.assert_close(selected, rows)
    torch.testing.assert_close(requests, md.token_to_req)
    rows.copy_(torch.tensor([0, 5, 0]))
    torch.testing.assert_close(attn.mtp_prefill_rows, rows)
    torch.testing.assert_close(selected, rows)
    model.compact_topk_indices(selected[:2])
    torch.testing.assert_close(
        model.topk_indices_buffer[:2], torch.tensor([[0, 1], [10, 11]])
    )
    model.set_skip_topk(True)
    assert model.layers["40"].self_attn.skip_topk
    model.set_skip_topk(False)
    assert not model.layers["40"].self_attn.skip_topk


def test_mtp_prefix_masks_truncated_logits():
    draft = MistralLarge5MTP.__new__(MistralLarge5MTP)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(vocab_size=8)
    draft.draft_head_prefix_size = 4
    draft.lm_head = torch.nn.Identity()
    draft.logits_processor = lambda head, x: head(x)
    hidden_states = torch.tensor([[-1.0, -2.0, -3.0, -4.0]])
    logits = draft.compute_logits(hidden_states)
    torch.testing.assert_close(logits[:, :4], hidden_states)
    assert logits.size(1) == 8
    assert torch.isneginf(logits[:, 4:]).all()


def test_mtp_tp2_draft_vocab(tmp_path):
    from vllm.models.mistral.mistral_large5.amd.gfx1201_draft import (
        expand_draft_logits,
        load_draft_vocab,
    )

    path = tmp_path / "ids.json"
    selected = list(range(0, 128, 2)) + list(range(129, 256, 2))
    path.write_text(json.dumps(selected))
    full = torch.arange(-512, 0).reshape(2, 256).float()
    parts = []
    for rank, shard in enumerate(full.chunk(2, dim=-1)):
        ids, local = load_draft_vocab(str(path), 256, rank)
        parts.append(shard.index_select(-1, local))
    result = expand_draft_logits(torch.cat(parts, dim=-1), ids, 256)
    expected = torch.full_like(full, -torch.inf)
    expected[:, selected] = full[:, selected]
    assert torch.equal(result, expected)
    path.write_text(json.dumps(list(range(128))))
    with pytest.raises(ValueError, match="equally split"):
        load_draft_vocab(str(path), 256, 0)
