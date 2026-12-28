# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import MuseGlimmerConfig

from tests.config_utils import create_test_vllm_config
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.linear import LinearBase
from vllm.models.muse_glimmer.amd.last_layer import (
    logits_rows,
    publish_logits_rows,
    warmup_logits_rows,
)
from vllm.models.muse_glimmer.common.model import MuseGlimmerModel
from vllm.sampling_params import SamplingParams
from vllm.utils.torch_utils import set_default_torch_num_threads
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

pytestmark = pytest.mark.cpu_test
SWITCH = "VLLM_ROCM_GLIMMER_LAST_LAYER_MLP_LOGITS_ONLY"


class CachedAttention(torch.nn.Module):
    """Single-sequence CPU attention with an observable KV cache."""

    def forward(self, q, k, v, **kwargs):
        self.cache = torch.stack((k, v))
        out = torch.nn.functional.scaled_dot_product_attention(
            q.view(-1, 2, 32).transpose(0, 1), k[None], v[None], is_causal=True
        )
        return out.transpose(0, 1).reshape_as(q)


@pytest.fixture(scope="module")
def decoder(tmp_path_factory):
    hf = MuseGlimmerConfig(
        architectures=["MuseGlimmerForCausalLM"],
        text_config=dict(
            hidden_size=64,
            intermediate_size=128,
            vocab_size=256,
            bos_token_id=1,
            eos_token_id=2,
            num_hidden_layers=52,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            layer_rope_theta=[0] * 52,
            max_position_embeddings=256,
        ),
    )
    config = create_test_vllm_config(
        hf, model_config_kwargs=dict(dtype="bfloat16", enforce_eager=True)
    )
    path = tmp_path_factory.mktemp("glimmer") / "store"
    with (
        set_current_vllm_config(config),
        torch.inference_mode(),
        set_default_torch_num_threads(1),
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=path.as_uri(),
            backend="gloo",
        )
        try:
            initialize_model_parallel()
            model = MuseGlimmerModel(vllm_config=config, prefix="model").bfloat16()
            model.norm.float()
            for layer in model.layers:
                layer.self_attn.attn = CachedAttention()
            rng = torch.Generator().manual_seed(42)
            for weight in model.parameters():
                if weight.ndim == 2:
                    weight.normal_(0, 0.02, generator=rng)
            for module in model.modules():
                if isinstance(module, LinearBase):
                    module.quant_method.process_weights_after_loading(module)
            warmup_logits_rows(model, 128)
            yield model
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize(
    "indices, taps, enabled, expected_rows, prompt_scores",
    [
        ([], (), True, 0, False),
        ([127], (2, 14, 26, 38, 50), True, 1, False),
        ([7, 31, 79, 127], (), True, 4, False),
        ([127], (51,), True, 128, False),
        ([127], (52,), True, 128, False),
        ([127], (), False, 128, False),
        ([127], (), True, 128, True),
        (list(range(128)), (), True, 128, False),
        ([6, 7, 127], (), True, 4, False),
    ],
)
def test_last_layer_mlp_rows(
    decoder, monkeypatch, indices, taps, enabled, expected_rows, prompt_scores
):
    rows = torch.tensor(indices, dtype=torch.long)
    h = torch.randn(
        128, 64, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(1)
    )
    decoder.aux_hidden_state_layers = taps
    last = decoder.layers[-1]
    calls = []

    def record(module, inputs):
        calls.append((module, inputs[0].shape[0]))
        assert inputs[0].is_contiguous()

    def run():
        result = decoder(None, torch.arange(128), None, h)
        return result if taps else (result, [])

    monkeypatch.setenv(SWITCH, "0")
    reference, ref_aux = run()
    cache = last.self_attn.attn.cache
    monkeypatch.setenv(SWITCH, str(int(enabled)))
    cpu = torch.device("cpu")
    batch = InputBatch.make_dummy(1, 128, InputBuffers(1, 128, cpu), is_prefill=True)
    batch.logits_indices = rows
    scoring = PromptLogprobsWorker(1, cpu)
    if prompt_scores:
        scoring.add_request(batch.req_ids[0], 0, SamplingParams(prompt_logprobs=0))
    with (
        override_forward_context(ForwardContext({}, {}, {})),
        decoder.layers[-2].mlp.register_forward_pre_hook(record),
        last.self_attn.o_proj.register_forward_pre_hook(record),
        last.mlp.register_forward_pre_hook(record),
        decoder.norm.register_forward_pre_hook(record),
    ):
        publish_logits_rows(batch, scoring, bool(taps))
        output, aux = run()

    expected = [(decoder.layers[-2].mlp, 128), (last.self_attn.o_proj, 128)]
    if expected_rows:
        expected.extend([(last.mlp, expected_rows), (decoder.norm, expected_rows)])
    assert calls == expected
    assert output.shape == reference.shape == (128, 64)
    assert last.self_attn.attn.cache is not cache
    assert cache.shape[1] == 128
    assert torch.equal(
        last.self_attn.attn.cache.view(torch.uint8), cache.view(torch.uint8)
    )
    for a, b in zip(aux, ref_aux, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    selected = slice(None) if expected_rows == 128 else rows
    assert torch.equal(
        output[selected].view(torch.uint8), reference[selected].view(torch.uint8)
    )


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_graph_never_selects_rows(decoder, monkeypatch, mode):
    monkeypatch.setenv(SWITCH, "1")
    cpu = torch.device("cpu")
    batch = InputBatch.make_dummy(1, 128, InputBuffers(1, 128, cpu), is_prefill=True)
    with override_forward_context(
        ForwardContext({}, {}, {}, cudagraph_runtime_mode=mode)
    ):
        publish_logits_rows(batch, PromptLogprobsWorker(1, cpu), False)
        assert logits_rows(decoder, 128) is None


def test_warmup_rejects_different_bytes(decoder):
    def change_one_byte(module, inputs, output):
        if output.shape[0] == 1:
            output.view(torch.uint8)[0, 0] ^= 1

    with decoder.norm.register_forward_hook(change_one_byte):
        warmup_logits_rows(decoder, 128)
    try:
        assert (128, 1) not in decoder.logits_only_shapes
        assert (128, 4) in decoder.logits_only_shapes
    finally:
        warmup_logits_rows(decoder, 128)


def test_last_layer_mlp_pads_to_16_when_only_16_matches(decoder, monkeypatch):
    """When only (M, 16) byte-matches (e.g. Two 7900 XTX), K=1 pads to 16 rows
    and keeps bit-exact output for the needed row even with TP2 overlap on."""
    saved_shapes = set(decoder.logits_only_shapes)
    decoder.logits_only_shapes = {(128, 16)}
    rows = torch.tensor([127], dtype=torch.long)
    h = torch.randn(
        128, 64, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7)
    )
    decoder.aux_hidden_state_layers = (2, 14, 26, 38, 50)
    last = decoder.layers[-1]
    calls = []

    def record(module, inputs):
        calls.append((module, inputs[0].shape[0]))

    try:
        monkeypatch.setenv(SWITCH, "0")
        monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP", "0")
        reference, ref_aux = decoder(None, torch.arange(128), None, h)

        monkeypatch.setenv(SWITCH, "1")
        monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP", "2")
        cpu = torch.device("cpu")
        batch = InputBatch.make_dummy(1, 128, InputBuffers(1, 128, cpu), is_prefill=True)
        batch.logits_indices = rows
        with (
            override_forward_context(ForwardContext({}, {}, {})),
            last.mlp.register_forward_pre_hook(record),
            decoder.norm.register_forward_pre_hook(record),
        ):
            publish_logits_rows(batch, PromptLogprobsWorker(1, cpu), True)
            output, aux = decoder(None, torch.arange(128), None, h)

        assert calls == [(last.mlp, 16), (decoder.norm, 16)]
        assert torch.equal(
            output[rows].view(torch.uint8), reference[rows].view(torch.uint8)
        )
        for a, b in zip(aux, ref_aux, strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    finally:
        decoder.logits_only_shapes = saved_shapes
