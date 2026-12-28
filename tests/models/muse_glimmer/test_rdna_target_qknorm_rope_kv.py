# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage of the RDNA target op's graph contract and launch arguments."""

import pytest
import torch

from tests.models.muse_glimmer import bench_rdna_target_qknorm_rope_kv as bench
from vllm import envs
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.muse_glimmer.amd import target_qknorm_rope_kv_flydsl as fused
from vllm.models.muse_glimmer.common.kernels import _rdna_target_qk_cache

FLAG = "VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV"


def test_default_off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv(FLAG + "_MAX_M", raising=False)
    assert not getattr(envs, FLAG)
    assert envs.VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV_MAX_M == 0
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(FLAG + "_MAX_M", "128")
    assert getattr(envs, FLAG)
    assert envs.VLLM_ROCM_GLIMMER_RDNA_TARGET_FUSED_QKNORM_ROPE_KV_MAX_M == 128


@pytest.mark.parametrize("page_size", [16, 32, 48, 64, 128])
def test_rdna_target_dispatch_uses_live_page_size(monkeypatch, page_size):
    from transformers import MuseGlimmerTextConfig

    from tests.single_rank_group import SingleRankGroup, override_parallel_groups
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention import attention
    from vllm.models.muse_glimmer.amd.rdna_tp2_large_ar_overlap import PrecomputedQKV
    from vllm.models.muse_glimmer.common import model
    from vllm.v1.attention.backends.rocm_rdna_attn import RocmRdnaAttentionBackend

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: type("Properties", (), {"gcnArchName": "gfx1201"})(),
    )
    from vllm.models.muse_glimmer.amd import int4_rdna3
    from vllm.platforms import rocm

    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(rocm, "on_gfx1201", lambda: True)
    monkeypatch.setattr(model.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(model.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(int4_rdna3, "_has_flydsl", lambda: True)
    monkeypatch.setattr(
        attention, "get_attn_backend", lambda *a, **kw: RocmRdnaAttentionBackend
    )
    monkeypatch.setattr(
        model,
        "fused_weightless_qk_norm_rope",
        lambda qkv, *_: qkv.split((4096, 256, 256), dim=-1)[:2],
    )
    supported = page_size in (16, 32, 64)

    def attend(_self, q, k, v, *, cache_write_dep):
        if supported:
            assert k is v is None and cache_write_dep is q
        else:
            assert k.shape == v.shape == (1, 256) and cache_write_dep is None
        return q

    monkeypatch.setattr(attention.Attention, "forward", attend)
    with (
        set_current_vllm_config(VllmConfig()),
        override_parallel_groups(SingleRankGroup()),
        torch.device("meta"),
    ):
        config = MuseGlimmerTextConfig()
        layer_idx = config.layer_rope_theta.index(0)
        target = model.MuseGlimmerAttention(
            config, prefix=f"model.layers.{layer_idx}.self_attn", pack_output_gate=True
        )
        target.attn.kv_cache = torch.empty(1, 2, page_size, 256, dtype=torch.bfloat16)
        qkv = torch.empty(1, 8704, dtype=torch.bfloat16)
        q, gate = target._forward_attn_and_gate(torch.arange(1), PrecomputedQKV(qkv))
        assert q.shape == gate.shape == (1, 4096)


def inputs(hq, rows, page=16):
    hk = hq // 16
    x = torch.empty(rows, 2 * (hq + hk) * 128, dtype=torch.bfloat16)
    return (
        x[:, : (hq + 2 * hk) * 128],
        torch.arange(rows),
        x.new_empty(2048, 128),
        x.new_empty(3, hk, page, 256),
    )


@pytest.mark.parametrize("hq", [32, 16])
@pytest.mark.parametrize("has_rope", [True, False])
@pytest.mark.parametrize("rows", [0, *bench.ROWS, 2048])
def test_fake_and_empty_output(hq, rows, has_rope):
    with torch.device("meta"):
        x, pos, rope, _ = inputs(hq, rows)
        q = torch.ops.vllm.glimmer_rdna_target_qk_cache(
            x,
            pos,
            rope if has_rope else None,
            hq,
            hq // 16,
            bench.EPS,
            bench.Q_SCALE,
            "target",
        )
    assert q.shape == (rows, hq * 128)
    assert q.dtype == torch.bfloat16 and q.is_contiguous()
    if not rows:
        x, pos, rope, kv = inputs(hq, rows)
        assert (
            fused.insert(x, pos, rope, hq, bench.EPS, bench.Q_SCALE, None, kv).shape
            == q.shape
        )


@pytest.mark.parametrize("hq", [32, 16])
def test_warmed_abi_uses_current_context(monkeypatch, hq):
    # Record the hardware boundary while exercising the real op and forward context.
    launches = []
    compiled = []

    def compile_kernel(fn, *args):
        compiled.append(fn)
        launches.append(args)
        return lambda *args: launches.append(args)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(fused.flyc, "from_torch_tensor", lambda t: t)
    monkeypatch.setattr(fused.flyc, "compile", compile_kernel)
    try:
        fused.warmup(torch.device("cpu"), hq, bench.EPS, bench.Q_SCALE)
        assert len(set(compiled)) == 2
        assert all(args[7] == 0 for args in launches)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        for rows, page in ((1, 16), (16, 32), (64, 64), (2048, 16)):
            x, pos, rope, kv = inputs(hq, rows, page)
            if rows == 64:
                kv = kv.transpose(1, 2).contiguous().transpose(1, 2)
            layer = torch.nn.Module()
            layer.register_buffer("kv_cache", kv)
            for slots, table in (
                (None, rope),
                (torch.tensor([-1]), None),
                (torch.arange(rows) % page, rope),
            ):
                mapping = {} if slots is None else {"target": slots}
                ctx = ForwardContext({"target": layer}, {"target": None}, mapping)
                with override_forward_context(ctx):
                    out = _rdna_target_qk_cache(
                        x, pos, table, hq, hq // 16, bench.EPS, bench.Q_SCALE, "target"
                    )
                args = launches[-1]
                assert all(t.shape == (1,) for t in args[:6])
                assert args[0].data_ptr() == x.data_ptr()
                assert args[1].data_ptr() == pos.data_ptr()
                assert args[5].data_ptr() == out.data_ptr()
                assert args[6] == (hq + hq // 16) * 512
                assert args[12] == rows
                if table is not None:
                    assert args[2].data_ptr() == table.data_ptr()
                if slots is None:
                    assert args[7] == 0
                else:
                    assert args[3].data_ptr() == slots.data_ptr()
                    assert args[4].data_ptr() == kv.data_ptr()
                    assert args[7:9] == (slots.numel(), page.bit_length() - 1)
                    assert args[9:12] == tuple(2 * s for s in kv.stride()[:3])
        assert len(compiled) == 2
    finally:
        for key in list(fused._compiled):
            if key[0].type == "cpu":
                del fused._compiled[key]


def test_no_compile_during_capture(monkeypatch):
    x, pos, rope, kv = inputs(16, 1)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="Warm up"):
        fused.insert(x, pos, rope, 16, bench.EPS, bench.Q_SCALE, pos, kv)


@pytest.mark.parametrize(
    "name,invalid,reason",
    [
        ("x", lambda t: t[:, :-128], "QKV"),
        ("x", lambda t: t.float(), "QKV"),
        ("x", lambda t: t.t().contiguous().t(), "QKV"),
        ("pos", lambda t: t.int(), "positions"),
        ("pos", lambda t: t[:-1], "positions"),
        ("rope", lambda t: t[:, :64], "NeoX"),
        ("rope", lambda t: t.float(), "NeoX"),
        ("slots", lambda t: t.int(), "slots"),
        ("slots", lambda t: t[::2], "slots"),
        ("kv", lambda t: t[:, :1], "KV cache"),
        ("kv", lambda t: t[:, :, :8], "KV cache"),
        ("kv", lambda t: t.float(), "KV cache"),
        ("kv", lambda t: t[..., ::2], "KV cache"),
    ],
)
def test_reject_invalid_layout(name, invalid, reason):
    x, pos, rope, kv = inputs(32, 4)
    args = dict(x=x, pos=pos, rope=rope, slots=pos, kv=kv)
    args[name] = invalid(args[name])
    with pytest.raises(ValueError, match=reason):
        fused.insert(**args, hq=32, eps=bench.EPS, q_scale=bench.Q_SCALE)
