# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage of the Glimmer attention launchers and capture metadata."""

import os
import sys
from collections import namedtuple
from dataclasses import replace
from types import ModuleType

import pytest
import torch
from transformers import LlamaConfig

from tests.config_utils import create_test_vllm_config
from tests.models.muse_glimmer.bench_dflash_3d_and_swa_gpu import _draft_launches
from vllm import envs
from vllm.config import AttentionConfig, CUDAGraphMode, DeviceConfig, SpeculativeConfig
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends import rocm_aiter_fa as aiter
from vllm.v1.attention.backends import triton_attn as backend
from vllm.v1.attention.ops import glimmer_gfx950_shared_kv_attn_flydsl as shared
from vllm.v1.attention.ops import glimmer_row_attention, glimmer_tiled_long_attention
from vllm.v1.attention.ops import triton_unified_attention as triton_attn
from vllm.v1.kv_cache_interface import AttentionSpec

DRAFT_FLAG = "VLLM_ROCM_GLIMMER_DFLASH_TRITON_3D_ATTN"
SWA_FLAG = "VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_SWA_ONLY"
LONG_SPLIT_FLAG = "VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_128K"
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@pytest.fixture
def rocm(monkeypatch):
    # The ROCm module queries the device when imported.
    properties = namedtuple("Properties", "gcnArchName multi_processor_count")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: properties("gfx000", 256)
    )
    from vllm.platforms import rocm

    return rocm


@pytest.mark.parametrize(
    "flag",
    [
        "VLLM_ROCM_GLIMMER_FAST_BOUNDARY_NORMS",
        "VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE",
        "VLLM_ROCM_GLIMMER_CDNA_DRAFTER_FUSED_QKNORM_ROPE_KV",
    ],
)
def test_mi355x_opt_in(monkeypatch, flag):
    from vllm.platforms.interface import Platform

    monkeypatch.delenv(flag, raising=False)
    assert flag in envs.environment_variables and getattr(envs, flag) is False
    monkeypatch.setenv(flag, "1")
    Platform.validate_environ(hard_fail=True)
    assert getattr(envs, flag) is True


def test_flags_default_off(monkeypatch):
    for flag in (DRAFT_FLAG, SWA_FLAG, "VLLM_ROCM_GLIMMER_ROW_ATTN_FUSED_GATE"):
        monkeypatch.delenv(flag, raising=False)
        assert getattr(envs, flag) is False
    monkeypatch.delenv(LONG_SPLIT_FLAG, raising=False)
    assert getattr(envs, LONG_SPLIT_FLAG) == 0


@pytest.fixture
def config():
    return create_test_vllm_config(
        LlamaConfig(
            architectures=["LlamaForCausalLM"],
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=2,
            num_hidden_layers=1,
        ),
        attention_config=AttentionConfig(use_non_causal=True),
        device_config=DeviceConfig(device="cpu"),
        speculative_config=SpeculativeConfig(method="ngram", num_speculative_tokens=15),
    )


def _metadata(num_seqs, query_len, *, causal, seq_len=512):
    starts = torch.arange(num_seqs + 1, dtype=torch.int32) * query_len
    return CommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=torch.full((num_seqs,), seq_len, dtype=torch.int32),
        num_reqs=num_seqs,
        num_actual_tokens=num_seqs * query_len,
        max_query_len=query_len,
        max_seq_len=seq_len,
        block_table_tensor=torch.zeros((num_seqs, 16), dtype=torch.int32),
        slot_mapping=torch.zeros(num_seqs * query_len, dtype=torch.int64),
        causal=causal,
    )


class KernelLaunch:
    """Record dispatch geometry at the GPU boundary."""

    def __init__(self):
        self.calls = []
        self.args = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, kwargs))
            self.args.append(args)

        return launch


@pytest.mark.parametrize(("max_num_seqs", "splits"), [(15, 8), (26, 4)])
def test_mi355x_batched_warmup_covers_first_reachable_split(
    monkeypatch, max_num_seqs, splits
):
    from vllm.models.muse_glimmer.amd.warmup_mi355x import (
        _warmup_glimmer_batched_verify,
    )
    from vllm.v1.attention.ops import glimmer_batch_verify

    monkeypatch.setenv("VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE", "1")
    verify, merge = KernelLaunch(), KernelLaunch()
    monkeypatch.setattr(glimmer_batch_verify, "_verify_prefix", verify)
    monkeypatch.setattr(glimmer_batch_verify, "_merge_prefix", merge)
    cache = torch.empty(1, 32, 2, 128, dtype=torch.bfloat16)
    pages = torch.zeros(max_num_seqs, 8, dtype=torch.int32)
    _warmup_glimmer_batched_verify(cache, cache, pages, 128**-0.5, max_num_seqs)

    assert {
        kwargs["Gate"] is not None
        for args, (_, kwargs) in zip(merge.args, merge.calls, strict=True)
        if args[-1] == splits
    } == {False, True}
    assert {
        args[-3]
        for args, ((batch, _, count), _) in zip(verify.args, verify.calls, strict=True)
        if batch == max_num_seqs and count == splits
    } == {2, 4, 8}


def _dispatch(metadata, *, rows=None, window=(-1, -1)):
    q = torch.empty(
        (metadata.num_actual_tokens if rows is None else rows, 32, 128),
        dtype=torch.bfloat16,
    )
    cache = torch.empty((16, 32, 2, 128), dtype=q.dtype)
    triton_attn.unified_attention(
        q,
        cache,
        cache,
        torch.empty_like(q),
        metadata.query_start_loc,
        metadata.max_query_len,
        metadata.seq_lens,
        metadata.max_seq_len,
        128**-0.5,
        metadata.causal,
        window,
        metadata.block_table,
        0.0,
        None,
        None,
        None,
        seq_threshold_3D=metadata.seq_threshold_3D,
        num_par_softmax_segments=metadata.num_par_softmax_segments,
        softmax_segm_output=metadata.softmax_segm_output,
        softmax_segm_max=metadata.softmax_segm_max,
        softmax_segm_expsum=metadata.softmax_segm_expsum,
    )


@pytest.mark.parametrize(
    "arch, enabled, expected_segments, rows",
    [
        ("gfx950", False, None, 512),
        ("gfx950", True, 64, 64),
        ("gfx1100", True, 64, 1024),
        ("gfx1151", True, 16, 1024),
        ("gfx1201", True, 64, 1024),
    ],
)
def test_draft_launch_and_scratch(
    config, monkeypatch, rocm, arch, enabled, expected_segments, rows
):
    monkeypatch.setenv(DRAFT_FLAG, str(int(enabled)))
    platform = rocm.RocmPlatform()
    monkeypatch.setattr(backend, "current_platform", platform)
    monkeypatch.setattr(triton_attn, "current_platform", platform)
    monkeypatch.setattr(rocm, "get_cdna_version", lambda: 4 if arch == "gfx950" else 0)
    monkeypatch.setattr(triton_attn, "is_gfx1100", arch == "gfx1100")
    monkeypatch.setattr(triton_attn, "is_gfx1201", arch == "gfx1201")
    attention = KernelLaunch()
    reduction = KernelLaunch()
    monkeypatch.setattr(triton_attn, "kernel_unified_attention", attention)
    monkeypatch.setattr(triton_attn, "reduce_segments", reduction)

    config.scheduler_config.max_num_seqs = 128
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    config.compilation_config.cudagraph_capture_sizes = [16, 64, 128]
    spec = AttentionSpec(
        block_size=32, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    builder = backend.TritonAttentionMetadataBuilder(
        spec, [], config, torch.device("cpu")
    )

    single = _metadata(1, 16, causal=False)
    captured = builder.build_for_cudagraph_capture(single)
    assert captured.seq_lens is single.seq_lens
    assert captured.seq_lens.tolist() == [1]
    assert captured.softmax_segm_max.shape[0] == rows
    assert captured.softmax_segm_output.shape == (*captured.softmax_segm_max.shape, 128)
    assert captured.softmax_segm_expsum.shape == captured.softmax_segm_max.shape
    _dispatch(captured)
    grid, args = attention.calls[-1]
    assert args["USE_CAUSAL"] is False
    assert args["IS_3D"] == (expected_segments is not None)
    if expected_segments is not None:
        red_grid, red_args = reduction.calls.pop()
        assert red_grid == (16, 32)
        assert grid == (17, 2, expected_segments)
        assert (
            red_args["NUM_SEGMENTS_PER_SEQ"]
            == args["NUM_SEGMENTS_PER_SEQ"]
            == expected_segments
        )
        assert red_args["TILE_SIZE"] == args["TILE_SIZE"]
        assert red_args["WINDOW_SEGMENTS"] == args["WINDOW_SEGMENTS"]
        assert red_args["MIN_SPLIT_SEQ_LEN"] == args["MIN_SPLIT_SEQ_LEN"] == 1024
        assert args["segm_max_ptr"].numel() >= 16 * 32 * expected_segments
    assert not reduction.calls

    _dispatch(replace(captured, causal=True))
    assert not attention.calls[-1][1]["IS_3D"]
    _dispatch(replace(captured, max_query_len=17))
    assert not attention.calls[-1][1]["IS_3D"]

    for num_seqs in (4, 32, 64, 128):
        meta = builder.build(0, _metadata(num_seqs, 8, causal=False))
        _dispatch(meta)
        assert not attention.calls[-1][1]["IS_3D"]
        assert not reduction.calls

    captured_multi = builder.build_for_cudagraph_capture(_metadata(4, 8, causal=False))
    _dispatch(captured_multi)
    grid, args = attention.calls[-1]
    assert len(grid) == 2
    assert not args["USE_CAUSAL"] and not args["IS_3D"]
    assert args["segm_max_ptr"] is None
    assert not reduction.calls

    if arch == "gfx950" and enabled:
        meta = builder.build(0, _metadata(32, 1, causal=False))
        _dispatch(meta)
        assert attention.calls[-1][0] == (64, 2, 16)
        assert meta.softmax_segm_max.shape == (rows * 4, 32, 16)
        assert meta.softmax_segm_max.data_ptr() == captured.softmax_segm_max.data_ptr()

    meta = builder.build(0, _metadata(1, 16, causal=False))
    _dispatch(meta, rows=meta.softmax_segm_max.shape[0] + 1)
    assert not attention.calls[-1][1]["IS_3D"]

    _dispatch(meta, window=(2047, 0))
    grid, args = attention.calls[-1]
    assert args["WINDOW_SEGMENTS"] == enabled
    assert args["DFLASH_WINDOW_SPLIT"] == enabled
    if enabled:
        _, red_args = reduction.calls[-1]
        assert grid == (17, 2, 16)
        assert args["TILE_SIZE"] == red_args["TILE_SIZE"] == 32
        assert args["MIN_SPLIT_SEQ_LEN"] == red_args["MIN_SPLIT_SEQ_LEN"] == 4096
        assert red_args["WINDOW_SEGMENTS"] and red_args["DFLASH_WINDOW_SPLIT"]


def _mixed_draft_case(device, dtype=torch.bfloat16):
    starts = torch.tensor([0, 16, 24, 24, 25, 41], device=device, dtype=torch.int32)
    lengths = torch.tensor([32, 16, 0, 1, 0], device=device, dtype=torch.int32)
    table = torch.zeros((5, 1), device=device, dtype=torch.int32)
    q = torch.ones((44, 32, 128), device=device, dtype=dtype)
    k = q.new_ones((1, 32, 2, 128))
    v = torch.full_like(k, 0.25)
    return table, _draft_launches(q, k, v, starts, lengths, 16, 32)


def test_mixed_benchmark_stays_2d_with_split_k_scratch(monkeypatch, rocm):
    monkeypatch.setenv(DRAFT_FLAG, "1")
    monkeypatch.setattr(triton_attn, "current_platform", rocm.RocmPlatform())
    attention, reduction = KernelLaunch(), KernelLaunch()
    monkeypatch.setattr(triton_attn, "kernel_unified_attention", attention)
    monkeypatch.setattr(triton_attn, "reduce_segments", reduction)
    table, arms = _mixed_draft_case("cpu")
    arms[64](table)
    assert not attention.calls[0][1]["IS_3D"]
    assert not reduction.calls


@pytest.mark.skipif(
    not HAS_TRITON
    or not (INTERPRET or (torch.version.hip and torch.cuda.is_available())),
    reason="requires ROCm or TRITON_INTERPRET=1",
)
def test_mixed_attention_preserves_padding(monkeypatch, rocm):
    monkeypatch.setenv(DRAFT_FLAG, "1")
    monkeypatch.setattr(triton_attn, "current_platform", rocm.RocmPlatform())
    # The interpreter's dot product does not decode BF16 lanes correctly.
    table, arms = (
        _mixed_draft_case("cpu", torch.float16)
        if INTERPRET
        else _mixed_draft_case("cuda")
    )
    for segments in (0, 64):
        arm = arms[segments]
        out = arm.keywords["out"]
        out.fill_(42)
        arm(table)
        assert (out[:25] == 0.25).all()
        assert (out[25:41] == 42).all()  # A request slot with zero KV.
        assert (out[41:] == 42).all()  # Rows beyond the last query offset.
    assert arms[64].keywords["partials"][1].isnan().all()


@pytest.mark.skipif(
    not HAS_TRITON
    or not (INTERPRET or (torch.version.hip and torch.cuda.is_available())),
    reason="requires ROCm or TRITON_INTERPRET=1",
)
def test_dflash_split_k_uses_runtime_window(monkeypatch, rocm):
    monkeypatch.setenv(DRAFT_FLAG, "1")
    monkeypatch.setattr(triton_attn, "current_platform", rocm.RocmPlatform())
    device = "cpu" if INTERPRET else "cuda"
    dtype = torch.float16 if INTERPRET else torch.bfloat16
    q = torch.ones((16, 4, 16), dtype=dtype, device=device)
    k = q.new_zeros((3, 32, 1, 16))
    v = q.new_tensor([0, 0.125, 0.5]).view(3, 1, 1, 1).expand_as(k).contiguous()
    pages = (torch.arange(4096, device=device, dtype=torch.int32) % 3)[None]
    starts = torch.tensor([0, 16], dtype=torch.int32, device=device)
    seq_lens = torch.empty(1, dtype=torch.int32, device=device)
    out, ref = torch.empty_like(q), torch.empty_like(q)
    # Use the same page table, sequence-length buffer and scratch at every length.
    shape = (16, 4, 64)
    partials = torch.empty((*shape, 16), device=device)
    maxima = torch.empty(shape, device=device)
    sums = torch.empty_like(maxima)
    for seq_len in (2048, 32940, 59000, 131072):
        seq_lens.fill_(seq_len)
        maxima.fill_(torch.nan)
        args = dict(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=starts,
            max_seqlen_q=16,
            seqused_k=seq_lens,
            max_seqlen_k=131072,
            softmax_scale=0.25,
            causal=False,
            window_size=(2047, 0),
            block_table=pages,
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        triton_attn.unified_attention(**args, out=ref)
        triton_attn.unified_attention(
            **args,
            out=out,
            seq_threshold_3D=16,
            num_par_softmax_segments=64,
            softmax_segm_output=partials,
            softmax_segm_max=maxima,
            softmax_segm_expsum=sums,
        )
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=0.0)
        if seq_len == 2048:
            assert maxima.isnan().all()
        else:
            # Early full-context segments would leave these maxima empty.
            assert maxima.view(-1, 4, 16)[:16, :, 0].isfinite().all()


@pytest.mark.parametrize(
    "split_32k, split_128k, context, slots, long_split, short_split",
    [
        (0, 0, 131072, 128, 1024, 0),
        (0, 256, 131072, 512, 256, 1024),
        (256, 512, 131072, 256, 512, 256),
        (0, 2048, 131072, 64, 2048, 1024),
        (256, 2048, 131072, 256, 2048, 256),
        (0, 256, 32768, 32, 256, 1024),
    ],
)
def test_tiled_long_split_budgets(
    monkeypatch, split_32k, split_128k, context, slots, long_split, short_split
):
    tiled = glimmer_tiled_long_attention
    prefix, tail, merge = KernelLaunch(), KernelLaunch(), KernelLaunch()
    monkeypatch.setattr(tiled, "_shared_prefix", prefix)
    monkeypatch.setattr(tiled, "_ordered_tail", tail)
    monkeypatch.setattr(tiled, "_merge_long", merge)
    q = torch.empty((16, 32, 128), dtype=torch.bfloat16)
    cache = q.new_empty((1, 32, 2, 128))
    tiled.tiled_long_attention(
        q,
        cache,
        cache,
        torch.tensor([context], dtype=torch.int32),
        torch.zeros((1, context // 32), dtype=torch.int32),
        torch.empty_like(q),
        128**-0.5,
        0.0,
        None,
        None,
        split_32k=split_32k,
        split_128k=split_128k,
    )
    expected = (slots, long_split, short_split, tiled.SPLIT_32K_MAX_PREFIX)
    assert prefix.args[0][-7:-3] == expected
    assert tail.args[0][-6:-2] == merge.args[0][-6:-2] == expected
    assert prefix.calls[0][0] == (slots, 2, 1)
    assert prefix.args[0][7].shape == (16, 32, slots, 128)


@pytest.mark.parametrize(
    "enabled, gfx950, legacy, min_batch, num_seqs, window, expected",
    [
        (False, True, True, 96, 1, 2048, "row"),
        (False, True, True, 1, 1, None, "shared"),
        (True, True, True, 96, 1, 2048, "shared"),
        (True, True, True, 96, 4, 2048, "shared"),
        (True, True, True, 96, 16, 2048, "shared"),
        (True, True, False, 0, 1, 2048, "shared"),
        (True, True, True, 1, 1, None, "tiled"),
        (True, True, True, 96, 1, None, "tiled"),
        (True, True, True, 96, 4, None, "row"),
        (True, True, True, 96, 96, None, "shared"),
        (True, False, True, 96, 1, 2048, "row"),
    ],
)
def test_aiter_decode_routing(
    monkeypatch, rocm, enabled, gfx950, legacy, min_batch, num_seqs, window, expected
):
    monkeypatch.setenv(SWA_FLAG, str(int(enabled)))
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_ATTN", str(int(legacy)))
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_GFX950_SHARED_KV_MIN_BATCH", str(min_batch))
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_ROW_ATTN", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_TILED_LONG_VERIFY_SPLIT_32K", "256")
    monkeypatch.setenv(LONG_SPLIT_FLAG, "2048")
    monkeypatch.setenv("VLLM_GLIMMER_TREE_DRAFT", "0")
    monkeypatch.setenv(
        "VLLM_ROCM_GLIMMER_MI355X_AITER_UNIFIED_VERIFY", str(int(num_seqs == 16))
    )
    monkeypatch.setattr(rocm, "_ON_GFX950", gfx950)

    routes = []

    def shared_launch(*args, **kwargs):
        routes.append("shared")
        assert kwargs["window"] == (window - 1 if window is not None else -1)
        if num_seqs == 1 and window is not None:
            assert kwargs["num_splits"] is None
            assert shared.default_num_splits(num_seqs, 2, has_window=True) == 16

    def tiled_launch(*args, **kwargs):
        routes.append("tiled")
        assert kwargs["split_32k"] == 256
        assert kwargs["split_128k"] == 2048

    def row_launch(*args, **kwargs):
        routes.append("row")

    monkeypatch.setattr(shared, "gfx950_shared_kv_attention", shared_launch)
    monkeypatch.setattr(
        glimmer_tiled_long_attention, "tiled_long_attention", tiled_launch
    )
    monkeypatch.setattr(glimmer_row_attention, "row_attention", row_launch)
    impl = aiter.AiterFlashAttentionImpl(32, 128, 128**-0.5, 2, None, window, "auto")
    common = _metadata(num_seqs, 16, causal=True, seq_len=32960)
    meta = aiter.AiterFlashAttentionMetadata(
        num_actual_tokens=common.num_actual_tokens,
        query_start_loc=common.query_start_loc,
        max_seq_len=common.max_seq_len,
        seq_lens=common.seq_lens,
        slot_mapping=common.slot_mapping,
        block_table=common.block_table_tensor,
        causal=True,
        num_decodes=num_seqs,
        num_decode_tokens=common.num_actual_tokens,
        num_prefills=0,
        num_extends=0,
        num_extend_tokens=0,
        decode_metadata=aiter.AiterFlashAttentionDecodeMetadata(max_query_len=16),
        prefill_metadata=None,
        extend_metadata=None,
        k_scale=None,
        v_scale=None,
    )
    q = torch.empty((common.num_actual_tokens, 32, 128), dtype=torch.bfloat16)
    cache = torch.empty((16, 2, 32, 256), dtype=q.dtype)
    impl.forward(torch.nn.Module(), q, None, None, cache, meta, torch.empty_like(q))
    assert routes == [expected]


@pytest.mark.parametrize(
    "window,num_seqs,query_len,pad,enabled,merge,expected",
    [
        (2048, 4, 8, 0, True, False, ["fused"]),
        (2048, 4, 8, 0, False, False, ["row", "gate"]),
        (2048, 4, 8, 8, True, False, ["row", "gate"]),
        (None, 4, 8, 0, True, False, ["batch", "gate"]),
        (None, 1, 8, 0, True, False, ["tiled", "gate"]),
        pytest.param(
            2048, 1, 17, 0, True, False, ["unified", "gate"], id="unified-decode"
        ),
        (None, 4, 8, 0, False, True, ["batch-fused"]),
        (None, 4, 8, 0, True, True, ["batch-fused"]),
        (None, 4, 8, 8, True, True, ["batch", "gate"]),
    ],
)
def test_mi355x_output_gate(
    monkeypatch, rocm, window, num_seqs, query_len, pad, enabled, merge, expected
):
    from vllm.models.muse_glimmer.amd.presets import resolve_preset
    from vllm.models.muse_glimmer.common import kernels
    from vllm.v1.attention.ops import glimmer_batch_verify

    for key, value in resolve_preset("mi355x_fp4").items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_ROW_ATTN_FUSED_GATE", str(int(enabled)))
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_MERGE_PREFIX_FUSED_GATE", str(int(merge)))
    monkeypatch.setattr(rocm, "_ON_GFX950", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    common = _metadata(num_seqs, query_len, causal=True)
    meta = aiter.AiterFlashAttentionMetadata(
        num_actual_tokens=common.num_actual_tokens,
        query_start_loc=common.query_start_loc,
        max_seq_len=common.max_seq_len,
        seq_lens=common.seq_lens,
        slot_mapping=common.slot_mapping,
        block_table=common.block_table_tensor,
        causal=True,
        num_decodes=num_seqs,
        num_decode_tokens=common.num_actual_tokens,
        num_prefills=0,
        num_extends=0,
        num_extend_tokens=0,
        decode_metadata=aiter.AiterFlashAttentionDecodeMetadata(
            max_query_len=query_len
        ),
        prefill_metadata=None,
        extend_metadata=None,
        k_scale=None,
        v_scale=None,
    )

    rows = common.num_actual_tokens + pad
    q = torch.empty((rows, 32, 128), dtype=torch.bfloat16)
    gate = torch.zeros((rows, 8704), dtype=q.dtype)[:, 4608:]
    cache = torch.empty((16, 2, 32, 256), dtype=q.dtype)
    calls = []

    def row(*args, **kwargs):
        calls.append("fused" if kwargs["gate"] is gate else "row")

    def fallback(x, g, *, inplace):
        assert inplace and g is gate and x.shape == gate.shape
        calls.append("gate")
        return x.mul_(g.sigmoid())

    def unified_attention(*, out, max_seqlen_q, **kwargs):
        assert max_seqlen_q == query_len
        calls.append("unified")
        out.fill_(4)

    unified = ModuleType("aiter.ops.triton.unified_attention")
    unified.unified_attention = unified_attention
    monkeypatch.setitem(sys.modules, unified.__name__, unified)
    monkeypatch.setattr(
        aiter.rocm_aiter_ops, "is_shuffle_kv_cache_enabled", lambda: False
    )
    monkeypatch.setattr(glimmer_row_attention, "row_attention", row)
    monkeypatch.setattr(kernels, "apply_packed_gate", fallback)
    monkeypatch.setattr(
        glimmer_batch_verify,
        "batch_verify",
        lambda *a: calls.append("batch-fused" if a[-1] is gate else "batch"),
    )
    monkeypatch.setattr(
        glimmer_tiled_long_attention,
        "tiled_long_attention",
        lambda *a, **kw: calls.append("tiled"),
    )
    impl = aiter.AiterFlashAttentionImpl(32, 128, 128**-0.5, 2, None, window, "auto")
    output = torch.full_like(q, 4)
    result = impl.forward(
        torch.nn.Module(),
        q,
        None,
        None,
        cache,
        meta,
        output,
        output_gate=gate,
    )
    assert calls == expected
    assert result is output
    if "gate" in expected:
        torch.testing.assert_close(output, torch.full_like(output, 2), rtol=0, atol=0)
