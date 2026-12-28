# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for two-card RDNA large-row 2-stream TP2 AR overlap."""

from __future__ import annotations

import ast
import contextlib
import ctypes
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

try:
    import pytest
except ImportError:

    class _DummyMark:
        @staticmethod
        def parametrize(*_a, **_kw):
            return lambda fn: fn

    class _DummyPytest:
        mark = _DummyMark()

    pytest = _DummyPytest()  # type: ignore[assignment]

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _import_modules():
    try:
        from vllm import envs as _envs
        from vllm.distributed.device_communicators import rdna_ar as _rdna_ar
        from vllm.model_executor.layers.linear import (
            RowParallelLinear as _RowParallelLinear,
        )
        from vllm.models.muse_glimmer.amd import rdna_tp2_large_ar_overlap as _ov
        from vllm.models.muse_glimmer.amd.fuse_mlp import (
            GlimmerInt8Input as _GlimmerInt8Input,
        )

        return _envs, _rdna_ar, _RowParallelLinear, _ov, _GlimmerInt8Input
    except ModuleNotFoundError:
        # Lean CPU environment without full vLLM runtime dependencies (e.g. psutil).
        for mn in list(sys.modules):
            if mn == "vllm" or mn.startswith("vllm."):
                del sys.modules[mn]

        def _mk_pkg(name: str, paths: list[str] | None = None):
            m = types.ModuleType(name)
            m.__path__ = paths or []
            sys.modules[name] = m
            return m

        _mk_pkg("vllm", [str(_REPO / "vllm")])
        _mk_pkg("vllm.distributed", [str(_REPO / "vllm" / "distributed")])
        _mk_pkg(
            "vllm.distributed.device_communicators",
            [str(_REPO / "vllm" / "distributed" / "device_communicators")],
        )
        _mk_pkg("vllm.model_executor", [str(_REPO / "vllm" / "model_executor")])
        _mk_pkg(
            "vllm.model_executor.layers",
            [str(_REPO / "vllm" / "model_executor" / "layers")],
        )
        _mk_pkg("vllm.models", [str(_REPO / "vllm" / "models")])
        _mk_pkg(
            "vllm.models.muse_glimmer",
            [str(_REPO / "vllm" / "models" / "muse_glimmer")],
        )
        _mk_pkg(
            "vllm.models.muse_glimmer.amd",
            [str(_REPO / "vllm" / "models" / "muse_glimmer" / "amd")],
        )
        _mk_pkg(
            "vllm.models.muse_glimmer.common",
            [str(_REPO / "vllm" / "models" / "muse_glimmer" / "common")],
        )

        # Lightweight logger stub supporting info_once.
        logger_mod = types.ModuleType("vllm.logger")

        class _Logger(logging.Logger):
            def info_once(self, msg, *args, **kwargs):
                self.info(msg, *args, **kwargs)

        def _init_logger(name: str):
            lg = logging.getLogger(name)
            if not hasattr(lg, "info_once"):
                lg.info_once = lg.info  # type: ignore[attr-defined]
            return lg

        logger_mod.init_logger = _init_logger
        sys.modules["vllm.logger"] = logger_mod

        # Lightweight platform stub.
        plat_mod = types.ModuleType("vllm.platforms")
        plat_mod.current_platform = SimpleNamespace(is_rocm=lambda: False)
        sys.modules["vllm.platforms"] = plat_mod

        rocm_mod = types.ModuleType("vllm.platforms.rocm")
        rocm_mod._GCN_ARCH = ""
        rocm_mod.on_gfx1100 = lambda: False
        rocm_mod.on_gfx1201 = lambda: False
        rocm_mod.on_gfx1151 = lambda: False
        sys.modules["vllm.platforms.rocm"] = rocm_mod

        # Load real vllm/envs.py directly.
        spec_e = importlib.util.spec_from_file_location(
            "vllm.envs", _REPO / "vllm" / "envs.py"
        )
        assert spec_e and spec_e.loader
        envs_mod = importlib.util.module_from_spec(spec_e)
        sys.modules["vllm.envs"] = envs_mod
        spec_e.loader.exec_module(envs_mod)
        sys.modules["vllm"].envs = envs_mod

        # Stubs required by rdna_ar.py and rdna_tp2_large_ar_overlap.py.
        car_mod = types.ModuleType(
            "vllm.distributed.device_communicators.custom_all_reduce"
        )
        car_mod._all_ranks_true = lambda _g, val: bool(val)
        sys.modules[car_mod.__name__] = car_mod

        nv_mod = types.ModuleType("vllm.distributed.device_communicators.nvlink_fabric")

        class _Topo:
            INTRA_NODE = 1

        nv_mod.SymmetricMemoryTopology = _Topo
        nv_mod.get_symmetric_memory_topology = lambda _g: _Topo.INTRA_NODE
        sys.modules[nv_mod.__name__] = nv_mod

        sys.modules["vllm.distributed"].tensor_model_parallel_all_reduce = lambda x: x

        lin_mod = types.ModuleType("vllm.model_executor.layers.linear")

        class _RowParallelLinear(torch.nn.Module):
            def __init__(self, input_size, output_size, *, bias, disable_tp):
                super().__init__()

        lin_mod.RowParallelLinear = _RowParallelLinear
        sys.modules[lin_mod.__name__] = lin_mod

        spec_ar = importlib.util.spec_from_file_location(
            "vllm.distributed.device_communicators.rdna_ar",
            _REPO / "vllm" / "distributed" / "device_communicators" / "rdna_ar.py",
        )
        assert spec_ar and spec_ar.loader
        rdna_ar_mod = importlib.util.module_from_spec(spec_ar)
        sys.modules[spec_ar.name] = rdna_ar_mod
        spec_ar.loader.exec_module(rdna_ar_mod)

        # Load real fuse_mlp.py for GlimmerInt8Input.
        spec_fm = importlib.util.spec_from_file_location(
            "vllm.models.muse_glimmer.amd.fuse_mlp",
            _REPO / "vllm" / "models" / "muse_glimmer" / "amd" / "fuse_mlp.py",
        )
        assert spec_fm and spec_fm.loader
        fm_mod = importlib.util.module_from_spec(spec_fm)
        sys.modules[spec_fm.name] = fm_mod
        spec_fm.loader.exec_module(fm_mod)

        fms_mod = types.ModuleType("vllm.models.muse_glimmer.amd.fuse_mlp_serving")
        fms_mod._get_active_rdna_comm = lambda: None
        fms_mod.backend_for = lambda *_a, **_kw: None

        def _apply_int4(layer, x, *, reduce_results=True):
            _, mul, _ = layer.fractional_q4_ops
            return mul(*x, layer.weight_packed, layer.weight_scale, layer.weight_offset)

        fms_mod.apply_int4_input = _apply_int4
        sys.modules[fms_mod.__name__] = fms_mod

        kern_mod = types.ModuleType("vllm.models.muse_glimmer.common.kernels")
        kern_mod.fused_sandwich_norm = lambda *a, **kw: None
        sys.modules[kern_mod.__name__] = kern_mod

        spec_ov = importlib.util.spec_from_file_location(
            "vllm.models.muse_glimmer.amd.rdna_tp2_large_ar_overlap",
            _REPO
            / "vllm"
            / "models"
            / "muse_glimmer"
            / "amd"
            / "rdna_tp2_large_ar_overlap.py",
        )
        assert spec_ov and spec_ov.loader
        ov_mod = importlib.util.module_from_spec(spec_ov)
        sys.modules[spec_ov.name] = ov_mod
        spec_ov.loader.exec_module(ov_mod)

        return (
            envs_mod,
            rdna_ar_mod,
            _RowParallelLinear,
            ov_mod,
            fm_mod.GlimmerInt8Input,
        )


envs, rdna_ar, RowParallelLinear, ov, GlimmerInt8Input = _import_modules()


class _FakeStream:
    def __init__(self, stream_id: int = 1):
        self.cuda_stream = stream_id
        self.waited_events: list[_FakeEvent] = []

    def wait_event(self, ev: _FakeEvent) -> None:
        self.waited_events.append(ev)


class _FakeEvent:
    def __init__(self):
        self.recorded_on: list[_FakeStream] = []

    def record(self, stream: _FakeStream) -> None:
        self.recorded_on.append(stream)


class _MockLargeLib:
    """CPU ctypes emulator for `rdna_ar.hip:launch_large` with rank peer sum."""

    def __init__(self, peer_add: float = 0.25):
        self.peer_add = peer_add
        self.calls: list[tuple[int, int, int, int]] = []

    def launch_large(
        self,
        out_ptr,
        in_ptr,
        n16,
        _my_sc,
        _peer_sc,
        _my_fl,
        _peer_fl,
        _seq,
        rank,
        mode,
        blocks,
        tile_kb,
        stream,
    ):
        self.calls.append((n16, blocks, tile_kb, stream))
        nbytes = n16 * 16
        raw = ctypes.string_at(in_ptr, nbytes)
        x = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
        peer = torch.full_like(x, self.peer_add)
        y = (
            (peer.float() + x.float()).to(torch.bfloat16)
            if rank
            else (x.float() + peer.float()).to(torch.bfloat16)
        )
        ctypes.memmove(out_ptr, bytes(y.view(torch.uint8).numpy()), nbytes)


def _make_mock_rdna_comm(
    *, rank: int = 0, peer_add: float = 0.25, max_blocks: int = 24
) -> rdna_ar.RdnaAllReduce:
    ar = rdna_ar.RdnaAllReduce.__new__(rdna_ar.RdnaAllReduce)
    ar.mode = "p2p"
    ar.arch = "gfx1100"
    ar.rank = rank
    ar.call_counts = {}
    ar.fallback_counts = {}
    ar._logged_fallbacks = set()
    ar.lib = _MockLargeLib(peer_add=peer_add)
    ar.large_enabled = True
    ar.large_mode = 4
    ar.large_min_bytes = 512 * 1024
    ar.max_bytes = 64 * 1024 * 1024
    ar.large_max_blocks = max_blocks
    ar.large_active_blocks = max_blocks
    ar.large_tile_kb = 64
    ar.large_my_scratch = 0
    ar.large_peer_scratch = 0
    ar.large_my_flags = 0
    ar.large_peer_flags = 0
    ar.large_seq = torch.zeros(max_blocks, dtype=torch.int32)
    ar._overlap_stream = _FakeStream(stream_id=77)
    return ar


def test_overlap_env_defaults_off_and_registered(monkeypatch):
    for var in (
        "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP",
        "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS",
        "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M",
    ):
        monkeypatch.delenv(var, raising=False)
        assert var in envs.environment_variables

    assert envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP == 0
    assert envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS == 8
    assert envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M == 1024

    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP", "2")
    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS", "12")
    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M", "512")
    assert envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP == 2
    assert envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS == 12
    assert envs.VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M == 512


def test_choose_split_row_shapes():
    min_b = 512 * 1024
    assert ov.choose_split_row(64, min_bytes=min_b) is None
    assert ov.choose_split_row(128, min_bytes=min_b) == 64
    assert ov.choose_split_row(512, min_bytes=min_b) == 256
    assert ov.choose_split_row(1024, min_bytes=min_b) == 512
    assert ov.choose_split_row(2048, min_bytes=min_b) == 1024
    assert ov.choose_split_row(2048, min_bytes=min_b, split_pct=25) == 512
    # Non-power-of-two vision token count (e.g., 1080p ~ 1377 tokens).
    m0 = ov.choose_split_row(1377, min_bytes=min_b)
    assert m0 == 640
    assert (1377 - m0) * 6656 * 2 > min_b


def test_reduce_large_on_stream_inplace_and_blocks_override():
    ar = _make_mock_rdna_comm(rank=0, peer_add=0.5, max_blocks=24)
    stream = _FakeStream(stream_id=99)
    x = torch.randn((128, 6656), dtype=torch.bfloat16)
    full_out = torch.zeros((256, 6656), dtype=torch.bfloat16)
    out_slice = full_out[128:256]

    res = ar.reduce_large_on_stream(x, stream=stream, blocks=8, out=out_slice)
    assert res is out_slice
    # Does NOT mutate large_active_blocks for non-overlapped callers.
    assert ar.large_active_blocks == 24
    assert ar.lib.calls == [(x.nbytes // 16, 8, 64, 99)]
    assert ar.call_counts["reduce_large_overlap_bf16"] == 1
    expected = (x.float() + 0.5).to(torch.bfloat16)
    torch.testing.assert_close(full_out[128:256], expected, atol=0, rtol=0)
    assert torch.count_nonzero(full_out[:128]).item() == 0

    # Rejects below-threshold or wrong-dtype inputs cleanly.
    assert ar.reduce_large_on_stream(x[:16], stream=stream, blocks=8) is None
    assert ar.reduce_large_on_stream(x.float(), stream=stream, blocks=8) is None


class _FakeNorm(torch.nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(width, dtype=torch.float32) * 0.1)
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv * (self.weight + 1.0)).to(torch.bfloat16)


def _cpu_act_quant(x: torch.Tensor):
    xf = x.float()
    amax = xf.abs().amax(dim=-1)
    scale = (amax / 127.0).clamp(min=2.0**-24).to(torch.float16).to(torch.float32)
    q = torch.round(xf / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    sx = q.view(x.shape[0], -1, 256).sum(dim=2, dtype=torch.int32)
    return q, scale, sx


def _cpu_multiply(qx, xs, sx, qw, ws, off):
    # Deterministic row-independent mock INT4 multiply (FP64 avoids OpenBLAS
    # M-tiling K-order drift between full M and subtile M/2).
    x_deq = qx.double() * xs.double().unsqueeze(-1)
    return (x_deq @ qw.double().t()).to(torch.bfloat16)


class _FakeInt4Linear(torch.nn.Module):
    def __init__(self, k: int, n: int, *, tp_size: int = 2, is_row: bool = False):
        super().__init__()
        self.weight_packed = torch.randn((n, k), dtype=torch.bfloat16) * (k**-0.5)
        self.weight_scale = torch.ones((n, k // 256), dtype=torch.float16)
        self.weight_offset = torch.zeros((n, k // 256), dtype=torch.float16)
        self.fractional_q4_ops = (_cpu_act_quant, _cpu_multiply, None)
        self.tp_size = tp_size
        self.reduce_results = is_row
        self.bias = None
        self.glimmer_native_int4 = True
        self.requires_unquantized_input = False


class _FakeMLP(torch.nn.Module):
    def __init__(self, hidden: int = 6656, inter: int = 1024):
        super().__init__()
        self.gate_up_proj = _FakeInt4Linear(hidden, 2 * inter, tp_size=2, is_row=False)
        self.down_proj = _FakeInt4Linear(inter, hidden, tp_size=2, is_row=True)

    def forward(self, x: GlimmerInt8Input, *, reduce_output: bool = True):
        gu = _cpu_multiply(
            *x,
            self.gate_up_proj.weight_packed,
            self.gate_up_proj.weight_scale,
            self.gate_up_proj.weight_offset,
        )
        g, u = gu.chunk(2, dim=-1)
        h = (torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16)
        down_in = GlimmerInt8Input(*_cpu_act_quant(h))
        out = _cpu_multiply(
            *down_in,
            self.down_proj.weight_packed,
            self.down_proj.weight_scale,
            self.down_proj.weight_offset,
        )
        assert not reduce_output
        return out


def _cpu_sandwich_ref(x, res, post, pre):
    res_new = (res.float() + post(x).float()).to(torch.bfloat16)
    normed = pre(res_new)
    return normed, res_new


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("m", [128, 256, 321])
@pytest.mark.parametrize("has_next", [True, False])
def test_run_overlap_post_attn_block_exact_parity(mode, m, has_next):
    torch.manual_seed(42 + mode * 100 + m)
    hidden = 6656
    peer_add = 0.125
    ar = _make_mock_rdna_comm(rank=0, peer_add=peer_add)

    o_proj = _FakeInt4Linear(2048, hidden, tp_size=2, is_row=True)
    mlp = _FakeMLP(hidden=hidden, inter=512)
    next_qkv = _FakeInt4Linear(hidden, 512, tp_size=2, is_row=False)
    post_attn = _FakeNorm(hidden)
    pre_ffn = _FakeNorm(hidden)
    post_ffn = _FakeNorm(hidden)
    next_in_norm = _FakeNorm(hidden) if has_next else None

    o_raw = torch.randn((m, 2048), dtype=torch.bfloat16)
    o_in = GlimmerInt8Input(*_cpu_act_quant(o_raw))
    residual = torch.randn((m, hidden), dtype=torch.bfloat16)

    # Sequential exact reference
    o_part_ref = _cpu_multiply(
        *o_in, o_proj.weight_packed, o_proj.weight_scale, o_proj.weight_offset
    )
    o_sum_ref = (o_part_ref.float() + peer_add).to(torch.bfloat16)
    mlp_norm_ref, res_mid_ref = _cpu_sandwich_ref(
        o_sum_ref, residual, post_attn, pre_ffn
    )
    mlp_in_ref = GlimmerInt8Input(*_cpu_act_quant(mlp_norm_ref))
    down_part_ref = mlp(mlp_in_ref, reduce_output=False)
    down_sum_ref = (down_part_ref.float() + peer_add).to(torch.bfloat16)
    if has_next:
        next_norm_ref, hidden_ref = _cpu_sandwich_ref(
            down_sum_ref, res_mid_ref, post_ffn, next_in_norm
        )
        next_in_ref = GlimmerInt8Input(*_cpu_act_quant(next_norm_ref))
        next_qkv_ref = _cpu_multiply(
            *next_in_ref,
            next_qkv.weight_packed,
            next_qkv.weight_scale,
            next_qkv.weight_offset,
        )
    else:
        hidden_ref = res_mid_ref + post_ffn(down_sum_ref)
        next_in_ref = None
        next_qkv_ref = None

    compute_stream = _FakeStream(stream_id=1)

    @contextlib.contextmanager
    def _fake_stream_ctx(_s):
        yield

    def _fake_fused_sandwich(x_s, r_s, pw, w, peps, eps):
        # Match _cpu_sandwich_ref exactly.
        p = _FakeNorm(hidden, peps)
        p.weight.data.copy_(pw)
        n = _FakeNorm(hidden, eps)
        n.weight.data.copy_(w)
        return _cpu_sandwich_ref(x_s, r_s, p, n)

    with (
        mock.patch.object(torch.cuda, "current_stream", return_value=compute_stream),
        mock.patch.object(torch.cuda, "stream", side_effect=_fake_stream_ctx),
        mock.patch.object(torch.cuda, "Event", side_effect=_FakeEvent),
        mock.patch.object(torch.Tensor, "record_stream", lambda self, s: None),
        mock.patch(
            "vllm.models.muse_glimmer.common.kernels.fused_sandwich_norm",
            side_effect=_fake_fused_sandwich,
        ),
    ):
        hidden_got, next_got = ov.run_overlap_post_attn_block(
            o_in,
            residual,
            o_proj=o_proj,
            post_attn_norm=post_attn,
            pre_ffn_norm=pre_ffn,
            mlp=mlp,
            post_ffn_norm=post_ffn,
            next_input_norm=next_in_norm,
            next_qkv_proj=next_qkv if has_next else None,
            mode=mode,
            blocks=8,
            rdna_comm=ar,
            backend_override="fallback",
        )

    # All 4 subtile ARs ran on comm_stream (stream_id=77) with blocks=8.
    assert len(ar.lib.calls) == 4
    assert all(blk == 8 and st == 77 for _, blk, _, st in ar.lib.calls)
    # Bit-exact hidden_states (preserves all 5 drafter taps!).
    assert torch.equal(hidden_got.view(torch.uint16), hidden_ref.view(torch.uint16))

    if not has_next:
        assert next_got is None
    elif mode == 1:
        assert isinstance(next_got, GlimmerInt8Input)
        assert torch.equal(next_got.codes, next_in_ref.codes)
        assert torch.equal(next_got.scale, next_in_ref.scale)
        assert torch.equal(next_got.sums, next_in_ref.sums)
    else:
        assert isinstance(next_got, ov.PrecomputedQKV)
        assert torch.equal(
            next_got.qkv.view(torch.uint16), next_qkv_ref.view(torch.uint16)
        )


def test_overlap_guards_capture_and_env(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP", "0")
    dummy_layer = SimpleNamespace()
    assert (
        ov.rdna_tp2_large_ar_overlap_enabled(
            dummy_layer,
            2048,
            residual=torch.empty((2048, 6656), dtype=torch.bfloat16),
            next_input_norm=None,
            next_qkv_proj=None,
        )
        == 0
    )

    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP", "2")
    # Below MIN_M (default 1024) must return 0.
    assert (
        ov.rdna_tp2_large_ar_overlap_enabled(
            dummy_layer,
            512,
            residual=torch.empty((512, 6656), dtype=torch.bfloat16),
            next_input_norm=None,
            next_qkv_proj=None,
        )
        == 0
    )

    # Active stream capture (decode FULL CUDA graphs) must return 0.
    fake_res = mock.MagicMock()
    fake_res.is_cuda = True
    fake_res.dtype = torch.bfloat16
    fake_res.ndim = 2
    fake_res.shape = (2048, 6656)
    fake_res.is_contiguous.return_value = True
    fake_res.data_ptr.return_value = 0x1000
    with (
        mock.patch.object(ov.current_platform, "is_rocm", return_value=True),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
    ):
        monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_KERNELS", "1")
        monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_TP", "1")
        assert (
            ov.rdna_tp2_large_ar_overlap_enabled(
                dummy_layer,
                2048,
                residual=fake_res,
                next_input_norm=None,
                next_qkv_proj=None,
            )
            == 0
        )

    # Verify RowParallelLinear guard type stays intact.
    assert issubclass(RowParallelLinear, torch.nn.Module)


def test_overlap_enabled_positive_and_final_layer_downgrade(monkeypatch):
    class _RowProj(RowParallelLinear):
        def __init__(self):
            super().__init__(2, 2, bias=False, disable_tp=True)
            self.tp_size = 2
            self.reduce_results = True
            self.bias = None
            self.glimmer_native_int4 = True
            self.requires_unquantized_input = False

    class _ColProj(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tp_size = 2
            self.bias = None
            self.glimmer_native_int4 = True
            self.requires_unquantized_input = False

    from tests.single_rank_group import SingleRankGroup, override_parallel_groups

    with override_parallel_groups(SingleRankGroup()):
        layer = SimpleNamespace(
            self_attn=SimpleNamespace(output_gate_proj=None, o_proj=_RowProj()),
            mlp=SimpleNamespace(gate_up_proj=_ColProj(), down_proj=_RowProj()),
        )
    next_norm = SimpleNamespace(weight=torch.ones(6656), variance_epsilon=1e-6)
    next_qkv = _ColProj()
    ar = _make_mock_rdna_comm()

    fake_res = mock.MagicMock()
    fake_res.is_cuda = True
    fake_res.dtype = torch.bfloat16
    fake_res.ndim = 2
    fake_res.shape = (2048, 6656)
    fake_res.is_contiguous.return_value = True
    fake_res.data_ptr.return_value = 0x1000

    monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_KERNELS", "1")
    monkeypatch.setenv("VLLM_ROCM_GLIMMER_INT4_TP", "1")
    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP", "2")
    monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M", "1024")

    int4_stub = types.ModuleType("vllm.models.muse_glimmer.amd.int4")
    int4_stub.has_cached_bf16_route = lambda *_a, **_kw: False
    rdna3_stub = types.ModuleType("vllm.models.muse_glimmer.amd.int4_rdna3")
    rdna3_stub._has_flydsl = lambda: True

    with (
        mock.patch.dict(
            sys.modules,
            {
                "vllm.models.muse_glimmer.amd.int4": int4_stub,
                "vllm.models.muse_glimmer.amd.int4_rdna3": rdna3_stub,
            },
        ),
        mock.patch.object(ov.current_platform, "is_rocm", return_value=True),
        mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        mock.patch.object(ov, "_get_active_rdna_comm", return_value=ar),
        mock.patch("vllm.platforms.rocm.on_gfx1100", return_value=True),
        mock.patch("vllm.platforms.rocm.on_gfx1201", return_value=False),
    ):
        # Full Mode 2 when next_input_norm and next_qkv_proj are present.
        assert (
            ov.rdna_tp2_large_ar_overlap_enabled(
                layer,
                2048,
                residual=fake_res,
                next_input_norm=next_norm,
                next_qkv_proj=next_qkv,
            )
            == 2
        )
        # Final layer (next_input_norm=None) gracefully downgrades to Mode 1.
        assert (
            ov.rdna_tp2_large_ar_overlap_enabled(
                layer,
                2048,
                residual=fake_res,
                next_input_norm=None,
                next_qkv_proj=None,
            )
            == 1
        )
        # Mode 1 stays Mode 1.
        monkeypatch.setenv("VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP", "1")
        assert (
            ov.rdna_tp2_large_ar_overlap_enabled(
                layer,
                2048,
                residual=fake_res,
                next_input_norm=next_norm,
                next_qkv_proj=next_qkv,
            )
            == 1
        )


def test_envs_and_model_ast_wiring():
    envs_src = (_REPO / "vllm" / "envs.py").read_text()
    for name in (
        "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP",
        "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_BLOCKS",
        "VLLM_ROCM_RDNA_TP2_LARGE_AR_OVERLAP_MIN_M",
    ):
        assert envs_src.count(name) >= 3
        assert name in envs.environment_variables

    # Ensure model.py parses cleanly and wires single-execution pre-o path.
    model_tree = ast.parse(
        (_REPO / "vllm" / "models" / "muse_glimmer" / "common" / "model.py").read_text()
    )
    fn_names = {n.name for n in ast.walk(model_tree) if isinstance(n, ast.FunctionDef)}
    assert "_forward_attn_and_gate" in fn_names
    assert "forward_packed_o_int8_input" in fn_names
    assert "_finish_o_proj" in fn_names


def _run_standalone() -> None:
    class _Monkey:
        def __init__(self):
            self._saved: dict[str, str | None] = {}

        def setenv(self, k: str, v: str) -> None:
            if k not in self._saved:
                self._saved[k] = os.environ.get(k)
            os.environ[k] = v

        def delenv(self, k: str, raising: bool = True) -> None:
            if k not in self._saved:
                self._saved[k] = os.environ.get(k)
            os.environ.pop(k, None)

        def undo(self) -> None:
            for k, v in self._saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    mp = _Monkey()
    try:
        test_overlap_env_defaults_off_and_registered(mp)
    finally:
        mp.undo()
    test_choose_split_row_shapes()
    test_reduce_large_on_stream_inplace_and_blocks_override()
    n_exact = 0
    for mode in (1, 2):
        for m in (128, 256, 321):
            for has_next in (True, False):
                test_run_overlap_post_attn_block_exact_parity(mode, m, has_next)
                n_exact += 1
    mp2 = _Monkey()
    try:
        test_overlap_guards_capture_and_env(mp2)
    finally:
        mp2.undo()
    mp3 = _Monkey()
    try:
        test_overlap_enabled_positive_and_final_layer_downgrade(mp3)
    finally:
        mp3.undo()
    test_envs_and_model_ast_wiring()
    print(
        f"ALL RDNA TP2 LARGE-AR OVERLAP UNIT TESTS PASS ({n_exact} exact parity cases)"
    )


if __name__ == "__main__":
    _run_standalone()
