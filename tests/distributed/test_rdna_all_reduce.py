# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests and 2-GPU silicon tests for two-card RDNA all-reduce/all-gather.

CPU unit tests run without a GPU (env defaults, arch detection, cache isolation,
bidirectional P2P selection, fallback logging, 16-byte small peak-gather padding,
and BF16/FP32 dispatch exactness).

2-GPU silicon tests run on paired gfx1201 (R9700) or gfx1100 (RX 7900 XTX)
devices, verifying p2p & shm modes, BF16 & FP32 sums across Glimmer TP2 shapes
([1, 6656], [16, 6656], [64, 6656], [2048, 6656] large ring), small peak gathers
([1], [3], [16], [64], [1, 1], [16, 1]), and 32/32 HIP graph replays.

Run timing comparison vs RCCL directly on a 2-GPU RDNA box:
    python tests/distributed/test_rdna_all_reduce.py --bench --mode auto
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from vllm import envs
from vllm.distributed.device_communicators import rdna_ar
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
)
from vllm.platforms import current_platform

# ---------------------------------------------------------------------------
# CPU-only unit tests (no GPU required)
# ---------------------------------------------------------------------------


def test_rdna_env_switches_default_off(monkeypatch):
    for var in (
        "VLLM_ROCM_RDNA_ALLREDUCE",
        "VLLM_ROCM_RDNA_ALLREDUCE_LARGE",
        "VLLM_ROCM_RDNA_ALLREDUCE_FP32",
        "VLLM_ROCM_RDNA_FAST_GATHER",
        "VLLM_ROCM_ML5_GFX1201_FAST_GATHER",
        "VLLM_ROCM_RDNA_PAIR_REDUCE",
    ):
        monkeypatch.delenv(var, raising=False)

    assert envs.VLLM_ROCM_RDNA_ALLREDUCE == "off"
    assert envs.VLLM_ROCM_RDNA_ALLREDUCE_LARGE is False
    assert envs.VLLM_ROCM_RDNA_ALLREDUCE_FP32 is False
    assert envs.VLLM_ROCM_RDNA_AR_MID_MIN_BYTES == 65536
    assert envs.VLLM_ROCM_RDNA_FAST_GATHER is False
    assert envs.VLLM_ROCM_ML5_GFX1201_FAST_GATHER is False
    assert envs.VLLM_ROCM_RDNA_PAIR_REDUCE is False

    monkeypatch.setenv("VLLM_ROCM_RDNA_ALLREDUCE", "")
    assert envs.VLLM_ROCM_RDNA_ALLREDUCE == "off"

    for choice in ("off", "auto", "p2p", "push", "shm"):
        monkeypatch.setenv("VLLM_ROCM_RDNA_ALLREDUCE", choice)
        assert choice == envs.VLLM_ROCM_RDNA_ALLREDUCE

    monkeypatch.setenv("VLLM_ROCM_RDNA_ALLREDUCE", "bogus_mode")
    with pytest.raises(ValueError, match="VLLM_ROCM_RDNA_ALLREDUCE"):
        _ = envs.VLLM_ROCM_RDNA_ALLREDUCE

    monkeypatch.setenv("VLLM_ROCM_RDNA_ALLREDUCE_LARGE", "1")
    assert envs.VLLM_ROCM_RDNA_ALLREDUCE_LARGE is True
    monkeypatch.setenv("VLLM_ROCM_RDNA_ALLREDUCE_LARGE", "0")
    assert envs.VLLM_ROCM_RDNA_ALLREDUCE_LARGE is False
    monkeypatch.setenv("VLLM_ROCM_RDNA_ALLREDUCE_LARGE", "plain_push")
    assert envs.VLLM_ROCM_RDNA_ALLREDUCE_LARGE is True

    monkeypatch.setenv("VLLM_ROCM_RDNA_ALLREDUCE_FP32", "1")
    assert envs.VLLM_ROCM_RDNA_ALLREDUCE_FP32 is True
    monkeypatch.setenv("VLLM_ROCM_RDNA_FAST_GATHER", "1")
    assert envs.VLLM_ROCM_RDNA_FAST_GATHER is True


def test_rdna_arch_normalization_and_cache_isolation(tmp_path, monkeypatch):
    assert rdna_ar.normalize_rdna_arch("gfx1201") == "gfx1201"
    assert rdna_ar.normalize_rdna_arch("gfx1201:xnack-") == "gfx1201"
    assert rdna_ar.normalize_rdna_arch("gfx1100:sramecc-:xnack-") == "gfx1100"
    assert rdna_ar.normalize_rdna_arch("gfx950") is None
    assert rdna_ar.normalize_rdna_arch("gfx942") is None
    assert rdna_ar.normalize_rdna_arch("gfx1151") is None
    assert rdna_ar.normalize_rdna_arch("") is None

    monkeypatch.setenv("VLLM_ROCM_RDNA_AR_CACHE_DIR", str(tmp_path))
    source = Path(rdna_ar.__file__).with_suffix(".hip")
    p1201 = rdna_ar._cache_so_path(source, "gfx1201", True, True, False, True, "hipcc")
    p1100 = rdna_ar._cache_so_path(source, "gfx1100", True, True, False, True, "hipcc")
    p1201_nofp32 = rdna_ar._cache_so_path(
        source, "gfx1201", True, True, False, False, "hipcc"
    )
    assert p1201 is not None and p1100 is not None and p1201_nofp32 is not None
    assert p1201 != p1100
    assert p1201 != p1201_nofp32
    assert "gfx1201" in str(p1201)
    assert "gfx1100" in str(p1100)


@pytest.mark.parametrize(
    ("req_mode", "p2p_01", "p2p_10", "expected"),
    [
        ("off", True, True, "off"),
        ("", True, True, "off"),
        ("shm", False, False, "shm"),
        ("auto", True, True, "p2p"),
        ("auto", True, False, "shm"),
        ("auto", False, True, "shm"),
        ("auto", False, False, "shm"),
        ("p2p", True, True, "p2p"),
        ("push", True, True, "p2p"),
        ("p2p", True, False, "off"),
        ("p2p", False, False, "off"),
    ],
)
def test_select_backend_bidirectional_p2p(req_mode, p2p_01, p2p_10, expected):
    def fake_can_p2p(src: int, dst: int) -> bool:
        return p2p_01 if (src, dst) == (0, 1) else p2p_10

    def fake_all_gather_obj(out_list, obj, group=None):
        out_list[0] = 0
        out_list[1] = 1

    with (
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(dist, "get_rank", return_value=0),
        mock.patch.object(dist, "all_gather_object", side_effect=fake_all_gather_obj),
        mock.patch.object(
            rdna_ar,
            "get_symmetric_memory_topology",
            return_value=SymmetricMemoryTopology.INTRA_NODE,
        ),
        mock.patch.object(torch.accelerator, "current_device_index", return_value=0),
        mock.patch.object(
            torch.cuda, "can_device_access_peer", side_effect=fake_can_p2p
        ),
        mock.patch.object(
            rdna_ar,
            "_all_ranks_true",
            side_effect=lambda _g, val: bool(val),
        ),
    ):
        assert rdna_ar.select_backend(object(), req_mode) == expected


class _MockHostLib:
    """In-memory CPU emulator of rdna_ar.hip ctypes symbols for unit testing."""

    def __init__(self, peer_bytes: bytes | None = None):
        self.peer_bytes = peer_bytes
        self.calls: list[tuple] = []

    def _copy_in(self, ptr: int, nbytes: int) -> bytes:
        return ctypes.string_at(ptr, nbytes)

    def _write_out(self, ptr: int, data: bytes) -> None:
        ctypes.memmove(ptr, data, len(data))

    def launch(self, out_ptr, in_ptr, n16, rx, tx, state, rank, stream):
        self.calls.append(("launch", n16))
        nbytes = n16 * 16
        a = torch.frombuffer(
            bytearray(self._copy_in(in_ptr, nbytes)), dtype=torch.bfloat16
        )
        b_raw = (
            self.peer_bytes[:nbytes]
            if self.peer_bytes is not None
            else self._copy_in(in_ptr, nbytes)
        )
        b = torch.frombuffer(bytearray(b_raw), dtype=torch.bfloat16)
        y = (
            (b.float() + a.float()).to(torch.bfloat16)
            if rank
            else (a.float() + b.float()).to(torch.bfloat16)
        )
        self._write_out(out_ptr, bytes(y.view(torch.uint8).numpy()))

    def launch_f32(self, out_ptr, in_ptr, n16, rx, tx, state, rank, stream):
        self.calls.append(("launch_f32", n16))
        nbytes = n16 * 16
        a = torch.frombuffer(
            bytearray(self._copy_in(in_ptr, nbytes)), dtype=torch.float32
        )
        b_raw = (
            self.peer_bytes[:nbytes]
            if self.peer_bytes is not None
            else self._copy_in(in_ptr, nbytes)
        )
        b = torch.frombuffer(bytearray(b_raw), dtype=torch.float32)
        y = (b + a) if rank else (a + b)
        self._write_out(out_ptr, bytes(y.view(torch.uint8).numpy()))

    def launch_sync(self, in_ptr, n16, rx, tx, state, rank, stream):
        self.calls.append(("launch_sync", n16))

    def launch_mid_sync(self, in_ptr, n16, *_args):
        self.calls.append(("launch_mid_sync", n16))

    def launch_mid(self, out_ptr, in_ptr, n16, *_args):
        self.calls.append(("launch_mid", n16))
        self.launch(out_ptr, in_ptr, n16, 0, 0, 0, _args[5], 0)

    def launch_mid_f32(self, out_ptr, in_ptr, n16, *_args):
        self.calls.append(("launch_mid_f32", n16))
        self.launch_f32(out_ptr, in_ptr, n16, 0, 0, 0, _args[5], 0)

    def launch_large(self, out_ptr, in_ptr, n16, *_args):
        self.calls.append(("launch_large", n16))
        self.launch(out_ptr, in_ptr, n16, 0, 0, 0, _args[5], 0)

    def launch_large_f32(self, out_ptr, in_ptr, n16, *_args):
        self.calls.append(("launch_large_f32", n16))
        self.launch_f32(out_ptr, in_ptr, n16, 0, 0, 0, _args[5], 0)

    def launch_gather(self, out_ptr, in_ptr, n16, width16, rx, tx, state, rank, stream):
        self.calls.append(("launch_gather", n16, width16))
        self._do_gather_bytes(out_ptr, in_ptr, n16 * 16, width16 * 16, rank)

    def launch_gather_bytes(
        self, out_ptr, in_ptr, raw_bytes, row_bytes, rx, tx, state, rank, stream
    ):
        self.calls.append(("launch_gather_bytes", raw_bytes, row_bytes))
        self._do_gather_bytes(out_ptr, in_ptr, raw_bytes, row_bytes, rank)

    def _do_gather_bytes(self, out_ptr, in_ptr, raw_bytes, row_bytes, rank):
        rows = raw_bytes // row_bytes
        loc = self._copy_in(in_ptr, raw_bytes)
        peer = self.peer_bytes[:raw_bytes] if self.peer_bytes is not None else loc
        out = bytearray(2 * raw_bytes)
        for r in range(rows):
            src_off = r * row_bytes
            dst_off = 2 * r * row_bytes
            r0 = (
                loc[src_off : src_off + row_bytes]
                if rank == 0
                else peer[src_off : src_off + row_bytes]
            )
            r1 = (
                peer[src_off : src_off + row_bytes]
                if rank == 0
                else loc[src_off : src_off + row_bytes]
            )
            out[dst_off : dst_off + row_bytes] = r0
            out[dst_off + row_bytes : dst_off + 2 * row_bytes] = r1
        self._write_out(out_ptr, bytes(out))


def _make_mock_ar(
    *,
    rank: int = 0,
    can_fp32: bool = True,
    can_gather: bool = True,
    large_enabled: bool = True,
    peer_bytes: bytes | None = None,
) -> rdna_ar.RdnaAllReduce:
    ar = rdna_ar.RdnaAllReduce.__new__(rdna_ar.RdnaAllReduce)
    ar.mode = "p2p"
    ar.arch = "gfx1201"
    ar.rank = rank
    ar.can_fp32 = can_fp32
    ar.can_gather = can_gather
    ar.can_pair = False
    ar.fallback_counts = {}
    ar.call_counts = {}
    ar._logged_fallbacks = set()
    ar.lib = _MockHostLib(peer_bytes=peer_bytes)
    ar.bufs = [0, 0]
    ar.state = torch.zeros(16, dtype=torch.int32)
    ar.host = None
    ar._small_ipc_my = 0
    ar._small_ipc_peer = 0
    ar.slot_stride_bytes = 532496
    ar._small_rx_view = torch.zeros(2 * 532496, dtype=torch.uint8)
    ar.mid_enabled = True
    ar.mid_min_bytes = 65536
    ar.mid_coded = False
    ar.mid_my_scratch = 0
    ar.mid_peer_scratch = 0
    ar.mid_my_flags = 0
    ar.mid_peer_flags = 0
    ar.mid_seq = torch.zeros(32, dtype=torch.int32)
    ar.mid_sync_enabled = True
    ar.mid_sync_my_scratch = 0
    ar.mid_sync_peer_scratch = 0
    ar.mid_sync_my_flags = 0
    ar.mid_sync_peer_flags = 0
    ar.mid_sync_seq = torch.zeros(32, dtype=torch.int32)
    ar._mid_sync_rx_view = torch.zeros(4 * 524288, dtype=torch.uint8)
    ar.large_enabled = large_enabled
    ar.large_mode = 4 if large_enabled else 0
    ar.large_min_bytes = rdna_ar._SMALL_MAX_BYTES
    ar.large_active_blocks = 8
    ar.large_max_blocks = 8
    ar.large_tile_kb = 64
    ar.max_bytes = (
        rdna_ar._LARGE_DEFAULT_MAX_BYTES if large_enabled else rdna_ar._SMALL_MAX_BYTES
    )
    ar.large_my_scratch = 0
    ar.large_peer_scratch = 0
    ar.large_my_flags = 0
    ar.large_peer_flags = 0
    ar.large_seq = torch.zeros(8, dtype=torch.int32)
    return ar


def test_cpu_fallback_logging_and_counters(caplog):
    ar = _make_mock_ar(can_fp32=False, can_gather=True, large_enabled=False)
    fake_stream = SimpleNamespace(cuda_stream=0)
    with (
        mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        caplog.at_level(logging.WARNING, logger=rdna_ar.__name__),
    ):
        # 1. FP32 rejected when can_fp32=False
        x_f32 = torch.ones((1, 6656), dtype=torch.float32)
        assert ar.reduce(x_f32) is None
        assert ar.fallback_counts["reduce:fp32_disabled"] == 1

        # 2. Non-contiguous rejected
        x_nc = torch.ones((16, 16), dtype=torch.bfloat16).t()
        assert ar.reduce(x_nc) is None
        assert ar.fallback_counts["reduce:non_contiguous"] == 1

        # 3. Misaligned pointer rejected
        buf = torch.ones(64, dtype=torch.bfloat16)
        assert ar.reduce(buf[1:9]) is None
        assert ar.fallback_counts["reduce:ptr_not_16B_aligned"] == 1

        # 4. Non-16B-multiple nbytes rejected
        assert ar.reduce(torch.ones(6, dtype=torch.bfloat16)) is None
        assert ar.fallback_counts["reduce:nbytes_not_16B_multiple"] == 1

        # 5. Oversized rejected when large disabled
        assert ar.reduce(torch.ones((64, 6656), dtype=torch.bfloat16)) is None
        assert any(
            k.startswith("reduce:exceeds_max_bytes_") for k in ar.fallback_counts
        )

        # 6. Unsupported dtype rejected
        assert ar.reduce(torch.ones(16, dtype=torch.float16)) is None
        assert any("unsupported_dtype" in k for k in ar.fallback_counts)

    # Every fallback emitted a warning message (no silent fallbacks).
    assert len(caplog.records) >= 6


@pytest.mark.parametrize(
    ("shape", "dtype", "dim", "expected_call"),
    [
        ((1,), torch.float32, 0, "gather_bytes"),
        ((3,), torch.float32, 0, "gather_bytes"),
        ((4,), torch.float32, 0, "gather_direct"),
        ((16,), torch.float32, 0, "gather_direct"),
        ((64,), torch.float32, 0, "gather_direct"),
        ((1,), torch.bfloat16, 0, "gather_bytes"),
        ((5,), torch.bfloat16, 0, "gather_bytes"),
        ((16,), torch.bfloat16, 0, "gather_direct"),
        ((1, 1), torch.float32, -1, "gather_bytes"),
        ((16, 1), torch.float32, -1, "gather_bytes"),
        ((64, 1), torch.float32, -1, "gather_bytes"),
        ((16, 1), torch.bfloat16, -1, "gather_bytes"),
        ((4, 8), torch.bfloat16, -1, "gather_direct"),
    ],
)
def test_cpu_small_peak_gather_padding_exactness(shape, dtype, dim, expected_call):
    torch.manual_seed(1234)
    r0 = torch.randn(shape, dtype=dtype)
    r1 = torch.randn(shape, dtype=dtype)
    expected = torch.cat((r0, r1), dim=dim)

    peer_flat = bytes(r1.reshape(-1).view(torch.uint8).numpy())

    fake_stream = SimpleNamespace(cuda_stream=0)
    with mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream):
        ar = _make_mock_ar(rank=0, can_gather=True, peer_bytes=peer_flat)
        out = ar.gather(r0, dim)
        assert out is not None
        assert ar.fallback_counts == {}
        assert ar.call_counts.get(expected_call, 0) == 1
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("shape", "dtype", "expected_call"),
    [
        ((1, 6656), torch.bfloat16, "reduce_small_bf16"),
        ((16, 6656), torch.bfloat16, "reduce_mid_bf16"),
        ((32768,), torch.bfloat16, "reduce_mid_bf16"),
        ((262144,), torch.bfloat16, "reduce_mid_bf16"),
        ((64, 6656), torch.bfloat16, "reduce_large_bf16"),
        ((1, 6656), torch.float32, "reduce_small_fp32"),
        ((16, 6656), torch.float32, "reduce_mid_fp32"),
        ((131072,), torch.float32, "reduce_mid_fp32"),
        ((64, 6656), torch.float32, "reduce_large_fp32"),
    ],
)
def test_cpu_bf16_and_fp32_reduce_dispatch_exactness(shape, dtype, expected_call):
    torch.manual_seed(42)
    r0 = torch.randn(shape, dtype=dtype)
    r1 = torch.randn(shape, dtype=dtype)
    expected = (r0.float() + r1.float()).to(dtype)

    peer_bytes = bytes(r1.reshape(-1).view(torch.uint8).numpy())
    fake_stream = SimpleNamespace(cuda_stream=0)
    with mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream):
        ar = _make_mock_ar(
            rank=0, can_fp32=True, large_enabled=True, peer_bytes=peer_bytes
        )
        out = ar.reduce(r0)
        assert out is not None
        assert ar.fallback_counts == {}
        assert ar.call_counts.get(expected_call, 0) == 1
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_cpu_push_sync_dispatch_and_gfx1100_mem_default(monkeypatch):
    fake_stream = SimpleNamespace(cuda_stream=0)
    with mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream):
        ar = _make_mock_ar(rank=1, can_fp32=False, large_enabled=False)
        h_small = ar.push_sync(torch.randn((1, 6656), dtype=torch.bfloat16))
        assert h_small is not None
        assert h_small[2] == 1 and h_small[3] == 532496 and h_small[4] == 1
        assert ar.call_counts["push_sync_small_bf16"] == 1

        h_mid = ar.push_sync(torch.randn((16, 6656), dtype=torch.bfloat16))
        assert h_mid is not None
        assert h_mid[2] == 3 and h_mid[3] == 524288 and h_mid[4] == 1
        assert ar.call_counts["push_sync_mid_bf16"] == 1

    # Verify gfx1100 defaults to uncached (finegrained=0) while gfx1201 stays
    # finegrained (finegrained=1) unless overridden via env.
    monkeypatch.delenv("VLLM_ROCM_RDNA_AR_MID_MEM", raising=False)
    for arch, expect_fg in (("gfx1100", 0), ("gfx1201", 1)):
        seen_fg = []

        class _AllocSpy:
            def mid_scratch_bytes(self):
                return 4096

            def mid_flags_bytes(self):
                return 4096

            def ipc_alloc(self, _n, fg, _ptr, _h, _seen=seen_fg):
                _seen.append(fg)
                return 1  # fail fast after recording flag

        probe = rdna_ar.RdnaAllReduce.__new__(rdna_ar.RdnaAllReduce)
        probe.arch = arch
        probe.rank = 0
        probe.lib = _AllocSpy()
        with mock.patch.object(rdna_ar, "_all_ranks_true", return_value=False):
            probe._init_mid(object())
        assert seen_fg == [expect_fg]


# ---------------------------------------------------------------------------
# 2-GPU Silicon Verification Tests (R9700 gfx1201 & RX 7900 XTX gfx1100)
# ---------------------------------------------------------------------------


def _require_2gpu_rdna(mode: str) -> str:
    if not current_platform.is_rocm() or torch.accelerator.device_count() < 2:
        pytest.skip("Requires a pair of RDNA GPUs")
    arch = rdna_ar.detect_rdna_arch()
    if arch not in rdna_ar.SUPPORTED_RDNA_ARCHES:
        pytest.skip(f"Requires gfx1201 or gfx1100 (got {arch!r})")
    if mode == "p2p" and not all(
        torch.cuda.can_device_access_peer(i, 1 - i) for i in range(2)
    ):
        pytest.skip("p2p mode requires bidirectional PCIe peer access (0->1 and 1->0)")
    return arch


def _silicon_worker(rank: int, rendezvous: str, mode: str, test_large: bool):
    os.environ["VLLM_ROCM_RDNA_FAST_GATHER"] = "1"
    os.environ["VLLM_ROCM_RDNA_ALLREDUCE_FP32"] = "1"
    os.environ["VLLM_ROCM_RDNA_PAIR_REDUCE"] = "1"
    os.environ["VLLM_ROCM_RDNA_ALLREDUCE_LARGE"] = "1" if test_large else "0"

    torch.accelerator.set_device_index(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    with torch.cuda.stream(torch.cuda.Stream()):
        ar = rdna_ar.RdnaAllReduce(
            dist.group.WORLD,
            mode,
            large=test_large,
            gather=True,
            pair=True,
            fp32=True,
        )
        try:
            # 1. Verify misaligned input triggers fallback (returns None & counts it)
            misaligned = torch.empty(262144, device="cuda", dtype=torch.bfloat16)
            assert ar.reduce(misaligned[1:9]) is None
            assert ar.fallback_counts.get("reduce:ptr_not_16B_aligned", 0) == 1
            ar.fallback_counts.clear()

            # 2. 32/32 HIP graph replays across Glimmer TP2 shapes
            # (BF16 + FP32 + gathers + pair); includes mid-size boundaries
            # 65,536 B, 212,992 B (16x6656 BF16),
            # 425,984 B (16x6656 FP32), and 524,288 B (512 KiB).
            bf16_shapes = [(1, 6656), (32768,), (16, 6656), (262144,)]
            fp32_shapes = [(1, 6656), (16384,), (16, 6656), (131072,)]
            if test_large:
                bf16_shapes.extend([(64, 6656), (2048, 6656)])  # up to 26 MiB
                fp32_shapes.extend([(64, 6656), (2048, 6656)])  # up to 52 MiB

            gather_specs = [
                ((1,), torch.float32, 0),
                ((3,), torch.float32, 0),
                ((16,), torch.float32, 0),
                ((64,), torch.float32, 0),
                ((1, 1), torch.float32, -1),
                ((16, 1), torch.float32, -1),
                ((1,), torch.bfloat16, 0),
                ((16,), torch.bfloat16, 0),
            ]

            bf16_inputs = [
                torch.empty(s, device="cuda", dtype=torch.bfloat16) for s in bf16_shapes
            ]
            fp32_inputs = [
                torch.empty(s, device="cuda", dtype=torch.float32) for s in fp32_shapes
            ]
            gather_inputs = [
                torch.empty(s, device="cuda", dtype=dt) for s, dt, _ in gather_specs
            ]
            pair_a = torch.empty(768, device="cuda", dtype=torch.bfloat16)
            pair_b = torch.empty(3072, device="cuda", dtype=torch.bfloat16)

            # Warmup once before capture
            for t in bf16_inputs:
                assert ar.reduce(t) is not None
            for t in fp32_inputs:
                assert ar.reduce(t) is not None
            for t, (_, _, d) in zip(gather_inputs, gather_specs):
                assert ar.gather(t, d) is not None
            assert ar.reduce_pair(pair_a, pair_b) is not None
            torch.cuda.current_stream().synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                bf16_outs = [ar.reduce(t) for t in bf16_inputs]
                fp32_outs = [ar.reduce(t) for t in fp32_inputs]
                gather_outs = [
                    ar.gather(t, d) for t, (_, _, d) in zip(gather_inputs, gather_specs)
                ]
                pair_out = ar.reduce_pair(pair_a, pair_b)

            assert ar.fallback_counts == {}, (
                f"Unexpected fallbacks: {ar.fallback_counts}"
            )

            for step in range(32):
                val = float(step + 1 + 3 * rank)
                exp_sum = float(2 * (step + 1) + 3)
                for t in bf16_inputs:
                    t.fill_(val)
                for t in fp32_inputs:
                    t.fill_(val + 0.125 * (rank + 1))
                for t in gather_inputs:
                    t.fill_(val)
                pair_a.fill_(val)
                pair_b.fill_(val + 1.0)

                graph.replay()
                torch.cuda.current_stream().synchronize()

                for inp, out in zip(bf16_inputs, bf16_outs):
                    assert out is not None
                    expected = torch.full_like(inp, exp_sum)
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)
                for inp, out in zip(fp32_inputs, fp32_outs):
                    assert out is not None
                    expected = torch.full_like(inp, exp_sum + 0.375)
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)
                for inp, out, (_, _, d) in zip(
                    gather_inputs, gather_outs, gather_specs
                ):
                    assert out is not None
                    r0_t = torch.full_like(inp, float(step + 1))
                    r1_t = torch.full_like(inp, float(step + 4))
                    expected = torch.cat((r0_t, r1_t), dim=d)
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)

                assert pair_out is not None
                exp_pair = torch.cat(
                    (
                        torch.full_like(pair_a, exp_sum),
                        torch.full_like(pair_b, exp_sum + 2.0),
                    )
                )
                torch.testing.assert_close(pair_out, exp_pair, atol=0, rtol=0)

            # 3. Non-uniform pseudo-random pattern check
            # (catches stride/stripe bugs & ARC spills)
            gen0 = torch.Generator(device="cuda").manual_seed(2026)
            gen1 = torch.Generator(device="cuda").manual_seed(2027)
            for t in bf16_inputs:
                t0 = torch.randn(
                    t.shape, device="cuda", dtype=torch.bfloat16, generator=gen0
                )
                t1 = torch.randn(
                    t.shape, device="cuda", dtype=torch.bfloat16, generator=gen1
                )
                t.copy_(t0 if rank == 0 else t1)
                out = ar.reduce(t)
                assert out is not None
                torch.testing.assert_close(
                    out, (t0.float() + t1.float()).to(torch.bfloat16), atol=0, rtol=0
                )
            for t in fp32_inputs:
                t0 = torch.randn(
                    t.shape, device="cuda", dtype=torch.float32, generator=gen0
                )
                t1 = torch.randn(
                    t.shape, device="cuda", dtype=torch.float32, generator=gen1
                )
                t.copy_(t0 if rank == 0 else t1)
                out = ar.reduce(t)
                assert out is not None
                torch.testing.assert_close(out, t0 + t1, atol=0, rtol=0)

            dist.barrier()
        finally:
            ar.close()
            dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["p2p", "shm"])
def test_rdna_graph_replay_32_steps(tmp_path, mode):
    _require_2gpu_rdna(mode)
    rendezvous = (tmp_path / f"gloo-{mode}").as_uri()
    torch.multiprocessing.spawn(
        _silicon_worker, (rendezvous, mode, mode == "p2p"), nprocs=2
    )


# ---------------------------------------------------------------------------
# Standalone 2-GPU Timing Benchmark: RDNA AR vs RCCL (105x decode + 27 MB prefill)
# ---------------------------------------------------------------------------


def _bench_worker(rank: int, rendezvous: str, req_mode: str, iters: int):
    torch.accelerator.set_device_index(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2)
    cpu_group = dist.new_group(backend="gloo")
    mode = rdna_ar.select_backend(cpu_group, req_mode)
    if rank == 0:
        p01 = torch.cuda.can_device_access_peer(0, 1)
        p10 = torch.cuda.can_device_access_peer(1, 0)
        print(
            f"[bench] arch={rdna_ar.detect_rdna_arch()} req_mode={req_mode} "
            f"selected={mode} p2p=(0->1:{p01}, 1->0:{p10})",
            flush=True,
        )
    if mode == "off":
        dist.destroy_process_group()
        return

    with torch.cuda.stream(torch.cuda.Stream()):
        ar = rdna_ar.RdnaAllReduce(
            cpu_group, mode, large=(mode == "p2p"), gather=True, fp32=True
        )
        try:
            cases = [
                ("decode_105x_1x6656_bf16", (1, 6656), torch.bfloat16, 105, "reduce"),
                ("decode_105x_64KB_bf16", (32768,), torch.bfloat16, 105, "reduce"),
                ("decode_105x_16x6656_bf16", (16, 6656), torch.bfloat16, 105, "reduce"),
                ("decode_105x_512KB_bf16", (262144,), torch.bfloat16, 105, "reduce"),
                ("decode_105x_1x6656_fp32", (1, 6656), torch.float32, 105, "reduce"),
                ("decode_105x_16x6656_fp32", (16, 6656), torch.float32, 105, "reduce"),
                ("decode_105x_512KB_fp32", (131072,), torch.float32, 105, "reduce"),
                ("decode_105x_peak1_fp32", (1,), torch.float32, 105, "gather"),
                ("decode_105x_peak16_fp32", (16,), torch.float32, 105, "gather"),
                ("decode_105x_peak16x1_fp32", (16, 1), torch.float32, 105, "gather"),
            ]
            if ar.large_enabled:
                cases.append(
                    (
                        "prefill_1x_2048x6656_bf16",
                        (2048, 6656),
                        torch.bfloat16,
                        1,
                        "reduce",
                    )
                )
                cases.append(
                    (
                        "prefill_1x_2048x6656_fp32",
                        (2048, 6656),
                        torch.float32,
                        1,
                        "reduce",
                    )
                )

            for name, shape, dtype, reps, op in cases:
                x = torch.randn(shape, device="cuda", dtype=dtype)
                # Warmup
                if op == "reduce":
                    y_rdna = ar.reduce(x)
                    y_rccl = x.clone()
                    dist.all_reduce(y_rccl)
                    assert y_rdna is not None
                    torch.testing.assert_close(y_rdna, y_rccl, atol=0, rtol=0)
                else:
                    y_rdna = ar.gather(x, 0)
                    y_rccl = torch.empty(
                        (2 * shape[0], *shape[1:]), device="cuda", dtype=dtype
                    )
                    dist.all_gather_into_tensor(y_rccl, x)
                    assert y_rdna is not None
                    torch.testing.assert_close(y_rdna, y_rccl, atol=0, rtol=0)
                torch.cuda.current_stream().synchronize()

                g_rdna = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_rdna, stream=torch.cuda.current_stream()):
                    for _ in range(reps):
                        if op == "reduce":
                            ar.reduce(x)
                        else:
                            ar.gather(x, 0)

                g_rccl = torch.cuda.CUDAGraph()
                rccl_buf = (
                    x.clone()
                    if op == "reduce"
                    else torch.empty(
                        (2 * shape[0], *shape[1:]), device="cuda", dtype=dtype
                    )
                )
                with torch.cuda.graph(g_rccl, stream=torch.cuda.current_stream()):
                    for _ in range(reps):
                        if op == "reduce":
                            dist.all_reduce(rccl_buf)
                        else:
                            dist.all_gather_into_tensor(rccl_buf, x)

                for _ in range(5):
                    g_rdna.replay()
                    g_rccl.replay()
                torch.cuda.current_stream().synchronize()
                dist.barrier()

                s0, e0 = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                s0.record()
                for _ in range(iters):
                    g_rdna.replay()
                e0.record()
                e0.synchronize()
                rdna_ms = s0.elapsed_time(e0) / iters

                dist.barrier()
                s1, e1 = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                s1.record()
                for _ in range(iters):
                    g_rccl.replay()
                e1.record()
                e1.synchronize()
                rccl_ms = s1.elapsed_time(e1) / iters

                if rank == 0:
                    print(
                        f"BENCH {name:28s} bytes={x.nbytes:8d} reps={reps:3d} "
                        f"rdna={rdna_ms:6.3f}ms rccl={rccl_ms:6.3f}ms "
                        f"speedup={rccl_ms / max(rdna_ms, 1e-6):5.2f}x",
                        flush=True,
                    )
        finally:
            ar.close()
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--mode", default="auto", choices=["auto", "p2p", "shm"])
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    if args.bench:
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "rdzv").as_uri()
            torch.multiprocessing.spawn(
                _bench_worker, (rendezvous, args.mode, args.iters), nprocs=2
            )


if __name__ == "__main__":
    main()
