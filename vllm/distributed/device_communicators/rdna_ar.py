# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-replayable BF16 all-reduce on a single pair of gfx1201 GPUs.

Small messages use the push or shared-memory exchange. With
VLLM_ROCM_RDNA_ALLREDUCE_LARGE=1, P2P messages above 512 KiB through
64 MiB use a four-slot ring with lossless BF16 encoding.
"""

import ctypes
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.custom_all_reduce import (
    CustomAllreduce,
    _all_ranks_true,
    _can_p2p,
)
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)

_SMALL_MAX_BYTES = 512 * 1024
_LARGE_DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_LARGE_MAX_BLOCKS_CAP = 64

_LARGE_MODE_IDS = {
    "off": 0,
    "0": 0,
    "false": 0,
    "no": 0,
    "": 0,
    "1": 4,
    "true": 4,
    "yes": 4,
    "auto": 4,
    "coded": 4,
    "arc": 4,
    "coded_nt": 4,
    "coded_push_nt": 4,
    "coded_push": 1,
    "plain": 2,
    "push": 2,
    "plain_push": 2,
    "push_nt": 3,
    "plain_push_nt": 3,
    "pull": 5,
    "plain_pull": 5,
    "coded_pull": 6,
}


def _parse_large_mode(raw: str | None) -> int:
    key = (raw or "").strip().lower()
    return _LARGE_MODE_IDS.get(key, 0)


def _parse_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


@functools.cache
def _library(large: bool = False):
    from torch.utils.cpp_extension import ROCM_HOME

    source = Path(__file__).with_suffix(".hip")
    compiler = str(Path(ROCM_HOME) / "bin/hipcc") if ROCM_HOME else "hipcc"
    with tempfile.TemporaryDirectory() as tmp:
        so = str(Path(tmp) / "rdna_ar.so")
        subprocess.run(
            [
                compiler,
                "-O3",
                "-shared",
                "-fPIC",
                "--offload-arch=gfx1201",
                *(["-DVLLM_RDNA_AR_LARGE"] if large else []),
                str(source),
                "-o",
                so,
            ],
            check=True,
        )
        lib = ctypes.CDLL(so)
    p = ctypes.c_void_p
    lib.launch.argtypes = [p, p, ctypes.c_uint, p, p, p, ctypes.c_int, p]
    lib.launch.restype = None
    lib.regmem.argtypes = [p, ctypes.POINTER(p)]
    lib.unreg.argtypes = [p]
    if not large:
        return lib

    u32 = ctypes.c_uint
    u64 = ctypes.c_ulonglong
    i32 = ctypes.c_int
    lib.large_scratch_bytes.argtypes = [u32]
    lib.large_scratch_bytes.restype = u64
    lib.large_flags_bytes.argtypes = [u32]
    lib.large_flags_bytes.restype = u64
    lib.ipc_alloc.argtypes = [u64, i32, ctypes.POINTER(p), p]
    lib.ipc_alloc.restype = i32
    lib.ipc_open.argtypes = [p, i32, ctypes.POINTER(p)]
    lib.ipc_open.restype = i32
    lib.ipc_close.argtypes = [p]
    lib.ipc_close.restype = i32
    lib.ipc_free.argtypes = [p]
    lib.ipc_free.restype = i32
    lib.launch_large.argtypes = [p, p, u32, p, p, p, p, p, i32, i32, u32, i32, p]
    lib.launch_large.restype = None
    return lib


def select_backend(group, mode):
    if (
        mode == "off"
        or dist.get_world_size(group) != 2
        or get_symmetric_memory_topology(group)
        is not SymmetricMemoryTopology.INTRA_NODE
    ):
        return "off"
    if mode == "shm":
        return mode
    if _all_ranks_true(
        group,
        torch.accelerator.device_count() == 2 and _can_p2p(dist.get_rank(group), 2),
    ):
        return "push"
    return "shm" if mode == "auto" else "off"


class RdnaAllReduce:
    def __init__(self, group, mode):
        req_mode = _parse_large_mode(os.environ.get("VLLM_ROCM_RDNA_ALLREDUCE_LARGE"))
        large = mode == "push" and req_mode != 0
        self.lib = lib = _library(large)
        self.rank = rank = dist.get_rank(group)
        self.state = torch.zeros(16, device="cuda", dtype=torch.int32)
        size = lib.space()
        self.host = None
        if mode == "shm":
            paths = ["", ""]
            if rank == 0:
                fd, paths[rank] = tempfile.mkstemp(dir="/dev/shm", prefix="vllm-rdna-")
                os.ftruncate(fd, 2 * size)
                os.close(fd)
            dist.all_gather_object(paths, paths[rank], group=group)
            try:
                self.host = torch.from_file(
                    paths[0], shared=True, size=size * 2, dtype=torch.uint8
                )
                ptr = ctypes.c_void_p()
                status = lib.regmem(self.host.data_ptr(), ctypes.byref(ptr))
                if not _all_ranks_true(group, status == 0):
                    raise RuntimeError("Unable to register RDNA shared memory")
                assert ptr.value is not None
                self.bufs = [ptr.value, ptr.value + size]
            finally:
                if rank == 0:
                    os.unlink(paths[0])
        else:
            # ROCm IPC allocations must be page-aligned.
            self.bufs = CustomAllreduce.create_shared_buffer(2 << 20, group)

        self.large_enabled = False
        self.max_bytes = _SMALL_MAX_BYTES
        if large:
            self._init_large(group, req_mode)

    def _init_large(self, group, req_mode: int) -> None:
        lib = self.lib
        rank = self.rank
        max_blocks = _parse_int_env(
            "VLLM_ROCM_RDNA_ALLREDUCE_LARGE_BLOCKS",
            24,
            1,
            _LARGE_MAX_BLOCKS_CAP,
        )
        tile_kb = _parse_int_env("VLLM_ROCM_RDNA_ALLREDUCE_LARGE_TILE", 64, 32, 64)
        tile_kb = 32 if tile_kb < 48 else 64
        min_bytes = _parse_int_env(
            "VLLM_ROCM_RDNA_ALLREDUCE_LARGE_MIN_BYTES",
            _SMALL_MAX_BYTES,
            0,
            _LARGE_DEFAULT_MAX_BYTES,
        )
        max_bytes = _parse_int_env(
            "VLLM_ROCM_RDNA_ALLREDUCE_LARGE_MAX_BYTES",
            _LARGE_DEFAULT_MAX_BYTES,
            _SMALL_MAX_BYTES,
            256 * 1024 * 1024,
        )
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_ALLREDUCE_LARGE_MEM", "finegrained")
            .strip()
            .lower()
        )
        finegrained = 0 if mem_pref in ("uncached", "uc", "0") else 1

        scratch_bytes = lib.large_scratch_bytes(max_blocks)
        flags_bytes = lib.large_flags_bytes(max_blocks)

        my_sc = ctypes.c_void_p(0)
        my_fl = ctypes.c_void_p(0)
        sc_handle = (ctypes.c_ubyte * 64)()
        fl_handle = (ctypes.c_ubyte * 64)()

        err_sc = lib.ipc_alloc(
            scratch_bytes, finegrained, ctypes.byref(my_sc), sc_handle
        )
        err_fl = (
            lib.ipc_alloc(flags_bytes, finegrained, ctypes.byref(my_fl), fl_handle)
            if err_sc == 0
            else -1
        )
        alloc_ok = (
            err_sc == 0 and err_fl == 0 and bool(my_sc.value) and bool(my_fl.value)
        )

        if not _all_ranks_true(group, alloc_ok):
            if my_fl.value:
                lib.ipc_free(my_fl.value)
            if my_sc.value:
                lib.ipc_free(my_sc.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(sc_handle), bytes(fl_handle))
        gathered = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_sc_bytes, peer_fl_bytes = gathered[1 - rank]

        peer_sc = ctypes.c_void_p(0)
        peer_fl = ctypes.c_void_p(0)
        peer_sc_buf = (ctypes.c_ubyte * 64).from_buffer_copy(peer_sc_bytes)
        peer_fl_buf = (ctypes.c_ubyte * 64).from_buffer_copy(peer_fl_bytes)

        err_open_sc = lib.ipc_open(peer_sc_buf, peer_dev, ctypes.byref(peer_sc))
        err_open_fl = (
            lib.ipc_open(peer_fl_buf, peer_dev, ctypes.byref(peer_fl))
            if err_open_sc == 0
            else -1
        )
        open_ok = (
            err_open_sc == 0
            and err_open_fl == 0
            and bool(peer_sc.value)
            and bool(peer_fl.value)
        )

        if not _all_ranks_true(group, open_ok):
            if peer_fl.value:
                lib.ipc_close(peer_fl.value)
            if peer_sc.value:
                lib.ipc_close(peer_sc.value)
            lib.ipc_free(my_fl.value)
            lib.ipc_free(my_sc.value)
            return

        # Barrier so neither rank launches before both peers finished opening IPC.
        dist.barrier(group=group)

        self.large_enabled = True
        self.large_mode = req_mode
        self.large_max_blocks = max_blocks
        self.large_active_blocks = max_blocks
        self.large_tile_kb = tile_kb
        self.large_min_bytes = min_bytes
        self.max_bytes = max_bytes
        self.large_finegrained = bool(finegrained)
        self.large_my_scratch = my_sc.value
        self.large_peer_scratch = peer_sc.value
        self.large_my_flags = my_fl.value
        self.large_peer_flags = peer_fl.value
        self.large_seq = torch.zeros(max_blocks, device="cuda", dtype=torch.int32)

    def set_large_config(
        self,
        mode: str | int | None = None,
        blocks: int | None = None,
        tile_kb: int | None = None,
    ) -> None:
        """Adjust runtime large-message variant/grid without reallocating IPC."""
        if not self.large_enabled:
            return
        if mode is not None:
            self.large_mode = mode if isinstance(mode, int) else _parse_large_mode(mode)
        if blocks is not None:
            self.large_active_blocks = max(1, min(self.large_max_blocks, int(blocks)))
        if tile_kb is not None:
            self.large_tile_kb = 32 if int(tile_kb) < 48 else 64

    def reduce(self, x):
        if (
            x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not 0 < x.nbytes <= self.max_bytes
            or x.nbytes % 16
            or x.data_ptr() % 16
        ):
            return None

        if x.nbytes > _SMALL_MAX_BYTES:
            if not self.large_mode or x.nbytes <= self.large_min_bytes:
                return None
            y = torch.empty_like(x)
            self.lib.launch_large(
                y.data_ptr(),
                x.data_ptr(),
                x.numel() // 8,
                self.large_my_scratch,
                self.large_peer_scratch,
                self.large_my_flags,
                self.large_peer_flags,
                self.large_seq.data_ptr(),
                self.rank,
                self.large_mode,
                self.large_active_blocks,
                self.large_tile_kb,
                torch.cuda.current_stream().cuda_stream,
            )
            return y

        y = torch.empty_like(x)
        self.lib.launch(
            y.data_ptr(),
            x.data_ptr(),
            x.numel() // 8,
            self.bufs[self.rank],
            self.bufs[1 - self.rank],
            self.state.data_ptr(),
            self.rank,
            torch.cuda.current_stream().cuda_stream,
        )
        return y

    def close(self):
        if self.large_enabled:
            self.large_enabled = False
            self.max_bytes = _SMALL_MAX_BYTES
            if self.large_peer_flags:
                self.lib.ipc_close(self.large_peer_flags)
                self.large_peer_flags = 0
            if self.large_peer_scratch:
                self.lib.ipc_close(self.large_peer_scratch)
                self.large_peer_scratch = 0
            if self.large_my_flags:
                self.lib.ipc_free(self.large_my_flags)
                self.large_my_flags = 0
            if self.large_my_scratch:
                self.lib.ipc_free(self.large_my_scratch)
                self.large_my_scratch = 0
            self.large_seq = None

        if self.host is None:
            CustomAllreduce.free_shared_buffer(self.bufs, rank=self.rank)
        else:
            self.lib.unreg(self.host.data_ptr())
