# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-replayable BF16 push exchange on a single pair of gfx1201 GPUs."""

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


@functools.cache
def _library():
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
        self.lib = lib = _library()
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

    def reduce(self, x):
        if (
            x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not 0 < x.nbytes <= 512 * 1024
            or x.nbytes % 16
            or x.data_ptr() % 16
        ):
            return None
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
        if self.host is None:
            CustomAllreduce.free_shared_buffer(self.bufs, rank=self.rank)
        else:
            self.lib.unreg(self.host.data_ptr())
