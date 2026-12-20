# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Large-message TP2 BF16 all-reduce for MI355X (gfx950).

Zero copy-in, graph-capture & replay safe via device-resident per-block
sequence counters, bit-exact BF16 sums on both ranks matching AITER
`cross_device_reduce_2stage`.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import subprocess
import tempfile
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

_CODED_RING = 3
_OVERLAPPED_INPUT: ContextVar[torch.Tensor | None] = ContextVar(
    "mi355x_overlapped_input", default=None
)


@contextlib.contextmanager
def overlap_shared_reduction(shared: torch.Tensor) -> Iterator[None]:
    """Reserve CUs for routed experts only during this shared reduction."""
    token = _OVERLAPPED_INPUT.set(shared)
    try:
        yield
    finally:
        _OVERLAPPED_INPUT.reset(token)


@functools.cache
def _load_library() -> ctypes.CDLL:
    from torch.utils.cpp_extension import ROCM_HOME

    compiler = str(Path(ROCM_HOME) / "bin/hipcc") if ROCM_HOME else "hipcc"
    with tempfile.TemporaryDirectory() as tmp:
        so = str(Path(tmp) / "mi355x_large_ar.so")
        subprocess.run(
            [
                compiler,
                # Match AITER BF16 addition on subnormal operands.
                "-fgpu-flush-denormals-to-zero",
                "-O3",
                "-shared",
                "-fPIC",
                "--offload-arch=gfx950",
                str(Path(__file__).with_suffix(".hip")),
                "-o",
                so,
            ],
            check=True,
        )
        lib = ctypes.CDLL(so)

    p = ctypes.c_void_p
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int32
    f32 = ctypes.c_float

    lib.mi355x_ar_scratch_bytes.argtypes = []
    lib.mi355x_ar_scratch_bytes.restype = u64
    lib.mi355x_ar_flags_bytes.argtypes = []
    lib.mi355x_ar_flags_bytes.restype = u64
    lib.mi355x_ar_seq_bytes.argtypes = []
    lib.mi355x_ar_seq_bytes.restype = u64

    lib.mi355x_ar_ipc_alloc.argtypes = [u64, i32, ctypes.POINTER(p), p]
    lib.mi355x_ar_ipc_alloc.restype = i32
    lib.mi355x_ar_ipc_open.argtypes = [p, ctypes.POINTER(p)]
    lib.mi355x_ar_ipc_open.restype = i32
    lib.mi355x_ar_ipc_close.argtypes = [p]
    lib.mi355x_ar_ipc_close.restype = i32
    lib.mi355x_ar_ipc_free.argtypes = [p]
    lib.mi355x_ar_ipc_free.restype = i32
    lib.mi355x_ar_alloc_zero.argtypes = [u64, ctypes.POINTER(p)]
    lib.mi355x_ar_alloc_zero.restype = i32

    lib.mi355x_ar_launch.argtypes = [
        p,
        p,
        u32,
        p,
        p,
        p,
        p,
        p,
        i32,
        i32,
        u32,
        u32,
        u32,
        p,
    ]
    lib.mi355x_ar_launch.restype = i32

    lib.mi355x_ar_launch_add_rmsnorm.argtypes = [p, p, p, p, p, f32, i32, i32, i32, p]
    lib.mi355x_ar_launch_add_rmsnorm.restype = i32
    return lib


class MI355XLargeAllReduce:
    """TP2 gfx950 pipelined XGMI push all-reduce for large BF16 tensors."""

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
    ) -> None:
        self.disabled = True
        if group.size() != 2:
            return
        self.rank = dist.get_rank(group=group)
        self.device = torch.device(device)
        props = torch.cuda.get_device_properties(self.device)
        if getattr(props, "gcnArchName", "").split(":")[0] != "gfx950":
            return
        self.lib = _load_library()

        self._my_scratch = ctypes.c_void_p()
        self._peer_scratch = ctypes.c_void_p()
        self._my_flags = ctypes.c_void_p()
        self._peer_flags = ctypes.c_void_p()
        self._seq_ctrs = ctypes.c_void_p()

        scratch_bytes = int(self.lib.mi355x_ar_scratch_bytes())
        flags_bytes = int(self.lib.mi355x_ar_flags_bytes())
        seq_bytes = int(self.lib.mi355x_ar_seq_bytes())

        h_scratch = (ctypes.c_ubyte * 64)()
        h_flags = (ctypes.c_ubyte * 64)()

        err = self.lib.mi355x_ar_ipc_alloc(
            scratch_bytes, 1, ctypes.byref(self._my_scratch), h_scratch
        )
        if err != 0:
            raise RuntimeError(f"mi355x_ar_ipc_alloc(scratch) failed: hipError={err}")

        # Flags always uncached (alloc_mode=1) for zero L2 thrash on polls.
        err = self.lib.mi355x_ar_ipc_alloc(
            flags_bytes, 1, ctypes.byref(self._my_flags), h_flags
        )
        if err != 0:
            self.close()
            raise RuntimeError(f"mi355x_ar_ipc_alloc(flags) failed: hipError={err}")

        err = self.lib.mi355x_ar_alloc_zero(seq_bytes, ctypes.byref(self._seq_ctrs))
        if err != 0:
            self.close()
            raise RuntimeError(f"mi355x_ar_alloc_zero(seq) failed: hipError={err}")

        # Exchange IPC handles across the 2 ranks via CPU object gather.
        local_meta = (bytes(h_scratch), bytes(h_flags))
        gathered: list[tuple[bytes, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, local_meta, group=group)
        peer_rank = 1 - self.rank
        peer_meta = gathered[peer_rank]
        assert peer_meta is not None
        peer_h_scratch = (ctypes.c_ubyte * 64).from_buffer_copy(peer_meta[0])
        peer_h_flags = (ctypes.c_ubyte * 64).from_buffer_copy(peer_meta[1])

        err = self.lib.mi355x_ar_ipc_open(
            peer_h_scratch, ctypes.byref(self._peer_scratch)
        )
        if err != 0:
            self.close()
            raise RuntimeError(f"mi355x_ar_ipc_open(scratch) failed: hipError={err}")

        err = self.lib.mi355x_ar_ipc_open(peer_h_flags, ctypes.byref(self._peer_flags))
        if err != 0:
            self.close()
            raise RuntimeError(f"mi355x_ar_ipc_open(flags) failed: hipError={err}")

        torch.accelerator.synchronize(self.device)
        dist.barrier(group=group)
        self.disabled = False

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled or inp.device != self.device or inp.dtype != torch.bfloat16:
            return False
        nbytes = inp.numel() * 2
        return (
            4 * 1024**2 <= nbytes <= 96 * 1024**2
            and nbytes % 16 == 0
            and inp.is_contiguous()
            and inp.data_ptr() % 16 == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        shared = _OVERLAPPED_INPUT.get()
        overlap = shared is not None and shared.data_ptr() == inp.data_ptr()
        blocks, threads = (32, 256) if overlap else (128, 512)
        out = torch.empty_like(inp)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        err = self.lib.mi355x_ar_launch(
            ctypes.c_void_p(inp.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            inp.numel() // 8,
            self._peer_scratch,
            self._my_scratch,
            self._peer_flags,
            self._my_flags,
            self._seq_ctrs,
            self.rank,
            _CODED_RING,
            blocks,
            threads,
            4096,
            ctypes.c_void_p(stream),
        )
        if err != 0:
            raise RuntimeError(f"mi355x_ar_launch failed: err={err}")
        return out

    def fused_allreduce_rmsnorm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        gemma_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ar_out = self.all_reduce(inp)
        res_out = torch.empty_like(residual)
        norm_out = torch.empty_like(inp)
        n = inp.shape[-1]
        m = inp.numel() // n
        stream = torch.cuda.current_stream(self.device).cuda_stream
        err = self.lib.mi355x_ar_launch_add_rmsnorm(
            ctypes.c_void_p(ar_out.data_ptr()),
            ctypes.c_void_p(residual.data_ptr()),
            ctypes.c_void_p(res_out.data_ptr()),
            ctypes.c_void_p(norm_out.data_ptr()),
            ctypes.c_void_p(weight.data_ptr()),
            float(eps),
            m,
            n,
            1 if gemma_norm else 0,
            ctypes.c_void_p(stream),
        )
        if err != 0:
            raise RuntimeError(f"mi355x_ar_launch_add_rmsnorm failed: err={err}")
        return norm_out, res_out

    def close(self) -> None:
        self.disabled = True
        if not hasattr(self, "lib"):
            return
        if getattr(self, "_peer_scratch", None) and self._peer_scratch.value:
            self.lib.mi355x_ar_ipc_close(self._peer_scratch)
            self._peer_scratch = ctypes.c_void_p()
        if getattr(self, "_peer_flags", None) and self._peer_flags.value:
            self.lib.mi355x_ar_ipc_close(self._peer_flags)
            self._peer_flags = ctypes.c_void_p()
        if getattr(self, "_my_scratch", None) and self._my_scratch.value:
            self.lib.mi355x_ar_ipc_free(self._my_scratch)
            self._my_scratch = ctypes.c_void_p()
        if getattr(self, "_my_flags", None) and self._my_flags.value:
            self.lib.mi355x_ar_ipc_free(self._my_flags)
            self._my_flags = ctypes.c_void_p()
        if getattr(self, "_seq_ctrs", None) and self._seq_ctrs.value:
            self.lib.mi355x_ar_ipc_free(self._seq_ctrs)
            self._seq_ctrs = ctypes.c_void_p()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
