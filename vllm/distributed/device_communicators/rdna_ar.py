# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-replayable TP2 all-reduce and all-gather on RDNA4 (gfx1201) & RDNA3 (gfx1100).

Small messages (<= 512 KiB) use the push (PCIe P2P) or host shared-memory
exchange for BF16 and (when VLLM_ROCM_RDNA_ALLREDUCE_FP32=1) FP32 partial sums.
With VLLM_ROCM_RDNA_ALLREDUCE_LARGE=1, P2P messages above 512 KiB through
64 MiB use a four-slot ring (lossless ARC encoding for BF16, plain for FP32).
With VLLM_ROCM_RDNA_FAST_GATHER=1 (or VLLM_ROCM_ML5_GFX1201_FAST_GATHER=1),
small all-gathers (including padded 16-byte peak gathers down to M=1) run over
the same graph-replayable exchange instead of RCCL.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
import uuid
from pathlib import Path

import torch
import torch.distributed as dist

from vllm import envs
from vllm.distributed.device_communicators.custom_all_reduce import (
    _all_ranks_true,
)
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

SUPPORTED_RDNA_ARCHES = ("gfx1201", "gfx1100")

_SMALL_MAX_BYTES = 512 * 1024
_SMALL_IPC_BYTES = 2 << 20  # 2 MiB, page-aligned (>= 2 * sizeof(Slot))
_MID_MAX_BLOCKS = 32
_MID_SYNC_BLOCKS = 32
_MID_FLAT_SLOT_BYTES = 512 * 1024
_MID_DEFAULT_MIN_BYTES = 64 * 1024
_LARGE_DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_LARGE_MAX_BLOCKS_CAP = 64
_AR_V2_MAX_ROWS = 64
_AR_V2_RING_DEPTH = 4
_AR_V2_WIDTH = 6656
_AR_V2_SCRATCH_BYTES = _AR_V2_RING_DEPTH * _AR_V2_MAX_ROWS * _AR_V2_WIDTH * 2
_AR_V2_FLAGS_BYTES = _AR_V2_MAX_ROWS * 16
_AR_V3_MAX_ROWS = 128
_AR_V3_RING_DEPTH = 4
_AR_V3_WIDTH = 6656
_AR_V3_FLAG_STRIDE_BYTES = 64
_AR_V3_SCRATCH_BYTES = _AR_V3_RING_DEPTH * _AR_V3_MAX_ROWS * _AR_V3_WIDTH * 2
_AR_V3_FLAGS_BYTES = _AR_V3_MAX_ROWS * _AR_V3_FLAG_STRIDE_BYTES
_SCALE_P2P_MAX_ROWS = 128
_SCALE_P2P_RING_DEPTH = 4
_SCALE_P2P_ENTRY_BYTES = 64
_SCALE_P2P_RING_BYTES = (
    _SCALE_P2P_RING_DEPTH * _SCALE_P2P_MAX_ROWS * _SCALE_P2P_ENTRY_BYTES
)
_BCAST_P2P_RING_DEPTH = 16
_BCAST_P2P_MAX_BYTES = 16384
_BCAST_P2P_SLOT_STRIDE = _BCAST_P2P_MAX_BYTES + 64
_BCAST_P2P_RING_BYTES = _BCAST_P2P_RING_DEPTH * _BCAST_P2P_SLOT_STRIDE + 64


class _CudaPtrView:
    """Zero-copy __cuda_array_interface__ wrapper over a raw HIP device pointer."""

    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


def _wrap_device_ptr(ptr: int, nbytes: int) -> torch.Tensor:
    return torch.as_tensor(_CudaPtrView(ptr, nbytes), device="cuda")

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


def normalize_rdna_arch(arch: str | None) -> str | None:
    """Normalize a gcnArchName like 'gfx1201:xnack-' to a supported RDNA arch."""
    if not arch:
        return None
    base = arch.split(":", 1)[0].strip().lower()
    return base if base in SUPPORTED_RDNA_ARCHES else None


def detect_rdna_arch() -> str | None:
    """Detect whether the current device is a supported RDNA TP2 target."""
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            props = torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            )
            arch = normalize_rdna_arch(getattr(props, "gcnArchName", None))
            if arch is not None:
                return arch
    except Exception:
        pass

    try:
        from vllm.platforms.rocm import _GCN_ARCH, on_gfx1100, on_gfx1201

        if on_gfx1201():
            return "gfx1201"
        if on_gfx1100():
            return "gfx1100"
        return normalize_rdna_arch(_GCN_ARCH)
    except Exception:
        return None


def _parse_large_mode(raw: str | None) -> int:
    key = (raw or "").strip().lower()
    if key and key not in _LARGE_MODE_IDS:
        logger.warning(
            "Unrecognized VLLM_ROCM_RDNA_ALLREDUCE_LARGE=%r; disabling large ring.",
            raw,
        )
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


def _resolve_hipcc() -> str:
    try:
        from torch.utils.cpp_extension import ROCM_HOME
    except Exception:
        ROCM_HOME = None
    if ROCM_HOME:
        candidate = Path(ROCM_HOME) / "bin" / "hipcc"
        if candidate.exists():
            return str(candidate)
    return "hipcc"


def _cache_so_path(
    source: Path,
    arch: str,
    large: bool,
    gather: bool,
    pair: bool,
    fp32: bool,
    compiler: str,
) -> Path | None:
    """Compute an arch-tagged cache path so gfx1201 and gfx1100 never collide."""
    cache_root = os.environ.get("VLLM_ROCM_RDNA_AR_CACHE_DIR") or os.path.join(
        envs.VLLM_CACHE_ROOT, "rdna_ar"
    )
    h = hashlib.sha256()
    h.update(source.read_bytes())
    h.update(f"|arch={arch}|l={int(large)}|g={int(gather)}|p={int(pair)}|f={int(fp32)}".encode())
    h.update(f"|compiler={compiler}".encode())
    try:
        st = os.stat(compiler)
        h.update(f"|mtime={st.st_mtime_ns}|size={st.st_size}".encode())
    except OSError:
        pass
    flags_tag = (
        f"{'L' if large else 's'}"
        f"{'G' if gather else 'g'}"
        f"{'P' if pair else 'p'}"
        f"{'F' if fp32 else 'f'}"
    )
    digest = h.hexdigest()[:16]
    try:
        cache_dir = Path(cache_root) / arch
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"rdna_ar_{arch}_{flags_tag}_{digest}.so"
    except OSError:
        return None


def _bind_lib_signatures(
    lib: ctypes.CDLL,
    *,
    large: bool,
    gather: bool,
    pair: bool,
    fp32: bool,
) -> ctypes.CDLL:
    p = ctypes.c_void_p
    u32 = ctypes.c_uint
    u64 = ctypes.c_ulonglong
    i32 = ctypes.c_int

    lib.space.argtypes = []
    lib.space.restype = u32
    lib.launch.argtypes = [p, p, u32, p, p, p, i32, p]
    lib.launch.restype = None
    lib.launch_sync.argtypes = [p, u32, p, p, p, i32, p]
    lib.launch_sync.restype = None
    lib.regmem.argtypes = [p, ctypes.POINTER(p)]
    lib.regmem.restype = i32
    lib.unreg.argtypes = [p]
    lib.unreg.restype = i32
    lib.ipc_alloc.argtypes = [u64, i32, ctypes.POINTER(p), p]
    lib.ipc_alloc.restype = i32
    lib.ipc_open.argtypes = [p, i32, ctypes.POINTER(p)]
    lib.ipc_open.restype = i32
    lib.ipc_close.argtypes = [p]
    lib.ipc_close.restype = i32
    lib.ipc_free.argtypes = [p]
    lib.ipc_free.restype = i32
    lib.mid_scratch_bytes.argtypes = []
    lib.mid_scratch_bytes.restype = u64
    lib.mid_flags_bytes.argtypes = []
    lib.mid_flags_bytes.restype = u64
    lib.launch_mid.argtypes = [p, p, u32, p, p, p, p, p, i32, i32, p]
    lib.launch_mid.restype = None
    lib.mid_sync_scratch_bytes.argtypes = []
    lib.mid_sync_scratch_bytes.restype = u64
    lib.mid_sync_flags_bytes.argtypes = []
    lib.mid_sync_flags_bytes.restype = u64
    lib.launch_mid_sync.argtypes = [p, u32, p, p, p, p, p, i32, p]
    lib.launch_mid_sync.restype = None

    if fp32:
        lib.launch_f32.argtypes = [p, p, u32, p, p, p, i32, p]
        lib.launch_f32.restype = None
        lib.launch_mid_f32.argtypes = [p, p, u32, p, p, p, p, p, i32, p]
        lib.launch_mid_f32.restype = None
    if gather:
        lib.launch_gather.argtypes = [p, p, u32, u32, p, p, p, i32, p]
        lib.launch_gather.restype = None
        lib.launch_gather_bytes.argtypes = [p, p, u32, u32, p, p, p, i32, p]
        lib.launch_gather_bytes.restype = None
    if pair:
        lib.launch_pair.argtypes = [p, p, p, u32, u32, p, p, p, i32, p]
        lib.launch_pair.restype = None
    if large:
        lib.large_scratch_bytes.argtypes = [u32]
        lib.large_scratch_bytes.restype = u64
        lib.large_flags_bytes.argtypes = [u32]
        lib.large_flags_bytes.restype = u64
        lib.launch_large.argtypes = [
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
            i32,
            p,
        ]
        lib.launch_large.restype = None
        if fp32:
            lib.launch_large_f32.argtypes = [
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
                i32,
                p,
            ]
            lib.launch_large_f32.restype = None
    return lib


@functools.cache
def _library(
    arch: str,
    large: bool = False,
    gather: bool = False,
    pair: bool = False,
    fp32: bool = False,
) -> ctypes.CDLL:
    norm_arch = normalize_rdna_arch(arch)
    if norm_arch is None:
        raise RuntimeError(
            f"Unsupported RDNA all-reduce arch {arch!r}; expected one of "
            f"{SUPPORTED_RDNA_ARCHES}"
        )

    source = Path(__file__).with_suffix(".hip")
    compiler = _resolve_hipcc()
    cmd_base = [
        compiler,
        "-O3",
        "-shared",
        "-fPIC",
        f"--offload-arch={norm_arch}",
        *(["-DVLLM_RDNA_AR_LARGE"] if large else []),
        *(["-DVLLM_RDNA_AR_GATHER"] if gather else []),
        *(["-DVLLM_RDNA_AR_PAIR"] if pair else []),
        *(["-DVLLM_RDNA_AR_FP32"] if fp32 else []),
        str(source),
        "-o",
    ]

    cached_so = _cache_so_path(source, norm_arch, large, gather, pair, fp32, compiler)
    if cached_so is not None:
        if not cached_so.exists():
            tmp_so = cached_so.with_name(
                f"{cached_so.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            )
            try:
                subprocess.run([*cmd_base, str(tmp_so)], check=True)
                os.replace(tmp_so, cached_so)
            except Exception:
                with contextlib.suppress(OSError):
                    tmp_so.unlink(missing_ok=True)
                raise
        lib = ctypes.CDLL(str(cached_so))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            so = str(Path(tmp) / f"rdna_ar_{norm_arch}.so")
            subprocess.run([*cmd_base, so], check=True)
            lib = ctypes.CDLL(so)

    return _bind_lib_signatures(
        lib, large=large, gather=gather, pair=pair, fp32=fp32
    )


def _probe_bidirectional_p2p(group) -> tuple[bool, tuple[int, int], tuple[bool, bool]]:
    """Check torch.cuda.can_device_access_peer in BOTH directions (0->1 and 1->0)."""
    rank = dist.get_rank(group)
    local_dev = torch.accelerator.current_device_index()
    devs: list[int | None] = [None, None]
    dist.all_gather_object(devs, local_dev, group=group)
    dev0, dev1 = int(devs[0]), int(devs[1])  # type: ignore[arg-type]
    peer_dev = dev1 if rank == 0 else dev0

    if dev0 == dev1:
        local_fwd = False
        local_rev = False
    else:
        try:
            local_fwd = bool(torch.cuda.can_device_access_peer(local_dev, peer_dev))
            local_rev = bool(torch.cuda.can_device_access_peer(peer_dev, local_dev))
        except Exception as exc:
            logger.warning(
                "RDNA TP2 P2P probe failed on rank %d (%d<->%d): %s",
                rank,
                local_dev,
                peer_dev,
                exc,
            )
            local_fwd = False
            local_rev = False

    both_ok = _all_ranks_true(group, local_fwd and local_rev)
    dir_pair = (local_fwd, local_rev) if rank == 0 else (local_rev, local_fwd)
    return both_ok, (dev0, dev1), dir_pair


def _normalize_mode(mode: str | None) -> str:
    raw = (mode or "").strip().lower()
    if raw in ("", "off"):
        return "off"
    if raw in ("p2p", "push"):
        return "p2p"
    if raw in ("auto", "shm"):
        return raw
    logger.warning(
        "Unrecognized VLLM_ROCM_RDNA_ALLREDUCE=%r; disabling RDNA all-reduce.",
        mode,
    )
    return "off"


def select_backend(group, mode: str | None) -> str:
    """Select 'p2p', 'shm', or 'off' after checking topology and bidirectional P2P."""
    req = _normalize_mode(mode)
    if req == "off":
        return "off"
    if dist.get_world_size(group) != 2:
        logger.warning(
            "RDNA TP2 all-reduce requires world_size=2 (got %d); falling back to RCCL.",
            dist.get_world_size(group),
        )
        return "off"
    if (
        get_symmetric_memory_topology(group)
        is not SymmetricMemoryTopology.INTRA_NODE
    ):
        logger.warning(
            "RDNA TP2 all-reduce requires intra-node topology; falling back to RCCL."
        )
        return "off"
    if req == "shm":
        return "shm"

    p2p_ok, (dev0, dev1), (fwd01, rev10) = _probe_bidirectional_p2p(group)
    if p2p_ok:
        logger.info(
            "RDNA TP2 P2P probe passed (dev %d->%d=%s, %d->%d=%s); selecting p2p.",
            dev0,
            dev1,
            fwd01,
            dev1,
            dev0,
            rev10,
        )
        return "p2p"

    if req == "auto":
        logger.warning(
            "RDNA TP2 bidirectional P2P unavailable (dev %d->%d=%s, %d->%d=%s); "
            "falling back from auto to shm.",
            dev0,
            dev1,
            fwd01,
            dev1,
            dev0,
            rev10,
        )
        return "shm"

    logger.warning(
        "RDNA TP2 P2P was requested (%s) but bidirectional peer access is "
        "unavailable (dev %d->%d=%s, %d->%d=%s); disabling RDNA all-reduce.",
        mode,
        dev0,
        dev1,
        fwd01,
        dev1,
        dev0,
        rev10,
    )
    return "off"


def _is_pair_enabled() -> bool:
    return bool(
        envs.VLLM_ROCM_RDNA_PAIR_REDUCE
        or os.getenv("VLLM_ROCM_ML5_GFX1201_PAIR_REDUCE", "0").strip().lower()
        in ("true", "1")
    )


class RdnaAllReduce:
    def __init__(
        self,
        group,
        mode: str,
        *,
        arch: str | None = None,
        large: bool | None = None,
        gather: bool | None = None,
        pair: bool | None = None,
        fp32: bool | None = None,
        sync_ring: bool | None = None,
    ):
        norm_mode = _normalize_mode(mode)
        if norm_mode not in ("p2p", "shm"):
            raise ValueError(
                f"RdnaAllReduce mode must be 'p2p', 'push', or 'shm', got {mode!r}"
            )
        self.mode = norm_mode
        self.arch = (
            normalize_rdna_arch(arch) if arch is not None else detect_rdna_arch()
        )
        if self.arch is None:
            raise RuntimeError(
                f"RdnaAllReduce supports only {SUPPORTED_RDNA_ARCHES}; "
                "could not detect a supported RDNA GPU."
            )

        req_mode = _parse_large_mode(os.environ.get("VLLM_ROCM_RDNA_ALLREDUCE_LARGE"))
        if large is not None:
            if large and req_mode == 0:
                req_mode = 4
            elif not large:
                req_mode = 0
        want_large = self.mode == "p2p" and req_mode != 0
        if req_mode != 0 and self.mode != "p2p":
            logger.warning(
                "VLLM_ROCM_RDNA_ALLREDUCE_LARGE requires p2p mode (active mode=%s); "
                "messages > %d KiB will fall back to RCCL.",
                self.mode,
                _SMALL_MAX_BYTES // 1024,
            )

        self.can_gather = (
            bool(
                envs.VLLM_ROCM_RDNA_FAST_GATHER
                or envs.VLLM_ROCM_ML5_GFX1201_FAST_GATHER
            )
            if gather is None
            else bool(gather)
        )
        self.can_pair = _is_pair_enabled() if pair is None else bool(pair)
        self.can_fp32 = (
            bool(envs.VLLM_ROCM_RDNA_ALLREDUCE_FP32) if fp32 is None else bool(fp32)
        )

        self.fallback_counts: dict[str, int] = {}
        self.call_counts: dict[str, int] = {}
        self._logged_fallbacks: set[tuple[str, str, torch.dtype, tuple[int, ...]]] = (
            set()
        )

        self.lib = lib = _library(
            self.arch, want_large, self.can_gather, self.can_pair, self.can_fp32
        )
        self.rank = rank = dist.get_rank(group)
        self.state = torch.zeros(16, device="cuda", dtype=torch.int32)
        size = lib.space()
        self.host = None
        self._small_ipc_my = 0
        self._small_ipc_peer = 0

        if self.mode == "shm":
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
            self._init_small_p2p(group, max(_SMALL_IPC_BYTES, size))

        self.slot_stride_bytes = size // 2
        self._small_rx_view: torch.Tensor | None = None
        if self.bufs[self.rank]:
            self._small_rx_view = _wrap_device_ptr(self.bufs[self.rank], size)

        self.mid_enabled = False
        self.mid_min_bytes = max(
            0, min(_SMALL_MAX_BYTES, int(envs.VLLM_ROCM_RDNA_AR_MID_MIN_BYTES))
        )
        mid_mode_raw = (
            os.environ.get("VLLM_ROCM_RDNA_AR_MID_MODE", "plain").strip().lower()
        )
        self.mid_coded = mid_mode_raw in ("coded", "coded_nt", "arc", "1", "true")
        self.mid_my_scratch = 0
        self.mid_peer_scratch = 0
        self.mid_my_flags = 0
        self.mid_peer_flags = 0
        self.mid_seq: torch.Tensor | None = None
        if self.mode == "p2p" and self.mid_min_bytes > 0:
            self._init_mid(group)

        want_sync_ring = (
            bool(envs.VLLM_ROCM_GLIMMER_RDNA_AR_SANDWICH_QUANT)
            if sync_ring is None
            else bool(sync_ring)
        )
        self.mid_sync_enabled = False
        self.mid_sync_my_scratch = 0
        self.mid_sync_peer_scratch = 0
        self.mid_sync_my_flags = 0
        self.mid_sync_peer_flags = 0
        self.mid_sync_seq: torch.Tensor | None = None
        self._mid_sync_rx_view: torch.Tensor | None = None
        if self.mode == "p2p" and want_sync_ring and self.mid_min_bytes > 0:
            self._init_mid_sync(group)

        self.ar_v2_enabled = False
        self.ar_v2_my_scratch = 0
        self.ar_v2_peer_scratch = 0
        self.ar_v2_my_flags = 0
        self.ar_v2_peer_flags = 0
        self.ar_v2_seq: torch.Tensor | None = None
        self._ar_v2_my_rx_view: torch.Tensor | None = None
        self._ar_v2_peer_tx_view: torch.Tensor | None = None
        self._ar_v2_my_flags_view: torch.Tensor | None = None
        self._ar_v2_peer_flags_view: torch.Tensor | None = None
        if self.mode == "p2p" and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2:
            self._init_ar_v2(group)

        self.ar_v3_enabled = False
        self.ar_v3_my_scratch = 0
        self.ar_v3_peer_scratch = 0
        self.ar_v3_my_flags = 0
        self.ar_v3_peer_flags = 0
        self.ar_v3_seq: torch.Tensor | None = None
        self._ar_v3_my_rx_view: torch.Tensor | None = None
        self._ar_v3_peer_tx_view: torch.Tensor | None = None
        self._ar_v3_my_flags_view: torch.Tensor | None = None
        self._ar_v3_peer_flags_view: torch.Tensor | None = None
        if self.mode == "p2p" and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3:
            self._init_ar_v3(group)

        self.scale_p2p_enabled = False
        self.scale_p2p_my_ring = 0
        self.scale_p2p_peer_ring = 0
        self.scale_p2p_seq: torch.Tensor | None = None
        self._scale_p2p_my_rx_view: torch.Tensor | None = None
        self._scale_p2p_peer_tx_view: torch.Tensor | None = None
        if self.mode == "p2p" and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
            self._init_scale_p2p(group)

        self._bcast_group = group
        self.bcast_p2p_enabled = False
        self.bcast_p2p_my_ring = 0
        self.bcast_p2p_peer_ring = 0
        self.bcast_p2p_seq: torch.Tensor | None = None
        self._bcast_p2p_my_ring_view: torch.Tensor | None = None
        self._bcast_p2p_peer_ring_view: torch.Tensor | None = None

        self.large_enabled = False
        self.large_mode = 0
        self.large_min_bytes = _SMALL_MAX_BYTES
        self.max_bytes = _SMALL_MAX_BYTES
        self.large_my_scratch = 0
        self.large_peer_scratch = 0
        self.large_my_flags = 0
        self.large_peer_flags = 0
        self.large_seq: torch.Tensor | None = None
        self._overlap_stream: torch.cuda.Stream | None = None
        if want_large:
            self._init_large(group, req_mode)

        logger.info(
            "RDNA TP2 all-reduce ready: arch=%s mode=%s fp32=%s fast_gather=%s "
            "pair=%s mid=%s (min_bytes=%d coded=%s) large=%s (max_bytes=%d)",
            self.arch,
            self.mode,
            self.can_fp32,
            self.can_gather,
            self.can_pair,
            self.mid_enabled,
            self.mid_min_bytes,
            self.mid_coded,
            self.large_enabled,
            self.max_bytes,
        )

    def _init_small_p2p(self, group, alloc_bytes: int) -> None:
        lib = self.lib
        rank = self.rank
        my_ptr = ctypes.c_void_p(0)
        handle = (ctypes.c_ubyte * 64)()
        # Uncached IPC buffers ensure immediate coherence for both flags & data.
        err = lib.ipc_alloc(alloc_bytes, 0, ctypes.byref(my_ptr), handle)
        alloc_ok = err == 0 and bool(my_ptr.value)
        if not _all_ranks_true(group, alloc_ok):
            if my_ptr.value:
                lib.ipc_free(my_ptr.value)
            raise RuntimeError(f"RDNA TP2 small IPC alloc failed (err={err})")

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(handle))
        gathered: list[tuple[int, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_handle_bytes = gathered[1 - rank]  # type: ignore[misc]

        peer_ptr = ctypes.c_void_p(0)
        peer_buf = (ctypes.c_ubyte * 64).from_buffer_copy(peer_handle_bytes)
        err_open = lib.ipc_open(peer_buf, peer_dev, ctypes.byref(peer_ptr))
        open_ok = err_open == 0 and bool(peer_ptr.value)
        if not _all_ranks_true(group, open_ok):
            if peer_ptr.value:
                lib.ipc_close(peer_ptr.value)
            lib.ipc_free(my_ptr.value)
            raise RuntimeError(
                f"RDNA TP2 small IPC open failed (peer_dev={peer_dev}, err={err_open})"
            )

        dist.barrier(group=group)
        self._small_ipc_my = int(my_ptr.value)
        self._small_ipc_peer = int(peer_ptr.value)
        self.bufs = (
            [self._small_ipc_my, self._small_ipc_peer]
            if rank == 0
            else [self._small_ipc_peer, self._small_ipc_my]
        )

    def _init_mid(self, group) -> None:
        lib = self.lib
        rank = self.rank
        # RDNA3 (gfx1100) maps hipDeviceMallocFinegrained cacheable in GL1/GL2/
        # MALL and lacks RDNA4's SCOPE_SYS global_wb/global_inv, so peer PCIe
        # writes require uncached (MTYPE_UC) IPC pages on gfx1100 while gfx1201
        # keeps finegrained (16.11 us @ 213 KB).
        default_mem = "uncached" if self.arch == "gfx1100" else "finegrained"
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_AR_MID_MEM", default_mem)
            .strip()
            .lower()
        )
        finegrained = 0 if mem_pref in ("uncached", "uc", "0") else 1

        scratch_bytes = lib.mid_scratch_bytes()
        flags_bytes = lib.mid_flags_bytes()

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
            logger.warning(
                "RDNA TP2 mid IPC alloc failed (err_sc=%d, err_fl=%d); "
                "mid-size messages will use small exchange.",
                err_sc,
                err_fl,
            )
            if my_fl.value:
                lib.ipc_free(my_fl.value)
            if my_sc.value:
                lib.ipc_free(my_sc.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(sc_handle), bytes(fl_handle))
        gathered: list[tuple[int, bytes, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_sc_bytes, peer_fl_bytes = gathered[1 - rank]  # type: ignore[misc]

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
            logger.warning(
                "RDNA TP2 mid IPC open failed (err_sc=%d, err_fl=%d); "
                "mid-size messages will use small exchange.",
                err_open_sc,
                err_open_fl,
            )
            if peer_fl.value:
                lib.ipc_close(peer_fl.value)
            if peer_sc.value:
                lib.ipc_close(peer_sc.value)
            lib.ipc_free(my_fl.value)
            lib.ipc_free(my_sc.value)
            return

        dist.barrier(group=group)
        self.mid_enabled = True
        self.mid_finegrained = bool(finegrained)
        self.mid_my_scratch = int(my_sc.value)
        self.mid_peer_scratch = int(peer_sc.value)
        self.mid_my_flags = int(my_fl.value)
        self.mid_peer_flags = int(peer_fl.value)
        self.mid_seq = torch.zeros(_MID_MAX_BLOCKS, device="cuda", dtype=torch.int32)

    def _init_mid_sync(self, group) -> None:
        lib = self.lib
        rank = self.rank
        default_mem = "uncached" if self.arch == "gfx1100" else "finegrained"
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_AR_MID_MEM", default_mem)
            .strip()
            .lower()
        )
        finegrained = 0 if mem_pref in ("uncached", "uc", "0") else 1

        scratch_bytes = lib.mid_sync_scratch_bytes()
        flags_bytes = lib.mid_sync_flags_bytes()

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
            logger.warning(
                "RDNA TP2 mid_sync IPC alloc failed (err_sc=%d, err_fl=%d); "
                "fused AR+sandwich mid-size path will fall back to small sync.",
                err_sc,
                err_fl,
            )
            if my_fl.value:
                lib.ipc_free(my_fl.value)
            if my_sc.value:
                lib.ipc_free(my_sc.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(sc_handle), bytes(fl_handle))
        gathered: list[tuple[int, bytes, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_sc_bytes, peer_fl_bytes = gathered[1 - rank]  # type: ignore[misc]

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
            logger.warning(
                "RDNA TP2 mid_sync IPC open failed (err_sc=%d, err_fl=%d); "
                "fused AR+sandwich mid-size path will fall back to small sync.",
                err_open_sc,
                err_open_fl,
            )
            if peer_fl.value:
                lib.ipc_close(peer_fl.value)
            if peer_sc.value:
                lib.ipc_close(peer_sc.value)
            lib.ipc_free(my_fl.value)
            lib.ipc_free(my_sc.value)
            return

        dist.barrier(group=group)
        self.mid_sync_enabled = True
        self.mid_sync_my_scratch = int(my_sc.value)
        self.mid_sync_peer_scratch = int(peer_sc.value)
        self.mid_sync_my_flags = int(my_fl.value)
        self.mid_sync_peer_flags = int(peer_fl.value)
        self.mid_sync_seq = torch.zeros(
            _MID_SYNC_BLOCKS, device="cuda", dtype=torch.int32
        )
        self._mid_sync_rx_view = _wrap_device_ptr(
            self.mid_sync_my_scratch, int(scratch_bytes)
        )

    def _init_ar_v2(self, group) -> None:
        """Allocate dedicated 4-slot flat P2P ring + flags for FlyDSL AR v2."""
        lib = self.lib
        rank = self.rank
        default_mem = "uncached" if self.arch == "gfx1100" else "finegrained"
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_AR_V2_MEM", default_mem).strip().lower()
        )
        finegrained = 0 if mem_pref in ("uncached", "uc", "0") else 1

        my_sc = ctypes.c_void_p(0)
        my_fl = ctypes.c_void_p(0)
        sc_handle = (ctypes.c_ubyte * 64)()
        fl_handle = (ctypes.c_ubyte * 64)()

        err_sc = lib.ipc_alloc(
            _AR_V2_SCRATCH_BYTES, finegrained, ctypes.byref(my_sc), sc_handle
        )
        err_fl = (
            lib.ipc_alloc(
                _AR_V2_FLAGS_BYTES, finegrained, ctypes.byref(my_fl), fl_handle
            )
            if err_sc == 0
            else -1
        )
        alloc_ok = (
            err_sc == 0 and err_fl == 0 and bool(my_sc.value) and bool(my_fl.value)
        )
        if not _all_ranks_true(group, alloc_ok):
            logger.warning(
                "RDNA TP2 AR v2 IPC alloc failed (err_sc=%d, err_fl=%d); "
                "falling back to baseline RDNA AR.",
                err_sc,
                err_fl,
            )
            if my_fl.value:
                lib.ipc_free(my_fl.value)
            if my_sc.value:
                lib.ipc_free(my_sc.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(sc_handle), bytes(fl_handle))
        gathered: list[tuple[int, bytes, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_sc_bytes, peer_fl_bytes = gathered[1 - rank]  # type: ignore[misc]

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
            logger.warning(
                "RDNA TP2 AR v2 IPC open failed (err_sc=%d, err_fl=%d); "
                "falling back to baseline RDNA AR.",
                err_open_sc,
                err_open_fl,
            )
            if peer_fl.value:
                lib.ipc_close(peer_fl.value)
            if peer_sc.value:
                lib.ipc_close(peer_sc.value)
            lib.ipc_free(my_fl.value)
            lib.ipc_free(my_sc.value)
            return

        dist.barrier(group=group)
        self.ar_v2_enabled = True
        self.ar_v2_my_scratch = int(my_sc.value)
        self.ar_v2_peer_scratch = int(peer_sc.value)
        self.ar_v2_my_flags = int(my_fl.value)
        self.ar_v2_peer_flags = int(peer_fl.value)
        self.ar_v2_seq = torch.zeros(
            _AR_V2_MAX_ROWS, device="cuda", dtype=torch.int32
        )
        self._ar_v2_my_rx_view = _wrap_device_ptr(
            self.ar_v2_my_scratch, _AR_V2_SCRATCH_BYTES
        )
        self._ar_v2_peer_tx_view = _wrap_device_ptr(
            self.ar_v2_peer_scratch, _AR_V2_SCRATCH_BYTES
        )
        self._ar_v2_my_flags_view = _wrap_device_ptr(
            self.ar_v2_my_flags, _AR_V2_FLAGS_BYTES
        ).view(torch.int32)
        self._ar_v2_peer_flags_view = _wrap_device_ptr(
            self.ar_v2_peer_flags, _AR_V2_FLAGS_BYTES
        ).view(torch.int32)

    def ar_v2_supports_rows(self, rows: int, *, fused: bool = True) -> bool:
        """Apply chip-specific measured AR v2 row gates (gfx1100 vs gfx1201)."""
        if not self.ar_v2_enabled:
            return False
        if self.arch == "gfx1100":
            return 1 <= rows <= 16
        if self.arch == "gfx1201":
            return fused and rows in (1, 16, 32)
        return 1 <= rows <= _AR_V2_MAX_ROWS

    def ar_v2_buffers(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        str,
    ] | None:
        """Return zero-copy P2P ring views for 1-launch FlyDSL AR v2 kernels."""
        if (
            not self.ar_v2_enabled
            or self._ar_v2_my_rx_view is None
            or self._ar_v2_peer_tx_view is None
            or self._ar_v2_my_flags_view is None
            or self._ar_v2_peer_flags_view is None
            or self.ar_v2_seq is None
        ):
            return None
        return (
            self._ar_v2_my_rx_view,
            self._ar_v2_peer_tx_view,
            self._ar_v2_my_flags_view,
            self._ar_v2_peer_flags_view,
            self.ar_v2_seq,
            self.rank,
            self.arch,
        )

    def _init_scale_p2p(self, group) -> None:
        """Allocate dedicated 32 KiB 4-slot x 128-row x 64B P2P peak ring."""
        lib = self.lib
        rank = self.rank
        default_mem = "uncached" if self.arch == "gfx1100" else "finegrained"
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_SCALE_P2P_MEM", default_mem)
            .strip()
            .lower()
        )
        finegrained = 0 if mem_pref in ("uncached", "uc", "0") else 1

        my_ring = ctypes.c_void_p(0)
        ring_handle = (ctypes.c_ubyte * 64)()
        err_alloc = lib.ipc_alloc(
            _SCALE_P2P_RING_BYTES, finegrained, ctypes.byref(my_ring), ring_handle
        )
        alloc_ok = err_alloc == 0 and bool(my_ring.value)
        if not _all_ranks_true(group, alloc_ok):
            logger.warning(
                "RDNA TP2 fused-scale P2P IPC alloc failed (err=%d); "
                "falling back to gather_bytes.",
                err_alloc,
            )
            if my_ring.value:
                lib.ipc_free(my_ring.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(ring_handle))
        gathered: list[tuple[int, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_handle_bytes = gathered[1 - rank]  # type: ignore[misc]

        peer_ring = ctypes.c_void_p(0)
        peer_buf = (ctypes.c_ubyte * 64).from_buffer_copy(peer_handle_bytes)
        err_open = lib.ipc_open(peer_buf, peer_dev, ctypes.byref(peer_ring))
        open_ok = err_open == 0 and bool(peer_ring.value)
        if not _all_ranks_true(group, open_ok):
            logger.warning(
                "RDNA TP2 fused-scale P2P IPC open failed (err=%d); "
                "falling back to gather_bytes.",
                err_open,
            )
            if peer_ring.value:
                lib.ipc_close(peer_ring.value)
            lib.ipc_free(my_ring.value)
            return

        dist.barrier(group=group)
        self.scale_p2p_enabled = True
        self.scale_p2p_my_ring = int(my_ring.value)
        self.scale_p2p_peer_ring = int(peer_ring.value)
        self.scale_p2p_seq = torch.zeros(
            _SCALE_P2P_MAX_ROWS, device="cuda", dtype=torch.int32
        )
        self._scale_p2p_my_rx_view = _wrap_device_ptr(
            self.scale_p2p_my_ring, _SCALE_P2P_RING_BYTES
        )
        self._scale_p2p_peer_tx_view = _wrap_device_ptr(
            self.scale_p2p_peer_ring, _SCALE_P2P_RING_BYTES
        )
        logger.info(
            "RDNA TP2 fused-scale P2P ring ready: arch=%s rank=%d max_rows=%d "
            "ring_bytes=%d finegrained=%s",
            self.arch,
            self.rank,
            _SCALE_P2P_MAX_ROWS,
            _SCALE_P2P_RING_BYTES,
            bool(finegrained),
        )

    def scale_p2p_buffers(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, str] | None:
        """Return zero-copy P2P ring views for 1-launch fused-scale kernels."""
        if (
            not self.scale_p2p_enabled
            or self._scale_p2p_my_rx_view is None
            or self._scale_p2p_peer_tx_view is None
            or self.scale_p2p_seq is None
        ):
            return None
        return (
            self._scale_p2p_my_rx_view,
            self._scale_p2p_peer_tx_view,
            self.scale_p2p_seq,
            self.rank,
            self.arch,
        )

    def ensure_bcast_p2p(self) -> bool:
        """Initialize the broadcast ring collectively on first use."""
        if (
            self.mode == "p2p"
            and envs.VLLM_ROCM_RDNA_TP2_P2P_BROADCAST
            and self._bcast_group is not None
            and not self.bcast_p2p_enabled
        ):
            group, self._bcast_group = self._bcast_group, None
            self._init_bcast_p2p(group)
        return self.bcast_p2p_enabled

    def _init_bcast_p2p(self, group) -> None:
        """Allocate dedicated 257 KiB 16-slot P2P ring for FlyDSL TP2 broadcast."""
        from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
            is_rdna_tp2_p2p_bcast_supported,
            warm_up_rdna_tp2_p2p_bcast,
        )

        supported = is_rdna_tp2_p2p_bcast_supported(torch.device("cuda"))
        if not _all_ranks_true(group, supported):
            logger.warning(
                "RDNA TP2 P2P broadcast FlyDSL unavailable on arch=%s; "
                "falling back to RCCL broadcast.",
                self.arch,
            )
            return

        lib = self.lib
        rank = self.rank
        default_mem = "uncached" if self.arch == "gfx1100" else "finegrained"
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_BCAST_P2P_MEM", default_mem)
            .strip()
            .lower()
        )
        finegrained = 0 if mem_pref in ("uncached", "uc", "0") else 1

        my_ring = ctypes.c_void_p(0)
        ring_handle = (ctypes.c_ubyte * 64)()
        err_alloc = lib.ipc_alloc(
            _BCAST_P2P_RING_BYTES, finegrained, ctypes.byref(my_ring), ring_handle
        )
        alloc_ok = err_alloc == 0 and bool(my_ring.value)
        if not _all_ranks_true(group, alloc_ok):
            logger.warning(
                "RDNA TP2 P2P broadcast IPC alloc failed (err=%d); "
                "falling back to RCCL broadcast.",
                err_alloc,
            )
            if my_ring.value:
                lib.ipc_free(my_ring.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(ring_handle))
        gathered: list[tuple[int, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_handle_bytes = gathered[1 - rank]  # type: ignore[misc]

        peer_ring = ctypes.c_void_p(0)
        peer_buf = (ctypes.c_ubyte * 64).from_buffer_copy(peer_handle_bytes)
        err_open = lib.ipc_open(peer_buf, peer_dev, ctypes.byref(peer_ring))
        open_ok = err_open == 0 and bool(peer_ring.value)
        if not _all_ranks_true(group, open_ok):
            logger.warning(
                "RDNA TP2 P2P broadcast IPC open failed (err=%d); "
                "falling back to RCCL broadcast.",
                err_open,
            )
            if peer_ring.value:
                lib.ipc_close(peer_ring.value)
            lib.ipc_free(my_ring.value)
            return

        dist.barrier(group=group)
        self.bcast_p2p_enabled = True
        self.bcast_p2p_my_ring = int(my_ring.value)
        self.bcast_p2p_peer_ring = int(peer_ring.value)
        self.bcast_p2p_seq = torch.zeros(2, device="cuda", dtype=torch.int32)
        self._bcast_p2p_my_ring_view = _wrap_device_ptr(
            self.bcast_p2p_my_ring, _BCAST_P2P_RING_BYTES
        )
        self._bcast_p2p_peer_ring_view = _wrap_device_ptr(
            self.bcast_p2p_peer_ring, _BCAST_P2P_RING_BYTES
        )
        # Eagerly compile BOTH send & recv via self-loopback so late_jit == 0
        # even before model warmup / HIP graph capture.
        warm_up_rdna_tp2_p2p_bcast(self.bcast_p2p_seq.device, arch=self.arch)
        logger.info(
            "RDNA TP2 P2P broadcast ring ready: arch=%s rank=%d slots=%d "
            "max_bytes=%d ring_bytes=%d finegrained=%s",
            self.arch,
            self.rank,
            _BCAST_P2P_RING_DEPTH,
            _BCAST_P2P_MAX_BYTES,
            _BCAST_P2P_RING_BYTES,
            bool(finegrained),
        )

    def broadcast(self, x: torch.Tensor, src: int = 0) -> bool:
        """In-place direct P2P broadcast for small contiguous CUDA tensors.

        Returns True if handled via P2P IPC, False if caller should fall back
        to torch.distributed.broadcast.
        """
        if not self.bcast_p2p_enabled:
            return False
        if src not in (0, 1):
            self._log_fallback("broadcast", f"unsupported_src_{src}", x)
            return False
        if not x.is_cuda:
            return False
        if not x.is_contiguous():
            self._log_fallback("broadcast", "non_contiguous", x)
            return False
        nbytes = int(x.nbytes)
        if nbytes == 0:
            return True
        if nbytes > _BCAST_P2P_MAX_BYTES:
            self._log_fallback(
                "broadcast", f"exceeds_max_bytes_{_BCAST_P2P_MAX_BYTES}", x
            )
            return False
        if (
            self._bcast_p2p_my_ring_view is None
            or self._bcast_p2p_peer_ring_view is None
            or self.bcast_p2p_seq is None
        ):
            return False

        from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
            rdna_tp2_p2p_broadcast,
        )

        self._record_call("bcast_p2p")
        rdna_tp2_p2p_broadcast(
            x,
            self._bcast_p2p_my_ring_view,
            self._bcast_p2p_peer_ring_view,
            self.bcast_p2p_seq,
            rank=self.rank,
            src=src,
            arch=self.arch,
        )
        return True

    def _init_ar_v3(self, group) -> None:
        """Allocate the AR v3 P2P ring and 64-byte-sector flags."""
        lib = self.lib
        rank = self.rank
        default_mem = "uncached" if self.arch == "gfx1100" else "finegrained"
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_AR_V3_MEM", default_mem).strip().lower()
        )
        finegrained = 0 if mem_pref in ("uncached", "uc", "0") else 1

        my_sc = ctypes.c_void_p(0)
        my_fl = ctypes.c_void_p(0)
        sc_handle = (ctypes.c_ubyte * 64)()
        fl_handle = (ctypes.c_ubyte * 64)()

        err_sc = lib.ipc_alloc(
            _AR_V3_SCRATCH_BYTES, finegrained, ctypes.byref(my_sc), sc_handle
        )
        err_fl = (
            lib.ipc_alloc(
                _AR_V3_FLAGS_BYTES, finegrained, ctypes.byref(my_fl), fl_handle
            )
            if err_sc == 0
            else -1
        )
        alloc_ok = (
            err_sc == 0 and err_fl == 0 and bool(my_sc.value) and bool(my_fl.value)
        )
        if not _all_ranks_true(group, alloc_ok):
            logger.warning(
                "RDNA TP2 AR v3 IPC alloc failed (err_sc=%d, err_fl=%d); "
                "falling back to baseline RDNA AR.",
                err_sc,
                err_fl,
            )
            if my_fl.value:
                lib.ipc_free(my_fl.value)
            if my_sc.value:
                lib.ipc_free(my_sc.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(sc_handle), bytes(fl_handle))
        gathered: list[tuple[int, bytes, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_sc_bytes, peer_fl_bytes = gathered[1 - rank]  # type: ignore[misc]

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
            logger.warning(
                "RDNA TP2 AR v3 IPC open failed (err_sc=%d, err_fl=%d); "
                "falling back to baseline RDNA AR.",
                err_open_sc,
                err_open_fl,
            )
            if peer_fl.value:
                lib.ipc_close(peer_fl.value)
            if peer_sc.value:
                lib.ipc_close(peer_sc.value)
            lib.ipc_free(my_fl.value)
            lib.ipc_free(my_sc.value)
            return

        dist.barrier(group=group)
        self.ar_v3_enabled = True
        self.ar_v3_my_scratch = int(my_sc.value)
        self.ar_v3_peer_scratch = int(peer_sc.value)
        self.ar_v3_my_flags = int(my_fl.value)
        self.ar_v3_peer_flags = int(peer_fl.value)
        self.ar_v3_seq = torch.zeros(
            _AR_V3_MAX_ROWS, device="cuda", dtype=torch.int32
        )
        self._ar_v3_my_rx_view = _wrap_device_ptr(
            self.ar_v3_my_scratch, _AR_V3_SCRATCH_BYTES
        )
        self._ar_v3_peer_tx_view = _wrap_device_ptr(
            self.ar_v3_peer_scratch, _AR_V3_SCRATCH_BYTES
        )
        self._ar_v3_my_flags_view = _wrap_device_ptr(
            self.ar_v3_my_flags, _AR_V3_FLAGS_BYTES
        ).view(torch.int32)
        self._ar_v3_peer_flags_view = _wrap_device_ptr(
            self.ar_v3_peer_flags, _AR_V3_FLAGS_BYTES
        ).view(torch.int32)
        logger.info(
            "RDNA TP2 AR v3 P2P ring ready: arch=%s rank=%d max_rows=%d "
            "scratch_bytes=%d finegrained=%s",
            self.arch,
            self.rank,
            _AR_V3_MAX_ROWS,
            _AR_V3_SCRATCH_BYTES,
            bool(finegrained),
        )

    def ar_v3_supports_rows(self, rows: int, *, fused: bool = True) -> bool:
        """AR v3 serves M=1..32 (fused SWQ & standalone reduce on both arches).

        Measured on 2x R9700 (`cr97-g0-53`): AR v3 wins +0.706 ms @ M=16 (1.39x)
        and +1.239 ms @ M=32 (1.41x), while M>=64 (>= 0.81 MiB) is faster on the
        incumbent 2:1 ARC-compressed large-ring P2P path.
        """
        del fused
        return self.ar_v3_enabled and 1 <= rows <= 32

    def ar_v3_buffers(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        str,
    ] | None:
        if (
            not self.ar_v3_enabled
            or self._ar_v3_my_rx_view is None
            or self._ar_v3_peer_tx_view is None
            or self._ar_v3_my_flags_view is None
            or self._ar_v3_peer_flags_view is None
            or self.ar_v3_seq is None
        ):
            return None
        return (
            self._ar_v3_my_rx_view,
            self._ar_v3_peer_tx_view,
            self._ar_v3_my_flags_view,
            self._ar_v3_peer_flags_view,
            self.ar_v3_seq,
            self.rank,
            self.arch,
        )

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
        default_mem = "uncached" if self.arch == "gfx1100" else "finegrained"
        mem_pref = (
            os.environ.get("VLLM_ROCM_RDNA_ALLREDUCE_LARGE_MEM", default_mem)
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
            logger.warning(
                "RDNA TP2 large IPC alloc failed (err_sc=%d, err_fl=%d); "
                "large messages will fall back to RCCL.",
                err_sc,
                err_fl,
            )
            if my_fl.value:
                lib.ipc_free(my_fl.value)
            if my_sc.value:
                lib.ipc_free(my_sc.value)
            return

        local_dev = torch.accelerator.current_device_index()
        meta = (local_dev, bytes(sc_handle), bytes(fl_handle))
        gathered: list[tuple[int, bytes, bytes] | None] = [None, None]
        dist.all_gather_object(gathered, meta, group=group)
        peer_dev, peer_sc_bytes, peer_fl_bytes = gathered[1 - rank]  # type: ignore[misc]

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
            logger.warning(
                "RDNA TP2 large IPC open failed (err_sc=%d, err_fl=%d); "
                "large messages will fall back to RCCL.",
                err_open_sc,
                err_open_fl,
            )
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
        self.large_my_scratch = int(my_sc.value)
        self.large_peer_scratch = int(peer_sc.value)
        self.large_my_flags = int(my_fl.value)
        self.large_peer_flags = int(peer_fl.value)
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

    def get_overlap_stream(self) -> torch.cuda.Stream:
        """Lazily create a dedicated high-priority stream for overlapped P2P AR."""
        if self._overlap_stream is None:
            self._overlap_stream = torch.cuda.Stream(priority=-1)
        return self._overlap_stream

    def reduce_large_on_stream(
        self,
        x: torch.Tensor,
        *,
        stream: torch.cuda.Stream,
        blocks: int | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Launch ARC-coded large P2P all-reduce on a caller-specified HIP stream.

        Allows overlapping small-grid (e.g. 4..12 CU) P2P transfers on a
        high-priority comm stream concurrently with large GEMMs on the compute
        stream without mutating `large_active_blocks`. Each workgroup in
        `large_p2p_push_kernel` has independent per-block ring/flag/seq state
        (zero cross-WG barriers), so subtile launches on a FIFO comm stream are
        deadlock-free as long as both ranks enqueue identical `(n16, blocks)`.
        """
        if not self.large_enabled or not self.large_mode:
            return None
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            return None
        nbytes = x.nbytes
        if (
            nbytes <= self.large_min_bytes
            or nbytes > self.max_bytes
            or (nbytes % 16) != 0
            or (x.data_ptr() % 16) != 0
        ):
            return None
        assert self.large_seq is not None
        if out is None:
            y = torch.empty_like(x)
        else:
            if (
                out.dtype != x.dtype
                or out.shape != x.shape
                or not out.is_contiguous()
                or (out.data_ptr() % 16) != 0
            ):
                return None
            y = out
        active_blocks = (
            self.large_active_blocks
            if blocks is None
            else max(1, min(self.large_max_blocks, int(blocks)))
        )
        n16 = nbytes // 16
        self._record_call("reduce_large_overlap_bf16")
        self.lib.launch_large(
            y.data_ptr(),
            x.data_ptr(),
            n16,
            self.large_my_scratch,
            self.large_peer_scratch,
            self.large_my_flags,
            self.large_peer_flags,
            self.large_seq.data_ptr(),
            self.rank,
            self.large_mode,
            active_blocks,
            self.large_tile_kb,
            stream.cuda_stream,
        )
        return y

    def _log_fallback(self, op: str, reason: str, x: torch.Tensor) -> None:
        key = f"{op}:{reason}"
        self.fallback_counts[key] = self.fallback_counts.get(key, 0) + 1
        sig = (op, reason, x.dtype, tuple(x.shape))
        if sig not in self._logged_fallbacks:
            self._logged_fallbacks.add(sig)
            logger.warning(
                "RDNA TP2 %s fallback to RCCL (%s): arch=%s mode=%s dtype=%s "
                "shape=%s nbytes=%d ptr_mod16=%d contiguous=%s",
                op,
                reason,
                self.arch,
                self.mode,
                x.dtype,
                tuple(x.shape),
                x.nbytes,
                x.data_ptr() % 16,
                x.is_contiguous(),
            )

    def _record_call(self, tag: str) -> None:
        self.call_counts[tag] = self.call_counts.get(tag, 0) + 1

    def reduce(self, x: torch.Tensor) -> torch.Tensor | None:
        is_bf16 = x.dtype == torch.bfloat16
        is_fp32 = x.dtype == torch.float32 and self.can_fp32
        if not (is_bf16 or is_fp32):
            reason = (
                "fp32_disabled"
                if x.dtype == torch.float32
                else f"unsupported_dtype_{x.dtype}"
            )
            self._log_fallback("reduce", reason, x)
            return None
        if not x.is_contiguous():
            self._log_fallback("reduce", "non_contiguous", x)
            return None
        nbytes = x.nbytes
        if nbytes == 0:
            self._log_fallback("reduce", "empty", x)
            return None
        if nbytes > self.max_bytes:
            self._log_fallback("reduce", f"exceeds_max_bytes_{self.max_bytes}", x)
            return None
        if nbytes % 16:
            self._log_fallback("reduce", "nbytes_not_16B_multiple", x)
            return None
        if x.data_ptr() % 16:
            self._log_fallback("reduce", "ptr_not_16B_aligned", x)
            return None

        if (
            envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3
            and self.ar_v3_enabled
            and is_bf16
            and x.ndim == 2
            and self.ar_v3_supports_rows(x.shape[0], fused=False)
            and x.shape[1] == _AR_V3_WIDTH
        ):
            bufs = self.ar_v3_buffers()
            if bufs is not None:
                from vllm.models.muse_glimmer.amd.rdna_tp2_ar_v3_flydsl import (
                    rdna_ar_v3_reduce,
                )

                my_rx, peer_tx, my_flags, peer_flags, local_seq, rank, arch = bufs
                self._record_call("reduce_ar_v3_bf16")
                return rdna_ar_v3_reduce(
                    x,
                    my_rx,
                    peer_tx,
                    my_flags,
                    peer_flags,
                    local_seq,
                    rank=rank,
                    max_rows=_AR_V3_MAX_ROWS,
                    arch=arch,
                )

        if (
            envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2
            and self.ar_v2_enabled
            and is_bf16
            and x.ndim == 2
            and self.ar_v2_supports_rows(x.shape[0], fused=False)
            and x.shape[1] == _AR_V2_WIDTH
        ):
            bufs = self.ar_v2_buffers()
            if bufs is not None:
                from vllm.models.muse_glimmer.amd.rdna_tp2_ar_v2_flydsl import (
                    rdna_ar_v2_reduce,
                )

                my_rx, peer_tx, my_flags, peer_flags, local_seq, rank, arch = bufs
                self._record_call("reduce_ar_v2_bf16")
                return rdna_ar_v2_reduce(
                    x,
                    my_rx,
                    peer_tx,
                    my_flags,
                    peer_flags,
                    local_seq,
                    rank=rank,
                    max_rows=_AR_V2_MAX_ROWS,
                    arch=arch,
                )

        n16 = nbytes // 16
        stream = torch.cuda.current_stream().cuda_stream

        if nbytes > _SMALL_MAX_BYTES:
            if not self.large_enabled or not self.large_mode:
                self._log_fallback("reduce", "large_disabled", x)
                return None
            if nbytes <= self.large_min_bytes:
                self._log_fallback("reduce", "below_large_min_bytes", x)
                return None
            assert self.large_seq is not None
            y = torch.empty_like(x)
            if is_fp32:
                self._record_call("reduce_large_fp32")
                self.lib.launch_large_f32(
                    y.data_ptr(),
                    x.data_ptr(),
                    n16,
                    self.large_my_scratch,
                    self.large_peer_scratch,
                    self.large_my_flags,
                    self.large_peer_flags,
                    self.large_seq.data_ptr(),
                    self.rank,
                    self.large_mode,
                    self.large_active_blocks,
                    self.large_tile_kb,
                    stream,
                )
            else:
                self._record_call("reduce_large_bf16")
                self.lib.launch_large(
                    y.data_ptr(),
                    x.data_ptr(),
                    n16,
                    self.large_my_scratch,
                    self.large_peer_scratch,
                    self.large_my_flags,
                    self.large_peer_flags,
                    self.large_seq.data_ptr(),
                    self.rank,
                    self.large_mode,
                    self.large_active_blocks,
                    self.large_tile_kb,
                    stream,
                )
            return y

        if self.mid_enabled and self.mid_min_bytes > 0 and nbytes >= self.mid_min_bytes:
            assert self.mid_seq is not None
            y = torch.empty_like(x)
            if is_fp32:
                self._record_call("reduce_mid_fp32")
                self.lib.launch_mid_f32(
                    y.data_ptr(),
                    x.data_ptr(),
                    n16,
                    self.mid_my_scratch,
                    self.mid_peer_scratch,
                    self.mid_my_flags,
                    self.mid_peer_flags,
                    self.mid_seq.data_ptr(),
                    self.rank,
                    stream,
                )
            else:
                self._record_call("reduce_mid_bf16")
                self.lib.launch_mid(
                    y.data_ptr(),
                    x.data_ptr(),
                    n16,
                    self.mid_my_scratch,
                    self.mid_peer_scratch,
                    self.mid_my_flags,
                    self.mid_peer_flags,
                    self.mid_seq.data_ptr(),
                    self.rank,
                    int(self.mid_coded),
                    stream,
                )
            return y

        y = torch.empty_like(x)
        if is_fp32:
            self._record_call("reduce_small_fp32")
            self.lib.launch_f32(
                y.data_ptr(),
                x.data_ptr(),
                n16,
                self.bufs[self.rank],
                self.bufs[1 - self.rank],
                self.state.data_ptr(),
                self.rank,
                stream,
            )
        else:
            self._record_call("reduce_small_bf16")
            self.lib.launch(
                y.data_ptr(),
                x.data_ptr(),
                n16,
                self.bufs[self.rank],
                self.bufs[1 - self.rank],
                self.state.data_ptr(),
                self.rank,
                stream,
            )
        return y

    def push_sync(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, int] | None:
        """Push BF16 partial `x` to peer and verify arrival in our RX ring slot.

        Returns `(rx_ring_u8, seq_i32, ring_mask, slot_stride_bytes, rank)` so
        a fused FlyDSL consumer (`ar_sandwich_quant`) can read `x` + peer's
        verified partial directly from the RX ring slot with zero extra HBM
        write/read of the summed hidden state, remaining 100% HIP-graph
        replayable.
        """
        if x.dtype != torch.bfloat16:
            return None
        if not x.is_contiguous():
            return None
        nbytes = x.nbytes
        if nbytes == 0 or nbytes > _SMALL_MAX_BYTES:
            return None
        if nbytes % 16 or x.data_ptr() % 16:
            return None

        n16 = nbytes // 16
        stream = torch.cuda.current_stream().cuda_stream

        if (
            self.mid_sync_enabled
            and self.mid_min_bytes > 0
            and nbytes >= self.mid_min_bytes
            and self.mid_sync_seq is not None
            and self._mid_sync_rx_view is not None
        ):
            self._record_call("push_sync_mid_bf16")
            self.lib.launch_mid_sync(
                x.data_ptr(),
                n16,
                self.mid_sync_my_scratch,
                self.mid_sync_peer_scratch,
                self.mid_sync_my_flags,
                self.mid_sync_peer_flags,
                self.mid_sync_seq.data_ptr(),
                self.rank,
                stream,
            )
            return (
                self._mid_sync_rx_view,
                self.mid_sync_seq[:1],
                3,
                _MID_FLAT_SLOT_BYTES,
                self.rank,
            )

        if self._small_rx_view is None:
            return None
        self._record_call("push_sync_small_bf16")
        self.lib.launch_sync(
            x.data_ptr(),
            n16,
            self.bufs[self.rank],
            self.bufs[1 - self.rank],
            self.state.data_ptr(),
            self.rank,
            stream,
        )
        return (
            self._small_rx_view,
            self.state[2:3],
            1,
            self.slot_stride_bytes,
            self.rank,
        )

    def reduce_pair(self, x: torch.Tensor, rest: torch.Tensor) -> torch.Tensor | None:
        """`reduce` of both inputs end to end, without a copy to join them first."""
        if not self.can_pair:
            self._log_fallback("reduce_pair", "pair_disabled", x)
            return None
        size = x.nbytes + rest.nbytes
        if not 0 < size <= _SMALL_MAX_BYTES:
            self._log_fallback("reduce_pair", "size_out_of_range", x)
            return None
        for t in (x, rest):
            if t.dtype != torch.bfloat16:
                self._log_fallback("reduce_pair", f"unsupported_dtype_{t.dtype}", t)
                return None
            if not t.is_contiguous():
                self._log_fallback("reduce_pair", "non_contiguous", t)
                return None
            if t.nbytes % 16:
                self._log_fallback("reduce_pair", "nbytes_not_16B_multiple", t)
                return None
            if t.data_ptr() % 16:
                self._log_fallback("reduce_pair", "ptr_not_16B_aligned", t)
                return None
        y = x.new_empty(size // 2)
        self._record_call("reduce_pair_bf16")
        self.lib.launch_pair(
            y.data_ptr(),
            x.data_ptr(),
            rest.data_ptr(),
            x.nbytes // 16,
            size // 16,
            self.bufs[self.rank],
            self.bufs[1 - self.rank],
            self.state.data_ptr(),
            self.rank,
            torch.cuda.current_stream().cuda_stream,
        )
        return y

    def gather(self, x: torch.Tensor, dim: int) -> torch.Tensor | None:
        """Concatenate both ranks' `x` along `dim`.

        When rows are already 16-byte aligned and 16-byte wide (along dim 0 or
        -1), runs zero-copy directly into the output tensor. For small peak
        gathers (e.g. M=1..16 per-token INT8 activation maxes where row width
        < 16 bytes or not a multiple of 16 bytes), pads the flat payload to a
        16-byte multiple (e.g. M=1 FP32 -> 4 rows / 16 bytes) so it hits the
        fast exchange instead of falling back to RCCL.
        """
        if not self.can_gather:
            self._log_fallback("gather", "gather_disabled", x)
            return None
        if x.ndim == 0 or x.nbytes == 0:
            self._log_fallback("gather", "empty_or_scalar", x)
            return None
        if not x.is_contiguous():
            self._log_fallback("gather", "non_contiguous", x)
            return None

        dim %= x.ndim
        stream = torch.cuda.current_stream().cuda_stream
        rows = 1 if dim == 0 else x.shape[:-1].numel()
        width = x.nbytes // rows if rows else 0

        # Zero-copy fast path when each row is already a 16-byte multiple.
        if (
            dim in (0, x.ndim - 1)
            and 0 < width <= _SMALL_MAX_BYTES
            and width % 16 == 0
            and x.data_ptr() % 16 == 0
        ):
            y = x.new_empty((*x.shape[:dim], 2 * x.shape[dim], *x.shape[dim + 1 :]))
            step = _SMALL_MAX_BYTES // width
            self._record_call("gather_direct")
            for row in range(0, rows, step):
                self.lib.launch_gather(
                    y.data_ptr() + 2 * row * width,
                    x.data_ptr() + row * width,
                    min(step, rows - row) * width // 16,
                    width // 16,
                    self.bufs[self.rank],
                    self.bufs[1 - self.rank],
                    self.state.data_ptr(),
                    self.rank,
                    stream,
                )
            return y

        # Single-kernel byte-granular small gather path: zero F.pad, zero
        # scratch buffer, zero post-copy — handles M=1 4-byte FP32 peaks,
        # [M, 1] dim=-1 gathers, and unaligned small tensors in one launch.
        raw_bytes = x.nbytes
        if raw_bytes <= _SMALL_MAX_BYTES:
            if dim in (0, x.ndim - 1):
                y = x.new_empty(
                    (*x.shape[:dim], 2 * x.shape[dim], *x.shape[dim + 1 :])
                )
                self._record_call("gather_bytes")
                self.lib.launch_gather_bytes(
                    y.data_ptr(),
                    x.data_ptr(),
                    raw_bytes,
                    width,
                    self.bufs[self.rank],
                    self.bufs[1 - self.rank],
                    self.state.data_ptr(),
                    self.rank,
                    stream,
                )
                return y
            tmp = x.new_empty((2, *x.shape))
            self._record_call("gather_bytes")
            self.lib.launch_gather_bytes(
                tmp.data_ptr(),
                x.data_ptr(),
                raw_bytes,
                raw_bytes,
                self.bufs[self.rank],
                self.bufs[1 - self.rank],
                self.state.data_ptr(),
                self.rank,
                stream,
            )
            return tmp.movedim(0, dim).reshape(
                *x.shape[:dim], 2 * x.shape[dim], *x.shape[dim + 1 :]
            )

        if dim not in (0, x.ndim - 1):
            self._log_fallback("gather", f"unsupported_dim_{dim}", x)
        elif width > _SMALL_MAX_BYTES:
            self._log_fallback("gather", "row_exceeds_small_max_bytes", x)
        elif width % 16:
            self._log_fallback("gather", "large_unaligned_row_width", x)
        else:
            self._log_fallback("gather", "ptr_not_16B_aligned", x)
        return None

    def close(self) -> None:
        self._overlap_stream = None
        self._bcast_group = None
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

        if self.bcast_p2p_enabled:
            self.bcast_p2p_enabled = False
            self._bcast_p2p_my_ring_view = None
            self._bcast_p2p_peer_ring_view = None
            if self.bcast_p2p_peer_ring:
                self.lib.ipc_close(self.bcast_p2p_peer_ring)
                self.bcast_p2p_peer_ring = 0
            if self.bcast_p2p_my_ring:
                self.lib.ipc_free(self.bcast_p2p_my_ring)
                self.bcast_p2p_my_ring = 0
            self.bcast_p2p_seq = None

        if self.scale_p2p_enabled:
            self.scale_p2p_enabled = False
            self._scale_p2p_my_rx_view = None
            self._scale_p2p_peer_tx_view = None
            if self.scale_p2p_peer_ring:
                self.lib.ipc_close(self.scale_p2p_peer_ring)
                self.scale_p2p_peer_ring = 0
            if self.scale_p2p_my_ring:
                self.lib.ipc_free(self.scale_p2p_my_ring)
                self.scale_p2p_my_ring = 0
            self.scale_p2p_seq = None

        if self.ar_v3_enabled:
            self.ar_v3_enabled = False
            self._ar_v3_my_rx_view = None
            self._ar_v3_peer_tx_view = None
            self._ar_v3_my_flags_view = None
            self._ar_v3_peer_flags_view = None
            if self.ar_v3_peer_flags:
                self.lib.ipc_close(self.ar_v3_peer_flags)
                self.ar_v3_peer_flags = 0
            if self.ar_v3_peer_scratch:
                self.lib.ipc_close(self.ar_v3_peer_scratch)
                self.ar_v3_peer_scratch = 0
            if self.ar_v3_my_flags:
                self.lib.ipc_free(self.ar_v3_my_flags)
                self.ar_v3_my_flags = 0
            if self.ar_v3_my_scratch:
                self.lib.ipc_free(self.ar_v3_my_scratch)
                self.ar_v3_my_scratch = 0
            self.ar_v3_seq = None

        if self.ar_v2_enabled:
            self.ar_v2_enabled = False
            self._ar_v2_my_rx_view = None
            self._ar_v2_peer_tx_view = None
            self._ar_v2_my_flags_view = None
            self._ar_v2_peer_flags_view = None
            if self.ar_v2_peer_flags:
                self.lib.ipc_close(self.ar_v2_peer_flags)
                self.ar_v2_peer_flags = 0
            if self.ar_v2_peer_scratch:
                self.lib.ipc_close(self.ar_v2_peer_scratch)
                self.ar_v2_peer_scratch = 0
            if self.ar_v2_my_flags:
                self.lib.ipc_free(self.ar_v2_my_flags)
                self.ar_v2_my_flags = 0
            if self.ar_v2_my_scratch:
                self.lib.ipc_free(self.ar_v2_my_scratch)
                self.ar_v2_my_scratch = 0
            self.ar_v2_seq = None

        if self.mid_sync_enabled:
            self.mid_sync_enabled = False
            self._mid_sync_rx_view = None
            if self.mid_sync_peer_flags:
                self.lib.ipc_close(self.mid_sync_peer_flags)
                self.mid_sync_peer_flags = 0
            if self.mid_sync_peer_scratch:
                self.lib.ipc_close(self.mid_sync_peer_scratch)
                self.mid_sync_peer_scratch = 0
            if self.mid_sync_my_flags:
                self.lib.ipc_free(self.mid_sync_my_flags)
                self.mid_sync_my_flags = 0
            if self.mid_sync_my_scratch:
                self.lib.ipc_free(self.mid_sync_my_scratch)
                self.mid_sync_my_scratch = 0
            self.mid_sync_seq = None

        if self.mid_enabled:
            self.mid_enabled = False
            if self.mid_peer_flags:
                self.lib.ipc_close(self.mid_peer_flags)
                self.mid_peer_flags = 0
            if self.mid_peer_scratch:
                self.lib.ipc_close(self.mid_peer_scratch)
                self.mid_peer_scratch = 0
            if self.mid_my_flags:
                self.lib.ipc_free(self.mid_my_flags)
                self.mid_my_flags = 0
            if self.mid_my_scratch:
                self.lib.ipc_free(self.mid_my_scratch)
                self.mid_my_scratch = 0
            self.mid_seq = None

        if self.host is not None:
            self.lib.unreg(self.host.data_ptr())
            self.host = None
        else:
            if self._small_ipc_peer:
                self.lib.ipc_close(self._small_ipc_peer)
                self._small_ipc_peer = 0
            if self._small_ipc_my:
                self.lib.ipc_free(self._small_ipc_my)
                self._small_ipc_my = 0
