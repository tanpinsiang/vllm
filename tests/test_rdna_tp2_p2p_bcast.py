# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU verification (unit + ISA audit + rj_waitcheck + rocJITsu race/value +
positive controls) and 2-GPU bare-metal silicon benchmark for
`VLLM_ROCM_RDNA_TP2_P2P_BROADCAST` (`gfx1201` Two R9700 & `gfx1100` Two 7900 XTX).

Usage:
  # 1. Pure CPU unit tests (no GPU / no rocJITsu):
  python3 tests/test_rdna_tp2_p2p_bcast.py --mode unit

  # 2. Dual-arch ISA + static rj_waitcheck audit (run under rocJITsu or ROCm):
  python3 tests/test_rdna_tp2_p2p_bcast.py --mode isa-audit --arch gfx1201
  python3 tests/test_rdna_tp2_p2p_bcast.py --mode isa-audit --arch gfx1100

  # 3. Full rocJITsu CPU race + value + 0-late-JIT verification:
  rj_run.sh --target gfx1201 --mode race --test tests/test_rdna_tp2_p2p_bcast.py -- --mode cpu-verify --arch gfx1201
  rj_run.sh --target gfx1100 --mode race --test tests/test_rdna_tp2_p2p_bcast.py -- --mode cpu-verify --arch gfx1100

  # 4. Positive race control (`--expect-race` MUST trigger RACE):
  rj_run.sh --target gfx1201 --mode race --expect-race --test tests/test_rdna_tp2_p2p_bcast.py -- --mode cpu-mutant-race --arch gfx1201

  # 5. Bare-metal 2-GPU silicon correctness + 10,000-op HIP-graph stress + A/B latency:
  VLLM_ROCM_RDNA_ALLREDUCE=p2p VLLM_ROCM_RDNA_TP2_P2P_BROADCAST=1 \
    torchrun --nproc-per-node=2 tests/test_rdna_tp2_p2p_bcast.py --mode silicon-bench
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def _ensure_vllm_importable() -> None:
    """Allow running CPU/rocJITsu tests in minimal venvs lacking optional vLLM deps.

    On real vLLM/GPU containers `import vllm` succeeds directly and this is a no-op.
    In minimal CPU venvs (e.g. rocJITsu venv without `packaging`/`msgspec`), load
    the REAL repo modules (`vllm/envs.py`, `rdna_tp2_p2p_bcast_flydsl.py`, etc.)
    straight from this worktree without touching any mocked kernel code.
    """
    try:
        import vllm.envs  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    wt = Path(__file__).resolve().parents[1]

    def _pkg(name: str, rel: str) -> types.ModuleType:
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            mod.__path__ = [str(wt / rel)]
            sys.modules[name] = mod
        return mod

    def _load(name: str, rel: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, str(wt / rel))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    # Lightweight package shells so submodule imports resolve directly to disk
    _pkg("vllm", "vllm")
    _pkg("vllm.distributed", "vllm/distributed")
    _pkg("vllm.distributed.device_communicators", "vllm/distributed/device_communicators")
    _pkg("vllm.v1", "vllm/v1")
    _pkg("vllm.v1.attention", "vllm/v1/attention")
    _pkg("vllm.v1.attention.ops", "vllm/v1/attention/ops")
    _pkg("vllm.v1.attention.ops.flydsl_kernels", "vllm/v1/attention/ops/flydsl_kernels")
    _pkg("vllm.platforms", "vllm/platforms")

    # Minimal logger + platform shim (only for non-vLLM CPU venv)
    import logging

    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda n: logging.getLogger(n)
    sys.modules["vllm.logger"] = logger_mod

    plat_mod = sys.modules["vllm.platforms"]
    plat_mod.current_platform = SimpleNamespace(is_rocm=lambda: True)

    # Load REAL vllm/envs.py and REAL flydsl_kernels/__init__.py from worktree!
    sys.modules["vllm"].envs = _load("vllm.envs", "vllm/envs.py")
    _load(
        "vllm.v1.attention.ops.flydsl_kernels",
        "vllm/v1/attention/ops/flydsl_kernels/__init__.py",
    )


def _assert_bytes_equal(got: torch.Tensor, ref: torch.Tensor, tag: str) -> int:
    g_u8 = got.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    r_u8 = ref.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    assert g_u8.numel() == r_u8.numel(), (
        f"{tag}: nbytes mismatch got={g_u8.numel()} ref={r_u8.numel()}"
    )
    diff = int((g_u8 != r_u8).sum().item())
    if diff == 0:
        print(f"VALUE {tag} PASS nbytes={g_u8.numel()} diff_bytes=0", flush=True)
    else:
        print(f"VALUE {tag} FAIL nbytes={g_u8.numel()} diff_bytes={diff}", flush=True)
    return diff


# ---------------------------------------------------------------------------
# Mode 1: Pure CPU Unit Tests (envs, fallback routing, TreeTensorParallel)
# ---------------------------------------------------------------------------


def run_unit_tests() -> None:
    _ensure_vllm_importable()
    import ast
    import vllm.envs as envs

    wt = Path(__file__).resolve().parents[1]

    # 1. Default OFF in vllm.envs (loaded from REAL vllm/envs.py!)
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("VLLM_ROCM_RDNA_TP2_P2P_BROADCAST", None)
        assert envs.VLLM_ROCM_RDNA_TP2_P2P_BROADCAST is False, (
            "VLLM_ROCM_RDNA_TP2_P2P_BROADCAST must default OFF"
        )
    with patch.dict(os.environ, {"VLLM_ROCM_RDNA_TP2_P2P_BROADCAST": "1"}):
        assert envs.VLLM_ROCM_RDNA_TP2_P2P_BROADCAST is True
    assert "VLLM_ROCM_RDNA_TP2_P2P_BROADCAST" in envs.environment_variables
    print("UNIT env_default_off PASS", flush=True)

    # 2. Check RdnaAllReduce.broadcast guardrails & fallback accounting
    #    (Use full import when vLLM deps exist; otherwise load rdna_ar AST/class cleanly)
    try:
        from vllm.distributed.device_communicators.rdna_ar import (
            _BCAST_P2P_MAX_BYTES,
            RdnaAllReduce,
        )
        from vllm.distributed.parallel_state import GroupCoordinator
        from vllm.v1.worker.gpu.spec_decode.dflash2.tree_runtime import (
            DeviceDraftTree,
            TreeTensorParallel,
        )
        full_vllm = True
    except ModuleNotFoundError:
        full_vllm = False
        # Verify real rdna_tp2_p2p_bcast_flydsl constants & helpers directly
        from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
            BCAST_P2P_ACK_OFF,
            BCAST_P2P_FLAG_OFF,
            BCAST_P2P_MAX_BYTES,
            BCAST_P2P_RING_BYTES,
            BCAST_P2P_RING_DEPTH,
            BCAST_P2P_SLOT_STRIDE,
            _align_mode_for_ptr,
        )
        assert BCAST_P2P_RING_DEPTH == 16
        assert BCAST_P2P_MAX_BYTES == 16384
        assert BCAST_P2P_FLAG_OFF == 16384
        assert BCAST_P2P_SLOT_STRIDE == 16448 and BCAST_P2P_SLOT_STRIDE % 64 == 0
        assert BCAST_P2P_ACK_OFF == 16 * 16448 and BCAST_P2P_ACK_OFF % 64 == 0
        assert BCAST_P2P_RING_BYTES == 16 * 16448 + 64 and BCAST_P2P_RING_BYTES % 64 == 0
        assert _align_mode_for_ptr(0x1000) == 2
        assert _align_mode_for_ptr(0x1004) == 1
        assert _align_mode_for_ptr(0x1008) == 1
        assert _align_mode_for_ptr(0x1001) == 0

        # Verify AST + wiring invariants in rdna_ar.py, parallel_state.py, tree_runtime.py, warmup_rdna_common.py
        for rel, required in [
            (
                "vllm/distributed/device_communicators/rdna_ar.py",
                ["_init_bcast_p2p", "def broadcast(", "bcast_p2p_enabled", "warm_up_rdna_tp2_p2p_bcast", "bcast_p2p_peer_ring"],
            ),
            (
                "vllm/distributed/parallel_state.py",
                ["VLLM_ROCM_RDNA_TP2_P2P_BROADCAST", "rdna_comm.broadcast("],
            ),
            (
                "vllm/v1/worker/gpu/spec_decode/dflash2/tree_runtime.py",
                ["VLLM_ROCM_RDNA_TP2_P2P_BROADCAST", "self.batched_topology.view(-1)[: 4 * total_rows].view(4, total_rows)"],
            ),
            (
                "vllm/models/muse_glimmer/amd/warmup_rdna_common.py",
                ["_warmup_rdna_tp2_p2p_bcast", "warm_up_rdna_tp2_p2p_bcast"],
            ),
        ]:
            src = (wt / rel).read_text()
            ast.parse(src)
            for tok in required:
                assert tok in src, f"Missing {tok!r} in {rel}"

        # Also test contiguous view math for sync_batched_tree directly on CPU tensors!
        bt = torch.empty((4, 64), dtype=torch.int64)
        for total_rows in (1, 7, 16, 33, 64):
            view = bt.view(-1)[: 4 * total_rows].view(4, total_rows)
            assert view.is_contiguous() and view.shape == (4, total_rows)
            parts = view.unbind()
            vals = [torch.arange(total_rows, dtype=torch.int64) + k * 100 for k in range(4)]
            for out_p, v in zip(parts, vals, strict=True):
                out_p.copy_(v)
            for k, v in enumerate(vals):
                assert torch.equal(view[k], v)
        print("UNIT minimal_venv_wiring_and_contiguous_view PASS", flush=True)
        print("ALL_UNIT_TESTS PASS", flush=True)
        return

    comm = object.__new__(RdnaAllReduce)
    comm.arch = "gfx1201"
    comm.mode = "p2p"
    comm.rank = 0
    comm.bcast_p2p_enabled = True
    comm._bcast_p2p_my_ring_view = torch.zeros(16, dtype=torch.uint8)
    comm._bcast_p2p_peer_ring_view = torch.zeros(16, dtype=torch.uint8)
    comm.bcast_p2p_seq = torch.zeros(2, dtype=torch.int32)
    comm.call_counts = {}
    comm.fallback_counts = {}
    comm._logged_fallbacks = set()

    # CPU tensor must cleanly return False (fallback to dist.broadcast)
    cpu_t = torch.zeros(64, dtype=torch.int64)
    assert comm.broadcast(cpu_t, src=0) is False

    # Fake CUDA tensor checks without requiring live GPU hardware
    class _FakeCudaTensor:
        def __init__(self, nbytes: int, contig: bool = True, ptr: int = 0x1000):
            self.is_cuda = True
            self.nbytes = nbytes
            self._contig = contig
            self._ptr = ptr
            self.dtype = torch.int64
            self.shape = (nbytes // 8,) if nbytes >= 8 else (nbytes,)

        def is_contiguous(self) -> bool:
            return self._contig

        def data_ptr(self) -> int:
            return self._ptr

    # Non-contiguous -> False + fallback logged
    assert comm.broadcast(_FakeCudaTensor(512, contig=False), src=0) is False
    assert comm.fallback_counts.get("broadcast:non_contiguous", 0) == 1

    # Oversized (> 16 KiB) -> False + fallback logged
    assert (
        comm.broadcast(_FakeCudaTensor(_BCAST_P2P_MAX_BYTES + 8, contig=True), src=0)
        is False
    )
    assert (
        comm.fallback_counts.get(
            f"broadcast:exceeds_max_bytes_{_BCAST_P2P_MAX_BYTES}", 0
        )
        == 1
    )

    # Empty -> True no-op
    assert comm.broadcast(_FakeCudaTensor(0, contig=True), src=0) is True

    # Invalid src -> False + fallback logged
    assert comm.broadcast(_FakeCudaTensor(512, contig=True), src=2) is False
    assert comm.fallback_counts.get("broadcast:unsupported_src_2", 0) == 1

    # Valid CUDA contiguous 264B & 512B -> dispatches to rdna_tp2_p2p_broadcast
    dispatched: list[tuple[int, int, int, str]] = []

    def _fake_bcast(tensor, my_r, peer_r, seq, *, rank, src, arch):
        dispatched.append((tensor.nbytes, rank, src, arch))

    try:
        import vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl  # noqa: F401

        bcast_ctx = patch(
            "vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl."
            "rdna_tp2_p2p_broadcast",
            side_effect=_fake_bcast,
        )
    except ModuleNotFoundError:
        fake_mod = types.ModuleType(
            "vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl"
        )
        fake_mod.rdna_tp2_p2p_broadcast = _fake_bcast  # type: ignore[attr-defined]
        bcast_ctx = patch.dict(
            sys.modules,
            {
                "vllm.distributed.device_communicators."
                "rdna_tp2_p2p_bcast_flydsl": fake_mod
            },
        )

    with bcast_ctx:
        assert comm.broadcast(_FakeCudaTensor(264), src=0) is True
        assert comm.broadcast(_FakeCudaTensor(512), src=1) is True
        assert comm.broadcast(_FakeCudaTensor(_BCAST_P2P_MAX_BYTES), src=0) is True
    assert dispatched == [(264, 0, 0, "gfx1201"), (512, 0, 1, "gfx1201"), (16384, 0, 0, "gfx1201")]
    assert comm.call_counts.get("bcast_p2p", 0) == 3

    # Disabled flag -> returns False immediately
    comm.bcast_p2p_enabled = False
    assert comm.broadcast(_FakeCudaTensor(512), src=0) is False
    print("UNIT rdna_comm_broadcast_guards PASS", flush=True)

    # 3. GroupCoordinator.broadcast dispatch gating
    gc = object.__new__(GroupCoordinator)
    gc.world_size = 2
    gc.ranks = [0, 1]
    gc.device_group = "fake_group"
    bcast_hits = []
    fake_rdna = SimpleNamespace(
        broadcast=lambda x, src=0: (bcast_hits.append((x.nbytes, src)) or True)
    )
    gc.device_communicator = SimpleNamespace(rdna_comm=fake_rdna)
    dist_hits = []

    with (
        patch.dict(os.environ, {"VLLM_ROCM_RDNA_TP2_P2P_BROADCAST": "0"}),
        patch(
            "torch.distributed.broadcast",
            side_effect=lambda t, src, group: dist_hits.append((t.nbytes, src)),
        ),
    ):
        gc.broadcast(_FakeCudaTensor(512), src=0)
    assert len(bcast_hits) == 0 and dist_hits == [(512, 0)]

    with (
        patch.dict(os.environ, {"VLLM_ROCM_RDNA_TP2_P2P_BROADCAST": "1"}),
        patch(
            "torch.distributed.broadcast",
            side_effect=lambda t, src, group: dist_hits.append((t.nbytes, src)),
        ),
    ):
        gc.broadcast(_FakeCudaTensor(264), src=0)
        # CPU tensor still routes to torch.distributed.broadcast
        gc.broadcast(torch.zeros(10, dtype=torch.int64), src=0)
    assert bcast_hits == [(264, 0)]
    assert dist_hits == [(512, 0), (80, 0)]
    print("UNIT group_coordinator_broadcast_gate PASS", flush=True)

    # 4. TreeTensorParallel.sync_batched_tree contiguity when enabled
    seen_packed: list[tuple[bool, tuple[int, ...]]] = []

    class _DummyGroup:
        rank_in_group = 0

        def broadcast(self, packed, src=0):
            seen_packed.append((packed.is_contiguous(), tuple(packed.shape)))
            return packed

    ttp = TreeTensorParallel(_DummyGroup(), torch.device("cpu"))
    for total_rows in (1, 7, 16, 33, 64):
        tree = DeviceDraftTree(
            tokens=torch.arange(total_rows, dtype=torch.int64),
            parents=torch.arange(total_rows, dtype=torch.int64) - 1,
            depths=torch.arange(total_rows, dtype=torch.int64) % 4,
            ancestors=torch.arange(total_rows, dtype=torch.int64) * 3,
        )
        with patch.dict(os.environ, {"VLLM_ROCM_RDNA_TP2_P2P_BROADCAST": "1"}):
            ttp.sync_batched_tree(tree)
        is_c, shp = seen_packed[-1]
        assert is_c is True and shp == (4, total_rows), (
            f"Expected contiguous (4, {total_rows}), got contig={is_c} shape={shp}"
        )
    # Default OFF preserves exact legacy non-contiguous slice for total_rows < 64
    tree7 = DeviceDraftTree(
        tokens=torch.arange(7, dtype=torch.int64),
        parents=torch.zeros(7, dtype=torch.int64),
        depths=torch.zeros(7, dtype=torch.int64),
        ancestors=torch.zeros(7, dtype=torch.int64),
    )
    with patch.dict(os.environ, {"VLLM_ROCM_RDNA_TP2_P2P_BROADCAST": "0"}):
        ttp.sync_batched_tree(tree7)
    assert seen_packed[-1] == (False, (4, 7))
    print("UNIT tree_batched_topology_contiguous PASS", flush=True)
    print("ALL_UNIT_TESTS PASS", flush=True)


# ---------------------------------------------------------------------------
# Mode 2: Dual-Arch ISA Audit + rj_waitcheck --exhaustive
# ---------------------------------------------------------------------------


def _find_tool(candidates: list[str]) -> str | None:
    for p in candidates:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _extract_runner_hsacos(runners: list[tuple[str, object]], out_dir: str) -> list[str]:
    """Extract ELF `.hsaco` bytes from compiled FlyDSL `_run_compiled` runners."""
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []
    seen: set[int] = set()
    for label, runner in runners:
        launcher = runner.args[0] if hasattr(runner, "args") and runner.args else runner
        comp = getattr(launcher, "_cf", None)
        if comp is None:
            continue
        bins = (
            comp.binaries()
            if callable(getattr(comp, "binaries", None))
            else getattr(comp, "binaries", None)
        )
        items = (
            list(bins.items())
            if isinstance(bins, dict)
            else ([(label, bins)] if isinstance(bins, (bytes, bytearray)) else [])
        )
        for name, data in items:
            if not isinstance(data, (bytes, bytearray)) or data[:4] != b"\x7fELF":
                continue
            h = hash(bytes(data))
            if h in seen:
                continue
            seen.add(h)
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{label}_{name}")[:120]
            out_path = os.path.join(out_dir, f"{len(written):02d}_{safe}.hsaco")
            Path(out_path).write_bytes(bytes(data))
            written.append(out_path)
    return written


def run_isa_audit(arch: str, waitcheck_bin: str | None) -> None:
    _ensure_vllm_importable()
    assert arch in ("gfx1201", "gfx1100"), f"unsupported arch={arch}"
    is_gfx12 = arch.startswith("gfx12")

    with tempfile.TemporaryDirectory(prefix=f"bcast_isa_{arch}_") as dump_dir:
        os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"

        from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
            BCAST_P2P_RING_BYTES,
            _build_bcast_recv,
            _build_bcast_send,
        )

        device = torch.device("cuda")
        ring = torch.zeros(BCAST_P2P_RING_BYTES, dtype=torch.uint8, device=device)
        seq_tx = torch.zeros(2, dtype=torch.int32, device=device)
        seq_rx = torch.zeros(2, dtype=torch.int32, device=device)
        buf = torch.zeros(64, dtype=torch.int64, device=device)
        stream = torch.cuda.current_stream()

        objdump = _find_tool(
            [
                "/opt/rocm/llvm/bin/llvm-objdump",
            ]
        )
        readelf = _find_tool(
            [
                "/opt/rocm/llvm/bin/llvm-readelf",
            ]
        )
        wc = _find_tool(
            [
                waitcheck_bin or "",
                os.environ.get("RJ_WAITCHECK", "rj_waitcheck"),
            ]
        )

        r_send = _build_bcast_send(is_gfx12)
        r_recv = _build_bcast_recv(is_gfx12)
        for runner in (r_send, r_recv):
            if hasattr(runner.args[0], "_cf"):
                delattr(runner.args[0], "_cf")

        r_send(int(buf.data_ptr()), ring, ring, seq_tx, 512, 0, 2, stream)
        r_recv(int(buf.data_ptr()), ring, ring, seq_rx, 512, 0, 2, stream)
        torch.cuda.synchronize()

        hsacos = _extract_runner_hsacos([("send", r_send), ("recv", r_recv)], dump_dir)
        print(f"ISA_AUDIT arch={arch} hsacos={len(hsacos)} dir={dump_dir}", flush=True)
        for f in hsacos:
            if readelf:
                notes = subprocess.check_output(
                    [readelf, "--notes", f], text=True, stderr=subprocess.STDOUT
                )
                vgpr = sgpr = lds = priv = 0
                for line in notes.splitlines():
                    s = line.strip()
                    if s.startswith(".vgpr_count:"):
                        vgpr = int(s.split(":")[-1].strip())
                    elif s.startswith(".sgpr_count:"):
                        sgpr = int(s.split(":")[-1].strip())
                    elif s.startswith(".group_segment_fixed_size:"):
                        lds = int(s.split(":")[-1].strip())
                    elif s.startswith(".private_segment_fixed_size:"):
                        priv = int(s.split(":")[-1].strip())
                print(
                    f"  META {os.path.basename(f)}: vgpr={vgpr} sgpr={sgpr} "
                    f"lds={lds}B priv={priv}B",
                    flush=True,
                )
                assert priv == 0, f"Private scratch memory detected in {f}: {priv}B"
            if objdump:
                dis = subprocess.check_output(
                    [objdump, "-d", f], text=True, stderr=subprocess.STDOUT
                )
                spills = len(re.findall(r"\bscratch_(load|store)\b", dis))
                gwb = len(re.findall(r"\b(global_wb|buffer_wb)\b", dis))
                ginv = len(re.findall(r"\b(global_inv|buffer_gl1_inv)\b", dis))
                s256 = len(re.findall(r"\bs_load_b256\b", dis))
                print(
                    f"  ISA {os.path.basename(f)}: spills={spills} global_wb={gwb} "
                    f"global_inv={ginv} s_load_b256={s256}",
                    flush=True,
                )
                assert spills == 0, f"Spills detected in {f}: {spills}"
                assert gwb == 0, f"Forbidden global_wb in {f}: {gwb}"
                assert ginv == 0, f"Forbidden global_inv in {f}: {ginv}"
                assert s256 == 0, f"Forbidden s_load_b256 in {f}: {s256}"
                if is_gfx12:
                    assert "TH_STORE_BYPASS" in dis or "TH_LOAD_BYPASS" in dis, (
                        f"Missing TH_*_BYPASS in gfx1201 ISA of {f}"
                    )
                    assert "SCOPE_SYS" in dis, f"Missing SCOPE_SYS in gfx1201 ISA of {f}"
                    assert "s_wait_storecnt" in dis, (
                        f"Missing s_wait_storecnt in gfx1201 ISA of {f}"
                    )
                else:
                    assert "glc" in dis and "slc" in dis and "dlc" in dis, (
                        f"Missing glc/slc/dlc bypass flags in gfx1100 ISA of {f}"
                    )
            if wc:
                res = subprocess.run(
                    [wc, "--target", arch, "--exhaustive", f],
                    capture_output=True,
                    text=True,
                )
                print(
                    f"  WAITCHECK {os.path.basename(f)} rc={res.returncode}: "
                    f"{(res.stdout + res.stderr).strip()[:200]}",
                    flush=True,
                )
                assert res.returncode == 0, (
                    f"rj_waitcheck failed on {f}: {res.stdout}\n{res.stderr}"
                )
        assert len(hsacos) == 2, f"Expected 2 compiled code objects, got {len(hsacos)}"
        print(f"ISA_AUDIT arch={arch} PASS ({len(hsacos)} code objects)", flush=True)


# ---------------------------------------------------------------------------
# Mode 3: rocJITsu CPU Verification (`--mode race` + 0-late-JIT + full matrix)
# ---------------------------------------------------------------------------


def run_cpu_verify(arch: str) -> None:
    _ensure_vllm_importable()
    import flydsl.compiler as flyc

    from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
        BCAST_P2P_ACK_OFF,
        BCAST_P2P_MAX_BYTES,
        BCAST_P2P_RING_BYTES,
        rdna_tp2_p2p_bcast_recv,
        rdna_tp2_p2p_bcast_send,
        warm_up_rdna_tp2_p2p_bcast,
    )

    device = torch.device("cuda")
    torch.manual_seed(20261227)

    # 1. Warmup MUST compile BOTH send & recv via self-loopback
    warm_up_rdna_tp2_p2p_bcast(device, arch=arch)
    torch.cuda.synchronize()

    # 2. Trap flyc.compile to strictly enforce ZERO late JIT on every shape/dtype/align!
    jit_calls: list[str] = []
    orig_compile = flyc.compile

    def _forbid_late_jit(*args, **kwargs):
        jit_calls.append(repr(args[0]) if args else "unknown")
        return orig_compile(*args, **kwargs)

    flyc.compile = _forbid_late_jit
    try:
        # Simulate exact 2-rank memory topology on single emulated GPU:
        #   Rank 0: my_ring=ring0, peer_ring=ring1, local_seq=seq0
        #   Rank 1: my_ring=ring1, peer_ring=ring0, local_seq=seq1
        ring0 = torch.zeros(BCAST_P2P_RING_BYTES, dtype=torch.uint8, device=device)
        ring1 = torch.zeros(BCAST_P2P_RING_BYTES, dtype=torch.uint8, device=device)
        seq0 = torch.zeros(2, dtype=torch.int32, device=device)
        seq1 = torch.zeros(2, dtype=torch.int32, device=device)

        def _do_bcast(
            src_tensor: torch.Tensor, dst_tensor: torch.Tensor, src: int, tag: str
        ) -> None:
            if src == 0:
                rdna_tp2_p2p_bcast_send(
                    src_tensor, ring0, ring1, seq0, channel=0, arch=arch
                )
                rdna_tp2_p2p_bcast_recv(
                    dst_tensor, ring1, ring0, seq1, channel=0, arch=arch
                )
            else:
                rdna_tp2_p2p_bcast_send(
                    src_tensor, ring1, ring0, seq1, channel=1, arch=arch
                )
                rdna_tp2_p2p_bcast_recv(
                    dst_tensor, ring0, ring1, seq0, channel=1, arch=arch
                )
            torch.cuda.synchronize()
            diff = _assert_bytes_equal(dst_tensor, src_tensor, tag)
            assert diff == 0, f"{tag} failed with diff_bytes={diff}"

        def _rand_gpu(lo: int, hi: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.randint(lo, hi, shape, dtype=dtype, device="cpu").to(device)

        def _fill_gpu(shape: tuple[int, ...], val: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.full(shape, val, dtype=dtype, device="cpu").to(device)

        # Case 1: sync_tree (4, 16) int64 = 512 B (16B-aligned, src=0)
        x_tree = _rand_gpu(-(1 << 60), 1 << 60, (4, 16), torch.int64)
        y_tree = _fill_gpu((4, 16), -999, torch.int64)
        _do_bcast(x_tree, y_tree, src=0, tag=f"{arch}_sync_tree_512B_src0")

        # Case 2: sync_path (33,) int64 = 264 B (16B-aligned + 8B dword tail, src=0)
        x_path = _rand_gpu(-(1 << 60), 1 << 60, (33,), torch.int64)
        y_path = _fill_gpu((33,), -777, torch.int64)
        _do_bcast(x_path, y_path, src=0, tag=f"{arch}_sync_path_264B_src0")

        # Case 3: sync_batched_tree (4, 13) int64 = 416 B (src=0)
        x_bt = _rand_gpu(-(1 << 60), 1 << 60, (4, 13), torch.int64)
        y_bt = _fill_gpu((4, 13), 0, torch.int64)
        _do_bcast(x_bt, y_bt, src=0, tag=f"{arch}_batched_tree_416B_src0")

        # Case 4: sync_batched_path (149,) int64 = 1,192 B (src=0)
        x_bp = _rand_gpu(-(1 << 60), 1 << 60, (149,), torch.int64)
        y_bp = _fill_gpu((149,), 0, torch.int64)
        _do_bcast(x_bp, y_bp, src=0, tag=f"{arch}_batched_path_1192B_src0")

        # Case 5: adaptive_verification capacities (7,) int32 = 28 B (12B tail, src=0)
        x_cap = _rand_gpu(0, 1000, (7,), torch.int32)
        y_cap = _fill_gpu((7,), -1, torch.int32)
        _do_bcast(x_cap, y_cap, src=0, tag=f"{arch}_capacities_28B_src0")

        # Case 6: odd byte tail (17 B uint8, 16B-aligned + 1B tail, src=1)
        x_odd = _rand_gpu(0, 256, (17,), torch.uint8)
        y_odd = _fill_gpu((17,), 0, torch.uint8)
        _do_bcast(x_odd, y_odd, src=1, tag=f"{arch}_odd_tail_17B_src1")

        # Case 7: 4B-aligned non-16B-aligned slice (align_mode=1, 132 B, src=0)
        base_s = _rand_gpu(-100000, 100000, (40,), torch.int32)
        base_d = _fill_gpu((40,), 0, torch.int32)
        x_a4 = base_s[1:34]
        y_a4 = base_d[1:34]
        assert (x_a4.data_ptr() % 16) == 4 and (y_a4.data_ptr() % 16) == 4
        _do_bcast(x_a4, y_a4, src=0, tag=f"{arch}_align4_132B_src0")

        # Case 8: 1B-aligned unaligned slice (align_mode=0, 37 B, src=1)
        u_s = _rand_gpu(0, 256, (64,), torch.uint8)
        u_d = _fill_gpu((64,), 0, torch.uint8)
        x_a1 = u_s[1:38]
        y_a1 = u_d[1:38]
        assert (x_a1.data_ptr() % 4) == 1 and (y_a1.data_ptr() % 4) == 1
        _do_bcast(x_a1, y_a1, src=1, tag=f"{arch}_align1_37B_src1")

        # Case 9: asymmetric alignment (sender align4 ptr%16==8 -> receiver align16 ptr%16==0!)
        m_s = _rand_gpu(0, 1 << 50, (32,), torch.int64)[1:20]
        m_d = _fill_gpu((19,), 0, torch.int64)
        assert (m_s.data_ptr() % 16) == 8 and (m_d.data_ptr() % 16) == 0
        _do_bcast(m_s, m_d, src=0, tag=f"{arch}_asym_align_152B_src0")

        # Case 10: max payload (16,384 B, both src=0 and src=1)
        x_max0 = _rand_gpu(-(1 << 60), 1 << 60, (BCAST_P2P_MAX_BYTES // 8,), torch.int64)
        y_max0 = _fill_gpu((BCAST_P2P_MAX_BYTES // 8,), 0, torch.int64)
        _do_bcast(x_max0, y_max0, src=0, tag=f"{arch}_max_16384B_src0")
        x_max1 = _rand_gpu(-(1 << 60), 1 << 60, (BCAST_P2P_MAX_BYTES // 8,), torch.int64)
        y_max1 = _fill_gpu((BCAST_P2P_MAX_BYTES // 8,), 0, torch.int64)
        _do_bcast(x_max1, y_max1, src=1, tag=f"{arch}_max_16384B_src1")

        # Case 11: Multi-wrap ring stress (36 calls on src=0 + 20 on src=1,
        # wrapping 16-slot ring > 2x & exercising credit check seq > 16!)
        # Also tests pipelined burst: enqueue 16 sends BEFORE 16 recvs (fills
        # the entire 16-deep ring without deadlock!), then drain all 16!
        burst_srcs = [
            _rand_gpu(-(1 << 50), 1 << 50, (33 if i % 2 == 0 else 64,), torch.int64)
            for i in range(16)
        ]
        burst_dsts = [_fill_gpu(t.shape, -12345, torch.int64) for t in burst_srcs]
        for t in burst_srcs:
            rdna_tp2_p2p_bcast_send(t, ring0, ring1, seq0, channel=0, arch=arch)
        for d in burst_dsts:
            rdna_tp2_p2p_bcast_recv(d, ring1, ring0, seq1, channel=0, arch=arch)
        torch.cuda.synchronize()
        burst_diffs = 0
        for i, (s, d) in enumerate(zip(burst_srcs, burst_dsts)):
            burst_diffs += int(
                (
                    s.cpu().view(torch.uint8) != d.cpu().view(torch.uint8)
                ).sum().item()
            )
        if burst_diffs == 0:
            print(f"VALUE {arch}_pipelined_16deep_burst PASS diff_bytes=0", flush=True)
        else:
            print(
                f"VALUE {arch}_pipelined_16deep_burst FAIL diff_bytes={burst_diffs}",
                flush=True,
            )
        assert burst_diffs == 0

        # Second 16-deep burst immediately after (wraps ring again, requires credit acks!)
        for rep in range(20):
            n_el = 33 if (rep % 2 == 0) else 64
            xs = _rand_gpu(-(1 << 50), 1 << 50, (n_el,), torch.int64)
            xd = _fill_gpu((n_el,), 0, torch.int64)
            chan = 0 if (rep < 12) else 1
            if chan == 0:
                rdna_tp2_p2p_bcast_send(xs, ring0, ring1, seq0, channel=0, arch=arch)
                rdna_tp2_p2p_bcast_recv(xd, ring1, ring0, seq1, channel=0, arch=arch)
            else:
                rdna_tp2_p2p_bcast_send(xs, ring1, ring0, seq1, channel=1, arch=arch)
                rdna_tp2_p2p_bcast_recv(xd, ring0, ring1, seq0, channel=1, arch=arch)
            torch.cuda.synchronize()
            d_b = int(
                (xs.cpu().view(torch.uint8) != xd.cpu().view(torch.uint8)).sum().item()
            )
            assert d_b == 0, f"wrap_stress rep={rep} chan={chan} diff_bytes={d_b}"
        print(f"VALUE {arch}_multi_wrap_stress_36ops PASS diff_bytes=0", flush=True)

        # Verify exact sequence & ack progression on both ranks
        s0_cpu = seq0.cpu().tolist()
        s1_cpu = seq1.cpu().tolist()
        ack0 = int(ring0[BCAST_P2P_ACK_OFF : BCAST_P2P_ACK_OFF + 4].view(torch.int32).cpu().item())
        ack1 = int(ring1[BCAST_P2P_ACK_OFF : BCAST_P2P_ACK_OFF + 4].view(torch.int32).cpu().item())
        assert s0_cpu == s1_cpu, f"seq mismatch: seq0={s0_cpu} seq1={s1_cpu}"
        assert ack0 == s0_cpu[0], f"ack0={ack0} != seq[0]={s0_cpu[0]}"
        assert ack1 == s0_cpu[1], f"ack1={ack1} != seq[1]={s0_cpu[1]}"
        print(
            f"VALUE {arch}_seq_ack_exact PASS seq={s0_cpu} ack0={ack0} ack1={ack1}",
            flush=True,
        )

        # Assert ZERO late JIT!
        assert len(jit_calls) == 0, f"Late JIT detected: {jit_calls}"
        print(f"VALUE {arch}_zero_late_jit PASS jit_calls=0", flush=True)

        # Dump compiled .hsaco into RG_DUMP if invoked under rj_run.sh / rj_worker.py
        rg_dump = os.environ.get("RG_DUMP", "")
        if rg_dump:
            from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
                _build_bcast_recv,
                _build_bcast_send,
            )

            is_g12 = arch.startswith("gfx12")
            _extract_runner_hsacos(
                [
                    ("send", _build_bcast_send(is_g12, False, "")),
                    ("recv", _build_bcast_recv(is_g12, False, "")),
                ],
                rg_dump,
            )
    finally:
        flyc.compile = orig_compile


def run_cpu_mutant_race(arch: str, which: str) -> None:
    """Positive control: `_strip_barrier=True` MUST trigger rocJITsu RACE!"""
    _ensure_vllm_importable()
    from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
        BCAST_P2P_RING_BYTES,
        rdna_tp2_p2p_bcast_recv,
        rdna_tp2_p2p_bcast_send,
    )

    device = torch.device("cuda")
    ring = torch.zeros(BCAST_P2P_RING_BYTES, dtype=torch.uint8, device=device)
    seq_tx = torch.zeros(2, dtype=torch.int32, device=device)
    seq_rx = torch.zeros(2, dtype=torch.int32, device=device)
    x = torch.arange(64, dtype=torch.int64, device="cpu").to(device)
    y = torch.zeros(64, dtype=torch.int64, device="cpu").to(device)
    if which == "send":
        rdna_tp2_p2p_bcast_send(
            x, ring, ring, seq_tx, channel=0, arch=arch, _strip_barrier=True
        )
    else:
        rdna_tp2_p2p_bcast_send(x, ring, ring, seq_tx, channel=0, arch=arch)
        rdna_tp2_p2p_bcast_recv(
            y, ring, ring, seq_rx, channel=0, arch=arch, _strip_barrier=True
        )
    torch.cuda.synchronize()
    rg_dump = os.environ.get("RG_DUMP", "")
    if rg_dump:
        from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
            _build_bcast_recv,
            _build_bcast_send,
        )

        is_g12 = arch.startswith("gfx12")
        runners = (
            [("send_mut", _build_bcast_send(is_g12, True, ""))]
            if which == "send"
            else [("recv_mut", _build_bcast_recv(is_g12, True, ""))]
        )
        _extract_runner_hsacos(runners, rg_dump)
    print(f"MUTANT_RACE {arch}_{which} DONE", flush=True)


def run_cpu_mutant_corrupt(arch: str) -> None:
    """Positive value-check control: `_mutant=corrupt_data` MUST fail diff_bytes."""
    _ensure_vllm_importable()
    from vllm.distributed.device_communicators.rdna_tp2_p2p_bcast_flydsl import (
        BCAST_P2P_RING_BYTES,
        rdna_tp2_p2p_bcast_recv,
        rdna_tp2_p2p_bcast_send,
    )

    device = torch.device("cuda")
    ring = torch.zeros(BCAST_P2P_RING_BYTES, dtype=torch.uint8, device=device)
    seq_tx = torch.zeros(2, dtype=torch.int32, device=device)
    seq_rx = torch.zeros(2, dtype=torch.int32, device=device)
    x = torch.arange(64, dtype=torch.int64, device="cpu").to(device)
    y = torch.zeros(64, dtype=torch.int64, device="cpu").to(device)
    rdna_tp2_p2p_bcast_send(x, ring, ring, seq_tx, channel=0, arch=arch)
    rdna_tp2_p2p_bcast_recv(
        y, ring, ring, seq_rx, channel=0, arch=arch, _mutant="corrupt_data"
    )
    torch.cuda.synchronize()
    diff = int((x.cpu().view(torch.uint8) != y.cpu().view(torch.uint8)).sum().item())
    assert diff > 0, "Positive corrupt_data mutant unexpectedly matched!"
    print(f"VALUE {arch}_mutant_corrupt_caught PASS diff_bytes={diff}", flush=True)


# ---------------------------------------------------------------------------
# Mode 4: 2-GPU Bare-Metal Silicon Correctness + 10,000-Op Stress + A/B Bench
# ---------------------------------------------------------------------------


def run_silicon_bench(
    stress_iters: int, bench_rounds: int, bench_repeats: int, json_out: str | None
) -> None:
    import flydsl.compiler as flyc
    import torch.distributed as dist

    from vllm.distributed.device_communicators.rdna_ar import (
        _BCAST_P2P_MAX_BYTES,
        RdnaAllReduce,
    )

    os.environ["VLLM_ROCM_RDNA_ALLREDUCE"] = "p2p"
    os.environ["VLLM_ROCM_RDNA_TP2_P2P_BROADCAST"] = "1"

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 2, f"Expected world_size=2, got {world_size}"
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    cpu_group = dist.new_group(backend="gloo")
    comm = RdnaAllReduce(cpu_group, mode="p2p")
    assert comm.bcast_p2p_enabled, (
        f"Rank {rank}: bcast_p2p_enabled=False (arch={comm.arch}, mode={comm.mode})"
    )

    # Trap flyc.compile after init to guarantee 0 late JIT during all tests & graphs!
    late_jits: list[str] = []
    orig_compile = flyc.compile

    def _forbid_late_jit(*args, **kwargs):
        late_jits.append(repr(args[0]) if args else "unknown")
        return orig_compile(*args, **kwargs)

    flyc.compile = _forbid_late_jit
    results: dict = {
        "arch": comm.arch,
        "rank": rank,
        "exactness": {},
        "stress": {},
        "bench": {},
    }

    try:
        # ------------------------------------------------------------------
        # 1. Exactness Matrix (src=0 & src=1, all tree/path/align/size cases)
        # ------------------------------------------------------------------
        cases = [
            ("sync_tree_512B", (4, 16), torch.int64, 0),
            ("sync_path_264B", (33,), torch.int64, 0),
            ("batched_tree_416B", (4, 13), torch.int64, 0),
            ("batched_path_1192B", (149,), torch.int64, 0),
            ("capacities_28B", (7,), torch.int32, 0),
            ("odd_17B", (17,), torch.uint8, 0),
            ("max_16384B", (_BCAST_P2P_MAX_BYTES // 8,), torch.int64, 0),
            ("align4_132B", (40,), torch.int32, 1),  # sliced [1:34]
            ("align1_37B", (64,), torch.uint8, 2),   # sliced [1:38]
        ]

        exact_fail = 0
        for src in (0, 1):
            for name, shape, dtype, slice_kind in cases:
                g = torch.Generator(device="cpu").manual_seed(1000 + src * 100 + len(name))
                if dtype == torch.uint8:
                    ref_full = torch.randint(0, 256, shape, generator=g, dtype=dtype)
                elif dtype == torch.int32:
                    ref_full = torch.randint(-100000, 100000, shape, generator=g, dtype=dtype)
                else:
                    ref_full = torch.randint(-(1 << 55), 1 << 55, shape, generator=g, dtype=dtype)

                if slice_kind == 1:
                    ref = ref_full[1:34].clone()
                elif slice_kind == 2:
                    ref = ref_full[1:38].clone()
                else:
                    ref = ref_full

                buf_full = (
                    ref_full.to(device)
                    if rank == src
                    else torch.zeros_like(ref_full, device=device)
                )
                buf = (
                    buf_full[1:34]
                    if slice_kind == 1
                    else (buf_full[1:38] if slice_kind == 2 else buf_full)
                )
                ok = comm.broadcast(buf, src=src)
                assert ok is True, f"Rank {rank}: P2P broadcast unexpectedly fell back on {name}"
                torch.cuda.synchronize()
                tag = f"silicon_{name}_src{src}"
                diff = _assert_bytes_equal(buf, ref, tag)
                results["exactness"][tag] = diff
                if diff != 0:
                    exact_fail += 1

        assert exact_fail == 0, f"Rank {rank}: {exact_fail} exactness failures!"
        dist.barrier(group=cpu_group)

        # ------------------------------------------------------------------
        # 2. 10,000-Op FULL HIP-Graph Stress Test (5,000 replays x 2 bcasts)
        # ------------------------------------------------------------------
        g_tree = torch.zeros((4, 16), dtype=torch.int64, device=device)
        g_path = torch.zeros((33,), dtype=torch.int64, device=device)

        # Warmup eager before capture
        comm.broadcast(g_tree, src=0)
        comm.broadcast(g_path, src=0)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        graph_p2p = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_p2p):
            comm.broadcast(g_tree, src=0)
            comm.broadcast(g_path, src=0)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        stress_diffs = 0
        t0 = time.perf_counter()
        check_points = {0, 1, 15, 16, 17, 31, 32, 100, 1000, stress_iters - 1}
        for it in range(stress_iters):
            val_t = (it + 1) * 17
            val_p = (it + 1) * 31
            if rank == 0:
                g_tree.fill_(val_t)
                g_path.fill_(val_p)
            graph_p2p.replay()
            if it in check_points:
                torch.cuda.synchronize()
                if rank == 1:
                    if not bool((g_tree == val_t).all().item()):
                        stress_diffs += 1
                    if not bool((g_path == val_p).all().item()):
                        stress_diffs += 1
        torch.cuda.synchronize()
        stress_s = time.perf_counter() - t0
        dist.barrier(group=cpu_group)
        assert stress_diffs == 0, f"Rank {rank}: HIP-graph stress diffs={stress_diffs}"
        results["stress"] = {
            "replays": stress_iters,
            "total_bcasts": stress_iters * 2,
            "elapsed_s": round(stress_s, 4),
            "diffs": stress_diffs,
        }
        if rank == 0:
            print(
                f"SILICON_STRESS PASS replays={stress_iters} ({stress_iters * 2} bcasts) "
                f"elapsed={stress_s:.3f}s diffs=0",
                flush=True,
            )

        # ------------------------------------------------------------------
        # 3. Head-to-Head HIP-Graph Latency Bench: RCCL vs P2P Broadcast
        #    (A) 2-bcast-per-round pure (512B + 264B)
        #    (B) Interleaved with M=16 H=6656 BF16 P2P AR (mimics decode step
        #        where Rank 0 enters AR right after broadcast!)
        # ------------------------------------------------------------------
        ar_buf = torch.randn((16, 6656), dtype=torch.bfloat16, device=device)

        # Warmup RCCL broadcast before capture
        dist.broadcast(g_tree, src=0)
        dist.broadcast(g_path, src=0)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        def _capture_and_time(label: str, use_p2p: bool, with_ar: bool) -> dict:
            g = torch.cuda.CUDAGraph()
            # Ensure eager warmup
            for _ in range(2):
                if use_p2p:
                    comm.broadcast(g_tree, src=0)
                    comm.broadcast(g_path, src=0)
                else:
                    dist.broadcast(g_tree, src=0)
                    dist.broadcast(g_path, src=0)
                if with_ar:
                    comm.reduce(ar_buf)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            with torch.cuda.graph(g):
                for _ in range(bench_rounds):
                    if use_p2p:
                        comm.broadcast(g_tree, src=0)
                        comm.broadcast(g_path, src=0)
                    else:
                        dist.broadcast(g_tree, src=0)
                        dist.broadcast(g_path, src=0)
                    if with_ar:
                        comm.reduce(ar_buf)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            # Warmup replays
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            us_per_round_list = []
            for _ in range(bench_repeats):
                dist.barrier(group=cpu_group)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                g.replay()
                ev1.record()
                torch.cuda.synchronize()
                ms = ev0.elapsed_time(ev1)
                us_per_round_list.append((ms * 1000.0) / bench_rounds)

            us_per_round_list.sort()
            med = us_per_round_list[len(us_per_round_list) // 2]
            return {"median_us": round(med, 3), "samples_us": [round(x, 3) for x in us_per_round_list]}

        for mode_label, with_ar in [("pure_2bcast", False), ("2bcast_plus_ar", True)]:
            rccl_m = _capture_and_time(f"{mode_label}_rccl", False, with_ar)
            p2p_m = _capture_and_time(f"{mode_label}_p2p", True, with_ar)
            gathered_rccl = [None, None]
            gathered_p2p = [None, None]
            dist.all_gather_object(gathered_rccl, rccl_m, group=cpu_group)
            dist.all_gather_object(gathered_p2p, p2p_m, group=cpu_group)
            results["bench"][mode_label] = {
                "rccl_r0_us": gathered_rccl[0]["median_us"],
                "rccl_r1_us": gathered_rccl[1]["median_us"],
                "p2p_r0_us": gathered_p2p[0]["median_us"],
                "p2p_r1_us": gathered_p2p[1]["median_us"],
            }
            if rank == 0:
                rccl_max = max(gathered_rccl[0]["median_us"], gathered_rccl[1]["median_us"])
                p2p_max = max(gathered_p2p[0]["median_us"], gathered_p2p[1]["median_us"])
                saved_us = rccl_max - p2p_max
                spd = rccl_max / max(p2p_max, 1e-6)
                print(
                    f"SILICON_BENCH {mode_label}: "
                    f"RCCL(r0={gathered_rccl[0]['median_us']:.2f}us, r1={gathered_rccl[1]['median_us']:.2f}us) -> "
                    f"P2P(r0={gathered_p2p[0]['median_us']:.2f}us, r1={gathered_p2p[1]['median_us']:.2f}us) | "
                    f"saved={saved_us:.2f}us/rd ({saved_us / 1000.0:.3f}ms/rd, {spd:.2f}x)",
                    flush=True,
                )

        assert len(late_jits) == 0, f"Rank {rank}: Late JIT detected: {late_jits}"
        results["late_jits"] = 0
        results["call_counts"] = dict(comm.call_counts)
        results["fallback_counts"] = dict(comm.fallback_counts)
        if rank == 0:
            print(
                f"SILICON_ALL_PASS arch={comm.arch} late_jits=0 "
                f"calls={comm.call_counts} fallbacks={comm.fallback_counts}",
                flush=True,
            )
            if json_out:
                Path(json_out).write_text(json.dumps(results, indent=2) + "\n")
    finally:
        flyc.compile = orig_compile
        comm.close()
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "unit",
            "isa-audit",
            "cpu-verify",
            "cpu-mutant-race",
            "cpu-mutant-corrupt",
            "silicon-bench",
        ],
        required=True,
    )
    parser.add_argument("--arch", default="gfx1201", choices=["gfx1201", "gfx1100"])
    parser.add_argument("--which", default="send", choices=["send", "recv"])
    parser.add_argument("--waitcheck-bin", default=None)
    parser.add_argument("--stress-iters", type=int, default=5000)
    parser.add_argument("--bench-rounds", type=int, default=200)
    parser.add_argument("--bench-repeats", type=int, default=7)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if args.mode == "unit":
        run_unit_tests()
    elif args.mode == "isa-audit":
        run_isa_audit(args.arch, args.waitcheck_bin)
    elif args.mode == "cpu-verify":
        run_cpu_verify(args.arch)
    elif args.mode == "cpu-mutant-race":
        run_cpu_mutant_race(args.arch, args.which)
    elif args.mode == "cpu-mutant-corrupt":
        run_cpu_mutant_corrupt(args.arch)
    elif args.mode == "silicon-bench":
        run_silicon_bench(
            args.stress_iters, args.bench_rounds, args.bench_repeats, args.json_out
        )


if __name__ == "__main__":
    main()
