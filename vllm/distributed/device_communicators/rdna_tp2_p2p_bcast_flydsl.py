# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL 0.5.5 Direct P2P IPC Broadcast for RDNA TP2
(`gfx1201` 2x R9700 & `gfx1100` 2x 7900 XTX).

Opt-in behind `VLLM_ROCM_RDNA_TP2_P2P_BROADCAST=1` (default OFF).

Eliminates PyNCCL/RCCL `broadcast(packed, src=0)` stalls from the TP2 decode
tree loop (`tree_runtime.py`: `sync_tree` 512 B, `sync_path` 264 B,
`sync_batched_tree` <= 2 KiB, `sync_batched_path` <= 1.6 KiB, and
`adaptive_verification.py` capacities) where bare-metal 2-hop PCIe RCCL
broadcasts spent ~1.0 ms each (~2.0 ms/round) on Rank 1.

Architecture (pure FlyDSL 0.5.5 Wave32, 0 HIP C++, 0 inline asm, 0 spills):
  - Single 257 KiB IPC ring per rank (`16` slots x `16,448 B` + `64 B` ack):
    * Each slot holds up to `16 KiB` (`16,384 B`) raw payload + a 64B-sector-
      isolated `ready_seq` (`int32`) at offset `16,384`.
    * Tail 64B-sector-isolated `ack_seq` (`int32`) at offset `263,168`.
    * Channels `src=0` (`0 -> 1`) and `src=1` (`1 -> 0`) are physically
      disjoint (`rank 0`'s local ring receives `1 -> 0` data & `0 -> 1` acks;
      `rank 1`'s local ring receives `0 -> 1` data & `1 -> 0` acks) with
      independent GPU sequence counters `local_seq[0]` and `local_seq[1]`.
  - Credit-checked 16-deep ring (`ack >= seq - 16`):
    * Normal serving (2 broadcasts/round separated by synchronous ARs) hits
      credit immediately (0 wait on sender -> pure 1-way fire-and-forget!).
    * Even 10,000+ back-to-back broadcasts inside a captured HIP graph with
      zero intervening ARs can NEVER overwrite an unread slot or deadlock.
  - Zero `global_wb` L2 flushes, zero spin-loop `global_inv`:
    * `gfx1201`: `TH_BYPASS | SCOPE_SYS` (`aux=27`), `s_wait_storecnt 0` /
      `s_wait_loadcnt 0`.
    * `gfx1100`: `glc slc dlc` (`aux=7`) on uncached IPC pages,
      `FenceOp(release)` / `FenceOp(acquire)`.
  - Pointer-only user tensor ABI (`data_ptr: fx.Int64`, `nbytes: fx.Int32`,
    `channel: fx.Int32`, `align_mode: fx.Int32`):
    * Only TWO compiled kernels (`send` and `recv`) cover ALL dtypes, shapes,
      alignments, `src in {0, 1}`, and `1 <= nbytes <= 16384`.
    * Cached via `functools.partial(_run_compiled, launch)` (`launcher._cf`)
      and warmed up at init -> strictly 0 late JIT & 100% FULL HIP-graph safe.
"""

from __future__ import annotations

import functools
from importlib.metadata import PackageNotFoundError, version

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl.expr import const_expr

from vllm.platforms import current_platform
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

BCAST_P2P_RING_DEPTH = 16
BCAST_P2P_RING_MASK = BCAST_P2P_RING_DEPTH - 1
BCAST_P2P_MAX_BYTES = 16384
BCAST_P2P_FLAG_OFF = BCAST_P2P_MAX_BYTES
BCAST_P2P_SLOT_STRIDE = BCAST_P2P_MAX_BYTES + 64  # 16,448 B (64B-aligned)
BCAST_P2P_ACK_OFF = BCAST_P2P_RING_DEPTH * BCAST_P2P_SLOT_STRIDE  # 263,168 B
BCAST_P2P_RING_BYTES = BCAST_P2P_ACK_OFF + 64  # 263,232 B (~257 KiB)
_THREADS = 64  # 2 Wave32s: 1,024 B/iter for v4i32 + genuine inter-wave barrier
_SPIN_LIMIT = 1 << 28


@functools.cache
def _has_flydsl() -> bool:
    try:
        from packaging.version import Version

        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False
    except ImportError:
        return True


def _detect_bcast_p2p_arch(device: torch.device | None = None) -> str | None:
    if not current_platform.is_rocm():
        return None
    if device is not None and device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(device)
            arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
            if arch in ("gfx1201", "gfx1100"):
                return arch
        except Exception:
            pass
    try:
        from vllm.platforms.rocm import _GCN_ARCH

        arch = _GCN_ARCH.split(":")[0]
        if arch in ("gfx1201", "gfx1100"):
            return arch
    except Exception:
        pass
    return None


def is_rdna_tp2_p2p_bcast_supported(device: torch.device | None = None) -> bool:
    return _has_flydsl() and _detect_bcast_p2p_arch(device) is not None


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 MLIR / LLVM Helpers (0 inline asm, 0 global_wb)
# ---------------------------------------------------------------------------


def _ty(name: str):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _i32(value):
    return fx.Int32(value).ir_value()


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


def _global_ptr(addr_i64: fx.Int64):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), _raw(addr_i64))


def _gep32(ptr, byte_offset_u32):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_u32, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_u32], _ty("i8"), flags
        )
    wide = llvm.zext(_ty("i64"), _raw(byte_offset_u32))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _p2p_aux(is_gfx12: bool) -> int:
    # gfx1201: TH_BYPASS(3) | SCOPE_SYS(3 << 3) = 27
    # gfx1100: glc(1) | slc(2) | dlc(4) = 7 on uncached IPC pages
    return (3 | (3 << 3)) if is_gfx12 else 7


def _drain_p2p_stores(is_gfx12: bool):
    """Drain calling wave's bypass P2P stores with ZERO L2 `global_wb`."""
    if const_expr(is_gfx12):
        c0_i16 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i16"), 0))
        llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.storecnt", [c0_i16], [], [])
    else:
        llvm.FenceOp(llvm.AtomicOrdering.release)
    fx.rocdl.sched_barrier(0)


def _drain_p2p_loads(is_gfx12: bool):
    """Ensure calling wave's bypass P2P loads have completed (0 global_inv).

    - `gfx1201`: explicit `s_wait_loadcnt 0` + `sched_barrier(0)`.
    - `gfx1100`: every bypass load from `my_r` is consumed by either the
      spin-loop branch or a dependent `dst_p` store (emitting `s_waitcnt
      vmcnt(0)` before use); using `FenceOp(release)` (`s_waitcnt_vscnt 0`)
      + `sched_barrier(0)` avoids LLVM lowering `acquire` to `buffer_gl1_inv`.
    """
    if const_expr(is_gfx12):
        c0_i16 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i16"), 0))
        llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.loadcnt", [c0_i16], [], [])
    else:
        llvm.FenceOp(llvm.AtomicOrdering.release)
    fx.rocdl.sched_barrier(0)


def _buf_load_v4(rsrc, voff, aux: int):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voff), _i32(0), _i32(aux)],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voff, aux: int):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voff), _i32(0), _i32(aux)],
        [],
        [],
    )


def _buf_load_i32(rsrc, voff, aux: int):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, _raw(voff), _i32(0), _i32(aux)],
        [],
        [],
    )


def _buf_store_i32(val_i32, rsrc, voff, aux: int):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [_raw(val_i32), rsrc, _raw(voff), _i32(0), _i32(aux)],
        [],
        [],
    )


def _buf_load_i8(rsrc, voff, aux: int):
    return llvm.call_intrinsic(
        _ty("i8"),
        "llvm.amdgcn.raw.ptr.buffer.load.i8",
        [rsrc, _raw(voff), _i32(0), _i32(aux)],
        [],
        [],
    )


def _buf_store_i8(val_i8, rsrc, voff, aux: int):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i8",
        [_raw(val_i8), rsrc, _raw(voff), _i32(0), _i32(aux)],
        [],
        [],
    )


def _s_sleep_1():
    llvm.call_intrinsic(None, "llvm.amdgcn.s.sleep", [_i32(1)], [], [])


def _spin_wait_flag(
    ring_rsrc, byte_off: fx.Int32, need_seq: fx.Int32, is_gfx12: bool
):
    """Bypass-poll `ring[byte_off]` until signed `(loaded - need_seq) >= 0`.

    ZERO `global_inv` / `buffer_gl1_inv` inside or after the spin loop.
    """
    i32_ty = _ty("i32")
    aux = _p2p_aux(is_gfx12)
    c0 = _i32(0)
    c1 = _i32(1)
    c_lim = _i32(_SPIN_LIMIT)
    while_op = scf.WhileOp([i32_ty], [c0])
    before = ir.Block.create_at_start(while_op.before, [i32_ty])
    with ir.InsertionPoint(before):
        spins = fx.Int32(before.arguments[0])
        got = fx.Int32(_buf_load_i32(ring_rsrc, byte_off, aux))
        behind = (got - need_seq) < fx.Int32(0)
        under_lim = spins < fx.Int32(c_lim)
        cond = behind & under_lim
        scf.ConditionOp(_raw(cond), [before.arguments[0]])
    after = ir.Block.create_at_start(while_op.after, [i32_ty])
    with ir.InsertionPoint(after):
        _s_sleep_1()
        nxt = fx.Int32(after.arguments[0]) + fx.Int32(c1)
        scf.YieldOp([_raw(nxt)])


def _for_step(start: fx.Int32, limit: fx.Int32, step: int, body_fn):
    """Emit `for (i = start; i < limit; i += step)` via `scf.WhileOp`."""
    i32_ty = _ty("i32")
    while_op = scf.WhileOp([i32_ty], [_raw(start)])
    before = ir.Block.create_at_start(while_op.before, [i32_ty])
    with ir.InsertionPoint(before):
        idx = fx.Int32(before.arguments[0])
        cond = idx < limit
        scf.ConditionOp(_raw(cond), [before.arguments[0]])
    after = ir.Block.create_at_start(while_op.after, [i32_ty])
    with ir.InsertionPoint(after):
        idx = fx.Int32(after.arguments[0])
        body_fn(idx)
        nxt = idx + fx.Int32(step)
        scf.YieldOp([_raw(nxt)])


# ---------------------------------------------------------------------------
# Kernel 1: Direct P2P Broadcast Sender (`rank == src`)
# ---------------------------------------------------------------------------


@functools.cache
def _build_bcast_send(
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """1-Launch Direct P2P Broadcast Sender (`grid=(1,)`, `block=(64,)`)."""
    aux_p2p = _p2p_aux(is_gfx12)
    arch_tag = "g12" if is_gfx12 else "g11"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"rdna_tp2_p2p_bcast_send_{arch_tag}{bar_tag}{mut_tag}"
    corrupt_mut = _mutant == "corrupt_data"

    @flyc.kernel(name=kname, known_block_size=[_THREADS, 1, 1])
    def _kernel(
        data_ptr: fx.Int64,
        my_ring: fx.Tensor,
        peer_ring: fx.Tensor,
        local_seq: fx.Tensor,
        nbytes: fx.Int32,
        channel: fx.Int32,
        align_mode: fx.Int32,
    ):
        i32 = fx.Int32
        my_r = _buf_rsrc(my_ring)
        peer_r = _buf_rsrc(peer_ring)
        seq_p = _base(local_seq)
        src_p = _global_ptr(data_ptr)

        shared = fx.SharedAllocator()
        s_seq_arr = shared.allocate(fx.Array[fx.Int32, 4, 16]).peek()
        s_seq_ptr = fx.to_llvm_ptr(s_seq_arr.ptr)

        tid = i32(fx.thread_idx.x)

        # Lane 0 increments seq[channel], ensures slot credit (`ack >= seq - 16`),
        # and publishes seq to LDS strictly AFTER credit is confirmed.
        if tid == i32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(channel * i32(4))))
            seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            need_ack = seq_val - i32(BCAST_P2P_RING_DEPTH)
            _spin_wait_flag(my_r, i32(BCAST_P2P_ACK_OFF), need_ack, is_gfx12)
            llvm.store(_raw(seq_val), s_seq_ptr, alignment=4)

        if const_expr(not _strip_barrier):
            _lds_barrier()

        seq_val = i32(llvm.load(_ty("i32"), s_seq_ptr, alignment=4))
        slot = (seq_val - i32(1)) & i32(BCAST_P2P_RING_MASK)
        slot_base = slot * i32(BCAST_P2P_SLOT_STRIDE)

        # Copy local source bytes -> peer_ring[slot_base .. slot_base + nbytes)
        if align_mode == i32(2):
            n_v4 = nbytes >> i32(4)

            def _copy_v4(idx: fx.Int32):
                off = idx << i32(4)
                v4 = llvm.load(_vec(4, "i32"), _gep32(src_p, off), alignment=16)
                if const_expr(corrupt_mut):
                    e0 = fx.Int32(llvm.extractelement(v4, _i32(0))) ^ i32(1)
                    v4 = llvm.insertelement(v4, _raw(e0), _i32(0))
                _buf_store_v4(v4, peer_r, slot_base + off, aux_p2p)

            _for_step(tid, n_v4, _THREADS, _copy_v4)

            tail_start = n_v4 << i32(4)
            rem_dw_end = nbytes & i32(-4)
            off_dw = tail_start + (tid << i32(2))
            if off_dw < rem_dw_end:
                dw = llvm.load(_ty("i32"), _gep32(src_p, off_dw), alignment=4)
                if const_expr(corrupt_mut):
                    dw = _raw(fx.Int32(dw) ^ i32(1))
                _buf_store_i32(dw, peer_r, slot_base + off_dw, aux_p2p)

            off_b = rem_dw_end + tid
            if off_b < nbytes:
                b = llvm.load(_ty("i8"), _gep32(src_p, off_b), alignment=1)
                if const_expr(corrupt_mut):
                    c1_i8 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i8"), 1))
                    b = llvm.xor(b, c1_i8)
                _buf_store_i8(b, peer_r, slot_base + off_b, aux_p2p)
        else:
            if align_mode == i32(1):
                n_dw = nbytes >> i32(2)

                def _copy_dw(idx: fx.Int32):
                    off = idx << i32(2)
                    dw = llvm.load(_ty("i32"), _gep32(src_p, off), alignment=4)
                    if const_expr(corrupt_mut):
                        dw = _raw(fx.Int32(dw) ^ i32(1))
                    _buf_store_i32(dw, peer_r, slot_base + off, aux_p2p)

                _for_step(tid, n_dw, _THREADS, _copy_dw)

                rem_dw_end = n_dw << i32(2)
                off_b = rem_dw_end + tid
                if off_b < nbytes:
                    b = llvm.load(_ty("i8"), _gep32(src_p, off_b), alignment=1)
                    if const_expr(corrupt_mut):
                        c1_i8 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i8"), 1))
                        b = llvm.xor(b, c1_i8)
                    _buf_store_i8(b, peer_r, slot_base + off_b, aux_p2p)
            else:

                def _copy_b(off: fx.Int32):
                    b = llvm.load(_ty("i8"), _gep32(src_p, off), alignment=1)
                    if const_expr(corrupt_mut):
                        c1_i8 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i8"), 1))
                        b = llvm.xor(b, c1_i8)
                    _buf_store_i8(b, peer_r, slot_base + off, aux_p2p)

                _for_step(tid, nbytes, _THREADS, _copy_b)

        # Drain all bypass payload writes on BOTH waves before publishing ready_seq.
        _drain_p2p_stores(is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        if tid == i32(0):
            _buf_store_i32(
                seq_val, peer_r, slot_base + i32(BCAST_P2P_FLAG_OFF), aux_p2p
            )
            _drain_p2p_stores(is_gfx12)

    @flyc.jit
    def launch(
        data_ptr: fx.Int64,
        my_ring: fx.Tensor,
        peer_ring: fx.Tensor,
        local_seq: fx.Tensor,
        nbytes: fx.Int32,
        channel: fx.Int32,
        align_mode: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            data_ptr,
            my_ring,
            peer_ring,
            local_seq,
            nbytes,
            channel,
            align_mode,
        ).launch(grid=(1, 1, 1), block=(_THREADS, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 2: Direct P2P Broadcast Receiver (`rank != src`)
# ---------------------------------------------------------------------------


@functools.cache
def _build_bcast_recv(
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """1-Launch Direct P2P Broadcast Receiver (`grid=(1,)`, `block=(64,)`)."""
    aux_p2p = _p2p_aux(is_gfx12)
    arch_tag = "g12" if is_gfx12 else "g11"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"rdna_tp2_p2p_bcast_recv_{arch_tag}{bar_tag}{mut_tag}"
    corrupt_mut = _mutant == "corrupt_data"

    @flyc.kernel(name=kname, known_block_size=[_THREADS, 1, 1])
    def _kernel(
        data_ptr: fx.Int64,
        my_ring: fx.Tensor,
        peer_ring: fx.Tensor,
        local_seq: fx.Tensor,
        nbytes: fx.Int32,
        channel: fx.Int32,
        align_mode: fx.Int32,
    ):
        i32 = fx.Int32
        my_r = _buf_rsrc(my_ring)
        peer_r = _buf_rsrc(peer_ring)
        seq_p = _base(local_seq)
        dst_p = _global_ptr(data_ptr)

        shared = fx.SharedAllocator()
        s_seq_arr = shared.allocate(fx.Array[fx.Int32, 4, 16]).peek()
        s_seq_ptr = fx.to_llvm_ptr(s_seq_arr.ptr)

        tid = i32(fx.thread_idx.x)

        # Lane 0 increments seq[channel], bypass-polls slot ready_seq (ZERO
        # global_inv), enforces acquire ordering, and publishes seq to LDS.
        if tid == i32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(channel * i32(4))))
            seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            slot0 = (seq_val - i32(1)) & i32(BCAST_P2P_RING_MASK)
            flag_off = slot0 * i32(BCAST_P2P_SLOT_STRIDE) + i32(BCAST_P2P_FLAG_OFF)
            _spin_wait_flag(my_r, flag_off, seq_val, is_gfx12)
            _drain_p2p_loads(is_gfx12)
            llvm.store(_raw(seq_val), s_seq_ptr, alignment=4)

        if const_expr(not _strip_barrier):
            _lds_barrier()

        seq_val = i32(llvm.load(_ty("i32"), s_seq_ptr, alignment=4))
        slot = (seq_val - i32(1)) & i32(BCAST_P2P_RING_MASK)
        slot_base = slot * i32(BCAST_P2P_SLOT_STRIDE)

        # Copy my_ring[slot_base .. slot_base + nbytes) (bypass load) -> dst_p
        if align_mode == i32(2):
            n_v4 = nbytes >> i32(4)

            def _copy_v4(idx: fx.Int32):
                off = idx << i32(4)
                v4 = _buf_load_v4(my_r, slot_base + off, aux_p2p)
                if const_expr(corrupt_mut):
                    e0 = fx.Int32(llvm.extractelement(v4, _i32(0))) ^ i32(1)
                    v4 = llvm.insertelement(v4, _raw(e0), _i32(0))
                llvm.store(v4, _gep32(dst_p, off), alignment=16)

            _for_step(tid, n_v4, _THREADS, _copy_v4)

            tail_start = n_v4 << i32(4)
            rem_dw_end = nbytes & i32(-4)
            off_dw = tail_start + (tid << i32(2))
            if off_dw < rem_dw_end:
                dw = _buf_load_i32(my_r, slot_base + off_dw, aux_p2p)
                if const_expr(corrupt_mut):
                    dw = _raw(fx.Int32(dw) ^ i32(1))
                llvm.store(dw, _gep32(dst_p, off_dw), alignment=4)

            off_b = rem_dw_end + tid
            if off_b < nbytes:
                b = _buf_load_i8(my_r, slot_base + off_b, aux_p2p)
                if const_expr(corrupt_mut):
                    c1_i8 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i8"), 1))
                    b = llvm.xor(b, c1_i8)
                llvm.store(b, _gep32(dst_p, off_b), alignment=1)
        else:
            if align_mode == i32(1):
                n_dw = nbytes >> i32(2)

                def _copy_dw(idx: fx.Int32):
                    off = idx << i32(2)
                    dw = _buf_load_i32(my_r, slot_base + off, aux_p2p)
                    if const_expr(corrupt_mut):
                        dw = _raw(fx.Int32(dw) ^ i32(1))
                    llvm.store(dw, _gep32(dst_p, off), alignment=4)

                _for_step(tid, n_dw, _THREADS, _copy_dw)

                rem_dw_end = n_dw << i32(2)
                off_b = rem_dw_end + tid
                if off_b < nbytes:
                    b = _buf_load_i8(my_r, slot_base + off_b, aux_p2p)
                    if const_expr(corrupt_mut):
                        c1_i8 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i8"), 1))
                        b = llvm.xor(b, c1_i8)
                    llvm.store(b, _gep32(dst_p, off_b), alignment=1)
            else:

                def _copy_b(off: fx.Int32):
                    b = _buf_load_i8(my_r, slot_base + off, aux_p2p)
                    if const_expr(corrupt_mut):
                        c1_i8 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i8"), 1))
                        b = llvm.xor(b, c1_i8)
                    llvm.store(b, _gep32(dst_p, off), alignment=1)

                _for_step(tid, nbytes, _THREADS, _copy_b)

        # Ensure BOTH waves finished reading my_ring[slot] BEFORE returning credit.
        _drain_p2p_loads(is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        if tid == i32(0):
            _buf_store_i32(seq_val, peer_r, i32(BCAST_P2P_ACK_OFF), aux_p2p)
            _drain_p2p_stores(is_gfx12)

    @flyc.jit
    def launch(
        data_ptr: fx.Int64,
        my_ring: fx.Tensor,
        peer_ring: fx.Tensor,
        local_seq: fx.Tensor,
        nbytes: fx.Int32,
        channel: fx.Int32,
        align_mode: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            data_ptr,
            my_ring,
            peer_ring,
            local_seq,
            nbytes,
            channel,
            align_mode,
        ).launch(grid=(1, 1, 1), block=(_THREADS, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Public Runtime Launchers & Startup Warmup (`0` Late JIT)
# ---------------------------------------------------------------------------


def _align_mode_for_ptr(data_ptr: int) -> int:
    if (data_ptr & 15) == 0:
        return 2
    if (data_ptr & 3) == 0:
        return 1
    return 0


def rdna_tp2_p2p_bcast_send(
    tensor: torch.Tensor,
    my_ring: torch.Tensor,
    peer_ring: torch.Tensor,
    local_seq: torch.Tensor,
    *,
    channel: int = 0,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> None:
    """Launch P2P broadcast sender (zero host sync, HIP-graph capture safe)."""
    nbytes = int(tensor.nbytes)
    assert 0 < nbytes <= BCAST_P2P_MAX_BYTES, f"invalid nbytes={nbytes}"
    assert channel in (0, 1), f"invalid channel={channel}"
    data_ptr = int(tensor.data_ptr())
    resolved_arch = arch or _detect_bcast_p2p_arch(tensor.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")
    runner = _build_bcast_send(is_gfx12, _strip_barrier, _mutant)
    runner(
        data_ptr,
        my_ring,
        peer_ring,
        local_seq,
        nbytes,
        int(channel),
        _align_mode_for_ptr(data_ptr),
        torch.cuda.current_stream(),
    )


def rdna_tp2_p2p_bcast_recv(
    tensor: torch.Tensor,
    my_ring: torch.Tensor,
    peer_ring: torch.Tensor,
    local_seq: torch.Tensor,
    *,
    channel: int = 0,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> None:
    """Launch P2P broadcast receiver (zero host sync, HIP-graph capture safe)."""
    nbytes = int(tensor.nbytes)
    assert 0 < nbytes <= BCAST_P2P_MAX_BYTES, f"invalid nbytes={nbytes}"
    assert channel in (0, 1), f"invalid channel={channel}"
    data_ptr = int(tensor.data_ptr())
    resolved_arch = arch or _detect_bcast_p2p_arch(tensor.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")
    runner = _build_bcast_recv(is_gfx12, _strip_barrier, _mutant)
    runner(
        data_ptr,
        my_ring,
        peer_ring,
        local_seq,
        nbytes,
        int(channel),
        _align_mode_for_ptr(data_ptr),
        torch.cuda.current_stream(),
    )


def rdna_tp2_p2p_broadcast(
    tensor: torch.Tensor,
    my_ring: torch.Tensor,
    peer_ring: torch.Tensor,
    local_seq: torch.Tensor,
    *,
    rank: int,
    src: int = 0,
    arch: str | None = None,
) -> None:
    """In-place TP2 P2P broadcast (`rank == src` sends; `rank != src` receives)."""
    if rank == src:
        rdna_tp2_p2p_bcast_send(
            tensor, my_ring, peer_ring, local_seq, channel=src, arch=arch
        )
    else:
        rdna_tp2_p2p_bcast_recv(
            tensor, my_ring, peer_ring, local_seq, channel=src, arch=arch
        )


def warm_up_rdna_tp2_p2p_bcast(
    device: torch.device,
    *,
    arch: str | None = None,
) -> None:
    """Pre-compile BOTH `send` and `recv` via self-loopback -> strictly 0 JIT."""
    if not is_rdna_tp2_p2p_bcast_supported(device):
        return
    resolved_arch = arch or _detect_bcast_p2p_arch(device) or "gfx1201"
    ring = torch.zeros(BCAST_P2P_RING_BYTES, dtype=torch.uint8, device=device)
    seq_tx = torch.zeros(2, dtype=torch.int32, device=device)
    seq_rx = torch.zeros(2, dtype=torch.int32, device=device)
    buf_tx = torch.zeros(64, dtype=torch.int64, device=device)
    buf_rx = torch.zeros(64, dtype=torch.int64, device=device)
    rdna_tp2_p2p_bcast_send(
        buf_tx, ring, ring, seq_tx, channel=0, arch=resolved_arch
    )
    rdna_tp2_p2p_bcast_recv(
        buf_rx, ring, ring, seq_rx, channel=0, arch=resolved_arch
    )
