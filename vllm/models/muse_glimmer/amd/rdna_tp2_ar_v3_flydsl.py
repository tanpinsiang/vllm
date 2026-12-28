# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL 0.5.5 1-Launch TP2 P2P All-Reduce & Fused AR + Sandwich
RMSNorm + Exact Global-Scale INT8 Act-Quant v3 (`gfx1201` 2x R9700 & `gfx1100`
2x 7900 XTX).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3=1` (default OFF, orthogonal to
`VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR`).

Architectural breakthroughs over incumbent `rdna_tp2_ar_v2_flydsl.py`:
  1. **Zero `global_wb` L2 flushes:** Replaces 5x full-chip `global_wb
     scope:SCOPE_SYS` per WG (80 per AR call on `gfx1201`!) with a single
     `s_wait_storecnt 0` (`llvm.amdgcn.s.wait.storecnt` on `gfx1201`,
     `s_waitcnt_vscnt null, 0` on `gfx1100`) because all P2P stores already
     bypass GL0/GL1/GL2 (`th:TH_STORE_BYPASS scope:SCOPE_SYS` / `glc slc dlc`
     on uncached IPC pages).
  2. **Zero spin-loop `global_inv` / `buffer_gl1_inv`:** Eliminates L1/L2 cache
     invalidation on every spin iteration (and avoids thrashing `post_w`,
     `pre_w`, and next-GEMM weights in L2/MALL!).
  3. **Zero `done_seq` credit-wait & release traffic:** Dedicated 4-slot
     per-row P2P ring (`6.50 MiB`, 64B-sector-isolated flags) on an in-order
     HIP stream guarantees slot `seq & 3` cannot be overwritten while the peer
     is still reading `seq`, removing initial credit-wait latency and trailing
     `done_seq` writes.
  4. **Overlapped `residual` preload during PCIe flight:** Immediately after
     publishing `ready_seq`, all waves stream `residual[row, :]` into VGPRs
     in parallel with the 10-15 us peer PCIe transfer, eliminating residual
     HBM reads from Phase 2.
  5. **13-Wave Zero-26KiB-LDS Path (`M = 1..128`) + 8-Wave Bit-Exact Path:**
     - `glimmer_ar_v3_reduce`: standalone 1-launch P2P AR (`M = 1..128`) on
       BOTH `gfx1201` (replacing 13x `mid_p2p_push_kernel` in drafter/final
       layer!) and `gfx1100`.
     - `glimmer_ar_v3_swq_8w`: 8-wave exact (`diff_bytes == 0` vs `ar_v2_swq`)
       with 1 fewer barrier (wave-shuffle `sx`) and overlapped `residual` load,
       default for `1 <= M <= 32`.
     - `glimmer_ar_v3_swq_13w`: MIT Plasm-inspired 13-wave (`416` threads,
       `K = 6656 = 13 * 2 * 256`, 0 tail branches, 384 B LDS vs 27 KiB LDS,
       FP32 `v_post` held in 16 VGPRs, `<= 64` VGPRs = 128 concurrent WGs on
       R9700 / 192 on XTX), unlocking `c16 (M=64)` and `c32 (M=128)` (and
       optionally all `M=1..128` via `VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_13W=1`).
       (Zero-tail 26-group stripe + bypass-only `s_wait_storecnt` discipline
       inspired by MIT-licensed ROCm/plasm `k_ar_sandwich_q8.asm`.)

100% pure native FlyDSL 0.5.5 Wave32 (`0` HIP C++, `0` Triton, `0` inline asm,
`0` `s_load_b256`, `0` spills, `functools.partial(_run_compiled, launch)` ->
`0` late JIT).
"""

from __future__ import annotations

import functools
from importlib.metadata import PackageNotFoundError, version

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm, scf
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.models.muse_glimmer.amd.fuse_mlp import GlimmerInt8Input
from vllm.platforms import current_platform
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
AR_V3_MAX_ROWS = 128
AR_V3_RING_DEPTH = 4
AR_V3_WIDTH = 6656
# 64 B sector-isolated flag stride per row (`[0] = ready_seq`, zero `done_seq`).
AR_V3_FLAG_STRIDE_BYTES = 64
AR_V3_SCRATCH_BYTES = AR_V3_RING_DEPTH * AR_V3_MAX_ROWS * AR_V3_WIDTH * 2
AR_V3_FLAGS_BYTES = AR_V3_MAX_ROWS * AR_V3_FLAG_STRIDE_BYTES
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


def _detect_ar_v3_arch(device: torch.device | None = None) -> str | None:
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


def is_rdna_tp2_ar_v3_supported(device: torch.device | None = None) -> bool:
    return _has_flydsl() and _detect_ar_v3_arch(device) is not None


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 MLIR / LLVM Helpers (0 inline asm, 0 global_wb)
# ---------------------------------------------------------------------------


def _ty(name: str):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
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


def _gep32(ptr, byte_offset_u32):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_u32, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_u32], _ty("i8"), flags
        )
    wide = llvm.zext(_ty("i64"), _raw(byte_offset_u32))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _gep64(ptr, byte_offset_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_i64, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_i64], _ty("i8"), flags
        )
    return llvm.getelementptr(
        ptr.type, ptr, [_raw(byte_offset_i64)], [-(2**31)], _ty("i8"), flags
    )


def _at(vector, index: int):
    return llvm.extractelement(vector, _i32(index))


def _f32_from_bf16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _f32_from_f16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _bf16_trunc(val: fx.Float32):
    return llvm.fptrunc(_ty("bf16"), _raw(val))


def _bf16_round_f32(val: fx.Float32) -> fx.Float32:
    return _f32_from_bf16(_bf16_trunc(val))


def _maxnum(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_maxnum(_raw(a), _raw(b)))


def _minnum(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_minnum(_raw(a), _raw(b)))


def _fabs(a: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_fabs(_raw(a)))


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _drain_p2p_stores(is_gfx12: bool):
    """Drain calling wave's bypass P2P stores with ZERO L2 `global_wb`.

    - `gfx1201`: `s_wait_storecnt 0` (`llvm.amdgcn.s.wait.storecnt(i16 0)`).
    - `gfx1100`: `s_waitcnt_vscnt null, 0` (`llvm.FenceOp(release)`).
    """
    if const_expr(is_gfx12):
        c0_i16 = llvm.mlir_constant(ir.IntegerAttr.get(_ty("i16"), 0))
        llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.storecnt", [c0_i16], [], [])
    else:
        llvm.FenceOp(llvm.AtomicOrdering.release)
    fx.rocdl.sched_barrier(0)


def _p2p_aux(is_gfx12: bool) -> int:
    return (3 | (3 << 3)) if is_gfx12 else 7


def _buf_load_v4(rsrc, voff, soff=0, aux: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voff), _raw(fx.Int32(soff)), _i32(aux)],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voff, soff=0, aux: int = 0):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voff), _raw(fx.Int32(soff)), _i32(aux)],
        [],
        [],
    )


def _push_ready_flag(flag_rsrc, byte_off: fx.Int32, seq_val: fx.Int32, is_gfx12: bool):
    """Bypass-store `ready_seq` with zero `global_wb` (call after `_drain_p2p_stores` + barrier)."""
    aux = _p2p_aux(is_gfx12)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [_raw(seq_val), flag_rsrc, _raw(byte_off), _i32(0), _i32(aux)],
        [],
        [],
    )
    fx.rocdl.sched_barrier(0)


def _s_sleep_1():
    llvm.call_intrinsic(None, "llvm.amdgcn.s.sleep", [_i32(1)], [], [])


def _spin_wait_ready(
    flag_rsrc, byte_off: fx.Int32, need_seq: fx.Int32, is_gfx12: bool
):
    """Bypass-poll `my_flags[row]` until `(loaded - need_seq) >= 0`.

    ZERO `global_inv` / `buffer_gl1_inv` inside the spin loop (and zero after,
    since all peer `my_rx` loads use `TH_LOAD_BYPASS scope:SCOPE_SYS` / uncached
    `glc slc dlc`).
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
        got = fx.Int32(
            llvm.call_intrinsic(
                i32_ty,
                "llvm.amdgcn.raw.ptr.buffer.load.i32",
                [flag_rsrc, _raw(byte_off), _i32(0), _i32(aux)],
                [],
                [],
            )
        )
        behind = (got - need_seq) < fx.Int32(0)
        under_lim = spins < fx.Int32(c_lim)
        cond = behind & under_lim
        scf.ConditionOp(_raw(cond), [before.arguments[0]])
    after = ir.Block.create_at_start(while_op.after, [i32_ty])
    with ir.InsertionPoint(after):
        _s_sleep_1()
        nxt = fx.Int32(after.arguments[0]) + fx.Int32(c1)
        scf.YieldOp([_raw(nxt)])


def _sum_v4_bf16_fixed_order(loc_v4, peer_v4, rank: int):
    loc_bf = llvm.bitcast(_vec(8, "bf16"), loc_v4)
    peer_bf = llvm.bitcast(_vec(8, "bf16"), peer_v4)
    out = llvm.mlir_undef(_vec(8, "bf16"))
    for e in range_constexpr(8):
        a = _f32_from_bf16(_at(loc_bf, e))
        b = _f32_from_bf16(_at(peer_bf, e))
        s = (b + a) if const_expr(rank != 0) else (a + b)
        out = llvm.insertelement(out, _bf16_trunc(s), _i32(e))
    return llvm.bitcast(_vec(4, "i32"), out)


def _save_v4(rmem, offset: int, vec4):
    for j in range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec4, j))


def _load_v4(rmem, offset: int):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        vec = llvm.insertelement(vec, _raw(fx.Int32(rmem[offset + j])), _i32(j))
    return vec


# ---------------------------------------------------------------------------
# Kernel 2A: Standalone 1-Launch Zero-global_wb Zero-done_seq P2P AR (M=1..128)
# ---------------------------------------------------------------------------


@functools.cache
def _build_ar_v3_reduce(
    width: int,
    threads: int,
    max_rows: int,
    rank: int,
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Standalone 1-launch P2P All-Reduce (`M = 1..128`, BOTH `gfx1201` & `gfx1100`).

    - `threads = 416` (`13` waves, `2` exact rounds for `K=6656`, 0 tail branch,
      `<= 32` VGPRs, 128 concurrent WGs on R9700 / 192 on XTX) for `M <= 64`.
    - `threads = 256` (`8` waves, `4` rounds, `<= 40` VGPRs, 256 concurrent WGs
      on R9700 / 384 on XTX) for `65 <= M <= 128`.
    - Zero `done_seq`, zero `global_wb`, zero `global_inv`, 100% bit-exact vs
      `ar_v2_reduce` and `mid_p2p_push_kernel`.
    """
    assert width % GROUP == 0 and threads in (256, 416, 832)
    groups = width // GROUP
    waves = threads // 32
    rounds = (groups + waves - 1) // waves
    slot_stride_bytes = max_rows * width * 2
    row_stride_bytes = width * 2
    aux_p2p = _p2p_aux(is_gfx12)

    arch_tag = "g12" if is_gfx12 else "g11"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_ar_v3_reduce_{arch_tag}_k{width}_t{threads}_r{rank}"
        f"{bar_tag}{mut_tag}"
    )
    drop_peer_mut = _mutant == "drop_peer"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        local_in: fx.Tensor,
        out: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
    ):
        i32 = fx.Int32
        in_r = _buf_rsrc(local_in)
        out_r = _buf_rsrc(out)
        rx_r = _buf_rsrc(my_rx)
        tx_r = _buf_rsrc(peer_tx)
        my_fl_r = _buf_rsrc(my_flags)
        peer_fl_r = _buf_rsrc(peer_flags)
        seq_p = _base(local_seq)

        shared = fx.SharedAllocator()
        s_seq_arr = shared.allocate(fx.Array[fx.Int32, 4, 16]).peek()
        s_seq_ptr = fx.to_llvm_ptr(s_seq_arr.ptr)

        row = i32(fx.block_idx.x)
        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = tid >> i32(5)

        row_in_b = row * i32(row_stride_bytes)
        fl_off = row * i32(AR_V3_FLAG_STRIDE_BYTES)
        lane_b = lane * i32(16)

        # Zero `done_seq` wait! Advance seq immediately while all waves load local_in.
        if tid == i32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * i32(4))))
            seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            llvm.store(_raw(seq_val), s_seq_ptr, alignment=4)

        loc_rm = fx.make_rmem_tensor(rounds * 4, i32)
        for step in range_constexpr(rounds):
            grp = i32(step * waves) + wave
            if const_expr((step + 1) * waves <= groups):
                c_off = row_in_b + grp * i32(GROUP * 2) + lane_b
                _save_v4(loc_rm, step * 4, _buf_load_v4(in_r, c_off, 0, 0))
            else:
                if grp < i32(groups):
                    c_off = row_in_b + grp * i32(GROUP * 2) + lane_b
                    _save_v4(loc_rm, step * 4, _buf_load_v4(in_r, c_off, 0, 0))

        if const_expr(not _strip_barrier):
            _lds_barrier()
        seq_val = i32(llvm.load(_ty("i32"), s_seq_ptr, alignment=4))
        slot = seq_val & i32(AR_V3_RING_DEPTH - 1)
        slot_row_b = slot * i32(slot_stride_bytes) + row_in_b

        # Push local partial with cache-bypass stores + wait storecnt (0 global_wb!).
        for step in range_constexpr(rounds):
            grp = i32(step * waves) + wave
            if const_expr((step + 1) * waves <= groups):
                off_b = slot_row_b + grp * i32(GROUP * 2) + lane_b
                _buf_store_v4(_load_v4(loc_rm, step * 4), tx_r, off_b, 0, aux_p2p)
            else:
                if grp < i32(groups):
                    off_b = slot_row_b + grp * i32(GROUP * 2) + lane_b
                    _buf_store_v4(_load_v4(loc_rm, step * 4), tx_r, off_b, 0, aux_p2p)

        _drain_p2p_stores(is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        if tid == i32(0):
            _push_ready_flag(peer_fl_r, fl_off, seq_val, is_gfx12)
            _spin_wait_ready(my_fl_r, fl_off, seq_val, is_gfx12)

        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Single bypass read of peer partial + exact rank-order BF16 sum + store.
        for step in range_constexpr(rounds):
            grp = i32(step * waves) + wave
            if const_expr((step + 1) * waves <= groups):
                col_b = grp * i32(GROUP * 2) + lane_b
                pv = _buf_load_v4(rx_r, slot_row_b + col_b, 0, aux_p2p)
                lv = _load_v4(loc_rm, step * 4)
                res = (
                    lv
                    if const_expr(drop_peer_mut)
                    else _sum_v4_bf16_fixed_order(lv, pv, rank)
                )
                _buf_store_v4(res, out_r, row_in_b + col_b, 0, 0)
            else:
                if grp < i32(groups):
                    col_b = grp * i32(GROUP * 2) + lane_b
                    pv = _buf_load_v4(rx_r, slot_row_b + col_b, 0, aux_p2p)
                    lv = _load_v4(loc_rm, step * 4)
                    res = (
                        lv
                        if const_expr(drop_peer_mut)
                        else _sum_v4_bf16_fixed_order(lv, pv, rank)
                    )
                    _buf_store_v4(res, out_r, row_in_b + col_b, 0, 0)

    @flyc.jit
    def launch(
        local_in: fx.Tensor,
        out: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(local_in, out, my_rx, peer_tx, my_flags, peer_flags, local_seq).launch(
            grid=(m, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 2B: 8-Wave Bit-Exact (`diff_bytes == 0` vs ar_v2) Overlapped AR+SWQ
# ---------------------------------------------------------------------------


@functools.cache
def _build_ar_v3_swq_8w(
    width: int,
    max_rows: int,
    weight_fp32: bool,
    post_fp32: bool,
    rank: int,
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """8-Wave Bit-Exact (`diff_bytes == 0` vs `ar_v2_swq`) Fused P2P AR+SWQ.

    - ZERO `global_wb` (single `s_wait_storecnt 0` / `s_waitcnt_vscnt 0`).
    - ZERO spin-loop `global_inv` / `buffer_gl1_inv`.
    - ZERO `done_seq` credit-wait or release write.
    - Overlaps `residual[row, :]` HBM load (16 VGPRs) directly with PCIe wait!
    - Wave-shuffle `sx` eliminates the final LDS barrier & 64 LDS writes/reads.
    - Reproduces exact 8-wave left-associative FP32 `ss1`/`ss2`/`peak` order ->
      literal `diff_bytes == 0` across all 4 outputs vs `ar_v2_swq`.
    """
    assert width % GROUP == 0
    groups = width // GROUP
    rounds = (groups + 7) // 8
    slot_stride_bytes = max_rows * width * 2
    row_stride_bytes = width * 2
    aux_p2p = _p2p_aux(is_gfx12)

    VPOST_FLOATS = groups * GROUP
    RED_SS1_F32 = VPOST_FLOATS
    RED_SS2_F32 = RED_SS1_F32 + 16
    RED_PEAK_F32 = RED_SS2_F32 + 16
    RED_SEQ_F32 = RED_PEAK_F32 + 16
    LDS_TOTAL_F32 = RED_SEQ_F32 + 4

    arch_tag = "g12" if is_gfx12 else "g11"
    w_tag = "f32" if weight_fp32 else "bf16"
    p_tag = "f32" if post_fp32 else "bf16"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_ar_v3_swq8w_{arch_tag}_k{width}_r{rank}_{w_tag}_{p_tag}"
        f"{bar_tag}{mut_tag}"
    )
    drop_peer_mut = _mutant == "drop_peer"
    drop_res_mut = _mutant == "drop_residual"

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _kernel(
        local_partial: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        loc_r = _buf_rsrc(local_partial)
        rx_r = _buf_rsrc(my_rx)
        tx_r = _buf_rsrc(peer_tx)
        my_fl_r = _buf_rsrc(my_flags)
        peer_fl_r = _buf_rsrc(peer_flags)
        seq_p = _base(local_seq)
        res_r = _buf_rsrc(residual)
        pw_p = _base(post_w)
        prew_p = _base(pre_w)
        qx_p = _base(qx)
        xs_p = _base(xs)
        sx_p = _base(sx)
        ro_r = _buf_rsrc(residual_out)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Float32, LDS_TOTAL_F32, 16]).peek()
        lds_f32_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        row = i32(fx.block_idx.x)
        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        sub = lane & i32(15)
        half = lane >> i32(4)
        wave = tid >> i32(5)
        col = tid * i32(8)

        row_in_b = row * i32(row_stride_bytes)
        fl_off = row * i32(AR_V3_FLAG_STRIDE_BYTES)
        seq_lds_p = _gep32(lds_f32_ptr, fx.Uint32(RED_SEQ_F32 * 4))

        def reduce_8wave(val: fx.Float32, slot_base_f32: int, is_peak: bool) -> fx.Float32:
            for shift in range_constexpr(4):
                peer = fx.gpu.shuffle_xor(val, 1 << shift, 32)
                if const_expr(is_peak):  # noqa: SIM108
                    val = _maxnum(val, peer)
                else:
                    val = val + peer
            if sub == i32(0):
                idx = i32(slot_base_f32) + wave * i32(2) + half
                llvm.store(
                    _raw(val),
                    _gep32(lds_f32_ptr, fx.Uint32(_raw(idx * i32(4)))),
                    alignment=4,
                )
            if const_expr(not _strip_barrier):
                _lds_barrier()
            res = f32(0.0)
            for w in range_constexpr(8):
                h0 = f32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_f32_ptr, (slot_base_f32 + w * 2 + 0) * 4),
                        alignment=4,
                    )
                )
                h1 = f32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_f32_ptr, (slot_base_f32 + w * 2 + 1) * 4),
                        alignment=4,
                    )
                )
                if const_expr(is_peak):
                    wv = _maxnum(h0, h1)
                    res = wv if const_expr(w == 0) else _maxnum(res, wv)
                else:
                    wv = h0 + h1
                    res = wv if const_expr(w == 0) else (res + wv)
            return res

        def load_w_chunk(ptr, col_i32, is_fp32: bool):
            scalar = "f32" if is_fp32 else "bf16"
            elem_b = 4 if is_fp32 else 2
            return llvm.load(
                _vec(8, scalar),
                _gep32(ptr, fx.Uint32(_raw(col_i32 * i32(elem_b)))),
                alignment=elem_b,
            )

        def w_elem(vec, e: int, is_fp32: bool) -> fx.Float32:
            return f32(_at(vec, e)) if is_fp32 else _f32_from_bf16(_at(vec, e))

        # Phase 1A: Advance seq (ZERO done_seq wait!) & load local_partial.
        if tid == i32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * i32(4))))
            seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            llvm.store(_raw(seq_val), seq_lds_p, alignment=4)

        s_rm = fx.make_rmem_tensor(rounds * 4, i32)
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                c_off = row_in_b + (col + i32(step * 2048)) * i32(2)
                _save_v4(s_rm, step * 4, _buf_load_v4(loc_r, c_off, 0, 0))
            else:
                if i32(step * 8) + wave < i32(groups):
                    c_off = row_in_b + (col + i32(step * 2048)) * i32(2)
                    _save_v4(s_rm, step * 4, _buf_load_v4(loc_r, c_off, 0, 0))

        if const_expr(not _strip_barrier):
            _lds_barrier()
        seq_val = i32(llvm.load(_ty("i32"), seq_lds_p, alignment=4))
        slot = seq_val & i32(AR_V3_RING_DEPTH - 1)
        slot_row_b = slot * i32(slot_stride_bytes) + row_in_b

        # Push local_partial -> peer_tx (bypass), drain storecnt (0 global_wb!).
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                off_b = slot_row_b + (col + i32(step * 2048)) * i32(2)
                _buf_store_v4(_load_v4(s_rm, step * 4), tx_r, off_b, 0, aux_p2p)
            else:
                if i32(step * 8) + wave < i32(groups):
                    off_b = slot_row_b + (col + i32(step * 2048)) * i32(2)
                    _buf_store_v4(_load_v4(s_rm, step * 4), tx_r, off_b, 0, aux_p2p)

        _drain_p2p_stores(is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Publish ready_seq IMMEDIATELY before preloading residual during PCIe RTT!
        if tid == i32(0):
            _push_ready_flag(peer_fl_r, fl_off, seq_val, is_gfx12)

        # OVERLAPPED WITH PCIe FLIGHT TIME: preload `residual[row, :]` (16 VGPRs)!
        res_rm = fx.make_rmem_tensor(rounds * 4, i32)
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                c_off = row_in_b + (col + i32(step * 2048)) * i32(2)
                _save_v4(res_rm, step * 4, _buf_load_v4(res_r, c_off, 0, 0))
            else:
                if i32(step * 8) + wave < i32(groups):
                    c_off = row_in_b + (col + i32(step * 2048)) * i32(2)
                    _save_v4(res_rm, step * 4, _buf_load_v4(res_r, c_off, 0, 0))
        fx.rocdl.sched_barrier(0)

        if tid == i32(0):
            _spin_wait_ready(my_fl_r, fl_off, seq_val, is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Phase 1B: Bypass-read peer partial + exact rank-order BF16 sum + ss1.
        local_acc = fx.make_rmem_tensor(1, f32)
        local_acc[0] = f32(0.0)
        for step in range_constexpr(rounds):

            def _sum_and_ss1(s_idx=step):
                col_b = (col + i32(s_idx * 2048)) * i32(2)
                pv = _buf_load_v4(rx_r, slot_row_b + col_b, 0, aux_p2p)
                lv = _load_v4(s_rm, s_idx * 4)
                sv = (
                    lv
                    if const_expr(drop_peer_mut)
                    else _sum_v4_bf16_fixed_order(lv, pv, rank)
                )
                _save_v4(s_rm, s_idx * 4, sv)
                sv_bf = llvm.bitcast(_vec(8, "bf16"), sv)
                acc = f32(local_acc[0])
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(sv_bf, e))
                    acc = acc + v * v
                local_acc[0] = acc

            if const_expr((step + 1) * 8 <= groups):
                _sum_and_ss1()
            else:
                if i32(step * 8) + wave < i32(groups):
                    _sum_and_ss1()
            fx.rocdl.sched_barrier(0)

        inv1 = (
            reduce_8wave(f32(local_acc[0]), RED_SS1_F32, False) / f32(width)
            + eps_post
        )
        inv1 = f32(1.0) / f32(llvm.intr_sqrt(_raw(inv1)))

        # Phase 2: Post-Norm + Preloaded Residual (`res_rm` VGPRs, 0 residual HBM loads!)
        local_acc[0] = f32(0.0)
        for step in range_constexpr(rounds):

            def _post_res(s_idx=step):
                c_elem = col + i32(s_idx * 2048)
                c_off_b = row_in_b + c_elem * i32(2)
                rv_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(res_rm, s_idx * 4))
                pw_v = load_w_chunk(pw_p, c_elem, post_fp32)
                sv_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(s_rm, s_idx * 4))

                out_bf = llvm.mlir_undef(_vec(8, "bf16"))
                vp_lo = llvm.mlir_undef(_vec(4, "f32"))
                vp_hi = llvm.mlir_undef(_vec(4, "f32"))
                acc = f32(local_acc[0])
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(sv_bf, e)) * inv1
                    v = v * (w_elem(pw_v, e, post_fp32) + f32(1.0))
                    if const_expr(not drop_res_mut):
                        v = v + _f32_from_bf16(_at(rv_bf, e))
                    acc = acc + v * v
                    out_bf = llvm.insertelement(out_bf, _bf16_trunc(v), _i32(e))
                    if const_expr(e < 4):
                        vp_lo = llvm.insertelement(vp_lo, _raw(v), _i32(e))
                    else:
                        vp_hi = llvm.insertelement(vp_hi, _raw(v), _i32(e - 4))
                local_acc[0] = acc
                _buf_store_v4(llvm.bitcast(_vec(4, "i32"), out_bf), ro_r, c_off_b, 0, 0)
                lds_base_b = fx.Uint32(_raw(c_elem * i32(4)))
                llvm.store(vp_lo, _gep32(lds_f32_ptr, lds_base_b), alignment=16)
                llvm.store(
                    vp_hi,
                    _gep32(lds_f32_ptr, lds_base_b + fx.Uint32(16)),
                    alignment=16,
                )

            if const_expr((step + 1) * 8 <= groups):
                _post_res()
            else:
                if i32(step * 8) + wave < i32(groups):
                    _post_res()
            fx.rocdl.sched_barrier(0)

        inv2 = (
            reduce_8wave(f32(local_acc[0]), RED_SS2_F32, False) / f32(width) + eps_pre
        )
        inv2 = f32(1.0) / f32(llvm.intr_sqrt(_raw(inv2)))

        # Phase 3: Pre-Norm (BF16 round) + Row Absmax + Exact IEEE-754 INT8 Quant
        local_acc[0] = f32(0.0)
        for step in range_constexpr(rounds):

            def _prenorm(s_idx=step):
                c_elem = col + i32(s_idx * 2048)
                w_v = load_w_chunk(prew_p, c_elem, weight_fp32)
                lds_base_b = fx.Uint32(_raw(c_elem * i32(4)))
                vp_lo = llvm.load(
                    _vec(4, "f32"), _gep32(lds_f32_ptr, lds_base_b), alignment=16
                )
                vp_hi = llvm.load(
                    _vec(4, "f32"),
                    _gep32(lds_f32_ptr, lds_base_b + fx.Uint32(16)),
                    alignment=16,
                )
                pre_bf = llvm.mlir_undef(_vec(8, "bf16"))
                pk = f32(local_acc[0])
                for e in range_constexpr(8):
                    vp = f32(_at(vp_lo, e) if const_expr(e < 4) else _at(vp_hi, e - 4))
                    v_pre = _bf16_round_f32(
                        vp * inv2 * (w_elem(w_v, e, weight_fp32) + f32(1.0))
                    )
                    pre_bf = llvm.insertelement(pre_bf, _bf16_trunc(v_pre), _i32(e))
                    pk = _maxnum(pk, _fabs(v_pre))
                _save_v4(s_rm, s_idx * 4, llvm.bitcast(_vec(4, "i32"), pre_bf))
                local_acc[0] = pk

            if const_expr((step + 1) * 8 <= groups):
                _prenorm()
            else:
                if i32(step * 8) + wave < i32(groups):
                    _prenorm()
            fx.rocdl.sched_barrier(0)

        row_peak = reduce_8wave(f32(local_acc[0]), RED_PEAK_F32, True)
        raw_sc = _maxnum(row_peak / f32(127.0), f32(2.0**-24))
        scale = _f32_from_f16(llvm.fptrunc(_ty("f16"), _raw(raw_sc)))
        if tid == i32(0):
            llvm.store(
                _raw(scale), _gep64(xs_p, i64(_raw(row)) * i64(4)), alignment=4
            )

        # Quantize from `s_rm` + 5-stage wave-shuffle `sx` (ZERO LDS, ZERO trailing barrier!)
        row_i64 = i64(_raw(row))
        for step in range_constexpr(rounds):

            def _quant_step(s_idx=step):
                c_elem = col + i32(s_idx * 2048)
                pre_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(s_rm, s_idx * 4))
                total_i = i32(0)
                w0 = i32(0)
                w1 = i32(0)
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(pre_bf, e))
                    q_f = f32(llvm.intr_rint(_raw(v / scale)))
                    q_f = _minnum(q_f, f32(127.0))
                    q_f = _maxnum(q_f, f32(-127.0))
                    qi = i32(llvm.fptosi(_ty("i32"), _raw(q_f)))
                    total_i = total_i + qi
                    b_byte = (qi & i32(255)) << i32(8 * (e % 4))
                    if const_expr(e < 4):
                        w0 = w0 | b_byte
                    else:
                        w1 = w1 | b_byte
                pair = llvm.mlir_undef(_vec(2, "i32"))
                pair = llvm.insertelement(pair, _raw(w0), _i32(0))
                pair = llvm.insertelement(pair, _raw(w1), _i32(1))
                llvm.store(
                    pair,
                    _gep64(qx_p, row_i64 * i64(width) + i64(_raw(c_elem))),
                    alignment=4,
                )
                for shift in range_constexpr(5):
                    total_i = total_i + fx.gpu.shuffle_xor(total_i, 1 << shift, 32)
                if lane == i32(0):
                    g_idx = i64(_raw(i32(s_idx * 8) + wave))
                    llvm.store(
                        _raw(total_i),
                        _gep64(sx_p, (row_i64 * i64(groups) + g_idx) * i64(4)),
                        alignment=4,
                    )

            if const_expr((step + 1) * 8 <= groups):
                _quant_step()
            else:
                if i32(step * 8) + wave < i32(groups):
                    _quant_step()
            fx.rocdl.sched_barrier(0)

    @flyc.jit
    def launch(
        local_partial: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            local_partial,
            my_rx,
            peer_tx,
            my_flags,
            peer_flags,
            local_seq,
            residual,
            post_w,
            pre_w,
            qx,
            xs,
            sx,
            residual_out,
            eps_post,
            eps_pre,
        ).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 2C: 13-Wave Zero-26KiB-LDS Fused P2P AR+SWQ (`M = 1..128`, 384B LDS!)
# ---------------------------------------------------------------------------


@functools.cache
def _build_ar_v3_swq_13w(
    width: int,
    max_rows: int,
    weight_fp32: bool,
    post_fp32: bool,
    rank: int,
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """MIT Plasm-inspired 13-Wave Zero-26KiB-LDS Fused P2P AR+SWQ (`M=1..128`).

    For `K = 6656 = 26 * 256 = 13 * 2 * 256`:
      - `416` threads (`13` waves) x `2` rounds x `8` elements -> **0 tail branches!**
      - Holds `s_rm` (8 VGPRs), overlapped `res_rm` (8 VGPRs -> dead after Phase 2),
        and exact FP32 `v_post` (`16` VGPRs) completely in VGPRs -> **ZERO 26 KiB LDS!**
      - Total LDS: **256 bytes** (`64` floats across disjoint `SS1/SS2/PEAK/SEQ` slots)!
      - **128 concurrent WGs on R9700** (`4 WGs/WGP * 32 WGPs`) & **192 on XTX** ->
        unlocks `c16 (M=64)` and `c32 (M=128)` into 1 single fused launch!
      - Zero `global_wb`, zero spin-loop `global_inv`, zero `done_seq`, exact
        `M=1 == M=16` invariance across all `M = 1..128`.
    """
    assert width == AR_V3_WIDTH  # 6656 = 13 * 2 * 256
    groups = width // GROUP  # 26
    waves = 13
    rounds = 2
    slot_stride_bytes = max_rows * width * 2
    row_stride_bytes = width * 2
    aux_p2p = _p2p_aux(is_gfx12)

    # Disjoint LDS slots (64 floats = 256 B total -> ZERO WAR races!):
    RED_SS1_F32 = 0  # [0..12]
    RED_SS2_F32 = 16  # [16..28]
    RED_PEAK_F32 = 32  # [32..44]
    RED_SEQ_F32 = 48  # [48]
    LDS_TOTAL_F32 = 64

    arch_tag = "g12" if is_gfx12 else "g11"
    w_tag = "f32" if weight_fp32 else "bf16"
    p_tag = "f32" if post_fp32 else "bf16"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_ar_v3_swq13w_{arch_tag}_k{width}_r{rank}_{w_tag}_{p_tag}"
        f"{bar_tag}{mut_tag}"
    )
    drop_peer_mut = _mutant == "drop_peer"
    drop_res_mut = _mutant == "drop_residual"

    @flyc.kernel(name=kname, known_block_size=[416, 1, 1])
    def _kernel(
        local_partial: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        loc_r = _buf_rsrc(local_partial)
        rx_r = _buf_rsrc(my_rx)
        tx_r = _buf_rsrc(peer_tx)
        my_fl_r = _buf_rsrc(my_flags)
        peer_fl_r = _buf_rsrc(peer_flags)
        seq_p = _base(local_seq)
        res_r = _buf_rsrc(residual)
        pw_p = _base(post_w)
        prew_p = _base(pre_w)
        qx_p = _base(qx)
        xs_p = _base(xs)
        sx_p = _base(sx)
        ro_r = _buf_rsrc(residual_out)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Float32, LDS_TOTAL_F32, 16]).peek()
        lds_f32_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        row = i32(fx.block_idx.x)
        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = tid >> i32(5)
        col = tid * i32(8)

        row_in_b = row * i32(row_stride_bytes)
        fl_off = row * i32(AR_V3_FLAG_STRIDE_BYTES)
        seq_lds_p = _gep32(lds_f32_ptr, fx.Uint32(RED_SEQ_F32 * 4))

        def reduce_13wave(
            val: fx.Float32, slot_base_f32: int, is_peak: bool
        ) -> fx.Float32:
            for shift in range_constexpr(5):
                peer = fx.gpu.shuffle_xor(val, 1 << shift, 32)
                if const_expr(is_peak):  # noqa: SIM108
                    val = _maxnum(val, peer)
                else:
                    val = val + peer
            if lane == i32(0):
                idx = i32(slot_base_f32) + wave
                llvm.store(
                    _raw(val),
                    _gep32(lds_f32_ptr, fx.Uint32(_raw(idx * i32(4)))),
                    alignment=4,
                )
            if const_expr(not _strip_barrier):
                _lds_barrier()
            res = f32(
                llvm.load(
                    _ty("f32"), _gep32(lds_f32_ptr, slot_base_f32 * 4), alignment=4
                )
            )
            for w in range_constexpr(1, waves):
                wv = f32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_f32_ptr, (slot_base_f32 + w) * 4),
                        alignment=4,
                    )
                )
                if const_expr(is_peak):  # noqa: SIM108
                    res = _maxnum(res, wv)
                else:
                    res = res + wv
            return res

        def load_w_chunk(ptr, col_i32, is_fp32: bool):
            scalar = "f32" if is_fp32 else "bf16"
            elem_b = 4 if is_fp32 else 2
            return llvm.load(
                _vec(8, scalar),
                _gep32(ptr, fx.Uint32(_raw(col_i32 * i32(elem_b)))),
                alignment=elem_b,
            )

        def w_elem(vec, e: int, is_fp32: bool) -> fx.Float32:
            return f32(_at(vec, e)) if is_fp32 else _f32_from_bf16(_at(vec, e))

        # Phase 1A: Advance seq + load 2x16B local_partial (8 VGPRs, 0 tail!).
        if tid == i32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * i32(4))))
            seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            llvm.store(_raw(seq_val), seq_lds_p, alignment=4)

        s_rm = fx.make_rmem_tensor(rounds * 4, i32)
        for step in range_constexpr(rounds):
            c_off = row_in_b + (col + i32(step * 3328)) * i32(2)
            _save_v4(s_rm, step * 4, _buf_load_v4(loc_r, c_off, 0, 0))

        if const_expr(not _strip_barrier):
            _lds_barrier()
        seq_val = i32(llvm.load(_ty("i32"), seq_lds_p, alignment=4))
        slot = seq_val & i32(AR_V3_RING_DEPTH - 1)
        slot_row_b = slot * i32(slot_stride_bytes) + row_in_b

        for step in range_constexpr(rounds):
            off_b = slot_row_b + (col + i32(step * 3328)) * i32(2)
            _buf_store_v4(_load_v4(s_rm, step * 4), tx_r, off_b, 0, aux_p2p)

        _drain_p2p_stores(is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        if tid == i32(0):
            _push_ready_flag(peer_fl_r, fl_off, seq_val, is_gfx12)

        # OVERLAPPED WITH PCIe FLIGHT TIME: preload `residual` (8 VGPRs!)
        res_rm = fx.make_rmem_tensor(rounds * 4, i32)
        for step in range_constexpr(rounds):
            c_off = row_in_b + (col + i32(step * 3328)) * i32(2)
            _save_v4(res_rm, step * 4, _buf_load_v4(res_r, c_off, 0, 0))
        fx.rocdl.sched_barrier(0)

        if tid == i32(0):
            _spin_wait_ready(my_fl_r, fl_off, seq_val, is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Phase 1B: Bypass-read peer partial + exact rank-order BF16 sum + ss1.
        local_acc = fx.make_rmem_tensor(1, f32)
        local_acc[0] = f32(0.0)
        for step in range_constexpr(rounds):
            col_b = (col + i32(step * 3328)) * i32(2)
            pv = _buf_load_v4(rx_r, slot_row_b + col_b, 0, aux_p2p)
            lv = _load_v4(s_rm, step * 4)
            sv = (
                lv
                if const_expr(drop_peer_mut)
                else _sum_v4_bf16_fixed_order(lv, pv, rank)
            )
            _save_v4(s_rm, step * 4, sv)
            sv_bf = llvm.bitcast(_vec(8, "bf16"), sv)
            acc = f32(local_acc[0])
            for e in range_constexpr(8):
                v = _f32_from_bf16(_at(sv_bf, e))
                acc = acc + v * v
            local_acc[0] = acc
            fx.rocdl.sched_barrier(0)

        inv1 = (
            reduce_13wave(f32(local_acc[0]), RED_SS1_F32, False) / f32(width)
            + eps_post
        )
        inv1 = f32(1.0) / f32(llvm.intr_sqrt(_raw(inv1)))

        # Phase 2: Post-Norm + Preloaded Residual -> FP32 `vpost_rm` (16 VGPRs, 0 LDS!)
        vpost_rm = fx.make_rmem_tensor(rounds * 8, f32)
        local_acc[0] = f32(0.0)
        for step in range_constexpr(rounds):
            c_elem = col + i32(step * 3328)
            c_off_b = row_in_b + c_elem * i32(2)
            rv_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(res_rm, step * 4))
            pw_v = load_w_chunk(pw_p, c_elem, post_fp32)
            sv_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(s_rm, step * 4))

            out_bf = llvm.mlir_undef(_vec(8, "bf16"))
            acc = f32(local_acc[0])
            for e in range_constexpr(8):
                v = _f32_from_bf16(_at(sv_bf, e)) * inv1
                v = v * (w_elem(pw_v, e, post_fp32) + f32(1.0))
                if const_expr(not drop_res_mut):
                    v = v + _f32_from_bf16(_at(rv_bf, e))
                acc = acc + v * v
                out_bf = llvm.insertelement(out_bf, _bf16_trunc(v), _i32(e))
                vpost_rm[step * 8 + e] = v
            local_acc[0] = acc
            _buf_store_v4(llvm.bitcast(_vec(4, "i32"), out_bf), ro_r, c_off_b, 0, 0)
            fx.rocdl.sched_barrier(0)

        inv2 = (
            reduce_13wave(f32(local_acc[0]), RED_SS2_F32, False) / f32(width) + eps_pre
        )
        inv2 = f32(1.0) / f32(llvm.intr_sqrt(_raw(inv2)))

        # Phase 3: Pre-Norm from VGPR `vpost_rm` (0 LDS reads!) + Peak + Exact Quant
        local_acc[0] = f32(0.0)
        for step in range_constexpr(rounds):
            c_elem = col + i32(step * 3328)
            w_v = load_w_chunk(prew_p, c_elem, weight_fp32)
            pre_bf = llvm.mlir_undef(_vec(8, "bf16"))
            pk = f32(local_acc[0])
            for e in range_constexpr(8):
                vp = f32(vpost_rm[step * 8 + e])
                v_pre = _bf16_round_f32(
                    vp * inv2 * (w_elem(w_v, e, weight_fp32) + f32(1.0))
                )
                pre_bf = llvm.insertelement(pre_bf, _bf16_trunc(v_pre), _i32(e))
                pk = _maxnum(pk, _fabs(v_pre))
            _save_v4(s_rm, step * 4, llvm.bitcast(_vec(4, "i32"), pre_bf))
            local_acc[0] = pk
            fx.rocdl.sched_barrier(0)

        row_peak = reduce_13wave(f32(local_acc[0]), RED_PEAK_F32, True)
        raw_sc = _maxnum(row_peak / f32(127.0), f32(2.0**-24))
        scale = _f32_from_f16(llvm.fptrunc(_ty("f16"), _raw(raw_sc)))
        if tid == i32(0):
            llvm.store(
                _raw(scale), _gep64(xs_p, i64(_raw(row)) * i64(4)), alignment=4
            )

        row_i64 = i64(_raw(row))
        for step in range_constexpr(rounds):
            c_elem = col + i32(step * 3328)
            pre_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(s_rm, step * 4))
            total_i = i32(0)
            w0 = i32(0)
            w1 = i32(0)
            for e in range_constexpr(8):
                v = _f32_from_bf16(_at(pre_bf, e))
                q_f = f32(llvm.intr_rint(_raw(v / scale)))
                q_f = _minnum(q_f, f32(127.0))
                q_f = _maxnum(q_f, f32(-127.0))
                qi = i32(llvm.fptosi(_ty("i32"), _raw(q_f)))
                total_i = total_i + qi
                b_byte = (qi & i32(255)) << i32(8 * (e % 4))
                if const_expr(e < 4):
                    w0 = w0 | b_byte
                else:
                    w1 = w1 | b_byte
            pair = llvm.mlir_undef(_vec(2, "i32"))
            pair = llvm.insertelement(pair, _raw(w0), _i32(0))
            pair = llvm.insertelement(pair, _raw(w1), _i32(1))
            llvm.store(
                pair,
                _gep64(qx_p, row_i64 * i64(width) + i64(_raw(c_elem))),
                alignment=4,
            )
            for shift in range_constexpr(5):
                total_i = total_i + fx.gpu.shuffle_xor(total_i, 1 << shift, 32)
            if lane == i32(0):
                g_idx = i64(_raw(i32(step * waves) + wave))
                llvm.store(
                    _raw(total_i),
                    _gep64(sx_p, (row_i64 * i64(groups) + g_idx) * i64(4)),
                    alignment=4,
                )
            fx.rocdl.sched_barrier(0)

    @flyc.jit
    def launch(
        local_partial: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            local_partial,
            my_rx,
            peer_tx,
            my_flags,
            peer_flags,
            local_seq,
            residual,
            post_w,
            pre_w,
            qx,
            xs,
            sx,
            residual_out,
            eps_post,
            eps_pre,
        ).launch(grid=(m, 1, 1), block=(416, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 2D: 26-Wave (832-Thread) 1-Shot Zero-Inter-Store-Wait PCIe Burst +
# 3-Way Preload (`residual` + `post_w` + `pre_w`) AR+SWQ (`M = 1..32`, 400B LDS!)
# ---------------------------------------------------------------------------


@functools.cache
def _build_ar_v3_swq_26w(
    width: int,
    max_rows: int,
    weight_fp32: bool,
    post_fp32: bool,
    rank: int,
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """MIT Plasm-inspired 26-Wave (`832`-thread) 1-Shot Fused P2P AR+SWQ (`M=1..32`).

    Why this hits the card's PCIe + HBM physics floor on `gfx1201` & `gfx1100`:
      - For `K = 6656 = 26 * 256`, `832` threads = `26` waves (`1 wave == 1 INT4
        group`, `rounds == 1`, **ZERO loops, ZERO tail branches!**).
      - **ONLY ONE `buffer_store_b128 ... th:TH_STORE_BYPASS scope:SCOPE_SYS` per
        thread!** On `gfx1201`, LLVM inserts `s_wait_storecnt 0` before every
        subsequent `SCOPE_SYS` store (`4` serialized PCIe store round-trips in
        `ar_v2_swq`!). With `rounds == 1`, there are **ZERO inter-store waits** —
        all `13,312` bytes of the row fire onto PCIe in ONE simultaneous burst!
      - **3-Way Preload Overlapped With PCIe RTT:** while `tid == 0` waits for
        the peer's `ready_seq`, all `832` threads preload `residual` (`4` VGPRs),
        `post_w` (`4` VGPRs), AND `pre_w` (`4` VGPRs) into VGPRs — so after peer
        arrival there is **ONLY ONE `buffer_load_b128`** left in the entire kernel!
      - **400 bytes LDS** (`67x` smaller than `ar_v2_swq`'s `27,088` bytes) with
        disjoint `SS1/SS2/PEAK/SEQ` slots and vectorized `6*b128 + 1*b64` LDS
        wave reductions (`7` uniform broadcast loads, zero 2nd barrier).
      - **Zero `global_wb`, zero spin-loop `global_inv`, zero `done_seq`**, exact
        `Rank 0 == Rank 1` and `M=1 == M=16 == M=32` invariance.
    """
    assert width == AR_V3_WIDTH  # 6656 = 26 * 256
    groups = width // GROUP  # 26
    slot_stride_bytes = max_rows * width * 2
    row_stride_bytes = width * 2
    aux_p2p = _p2p_aux(is_gfx12)

    # Disjoint 16B-aligned LDS slots (100 floats = 400 B total -> ZERO WAR races!):
    RED_SS1_F32 = 0  # [0..25]
    RED_SS2_F32 = 32  # [32..57]
    RED_PEAK_F32 = 64  # [64..89]
    RED_SEQ_F32 = 96  # [96]
    LDS_TOTAL_F32 = 100

    arch_tag = "g12" if is_gfx12 else "g11"
    w_tag = "f32" if weight_fp32 else "bf16"
    p_tag = "f32" if post_fp32 else "bf16"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_ar_v3_swq26w_{arch_tag}_k{width}_r{rank}_{w_tag}_{p_tag}"
        f"{bar_tag}{mut_tag}"
    )
    drop_peer_mut = _mutant == "drop_peer"
    drop_res_mut = _mutant == "drop_residual"

    @flyc.kernel(name=kname, known_block_size=[832, 1, 1])
    def _kernel(
        local_partial: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        loc_r = _buf_rsrc(local_partial)
        rx_r = _buf_rsrc(my_rx)
        tx_r = _buf_rsrc(peer_tx)
        my_fl_r = _buf_rsrc(my_flags)
        peer_fl_r = _buf_rsrc(peer_flags)
        seq_p = _base(local_seq)
        res_r = _buf_rsrc(residual)
        pw_p = _base(post_w)
        prew_p = _base(pre_w)
        qx_p = _base(qx)
        xs_p = _base(xs)
        sx_p = _base(sx)
        ro_r = _buf_rsrc(residual_out)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Float32, LDS_TOTAL_F32, 16]).peek()
        lds_f32_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        row = i32(fx.block_idx.x)
        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = tid >> i32(5)
        col = tid * i32(8)

        row_in_b = row * i32(row_stride_bytes)
        c_off_b = row_in_b + col * i32(2)
        fl_off = row * i32(AR_V3_FLAG_STRIDE_BYTES)
        seq_lds_p = _gep32(lds_f32_ptr, fx.Uint32(RED_SEQ_F32 * 4))

        def reduce_26wave(
            val: fx.Float32, slot_base_f32: int, is_peak: bool
        ) -> fx.Float32:
            for shift in range_constexpr(5):
                peer = fx.gpu.shuffle_xor(val, 1 << shift, 32)
                if const_expr(is_peak):  # noqa: SIM108
                    val = _maxnum(val, peer)
                else:
                    val = val + peer
            if lane == i32(0):
                idx = i32(slot_base_f32) + wave
                llvm.store(
                    _raw(val),
                    _gep32(lds_f32_ptr, fx.Uint32(_raw(idx * i32(4)))),
                    alignment=4,
                )
            if const_expr(not _strip_barrier):
                _lds_barrier()
            # Vectorized uniform LDS loads: 6 x ds_load_b128 + 1 x ds_load_b64!
            res = f32(0.0)
            for blk in range_constexpr(6):
                v4 = llvm.load(
                    _vec(4, "f32"),
                    _gep32(lds_f32_ptr, (slot_base_f32 + blk * 4) * 4),
                    alignment=16,
                )
                for j in range_constexpr(4):
                    elem = f32(_at(v4, j))
                    if const_expr(blk == 0 and j == 0):
                        res = elem
                    elif const_expr(is_peak):
                        res = _maxnum(res, elem)
                    else:
                        res = res + elem
            v2 = llvm.load(
                _vec(2, "f32"),
                _gep32(lds_f32_ptr, (slot_base_f32 + 24) * 4),
                alignment=8,
            )
            for j in range_constexpr(2):
                elem = f32(_at(v2, j))
                if const_expr(is_peak):  # noqa: SIM108
                    res = _maxnum(res, elem)
                else:
                    res = res + elem
            return res

        def load_w_chunk(ptr, col_i32, is_fp32: bool):
            scalar = "f32" if is_fp32 else "bf16"
            elem_b = 4 if is_fp32 else 2
            return llvm.load(
                _vec(8, scalar),
                _gep32(ptr, fx.Uint32(_raw(col_i32 * i32(elem_b)))),
                alignment=elem_b,
            )

        def w_elem(vec, e: int, is_fp32: bool) -> fx.Float32:
            return f32(_at(vec, e)) if is_fp32 else _f32_from_bf16(_at(vec, e))

        # Phase 1A: Advance seq + SINGLE 16B load of local_partial (4 VGPRs!).
        if tid == i32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * i32(4))))
            seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            llvm.store(_raw(seq_val), seq_lds_p, alignment=4)

        loc_v4 = _buf_load_v4(loc_r, c_off_b, 0, 0)

        if const_expr(not _strip_barrier):
            _lds_barrier()
        seq_val = i32(llvm.load(_ty("i32"), seq_lds_p, alignment=4))
        slot = seq_val & i32(AR_V3_RING_DEPTH - 1)
        slot_c_off_b = slot * i32(slot_stride_bytes) + c_off_b

        # SINGLE 16B bypass store per thread -> ZERO inter-store s_wait_storecnt!
        _buf_store_v4(loc_v4, tx_r, slot_c_off_b, 0, aux_p2p)
        _drain_p2p_stores(is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        if tid == i32(0):
            _push_ready_flag(peer_fl_r, fl_off, seq_val, is_gfx12)

        # 3-WAY PRELOAD OVERLAPPED WITH PCIe RTT (`residual` + `post_w` + `pre_w`)!
        res_v4 = _buf_load_v4(res_r, c_off_b, 0, 0)
        pw_v = load_w_chunk(pw_p, col, post_fp32)
        prew_v = load_w_chunk(prew_p, col, weight_fp32)
        fx.rocdl.sched_barrier(0)

        if tid == i32(0):
            _spin_wait_ready(my_fl_r, fl_off, seq_val, is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Phase 1B: SINGLE 16B bypass load from my_rx + exact rank-order BF16 sum!
        peer_v4 = _buf_load_v4(rx_r, slot_c_off_b, 0, aux_p2p)
        sum_v4 = (
            loc_v4
            if const_expr(drop_peer_mut)
            else _sum_v4_bf16_fixed_order(loc_v4, peer_v4, rank)
        )
        sv_bf = llvm.bitcast(_vec(8, "bf16"), sum_v4)
        ss1 = f32(0.0)
        for e in range_constexpr(8):
            v = _f32_from_bf16(_at(sv_bf, e))
            ss1 = ss1 + v * v

        inv1 = reduce_26wave(ss1, RED_SS1_F32, False) / f32(width) + eps_post
        inv1 = f32(1.0) / f32(llvm.intr_sqrt(_raw(inv1)))

        # Phase 2: Post-Norm + Preloaded Residual (`res_v4`, `pw_v` ALREADY in VGPRs!)
        rv_bf = llvm.bitcast(_vec(8, "bf16"), res_v4)
        vpost_rm = fx.make_rmem_tensor(8, f32)
        out_bf = llvm.mlir_undef(_vec(8, "bf16"))
        ss2 = f32(0.0)
        for e in range_constexpr(8):
            v = _f32_from_bf16(_at(sv_bf, e)) * inv1
            v = v * (w_elem(pw_v, e, post_fp32) + f32(1.0))
            if const_expr(not drop_res_mut):
                v = v + _f32_from_bf16(_at(rv_bf, e))
            ss2 = ss2 + v * v
            out_bf = llvm.insertelement(out_bf, _bf16_trunc(v), _i32(e))
            vpost_rm[e] = v
        _buf_store_v4(llvm.bitcast(_vec(4, "i32"), out_bf), ro_r, c_off_b, 0, 0)

        inv2 = reduce_26wave(ss2, RED_SS2_F32, False) / f32(width) + eps_pre
        inv2 = f32(1.0) / f32(llvm.intr_sqrt(_raw(inv2)))

        # Phase 3: Pre-Norm (`prew_v` & `vpost_rm` ALREADY in VGPRs -> 0 global/LDS loads!)
        pre_bf = llvm.mlir_undef(_vec(8, "bf16"))
        pk = f32(0.0)
        for e in range_constexpr(8):
            v_pre = _bf16_round_f32(
                f32(vpost_rm[e]) * inv2 * (w_elem(prew_v, e, weight_fp32) + f32(1.0))
            )
            pre_bf = llvm.insertelement(pre_bf, _bf16_trunc(v_pre), _i32(e))
            pk = _maxnum(pk, _fabs(v_pre))

        row_peak = reduce_26wave(pk, RED_PEAK_F32, True)
        raw_sc = _maxnum(row_peak / f32(127.0), f32(2.0**-24))
        scale = _f32_from_f16(llvm.fptrunc(_ty("f16"), _raw(raw_sc)))
        if tid == i32(0):
            llvm.store(
                _raw(scale), _gep64(xs_p, i64(_raw(row)) * i64(4)), alignment=4
            )

        # Quantize + 5-stage wave-shuffle `sx` (1 wave == 1 group, ZERO LDS!)
        row_i64 = i64(_raw(row))
        total_i = i32(0)
        w0 = i32(0)
        w1 = i32(0)
        for e in range_constexpr(8):
            v = _f32_from_bf16(_at(pre_bf, e))
            q_f = f32(llvm.intr_rint(_raw(v / scale)))
            q_f = _minnum(q_f, f32(127.0))
            q_f = _maxnum(q_f, f32(-127.0))
            qi = i32(llvm.fptosi(_ty("i32"), _raw(q_f)))
            total_i = total_i + qi
            b_byte = (qi & i32(255)) << i32(8 * (e % 4))
            if const_expr(e < 4):
                w0 = w0 | b_byte
            else:
                w1 = w1 | b_byte
        pair = llvm.mlir_undef(_vec(2, "i32"))
        pair = llvm.insertelement(pair, _raw(w0), _i32(0))
        pair = llvm.insertelement(pair, _raw(w1), _i32(1))
        llvm.store(
            pair,
            _gep64(qx_p, row_i64 * i64(width) + i64(_raw(col))),
            alignment=4,
        )
        for shift in range_constexpr(5):
            total_i = total_i + fx.gpu.shuffle_xor(total_i, 1 << shift, 32)
        if lane == i32(0):
            llvm.store(
                _raw(total_i),
                _gep64(sx_p, (row_i64 * i64(groups) + i64(_raw(wave))) * i64(4)),
                alignment=4,
            )

    @flyc.jit
    def launch(
        local_partial: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
        residual: fx.Tensor,
        post_w: fx.Tensor,
        pre_w: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            local_partial,
            my_rx,
            peer_tx,
            my_flags,
            peer_flags,
            local_seq,
            residual,
            post_w,
            pre_w,
            qx,
            xs,
            sx,
            residual_out,
            eps_post,
            eps_pre,
        ).launch(grid=(m, 1, 1), block=(832, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Public Runtime Wrappers & Startup Warmup (`0` Late JIT)
# ---------------------------------------------------------------------------


def rdna_ar_v3_reduce(
    local_in: torch.Tensor,
    my_rx: torch.Tensor,
    peer_tx: torch.Tensor,
    my_flags: torch.Tensor,
    peer_flags: torch.Tensor,
    local_seq: torch.Tensor,
    *,
    rank: int,
    max_rows: int = AR_V3_MAX_ROWS,
    threads: int | None = None,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Standalone 1-launch Zero-global_wb Zero-done_seq P2P AR (`M = 1..128`)."""
    m, width = local_in.shape
    out = local_in.new_empty((m, width), dtype=torch.bfloat16)
    if m == 0:
        return out
    assert 1 <= m <= max_rows and width % GROUP == 0
    if threads is not None:
        use_threads = threads
    elif m <= 32 and width == AR_V3_WIDTH:
        use_threads = 832
    elif m <= 64 and width == AR_V3_WIDTH:
        use_threads = 416
    else:
        use_threads = 256
    resolved_arch = arch or _detect_ar_v3_arch(local_in.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")
    runner = _build_ar_v3_reduce(
        width, use_threads, max_rows, int(rank), is_gfx12, _strip_barrier, _mutant
    )
    runner(
        local_in.reshape(-1),
        out.reshape(-1),
        my_rx.reshape(-1),
        peer_tx.reshape(-1),
        my_flags.reshape(-1),
        peer_flags.reshape(-1),
        local_seq.reshape(-1),
        int(m),
        torch.cuda.current_stream(),
    )
    return out


def rdna_ar_v3_sandwich_quant(
    local_partial: torch.Tensor,
    my_rx: torch.Tensor,
    peer_tx: torch.Tensor,
    my_flags: torch.Tensor,
    peer_flags: torch.Tensor,
    local_seq: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    rank: int,
    max_rows: int = AR_V3_MAX_ROWS,
    force_13w: bool | None = None,
    force_variant: str | None = None,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[GlimmerInt8Input, torch.Tensor]:
    """1-Launch Zero-global_wb Overlapped P2P AR + SandwichNorm + INT8 Quant v3."""
    m, width = local_partial.shape
    qx = local_partial.new_empty((m, width), dtype=torch.int8)
    xs = local_partial.new_empty((m,), dtype=torch.float32)
    sx = local_partial.new_empty((m, width // GROUP), dtype=torch.int32)
    r_out = local_partial.new_empty((m, width), dtype=torch.bfloat16)
    if m == 0:
        return GlimmerInt8Input(qx, xs, sx), r_out
    assert 1 <= m <= max_rows and width % GROUP == 0

    resolved_arch = arch or _detect_ar_v3_arch(local_partial.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")
    weight_fp32 = pre_weight.dtype == torch.float32
    post_fp32 = post_weight.dtype == torch.float32

    if force_variant is not None:
        variant = force_variant
    elif force_13w is not None:
        variant = "13w" if force_13w else "8w"
    elif envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_8W:
        variant = "8w"
    elif width == AR_V3_WIDTH and m <= 32 and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_26W:
        variant = "26w"
    elif width == AR_V3_WIDTH and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V3_13W:
        variant = "13w"
    elif width == AR_V3_WIDTH and m <= 16:
        # Silicon-optimal default (`cr97-g0-53`): 13w @ M<=16 (1.828 ms, +0.706 ms/rnd;
        # keeps M=1 == M=8 == M=16 exact AR==Chain==Tree invariance!).
        variant = "13w"
    elif width == AR_V3_WIDTH and m <= 32:
        # Silicon-optimal default (`cr97-g0-53`): 26w @ 17<=M<=32 (3.013 ms, +1.239 ms/rnd).
        variant = "26w"
    elif width == AR_V3_WIDTH:
        variant = "13w"
    else:
        variant = "8w"

    if variant == "26w":
        runner = _build_ar_v3_swq_26w(
            width,
            max_rows,
            weight_fp32,
            post_fp32,
            int(rank),
            is_gfx12,
            _strip_barrier,
            _mutant,
        )
    elif variant == "13w":
        runner = _build_ar_v3_swq_13w(
            width,
            max_rows,
            weight_fp32,
            post_fp32,
            int(rank),
            is_gfx12,
            _strip_barrier,
            _mutant,
        )
    else:
        runner = _build_ar_v3_swq_8w(
            width,
            max_rows,
            weight_fp32,
            post_fp32,
            int(rank),
            is_gfx12,
            _strip_barrier,
            _mutant,
        )
    runner(
        local_partial.reshape(-1),
        my_rx.reshape(-1),
        peer_tx.reshape(-1),
        my_flags.reshape(-1),
        peer_flags.reshape(-1),
        local_seq.reshape(-1),
        residual.reshape(-1),
        post_weight.reshape(-1),
        pre_weight.reshape(-1),
        qx.reshape(-1),
        xs,
        sx.reshape(-1),
        r_out.reshape(-1),
        float(post_eps),
        float(pre_eps),
        int(m),
        torch.cuda.current_stream(),
    )
    return GlimmerInt8Input(qx, xs, sx), r_out


def warm_up_rdna_tp2_ar_v3(
    device: torch.device,
    *,
    width: int = AR_V3_WIDTH,
    max_rows: int = AR_V3_MAX_ROWS,
    rank: int = 0,
    weight_dtype: torch.dtype = torch.bfloat16,
    post_dtype: torch.dtype = torch.bfloat16,
    eps_post: float = 1e-8,
    eps_pre: float = 1e-5,
    arch: str | None = None,
) -> None:
    """Pre-compile all AR v3 kernels via self-loopback mock ring -> 0 late JIT."""
    if not is_rdna_tp2_ar_v3_supported(device):
        return
    m = 1
    loc = torch.zeros((m, width), dtype=torch.bfloat16, device=device)
    res = torch.zeros((m, width), dtype=torch.bfloat16, device=device)
    pw = torch.zeros((width,), dtype=post_dtype, device=device)
    prew = torch.zeros((width,), dtype=weight_dtype, device=device)
    ring = torch.zeros(
        (AR_V3_RING_DEPTH * max_rows * width * 2,), dtype=torch.uint8, device=device
    )
    flags = torch.zeros(
        (max_rows * (AR_V3_FLAG_STRIDE_BYTES // 4),), dtype=torch.int32, device=device
    )
    lseq = torch.zeros((max_rows,), dtype=torch.int32, device=device)

    for thr in (832, 416, 256):
        rdna_ar_v3_reduce(
            loc,
            ring,
            ring,
            flags,
            flags,
            lseq,
            rank=rank,
            max_rows=max_rows,
            threads=thr,
            arch=arch,
        )
    for variant in ("8w", "13w", "26w"):
        rdna_ar_v3_sandwich_quant(
            loc,
            ring,
            ring,
            flags,
            flags,
            lseq,
            res,
            pw,
            prew,
            eps_post,
            eps_pre,
            rank=rank,
            max_rows=max_rows,
            force_variant=variant,
            arch=arch,
        )
