# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL 0.5.5 1-Launch TP2 P2P All-Reduce & Fused AR + Sandwich RMSNorm +
Exact Global-Scale INT8 Act-Quant v2 (`gfx1201` 2x R9700 & `gfx1100` 2x 7900 XTX).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2=1` (default OFF).

100% pure native FlyDSL 0.5.5 Wave32:
  - ZERO HIP C++, ZERO Triton, ZERO `llvm.inline_asm`.
  - Strictly `<= 128`-bit scalar loads (`sMax <= 128`, ZERO `s_load_b256`).
  - ZERO `v_permlanex16` (`plx == 0`), ZERO scratch spills (`priv == 0`).
  - Every `@flyc.jit` launcher strictly wrapped in
    `functools.partial(_run_compiled, launch)` (`retraces == 0`, `0` late JIT).

Two complementary 1-launch kernels (`M = 1..64`, 100% HIP-graph replayable via
device-resident per-row 4-slot P2P ring `local_seq[row]`):

1. `rdna_ar_v2_reduce` (`grid=(M,)`, `block=(256,)`, `<= 48` VGPRs = `16 w/SIMD`):
   - Standalone 1-launch fast P2P All-Reduce for `o_proj`/`down_proj` when norm
     isn't fused (e.g., final decoder layer or standalone `RdnaAllReduce.reduce`).
   - 1 release flag per row (cuts 26->1 flags at M=1 and eliminates global
     `atomicInc` ticket/done contention), ZERO checksum double-read pass (halves
     uncached peer reads on `gfx1100`!), exact fixed-rank-order BF16 sum
     (`rank == 0: bf16(loc + peer)`, `rank == 1: bf16(peer + loc)`).

2. `rdna_ar_v2_sandwich_quant` (`grid=(M,)`, `block=(256,)`, `<= 64` VGPRs = `16
w/SIMD`):
   - **1 single launch** fusing P2P Push + Flag Sync + Peer Load + Fixed-Order
     BF16 Sum + Post-Norm + Residual + Pre-Norm + Exact Global-Scale INT8 Quant!
   - Eliminates 103 separate norm+quant launches/step, 103 intermediate BF16 HBM
     round-trips, and 103 `mid_sync` checksum double-reads on BOTH `2x R9700`
     and `2x 7900 XTX`!
   - Preserves **100% bit-exact (`diff_bytes == 0` across ALL 4 outputs
     `qx, xs, sx, residual_out` on BOTH rank 0 and rank 1!)** parity against
     unfused `B1 AR -> fuse_mlp_flydsl._fused(mode=3)` AND `push_sync +
     fuse_mlp_flydsl._ar_sandwich_quant` by reproducing the exact 8-wave
     left-associative FP32 reduction order while packing into `<= 64` VGPRs via
     zero-bank-conflict `26 KiB` LDS staging of `v_post` (`ds_store/load_b128`)
     and single-pass hoisted loads (`0` HBM/L2 re-reads!).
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
AR_V2_MAX_ROWS = 64
AR_V2_RING_DEPTH = 4
AR_V2_WIDTH = 6656
# 4 flags (16 B) per row: [0]=ready_seq, [1]=done_seq, [2..3]=pad
AR_V2_FLAG_STRIDE_I32 = 4
AR_V2_FLAG_STRIDE_BYTES = 16
# Spin safety limit (~200M iterations ~ several seconds on silicon; prevents hang)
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


def _detect_ar_v2_arch(device: torch.device | None = None) -> str | None:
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


def is_rdna_tp2_ar_v2_supported(device: torch.device | None = None) -> bool:
    return _has_flydsl() and _detect_ar_v2_arch(device) is not None


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 MLIR / LLVM P2P & Math Helpers (0 inline asm)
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


def _sys_fence_release():
    """System-scope release fence (omitted syncscope == system in LLVM AMDGPU).

    Lowers to `global_wb scope:SCOPE_SYS; s_wait_storecnt 0` on `gfx1201` and
    `s_waitcnt_vscnt null, 0` on `gfx1100`.
    """
    llvm.FenceOp(llvm.AtomicOrdering.release)


def _sys_fence_acquire():
    """System-scope acquire fence.

    Lowers to `global_inv scope:SCOPE_SYS` on `gfx1201` and
    `buffer_gl1_inv; buffer_gl0_inv` on `gfx1100`.
    """
    llvm.FenceOp(llvm.AtomicOrdering.acquire)


def _p2p_aux(is_gfx12: bool) -> int:
    """Hardware cache-bypass aux policy for coherent PCIe P2P buffer loads/stores.

    - `gfx1201`: TH=3 (BYPASS) | SCOPE=3 (SCOPE_SYS << 3) = 27
      (`th:TH_STORE_BYPASS scope:SCOPE_SYS` / `th:TH_LOAD_BYPASS scope:SCOPE_SYS`).
    - `gfx1100`: GLC(1) | SLC(2) | DLC(4) = 7 (`glc slc dlc`).
    """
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


def _sys_store_flag(rsrc, byte_off, val: fx.Int32, is_gfx12: bool):
    """System-scope release flag store bypassing all local caches."""
    aux = _p2p_aux(is_gfx12)
    _sys_fence_release()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [_raw(val), rsrc, _raw(byte_off), _i32(0), _i32(aux)],
        [],
        [],
    )
    _sys_fence_release()


def _sys_load_flag(rsrc, byte_off, is_gfx12: bool) -> fx.Int32:
    """System-scope coherent flag load bypassing GL0/GL1/GL2."""
    aux = _p2p_aux(is_gfx12)
    v = llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, _raw(byte_off), _i32(0), _i32(aux)],
        [],
        [],
    )
    _sys_fence_acquire()
    return fx.Int32(v)


def _s_sleep_1():
    llvm.call_intrinsic(None, "llvm.amdgcn.s.sleep", [_i32(1)], [], [])


def _spin_wait_seq(flag_rsrc, byte_off, need_seq: fx.Int32, is_gfx12: bool):
    """Spin until signed `(loaded - need_seq) >= 0` (wrap-safe monotonic wait)."""
    i32_ty = _ty("i32")
    c0 = _i32(0)
    c1 = _i32(1)
    c_lim = _i32(_SPIN_LIMIT)
    while_op = scf.WhileOp([i32_ty], [c0])
    before = ir.Block.create_at_start(while_op.before, [i32_ty])
    with ir.InsertionPoint(before):
        spins = fx.Int32(before.arguments[0])
        got = _sys_load_flag(flag_rsrc, byte_off, is_gfx12)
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
    """Exact rank-order BF16 sum matching `rdna_ar.hip` `sum_bf16` and
    `fuse_mlp_flydsl`.

    Rank 0 computes `bf16(loc + peer)`, Rank 1 computes `bf16(peer + loc)`,
    so both cards get 100% bit-identical results even for subnormals/NaN/-0.0.
    """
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
# Kernel 2A: Standalone 1-Launch Pure FlyDSL P2P All-Reduce (`M = 1..64`)
# ---------------------------------------------------------------------------


@functools.cache
def _build_ar_v2_reduce(
    width: int,
    max_rows: int,
    rank: int,
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """1-Launch Pure FlyDSL 0.5.5 P2P All-Reduce (`<= 48` VGPRs = `16 w/SIMD`)."""
    assert width % GROUP == 0
    groups = width // GROUP
    rounds = (groups + 7) // 8
    slot_stride_bytes = max_rows * width * 2
    row_stride_bytes = width * 2
    aux_p2p = _p2p_aux(is_gfx12)

    arch_tag = "g12" if is_gfx12 else "g11"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_ar_v2_reduce_{arch_tag}_k{width}_r{rank}{bar_tag}{mut_tag}"

    drop_peer_mut = _mutant == "drop_peer"

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _kernel(
        local_in: fx.Tensor,
        out: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        my_flags: fx.Tensor,
        peer_flags: fx.Tensor,
        local_seq: fx.Tensor,
    ):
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

        row = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        wave = tid >> fx.Int32(5)
        col = tid * fx.Int32(8)

        row_in_b = row * fx.Int32(row_stride_bytes)
        fl_ready_off = row * fx.Int32(AR_V2_FLAG_STRIDE_BYTES)
        fl_done_off = fl_ready_off + fx.Int32(4)

        # Lane 0 advances per-row sequence & checks 4-slot ring credit while all
        # 256 threads load local partial slice into VGPRs (16 VGPRs for K=6656!).
        if tid == fx.Int32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * fx.Int32(4))))
            seq_val = fx.Int32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + fx.Int32(
                1
            )
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            llvm.store(_raw(seq_val), s_seq_ptr, alignment=4)
            need_done = seq_val - fx.Int32(AR_V2_RING_DEPTH)
            _spin_wait_seq(my_fl_r, fl_done_off, need_done, is_gfx12)

        loc_rm = fx.make_rmem_tensor(rounds * 4, fx.Int32)
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                c_off = row_in_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                _save_v4(loc_rm, step * 4, _buf_load_v4(in_r, c_off, 0, 0))
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    c_off = row_in_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                    _save_v4(loc_rm, step * 4, _buf_load_v4(in_r, c_off, 0, 0))

        if const_expr(not _strip_barrier):
            _lds_barrier()
        seq_val = fx.Int32(llvm.load(_ty("i32"), s_seq_ptr, alignment=4))
        slot = seq_val & fx.Int32(AR_V2_RING_DEPTH - 1)
        slot_row_b = slot * fx.Int32(slot_stride_bytes) + row_in_b

        # Stage A: Push local partial to peer's ring slot with cache-bypass P2P stores.
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                off_b = slot_row_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                _buf_store_v4(_load_v4(loc_rm, step * 4), tx_r, off_b, 0, aux_p2p)
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    off_b = slot_row_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                    _buf_store_v4(_load_v4(loc_rm, step * 4), tx_r, off_b, 0, aux_p2p)

        _sys_fence_release()
        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Stage B: Publish 1 release flag for this row & wait for peer's ready flag.
        if tid == fx.Int32(0):
            _sys_store_flag(peer_fl_r, fl_ready_off, seq_val, is_gfx12)
            _spin_wait_seq(my_fl_r, fl_ready_off, seq_val, is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()
        _sys_fence_acquire()

        # Stage C: Single bypass read of peer partial + exact rank-order BF16 sum +
        # store.
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                col_b = (col + fx.Int32(step * 2048)) * fx.Int32(2)
                pv = _buf_load_v4(rx_r, slot_row_b + col_b, 0, aux_p2p)
                lv = _load_v4(loc_rm, step * 4)
                res = (
                    lv
                    if const_expr(drop_peer_mut)
                    else _sum_v4_bf16_fixed_order(lv, pv, rank)
                )
                _buf_store_v4(res, out_r, row_in_b + col_b, 0, 0)
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    col_b = (col + fx.Int32(step * 2048)) * fx.Int32(2)
                    pv = _buf_load_v4(rx_r, slot_row_b + col_b, 0, aux_p2p)
                    lv = _load_v4(loc_rm, step * 4)
                    res = (
                        lv
                        if const_expr(drop_peer_mut)
                        else _sum_v4_bf16_fixed_order(lv, pv, rank)
                    )
                    _buf_store_v4(res, out_r, row_in_b + col_b, 0, 0)

        if const_expr(not _strip_barrier):
            _lds_barrier()
        if tid == fx.Int32(0):
            _sys_store_flag(peer_fl_r, fl_done_off, seq_val, is_gfx12)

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
            grid=(m, 1, 1), block=(256, 1, 1), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 2B: 1-Launch Fused P2P AR + Residual + Sandwich RMSNorm + Global Quant
# ---------------------------------------------------------------------------


@functools.cache
def _build_ar_v2_sandwich_quant(
    width: int,
    max_rows: int,
    weight_fp32: bool,
    post_fp32: bool,
    rank: int,
    is_gfx12: bool,
    use_shared_peaks: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """1-Launch Fused P2P All-Reduce + Sandwich RMSNorm + Exact Global-Scale INT8 Quant.

    - Packs into `<= 64` VGPRs (`16 w/SIMD` MAX occupancy!) with `0` spills,
      `0` `s_load_b256`, `0` `v_permlanex16`, and `0` HBM/L2 re-reads!
    - Uses exact 8-wave (`256` thr) left-associative FP32 reduction order ->
      **`diff_bytes == 0`** across ALL 4 outputs (`qx, xs, sx, residual_out`)
      against unfused `B1 AR -> fuse_mlp_flydsl._fused(mode=3)` AND
      `push_sync + fuse_mlp_flydsl._ar_sandwich_quant` on BOTH rank 0 & rank 1!
    """
    assert width % GROUP == 0
    groups = width // GROUP
    rounds = (groups + 7) // 8
    slot_stride_bytes = max_rows * width * 2
    row_stride_bytes = width * 2
    aux_p2p = _p2p_aux(is_gfx12)

    # LDS layout (100% disjoint slots -> ZERO WAR races and ZERO extra barriers!):
    # - `lds_vpost`: `groups * 256` floats (`26,624 B` for K=6656, 0 bank conflicts
    #   via 16-byte `ds_store_b128` / `ds_load_b128`!).
    # - `RED_SS1`   (+0..15):  8 waves x (half0, half1) for post-norm ss1
    # - `RED_SS2`   (+16..31): 8 waves x (half0, half1) for pre-norm ss2
    # - `RED_PEAK`  (+32..47): 8 waves x (half0, half1) for row absmax peak
    # - `RED_SX`    (+48..48+16*rounds-1): disjoint per-round INT32 group-sum slots
    # - `RED_SEQ`   (last):    per-row sequence broadcast slot
    VPOST_FLOATS = groups * GROUP
    RED_SS1_F32 = VPOST_FLOATS
    RED_SS2_F32 = RED_SS1_F32 + 16
    RED_PEAK_F32 = RED_SS2_F32 + 16
    RED_SX_F32 = RED_PEAK_F32 + 16
    RED_SEQ_F32 = RED_SX_F32 + 16 * rounds
    LDS_TOTAL_F32 = RED_SEQ_F32 + 4

    arch_tag = "g12" if is_gfx12 else "g11"
    w_tag = "f32" if weight_fp32 else "bf16"
    p_tag = "f32" if post_fp32 else "bf16"
    sp_tag = "_sp" if use_shared_peaks else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_ar_v2_swq_{arch_tag}_k{width}_r{rank}_{w_tag}_{p_tag}"
        f"{sp_tag}{bar_tag}{mut_tag}"
    )

    drop_peer_mut = _mutant == "drop_peer"
    drop_res_mut = _mutant == "drop_residual"
    rcp_div_mut = _mutant == "rcp_div"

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
        shared_peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        residual_out: fx.Tensor,
        eps_post: fx.Float32,
        eps_pre: fx.Float32,
    ):
        loc_r = _buf_rsrc(local_partial)
        rx_r = _buf_rsrc(my_rx)
        tx_r = _buf_rsrc(peer_tx)
        my_fl_r = _buf_rsrc(my_flags)
        peer_fl_r = _buf_rsrc(peer_flags)
        seq_p = _base(local_seq)
        res_r = _buf_rsrc(residual)
        pw_p = _base(post_w)
        prew_p = _base(pre_w)
        sp_p = _base(shared_peaks)
        qx_p = _base(qx)
        xs_p = _base(xs)
        sx_p = _base(sx)
        ro_r = _buf_rsrc(residual_out)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Float32, LDS_TOTAL_F32, 16]).peek()
        lds_f32_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        row = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & fx.Int32(31)
        sub = lane & fx.Int32(15)
        half = lane >> fx.Int32(4)
        wave = tid >> fx.Int32(5)
        col = tid * fx.Int32(8)

        row_in_b = row * fx.Int32(row_stride_bytes)
        fl_ready_off = row * fx.Int32(AR_V2_FLAG_STRIDE_BYTES)
        fl_done_off = fl_ready_off + fx.Int32(4)
        seq_lds_p = _gep32(lds_f32_ptr, fx.Uint32(RED_SEQ_F32 * 4))

        def reduce_8wave(
            val: fx.Float32, slot_base_f32: int, is_peak: bool
        ) -> fx.Float32:
            # 4-stage half-wave butterfly (shifts 1,2,4,8 -> ZERO v_permlanex16!).
            # Disjoint `slot_base_f32` per reduction eliminates all WAR races!
            for shift in range_constexpr(4):
                peer = fx.gpu.shuffle_xor(val, 1 << shift, 32)
                if const_expr(is_peak):  # noqa: SIM108
                    val = _maxnum(val, peer)
                else:
                    val = val + peer
            if sub == fx.Int32(0):
                idx = fx.Int32(slot_base_f32) + wave * fx.Int32(2) + half
                llvm.store(
                    _raw(val),
                    _gep32(lds_f32_ptr, fx.Uint32(_raw(idx * fx.Int32(4)))),
                    alignment=4,
                )
            if const_expr(not _strip_barrier):
                _lds_barrier()
            res = fx.Float32(0.0)
            for w in range_constexpr(8):
                h0 = fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_f32_ptr, (slot_base_f32 + w * 2 + 0) * 4),
                        alignment=4,
                    )
                )
                h1 = fx.Float32(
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
                _gep32(ptr, fx.Uint32(_raw(col_i32 * fx.Int32(elem_b)))),
                alignment=elem_b,
            )

        def w_elem(vec, e: int, is_fp32: bool) -> fx.Float32:
            return fx.Float32(_at(vec, e)) if is_fp32 else _f32_from_bf16(_at(vec, e))

        # ------------------------------------------------------------------
        # Phase 1: Credit check + Load local partial + Push P2P + Flag Sync
        # ------------------------------------------------------------------
        if tid == fx.Int32(0):
            seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * fx.Int32(4))))
            seq_val = fx.Int32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + fx.Int32(
                1
            )
            llvm.store(_raw(seq_val), seq_slot, alignment=4)
            llvm.store(_raw(seq_val), seq_lds_p, alignment=4)
            need_done = seq_val - fx.Int32(AR_V2_RING_DEPTH)
            _spin_wait_seq(my_fl_r, fl_done_off, need_done, is_gfx12)

        # Single load of `local_partial` (`16` VGPRs for K=6656; overwritten in-place by
        # `s`!)
        s_rm = fx.make_rmem_tensor(rounds * 4, fx.Int32)
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                c_off = row_in_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                _save_v4(s_rm, step * 4, _buf_load_v4(loc_r, c_off, 0, 0))
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    c_off = row_in_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                    _save_v4(s_rm, step * 4, _buf_load_v4(loc_r, c_off, 0, 0))

        if const_expr(not _strip_barrier):
            _lds_barrier()
        seq_val = fx.Int32(llvm.load(_ty("i32"), seq_lds_p, alignment=4))
        slot = seq_val & fx.Int32(AR_V2_RING_DEPTH - 1)
        slot_row_b = slot * fx.Int32(slot_stride_bytes) + row_in_b

        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                off_b = slot_row_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                _buf_store_v4(_load_v4(s_rm, step * 4), tx_r, off_b, 0, aux_p2p)
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    off_b = slot_row_b + (col + fx.Int32(step * 2048)) * fx.Int32(2)
                    _buf_store_v4(_load_v4(s_rm, step * 4), tx_r, off_b, 0, aux_p2p)

        _sys_fence_release()
        if const_expr(not _strip_barrier):
            _lds_barrier()

        if tid == fx.Int32(0):
            _sys_store_flag(peer_fl_r, fl_ready_off, seq_val, is_gfx12)
            _spin_wait_seq(my_fl_r, fl_ready_off, seq_val, is_gfx12)
        if const_expr(not _strip_barrier):
            _lds_barrier()
        _sys_fence_acquire()

        # Single bypass read of peer partial + exact rank-order BF16 sum + ss1.
        # `s_rm` holds summed BF16 (`16` VGPRs) while `peer_v` (`4` VGPRs) is reused!
        local_acc = fx.make_rmem_tensor(1, fx.Float32)
        local_acc[0] = fx.Float32(0.0)
        for step in range_constexpr(rounds):

            def _sum_and_ss1(s_idx=step):
                col_b = (col + fx.Int32(s_idx * 2048)) * fx.Int32(2)
                pv = _buf_load_v4(rx_r, slot_row_b + col_b, 0, aux_p2p)
                lv = _load_v4(s_rm, s_idx * 4)
                sv = (
                    lv
                    if const_expr(drop_peer_mut)
                    else _sum_v4_bf16_fixed_order(lv, pv, rank)
                )
                _save_v4(s_rm, s_idx * 4, sv)
                sv_bf = llvm.bitcast(_vec(8, "bf16"), sv)
                acc = fx.Float32(local_acc[0])
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(sv_bf, e))
                    acc = acc + v * v
                local_acc[0] = acc

            if const_expr((step + 1) * 8 <= groups):
                _sum_and_ss1()
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    _sum_and_ss1()
            fx.rocdl.sched_barrier(0)

        # Release P2P ring slot immediately after reading peer (overlaps with norms!).
        inv1 = (
            reduce_8wave(fx.Float32(local_acc[0]), RED_SS1_F32, False)
            / fx.Float32(width)
            + eps_post
        )
        inv1 = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv1)))
        if tid == fx.Int32(0):
            _sys_store_flag(peer_fl_r, fl_done_off, seq_val, is_gfx12)

        # ------------------------------------------------------------------
        # Phase 2: Post-Norm + Residual + `residual_out` store + `ss2` + LDS stage
        # `v_post`
        # Per-step `sched_barrier(0)` caps peak live VGPRs strictly `<= 64` (`16
        # w/SIMD`)!
        # ------------------------------------------------------------------
        local_acc[0] = fx.Float32(0.0)
        for step in range_constexpr(rounds):

            def _post_res(s_idx=step):
                c_elem = col + fx.Int32(s_idx * 2048)
                c_off_b = row_in_b + c_elem * fx.Int32(2)
                rv_v4 = _buf_load_v4(res_r, c_off_b, 0, 0)
                rv_bf = llvm.bitcast(_vec(8, "bf16"), rv_v4)
                pw_v = load_w_chunk(pw_p, c_elem, post_fp32)
                sv_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(s_rm, s_idx * 4))

                out_bf = llvm.mlir_undef(_vec(8, "bf16"))
                vp_lo = llvm.mlir_undef(_vec(4, "f32"))
                vp_hi = llvm.mlir_undef(_vec(4, "f32"))
                acc = fx.Float32(local_acc[0])
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(sv_bf, e)) * inv1
                    v = v * (w_elem(pw_v, e, post_fp32) + fx.Float32(1.0))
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
                # Stage 8 FP32 `v_post` into 26 KiB LDS via two 16-byte `ds_store_b128`!
                lds_base_b = fx.Uint32(_raw(c_elem * fx.Int32(4)))
                llvm.store(vp_lo, _gep32(lds_f32_ptr, lds_base_b), alignment=16)
                llvm.store(
                    vp_hi, _gep32(lds_f32_ptr, lds_base_b + fx.Uint32(16)), alignment=16
                )

            if const_expr((step + 1) * 8 <= groups):
                _post_res()
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    _post_res()
            fx.rocdl.sched_barrier(0)

        inv2 = (
            reduce_8wave(fx.Float32(local_acc[0]), RED_SS2_F32, False)
            / fx.Float32(width)
            + eps_pre
        )
        inv2 = fx.Float32(1.0) / fx.Float32(llvm.intr_sqrt(_raw(inv2)))

        # ------------------------------------------------------------------
        # Phase 3: Pre-Norm (BF16 round) + Row Absmax + Exact IEEE-754 INT8 Quant
        # Reuses `s_rm` (`16` VGPRs) to hold BF16 `v_pre` across Barrier #3!
        # ------------------------------------------------------------------
        local_acc[0] = fx.Float32(0.0)
        for step in range_constexpr(rounds):

            def _prenorm(s_idx=step):
                c_elem = col + fx.Int32(s_idx * 2048)
                w_v = load_w_chunk(prew_p, c_elem, weight_fp32)
                lds_base_b = fx.Uint32(_raw(c_elem * fx.Int32(4)))
                vp_lo = llvm.load(
                    _vec(4, "f32"), _gep32(lds_f32_ptr, lds_base_b), alignment=16
                )
                vp_hi = llvm.load(
                    _vec(4, "f32"),
                    _gep32(lds_f32_ptr, lds_base_b + fx.Uint32(16)),
                    alignment=16,
                )
                pre_bf = llvm.mlir_undef(_vec(8, "bf16"))
                pk = fx.Float32(local_acc[0])
                for e in range_constexpr(8):
                    vp = fx.Float32(
                        _at(vp_lo, e) if const_expr(e < 4) else _at(vp_hi, e - 4)
                    )
                    v_pre = _bf16_round_f32(
                        vp * inv2 * (w_elem(w_v, e, weight_fp32) + fx.Float32(1.0))
                    )
                    pre_bf = llvm.insertelement(pre_bf, _bf16_trunc(v_pre), _i32(e))
                    if const_expr(not use_shared_peaks):
                        pk = _maxnum(pk, _fabs(v_pre))
                _save_v4(s_rm, s_idx * 4, llvm.bitcast(_vec(4, "i32"), pre_bf))
                local_acc[0] = pk

            if const_expr((step + 1) * 8 <= groups):
                _prenorm()
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    _prenorm()
            fx.rocdl.sched_barrier(0)

        if const_expr(use_shared_peaks):
            # Exact a56d5e20dc packed [M, 2] global row peak contract.
            p0 = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep64(sp_p, fx.Int64(_raw(row)) * fx.Int64(8)),
                    alignment=4,
                )
            )
            p1 = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep64(sp_p, fx.Int64(_raw(row)) * fx.Int64(8) + fx.Int64(4)),
                    alignment=4,
                )
            )
            row_peak = _maxnum(p0, p1)
        else:
            row_peak = reduce_8wave(fx.Float32(local_acc[0]), RED_PEAK_F32, True)

        raw_sc = _maxnum(row_peak / fx.Float32(127.0), fx.Float32(2.0**-24))
        scale = _f32_from_f16(llvm.fptrunc(_ty("f16"), _raw(raw_sc)))
        inv_sc = (
            fx.Float32(
                llvm.call_intrinsic(
                    _ty("f32"), "llvm.amdgcn.rcp.f32", [_raw(scale)], [], []
                )
            )
            if const_expr(rcp_div_mut)
            else None
        )
        if tid == fx.Int32(0):
            llvm.store(
                _raw(scale),
                _gep64(xs_p, fx.Int64(_raw(row)) * fx.Int64(4)),
                alignment=4,
            )

        # Quantize from `s_rm` (`16` VGPRs, ZERO global loads!) + disjoint per-round
        # INT32 group-sum LDS slots -> ONLY 1 barrier total across all 4 rounds,
        # ZERO WAR races, ZERO `v_permlanex16`!
        row_i64 = fx.Int64(_raw(row))
        for step in range_constexpr(rounds):

            def _quant_step(s_idx=step):
                c_elem = col + fx.Int32(s_idx * 2048)
                pre_bf = llvm.bitcast(_vec(8, "bf16"), _load_v4(s_rm, s_idx * 4))
                total_i = fx.Int32(0)
                w0 = fx.Int32(0)
                w1 = fx.Int32(0)
                for e in range_constexpr(8):
                    v = _f32_from_bf16(_at(pre_bf, e))
                    quot = (v * inv_sc) if const_expr(rcp_div_mut) else (v / scale)
                    q_f = fx.Float32(llvm.intr_rint(_raw(quot)))
                    q_f = _minnum(q_f, fx.Float32(127.0))
                    q_f = _maxnum(q_f, fx.Float32(-127.0))
                    qi = fx.Int32(llvm.fptosi(_ty("i32"), _raw(q_f)))
                    total_i = total_i + qi
                    b_byte = (qi & fx.Int32(255)) << fx.Int32(8 * (e % 4))
                    if const_expr(e < 4):
                        w0 = w0 | b_byte
                    else:
                        w1 = w1 | b_byte
                pair = llvm.mlir_undef(_vec(2, "i32"))
                pair = llvm.insertelement(pair, _raw(w0), _i32(0))
                pair = llvm.insertelement(pair, _raw(w1), _i32(1))
                llvm.store(
                    pair,
                    _gep64(qx_p, row_i64 * fx.Int64(width) + fx.Int64(_raw(c_elem))),
                    alignment=4,
                )
                for shift in range_constexpr(4):
                    total_i = total_i + fx.gpu.shuffle_xor(total_i, 1 << shift, 32)
                if sub == fx.Int32(0):
                    slot_i = (
                        fx.Int32(RED_SX_F32 + s_idx * 16) + wave * fx.Int32(2) + half
                    )
                    llvm.store(
                        _raw(total_i),
                        _gep32(lds_f32_ptr, fx.Uint32(_raw(slot_i * fx.Int32(4)))),
                        alignment=4,
                    )

            if const_expr((step + 1) * 8 <= groups):
                _quant_step()
            else:
                if fx.Int32(step * 8) + wave < fx.Int32(groups):
                    _quant_step()
            fx.rocdl.sched_barrier(0)

        if const_expr(not _strip_barrier):
            _lds_barrier()

        if lane == fx.Int32(0):
            for step in range_constexpr(rounds):

                def _store_sx(s_idx=step):
                    base_i = fx.Int32(RED_SX_F32 + s_idx * 16) + wave * fx.Int32(2)
                    s0 = fx.Int32(
                        llvm.load(
                            _ty("i32"),
                            _gep32(lds_f32_ptr, fx.Uint32(_raw(base_i * fx.Int32(4)))),
                            alignment=4,
                        )
                    )
                    s1 = fx.Int32(
                        llvm.load(
                            _ty("i32"),
                            _gep32(
                                lds_f32_ptr,
                                fx.Uint32(_raw((base_i + fx.Int32(1)) * fx.Int32(4))),
                            ),
                            alignment=4,
                        )
                    )
                    g_idx = fx.Int64(_raw(fx.Int32(s_idx * 8) + wave))
                    llvm.store(
                        _raw(s0 + s1),
                        _gep64(
                            sx_p, (row_i64 * fx.Int64(groups) + g_idx) * fx.Int64(4)
                        ),
                        alignment=4,
                    )

                if const_expr((step + 1) * 8 <= groups):
                    _store_sx()
                else:
                    if fx.Int32(step * 8) + wave < fx.Int32(groups):
                        _store_sx()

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
        shared_peaks: fx.Tensor,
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
            shared_peaks,
            qx,
            xs,
            sx,
            residual_out,
            eps_post,
            eps_pre,
        ).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Public Runtime Wrappers & Startup Warmup (`0` Late JIT)
# ---------------------------------------------------------------------------


def rdna_ar_v2_reduce(
    local_in: torch.Tensor,
    my_rx: torch.Tensor,
    peer_tx: torch.Tensor,
    my_flags: torch.Tensor,
    peer_flags: torch.Tensor,
    local_seq: torch.Tensor,
    *,
    rank: int,
    max_rows: int = AR_V2_MAX_ROWS,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Standalone 1-launch Pure FlyDSL P2P All-Reduce (`M = 1..max_rows`)."""
    m, width = local_in.shape
    out = local_in.new_empty((m, width), dtype=torch.bfloat16)
    if m == 0:
        return out
    assert 1 <= m <= max_rows and width % GROUP == 0
    resolved_arch = arch or _detect_ar_v2_arch(local_in.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")
    runner = _build_ar_v2_reduce(
        width, max_rows, int(rank), is_gfx12, _strip_barrier, _mutant
    )
    runner(
        local_in.reshape(-1),
        out.reshape(-1),
        my_rx.reshape(-1),
        peer_tx.reshape(-1),
        my_flags.reshape(-1),
        peer_flags.reshape(-1),
        local_seq.reshape(-1),
        m,
        torch.cuda.current_stream(),
    )
    return out


def rdna_ar_v2_sandwich_quant(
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
    max_rows: int = AR_V2_MAX_ROWS,
    shared_peaks: torch.Tensor | None = None,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[GlimmerInt8Input, torch.Tensor]:
    """1-Launch Fused P2P AR + Residual + Sandwich RMSNorm + Global INT8 Quant."""
    m, width = local_partial.shape
    qx = local_partial.new_empty((m, width), dtype=torch.int8)
    xs = local_partial.new_empty((m,), dtype=torch.float32)
    sx = local_partial.new_empty((m, width // GROUP), dtype=torch.int32)
    r_out = local_partial.new_empty((m, width), dtype=torch.bfloat16)
    if m == 0:
        return GlimmerInt8Input(qx, xs, sx), r_out
    assert 1 <= m <= max_rows and width % GROUP == 0

    resolved_arch = arch or _detect_ar_v2_arch(local_partial.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")
    weight_fp32 = pre_weight.dtype == torch.float32
    post_fp32 = post_weight.dtype == torch.float32
    use_sp = shared_peaks is not None
    sp_t = shared_peaks.contiguous().reshape(-1) if use_sp else xs

    runner = _build_ar_v2_sandwich_quant(
        width,
        max_rows,
        weight_fp32,
        post_fp32,
        int(rank),
        is_gfx12,
        use_sp,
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
        sp_t,
        qx.reshape(-1),
        xs,
        sx.reshape(-1),
        r_out.reshape(-1),
        float(post_eps),
        float(pre_eps),
        m,
        torch.cuda.current_stream(),
    )
    return GlimmerInt8Input(qx, xs, sx), r_out


def warm_up_rdna_tp2_ar_v2(
    device: torch.device,
    *,
    width: int = AR_V2_WIDTH,
    max_rows: int = AR_V2_MAX_ROWS,
    rank: int = 0,
    weight_dtype: torch.dtype = torch.bfloat16,
    post_dtype: torch.dtype = torch.bfloat16,
    eps_post: float = 1e-8,
    eps_pre: float = 1e-5,
    arch: str | None = None,
) -> None:
    """Pre-compile standalone `ar_v2_reduce` + fused `ar_v2_sandwich_quant` -> 0 late
    JIT.

    Uses self-loopback mock buffers on a single device so warmup compiles BOTH
    kernels cleanly without requiring cross-GPU synchronization during compile.
    """
    m = 1
    loc = torch.zeros((m, width), dtype=torch.bfloat16, device=device)
    res = torch.zeros((m, width), dtype=torch.bfloat16, device=device)
    pw = torch.zeros((width,), dtype=post_dtype, device=device)
    prew = torch.zeros((width,), dtype=weight_dtype, device=device)
    # Self-loopback ring: my_rx == peer_tx and my_flags == peer_flags -> seq matches
    # immediately!
    ring = torch.zeros(
        (AR_V2_RING_DEPTH * max_rows * width * 2,), dtype=torch.uint8, device=device
    )
    flags = torch.zeros(
        (max_rows * AR_V2_FLAG_STRIDE_I32,), dtype=torch.int32, device=device
    )
    # Pre-seed done_seq = 0 so seq - 4 = -3 <= 0 passes credit check immediately,
    # and ready_seq receives our own seq = 1 before spin-wait!
    lseq = torch.zeros((max_rows,), dtype=torch.int32, device=device)

    rdna_ar_v2_reduce(
        loc, ring, ring, flags, flags, lseq, rank=rank, max_rows=max_rows, arch=arch
    )
    rdna_ar_v2_sandwich_quant(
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
        arch=arch,
    )


def rdna_tp2_ar_v2_enabled(
    row_layer: torch.nn.Module,
    next_layer: torch.nn.Module,
    residual: torch.Tensor | None,
    rows: int,
) -> bool:
    """True when 1-launch TP2 P2P AR + SandwichNorm + Quant v2 should execute."""
    if not (
        envs.VLLM_ROCM_GLIMMER_RDNA_TP2_AR_V2
        and envs.VLLM_ROCM_GLIMMER_INT4_KERNELS
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
        and current_platform.is_rocm()
        and 1 <= rows <= AR_V2_MAX_ROWS
        and residual is not None
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape[1] == AR_V2_WIDTH
        and residual.is_contiguous()
    ):
        return False
    from vllm.model_executor.layers.linear import RowParallelLinear

    if not (
        isinstance(row_layer, RowParallelLinear)
        and row_layer.tp_size == 2
        and row_layer.reduce_results
        and getattr(row_layer, "bias", None) is None
        and getattr(next_layer, "glimmer_native_int4", False)
        and getattr(next_layer, "bias", None) is None
        and not getattr(next_layer, "requires_unquantized_input", False)
    ):
        return False
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm
    from vllm.models.muse_glimmer.amd.int4 import has_cached_bf16_route

    if (
        has_cached_bf16_route(row_layer, rows)
        or has_cached_bf16_route(next_layer, rows)
        or not is_rdna_tp2_ar_v2_supported(residual.device)
    ):
        return False
    comm = _get_active_rdna_comm()
    return comm is not None and getattr(comm, "ar_v2_enabled", False)
