# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL 0.5.5 1-Launch TP2 P2P Fused Shared-Scale Quantizers
(`gfx1201` 2x R9700 & `gfx1100` 2x 7900 XTX).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR=1` (default OFF).

Eliminates ALL 104 `gather_bytes<32, 1>` peak-exchange launches AND 104
accompanying peak-reduce / double-pass gate launches per decode round
(**-208 launches/round**, -20% of total launches across 52 target layers!)
using a dedicated 32 KiB 4-slot x 128-row x 64B-sector-isolated P2P IPC ring
carrying single-QWORD packed `(f32_bits(local_peak), seq)` packets:

  - ZERO `atomicInc` ticket/done contention.
  - ZERO SipHash checksum / double-read verification.
  - ZERO `done_seq` credit-wait or release traffic (4-slot ring on an in-order
    HIP stream makes slot reuse impossible while peer is still reading `seq`).
  - ZERO `global_wb` / spin-loop `global_inv` cache thrashing (`buffer_store_b64`
    / `buffer_load_b64` with `TH_BYPASS scope:SCOPE_SYS` on `gfx1201` and
    `glc slc dlc` on uncached IPC pages on `gfx1100`).
  - 100% pure native FlyDSL 0.5.5 Wave32 (`0` HIP C++, `0` Triton, `0` inline
    asm, `0` spills, `functools.partial(_run_compiled, launch)` -> `0` late JIT).

Two complementary 1-launch kernels (`1 <= M <= 128`, 100% HIP-graph replayable):

1. `glimmer_rdna_tp2_p2p_gate_quant` (`grid=(M,)`, `block=(256,)`, `<= 44` VGPRs):
   - Replaces the 3-launch Cluster A (`gate_quant_peak` + `gather_bytes` +
     `gate_quant_qpeak`, 52x/round before `o_proj`, `K=2048`) with 1 single
     1-pass kernel.
   - Reads `attn_output` and strided `gate` ONCE, computes `a * sigmoid(g)` ONCE,
     holds packed BF16 values in 4 VGPRs across the inline 8-byte P2P peak
     exchange, and quantizes directly from VGPRs (`diff_bytes == 0` vs
     3-launch incumbent on BOTH ranks!).

2. `glimmer_rdna_tp2_p2p_reduce_peak_quant` (`grid=(M,)`, `block=(512,)` for
   `M <= 64` and `block=(256,)` for `65 <= M <= 128`, `<= 48` VGPRs):
   - Replaces the 3-launch Cluster B (`reduce_row_peaks` + `gather_bytes` +
     `peak_act_quant`, 52x/round before `down_proj`, `K=9984`) with 1 single
     overlapped kernel.
   - Wave 0 reduces `[M, T]` `tile_peaks` -> `local_peak` and IMMEDIATELY fires
     the 8-byte `(peak_bits, seq)` P2P store; all 512/256 threads IMMEDIATELY
     stream `h_out[row, :]` into VGPRs IN PARALLEL with the PCIe P2P flight
     time; lane 0 polls `my_rx`, broadcasts `scale` via 16B LDS (1 barrier),
     and every thread quantizes VGPR-resident `h_out` with ZERO post-barrier
     HBM reads (`diff_bytes == 0` vs 3-launch incumbent on BOTH ranks!).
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
SCALE_P2P_MAX_ROWS = 128
SCALE_P2P_RING_DEPTH = 4
# 64 B per (slot, row) entry avoids any cross-row sector/cacheline sharing.
SCALE_P2P_ENTRY_BYTES = 64
SCALE_P2P_SLOT_STRIDE_BYTES = SCALE_P2P_MAX_ROWS * SCALE_P2P_ENTRY_BYTES
SCALE_P2P_RING_BYTES = SCALE_P2P_RING_DEPTH * SCALE_P2P_SLOT_STRIDE_BYTES
_NEG_LOG2E = -1.4426950408889634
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


def _detect_scale_p2p_arch(device: torch.device | None = None) -> str | None:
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


def is_rdna_tp2_fused_scale_supported(device: torch.device | None = None) -> bool:
    return _has_flydsl() and _detect_scale_p2p_arch(device) is not None


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 MLIR / LLVM Helpers (0 inline asm, sMax <= 128)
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


def _pack_bf16_dword(a: fx.Float32, b: fx.Float32) -> fx.Int32:
    b0 = llvm.bitcast(_ty("i16"), _bf16_trunc(a))
    b1 = llvm.bitcast(_ty("i16"), _bf16_trunc(b))
    lo = fx.Int32(llvm.zext(_ty("i32"), b0))
    hi = fx.Int32(llvm.zext(_ty("i32"), b1))
    return lo | (hi << fx.Int32(16))


def _unpack_bf16_dword(word_i32: fx.Int32) -> tuple[fx.Float32, fx.Float32]:
    lo = (word_i32 << fx.Int32(16)).bitcast(fx.Float32)
    hi = (word_i32 & fx.Int32(-65536)).bitcast(fx.Float32)
    return lo, hi


def _maxnum(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_maxnum(_raw(a), _raw(b)))


def _minnum(a: fx.Float32, b: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_minnum(_raw(a), _raw(b)))


def _fabs(a: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_fabs(_raw(a)))


def _exp2_f32(a: fx.Float32) -> fx.Float32:
    return fx.Float32(fx.rocdl.exp2(_ty("f32"), _raw(a)))


def _exact_scale_from_peak(peak: fx.Float32) -> fx.Float32:
    raw = _maxnum(peak / fx.Float32(127.0), fx.Float32(2.0**-24))
    return _f32_from_f16(llvm.fptrunc(_ty("f16"), _raw(raw)))


def _exact_quantize_code(
    v: fx.Float32,
    scale: fx.Float32,
    inv_scale: fx.Float32 | None = None,
    *,
    use_rcp_mutant: bool = False,
) -> fx.Int32:
    if const_expr(use_rcp_mutant):
        assert inv_scale is not None
        quot = v * inv_scale
    else:
        quot = v / scale
    q_rnd = fx.Float32(llvm.intr_rint(_raw(quot)))
    q_clamped = _maxnum(_minnum(q_rnd, fx.Float32(127.0)), fx.Float32(-127.0))
    return fx.Int32(llvm.fptosi(_ty("i32"), _raw(q_clamped)))


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _p2p_aux(is_gfx12: bool) -> int:
    """System-scope cache-bypass aux policy for coherent PCIe P2P ops.

    - `gfx1201`: TH=3 (BYPASS) | SCOPE=3 (SCOPE_SYS << 3) = 27.
    - `gfx1100`: GLC(1) | SLC(2) | DLC(4) = 7 (`glc slc dlc`, on uncached IPC).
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


def _buf_load_v2(rsrc, voff, soff=0, aux: int = 0):
    return llvm.call_intrinsic(
        _vec(2, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [rsrc, _raw(voff), _raw(fx.Int32(soff)), _i32(aux)],
        [],
        [],
    )


def _buf_store_v2(vec2, rsrc, voff, soff=0, aux: int = 0):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
        [vec2, rsrc, _raw(voff), _raw(fx.Int32(soff)), _i32(aux)],
        [],
        [],
    )


def _s_sleep_1():
    llvm.call_intrinsic(None, "llvm.amdgcn.s.sleep", [_i32(1)], [], [])


def _push_packed_peak(
    tx_rsrc, byte_off: fx.Int32, peak_f32: fx.Float32, seq_i32: fx.Int32, is_gfx12: bool
):
    """Single 8-byte aligned P2P store of `(f32_bits(peak), seq)` bypassing caches."""
    aux = _p2p_aux(is_gfx12)
    peak_bits = llvm.bitcast(_ty("i32"), _raw(peak_f32))
    pkt = llvm.mlir_undef(_vec(2, "i32"))
    pkt = llvm.insertelement(pkt, peak_bits, _i32(0))
    pkt = llvm.insertelement(pkt, _raw(seq_i32), _i32(1))
    _buf_store_v2(pkt, tx_rsrc, byte_off, 0, aux)
    # Prevent compiler from sinking the peer store past subsequent loads / spin loop.
    fx.rocdl.sched_barrier(0)


def _spin_wait_packed_peak(
    rx_rsrc, byte_off: fx.Int32, need_seq: fx.Int32, is_gfx12: bool
) -> fx.Float32:
    """Spin-poll single 8-byte bypass load until `got_seq == need_seq`.

    Zero `global_inv`, zero second read, zero checksum: payload and sequence
    arrive atomically in the same 64-bit naturally aligned PCIe TLP.
    """
    i32_ty = _ty("i32")
    aux = _p2p_aux(is_gfx12)
    c0 = _i32(0)
    c1 = _i32(1)
    c_lim = _i32(_SPIN_LIMIT)
    while_op = scf.WhileOp([i32_ty, i32_ty], [c0, c0])
    before = ir.Block.create_at_start(while_op.before, [i32_ty, i32_ty])
    with ir.InsertionPoint(before):
        spins = fx.Int32(before.arguments[0])
        pkt = _buf_load_v2(rx_rsrc, byte_off, 0, aux)
        p_bits = _at(pkt, 0)
        got_seq = fx.Int32(_at(pkt, 1))
        not_ready = got_seq != need_seq
        under_lim = spins < fx.Int32(c_lim)
        cond = not_ready & under_lim
        scf.ConditionOp(_raw(cond), [before.arguments[0], p_bits])
    after = ir.Block.create_at_start(while_op.after, [i32_ty, i32_ty])
    with ir.InsertionPoint(after):
        _s_sleep_1()
        nxt = fx.Int32(after.arguments[0]) + fx.Int32(c1)
        scf.YieldOp([_raw(nxt), after.arguments[1]])
    return fx.Float32(llvm.bitcast(_ty("f32"), while_op.results[1]))


def _save_v4(rmem, offset: int, vec4):
    for j in range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec4, j))


def _load_v4(rmem, offset: int):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        vec = llvm.insertelement(vec, _raw(fx.Int32(rmem[offset + j])), _i32(j))
    return vec


# ---------------------------------------------------------------------------
# Kernel 1A: 1-Launch Fused Apply-Gate + Inline P2P Peak Exchange + Exact Quant
# ---------------------------------------------------------------------------


@functools.cache
def _build_tp2_p2p_gate_quant(
    width: int,
    max_rows: int,
    rank: int,
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """1-Launch TP2 P2P Fused `apply_gate(x, gate)` + Shared-Scale INT8 Quant.

    For `K=2048` (`8` groups), `256` threads x `8` elements = `2048` (1 single
    round, ZERO loop!). Holds packed BF16 gated values in 4 VGPRs across the
    8-byte P2P peak exchange -> ZERO second HBM read, ZERO second sigmoid ALU,
    `<= 44` VGPRs (`16 w/SIMD` = 256 concurrent WGs on R9700, 384 on XTX).
    """
    assert width % GROUP == 0
    groups = width // GROUP
    rounds = (groups + 7) // 8
    slot_stride_bytes = max_rows * SCALE_P2P_ENTRY_BYTES

    arch_tag = "g12" if is_gfx12 else "g11"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_tp2_p2p_gate_quant_{arch_tag}_k{width}_r{rank}{bar_tag}{mut_tag}"

    drop_peer_mut = _mutant == "drop_peer"
    rcp_div_mut = _mutant == "rcp_div"
    drop_gate_mut = _mutant == "drop_gate"

    def _compute_gated_pair(xv, gv, p_i: int) -> tuple[fx.Float32, fx.Float32]:
        one = fx.Float32(1.0)
        neg_l2e = fx.Float32(_NEG_LOG2E)
        res = []
        for off in range_constexpr(2):
            e = 2 * p_i + off
            x_val = _f32_from_bf16(_at(xv, e))
            if const_expr(drop_gate_mut):
                res.append(x_val)
            else:
                g_val = _f32_from_bf16(_at(gv, e))
                sig = _bf16_round_f32(one / (one + _exp2_f32(g_val * neg_l2e)))
                res.append(_bf16_round_f32(x_val * sig))
        return res[0], res[1]

    @flyc.kernel(name=kname, known_block_size=[256, 1, 1])
    def _kernel(
        x: fx.Tensor,
        gate: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        local_seq: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        gate_stride: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        xp = _base(x)
        gp = _base(gate)
        rx_r = _buf_rsrc(my_rx)
        tx_r = _buf_rsrc(peer_tx)
        seq_p = _base(local_seq)
        qp = _base(qx)
        xsp = _base(xs)
        sxp = _base(sx)

        # 48 B LDS: [0..7] wave peaks (32 B), [8] global scale broadcast (4 B).
        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Float32, 12, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        row = i32(fx.block_idx.x)
        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = tid >> i32(5)
        col0 = tid * i32(8)

        vals_pk = fx.make_rmem_tensor(rounds * 4, i32)

        # Stage 1: Hoisted single-pass load of `x` and strided `gate`.
        x_raw, g_raw = [], []
        row_x_off = i64(_raw(row)) * i64(width)
        row_g_off = i64(_raw(row)) * i64(_raw(gate_stride))
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * 8 <= groups):
                c_safe = col0 + i32(step * 2048)
            else:
                valid = (i32(step * 8) + wave) < i32(groups)
                c_safe = valid.select(col0 + i32(step * 2048), i32(0))
            x_raw.append(
                llvm.load(
                    _vec(8, "bf16"),
                    _gep64(xp, (row_x_off + i64(_raw(c_safe))) * i64(2)),
                    alignment=2,
                )
            )
            g_raw.append(
                llvm.load(
                    _vec(8, "bf16"),
                    _gep64(gp, (row_g_off + i64(_raw(c_safe))) * i64(2)),
                    alignment=2,
                )
            )
        fx.rocdl.sched_barrier(0)

        # Compute `a * sigmoid(g)` ONCE, pack into `4 * rounds` VGPRs, reduce local peak.
        local_pk = fx.make_rmem_tensor(1, f32)
        local_pk[0] = f32(0.0)
        for step in range_constexpr(rounds):

            def _do_step(s=step):
                lp = f32(local_pk[0])
                for p_i in range_constexpr(4):
                    v0, v1 = _compute_gated_pair(x_raw[s], g_raw[s], p_i)
                    lp = _maxnum(lp, _fabs(v0))
                    lp = _maxnum(lp, _fabs(v1))
                    vals_pk[s * 4 + p_i] = _pack_bf16_dword(v0, v1)
                    fx.rocdl.sched_barrier(0)
                local_pk[0] = lp

            if const_expr((step + 1) * 8 <= groups):
                _do_step()
            else:
                if (i32(step * 8) + wave) < i32(groups):
                    _do_step()

        pk = f32(local_pk[0])
        for d in range_constexpr(5):
            pk = _maxnum(pk, fx.gpu.shuffle_xor(pk, 1 << d, 32))
        if lane == i32(0):
            llvm.store(
                _raw(pk),
                _gep32(lds_ptr, fx.Uint32(_raw(wave * i32(4)))),
                alignment=4,
            )
        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Stage 2: Lane 0 finishes 8-wave peak max, performs 1-QWORD P2P exchange,
        # computes exact global `scale`, writes `xs[row]` + LDS broadcast slot.
        if tid == i32(0):
            row_pk = f32(llvm.load(_ty("f32"), lds_ptr, alignment=4))
            for w in range_constexpr(1, 8):
                wpk = f32(
                    llvm.load(_ty("f32"), _gep32(lds_ptr, w * 4), alignment=4)
                )
                row_pk = _maxnum(row_pk, wpk)

            seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * i32(4))))
            seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
            llvm.store(_raw(seq_val), seq_slot, alignment=4)

            slot = seq_val & i32(SCALE_P2P_RING_DEPTH - 1)
            off_b = slot * i32(slot_stride_bytes) + row * i32(SCALE_P2P_ENTRY_BYTES)
            _push_packed_peak(tx_r, off_b, row_pk, seq_val, is_gfx12)
            peer_pk = _spin_wait_packed_peak(rx_r, off_b, seq_val, is_gfx12)

            if const_expr(drop_peer_mut):
                global_pk = row_pk
            elif const_expr(rank != 0):
                global_pk = _maxnum(peer_pk, row_pk)
            else:
                global_pk = _maxnum(row_pk, peer_pk)

            scale_v = _exact_scale_from_peak(global_pk)
            llvm.store(
                _raw(scale_v),
                _gep64(xsp, i64(_raw(row)) * i64(4)),
                alignment=4,
            )
            llvm.store(_raw(scale_v), _gep32(lds_ptr, 8 * 4), alignment=4)

        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Stage 3: Quantize VGPR-resident gated BF16 values (ZERO HBM re-reads!).
        scale = f32(llvm.load(_ty("f32"), _gep32(lds_ptr, 8 * 4), alignment=4))
        inv_scale = (
            f32(
                llvm.call_intrinsic(
                    _ty("f32"), "llvm.amdgcn.rcp.f32", [_raw(scale)], [], []
                )
            )
            if const_expr(rcp_div_mut)
            else None
        )
        row_q_byte = i64(_raw(row)) * i64(width)
        for step in range_constexpr(rounds):

            def _emit_step(s=step):
                c = col0 + i32(s * 2048)
                total = i32(0)
                w0 = i32(0)
                w1 = i32(0)
                for p_i in range_constexpr(4):
                    v0, v1 = _unpack_bf16_dword(i32(vals_pk[s * 4 + p_i]))
                    q0 = _exact_quantize_code(
                        v0, scale, inv_scale, use_rcp_mutant=rcp_div_mut
                    )
                    q1 = _exact_quantize_code(
                        v1, scale, inv_scale, use_rcp_mutant=rcp_div_mut
                    )
                    total = total + q0 + q1
                    pair16 = (q0 & i32(255)) | ((q1 & i32(255)) << i32(8))
                    if const_expr(p_i == 0):
                        w0 = pair16
                    elif const_expr(p_i == 1):
                        w0 = w0 | (pair16 << i32(16))
                    elif const_expr(p_i == 2):
                        w1 = pair16
                    else:
                        w1 = w1 | (pair16 << i32(16))
                    fx.rocdl.sched_barrier(0)
                pair = llvm.mlir_undef(_vec(2, "i32"))
                pair = llvm.insertelement(pair, _raw(w0), _i32(0))
                pair = llvm.insertelement(pair, _raw(w1), _i32(1))
                llvm.store(
                    pair,
                    _gep64(qp, row_q_byte + i64(_raw(c))),
                    alignment=4,
                )
                for d in range_constexpr(5):
                    total = total + fx.gpu.shuffle_xor(total, 1 << d, 32)
                if lane == i32(0):
                    grp = i32(s * 8) + wave
                    llvm.store(
                        _raw(total),
                        _gep64(
                            sxp,
                            (i64(_raw(row)) * i64(groups) + i64(_raw(grp))) * i64(4),
                        ),
                        alignment=4,
                    )

            if const_expr((step + 1) * 8 <= groups):
                _emit_step()
            else:
                if (i32(step * 8) + wave) < i32(groups):
                    _emit_step()

    @flyc.jit
    def launch(
        x: fx.Tensor,
        gate: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        local_seq: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        gate_stride: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            x, gate, my_rx, peer_tx, local_seq, qx, xs, sx, gate_stride
        ).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 1B: 1-Launch Overlapped Reduce-Row-Peaks + P2P Peak + Exact Quant
# ---------------------------------------------------------------------------


@functools.cache
def _build_tp2_p2p_reduce_peak_quant(
    width: int,
    threads: int,
    max_rows: int,
    rank: int,
    is_gfx12: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """1-Launch Overlapped `reduce_row_peaks` + P2P Peak Exchange + INT8 Quant.

    - `threads=512` (16 waves, `M <= 64`, 3 rounds = `12` VGPRs for `K=9984`,
      128 concurrent WGs on R9700 / 192 on XTX).
    - `threads=256` (8 waves, `65 <= M <= 128`, 5 rounds = `20` VGPRs for
      `K=9984`, 256 concurrent WGs on R9700 / 384 on XTX).
    - Wave 0 reduces dynamic `[M, T]` `tile_peaks` and fires the 8-byte P2P
      store BEFORE all `threads` stream `h_out[row, :]` into VGPRs — completely
      overlapping the `h_out` HBM/L2 load with the PCIe P2P round-trip!
    - 16 B LDS, 1 single `_lds_barrier()`, ZERO HBM reads after barrier.
    """
    assert width % GROUP == 0 and threads in (256, 512)
    groups = width // GROUP
    waves = threads // 32
    rounds = (groups + waves - 1) // waves
    row_h_bytes = width * 2
    slot_stride_bytes = max_rows * SCALE_P2P_ENTRY_BYTES

    arch_tag = "g12" if is_gfx12 else "g11"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"glimmer_tp2_p2p_red_pq_{arch_tag}_k{width}_t{threads}_r{rank}"
        f"{bar_tag}{mut_tag}"
    )

    drop_peer_mut = _mutant == "drop_peer"
    rcp_div_mut = _mutant == "rcp_div"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _kernel(
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        local_seq: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        peak_tiles: fx.Int32,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        h_r = _buf_rsrc(h_out)
        tp_p = _base(tile_peaks)
        rx_r = _buf_rsrc(my_rx)
        tx_r = _buf_rsrc(peer_tx)
        seq_p = _base(local_seq)
        qp = _base(qx)
        xsp = _base(xs)
        sxp = _base(sx)

        # 16 B LDS: single float broadcast slot for `scale`.
        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Float32, 4, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        row = i32(fx.block_idx.x)
        tid = i32(fx.thread_idx.x)
        lane = tid & i32(31)
        wave = tid >> i32(5)

        seq_rm = fx.make_rmem_tensor(1, i32)
        off_rm = fx.make_rmem_tensor(1, i32)
        lpk_rm = fx.make_rmem_tensor(1, f32)
        seq_rm[0] = i32(0)
        off_rm[0] = i32(0)
        lpk_rm[0] = f32(0.0)

        # Stage 1 & 2: Wave 0 reduces dynamic `[M, T]` tile_peaks -> local_peak,
        # and Lane 0 IMMEDIATELY pushes 8-byte `(peak_bits, seq)` onto PCIe!
        if wave == i32(0):
            lp = fx.make_rmem_tensor(1, f32)
            lp[0] = f32(0.0)
            n_iters = (peak_tiles + i32(31)) >> i32(5)
            row_tp_off = i64(_raw(row)) * i64(_raw(peak_tiles))
            for it in range(n_iters):
                idx = i32(_raw(it)) * i32(32) + lane
                if idx < peak_tiles:
                    v = f32(
                        llvm.load(
                            _ty("f32"),
                            _gep64(tp_p, (row_tp_off + i64(_raw(idx))) * i64(4)),
                            alignment=4,
                        )
                    )
                    lp[0] = _maxnum(f32(lp[0]), v)
            pk = f32(lp[0])
            for d in range_constexpr(5):
                pk = _maxnum(pk, fx.gpu.shuffle_xor(pk, 1 << d, 32))
            if lane == i32(0):
                seq_slot = _gep32(seq_p, fx.Uint32(_raw(row * i32(4))))
                seq_val = i32(llvm.load(_ty("i32"), seq_slot, alignment=4)) + i32(1)
                llvm.store(_raw(seq_val), seq_slot, alignment=4)
                slot = seq_val & i32(SCALE_P2P_RING_DEPTH - 1)
                off_b = slot * i32(slot_stride_bytes) + row * i32(
                    SCALE_P2P_ENTRY_BYTES
                )
                seq_rm[0] = seq_val
                off_rm[0] = off_b
                lpk_rm[0] = pk
                _push_packed_peak(tx_r, off_b, pk, seq_val, is_gfx12)

        # Stage 3 (OVERLAPPED WITH PCIe FLIGHT TIME!): All `threads` stream
        # `h_out[row, :]` into `4 * rounds` VGPRs while peer's 8B peak travels!
        h_rm = fx.make_rmem_tensor(rounds * 4, i32)
        row_h_b = row * i32(row_h_bytes)
        lane_b = lane * i32(16)
        for step in range_constexpr(rounds):
            if const_expr((step + 1) * waves <= groups):
                grp = i32(step * waves) + wave
                _save_v4(
                    h_rm,
                    step * 4,
                    _buf_load_v4(h_r, row_h_b + grp * i32(GROUP * 2) + lane_b, 0, 0),
                )
            else:
                grp = i32(step * waves) + wave
                if grp < i32(groups):
                    _save_v4(
                        h_rm,
                        step * 4,
                        _buf_load_v4(
                            h_r, row_h_b + grp * i32(GROUP * 2) + lane_b, 0, 0
                        ),
                    )
        fx.rocdl.sched_barrier(0)

        # Stage 4: Lane 0 polls `my_rx` for peer's peak, writes `xs[row]` + LDS.
        if tid == i32(0):
            seq_val = i32(seq_rm[0])
            off_b = i32(off_rm[0])
            row_pk = f32(lpk_rm[0])
            peer_pk = _spin_wait_packed_peak(rx_r, off_b, seq_val, is_gfx12)
            if const_expr(drop_peer_mut):
                global_pk = row_pk
            elif const_expr(rank != 0):
                global_pk = _maxnum(peer_pk, row_pk)
            else:
                global_pk = _maxnum(row_pk, peer_pk)
            scale_v = _exact_scale_from_peak(global_pk)
            llvm.store(
                _raw(scale_v),
                _gep64(xsp, i64(_raw(row)) * i64(4)),
                alignment=4,
            )
            llvm.store(_raw(scale_v), lds_ptr, alignment=4)

        if const_expr(not _strip_barrier):
            _lds_barrier()

        # Stage 5: Quantize VGPR-resident `h_out` (ZERO global loads after barrier!).
        scale = f32(llvm.load(_ty("f32"), lds_ptr, alignment=4))
        inv_scale = (
            f32(
                llvm.call_intrinsic(
                    _ty("f32"), "llvm.amdgcn.rcp.f32", [_raw(scale)], [], []
                )
            )
            if const_expr(rcp_div_mut)
            else None
        )
        row_q_byte = i64(_raw(row)) * i64(width)
        row_sx_off = i64(_raw(row)) * i64(groups)
        for step in range_constexpr(rounds):

            def _emit_step(s=step):
                grp = i32(s * waves) + wave
                hv = _load_v4(h_rm, s * 4)
                total = i32(0)
                w0 = i32(0)
                w1 = i32(0)
                for p_i in range_constexpr(4):
                    dw = i32(_at(hv, p_i))
                    v0, v1 = _unpack_bf16_dword(dw)
                    q0 = _exact_quantize_code(
                        v0, scale, inv_scale, use_rcp_mutant=rcp_div_mut
                    )
                    q1 = _exact_quantize_code(
                        v1, scale, inv_scale, use_rcp_mutant=rcp_div_mut
                    )
                    total = total + q0 + q1
                    pair16 = (q0 & i32(255)) | ((q1 & i32(255)) << i32(8))
                    if const_expr(p_i == 0):
                        w0 = pair16
                    elif const_expr(p_i == 1):
                        w0 = w0 | (pair16 << i32(16))
                    elif const_expr(p_i == 2):
                        w1 = pair16
                    else:
                        w1 = w1 | (pair16 << i32(16))
                    fx.rocdl.sched_barrier(0)
                pair = llvm.mlir_undef(_vec(2, "i32"))
                pair = llvm.insertelement(pair, _raw(w0), _i32(0))
                pair = llvm.insertelement(pair, _raw(w1), _i32(1))
                col_b = grp * i32(GROUP) + lane * i32(8)
                llvm.store(
                    pair,
                    _gep64(qp, row_q_byte + i64(_raw(col_b))),
                    alignment=4,
                )
                for d in range_constexpr(5):
                    total = total + fx.gpu.shuffle_xor(total, 1 << d, 32)
                if lane == i32(0):
                    llvm.store(
                        _raw(total),
                        _gep64(sxp, (row_sx_off + i64(_raw(grp))) * i64(4)),
                        alignment=4,
                    )

            if const_expr((step + 1) * waves <= groups):
                _emit_step()
            else:
                if (i32(step * waves) + wave) < i32(groups):
                    _emit_step()

    @flyc.jit
    def launch(
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        my_rx: fx.Tensor,
        peer_tx: fx.Tensor,
        local_seq: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        peak_tiles: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            h_out, tile_peaks, my_rx, peer_tx, local_seq, qx, xs, sx, peak_tiles
        ).launch(grid=(m, 1, 1), block=(threads, 1, 1), stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Public Runtime Wrappers, Serving Interceptors, & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def rdna_tp2_p2p_gate_quant(
    x: torch.Tensor,
    gate: torch.Tensor,
    my_rx: torch.Tensor,
    peer_tx: torch.Tensor,
    local_seq: torch.Tensor,
    *,
    rank: int,
    max_rows: int = SCALE_P2P_MAX_ROWS,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> GlimmerInt8Input:
    """1-Launch TP2 P2P Fused `apply_gate(x, gate)` + Shared-Scale INT8 Quant."""
    m, width = x.shape
    qx = x.new_empty((m, width), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, width // GROUP), dtype=torch.int32)
    if m == 0:
        return GlimmerInt8Input(qx, xs, sx)
    assert 1 <= m <= max_rows and width % GROUP == 0
    resolved_arch = arch or _detect_scale_p2p_arch(x.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")
    gate_stride = int(gate.stride(0))
    # Preserve zero-copy raw base pointers for strided `gate` views.
    x_flat = x.as_strided((max(1, m),), (1,))
    g_flat = gate.as_strided((max(1, m),), (1,))

    runner = _build_tp2_p2p_gate_quant(
        width, max_rows, int(rank), is_gfx12, _strip_barrier, _mutant
    )
    runner(
        x_flat,
        g_flat,
        my_rx.reshape(-1),
        peer_tx.reshape(-1),
        local_seq.reshape(-1),
        qx.reshape(-1),
        xs,
        sx.reshape(-1),
        gate_stride,
        int(m),
        torch.cuda.current_stream(),
    )
    return GlimmerInt8Input(qx, xs, sx)


def rdna_tp2_p2p_reduce_peak_quant(
    h_out: torch.Tensor,
    tile_peaks: torch.Tensor,
    my_rx: torch.Tensor,
    peer_tx: torch.Tensor,
    local_seq: torch.Tensor,
    *,
    rank: int,
    max_rows: int = SCALE_P2P_MAX_ROWS,
    threads: int | None = None,
    arch: str | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-Launch Overlapped `reduce_row_peaks` + P2P Peak Exchange + INT8 Quant."""
    m, width = h_out.shape
    groups = width // GROUP
    qx = h_out.new_empty((m, width), dtype=torch.int8)
    xs = h_out.new_empty((m,), dtype=torch.float32)
    sx = h_out.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return qx, xs, sx
    assert 1 <= m <= max_rows and width % GROUP == 0
    peak_tiles = int(tile_peaks.shape[1])
    assert peak_tiles >= 1
    # Co-residency safety: 512 thr (128 WGs on R9700) for M<=64, 256 thr (256 WGs)
    # for 65<=M<=128 -> >=2x co-residency margin on BOTH R9700 & 7900 XTX!
    use_threads = threads if threads is not None else (512 if m <= 64 else 256)
    resolved_arch = arch or _detect_scale_p2p_arch(h_out.device) or "gfx1201"
    is_gfx12 = resolved_arch.startswith("gfx12")

    runner = _build_tp2_p2p_reduce_peak_quant(
        width, use_threads, max_rows, int(rank), is_gfx12, _strip_barrier, _mutant
    )
    runner(
        h_out.reshape(-1),
        tile_peaks.contiguous().reshape(-1),
        my_rx.reshape(-1),
        peer_tx.reshape(-1),
        local_seq.reshape(-1),
        qx.reshape(-1),
        xs,
        sx.reshape(-1),
        peak_tiles,
        int(m),
        torch.cuda.current_stream(),
    )
    return qx, xs, sx


def try_rdna_tp2_p2p_gate_quant(
    x: torch.Tensor, gate: torch.Tensor
) -> GlimmerInt8Input | None:
    """Fast-path interceptor for `rdna_fused_gate_act_quant(parallel=True)`."""
    if not envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
        return None
    m, width = x.shape
    if (
        m <= 0
        or m > SCALE_P2P_MAX_ROWS
        or width % GROUP != 0
        or not x.is_contiguous()
        or gate.stride(-1) != 1
        or not is_rdna_tp2_fused_scale_supported(x.device)
    ):
        return None
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm

    rdna_comm = _get_active_rdna_comm()
    if rdna_comm is None or not getattr(rdna_comm, "scale_p2p_enabled", False):
        return None
    bufs = rdna_comm.scale_p2p_buffers()
    if bufs is None:
        return None
    my_rx, peer_tx, local_seq, rank, arch = bufs
    rdna_comm._record_call("scale_p2p_gate_quant")
    return rdna_tp2_p2p_gate_quant(
        x,
        gate,
        my_rx,
        peer_tx,
        local_seq,
        rank=rank,
        max_rows=SCALE_P2P_MAX_ROWS,
        arch=arch,
    )


def try_rdna_tp2_p2p_reduce_peak_quant(
    h_out: torch.Tensor, tile_peaks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fast-path interceptor for TP2 SwiGLU `reduce_row_peaks + gather + quant`."""
    if not envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
        return None
    m, width = h_out.shape
    if (
        m <= 0
        or m > SCALE_P2P_MAX_ROWS
        or width % GROUP != 0
        or not h_out.is_contiguous()
        or tile_peaks.ndim != 2
        or tile_peaks.shape[0] != m
        or tile_peaks.shape[1] < 1
        or tile_peaks.dtype != torch.float32
        or not is_rdna_tp2_fused_scale_supported(h_out.device)
    ):
        return None
    from vllm.models.muse_glimmer.amd.fuse_mlp_serving import _get_active_rdna_comm

    rdna_comm = _get_active_rdna_comm()
    if rdna_comm is None or not getattr(rdna_comm, "scale_p2p_enabled", False):
        return None
    bufs = rdna_comm.scale_p2p_buffers()
    if bufs is None:
        return None
    my_rx, peer_tx, local_seq, rank, arch = bufs
    rdna_comm._record_call("scale_p2p_reduce_peak_quant")
    return rdna_tp2_p2p_reduce_peak_quant(
        h_out,
        tile_peaks,
        my_rx,
        peer_tx,
        local_seq,
        rank=rank,
        max_rows=SCALE_P2P_MAX_ROWS,
        arch=arch,
    )


def warm_up_rdna_tp2_fused_scale(
    device: torch.device,
    *,
    gate_width: int = 2048,
    mlp_width: int = 9984,
    max_rows: int = SCALE_P2P_MAX_ROWS,
    rank: int = 0,
    arch: str | None = None,
) -> None:
    """Pre-compile BOTH TP2 fused scale-exchange kernels via self-loopback -> 0 JIT."""
    if not is_rdna_tp2_fused_scale_supported(device):
        return
    # Self-loopback ring (`my_rx == peer_tx`) resolves `got_seq == seq` in 1 load
    # with zero cross-rank sync needed during compilation.
    ring = torch.zeros(
        (SCALE_P2P_RING_DEPTH * max_rows * SCALE_P2P_ENTRY_BYTES,),
        dtype=torch.uint8,
        device=device,
    )
    lseq = torch.zeros((max_rows,), dtype=torch.int32, device=device)

    x_g = torch.zeros((1, gate_width), dtype=torch.bfloat16, device=device)
    g_g = torch.zeros((1, gate_width), dtype=torch.bfloat16, device=device)
    rdna_tp2_p2p_gate_quant(
        x_g, g_g, ring, ring, lseq, rank=rank, max_rows=max_rows, arch=arch
    )

    h_m = torch.zeros((1, mlp_width), dtype=torch.bfloat16, device=device)
    tp_m = torch.zeros((1, 4), dtype=torch.float32, device=device)
    for thr in (512, 256):
        rdna_tp2_p2p_reduce_peak_quant(
            h_m,
            tp_m,
            ring,
            ring,
            lseq,
            rank=rank,
            max_rows=max_rows,
            threads=thr,
            arch=arch,
        )
