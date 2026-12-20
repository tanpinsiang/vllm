# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native gfx1201 FP8 WMMA indexer prefill with exact stable top-2048.

Tile short contexts in cache. For long contexts, sample a threshold,
filter candidates and recompute underfilled or overflowing rows exactly.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.flydsl_kernels.rdna_stable_topk import (
    _ballot32,
    _bits_to_bin11_nonzero,
    _ctpop32,
    _mbcnt_lo,
    _ord_signed_f32_from_bits,
    _thresh_bin_lower_f32,
    _wave32_incl_scan_i32,
    top_k_per_row_prefill,
)

logger = init_logger(__name__)

_HEAD_DIM = 128
_NUM_HEADS = 4
_TOPK = 2048
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_HI16_MASK = -65536  # 0xFFFF0000
_F32_INF_BITS = 0x7F800000
_F32_NINF_BITS = -8388608  # 0xFF800000
_F32_NEG_MAX_BITS = -8388609  # 0xFF7FFFFF
_BIN_PINF = 31
_BIN_ZERO = 1024
_BIN_NINF = 2047
_CNT_PAD = 16  # 64 B per row counter -> zero cache-line false sharing


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _shrui(a, b):
    return fx.Int32(arith.shrui(fx.Int32(a).ir_value(), fx.Int32(b).ir_value()))


def _readfirstlane(val_i32):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.readfirstlane", [fx.Int32(val_i32).ir_value()], [], []
        )
    )


def _readfirstlane_i64(val_i64):
    lo = _readfirstlane((val_i64 & fx.Int64(0xFFFFFFFF)).to(fx.Int32))
    hi = _readfirstlane(((val_i64 >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)).to(fx.Int32))
    return (hi.to(fx.Int64) << fx.Int64(32)) | (lo.to(fx.Int64) & fx.Int64(0xFFFFFFFF))


def _maxnum_f32(a, b):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32,
            "llvm.maxnum.f32",
            [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
            [],
            [],
        )
    )


def _wave32_any(cond):
    return _ballot32(cond) != fx.Int32(0)


def _make_rsrc_uniform(base_i64, num_records_bytes=0x7FFFFFFF):
    u_base = _readfirstlane_i64(base_i64)
    pt = fx.PointerType.get(
        fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
    )
    view = fx.make_view(fx.inttoptr(pt, u_base), fx.make_layout((0xFFFFFFFF,), (1,)))
    bt = fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(bt))


def _raw_load_i32(rsrc, voff_bytes, soff_bytes=0, aux=0):
    i32 = ir.IntegerType.get_signless(32)
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(res)


def _raw_load_v4i32(rsrc, voff_bytes, soff_bytes=0, aux=0):
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _raw_store_i32(rsrc, voff_bytes, val_i32, soff_bytes=0, aux=0):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            fx.Int32(val_i32).ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _raw_store_v4i32(rsrc, voff_bytes, vec4, soff_bytes=0, aux=0):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _gload_i32(addr_i64, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    ty = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.load(ty, ptr, alignment=align))


def _gload_f32(addr_i64, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    return fx.Float32(llvm.load(fx.Float32.ir_type, ptr, alignment=align))


def _gload_v4i32(addr_i64, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    ty = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    return fx.Vector(llvm.load(ty, ptr, alignment=align), shape=4, dtype=fx.Int32)


def _gstore_i32(addr_i64, val_i32, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    llvm.store(fx.Int32(val_i32).ir_value(), ptr, alignment=align)


def _global_atomic_add_i32(addr_i64, val_i32):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    return fx.Int32(
        llvm.atomicrmw(
            llvm.AtomicBinOp.add,
            ptr,
            fx.Int32(val_i32).ir_value(),
            llvm.AtomicOrdering.monotonic,
        )
    )


def _f32_rtne_bf16_f32_fast(val_f32):
    """Exact 3-instruction RTNE f32 -> bf16 -> f32 for finite FP32 values."""
    bits = val_f32.bitcast(fx.Int32)
    lsb = _shrui(bits, fx.Int32(16)) & fx.Int32(1)
    rounded = (bits + fx.Int32(0x7FFF) + lsb) & fx.Int32(_HI16_MASK)
    return rounded.bitcast(fx.Float32)


def _wmma_fp8_gfx1201(a, b, c):
    """Native gfx1201 v_wmma_f32_16x16x16_fp8_fp8 (v2i32 x v2i32 + v8f32 -> v8f32)."""
    v8f32 = ir.VectorType.get([8], fx.Float32.ir_type)
    res = llvm.call_intrinsic(
        v8f32,
        "llvm.amdgcn.wmma.f32.16x16x16.fp8.fp8.v8f32.v2i32",
        [a.ir_value(), b.ir_value(), c.ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=8, dtype=fx.Float32)


def _split_k32_to_wmma_pair_gfx1201(v4, half):
    """Split 16B per-half K load into two 16x16x16 FP8 WMMA B operands (2 shuffles)."""
    p0, p1, p2, p3 = v4[0], v4[1], v4[2], v4[3]
    is_h0 = half == fx.Int32(0)
    sa = is_h0.select(p2, p0).shuffle_xor(16, 32)
    sb = is_h0.select(p3, p1).shuffle_xor(16, 32)
    kb0 = fx.Vector.from_elements(
        [is_h0.select(p0, sa), is_h0.select(p1, sb)], fx.Int32
    )
    kb1 = fx.Vector.from_elements(
        [is_h0.select(sa, p2), is_h0.select(sb, p3)], fx.Int32
    )
    return kb0, kb1


def _reduce_4heads_same_lane(v, base, sc, w0, w1, w2, w3, zero_f, head_sum_mode: int):
    """Zero-shuffle 4-head ReLU + weight + sum matching Triton's exact FP32 rounding."""
    d0 = _f32_rtne_bf16_f32_fast(v[base + 0]) * sc
    d1 = _f32_rtne_bf16_f32_fast(v[base + 1]) * sc
    d2 = _f32_rtne_bf16_f32_fast(v[base + 2]) * sc
    d3 = _f32_rtne_bf16_f32_fast(v[base + 3]) * sc
    m0 = _maxnum_f32(d0, zero_f)
    m1 = _maxnum_f32(d1, zero_f)
    m2 = _maxnum_f32(d2, zero_f)
    m3 = _maxnum_f32(d3, zero_f)
    if const_expr(head_sum_mode == 0):
        # (h0 + h1) + (h2 + h3) with FMA (matches Triton contiguous tree reduce)
        s01 = fx.Float32(fmath.fma(m1.ir_value(), w1.ir_value(), (m0 * w0).ir_value()))
        s23 = fx.Float32(fmath.fma(m3.ir_value(), w3.ir_value(), (m2 * w2).ir_value()))
        return s01 + s23
    elif const_expr(head_sum_mode == 1):
        # (h0 + h2) + (h1 + h3) with FMA
        s02 = fx.Float32(fmath.fma(m2.ir_value(), w2.ir_value(), (m0 * w0).ir_value()))
        s13 = fx.Float32(fmath.fma(m3.ir_value(), w3.ir_value(), (m1 * w1).ir_value()))
        return s02 + s13
    else:
        # Pure mul + add tree (no FMA): (h0 + h1) + (h2 + h3)
        return (m0 * w0 + m1 * w1) + (m2 * w2 + m3 * w3)


def _load_w4_lane(w_addr, q_safe, swm, swh, contig_w: bool):
    """Load 4 head weights for a single query row owned by this lane."""
    if const_expr(contig_w):
        wv = _gload_v4i32(w_addr + fx.Int64(q_safe) * fx.Int64(16), align=4)
        return (
            wv[0].bitcast(fx.Float32),
            wv[1].bitcast(fx.Float32),
            wv[2].bitcast(fx.Float32),
            wv[3].bitcast(fx.Float32),
        )
    wb = w_addr + fx.Int64(q_safe) * swm * fx.Int64(4)
    return (
        _gload_f32(wb),
        _gload_f32(wb + swh * fx.Int64(4)),
        _gload_f32(wb + swh * fx.Int64(8)),
        _gload_f32(wb + swh * fx.Int64(12)),
    )


# ---------------------------------------------------------------------------
# Kernel 1: Native FP8 WMMA Prefill Logits (Route 1 & Sample Logits)
# ---------------------------------------------------------------------------


@functools.cache
def _build_mqa_prefill_gfx1201(
    CONTIG_W: bool = True,
    TOPK_ONLY: bool = False,
    SKIP_SHORT: bool = False,
    BM_Q: int = 16,
    WN: int = 8,
    NT: int = 2,
    HEAD_SUM_MODE: int = 0,
):
    out_aux = 0
    BM_QH = BM_Q * 4
    MT = BM_QH // 16
    BN = WN * NT * 16
    THREADS = WN * 32
    ROW_DW = 34  # 32 + 2 pad -> 0 LDS bank conflicts for ds_load_b64, 0 XOR ALU
    Q_LDS_DW = BM_QH * ROW_DW
    assert Q_LDS_DW * 4 <= 32768
    Q_CHUNKS = BM_QH * 8  # 16-byte chunks (8 per 128B row)
    assert Q_CHUNKS % THREADS == 0
    Q_LD_ITERS = Q_CHUNKS // THREADS
    Q_ROWS_PER_ITER = THREADS // 8
    assert BM_Q <= 32

    @flyc.kernel
    def flydsl_fp8_mqa_prefill_gfx1201_kernel(
        q_addr: fx.Int64,
        k_addr: fx.Int64,
        sc_addr: fx.Int64,
        w_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        out_addr: fx.Int64,
        sm: fx.Int64,
        sh: fx.Int64,
        skn: fx.Int64,
        swm: fx.Int64,
        swh: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        n_strip: fx.Int32,
    ):
        shared = fx.SharedAllocator()
        smem_arr = shared.allocate(fx.Array[fx.Int32, Q_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((Q_LDS_DW,), (1,)))

        pid = fx.block_idx.x
        swz_group = fx.Int32(4)
        grp_sz = swz_group * grid_m
        gid = pid // grp_sz
        first_n = gid * swz_group
        rem_n = grid_n - first_n
        gn = (rem_n < swz_group).select(rem_n, swz_group)
        in_grp = pid - gid * grp_sz
        pid_n = first_n + (in_grp % gn)
        raw_m = in_grp // gn
        pid_m = ((gid & fx.Int32(1)) != fx.Int32(0)).select(
            grid_m - fx.Int32(1) - raw_m, raw_m
        )

        tid = fx.thread_idx.x
        wave = _readfirstlane(tid >> fx.Int32(5))
        lane = tid & fx.Int32(31)
        cc = lane & fx.Int32(15)
        half = lane >> fx.Int32(4)

        m_blk = pid_m * fx.Int32(BM_Q)
        wg_n = n_strip * fx.Int32(BN)
        n_start = pid_n * wg_n
        n_start_end = n_start + wg_n
        out_row_bytes = fx.Int64(n) * fx.Int64(4)
        out_row_b32 = n * fx.Int32(4)
        neg_inf_i32 = fx.Int32(_NEG_INF_BITS)
        neg_inf = neg_inf_i32.bitcast(fx.Float32)
        zero_f = fx.Float32(0.0)
        m_full = (m_blk + fx.Int32(BM_Q)) <= m

        # Lane (half, cc) owns rows mt*4 + half*2 + {0, 1}, column nt*16 + cc.
        voff_r0_cc = (half * fx.Int32(2)) * out_row_b32 + cc * fx.Int32(4)
        voff_r1_cc = (half * fx.Int32(2) + fx.Int32(1)) * out_row_b32 + cc * fx.Int32(4)
        mt_soff_step = fx.Int32(4) * out_row_b32

        r_chk = m_blk + lane
        in_r = (r_chk < m) & (lane < fx.Int32(BM_Q))
        r_safe = in_r.select(r_chk, fx.Int32(0))
        lv = _gload_i32(lo_addr + fx.Int64(r_safe) * fx.Int64(4))
        hv = _gload_i32(hi_addr + fx.Int64(r_safe) * fx.Int64(4))
        if const_expr(SKIP_SHORT):
            rlen_chk = fx.max(fx.min(hv, n) - fx.max(lv, fx.Int32(0)), fx.Int32(0))
            row_active = (
                in_r
                & (rlen_chk > fx.Int32(_TOPK))
                & (lv < n_start_end)
                & (hv > n_start)
            )
        else:
            row_active = in_r & (lv < n_start_end) & (hv > n_start)
        wg_active = _wave32_any(row_active)

        def output_resource(col):
            return _make_rsrc_uniform(
                out_addr + fx.Int64(m_blk) * out_row_bytes + fx.Int64(col) * fx.Int64(4)
            )

        def write_masked(n_wave_g, n_w_full):
            out_rsrc = output_resource(n_wave_g)
            if m_full & n_w_full:
                for mt in range_constexpr(MT):
                    soff_mt = fx.Int32(mt) * mt_soff_step
                    for nt in range_constexpr(NT):
                        soff = soff_mt + fx.Int32(nt * 64)
                        _raw_store_i32(out_rsrc, voff_r0_cc, neg_inf_i32, soff, out_aux)
                        _raw_store_i32(out_rsrc, voff_r1_cc, neg_inf_i32, soff, out_aux)
            else:
                for mt in range_constexpr(MT):
                    q_base = m_blk + fx.Int32(mt * 4) + half * fx.Int32(2)
                    soff_mt = fx.Int32(mt) * mt_soff_step
                    for nt in range_constexpr(NT):
                        col_loc = fx.Int32(nt * 16) + cc
                        if (n_wave_g + col_loc) < n:
                            soff = soff_mt + fx.Int32(nt * 64)
                            if q_base < m:
                                _raw_store_i32(
                                    out_rsrc, voff_r0_cc, neg_inf_i32, soff, out_aux
                                )
                            if (q_base + fx.Int32(1)) < m:
                                _raw_store_i32(
                                    out_rsrc, voff_r1_cc, neg_inf_i32, soff, out_aux
                                )

        if not wg_active:
            if const_expr(not TOPK_ONLY):
                for ns in range(n_strip):
                    n_wave_g = n_start + ns * fx.Int32(BN) + wave * fx.Int32(NT * 16)
                    if n_wave_g < n:
                        write_masked(n_wave_g, (n_wave_g + fx.Int32(NT * 16)) <= n)
        else:
            lo_min = row_active.select(lv, fx.Int32(0x7FFFFFFF))
            hi_max = row_active.select(hv, fx.Int32(0))
            lo_max = in_r.select(lv, fx.Int32(-0x7FFFFFFF))
            hi_min = in_r.select(hv, fx.Int32(0x7FFFFFFF))
            for s_sh in range_constexpr(5):
                lo_min = fx.min(lo_min, lo_min.shuffle_xor(1 << s_sh, 32))
                hi_max = fx.max(hi_max, hi_max.shuffle_xor(1 << s_sh, 32))
                lo_max = fx.max(lo_max, lo_max.shuffle_xor(1 << s_sh, 32))
                hi_min = fx.min(hi_min, hi_min.shuffle_xor(1 << s_sh, 32))
            wg_min_lo = _readfirstlane(lo_min)
            wg_max_hi = _readfirstlane(hi_max)
            wg_max_lo = _readfirstlane(lo_max)
            wg_min_hi = _readfirstlane(hi_min)

            # Cooperatively load raw FP8 Q[BM_Q, 4, 128] into padded LDS (zero decode!)
            ld_r0 = tid >> fx.Int32(3)
            ld_c0 = tid & fx.Int32(7)
            q_rsrc = _make_rsrc_uniform(q_addr + fx.Int64(m_blk) * sm)
            q_max_local = m - fx.Int32(1) - m_blk
            sm_i32 = fx.Int32(sm)
            sh_i32 = fx.Int32(sh)

            q_v4s = []
            for it in range_constexpr(Q_LD_ITERS):
                qr = ld_r0 + fx.Int32(it * Q_ROWS_PER_ITER)
                q_loc = qr >> fx.Int32(2)
                h_nat = qr & fx.Int32(3)
                q_loc_c = (q_loc <= q_max_local).select(q_loc, q_max_local)
                q_v4s.append(
                    _raw_load_v4i32(
                        q_rsrc,
                        q_loc_c * sm_i32 + h_nat * sh_i32 + ld_c0 * fx.Int32(16),
                        0,
                        0,
                    )
                )

            for it in range_constexpr(Q_LD_ITERS):
                qr = ld_r0 + fx.Int32(it * Q_ROWS_PER_ITER)
                dst_dw = qr * fx.Int32(ROW_DW) + ld_c0 * fx.Int32(4)
                v4 = q_v4s[it]
                fx.ptr_store(
                    fx.Vector.from_elements([v4[0], v4[1]], fx.Int32),
                    smem_ptr + dst_dw,
                )
                fx.ptr_store(
                    fx.Vector.from_elements([v4[2], v4[3]], fx.Int32),
                    smem_ptr + (dst_dw + fx.Int32(2)),
                )

            _lds_barrier()

            a_base_dw = cc * fx.Int32(ROW_DW) + half * fx.Int32(2)

            def load_a(mt_i, k16_i):
                off = a_base_dw + fx.Int32(mt_i * 16 * ROW_DW + k16_i * 4)
                return fx.Vector.from_elements(
                    [smem[off], smem[off + fx.Int32(1)]], fx.Int32
                )

            skn_i32 = fx.Int32(skn)

            for ns in range(n_strip):
                n_wave_g = n_start + ns * fx.Int32(BN) + wave * fx.Int32(NT * 16)
                n_wave_end = n_wave_g + fx.Int32(NT * 16)
                if n_wave_g < n:
                    n_w_full = n_wave_end <= n
                    w_active = (wg_min_lo < n_wave_end) & (wg_max_hi > n_wave_g)
                    if not w_active:
                        if const_expr(not TOPK_ONLY):
                            write_masked(n_wave_g, n_w_full)
                    else:
                        k_rsrc = _make_rsrc_uniform(k_addr + fx.Int64(n_wave_g) * skn)
                        k_max_w = n - fx.Int32(1) - n_wave_g
                        k_voffs = []
                        sc_regs = []
                        for nt in range_constexpr(NT):
                            kr = fx.Int32(nt * 16) + cc
                            kr_c = (kr <= k_max_w).select(kr, k_max_w)
                            k_voffs.append(kr_c * skn_i32 + half * fx.Int32(16))
                            col_c = (n_wave_g + kr < n).select(
                                n_wave_g + kr, n - fx.Int32(1)
                            )
                            sc_regs.append(
                                _gload_f32(sc_addr + fx.Int64(col_c) * fx.Int64(4))
                            )

                        k_raw = [None] * 4
                        k_raw[0] = [
                            _raw_load_v4i32(k_rsrc, k_voffs[nt], 0, 0)
                            for nt in range_constexpr(NT)
                        ]
                        k_raw[1] = [
                            _raw_load_v4i32(k_rsrc, k_voffs[nt], 32, 0)
                            for nt in range_constexpr(NT)
                        ]

                        accs = [
                            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                            for _ in range(MT)
                        ]
                        for mt in range_constexpr(MT):
                            for nt in range_constexpr(NT):
                                accs[mt][nt].fill(0)

                        fx.rocdl.sched_barrier(0)
                        for k32 in range_constexpr(4):
                            if const_expr(k32 + 2 < 4):
                                k_raw[k32 + 2] = [
                                    _raw_load_v4i32(
                                        k_rsrc, k_voffs[nt], (k32 + 2) * 32, 0
                                    )
                                    for nt in range_constexpr(NT)
                                ]
                            kb0_list = []
                            kb1_list = []
                            for nt in range_constexpr(NT):
                                kb0, kb1 = _split_k32_to_wmma_pair_gfx1201(
                                    k_raw[k32][nt], half
                                )
                                kb0_list.append(kb0)
                                kb1_list.append(kb1)

                            k16_0 = k32 * 2
                            k16_1 = k32 * 2 + 1
                            a_slots = [load_a(0, k16_0), load_a(1, k16_0), None]
                            fx.rocdl.sched_barrier(0)
                            for step_a in range_constexpr(2 * MT):
                                cur_s = step_a % 3
                                nxt_idx = step_a + 2
                                if const_expr(nxt_idx < 2 * MT):
                                    n_mt = nxt_idx % MT
                                    n_k16 = k16_0 if nxt_idx < MT else k16_1
                                    a_slots[nxt_idx % 3] = load_a(n_mt, n_k16)
                                cur_mt = step_a % MT
                                b_use = kb0_list if step_a < MT else kb1_list
                                for nt in range_constexpr(NT):
                                    accs[cur_mt][nt].store(
                                        _wmma_fp8_gfx1201(
                                            a_slots[cur_s],
                                            b_use[nt],
                                            accs[cur_mt][nt].load(),
                                        )
                                    )
                            fx.rocdl.sched_barrier(0)

                        tile_full = m_full & n_w_full
                        all_inside = (
                            (n_wave_g >= wg_max_lo)
                            & (n_wave_end <= wg_min_hi)
                            & tile_full
                        )
                        out_rsrc = output_resource(n_wave_g)

                        for mt in range_constexpr(MT):
                            q_r0 = m_blk + fx.Int32(mt * 4) + half * fx.Int32(2)
                            q_r1 = q_r0 + fx.Int32(1)
                            q_s0 = (q_r0 < m).select(q_r0, fx.Int32(0))
                            q_s1 = (q_r1 < m).select(q_r1, fx.Int32(0))
                            wa0, wa1, wa2, wa3 = _load_w4_lane(
                                w_addr, q_s0, swm, swh, CONTIG_W
                            )
                            wb0, wb1, wb2, wb3 = _load_w4_lane(
                                w_addr, q_s1, swm, swh, CONTIG_W
                            )
                            soff_mt = fx.Int32(mt) * mt_soff_step
                            if all_inside:
                                for nt in range_constexpr(NT):
                                    soff = soff_mt + fx.Int32(nt * 64)
                                    sc = sc_regs[nt]
                                    v = accs[mt][nt].load()
                                    val0 = _reduce_4heads_same_lane(
                                        v,
                                        0,
                                        sc,
                                        wa0,
                                        wa1,
                                        wa2,
                                        wa3,
                                        zero_f,
                                        HEAD_SUM_MODE,
                                    )
                                    val1 = _reduce_4heads_same_lane(
                                        v,
                                        4,
                                        sc,
                                        wb0,
                                        wb1,
                                        wb2,
                                        wb3,
                                        zero_f,
                                        HEAD_SUM_MODE,
                                    )
                                    _raw_store_i32(
                                        out_rsrc,
                                        voff_r0_cc,
                                        val0.bitcast(fx.Int32),
                                        soff,
                                        out_aux,
                                    )
                                    _raw_store_i32(
                                        out_rsrc,
                                        voff_r1_cc,
                                        val1.bitcast(fx.Int32),
                                        soff,
                                        out_aux,
                                    )
                            else:
                                lo0 = _gload_i32(lo_addr + fx.Int64(q_s0) * fx.Int64(4))
                                hi0 = _gload_i32(hi_addr + fx.Int64(q_s0) * fx.Int64(4))
                                lo1 = _gload_i32(lo_addr + fx.Int64(q_s1) * fx.Int64(4))
                                hi1 = _gload_i32(hi_addr + fx.Int64(q_s1) * fx.Int64(4))
                                for nt in range_constexpr(NT):
                                    col_g = n_wave_g + fx.Int32(nt * 16) + cc
                                    soff = soff_mt + fx.Int32(nt * 64)
                                    sc = sc_regs[nt]
                                    v = accs[mt][nt].load()
                                    val0 = _reduce_4heads_same_lane(
                                        v,
                                        0,
                                        sc,
                                        wa0,
                                        wa1,
                                        wa2,
                                        wa3,
                                        zero_f,
                                        HEAD_SUM_MODE,
                                    )
                                    val1 = _reduce_4heads_same_lane(
                                        v,
                                        4,
                                        sc,
                                        wb0,
                                        wb1,
                                        wb2,
                                        wb3,
                                        zero_f,
                                        HEAD_SUM_MODE,
                                    )
                                    in0 = (col_g >= lo0) & (col_g < hi0)
                                    in1 = (col_g >= lo1) & (col_g < hi1)
                                    if tile_full:
                                        if const_expr(TOPK_ONLY):
                                            if in0:
                                                _raw_store_i32(
                                                    out_rsrc,
                                                    voff_r0_cc,
                                                    val0.bitcast(fx.Int32),
                                                    soff,
                                                    out_aux,
                                                )
                                            if in1:
                                                _raw_store_i32(
                                                    out_rsrc,
                                                    voff_r1_cc,
                                                    val1.bitcast(fx.Int32),
                                                    soff,
                                                    out_aux,
                                                )
                                        else:
                                            o0 = in0.select(val0, neg_inf)
                                            o1 = in1.select(val1, neg_inf)
                                            _raw_store_i32(
                                                out_rsrc,
                                                voff_r0_cc,
                                                o0.bitcast(fx.Int32),
                                                soff,
                                                out_aux,
                                            )
                                            _raw_store_i32(
                                                out_rsrc,
                                                voff_r1_cc,
                                                o1.bitcast(fx.Int32),
                                                soff,
                                                out_aux,
                                            )
                                    elif col_g < n:
                                        if q_r0 < m:
                                            if const_expr(TOPK_ONLY):
                                                if in0:
                                                    _raw_store_i32(
                                                        out_rsrc,
                                                        voff_r0_cc,
                                                        val0.bitcast(fx.Int32),
                                                        soff,
                                                        out_aux,
                                                    )
                                            else:
                                                o0 = in0.select(val0, neg_inf)
                                                _raw_store_i32(
                                                    out_rsrc,
                                                    voff_r0_cc,
                                                    o0.bitcast(fx.Int32),
                                                    soff,
                                                    out_aux,
                                                )
                                        if q_r1 < m:
                                            if const_expr(TOPK_ONLY):
                                                if in1:
                                                    _raw_store_i32(
                                                        out_rsrc,
                                                        voff_r1_cc,
                                                        val1.bitcast(fx.Int32),
                                                        soff,
                                                        out_aux,
                                                    )
                                            else:
                                                o1 = in1.select(val1, neg_inf)
                                                _raw_store_i32(
                                                    out_rsrc,
                                                    voff_r1_cc,
                                                    o1.bitcast(fx.Int32),
                                                    soff,
                                                    out_aux,
                                                )

    @flyc.jit
    def launch(
        q_addr: fx.Int64,
        k_addr: fx.Int64,
        sc_addr: fx.Int64,
        w_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        out_addr: fx.Int64,
        sm: fx.Int64,
        sh: fx.Int64,
        skn: fx.Int64,
        swm: fx.Int64,
        swh: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        n_strip: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_fp8_mqa_prefill_gfx1201_kernel(
            q_addr,
            k_addr,
            sc_addr,
            w_addr,
            lo_addr,
            hi_addr,
            out_addr,
            sm,
            sh,
            skn,
            swm,
            swh,
            m,
            n,
            grid_m,
            grid_n,
            n_strip,
        ).launch(grid=[grid_m * grid_n, 1, 1], block=[THREADS, 1, 1], stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Block scan / histogram / bitonic sort helpers (wave32, 256 threads)
# ---------------------------------------------------------------------------


@flyc.jit
def _block_excl_scan_i32_256(val, wave_buf, wave_off, lane, wave):
    v = fx.Int32(val)
    incl = _wave32_incl_scan_i32(v, lane, 32)
    if lane == fx.Int32(31):
        wave_buf[wave_off + wave] = incl
    _lds_barrier()
    has_w = lane < fx.Int32(8)
    wv = has_w.select(wave_buf[wave_off + has_w.select(lane, fx.Int32(0))], fx.Int32(0))
    w_incl = _wave32_incl_scan_i32(wv, lane, 8)
    w_excl = w_incl - wv
    wave_prefix = fx.Int32(fx.rocdl.readlane(T.i32, w_excl, wave))
    block_total = fx.Int32(fx.rocdl.readlane(T.i32, w_incl, fx.Int32(7)))
    return wave_prefix + incl - v, block_total


@flyc.jit
def _block_excl_scan_bit_256(pred, wave_buf, wave_off, lane, wave):
    mask = _ballot32(pred)
    w_excl_lane = _mbcnt_lo(mask, 0)
    w_tot = _ctpop32(mask)
    if lane == fx.Int32(0):
        wave_buf[wave_off + wave] = w_tot
    _lds_barrier()
    has_w = lane < fx.Int32(8)
    wv = has_w.select(wave_buf[wave_off + has_w.select(lane, fx.Int32(0))], fx.Int32(0))
    w_incl = _wave32_incl_scan_i32(wv, lane, 8)
    w_excl = w_incl - wv
    wave_prefix = fx.Int32(fx.rocdl.readlane(T.i32, w_excl, wave))
    block_total = fx.Int32(fx.rocdl.readlane(T.i32, w_incl, fx.Int32(7)))
    return wave_prefix + w_excl_lane, block_total


@flyc.jit
def _find_thresh_hist_256(
    hist,
    wave_buf,
    scalars,
    tid,
    lane,
    wave,
    num_bins: fx.Constexpr[int],
    target_k,
    base_count,
):
    bpt = num_bins // 256
    b0 = tid * fx.Int32(bpt)
    vals = fx.make_rmem_tensor(bpt, fx.Int32)
    s = fx.Int32(0)
    for j in range_constexpr(bpt):
        hv = hist[b0 + fx.Int32(j)]
        vals[j] = hv
        s = s + hv
    excl, _ = _block_excl_scan_i32_256(s, wave_buf, fx.Int32(0), lane, wave)
    running = base_count + excl
    for j in range_constexpr(bpt):
        hv = vals[j]
        nxt = running + hv
        if (running < target_k) & (nxt >= target_k):
            scalars[0] = b0 + fx.Int32(j)
            scalars[1] = running
            scalars[2] = hv
        running = nxt
    _lds_barrier()
    return scalars[0], scalars[1], scalars[2]


@flyc.jit
def _bitonic_sort_2048_lds_fast(buf, tid):
    log_k = fx.Int32(1)
    while log_k <= fx.Int32(11):
        k_val = fx.Int32(1) << log_k
        log_j = log_k - fx.Int32(1)
        while log_j >= fx.Int32(0):
            j_val = fx.Int32(1) << log_j
            j_mask = j_val - fx.Int32(1)
            for p in range_constexpr(4):
                g = fx.Int32(p * 256) + tid
                ix0 = ((g >> log_j) << (log_j + fx.Int32(1))) | (g & j_mask)
                ix1 = ix0 | j_val
                a = buf[ix0]
                b = buf[ix1]
                asc = (ix0 & k_val) == fx.Int32(0)
                lo_v = fx.min(a, b)
                hi_v = fx.max(a, b)
                buf[ix0] = asc.select(lo_v, hi_v)
                buf[ix1] = asc.select(hi_v, lo_v)
            if log_j >= fx.Int32(5):
                _lds_barrier()
            log_j = log_j - fx.Int32(1)
        if log_k >= fx.Int32(5):
            _lds_barrier()
        log_k = log_k + fx.Int32(1)


# ---------------------------------------------------------------------------
# Kernel 2: Sample K-th Threshold Histogram (Route 2 V2)
# ---------------------------------------------------------------------------


@functools.cache
def _build_sample_kth_thresh_gfx1201():
    THREADS = 256

    @flyc.kernel
    def sample_kth_thresh_gfx1201(
        samp_addr: fx.Int64,
        lo_s_addr: fx.Int64,
        hi_s_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        tau_addr: fx.Int64,
        cnt_addr: fx.Int64,
        n_s: fx.Int32,
        n_full: fx.Int32,
        target_ks: fx.Int32,
    ):
        shared = fx.SharedAllocator()
        hist_arr = shared.allocate(fx.Array[fx.Int32, 2048, 16]).peek()
        hist = hist_arr.view(fx.make_layout((2048,), (1,)))
        hist_ptr = fx.get_iter(hist)
        wave_buf = (
            shared.allocate(fx.Array[fx.Int32, 64, 16])
            .peek()
            .view(fx.make_layout((64,), (1,)))
        )
        scalars = (
            shared.allocate(fx.Array[fx.Int32, 16, 16])
            .peek()
            .view(fx.make_layout((16,), (1,)))
        )

        row = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = _readfirstlane(tid >> fx.Int32(5))
        lane = tid & fx.Int32(31)

        if tid == fx.Int32(0):
            _gstore_i32(
                cnt_addr + fx.Int64(row * fx.Int32(_CNT_PAD)) * fx.Int64(4), fx.Int32(0)
            )

        lv_f = fx.max(_gload_i32(lo_addr + fx.Int64(row) * fx.Int64(4)), fx.Int32(0))
        hv_f = fx.min(_gload_i32(hi_addr + fx.Int64(row) * fx.Int64(4)), n_full)
        rlen_f = fx.max(hv_f - lv_f, fx.Int32(0))

        lv_s = fx.max(_gload_i32(lo_s_addr + fx.Int64(row) * fx.Int64(4)), fx.Int32(0))
        hv_s = fx.min(_gload_i32(hi_s_addr + fx.Int64(row) * fx.Int64(4)), n_s)
        rlen_s = fx.max(hv_s - lv_s, fx.Int32(0))

        if (rlen_f <= fx.Int32(_TOPK)) | (rlen_s <= target_ks):
            if tid == fx.Int32(0):
                t_bits = (rlen_f <= fx.Int32(_TOPK)).select(
                    fx.Int32(_F32_INF_BITS), fx.Int32(_F32_NINF_BITS)
                )
                _gstore_i32(tau_addr + fx.Int64(row) * fx.Int64(4), t_bits)
        else:
            for i in range_constexpr(8):
                hist[tid + fx.Int32(i * 256)] = fx.Int32(0)
            _lds_barrier()

            row_base = (fx.Int64(row) * fx.Int64(n_s) + fx.Int64(lv_s)) * fx.Int64(4)
            s_rsrc = _make_rsrc_uniform(samp_addr + row_base, rlen_s * fx.Int32(4))

            zero_cnt = fx.Int32(0)
            ninf_cnt = fx.Int32(0)
            full_end = (rlen_s // fx.Int32(THREADS * 4)) * fx.Int32(THREADS * 4)
            cs = fx.Int32(0)
            while cs < full_end:
                v = _raw_load_v4i32(
                    s_rsrc, (cs + tid * fx.Int32(4)) * fx.Int32(4), 0, 0
                )
                for j in range_constexpr(4):
                    bits = v[j]
                    abs_b = bits & fx.Int32(0x7FFFFFFF)
                    if abs_b == fx.Int32(0):
                        zero_cnt = zero_cnt + fx.Int32(1)
                    elif bits == fx.Int32(_F32_NINF_BITS):
                        ninf_cnt = ninf_cnt + fx.Int32(1)
                    else:
                        b = _bits_to_bin11_nonzero(bits)
                        fx.atomic_add(hist_ptr + b, fx.Int32(1), syncscope="workgroup")
                cs = cs + fx.Int32(THREADS * 4)

            it = full_end + tid
            while it < rlen_s:
                bits = _raw_load_i32(s_rsrc, it * fx.Int32(4), 0, 0)
                abs_b = bits & fx.Int32(0x7FFFFFFF)
                if abs_b == fx.Int32(0):
                    zero_cnt = zero_cnt + fx.Int32(1)
                elif bits == fx.Int32(_F32_NINF_BITS):
                    ninf_cnt = ninf_cnt + fx.Int32(1)
                else:
                    b = _bits_to_bin11_nonzero(bits)
                    fx.atomic_add(hist_ptr + b, fx.Int32(1), syncscope="workgroup")
                it = it + fx.Int32(THREADS)

            for s in range_constexpr(5):
                zero_cnt = zero_cnt + zero_cnt.shuffle_xor(1 << s, 32)
                ninf_cnt = ninf_cnt + ninf_cnt.shuffle_xor(1 << s, 32)
            if lane == fx.Int32(0):
                if zero_cnt > fx.Int32(0):
                    fx.atomic_add(
                        hist_ptr + fx.Int32(_BIN_ZERO), zero_cnt, syncscope="workgroup"
                    )
                if ninf_cnt > fx.Int32(0):
                    fx.atomic_add(
                        hist_ptr + fx.Int32(_BIN_NINF), ninf_cnt, syncscope="workgroup"
                    )
            _lds_barrier()

            t_bin, _, _ = _find_thresh_hist_256(
                hist, wave_buf, scalars, tid, lane, wave, 2048, target_ks, fx.Int32(0)
            )
            if tid == fx.Int32(0):
                t_f = _thresh_bin_lower_f32(t_bin)
                t_bits = t_f.bitcast(fx.Int32)
                t_bits = (t_bin == fx.Int32(_BIN_ZERO)).select(
                    fx.Int32(_F32_INF_BITS), t_bits
                )
                t_bits = (t_bin == fx.Int32(_BIN_NINF)).select(
                    fx.Int32(_F32_NINF_BITS), t_bits
                )
                t_bits = (t_bin <= fx.Int32(_BIN_PINF)).select(
                    fx.Int32(_F32_NEG_MAX_BITS), t_bits
                )
                _gstore_i32(tau_addr + fx.Int64(row) * fx.Int64(4), t_bits)

    @flyc.jit
    def launch(
        samp_addr: fx.Int64,
        lo_s_addr: fx.Int64,
        hi_s_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        tau_addr: fx.Int64,
        cnt_addr: fx.Int64,
        m: fx.Int32,
        n_s: fx.Int32,
        n_full: fx.Int32,
        target_ks: fx.Int32,
        stream: fx.Stream,
    ):
        sample_kth_thresh_gfx1201(
            samp_addr,
            lo_s_addr,
            hi_s_addr,
            lo_addr,
            hi_addr,
            tau_addr,
            cnt_addr,
            n_s,
            n_full,
            target_ks,
        ).launch(grid=[m, 1, 1], block=[THREADS, 1, 1], stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 3: Native FP8 WMMA Fused Threshold Filter (Route 2 V2)
# ---------------------------------------------------------------------------


@functools.cache
def _build_fused_thresh_filter_gfx1201(
    CAP: int = 4096,
    CONTIG_W: bool = True,
    BM_Q: int = 16,
    HEAD_SUM_MODE: int = 1,
    LDS_CAP: int = 128,
):
    """Filter native FP8 WMMA scores against tau[row] with LDS survivor staging.

    Stages survivors per-row in LDS (workgroup atomics, 0 global atomics inside
    the K-strip loop) and flushes once at the end of the workgroup with 1 global
    atomic per active row and coalesced burst stores (64x fewer global atomics).
    Also eliminates cross-half shuffles by admitting each half-wave's 2x16 columns
    directly via masked 16-bit ballots.
    """
    BM_QH = BM_Q * 4
    MT = BM_QH // 16
    NT = 2
    WN = 8
    BN = WN * NT * 16  # 256
    THREADS = WN * 32  # 256
    ROW_DW = 34
    Q_LDS_DW = BM_QH * ROW_DW  # 2176 dwords = 8704 B
    Q_CHUNKS = BM_QH * 8
    Q_LD_ITERS = Q_CHUNKS // THREADS
    Q_ROWS_PER_ITER = THREADS // 8
    ROW_CAP_BYTES = CAP * 4
    STAGE_DW = BM_Q * LDS_CAP  # 16 * 128 = 2048 dwords = 8192 B each (ord + idx)

    @flyc.kernel
    def flydsl_fused_thresh_filter_gfx1201(
        q_addr: fx.Int64,
        k_addr: fx.Int64,
        sc_addr: fx.Int64,
        w_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        tau_addr: fx.Int64,
        cand_ord_addr: fx.Int64,
        cand_idx_addr: fx.Int64,
        cnt_addr: fx.Int64,
        sm: fx.Int64,
        sh: fx.Int64,
        skn: fx.Int64,
        swm: fx.Int64,
        swh: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        n_strip: fx.Int32,
        swz_group: fx.Int32,
    ):
        shared = fx.SharedAllocator()
        smem_arr = shared.allocate(fx.Array[fx.Int32, Q_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((Q_LDS_DW,), (1,)))
        lds_ord = (
            shared.allocate(fx.Array[fx.Int32, STAGE_DW, 16])
            .peek()
            .view(fx.make_layout((STAGE_DW,), (1,)))
        )
        lds_idx = (
            shared.allocate(fx.Array[fx.Int32, STAGE_DW, 16])
            .peek()
            .view(fx.make_layout((STAGE_DW,), (1,)))
        )
        wg_cnt_arr = shared.allocate(fx.Array[fx.Int32, BM_Q, 16]).peek()
        wg_cnt = wg_cnt_arr.view(fx.make_layout((BM_Q,), (1,)))
        wg_cnt_ptr = fx.get_iter(wg_cnt)
        wg_gbase = (
            shared.allocate(fx.Array[fx.Int32, BM_Q, 16])
            .peek()
            .view(fx.make_layout((BM_Q,), (1,)))
        )

        pid = fx.block_idx.x
        pid_m = fx.Int32(0)
        pid_n = fx.Int32(0)
        if swz_group > fx.Int32(0):
            grp_sz = swz_group * grid_m
            gid = pid // grp_sz
            first_n = gid * swz_group
            rem_n = grid_n - first_n
            gn = (rem_n < swz_group).select(rem_n, swz_group)
            in_grp = pid - gid * grp_sz
            pid_n = first_n + (in_grp % gn)
            raw_m = in_grp // gn
            pid_m = ((gid & fx.Int32(1)) != fx.Int32(0)).select(
                grid_m - fx.Int32(1) - raw_m, raw_m
            )
        else:
            pid_n = pid % grid_n
            pid_m = pid // grid_n

        tid = fx.thread_idx.x
        wave = _readfirstlane(tid >> fx.Int32(5))
        lane = tid & fx.Int32(31)
        cc = lane & fx.Int32(15)
        half = lane >> fx.Int32(4)

        m_blk = pid_m * fx.Int32(BM_Q)
        wg_n = n_strip * fx.Int32(BN)
        n_start = pid_n * wg_n
        n_start_end = n_start + wg_n
        zero_f = fx.Float32(0.0)
        m_full = (m_blk + fx.Int32(BM_Q)) <= m

        r_chk = m_blk + lane
        in_r = (r_chk < m) & (lane < fx.Int32(BM_Q))
        r_safe = in_r.select(r_chk, fx.Int32(0))
        lv = _gload_i32(lo_addr + fx.Int64(r_safe) * fx.Int64(4))
        hv = _gload_i32(hi_addr + fx.Int64(r_safe) * fx.Int64(4))

        rlen_chk = fx.max(fx.min(hv, n) - fx.max(lv, fx.Int32(0)), fx.Int32(0))
        row_active = (
            in_r & (rlen_chk > fx.Int32(_TOPK)) & (lv < n_start_end) & (hv > n_start)
        )
        wg_active = _wave32_any(row_active)

        if wg_active:
            if tid < fx.Int32(BM_Q):
                wg_cnt[tid] = fx.Int32(0)

            lo_min = row_active.select(lv, fx.Int32(0x7FFFFFFF))
            hi_max = row_active.select(hv, fx.Int32(0))
            lo_max = in_r.select(lv, fx.Int32(-0x7FFFFFFF))
            hi_min = in_r.select(hv, fx.Int32(0x7FFFFFFF))
            for s_sh in range_constexpr(5):
                lo_min = fx.min(lo_min, lo_min.shuffle_xor(1 << s_sh, 32))
                hi_max = fx.max(hi_max, hi_max.shuffle_xor(1 << s_sh, 32))
                lo_max = fx.max(lo_max, lo_max.shuffle_xor(1 << s_sh, 32))
                hi_min = fx.min(hi_min, hi_min.shuffle_xor(1 << s_sh, 32))
            wg_min_lo = _readfirstlane(lo_min)
            wg_max_hi = _readfirstlane(hi_max)
            wg_max_lo = _readfirstlane(lo_max)
            wg_min_hi = _readfirstlane(hi_min)

            # Cooperatively load raw FP8 Q[BM_Q, 4, 128] into padded LDS
            ld_r0 = tid >> fx.Int32(3)
            ld_c0 = tid & fx.Int32(7)
            q_rsrc = _make_rsrc_uniform(q_addr + fx.Int64(m_blk) * sm)
            q_max_local = m - fx.Int32(1) - m_blk
            sm_i32 = fx.Int32(sm)
            sh_i32 = fx.Int32(sh)

            q_v4s = []
            for it in range_constexpr(Q_LD_ITERS):
                qr = ld_r0 + fx.Int32(it * Q_ROWS_PER_ITER)
                q_loc = qr >> fx.Int32(2)
                h_nat = qr & fx.Int32(3)
                q_loc_c = (q_loc <= q_max_local).select(q_loc, q_max_local)
                q_v4s.append(
                    _raw_load_v4i32(
                        q_rsrc,
                        q_loc_c * sm_i32 + h_nat * sh_i32 + ld_c0 * fx.Int32(16),
                        0,
                        0,
                    )
                )

            for it in range_constexpr(Q_LD_ITERS):
                qr = ld_r0 + fx.Int32(it * Q_ROWS_PER_ITER)
                dst_dw = qr * fx.Int32(ROW_DW) + ld_c0 * fx.Int32(4)
                v4 = q_v4s[it]
                fx.ptr_store(
                    fx.Vector.from_elements([v4[0], v4[1]], fx.Int32),
                    smem_ptr + dst_dw,
                )
                fx.ptr_store(
                    fx.Vector.from_elements([v4[2], v4[3]], fx.Int32),
                    smem_ptr + (dst_dw + fx.Int32(2)),
                )

            _lds_barrier()

            cand_o_rsrc = _make_rsrc_uniform(
                cand_ord_addr + fx.Int64(m_blk) * fx.Int64(ROW_CAP_BYTES),
                BM_Q * ROW_CAP_BYTES,
            )
            cand_i_rsrc = _make_rsrc_uniform(
                cand_idx_addr + fx.Int64(m_blk) * fx.Int64(ROW_CAP_BYTES),
                BM_Q * ROW_CAP_BYTES,
            )

            a_base_dw = cc * fx.Int32(ROW_DW) + half * fx.Int32(2)

            def load_a(mt_i, k16_i):
                off = a_base_dw + fx.Int32(mt_i * 16 * ROW_DW + k16_i * 4)
                return fx.Vector.from_elements(
                    [smem[off], smem[off + fx.Int32(1)]], fx.Int32
                )

            skn_i32 = fx.Int32(skn)
            is_h0 = half == fx.Int32(0)
            h_mask = is_h0.select(fx.Int32(0xFFFF), fx.Int32(-65536))  # 0xFFFF0000

            def emit_half_row(
                r_c_local,
                q_row_val,
                s0_val,
                s1_val,
                a0,
                a1,
                rel0,
                rel1,
                _lds_ord=lds_ord,
                _lds_idx=lds_idx,
                _wg_cnt_ptr=wg_cnt_ptr,
                _cand_o_rsrc=cand_o_rsrc,
                _cand_i_rsrc=cand_i_rsrc,
                _cnt_addr=cnt_addr,
                _h_mask=h_mask,
                _cc=cc,
                _is_h0=is_h0,
            ):
                """Stage survivors in LDS, sending overflow to global memory."""
                b0 = _ballot32(a0) & _h_mask
                b1 = _ballot32(a1) & _h_mask
                if (b0 | b1) != fx.Int32(0):
                    c0 = _ctpop32(b0)
                    c1 = _ctpop32(b1)
                    h_cnt = c0 + c1
                    off0 = _mbcnt_lo(b0, 0)
                    off1 = c0 + _mbcnt_lo(b1, 0)
                    # Lanes 0 and 16 represent each half.
                    lbase_raw = fx.Int32(0)
                    if _cc == fx.Int32(0):
                        lbase_raw = fx.Int32(
                            fx.atomic_add(
                                _wg_cnt_ptr + r_c_local, h_cnt, syncscope="workgroup"
                            )
                        )
                    lbase = _is_h0.select(
                        fx.Int32(fx.rocdl.readlane(T.i32, lbase_raw, fx.Int32(0))),
                        fx.Int32(fx.rocdl.readlane(T.i32, lbase_raw, fx.Int32(16))),
                    )
                    lds_row_base = r_c_local * fx.Int32(LDS_CAP)
                    p0 = lbase + off0
                    p1 = lbase + off1
                    if a0 & (p0 < fx.Int32(LDS_CAP)):
                        _lds_ord[lds_row_base + p0] = _ord_signed_f32_from_bits(
                            s0_val.bitcast(fx.Int32)
                        )
                        _lds_idx[lds_row_base + p0] = rel0
                    if a1 & (p1 < fx.Int32(LDS_CAP)):
                        _lds_ord[lds_row_base + p1] = _ord_signed_f32_from_bits(
                            s1_val.bitcast(fx.Int32)
                        )
                        _lds_idx[lds_row_base + p1] = rel1
                    if (lbase + h_cnt) > fx.Int32(LDS_CAP):
                        sp_start = fx.max(lbase, fx.Int32(LDS_CAP))
                        sp_cnt = (lbase + h_cnt) - sp_start
                        gbase_raw = fx.Int32(0)
                        if _cc == fx.Int32(0):
                            gbase_raw = _global_atomic_add_i32(
                                _cnt_addr
                                + fx.Int64(q_row_val * fx.Int32(_CNT_PAD))
                                * fx.Int64(4),
                                sp_cnt,
                            )
                        gbase = _is_h0.select(
                            fx.Int32(fx.rocdl.readlane(T.i32, gbase_raw, fx.Int32(0))),
                            fx.Int32(fx.rocdl.readlane(T.i32, gbase_raw, fx.Int32(16))),
                        )
                        r_soff = r_c_local * fx.Int32(ROW_CAP_BYTES)
                        if a0 & (p0 >= fx.Int32(LDS_CAP)):
                            gpos0 = gbase + (p0 - sp_start)
                            if gpos0 < fx.Int32(CAP):
                                _raw_store_i32(
                                    _cand_o_rsrc,
                                    gpos0 * fx.Int32(4),
                                    _ord_signed_f32_from_bits(s0_val.bitcast(fx.Int32)),
                                    r_soff,
                                    0,
                                )
                                _raw_store_i32(
                                    _cand_i_rsrc,
                                    gpos0 * fx.Int32(4),
                                    rel0,
                                    r_soff,
                                    0,
                                )
                        if a1 & (p1 >= fx.Int32(LDS_CAP)):
                            gpos1 = gbase + (p1 - sp_start)
                            if gpos1 < fx.Int32(CAP):
                                _raw_store_i32(
                                    _cand_o_rsrc,
                                    gpos1 * fx.Int32(4),
                                    _ord_signed_f32_from_bits(s1_val.bitcast(fx.Int32)),
                                    r_soff,
                                    0,
                                )
                                _raw_store_i32(
                                    _cand_i_rsrc,
                                    gpos1 * fx.Int32(4),
                                    rel1,
                                    r_soff,
                                    0,
                                )

            for ns in range(n_strip):
                n_wave_g = n_start + ns * fx.Int32(BN) + wave * fx.Int32(NT * 16)
                n_wave_end = n_wave_g + fx.Int32(NT * 16)
                if (n_wave_g < n) & (wg_min_lo < n_wave_end) & (wg_max_hi > n_wave_g):
                    k_rsrc = _make_rsrc_uniform(k_addr + fx.Int64(n_wave_g) * skn)
                    k_max_w = n - fx.Int32(1) - n_wave_g
                    k_voffs = []
                    sc_regs = []
                    for nt in range_constexpr(NT):
                        kr = fx.Int32(nt * 16) + cc
                        kr_c = (kr <= k_max_w).select(kr, k_max_w)
                        k_voffs.append(kr_c * skn_i32 + half * fx.Int32(16))
                        col_c = (n_wave_g + kr < n).select(
                            n_wave_g + kr, n - fx.Int32(1)
                        )
                        sc_regs.append(
                            _gload_f32(sc_addr + fx.Int64(col_c) * fx.Int64(4))
                        )

                    k_raw = [None] * 4
                    k_raw[0] = [
                        _raw_load_v4i32(k_rsrc, k_voffs[nt], 0, 0)
                        for nt in range_constexpr(NT)
                    ]
                    k_raw[1] = [
                        _raw_load_v4i32(k_rsrc, k_voffs[nt], 32, 0)
                        for nt in range_constexpr(NT)
                    ]

                    accs = [
                        [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                        for _ in range(MT)
                    ]
                    for mt in range_constexpr(MT):
                        for nt in range_constexpr(NT):
                            accs[mt][nt].fill(0)

                    fx.rocdl.sched_barrier(0)
                    for k32 in range_constexpr(4):
                        if const_expr(k32 + 2 < 4):
                            k_raw[k32 + 2] = [
                                _raw_load_v4i32(k_rsrc, k_voffs[nt], (k32 + 2) * 32, 0)
                                for nt in range_constexpr(NT)
                            ]
                        kb0_list = []
                        kb1_list = []
                        for nt in range_constexpr(NT):
                            kb0, kb1 = _split_k32_to_wmma_pair_gfx1201(
                                k_raw[k32][nt], half
                            )
                            kb0_list.append(kb0)
                            kb1_list.append(kb1)

                        k16_0 = k32 * 2
                        k16_1 = k32 * 2 + 1
                        a_slots = [load_a(0, k16_0), load_a(1, k16_0), None]
                        fx.rocdl.sched_barrier(0)
                        for step_a in range_constexpr(2 * MT):
                            cur_s = step_a % 3
                            nxt_idx = step_a + 2
                            if const_expr(nxt_idx < 2 * MT):
                                n_mt = nxt_idx % MT
                                n_k16 = k16_0 if nxt_idx < MT else k16_1
                                a_slots[nxt_idx % 3] = load_a(n_mt, n_k16)
                            cur_mt = step_a % MT
                            b_use = kb0_list if step_a < MT else kb1_list
                            for nt in range_constexpr(NT):
                                accs[cur_mt][nt].store(
                                    _wmma_fp8_gfx1201(
                                        a_slots[cur_s],
                                        b_use[nt],
                                        accs[cur_mt][nt].load(),
                                    )
                                )
                        fx.rocdl.sched_barrier(0)

                    col0 = n_wave_g + cc
                    col1 = n_wave_g + fx.Int32(16) + cc
                    sc0 = sc_regs[0]
                    sc1 = sc_regs[1]
                    all_inside = (
                        (n_wave_g >= wg_max_lo) & (n_wave_end <= wg_min_hi) & m_full
                    )
                    all_lo_zero = wg_max_lo == fx.Int32(0)

                    for mt in range_constexpr(MT):
                        q_base = m_blk + fx.Int32(mt * 4)
                        r_c0 = fx.Int32(mt * 4) + half * fx.Int32(2)
                        r_c1 = r_c0 + fx.Int32(1)
                        q_r0 = q_base + half * fx.Int32(2)
                        q_r1 = q_r0 + fx.Int32(1)
                        q_s0 = (q_r0 < m).select(q_r0, fx.Int32(0))
                        q_s1 = (q_r1 < m).select(q_r1, fx.Int32(0))
                        wa0, wa1, wa2, wa3 = _load_w4_lane(
                            w_addr, q_s0, swm, swh, CONTIG_W
                        )
                        wb0, wb1, wb2, wb3 = _load_w4_lane(
                            w_addr, q_s1, swm, swh, CONTIG_W
                        )
                        v0 = accs[mt][0].load()
                        v1 = accs[mt][1].load()

                        s0_a = _reduce_4heads_same_lane(
                            v0, 0, sc0, wa0, wa1, wa2, wa3, zero_f, HEAD_SUM_MODE
                        )
                        s1_a = _reduce_4heads_same_lane(
                            v1, 0, sc1, wa0, wa1, wa2, wa3, zero_f, HEAD_SUM_MODE
                        )
                        s0_b = _reduce_4heads_same_lane(
                            v0, 4, sc0, wb0, wb1, wb2, wb3, zero_f, HEAD_SUM_MODE
                        )
                        s1_b = _reduce_4heads_same_lane(
                            v1, 4, sc1, wb0, wb1, wb2, wb3, zero_f, HEAD_SUM_MODE
                        )

                        tau0 = _gload_f32(tau_addr + fx.Int64(q_s0) * fx.Int64(4))
                        tau1 = _gload_f32(tau_addr + fx.Int64(q_s1) * fx.Int64(4))

                        if all_inside & all_lo_zero:
                            emit_half_row(
                                r_c0,
                                q_r0,
                                s0_a,
                                s1_a,
                                ~(s0_a <= tau0),
                                ~(s1_a <= tau0),
                                col0,
                                col1,
                            )
                            emit_half_row(
                                r_c1,
                                q_r1,
                                s0_b,
                                s1_b,
                                ~(s0_b <= tau1),
                                ~(s1_b <= tau1),
                                col0,
                                col1,
                            )
                        else:
                            lo0 = fx.max(
                                _gload_i32(lo_addr + fx.Int64(q_s0) * fx.Int64(4)),
                                fx.Int32(0),
                            )
                            hi0 = fx.min(
                                _gload_i32(hi_addr + fx.Int64(q_s0) * fx.Int64(4)), n
                            )
                            lo1 = fx.max(
                                _gload_i32(lo_addr + fx.Int64(q_s1) * fx.Int64(4)),
                                fx.Int32(0),
                            )
                            hi1 = fx.min(
                                _gload_i32(hi_addr + fx.Int64(q_s1) * fx.Int64(4)), n
                            )
                            a0_0 = (
                                (q_r0 < m)
                                & (col0 >= lo0)
                                & (col0 < hi0)
                                & (~(s0_a <= tau0))
                            )
                            a1_0 = (
                                (q_r0 < m)
                                & (col1 >= lo0)
                                & (col1 < hi0)
                                & (~(s1_a <= tau0))
                            )
                            a0_1 = (
                                (q_r1 < m)
                                & (col0 >= lo1)
                                & (col0 < hi1)
                                & (~(s0_b <= tau1))
                            )
                            a1_1 = (
                                (q_r1 < m)
                                & (col1 >= lo1)
                                & (col1 < hi1)
                                & (~(s1_b <= tau1))
                            )
                            emit_half_row(
                                r_c0,
                                q_r0,
                                s0_a,
                                s1_a,
                                a0_0,
                                a1_0,
                                col0 - lo0,
                                col1 - lo0,
                            )
                            emit_half_row(
                                r_c1,
                                q_r1,
                                s0_b,
                                s1_b,
                                a0_1,
                                a1_1,
                                col0 - lo1,
                                col1 - lo1,
                            )

            # Flush staged survivors with one global atomic per active row.
            _lds_barrier()
            if tid < fx.Int32(BM_Q):
                n_s = fx.min(wg_cnt[tid], fx.Int32(LDS_CAP))
                q_row_f = m_blk + tid
                gb = fx.Int32(0)
                if (n_s > fx.Int32(0)) & (q_row_f < m):
                    gb = _global_atomic_add_i32(
                        cnt_addr + fx.Int64(q_row_f * fx.Int32(_CNT_PAD)) * fx.Int64(4),
                        n_s,
                    )
                wg_gbase[tid] = gb
            _lds_barrier()

            # Flush all 16 rows with 16 threads per row.
            f_row = tid >> fx.Int32(4)  # 0..15
            f_lane = tid & fx.Int32(15)  # 0..15
            n_s_r = fx.min(wg_cnt[f_row], fx.Int32(LDS_CAP))
            if n_s_r > fx.Int32(0):
                gb_r = wg_gbase[f_row]
                r_soff = f_row * fx.Int32(ROW_CAP_BYTES)
                lds_rb = f_row * fx.Int32(LDS_CAP)
                k_i = f_lane
                while k_i < n_s_r:
                    gpos = gb_r + k_i
                    if gpos < fx.Int32(CAP):
                        _raw_store_i32(
                            cand_o_rsrc,
                            gpos * fx.Int32(4),
                            lds_ord[lds_rb + k_i],
                            r_soff,
                            0,
                        )
                        _raw_store_i32(
                            cand_i_rsrc,
                            gpos * fx.Int32(4),
                            lds_idx[lds_rb + k_i],
                            r_soff,
                            0,
                        )
                    k_i = k_i + fx.Int32(16)

    @flyc.jit
    def launch(
        q_addr: fx.Int64,
        k_addr: fx.Int64,
        sc_addr: fx.Int64,
        w_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        tau_addr: fx.Int64,
        cand_ord_addr: fx.Int64,
        cand_idx_addr: fx.Int64,
        cnt_addr: fx.Int64,
        sm: fx.Int64,
        sh: fx.Int64,
        skn: fx.Int64,
        swm: fx.Int64,
        swh: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        n_strip: fx.Int32,
        swz_group: fx.Int32,
        stream: fx.Stream,
    ):
        flydsl_fused_thresh_filter_gfx1201(
            q_addr,
            k_addr,
            sc_addr,
            w_addr,
            lo_addr,
            hi_addr,
            tau_addr,
            cand_ord_addr,
            cand_idx_addr,
            cnt_addr,
            sm,
            sh,
            skn,
            swm,
            swh,
            m,
            n,
            grid_m,
            grid_n,
            n_strip,
            swz_group,
        ).launch(grid=[grid_m * grid_n, 1, 1], block=[THREADS, 1, 1], stream=stream)

    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Kernel 4: Exact Candidate Radix Select + Tie-Break + Bitonic Sort
# ---------------------------------------------------------------------------


@functools.cache
def _build_cand_select_sort_gfx1201(CAP: int = 5120):
    THREADS = 256
    ROW_CAP_BYTES = CAP * 4

    @flyc.kernel
    def cand_select_sort_gfx1201(
        cand_ord_addr: fx.Int64,
        cand_idx_addr: fx.Int64,
        cnt_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        out_addr: fx.Int64,
        rows_addr: fx.Int64,
        fb_cnt_addr: fx.Int64,
        offset: fx.Int32,
        out_stride0: fx.Int64,
        n: fx.Int32,
    ):
        shared = fx.SharedAllocator()
        hist_arr = shared.allocate(fx.Array[fx.Int32, _TOPK, 16]).peek()
        hist = hist_arr.view(fx.make_layout((_TOPK,), (1,)))
        hist_ptr = fx.get_iter(hist)
        wave_buf = (
            shared.allocate(fx.Array[fx.Int32, 64, 16])
            .peek()
            .view(fx.make_layout((64,), (1,)))
        )
        scalars = (
            shared.allocate(fx.Array[fx.Int32, 16, 16])
            .peek()
            .view(fx.make_layout((16,), (1,)))
        )

        row = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = _readfirstlane(tid >> fx.Int32(5))
        lane = tid & fx.Int32(31)

        lv = fx.max(_gload_i32(lo_addr + fx.Int64(row) * fx.Int64(4)), fx.Int32(0))
        hv = fx.min(_gload_i32(hi_addr + fx.Int64(row) * fx.Int64(4)), n)
        rlen = fx.max(hv - lv, fx.Int32(0))
        out_rsrc = _make_rsrc_uniform(
            out_addr + fx.Int64(row) * out_stride0 * fx.Int64(4), _TOPK * 4
        )

        if rlen <= fx.Int32(_TOPK):
            for it_v in range_constexpr(_TOPK // (THREADS * 4)):
                base_c = (tid + fx.Int32(it_v * THREADS)) * fx.Int32(4)
                e0 = (base_c < rlen).select(base_c, fx.Int32(-1))
                e1 = (base_c + fx.Int32(1) < rlen).select(
                    base_c + fx.Int32(1), fx.Int32(-1)
                )
                e2 = (base_c + fx.Int32(2) < rlen).select(
                    base_c + fx.Int32(2), fx.Int32(-1)
                )
                e3 = (base_c + fx.Int32(3) < rlen).select(
                    base_c + fx.Int32(3), fx.Int32(-1)
                )
                _raw_store_v4i32(
                    out_rsrc,
                    base_c * fx.Int32(4),
                    fx.Vector.from_elements([e0, e1, e2, e3], fx.Int32),
                    0,
                    0,
                )
        else:
            L = _gload_i32(cnt_addr + fx.Int64(row * fx.Int32(_CNT_PAD)) * fx.Int64(4))
            if (fx.Int32(_TOPK) > L) | (fx.Int32(CAP) < L):
                if tid == fx.Int32(0):
                    pos = _global_atomic_add_i32(fb_cnt_addr, fx.Int32(1))
                    _gstore_i32(rows_addr + fx.Int64(pos) * fx.Int64(4), row + offset)
            else:
                o_rsrc = _make_rsrc_uniform(
                    cand_ord_addr + fx.Int64(row) * fx.Int64(ROW_CAP_BYTES),
                    ROW_CAP_BYTES,
                )
                i_rsrc = _make_rsrc_uniform(
                    cand_idx_addr + fx.Int64(row) * fx.Int64(ROW_CAP_BYTES),
                    ROW_CAP_BYTES,
                )
                if fx.Int32(_TOPK) == L:
                    for it_v in range_constexpr(_TOPK // (THREADS * 4)):
                        base_c = (tid + fx.Int32(it_v * THREADS)) * fx.Int32(4)
                        vi = _raw_load_v4i32(i_rsrc, base_c * fx.Int32(4), 0, 0)
                        hist[base_c] = vi[0]
                        hist[base_c + fx.Int32(1)] = vi[1]
                        hist[base_c + fx.Int32(2)] = vi[2]
                        hist[base_c + fx.Int32(3)] = vi[3]
                else:
                    # Pass 0: bits 31..21
                    for i in range_constexpr(8):
                        hist[tid + fx.Int32(i * 256)] = fx.Int32(0)
                    _lds_barrier()
                    it = tid
                    while it < L:
                        d = _raw_load_i32(o_rsrc, it * fx.Int32(4), 0, 0) ^ fx.Int32(
                            0x7FFFFFFF
                        )
                        fx.atomic_add(
                            hist_ptr + _shrui(d, 21), fx.Int32(1), syncscope="workgroup"
                        )
                        it = it + fx.Int32(256)
                    _lds_barrier()
                    b0, gt0, _ = _find_thresh_hist_256(
                        hist,
                        wave_buf,
                        scalars,
                        tid,
                        lane,
                        wave,
                        2048,
                        fx.Int32(_TOPK),
                        fx.Int32(0),
                    )

                    # Pass 1: bits 20..10
                    for i in range_constexpr(8):
                        hist[tid + fx.Int32(i * 256)] = fx.Int32(0)
                    _lds_barrier()
                    it = tid
                    while it < L:
                        d = _raw_load_i32(o_rsrc, it * fx.Int32(4), 0, 0) ^ fx.Int32(
                            0x7FFFFFFF
                        )
                        if _shrui(d, 21) == b0:
                            fx.atomic_add(
                                hist_ptr + (_shrui(d, 10) & fx.Int32(0x7FF)),
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                        it = it + fx.Int32(256)
                    _lds_barrier()
                    b1, gt1, _ = _find_thresh_hist_256(
                        hist,
                        wave_buf,
                        scalars,
                        tid,
                        lane,
                        wave,
                        2048,
                        fx.Int32(_TOPK),
                        gt0,
                    )

                    # Pass 2: bits 9..0
                    for i in range_constexpr(4):
                        hist[tid + fx.Int32(i * 256)] = fx.Int32(0)
                    _lds_barrier()
                    hi22 = (b0 << fx.Int32(11)) | b1
                    it = tid
                    while it < L:
                        d = _raw_load_i32(o_rsrc, it * fx.Int32(4), 0, 0) ^ fx.Int32(
                            0x7FFFFFFF
                        )
                        if _shrui(d, 10) == hi22:
                            fx.atomic_add(
                                hist_ptr + (d & fx.Int32(0x3FF)),
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                        it = it + fx.Int32(256)
                    _lds_barrier()
                    b2, gt2, eq_cnt = _find_thresh_hist_256(
                        hist,
                        wave_buf,
                        scalars,
                        tid,
                        lane,
                        wave,
                        1024,
                        fx.Int32(_TOPK),
                        gt1,
                    )
                    ord_t = (
                        (b0 << fx.Int32(21)) | (b1 << fx.Int32(10)) | b2
                    ) ^ fx.Int32(0x7FFFFFFF)
                    need_eq = fx.Int32(_TOPK) - gt2

                    idx_cutoff = fx.Int32(0x7FFFFFFF)
                    if eq_cnt > need_eq:
                        for i in range_constexpr(8):
                            hist[tid + fx.Int32(i * 256)] = fx.Int32(0)
                        _lds_barrier()
                        it = tid
                        while it < L:
                            if _raw_load_i32(o_rsrc, it * fx.Int32(4), 0, 0) == ord_t:
                                ix = _raw_load_i32(i_rsrc, it * fx.Int32(4), 0, 0)
                                fx.atomic_add(
                                    hist_ptr + _shrui(ix, 10),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                            it = it + fx.Int32(256)
                        _lds_barrier()
                        ib1, ilt1, _ = _find_thresh_hist_256(
                            hist,
                            wave_buf,
                            scalars,
                            tid,
                            lane,
                            wave,
                            2048,
                            need_eq,
                            fx.Int32(0),
                        )
                        for i in range_constexpr(4):
                            hist[tid + fx.Int32(i * 256)] = fx.Int32(0)
                        _lds_barrier()
                        it = tid
                        while it < L:
                            if _raw_load_i32(o_rsrc, it * fx.Int32(4), 0, 0) == ord_t:
                                ix = _raw_load_i32(i_rsrc, it * fx.Int32(4), 0, 0)
                                if _shrui(ix, 10) == ib1:
                                    fx.atomic_add(
                                        hist_ptr + (ix & fx.Int32(0x3FF)),
                                        fx.Int32(1),
                                        syncscope="workgroup",
                                    )
                            it = it + fx.Int32(256)
                        _lds_barrier()
                        ib2, _, _ = _find_thresh_hist_256(
                            hist,
                            wave_buf,
                            scalars,
                            tid,
                            lane,
                            wave,
                            1024,
                            need_eq,
                            ilt1,
                        )
                        idx_cutoff = (ib1 << fx.Int32(10)) | ib2

                    out_cur = fx.Int32(0)
                    c_base = fx.Int32(0)
                    toggle = fx.Int32(0)
                    while c_base < L:
                        ci = c_base + tid
                        valid = ci < L
                        ci_s = valid.select(ci, fx.Int32(0))
                        o = valid.select(
                            _raw_load_i32(o_rsrc, ci_s * fx.Int32(4), 0, 0), fx.Int32(0)
                        )
                        ix = valid.select(
                            _raw_load_i32(i_rsrc, ci_s * fx.Int32(4), 0, 0), fx.Int32(0)
                        )
                        keep = valid & (
                            (o > ord_t) | ((o == ord_t) & (ix <= idx_cutoff))
                        )
                        pos, tot = _block_excl_scan_bit_256(
                            keep, wave_buf, toggle * fx.Int32(32), lane, wave
                        )
                        toggle = toggle ^ fx.Int32(1)
                        if keep:
                            hist[out_cur + pos] = ix
                        out_cur = out_cur + tot
                        c_base = c_base + fx.Int32(256)

                _lds_barrier()
                _bitonic_sort_2048_lds_fast(hist, tid)
                for it_v in range_constexpr(_TOPK // (THREADS * 4)):
                    base_c = (tid + fx.Int32(it_v * THREADS)) * fx.Int32(4)
                    vec = fx.Vector.from_elements(
                        [
                            hist[base_c],
                            hist[base_c + fx.Int32(1)],
                            hist[base_c + fx.Int32(2)],
                            hist[base_c + fx.Int32(3)],
                        ],
                        fx.Int32,
                    )
                    _raw_store_v4i32(out_rsrc, base_c * fx.Int32(4), vec, 0, 0)

    @flyc.jit
    def launch(
        cand_ord_addr: fx.Int64,
        cand_idx_addr: fx.Int64,
        cnt_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        out_addr: fx.Int64,
        rows_addr: fx.Int64,
        fb_cnt_addr: fx.Int64,
        offset: fx.Int32,
        out_stride0: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        cand_select_sort_gfx1201(
            cand_ord_addr,
            cand_idx_addr,
            cnt_addr,
            lo_addr,
            hi_addr,
            out_addr,
            rows_addr,
            fb_cnt_addr,
            offset,
            out_stride0,
            n,
        ).launch(grid=[m, 1, 1], block=[THREADS, 1, 1], stream=stream)

    return functools.partial(_run_compiled, launch)


@triton.jit
def _gather_fallback(
    Rows, Count, Q, Weights, Lo, Hi, QOut, WOut, LoOut, HiOut, sm, sh, sw, swh
):
    row = tl.program_id(0)
    if row < tl.load(Count):
        idx = tl.load(Rows + row).to(tl.int64)
        ds = tl.arange(0, 512)
        q = tl.load(Q + idx * sm + (ds // 128) * sh + ds % 128)
        tl.store(QOut + row * 512 + ds, q)
        hs = tl.arange(0, 4)
        tl.store(WOut + row * 4 + hs, tl.load(Weights + idx * sw + hs * swh))
        tl.store(LoOut + row, tl.load(Lo + idx))
        tl.store(HiOut + row, tl.load(Hi + idx))
    else:
        tl.store(LoOut + row, 0)
        tl.store(HiOut + row, 0)


@triton.jit
def _scatter_fallback(Rows, Count, Indices, Out, stride):
    row = tl.program_id(0)
    if row < tl.load(Count):
        idx = tl.load(Rows + row)
        cols = tl.arange(0, 2048)
        tl.store(Out + idx * stride + cols, tl.load(Indices + row * 2048 + cols))


# ---------------------------------------------------------------------------
# Public API (Supports, Route 1 Logits, Route 1 Cached Top-K, Route 2 V2)
# ---------------------------------------------------------------------------


def _supports_mqa_prefill_gfx1201(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
) -> bool:
    k, scale = kv
    if (
        not q.is_cuda
        or q.ndim != 3
        or q.shape[1:] != (_NUM_HEADS, _HEAD_DIM)
        or k.ndim != 2
        or k.shape[1] != _HEAD_DIM
        or q.shape[0] == 0
        or k.shape[0] == 0
        or q.dtype != torch.float8_e4m3fn
        or k.dtype != torch.float8_e4m3fn
        or q.stride(2) != 1
        or k.stride(1) != 1
        or weights.shape != q.shape[:2]
        or scale.numel() != k.shape[0]
        or lo.numel() != q.shape[0]
        or hi.numel() != q.shape[0]
    ):
        return False

    n = k.shape[0]
    return not (
        scale.dtype != torch.float32
        or weights.dtype != torch.float32
        or lo.dtype != torch.int32
        or hi.dtype != torch.int32
        or any(t.device != q.device for t in (k, scale, weights, lo, hi))
        or 32 * n * 4 >= 1 << 31
        or 31 * q.stride(0) + 3 * q.stride(1) + 128 >= 1 << 31
        or 63 * k.stride(0) + 128 >= 1 << 31
        or any(
            s % 4
            for s in (
                q.storage_offset(),
                k.storage_offset(),
                q.stride(0),
                q.stride(1),
                k.stride(0),
            )
        )
    )


def flydsl_fp8_mqa_prefill_logits_gfx1201(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    topk_only: bool = False,
    skip_short: bool = False,
    out: torch.Tensor | None = None,
    bm_q: int = 16,
    wn: int = 8,
    nt: int = 2,
    n_strip: int | None = None,
    head_sum_mode: int = 1,
) -> torch.Tensor | None:
    """Compute FP32 indexer logits with native gfx1201 FP8 WMMA."""
    if not _supports_mqa_prefill_gfx1201(q, kv, weights, lo, hi):
        return None
    k, scale = kv
    m, n = q.shape[0], k.shape[0]
    scale = scale.reshape(-1).contiguous()
    lo = lo.reshape(-1).contiguous()
    hi = hi.reshape(-1).contiguous()
    if out is None:
        out = torch.empty((m, n), dtype=torch.float32, device=q.device)
    elif (
        out.shape != (m, n)
        or out.dtype != torch.float32
        or out.device != q.device
        or not out.is_contiguous()
    ):
        return None

    bn = wn * nt * 16
    if n_strip is None:
        n_strip = 1 if m <= 64 else 4
    grid_m = triton.cdiv(m, bm_q)
    grid_n = triton.cdiv(n, n_strip * bn)
    contig_w = weights.is_contiguous()
    launcher = _build_mqa_prefill_gfx1201(
        CONTIG_W=contig_w,
        TOPK_ONLY=topk_only,
        SKIP_SHORT=skip_short,
        BM_Q=bm_q,
        WN=wn,
        NT=nt,
        HEAD_SUM_MODE=head_sum_mode,
    )
    launcher(
        q.data_ptr(),
        k.data_ptr(),
        scale.data_ptr(),
        weights.data_ptr(),
        lo.data_ptr(),
        hi.data_ptr(),
        out.data_ptr(),
        q.stride(0),
        q.stride(1),
        k.stride(0),
        weights.stride(0),
        weights.stride(1),
        m,
        n,
        grid_m,
        grid_n,
        n_strip,
        torch.cuda.current_stream(q.device),
    )
    return out


def _cached_topk_gfx1201(
    q,
    kv,
    weights,
    lo,
    hi,
    out,
    *,
    budget_mb: int = 48,
    bm_q: int = 16,
    wn: int = 8,
    nt: int = 2,
    n_strip: int | None = None,
    head_sum_mode: int = 1,
    topk_threads: int = 512,
):
    """Tile logits in cache and reuse the workspace for stable top-2048."""
    m, n = q.shape[0], kv[0].shape[0]
    if n <= _TOPK:
        # Every row has rlen <= 2048 -> top_k_per_row_prefill never reads logits.
        dummy = torch.empty((1, n), dtype=torch.float32, device=q.device)
        top_k_per_row_prefill(dummy, lo, hi, out, m, n, 1, _TOPK, threads=topk_threads)
        return
    tile = min(m, max(bm_q, (budget_mb << 20) // (4 * n * bm_q) * bm_q))
    buf = torch.empty((tile, n), dtype=torch.float32, device=q.device)
    for start in range(0, m, tile):
        sl = slice(start, min(start + tile, m))
        rows = sl.stop - start
        logits = flydsl_fp8_mqa_prefill_logits_gfx1201(
            q[sl],
            kv,
            weights[sl],
            lo[sl],
            hi[sl],
            topk_only=True,
            skip_short=True,
            out=buf[:rows],
            bm_q=bm_q,
            wn=wn,
            nt=nt,
            n_strip=n_strip,
            head_sum_mode=head_sum_mode,
        )
        assert logits is not None
        top_k_per_row_prefill(
            logits, lo[sl], hi[sl], out[sl], rows, n, 1, _TOPK, threads=topk_threads
        )


def _sampled_topk_gfx1201(
    q,
    kv,
    weights,
    lo,
    hi,
    out,
    *,
    stride: int = 32,
    target_mult: float = 1.40,
    tile_max: int = 1024,
    cap: int = 4096,
    bm_q: int = 16,
    n_strip: int | None = None,
    head_sum_mode: int = 1,
):
    """Sample a threshold, filter with FP8 WMMA and select exact top-2048."""
    k, scale = kv
    m, n = q.shape[0], k.shape[0]
    if n <= _TOPK:
        dummy = torch.empty((1, n), dtype=torch.float32, device=q.device)
        top_k_per_row_prefill(dummy, lo, hi, out, m, n, 1, _TOPK, threads=512)
        return
    sample_k = k[::stride], scale[::stride].contiguous()
    ns = sample_k[0].shape[0]
    lo_s = (lo + stride - 1) // stride
    hi_s = (hi + stride - 1) // stride
    target = int((_TOPK / stride) * target_mult)
    tile = min(tile_max, m)
    device = q.device
    samp = torch.empty((tile, ns), dtype=torch.float32, device=device)
    tau = torch.empty(tile, dtype=torch.float32, device=device)
    cnt = torch.empty(tile * _CNT_PAD, dtype=torch.int32, device=device)
    scores = torch.empty((tile, cap), dtype=torch.int32, device=device)
    idx = torch.empty_like(scores)
    rows = torch.empty(m, dtype=torch.int32, device=device)
    count = torch.zeros(1, dtype=torch.int32, device=device)
    threshold = _build_sample_kth_thresh_gfx1201()
    admit = _build_fused_thresh_filter_gfx1201(
        CAP=cap,
        CONTIG_W=weights.is_contiguous(),
        BM_Q=bm_q,
        HEAD_SUM_MODE=head_sum_mode,
    )
    select = _build_cand_select_sort_gfx1201(CAP=cap)
    stream = torch.cuda.current_stream(device)
    strip = (1 if tile <= 32 else 8) if n_strip is None else n_strip
    gn = triton.cdiv(n, strip * 256)
    for start in range(0, m, tile):
        sl = slice(start, min(start + tile, m))
        cm = sl.stop - start
        q_c, w_c = q[sl], weights[sl]
        left, right = lo[sl], hi[sl]
        l_s, r_s = lo_s[sl], hi_s[sl]
        logits = flydsl_fp8_mqa_prefill_logits_gfx1201(
            q_c,
            sample_k,
            w_c,
            l_s,
            r_s,
            topk_only=True,
            skip_short=False,
            out=samp[:cm],
            bm_q=bm_q,
            head_sum_mode=head_sum_mode,
        )
        assert logits is not None
        threshold(
            logits.data_ptr(),
            l_s.data_ptr(),
            r_s.data_ptr(),
            left.data_ptr(),
            right.data_ptr(),
            tau.data_ptr(),
            cnt.data_ptr(),
            cm,
            ns,
            n,
            target,
            stream,
        )
        admit(
            q_c.data_ptr(),
            k.data_ptr(),
            scale.data_ptr(),
            w_c.data_ptr(),
            left.data_ptr(),
            right.data_ptr(),
            tau.data_ptr(),
            scores.data_ptr(),
            idx.data_ptr(),
            cnt.data_ptr(),
            q.stride(0),
            q.stride(1),
            k.stride(0),
            weights.stride(0),
            weights.stride(1),
            cm,
            n,
            triton.cdiv(cm, bm_q),
            gn,
            strip,
            4,
            stream,
        )
        select(
            scores.data_ptr(),
            idx.data_ptr(),
            cnt.data_ptr(),
            left.data_ptr(),
            right.data_ptr(),
            out[sl].data_ptr(),
            rows.data_ptr(),
            count.data_ptr(),
            start,
            out.stride(0),
            cm,
            n,
            stream,
        )

    # Keep the fallback row count on device, including during graph replay.
    q_fb = torch.empty_like(q, memory_format=torch.contiguous_format)
    w_fb = torch.empty_like(weights, memory_format=torch.contiguous_format)
    lo_fb, hi_fb = torch.empty_like(lo), torch.empty_like(hi)
    out_fb = torch.empty_like(out, memory_format=torch.contiguous_format)
    _gather_fallback[(m,)](
        rows,
        count,
        q.view(torch.uint8),
        weights,
        lo,
        hi,
        q_fb.view(torch.uint8),
        w_fb,
        lo_fb,
        hi_fb,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        weights.stride(1),
    )
    _cached_topk_gfx1201(
        q_fb,
        kv,
        w_fb,
        lo_fb,
        hi_fb,
        out_fb,
        budget_mb=48,
        bm_q=bm_q,
        n_strip=4,
        topk_threads=512,
        head_sum_mode=head_sum_mode,
    )
    _scatter_fallback[(m,)](rows, count, out_fb, out, out.stride(0))


def try_indexer_prefill_gfx1201(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    out: torch.Tensor,
    *,
    sampled: bool = True,
    min_n_sampled: int = 53248,
    budget_mb: int = 48,
    head_sum_mode: int = 1,
) -> bool:
    if not _supports_mqa_prefill_gfx1201(q, kv, weights, lo, hi):
        return False
    m, n = q.shape[0], kv[0].shape[0]
    if (
        out.device != q.device
        or out.dtype != torch.int32
        or out.shape != (m, _TOPK)
        or out.stride(1) != 1
        or n > 135168
        or m > 8192
    ):
        return False
    kv = kv[0], kv[1].reshape(-1).contiguous()
    lo, hi = lo.reshape(-1).contiguous(), hi.reshape(-1).contiguous()
    if sampled and n >= min_n_sampled and 63 * 32 * kv[0].stride(0) + 128 < 1 << 31:
        logger.info_once("Using gfx1201 sampled FP8 indexer with exact stable top-k")
        _sampled_topk_gfx1201(
            q,
            kv,
            weights,
            lo,
            hi,
            out,
            head_sum_mode=head_sum_mode,
        )
    else:
        logger.info_once("Using gfx1201 cache-tiled FP8 indexer with stable top-k")
        _cached_topk_gfx1201(
            q,
            kv,
            weights,
            lo,
            hi,
            out,
            budget_mb=budget_mb,
            head_sum_mode=head_sum_mode,
        )
    return True
