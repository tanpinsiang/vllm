# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 indexer logits on gfx1151 with BF16 WMMA and FP32 reduction.

Keep 16 queries in LDS and stream strips of keys through registers. The
FP8 conversion scales both operands by 2**-8. Undo this in the key scale
after rounding the dot product to BF16, before the four-head reduction.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_SIGN_HI16 = 0x80008000 - (1 << 32)
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_HI16_MASK = -65536  # 0xFFFF0000
_SLC_STORE_AUX = 2  # gfx11 slc: keeps L1 write coalescing, bypasses GL2/MALL
_HEAD_DIM = 128
_NUM_HEADS = 4


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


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
    i32 = ir.IntegerType.get_signless(32)
    mask = llvm.call_intrinsic(
        i32, "llvm.amdgcn.ballot.i32", [fx.Boolean(cond).ir_value()], [], []
    )
    return fx.Int32(mask) != fx.Int32(0)


def _wmma_bf16_gfx11(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _make_rsrc_uniform(base_i64, num_records_bytes=0x7FFFFFFF):
    u_base = _readfirstlane_i64(base_i64)
    pt = fx.PointerType.get(
        fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
    )
    view = fx.make_view(fx.inttoptr(pt, u_base), fx.make_layout((0xFFFFFFFF,), (1,)))
    bt = fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(bt))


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


def _raw_store_i32(rsrc, voff_bytes, val_i32, soff_bytes=0, aux=_SLC_STORE_AUX):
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


def _f32_rtne_bf16_f32_fast(val_f32):
    """Exact 3-instruction RTNE f32 -> bf16 -> f32 for finite FP32 values."""
    bits = val_f32.bitcast(fx.Int32)
    lsb = _shrui(bits, fx.Int32(16)) & fx.Int32(1)
    rounded = (bits + fx.Int32(0x7FFF) + lsb) & fx.Int32(_HI16_MASK)
    return rounded.bitcast(fx.Float32)


def _decode_4fp8_to_bf16x2_unscaled(word):
    """Exact OCP E4M3FN -> BF16x2 scaled by 2^-8 (zero multiplies)."""
    bits13 = ((word >> fx.Int32(1)) & fx.Int32(0x3F803F80)) | (
        word & fx.Int32(_SIGN_HI16)
    )
    bits02 = ((word << fx.Int32(7)) & fx.Int32(0x3F803F80)) | (
        (word << fx.Int32(8)) & fx.Int32(_SIGN_HI16)
    )
    v2f16 = ir.VectorType.get([2], fx.Float16.ir_type)
    v02 = llvm.bitcast(v2f16, bits02.ir_value())
    v13 = llvm.bitcast(v2f16, bits13.ir_value())
    c0 = fx.Int32(0).ir_value()
    c1 = fx.Int32(1).ir_value()
    f0 = fx.Float16(llvm.extractelement(v02, c0)).to(fx.Float32)
    f1 = fx.Float16(llvm.extractelement(v13, c0)).to(fx.Float32)
    f2 = fx.Float16(llvm.extractelement(v02, c1)).to(fx.Float32)
    f3 = fx.Float16(llvm.extractelement(v13, c1)).to(fx.Float32)
    return (
        _perm(f1.bitcast(fx.Int32), f0.bitcast(fx.Int32), 0x07060302),
        _perm(f3.bitcast(fx.Int32), f2.bitcast(fx.Int32), 0x07060302),
    )


def _decode_v4i32_to_8bf16x2(v4):
    d = []
    for i in range_constexpr(4):
        p0, p1 = _decode_4fp8_to_bf16x2_unscaled(v4[i])
        d.append(p0)
        d.append(p1)
    return (
        fx.Vector.from_elements(d[0:4], fx.Int32),
        fx.Vector.from_elements(d[4:8], fx.Int32),
    )


def _decode_k16_to_wmma_pair(v4, half):
    b0 = []
    b1 = []
    for i in range_constexpr(4):
        p0, p1 = _decode_4fp8_to_bf16x2_unscaled(v4[i])
        for d in (p0, p1):
            od = d.shuffle_xor(16, 32)
            b0.append((half == fx.Int32(0)).select(d, od))
            b1.append((half == fx.Int32(0)).select(od, d))
    return (
        fx.Vector.from_elements(b0, fx.Int32),
        fx.Vector.from_elements(b1, fx.Int32),
    )


@functools.cache
def _build_mqa_prefill_gfx1151(CONTIG_W: bool, TOPK_ONLY: bool = False):
    out_aux = 0 if TOPK_ONLY else _SLC_STORE_AUX
    BM_Q, WN, NT = 16, 8, 2
    BM_QH = BM_Q * 4
    MT = BM_QH // 16
    BN = WN * NT * 16
    THREADS = WN * 32

    ROW_DW = 64
    Q_LDS_DW = BM_QH * ROW_DW
    assert Q_LDS_DW * 4 <= 32768

    Q_CHUNKS = BM_QH * 8
    assert Q_CHUNKS % THREADS == 0
    Q_LD_ITERS = Q_CHUNKS // THREADS
    Q_ROWS_PER_ITER = THREADS // 8
    assert BM_Q <= 32

    @flyc.kernel
    def flydsl_fp8_mqa_prefill_gfx1151_kernel(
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
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, Q_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((Q_LDS_DW,), (1,)))

        pid = fx.block_idx.x
        # Traverse adjacent key tiles in alternating query directions.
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
        scale_65536 = fx.Float32(65536.0)
        m_full = (m_blk + fx.Int32(BM_Q)) <= m

        # Reuse lane store byte offsets across strips.
        voff_r01_cc = half * out_row_b32 + cc * fx.Int32(4)
        voff_r23_cc = (fx.Int32(2) + half) * out_row_b32 + cc * fx.Int32(4)
        mt_soff_step = fx.Int32(4) * out_row_b32

        # Skip the entire workgroup only when every row is masked.
        r_chk = m_blk + lane
        in_r = (r_chk < m) & (lane < fx.Int32(BM_Q))
        r_safe = in_r.select(r_chk, fx.Int32(0))
        lv = _gload_i32(lo_addr + fx.Int64(r_safe) * fx.Int64(4))
        hv = _gload_i32(hi_addr + fx.Int64(r_safe) * fx.Int64(4))
        wg_active = _wave32_any(in_r & (lv < n_start_end) & (hv > n_start))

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
                        _raw_store_i32(
                            out_rsrc, voff_r01_cc, neg_inf_i32, soff, out_aux
                        )
                        _raw_store_i32(
                            out_rsrc, voff_r23_cc, neg_inf_i32, soff, out_aux
                        )
            else:
                for mt in range_constexpr(MT):
                    q_base = m_blk + fx.Int32(mt * 4)
                    soff_mt = fx.Int32(mt) * mt_soff_step
                    for nt in range_constexpr(NT):
                        col_loc = fx.Int32(nt * 16) + cc
                        if (n_wave_g + col_loc) < n:
                            soff = soff_mt + fx.Int32(nt * 64)
                            if (q_base + half) < m:
                                _raw_store_i32(
                                    out_rsrc, voff_r01_cc, neg_inf_i32, soff, out_aux
                                )
                            if (q_base + fx.Int32(2) + half) < m:
                                _raw_store_i32(
                                    out_rsrc, voff_r23_cc, neg_inf_i32, soff, out_aux
                                )

        if not wg_active:
            # Stable top-k scans only the valid range of each row.
            if const_expr(not TOPK_ONLY):
                for ns in range(n_strip):
                    n_wave_g = n_start + ns * fx.Int32(BN) + wave * fx.Int32(NT * 16)
                    if n_wave_g < n:
                        write_masked(n_wave_g, (n_wave_g + fx.Int32(NT * 16)) <= n)
        else:
            # Reuse the bounds for whole-wave skips and unmasked tiles.
            lo_min = in_r.select(lv, fx.Int32(0x7FFFFFFF))
            hi_max = in_r.select(hv, fx.Int32(0))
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

            # Cooperatively decode Q into XOR-swizzled LDS.
            ld_r0 = tid >> fx.Int32(3)
            ld_c0 = tid & fx.Int32(7)
            q_rsrc = _make_rsrc_uniform(q_addr + fx.Int64(m_blk) * sm)
            q_max_local = m - fx.Int32(1) - m_blk

            q_v4s = []
            for it in range_constexpr(Q_LD_ITERS):
                qr = ld_r0 + fx.Int32(it * Q_ROWS_PER_ITER)
                q_loc = qr >> fx.Int32(2)
                h_nat = qr & fx.Int32(3)
                q_loc_c = (q_loc <= q_max_local).select(q_loc, q_max_local)
                q_v4s.append(
                    _raw_load_v4i32(
                        q_rsrc,
                        q_loc_c * fx.Int32(sm)
                        + h_nat * fx.Int32(sh)
                        + ld_c0 * fx.Int32(16),
                        0,
                    )
                )

            # Preload weights while Q loads are in flight.
            h_a_off = half
            h_b_off = half + fx.Int32(2)
            w_a_pre = [[None] * 4 for _ in range(MT)]
            w_b_pre = [[None] * 4 for _ in range(MT)]
            for mt_i in range_constexpr(MT):
                q_base = m_blk + fx.Int32(mt_i * 4)
                for qi in range_constexpr(4):
                    q_cur = q_base + fx.Int32(qi)
                    q_safe = (q_cur < m).select(q_cur, fx.Int32(0))
                    if const_expr(CONTIG_W):
                        wv = _gload_v4i32(
                            w_addr + fx.Int64(q_safe) * fx.Int64(16), align=4
                        )
                        w_a_pre[mt_i][qi] = (
                            (half == fx.Int32(0))
                            .select(wv[0], wv[1])
                            .bitcast(fx.Float32)
                        )
                        w_b_pre[mt_i][qi] = (
                            (half == fx.Int32(0))
                            .select(wv[2], wv[3])
                            .bitcast(fx.Float32)
                        )
                    else:
                        wb = w_addr + fx.Int64(q_safe) * swm * fx.Int64(4)
                        w_a_pre[mt_i][qi] = _gload_f32(
                            wb + fx.Int64(h_a_off) * swh * fx.Int64(4)
                        )
                        w_b_pre[mt_i][qi] = _gload_f32(
                            wb + fx.Int64(h_b_off) * swh * fx.Int64(4)
                        )

            for it in range_constexpr(Q_LD_ITERS):
                d0, d1 = _decode_v4i32_to_8bf16x2(q_v4s[it])
                qr = ld_r0 + fx.Int32(it * Q_ROWS_PER_ITER)
                swz = qr & fx.Int32(7)
                ch0 = (ld_c0 << fx.Int32(1)) ^ swz
                ch1 = ch0 ^ fx.Int32(1)
                fx.ptr_store(
                    d0, smem_ptr + (qr * fx.Int32(ROW_DW) + (ch0 << fx.Int32(2)))
                )
                fx.ptr_store(
                    d1, smem_ptr + (qr * fx.Int32(ROW_DW) + (ch1 << fx.Int32(2)))
                )

            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            cc_swz = cc & fx.Int32(7)
            a_base_row = cc * fx.Int32(ROW_DW)
            k16_c0_dw = [
                ((fx.Int32(k16 * 2)) ^ cc_swz) << fx.Int32(2)
                for k16 in range_constexpr(8)
            ]
            k16_c1_dw = [
                ((fx.Int32(k16 * 2 + 1)) ^ cc_swz) << fx.Int32(2)
                for k16 in range_constexpr(8)
            ]

            def load_a(mt_i, k16_i):
                b0 = a_base_row + k16_c0_dw[k16_i] + fx.Int32(mt_i * 16 * ROW_DW)
                b1 = a_base_row + k16_c1_dw[k16_i] + fx.Int32(mt_i * 16 * ROW_DW)
                return fx.Vector.from_elements(
                    [smem[b0 + fx.Int32(i)] for i in range_constexpr(4)]
                    + [smem[b1 + fx.Int32(i)] for i in range_constexpr(4)],
                    fx.Int32,
                )

            def load_lohi_mt(mt_i):
                q_base = m_blk + fx.Int32(mt_i * 4)
                lo_vec = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                hi_vec = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                if (q_base + fx.Int32(4)) <= m:
                    lo_vec = _gload_v4i32(
                        lo_addr + fx.Int64(q_base) * fx.Int64(4), align=4
                    )
                    hi_vec = _gload_v4i32(
                        hi_addr + fx.Int64(q_base) * fx.Int64(4), align=4
                    )
                else:
                    lt, ht = [], []
                    for qi in range_constexpr(4):
                        q_cur = q_base + fx.Int32(qi)
                        q_safe = (q_cur < m).select(q_cur, fx.Int32(0))
                        lt.append(_gload_i32(lo_addr + fx.Int64(q_safe) * fx.Int64(4)))
                        ht.append(_gload_i32(hi_addr + fx.Int64(q_safe) * fx.Int64(4)))
                    lo_vec = fx.Vector.from_elements(lt, fx.Int32)
                    hi_vec = fx.Vector.from_elements(ht, fx.Int32)
                return [lo_vec[qi] for qi in range_constexpr(4)], [
                    hi_vec[qi] for qi in range_constexpr(4)
                ]

            # Preserve Triton's (h0 + h2) + (h1 + h3) reduction and FMA order.
            def reduce_heads(v, sc, wa, wb, qi):
                d0 = _f32_rtne_bf16_f32_fast(v[2 * qi]) * sc
                d1 = _f32_rtne_bf16_f32_fast(v[2 * qi + 1]) * sc
                r0 = _maxnum_f32(d0, zero_f) * wa
                psum = fx.Float32(
                    fmath.fma(
                        _maxnum_f32(d1, zero_f).ir_value(),
                        wb.ir_value(),
                        r0.ir_value(),
                    )
                )
                return psum + psum.shuffle_xor(16, 32)

            for ns in range(n_strip):
                n_wave_g = n_start + ns * fx.Int32(BN) + wave * fx.Int32(NT * 16)
                n_wave_end = n_wave_g + fx.Int32(NT * 16)
                if n_wave_g < n:
                    n_w_full = n_wave_end <= n
                    w_active = (wg_min_lo < n_wave_end) & (wg_max_hi > n_wave_g)
                    if not w_active:
                        write_masked(n_wave_g, n_w_full)
                    else:
                        k_rsrc = _make_rsrc_uniform(k_addr + fx.Int64(n_wave_g) * skn)
                        k_max_w = n - fx.Int32(1) - n_wave_g
                        k_voffs = []
                        sc_regs = []
                        for nt in range_constexpr(NT):
                            kr = fx.Int32(nt * 16) + cc
                            kr_c = (kr <= k_max_w).select(kr, k_max_w)
                            k_voffs.append(kr_c * fx.Int32(skn) + half * fx.Int32(16))
                            col_c = (n_wave_g + kr < n).select(
                                n_wave_g + kr, n - fx.Int32(1)
                            )
                            sc_regs.append(
                                _gload_f32(sc_addr + fx.Int64(col_c) * fx.Int64(4))
                                * scale_65536
                            )

                        k_raw = [None] * 4
                        k_raw[0] = [
                            _raw_load_v4i32(k_rsrc, k_voffs[nt], 0)
                            for nt in range_constexpr(NT)
                        ]
                        k_raw[1] = [
                            _raw_load_v4i32(k_rsrc, k_voffs[nt], 32)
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
                                    _raw_load_v4i32(k_rsrc, k_voffs[nt], (k32 + 2) * 32)
                                    for nt in range_constexpr(NT)
                                ]
                            kb0_list = []
                            kb1_list = []
                            for nt in range_constexpr(NT):
                                kb0, kb1 = _decode_k16_to_wmma_pair(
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
                                        _wmma_bf16_gfx11(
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

                        if all_inside:
                            # No per-row mask loads inside the causal bounds.
                            for mt in range_constexpr(MT):
                                w_a_l = w_a_pre[mt]
                                w_b_l = w_b_pre[mt]
                                soff_mt = fx.Int32(mt) * mt_soff_step
                                for nt in range_constexpr(NT):
                                    soff = soff_mt + fx.Int32(nt * 64)
                                    sc = sc_regs[nt]
                                    v = accs[mt][nt].load()
                                    out_vals = []
                                    for qi in range_constexpr(4):
                                        out_vals.append(
                                            reduce_heads(
                                                v, sc, w_a_l[qi], w_b_l[qi], qi
                                            )
                                        )
                                    val01 = (half == fx.Int32(0)).select(
                                        out_vals[0], out_vals[1]
                                    )
                                    val23 = (half == fx.Int32(0)).select(
                                        out_vals[2], out_vals[3]
                                    )
                                    _raw_store_i32(
                                        out_rsrc,
                                        voff_r01_cc,
                                        val01.bitcast(fx.Int32),
                                        soff,
                                        out_aux,
                                    )
                                    _raw_store_i32(
                                        out_rsrc,
                                        voff_r23_cc,
                                        val23.bitcast(fx.Int32),
                                        soff,
                                        out_aux,
                                    )
                        else:
                            for mt in range_constexpr(MT):
                                w_a_l = w_a_pre[mt]
                                w_b_l = w_b_pre[mt]
                                lo_l, hi_l = load_lohi_mt(mt)
                                q_base = m_blk + fx.Int32(mt * 4)
                                soff_mt = fx.Int32(mt) * mt_soff_step
                                for nt in range_constexpr(NT):
                                    col_loc = fx.Int32(nt * 16) + cc
                                    col_g = n_wave_g + col_loc
                                    soff = soff_mt + fx.Int32(nt * 64)
                                    sc = sc_regs[nt]
                                    v = accs[mt][nt].load()
                                    out_vals = []
                                    for qi in range_constexpr(4):
                                        logit = reduce_heads(
                                            v, sc, w_a_l[qi], w_b_l[qi], qi
                                        )
                                        in_mask = (col_g >= lo_l[qi]) & (
                                            col_g < hi_l[qi]
                                        )
                                        out_vals.append(in_mask.select(logit, neg_inf))
                                    if tile_full:
                                        val01 = (half == fx.Int32(0)).select(
                                            out_vals[0], out_vals[1]
                                        )
                                        val23 = (half == fx.Int32(0)).select(
                                            out_vals[2], out_vals[3]
                                        )
                                        _raw_store_i32(
                                            out_rsrc,
                                            voff_r01_cc,
                                            val01.bitcast(fx.Int32),
                                            soff,
                                            out_aux,
                                        )
                                        _raw_store_i32(
                                            out_rsrc,
                                            voff_r23_cc,
                                            val23.bitcast(fx.Int32),
                                            soff,
                                            out_aux,
                                        )
                                    elif col_g < n:
                                        val01 = (half == fx.Int32(0)).select(
                                            out_vals[0], out_vals[1]
                                        )
                                        if (q_base + half) < m:
                                            _raw_store_i32(
                                                out_rsrc,
                                                voff_r01_cc,
                                                val01.bitcast(fx.Int32),
                                                soff,
                                                out_aux,
                                            )
                                        val23 = (half == fx.Int32(0)).select(
                                            out_vals[2], out_vals[3]
                                        )
                                        if (q_base + fx.Int32(2) + half) < m:
                                            _raw_store_i32(
                                                out_rsrc,
                                                voff_r23_cc,
                                                val23.bitcast(fx.Int32),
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
        flydsl_fp8_mqa_prefill_gfx1151_kernel(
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


def _supports_mqa_prefill(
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
    # Each descriptor covers just one tile. Tile bases use 64-bit addresses.
    return not (
        scale.dtype != torch.float32
        or weights.dtype != torch.float32
        or lo.dtype != torch.int32
        or hi.dtype != torch.int32
        or any(t.device != q.device for t in (k, scale, weights, lo, hi))
        or 16 * n * 4 >= 1 << 31
        or 15 * q.stride(0) + 3 * q.stride(1) + 128 >= 1 << 31
        or 31 * k.stride(0) + 128 >= 1 << 31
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


def flydsl_fp8_mqa_prefill_logits_gfx1151(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    topk_only: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Compute exact FP32 FP8 MQA prefill indexer logits on gfx1151 via FlyDSL WMMA."""
    if not _supports_mqa_prefill(q, kv, weights, lo, hi):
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

    # Short strips increase parallelism on tails. Longer strips reuse Q.
    bm_q = 16
    bn = 256
    if m <= 32:
        n_strip = 1
    elif n <= 8192:
        n_strip = 3
    else:
        n_strip = 5
    wg_n = n_strip * bn
    grid_m = (m + bm_q - 1) // bm_q
    grid_n = (n + wg_n - 1) // wg_n

    fn = _build_mqa_prefill_gfx1151(weights.is_contiguous(), topk_only)
    fn(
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
