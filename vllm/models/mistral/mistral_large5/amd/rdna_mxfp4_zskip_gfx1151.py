# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K-major MXFP4 W2 with exact zero skipping on gfx1151."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.models.mistral.mistral_large5.amd.flydsl_moe_common_gfx1151 import (
    _NEG_2_LOG2E,
    _raw_load_i32,
    _raw_store_v4i32,
    flydsl_compact_sort,
    flydsl_sum_top10,
)
from vllm.models.mistral.mistral_large5.amd.flydsl_moe_wmma1151_v3 import (
    _build_wmma1151_v3,
)
from vllm.triton_utils import triton
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_SIGN_MASK = 0x80808080 - (1 << 32)
_LO_TAB0 = 0xC0804000 - (1 << 32)
_LO_TAB1 = 0xC0800000 - (1 << 32)

# Route descriptor modes for `_build_zskip_w2_fma` (zero extra sort launches):
_ROUTE_DIRECT = 0  # M == 1: rt = tile_idx, e = topk_ids[tile_idx]
_ROUTE_GROUPS = 1  # M <= 4 (or single-req): reuses W1 `_group_routes` buffer
_ROUTE_SORTED = 2  # 5 <= M <= 48 batch: reuses W1 `flydsl_compact_sort` output


def repack_w2_k_major(
    w2: torch.Tensor, s2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack W2 `[E, N, K//2]` and S2 `[E, N, K//32]` into K-major layout.

    Logical K-major shapes:
      - `w2_km`: `[E, K, N//2]` uint8 where byte `(e, k, m)` holds E2M1 nibble
        `(e, 2*m, k)` in low bits and `(e, 2*m+1, k)` in high bits.
      - `s2_km`: `[E, K//32, N]` uint8 where byte `(e, g, n)` = `s2[e, n, g]`.

    Returned with `.view_as(w2)` and `.view_as(s2)` to preserve parameter shapes
    while leaving the prefill weights untouched.
    """
    E, N, K2 = w2.shape
    K = K2 * 2
    assert N % 2 == 0 and K % 32 == 0
    assert s2.shape == (E, N, K // 32)
    w2_km = torch.empty((E, K, N // 2), dtype=torch.uint8, device=w2.device)
    chunk = 16
    for start in range(0, E, chunk):
        end = min(start + chunk, E)
        wc = w2[start:end]  # [C, N, K//2]
        unp = torch.empty((end - start, N, K), dtype=torch.uint8, device=w2.device)
        unp[:, :, 0::2] = wc & 0x0F
        unp[:, :, 1::2] = wc >> 4
        unp_t = unp.transpose(1, 2)
        w2_km[start:end] = unp_t[:, :, 0::2] | (unp_t[:, :, 1::2] << 4)
    s2_km = s2.transpose(1, 2).contiguous()
    return w2_km.view_as(w2), s2_km.view_as(s2)


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _ballot32(cond):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.ballot.i32", [fx.Boolean(cond).ir_value()], [], []
        )
    )


def _ctz32(val):
    i32 = ir.IntegerType.get_signless(32)
    i1 = ir.IntegerType.get_signless(1)
    zero_i1 = llvm.mlir_constant(ir.IntegerAttr.get(i1, 0))
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.cttz.i32", [fx.Int32(val).ir_value(), zero_i1], [], []
        )
    )


def _popcnt32(val):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.ctpop.i32", [fx.Int32(val).ir_value()], [], [])
    )


def _readlane_i32(val, lane_idx):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32,
            "llvm.amdgcn.readlane",
            [fx.Int32(val).ir_value(), fx.Int32(lane_idx).ir_value()],
            [],
            [],
        )
    )


def _raw_load_u16_as_i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i16 = ir.IntegerType.get_signless(16)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        i16,
        "llvm.amdgcn.raw.ptr.buffer.load.i16",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(llvm.zext(ir.IntegerType.get_signless(32), res))


def _decode_ch8_f32(w_word):
    """Decode 1 i32 (8 E2M1 nibbles for 8 consecutive N channels) -> 8 FP32s."""
    mag0 = w_word & 0x07070707
    sign0 = (w_word << 4) & _SIGN_MASK
    hi0 = _perm(0x40404040, 0x3F3F3F00, mag0) | sign0
    lo0 = _perm(_LO_TAB0, _LO_TAB1, mag0)

    mag1 = (w_word >> 4) & 0x07070707
    sign1 = w_word & _SIGN_MASK
    hi1 = _perm(0x40404040, 0x3F3F3F00, mag1) | sign1
    lo1 = _perm(_LO_TAB0, _LO_TAB1, mag1)

    vals = []
    for j in range_constexpr(4):
        sel = 0x04000C0C + 0x01010000 * j
        vals.append(_perm(hi0, lo0, sel).bitcast(fx.Float32))
        vals.append(_perm(hi1, lo1, sel).bitcast(fx.Float32))
    return vals


def _e8m0_byte_to_f32(sb):
    return (sb == 0).select(fx.Int32(0x400000), sb << 23).bitcast(fx.Float32)


def _rot4(a0, a1, a2, a3, sh):
    s2 = (sh & 2) != 0
    s1 = (sh & 1) != 0
    c0 = s2.select(a2, a0)
    c1 = s2.select(a3, a1)
    c2 = s2.select(a0, a2)
    c3 = s2.select(a1, a3)
    b0 = s1.select(c1, c0)
    b1 = s1.select(c2, c1)
    b2 = s1.select(c3, c2)
    b3 = s1.select(c0, c3)
    return b0, b1, b2, b3


@functools.cache
def _build_zskip_w2_fma(
    ROUTE_MODE: int = _ROUTE_SORTED,
    WAVES: int = 8,
    W_AUX: int = 0,
    OUT_AUX: int = 6,
    ACC_IN_LDS: bool = True,
):
    """Use direct, grouped or sorted routes with the corresponding W1 layout."""
    CH = 8
    N = 768
    K = 4096
    GROUPS = 128
    BATCH_K = 8
    BN_WG = 32 * CH  # 256
    GRID_X = N // BN_WG  # 3
    THREADS = WAVES * 32
    LEAVES_PER_WAVE = 32 // WAVES

    PART_DW = WAVES * BN_WG
    ACC_SLOTS = 2 if WAVES == 8 else 1
    ACC_LDS_DW = (ACC_SLOTS * CH * THREADS) if ACC_IN_LDS else 0
    TOTAL_LDS_DW = PART_DW if PART_DW >= ACC_LDS_DW else ACC_LDS_DW

    @flyc.kernel
    def zskip_w2_fma_kernel(
        a: fx.Tensor,
        w_km: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        aux_routes: fx.Tensor,
        weights: fx.Tensor,
    ):
        ap, wp, sp, op, idp, auxp, wtp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, w_km, s_km, out, ids, aux_routes, weights)
        ]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        bx = fx.block_idx.x
        tile_idx = fx.block_idx.y
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32

        if const_expr(ROUTE_MODE == _ROUTE_DIRECT):
            rt = tile_idx
            e = fx.rocdl.s_buffer_load(idp, tile_idx)
        elif const_expr(ROUTE_MODE == _ROUTE_GROUPS):
            e = fx.rocdl.s_buffer_load(auxp, tile_idx * 2) >> 16
            rt = fx.rocdl.s_buffer_load(auxp, tile_idx * 2 + 1)
        else:
            rt = fx.rocdl.s_buffer_load(auxp, tile_idx)
            e = fx.rocdl.s_buffer_load(idp, rt)

        n_wg_base = bx * BN_WG
        n_lane_base = n_wg_base + lane * CH
        w_n_byte = bx * (BN_WG // 2) + lane * (CH // 2)
        s_n_byte = n_lane_base

        if e < 0:
            if wk == 0:
                z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                dst_b = (rt * N + n_lane_base) * 4
                _raw_store_v4i32(op, dst_b, z4, OUT_AUX)
                _raw_store_v4i32(op, dst_b + 16, z4, OUT_AUX)
        else:
            e_w_base = e * (K * (N // 2)) + w_n_byte
            e_s_base = e * (GROUPS * N) + s_n_byte
            col_base = n_lane_base >> 1
            a_base = rt * (K * 2)

            def load_w_col(k_global):
                return _raw_load_i32(wp, e_w_base + k_global * 384, 0, W_AUX)

            def extract_sf(s_lo, s_hi, r: int):
                if const_expr(r < 4):
                    return _e8m0_byte_to_f32((s_lo >> (8 * r)) & 255)
                return _e8m0_byte_to_f32((s_hi >> (8 * (r - 4))) & 255)

            s_even_r = fx.make_rmem_tensor(1 if ACC_IN_LDS else CH, fx.Float32)
            s_pair_r = fx.make_rmem_tensor(
                1 if (ACC_IN_LDS or WAVES == 16) else CH, fx.Float32
            )
            acc_even_off = tid * CH
            acc_pair_off = (THREADS + tid) * CH

            t_s0 = fx.make_rmem_tensor(CH, fx.Float32)
            t_s1 = fx.make_rmem_tensor(CH, fx.Float32)
            t_s2 = fx.make_rmem_tensor(CH, fx.Float32)

            sc0_lo = fx.make_rmem_tensor(1, fx.Int32)
            sc0_hi = fx.make_rmem_tensor(1, fx.Int32)
            sc1_lo = fx.make_rmem_tensor(1, fx.Int32)
            sc1_hi = fx.make_rmem_tensor(1, fx.Int32)
            sc2_lo = fx.make_rmem_tensor(1, fx.Int32)
            sc2_hi = fx.make_rmem_tensor(1, fx.Int32)
            sc3_lo = fx.make_rmem_tensor(1, fx.Int32)
            sc3_hi = fx.make_rmem_tensor(1, fx.Int32)

            ev = fx.make_rmem_tensor(CH, fx.Float32)
            od = fx.make_rmem_tensor(CH, fx.Float32)
            d8_0 = fx.make_rmem_tensor(CH, fx.Float32)
            d8_1 = fx.make_rmem_tensor(CH, fx.Float32)

            l_start = wk * LEAVES_PER_WAVE

            for li in range(LEAVES_PER_WAVE):
                leaf = l_start + li
                for step in range(4):
                    g_idx = leaf + step * 32
                    s_off = e_s_base + g_idx * N
                    s_l = _raw_load_i32(sp, s_off, 0, 0)
                    s_h = _raw_load_i32(sp, s_off, 4, 0)
                    if step == fx.Int32(0):
                        sc0_lo[0] = s_l
                        sc0_hi[0] = s_h
                    elif step == fx.Int32(1):
                        sc1_lo[0] = s_l
                        sc1_hi[0] = s_h
                    elif step == fx.Int32(2):
                        sc2_lo[0] = s_l
                        sc2_hi[0] = s_h
                    else:
                        sc3_lo[0] = s_l
                        sc3_hi[0] = s_h

                    # Only BF16 bits == 0x0000 (+0.0) are skipped; -0.0 (0x8000),
                    # NaN, Inf, and all nonzero values set their ballot bit.
                    xu = _raw_load_u16_as_i32(
                        ap, a_base + (g_idx * 32 + lane) * 2, 0, 0
                    )
                    x_bits = xu << 16
                    nz_mask = _ballot32(xu != fx.Int32(0))

                    k_g = g_idx * 32
                    d8_0.fill(0)
                    d8_1.fill(0)

                    if nz_mask != fx.Int32(0):
                        cur_q_r = fx.make_rmem_tensor(1, fx.Int32)
                        cur_q_r[0] = fx.Int32(-1)
                        rem_r = fx.make_rmem_tensor(1, fx.Int32)
                        rem_r[0] = nz_mask
                        ev.fill(0)
                        od.fill(0)

                        def flush_and_accum(bi, wi, cq_r, ev_t, od_t, d0_t, d1_t):
                            qi = bi >> 3
                            cq = cq_r[0]
                            if qi != cq:
                                if cq >= fx.Int32(0):
                                    if cq < fx.Int32(2):
                                        for r in range_constexpr(CH):
                                            d0_t[r] = d0_t[r] + (ev_t[r] + od_t[r])
                                    else:
                                        for r in range_constexpr(CH):
                                            d1_t[r] = d1_t[r] + (ev_t[r] + od_t[r])
                                    ev_t.fill(0)
                                    od_t.fill(0)
                                cq_r[0] = qi
                            wv = _decode_ch8_f32(wi)
                            xv = _readlane_i32(x_bits, bi).bitcast(fx.Float32)  # noqa: B023
                            if (bi & 1) == 0:
                                for r in range_constexpr(CH):
                                    ev_t[r] = fx.Float32(
                                        fmath.fma(
                                            wv[r].ir_value(),
                                            xv.ir_value(),
                                            ev_t[r].ir_value(),
                                        )
                                    )
                            else:
                                for r in range_constexpr(CH):
                                    od_t[r] = fx.Float32(
                                        fmath.fma(
                                            wv[r].ir_value(),
                                            xv.ir_value(),
                                            od_t[r].ir_value(),
                                        )
                                    )

                        def run_tail3(mask_v, cq_r, ev_t, od_t, d0_t, d1_t):
                            if mask_v != fx.Int32(0):
                                u0 = _ctz32(mask_v)
                                um1 = mask_v & (mask_v - fx.Int32(1))
                                uh1 = um1 != fx.Int32(0)
                                u1 = _ctz32(um1)
                                um2 = um1 & (um1 - fx.Int32(1))
                                uh2 = uh1 & (um2 != fx.Int32(0))
                                u2 = _ctz32(um2)
                                uw0 = load_w_col(k_g + u0)  # noqa: B023
                                uw1_r = fx.make_rmem_tensor(1, fx.Int32)
                                uw2_r = fx.make_rmem_tensor(1, fx.Int32)
                                if uh1:
                                    uw1_r[0] = load_w_col(k_g + u1)  # noqa: B023
                                if uh2:
                                    uw2_r[0] = load_w_col(k_g + u2)  # noqa: B023
                                fx.rocdl.sched_barrier(0)
                                flush_and_accum(u0, uw0, cq_r, ev_t, od_t, d0_t, d1_t)
                                if uh1:
                                    flush_and_accum(
                                        u1, uw1_r[0], cq_r, ev_t, od_t, d0_t, d1_t
                                    )
                                if uh2:
                                    flush_and_accum(
                                        u2, uw2_r[0], cq_r, ev_t, od_t, d0_t, d1_t
                                    )

                        w_buf = fx.make_rmem_tensor(BATCH_K, fx.Int32)
                        b_buf = fx.make_rmem_tensor(BATCH_K, fx.Int32)
                        n_iters = _popcnt32(nz_mask) >> 3
                        for _it in range(n_iters):
                            m_cur = rem_r[0]
                            for j in range_constexpr(BATCH_K):
                                bj = _ctz32(m_cur)
                                b_buf[j] = bj
                                m_cur = m_cur & (m_cur - fx.Int32(1))
                            rem_r[0] = m_cur
                            for j in range_constexpr(BATCH_K):
                                w_buf[j] = load_w_col(k_g + b_buf[j])
                            fx.rocdl.sched_barrier(0)
                            for j in range_constexpr(BATCH_K):
                                flush_and_accum(
                                    b_buf[j], w_buf[j], cur_q_r, ev, od, d8_0, d8_1
                                )

                        m_t = rem_r[0]
                        if m_t != fx.Int32(0):
                            if _popcnt32(m_t) >= fx.Int32(4):
                                qb0 = _ctz32(m_t)
                                qm1 = m_t & (m_t - fx.Int32(1))
                                qb1 = _ctz32(qm1)
                                qm2 = qm1 & (qm1 - fx.Int32(1))
                                qb2 = _ctz32(qm2)
                                qm3 = qm2 & (qm2 - fx.Int32(1))
                                qb3 = _ctz32(qm3)
                                rem_r[0] = qm3 & (qm3 - fx.Int32(1))
                                qw0 = load_w_col(k_g + qb0)
                                qw1 = load_w_col(k_g + qb1)
                                qw2 = load_w_col(k_g + qb2)
                                qw3 = load_w_col(k_g + qb3)
                                fx.rocdl.sched_barrier(0)
                                flush_and_accum(qb0, qw0, cur_q_r, ev, od, d8_0, d8_1)
                                flush_and_accum(qb1, qw1, cur_q_r, ev, od, d8_0, d8_1)
                                flush_and_accum(qb2, qw2, cur_q_r, ev, od, d8_0, d8_1)
                                flush_and_accum(qb3, qw3, cur_q_r, ev, od, d8_0, d8_1)
                            run_tail3(rem_r[0], cur_q_r, ev, od, d8_0, d8_1)

                        cq_f = cur_q_r[0]
                        if cq_f >= fx.Int32(0):
                            if cq_f < fx.Int32(2):
                                for r in range_constexpr(CH):
                                    d8_0[r] = d8_0[r] + (ev[r] + od[r])
                            else:
                                for r in range_constexpr(CH):
                                    d8_1[r] = d8_1[r] + (ev[r] + od[r])

                    if step == fx.Int32(0):
                        for r in range_constexpr(CH):
                            t_s0[r] = d8_0[r] + d8_1[r]
                    elif step == fx.Int32(1):
                        for r in range_constexpr(CH):
                            t_s1[r] = d8_0[r] + d8_1[r]
                    elif step == fx.Int32(2):
                        for r in range_constexpr(CH):
                            t_s2[r] = d8_0[r] + d8_1[r]
                    else:
                        for r in range_constexpr(CH):
                            d8_0[r] = d8_0[r] + d8_1[r]

                # Match the staggered FMA order in rdna_mxfp4_flydsl.py.
                s0_lo, s1_lo, s2_lo, s3_lo = (
                    sc0_lo[0],
                    sc1_lo[0],
                    sc2_lo[0],
                    sc3_lo[0],
                )
                s0_hi, s1_hi, s2_hi, s3_hi = (
                    sc0_hi[0],
                    sc1_hi[0],
                    sc2_hi[0],
                    sc3_hi[0],
                )
                for r in range_constexpr(CH):
                    col_r = col_base + (r // 2)
                    sh = ((col_r >> 2) + (col_r & 3)) & 3
                    bs0, bs1, bs2, bs3 = _rot4(
                        extract_sf(s0_lo, s0_hi, r),
                        extract_sf(s1_lo, s1_hi, r),
                        extract_sf(s2_lo, s2_hi, r),
                        extract_sf(s3_lo, s3_hi, r),
                        sh,
                    )
                    bt0, bt1, bt2, bt3 = _rot4(t_s0[r], t_s1[r], t_s2[r], d8_0[r], sh)
                    v = fx.Float32(
                        fmath.fma(
                            bt0.ir_value(), bs0.ir_value(), fx.Float32(0.0).ir_value()
                        )
                    )
                    v = fx.Float32(
                        fmath.fma(bt1.ir_value(), bs1.ir_value(), v.ir_value())
                    )
                    v = fx.Float32(
                        fmath.fma(bt2.ir_value(), bs2.ir_value(), v.ir_value())
                    )
                    v = fx.Float32(
                        fmath.fma(bt3.ir_value(), bs3.ir_value(), v.ir_value())
                    )
                    d8_1[r] = v

                # Exact binary-tree leaf reduction; reuse t_s0 on final leaf
                if const_expr(LEAVES_PER_WAVE == 2):
                    if li == fx.Int32(0):
                        if const_expr(ACC_IN_LDS):
                            for r in range_constexpr(CH):
                                fx.ptr_store(
                                    d8_1[r].bitcast(fx.Int32),
                                    smem_ptr + (acc_even_off + r),
                                )
                        else:
                            for r in range_constexpr(CH):
                                s_even_r[r] = d8_1[r]
                    else:
                        if const_expr(ACC_IN_LDS):
                            for r in range_constexpr(CH):
                                t_s0[r] = (
                                    smem[acc_even_off + r].bitcast(fx.Float32) + d8_1[r]
                                )
                        else:
                            for r in range_constexpr(CH):
                                t_s0[r] = s_even_r[r] + d8_1[r]
                else:
                    if (li & 1) == 0:
                        if const_expr(ACC_IN_LDS):
                            for r in range_constexpr(CH):
                                fx.ptr_store(
                                    d8_1[r].bitcast(fx.Int32),
                                    smem_ptr + (acc_even_off + r),
                                )
                        else:
                            for r in range_constexpr(CH):
                                s_even_r[r] = d8_1[r]
                    else:
                        if (li & 2) == 0:
                            if const_expr(ACC_IN_LDS):
                                for r in range_constexpr(CH):
                                    pv = (
                                        smem[acc_even_off + r].bitcast(fx.Float32)
                                        + d8_1[r]
                                    )
                                    fx.ptr_store(
                                        pv.bitcast(fx.Int32),
                                        smem_ptr + (acc_pair_off + r),
                                    )
                            else:
                                for r in range_constexpr(CH):
                                    s_pair_r[r] = s_even_r[r] + d8_1[r]
                        else:
                            if const_expr(ACC_IN_LDS):
                                for r in range_constexpr(CH):
                                    t_s0[r] = smem[acc_pair_off + r].bitcast(
                                        fx.Float32
                                    ) + (
                                        smem[acc_even_off + r].bitcast(fx.Float32)
                                        + d8_1[r]
                                    )
                            else:
                                for r in range_constexpr(CH):
                                    t_s0[r] = s_pair_r[r] + (s_even_r[r] + d8_1[r])

            if const_expr(ACC_IN_LDS):
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            lds_w_off = wk * BN_WG + lane * CH
            for r in range_constexpr(CH):
                fx.ptr_store(t_s0[r].bitcast(fx.Int32), smem_ptr + (lds_w_off + r))
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            if const_expr(WAVES == 16):
                if wk < fx.Int32(8):
                    o0 = (wk * 2) * BN_WG + lane * CH
                    o1 = (wk * 2 + 1) * BN_WG + lane * CH
                    for r in range_constexpr(CH):
                        s_v = smem[o0 + r].bitcast(fx.Float32) + smem[o1 + r].bitcast(
                            fx.Float32
                        )
                        fx.ptr_store(s_v.bitcast(fx.Int32), smem_ptr + (o0 + r))
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            if wk == 0:
                wt = fx.rocdl.s_buffer_load(wtp, rt).bitcast(fx.Float32)
                out_i32 = []
                stride = (2 * BN_WG) if const_expr(WAVES == 16) else BN_WG
                for r in range_constexpr(CH):
                    base_r = lane * CH + r
                    p0 = smem[base_r].bitcast(fx.Float32)
                    p1 = smem[base_r + stride].bitcast(fx.Float32)
                    p2 = smem[base_r + 2 * stride].bitcast(fx.Float32)
                    p3 = smem[base_r + 3 * stride].bitcast(fx.Float32)
                    p4 = smem[base_r + 4 * stride].bitcast(fx.Float32)
                    p5 = smem[base_r + 5 * stride].bitcast(fx.Float32)
                    p6 = smem[base_r + 6 * stride].bitcast(fx.Float32)
                    p7 = smem[base_r + 7 * stride].bitcast(fx.Float32)
                    tot = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
                    out_i32.append((tot * wt).bitcast(fx.Int32))
                dst_b = (rt * N + n_lane_base) * 4
                _raw_store_v4i32(
                    op, dst_b, fx.Vector.from_elements(out_i32[0:4], fx.Int32), OUT_AUX
                )
                _raw_store_v4i32(
                    op,
                    dst_b + 16,
                    fx.Vector.from_elements(out_i32[4:8], fx.Int32),
                    OUT_AUX,
                )

    @flyc.jit
    def go(
        a: fx.Tensor,
        w_km: fx.Tensor,
        s_km: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        aux_routes: fx.Tensor,
        weights: fx.Tensor,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        zskip_w2_fma_kernel(a, w_km, s_km, out, ids, aux_routes, weights).launch(
            grid=(GRID_X, routes), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def rdna_mxfp4_experts_zskip_gfx1151(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode only. The K-major copy is incompatible with prefill kernels."""
    tokens, hidden = x.shape
    assert tokens <= 48
    if not tokens:
        return x.new_empty(x.shape) if output is None else output

    from .rdna_mxfp4 import _decode_matmul, _group_routes, reduce_experts
    from .rdna_mxfp4_flydsl_gfx1151 import supports_gfx1151_batch_moe

    topk = topk_ids.shape[1]
    routes = tokens * topk
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    x_contig = x.contiguous()
    stream = torch.cuda.current_stream()

    # Path A: 5 <= M <= 48 multi-request batch verify (WMMA W1 + zskip FMA W2)
    if (
        5 <= tokens <= 48
        and (
            output is None
            or (
                output.dtype == x.dtype
                and output.is_contiguous()
                and output.numel() == x.numel()
            )
        )
        and supports_gfx1151_batch_moe(
            x_contig, w1, s1, w2, s2, topk_ids, topk_weights, clamp_scale
        )
    ):
        w1_waves = 4 if tokens <= 16 else 8
        max_mt = 1 if tokens <= 16 else 3
        tile_m = max_mt * 16
        tile_meta, tile_off, sorted_routes, num_tiles = flydsl_compact_sort(
            topk_ids, tile_m, 512
        )
        act = torch.empty((routes, 4096), device=x.device, dtype=torch.bfloat16)
        w1_fn = _build_wmma1151_v3(4096, 768, 10, False, w1_waves, max_mt)
        inv_clamp = 1.0 / float(clamp_scale)
        w1_fn(
            x_contig.view(-1).view(torch.int32),
            w1.view(-1).view(torch.int32),
            s1.view(-1).view(torch.int32),
            act.view(-1),
            tile_meta,
            tile_off,
            sorted_routes,
            num_tiles,
            topk_weights.view(-1).view(torch.int32),
            float(clamp_scale),
            inv_clamp,
            _NEG_2_LOG2E * inv_clamp,
            routes,
            stream,
        )
        down = torch.empty((routes, hidden), device=x.device, dtype=torch.float32)
        w2_fn = _build_zskip_w2_fma(_ROUTE_SORTED, 8, 0, 6, True)
        w2_fn(
            act.view(-1).view(torch.int32),
            w2.view(-1).view(torch.int32),
            s2.view(-1),
            down.view(-1),
            topk_ids.view(-1),
            sorted_routes,
            topk_weights.view(-1),
            routes,
            stream,
        )
        if output is None:
            output = torch.empty_like(x_contig)
        flydsl_sum_top10(down, tokens, hidden, output)
        return output

    # Path B: M == 1..4 (and single-request 5 <= M <= 48)
    groups = None
    if tokens >= 2 and topk_ids.dtype == torch.int32:
        groups = topk_ids.new_empty((routes, 2))
        _group_routes[(routes,)](
            topk_ids,
            groups,
            routes,
            triton.next_power_of_2(routes),
            num_warps=1,
        )
    act = torch.empty((routes, w1.shape[1]), device=x.device, dtype=x.dtype)
    _decode_matmul(
        x_contig,
        w1,
        s1,
        act,
        topk_ids,
        topk_weights,
        clamp_scale,
        False,
        groups=groups,
    )
    down = torch.empty((routes, hidden), device=x.device, dtype=torch.float32)
    if tokens == 1:
        w2_fn = _build_zskip_w2_fma(_ROUTE_DIRECT, 16, 6, 0, False)
        aux_buf = topk_ids.view(-1)
    elif groups is not None:
        w2_fn = _build_zskip_w2_fma(_ROUTE_GROUPS, 8, 0, 6, True)
        aux_buf = groups.view(-1)
    else:
        w2_fn = _build_zskip_w2_fma(_ROUTE_DIRECT, 8, 0, 6, True)
        aux_buf = topk_ids.view(-1)
    w2_fn(
        act.contiguous().view(-1).view(torch.int32),
        w2.view(-1).view(torch.int32),
        s2.view(-1),
        down.view(-1),
        topk_ids.view(-1),
        aux_buf,
        topk_weights.view(-1),
        routes,
        stream,
    )
    return reduce_experts(down, x, topk, output, True)
