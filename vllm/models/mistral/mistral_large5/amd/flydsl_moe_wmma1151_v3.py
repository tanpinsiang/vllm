# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped gfx1151 WMMA experts with coalesced weights and up to three row tiles."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .flydsl_moe_common_gfx1151 import (
    _NEG_2_LOG2E,
    _activate_hw,
    _decode_mxfp4_word_fast,
    _decode_mxfp4_word_slow,
    _make_b_pair_gfx11,
    _make_mxfp4_perm_tables,
    _pack_bf16_pair,
    _perm,
    _raw_load_i32,
    _raw_load_v4i32,
    _raw_store_v4i32,
    _wave32_any,
    _wmma_bf16_gfx11,
    flydsl_compact_sort,
    flydsl_sum_top10,
)


@functools.cache
def _build_wmma1151_v3(
    N: int,
    K: int,
    TOPK: int,
    DOWN: bool,
    WAVES: int,
    MAX_MT: int,
):
    BK = 256
    assert K % BK == 0 and K >= BK
    assert MAX_MT in (1, 3)
    assert not DOWN or K == 4096
    NT = 1
    W_AUX, S_AUX, OUT_AUX = 6, 0, 0
    TILE_M = MAX_MT * 16
    BN_WAVE = NT * 16
    BN_WG = WAVES * BN_WAVE
    assert N % BN_WG == 0
    GRID_X = N // BN_WG
    STEPS = K // BK
    THREADS = WAVES * 32
    KB_PER_BK = BK // 32  # 8

    # LDS layout (all 16B-aligned, bank-conflict-free):
    #   W_LDS  : WAVES * NT * 16 * 36 = WAVES * NT * 576 dw (2,304 B / tile)
    #   S_LDS  : WAVES * NT * 32 dw (128 B / tile)
    #   X_LDS  : 16 * 132 = 2,112 dw (8,448 B)
    #   RT_LDS : 48 dw + ROW_LDS : 48 dw = 96 dw (384 B)
    # Totals (gfx1151 = 64 KiB LDS/CU):
    #   WAVES=1, NT=1 -> 11,264 B (5 WGs/CU =  5 waves/CU)
    #   WAVES=2, NT=1 -> 13,696 B (4 WGs/CU =  8 waves/CU)
    #   WAVES=4, NT=1 -> 18,560 B (3 WGs/CU = 12 waves/CU)
    #   WAVES=8, NT=1 -> 28,288 B (2 WGs/CU = 16 waves/CU)
    W_ROW_DW = 36
    W_TILE_DW = 16 * W_ROW_DW  # 576
    S_TILE_DW = 32
    X_ROW_DW = 132
    W_TOTAL_DW = WAVES * NT * W_TILE_DW
    S_BASE_DW = W_TOTAL_DW
    S_TOTAL_DW = WAVES * NT * S_TILE_DW
    X_BASE_DW = S_BASE_DW + S_TOTAL_DW
    X_TOTAL_DW = 16 * X_ROW_DW  # 2,112
    RT_BASE_DW = X_BASE_DW + X_TOTAL_DW
    ROW_BASE_DW = RT_BASE_DW + 48
    TOTAL_LDS_DW = ROW_BASE_DW + 48

    @flyc.kernel
    def rdna_mxfp4_wmma1151_v3(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        weights: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
    ):
        ap, wp, sp, op, tmeta, toff, sroutes, ntiles_p, wtp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w,
                s,
                out,
                tile_meta,
                tile_off,
                sorted_routes,
                num_tiles,
                weights,
            )
        ]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        ntiles = fx.rocdl.s_buffer_load(ntiles_p, 0)

        w_wave_lds = wk * (NT * W_TILE_DW)
        s_wave_lds = S_BASE_DW + wk * (NT * S_TILE_DW)

        # Full 128B-line coalesced W load: 4 rows/load x 8 lanes/row (128 B/row).
        w_r = lane // 8  # 0..3
        w_c = lane % 8  # 0..7
        s_r = lane // 2  # 0..15
        s_c = lane % 2  # 0..1

        def run_task(bx, tile_idx):
            meta = fx.rocdl.s_buffer_load(tmeta, tile_idx)
            e = meta >> 16
            t_cnt = meta & 65535
            base_off = fx.rocdl.s_buffer_load(toff, tile_idx)
            n_wave_base = (bx * WAVES + wk) * BN_WAVE

            # Collaboratively stage up to TILE_M route slots & input rows.
            for r_it in range(tid, TILE_M, THREADS):
                if r_it < t_cnt:
                    rt_i = _raw_load_i32(sroutes, (base_off + r_it) * 4, 0, 0)
                    fx.ptr_store(rt_i, smem_ptr + (RT_BASE_DW + r_it))
                    if const_expr(DOWN):
                        fx.ptr_store(rt_i, smem_ptr + (ROW_BASE_DW + r_it))
                    elif const_expr(TOPK == 10):
                        fx.ptr_store(
                            (rt_i * 52429) >> 19, smem_ptr + (ROW_BASE_DW + r_it)
                        )
                    else:
                        fx.ptr_store(rt_i // TOPK, smem_ptr + (ROW_BASE_DW + r_it))
                else:
                    fx.ptr_store(fx.Int32(0), smem_ptr + (RT_BASE_DW + r_it))
                    fx.ptr_store(fx.Int32(0), smem_ptr + (ROW_BASE_DW + r_it))
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            if e < 0:
                z4 = fx.Vector.from_elements(
                    [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
                )
                for mt in range_constexpr(MAX_MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        rt = smem[RT_BASE_DW + m_idx]
                        for nt in range_constexpr(NT):
                            n_col = n_wave_base + nt * 16 + half * 8
                            if const_expr(DOWN):
                                _raw_store_v4i32(op, (rt * N + n_col) * 4, z4, OUT_AUX)
                                _raw_store_v4i32(
                                    op, (rt * N + n_col + 4) * 4, z4, OUT_AUX
                                )
                            else:
                                _raw_store_v4i32(op, (rt * N + n_col) * 2, z4, OUT_AUX)
            else:
                e_n_wave = e * N + n_wave_base
                w_row_stride_b = K // 2
                s_row_stride_b = K // 32
                w_g_bases = [
                    (e_n_wave + nt * 16 + w_r) * w_row_stride_b + w_c * 16
                    for nt in range_constexpr(NT)
                ]
                s_g_bases = [
                    (e_n_wave + nt * 16 + s_r) * s_row_stride_b + s_c * 4
                    for nt in range_constexpr(NT)
                ]

                # W2 rotates its 16 K blocks by expert and output block only.
                # The same row keeps its reduction order at every batch width.
                st0 = (
                    (bx * 7 + e * 3) & (STEPS - 1) if const_expr(DOWN) else fx.Int32(0)
                )

                def step_k(s_idx):
                    if const_expr(DOWN):
                        return (s_idx + st0) & (STEPS - 1)
                    return s_idx

                def issue_w(k_step):
                    k_b = k_step * (BK // 2)
                    out_w = []
                    for nt in range_constexpr(NT):
                        for g in range_constexpr(4):
                            out_w.append(
                                _raw_load_v4i32(
                                    wp,
                                    w_g_bases[nt] + k_b,
                                    (4 * g) * w_row_stride_b,
                                    W_AUX,
                                )
                            )
                    return out_w

                def store_w_lds(w_regs):
                    for nt in range_constexpr(NT):
                        t_base = w_wave_lds + nt * W_TILE_DW
                        for g in range_constexpr(4):
                            dst = t_base + (4 * g + w_r) * W_ROW_DW + w_c * 4
                            fx.ptr_store(w_regs[nt * 4 + g], smem_ptr + dst)

                def issue_s(k_step):
                    k_sb = k_step * (BK // 32)
                    return [
                        _raw_load_i32(sp, s_g_bases[nt] + k_sb, 0, S_AUX)
                        for nt in range_constexpr(NT)
                    ]

                def store_s_lds(s_regs):
                    for nt in range_constexpr(NT):
                        t_base = s_wave_lds + nt * S_TILE_DW
                        fx.ptr_store(s_regs[nt], smem_ptr + (t_base + s_r * 2 + s_c))

                def load_x_mt(k_step, mt_idx, mt_rows):
                    k_b = k_step * (BK * 2)
                    active_chunks = mt_rows << 5
                    m_base = mt_idx * 16
                    for cid in range(tid, active_chunks, THREADS):
                        xr = cid >> 5
                        xc = cid & 31
                        x_row = smem[ROW_BASE_DW + m_base + xr]
                        xv = _raw_load_v4i32(
                            ap, x_row * (K * 2) + k_b + (xc << 4), 0, 0
                        )
                        fx.ptr_store(
                            xv, smem_ptr + (X_BASE_DW + xr * X_ROW_DW + (xc << 2))
                        )

                def load_x_frag(x_lds_row, k16_idx):
                    # Both wave halves read the same 16 BF16 values.
                    off = x_lds_row + k16_idx * 8
                    return fx.Vector.from_elements(
                        [smem[off + i] for i in range_constexpr(8)], fx.Int32
                    )

                def read_scales_lds():
                    sw0_l = []
                    sw1_l = []
                    any_e = fx.Boolean(False)
                    for nt in range_constexpr(NT):
                        s_base = s_wave_lds + nt * S_TILE_DW + cc * 2
                        sw0 = smem[s_base]
                        sw1 = smem[s_base + 1]
                        sw0_l.append(sw0)
                        sw1_l.append(sw1)
                        for bi in range_constexpr(4):
                            b0 = (sw0 >> (bi * 8)) & 255
                            b1 = (sw1 >> (bi * 8)) & 255
                            any_e = (
                                any_e | (b0 < 2) | (b0 > 252) | (b1 < 2) | (b1 > 252)
                            )
                    return sw0_l, sw1_l, _wave32_any(any_e)

                def compute_mt(sw0_l, sw1_l, is_edge, acc_row, mt_rows):
                    cc_safe = (cc < mt_rows).select(cc, fx.Int32(0))
                    x_lds_row = X_BASE_DW + cc_safe * X_ROW_DW
                    if is_edge:
                        for kb in range(KB_PER_BK):
                            xf0 = load_x_frag(x_lds_row, kb * 2)
                            xf1 = load_x_frag(x_lds_row, kb * 2 + 1)
                            hi_sw = (fx.Int32(kb) >> 2) != 0
                            shift = (kb & 3) * 8
                            for nt in range_constexpr(NT):
                                sw = fx.Int32(hi_sw.select(sw1_l[nt], sw0_l[nt]))
                                sb = (sw >> shift) & 255
                                sf = (
                                    (sb == 0)
                                    .select(fx.Int32(0x400000), sb << 23)
                                    .bitcast(fx.Float32)
                                )
                                w_off = (
                                    w_wave_lds + nt * W_TILE_DW + cc * W_ROW_DW + kb * 4
                                )
                                w_a = smem[w_off + half * 2]
                                w_b = smem[w_off + half * 2 + 1]
                                raw8 = _decode_mxfp4_word_slow(
                                    w_a, sf
                                ) + _decode_mxfp4_word_slow(w_b, sf)
                                wf0, wf1 = _make_b_pair_gfx11(raw8, half)
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf0, xf0, acc_row[nt].load())
                                )
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf1, xf1, acc_row[nt].load())
                                )
                    else:
                        for kb in range(KB_PER_BK):
                            xf0 = load_x_frag(x_lds_row, kb * 2)
                            xf1 = load_x_frag(x_lds_row, kb * 2 + 1)
                            hi_sw = (fx.Int32(kb) >> 2) != 0
                            shift = (kb & 3) * 8
                            for nt in range_constexpr(NT):
                                sw = fx.Int32(hi_sw.select(sw1_l[nt], sw0_l[nt]))
                                sb = (sw >> shift) & 255
                                ht0, ht1, lt0, lt1 = _make_mxfp4_perm_tables(sb)
                                w_off = (
                                    w_wave_lds + nt * W_TILE_DW + cc * W_ROW_DW + kb * 4
                                )
                                w_a = smem[w_off + half * 2]
                                w_b = smem[w_off + half * 2 + 1]
                                raw8 = _decode_mxfp4_word_fast(
                                    w_a, ht0, ht1, lt0, lt1
                                ) + _decode_mxfp4_word_fast(w_b, ht0, ht1, lt0, lt1)
                                wf0, wf1 = _make_b_pair_gfx11(raw8, half)
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf0, xf0, acc_row[nt].load())
                                )
                                acc_row[nt].store(
                                    _wmma_bf16_gfx11(wf1, xf1, acc_row[nt].load())
                                )

                def store_epilogue(accs_grid, active_mt):
                    # Pack even and odd WMMA columns across wave halves
                    # so each lane writes eight consecutive values.
                    for mt in range_constexpr(active_mt):
                        m_idx = mt * 16 + cc
                        rt = smem[RT_BASE_DW + m_idx]
                        if const_expr(DOWN):
                            wt = _raw_load_i32(wtp, rt * 4, 0, 0).bitcast(fx.Float32)
                            for nt in range_constexpr(NT):
                                acc_m = accs_grid[mt][nt]
                                v = [
                                    (acc_m[j] * wt).bitcast(fx.Int32)
                                    for j in range_constexpr(8)
                                ]
                                r = [
                                    ((half == 0).select(v[4 + k], v[k])).shuffle_xor(
                                        16, 32
                                    )
                                    for k in range_constexpr(4)
                                ]
                                ev = [
                                    (half == 0).select(v[k], r[k])
                                    for k in range_constexpr(4)
                                ]
                                od = [
                                    (half == 0).select(r[k], v[4 + k])
                                    for k in range_constexpr(4)
                                ]
                                v_lo = fx.Vector.from_elements(
                                    [ev[0], od[0], ev[1], od[1]], fx.Int32
                                )
                                v_hi = fx.Vector.from_elements(
                                    [ev[2], od[2], ev[3], od[3]], fx.Int32
                                )
                                if m_idx < t_cnt:
                                    n_col = n_wave_base + nt * 16 + half * 8
                                    _raw_store_v4i32(
                                        op, (rt * N + n_col) * 4, v_lo, OUT_AUX
                                    )
                                    _raw_store_v4i32(
                                        op, (rt * N + n_col + 4) * 4, v_hi, OUT_AUX
                                    )
                        else:
                            for nt in range_constexpr(NT):
                                acc_m = accs_grid[mt][nt]
                                act_bf = [
                                    _activate_hw(
                                        acc_m[j],
                                        clamp,
                                        inv_clamp,
                                        neg_2log2e_inv_clamp,
                                    )
                                    for j in range_constexpr(8)
                                ]
                                q0 = _pack_bf16_pair(act_bf[0], act_bf[1])
                                q1 = _pack_bf16_pair(act_bf[2], act_bf[3])
                                q2 = _pack_bf16_pair(act_bf[4], act_bf[5])
                                q3 = _pack_bf16_pair(act_bf[6], act_bf[7])
                                r0 = ((half == 0).select(q2, q0)).shuffle_xor(16, 32)
                                r1 = ((half == 0).select(q3, q1)).shuffle_xor(16, 32)
                                ev0 = (half == 0).select(q0, r0)
                                ev1 = (half == 0).select(q1, r1)
                                od0 = (half == 0).select(r0, q2)
                                od1 = (half == 0).select(r1, q3)
                                v_out = fx.Vector.from_elements(
                                    [
                                        _perm(od0, ev0, 0x05040100),
                                        _perm(od0, ev0, 0x07060302),
                                        _perm(od1, ev1, 0x05040100),
                                        _perm(od1, ev1, 0x07060302),
                                    ],
                                    fx.Int32,
                                )
                                if m_idx < t_cnt:
                                    n_col = n_wave_base + nt * 16 + half * 8
                                    _raw_store_v4i32(
                                        op, (rt * N + n_col) * 2, v_out, OUT_AUX
                                    )

                def run_tier(active_mt):
                    accs = [
                        [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                        for _ in range(active_mt)
                    ]
                    for mt in range_constexpr(active_mt):
                        for nt in range_constexpr(NT):
                            accs[mt][nt].fill(0)

                    mt_rows_list = []
                    for mt in range_constexpr(active_mt):
                        rem = t_cnt - fx.Int32(mt * 16)
                        clamped = (rem > fx.Int32(16)).select(fx.Int32(16), rem)
                        mt_rows_list.append(clamped)

                    for step in range(STEPS):
                        k_cur = step_k(step)
                        w_c_reg = issue_w(k_cur)
                        s_c_reg = issue_s(k_cur)
                        load_x_mt(k_cur, 0, mt_rows_list[0])
                        store_w_lds(w_c_reg)
                        store_s_lds(s_c_reg)
                        fx.barrier(
                            address_spaces=lds_spaces,
                            scope=gpu.BarrierScope.Workgroup,
                        )
                        sw0, sw1, is_e = read_scales_lds()
                        compute_mt(sw0, sw1, is_e, accs[0], mt_rows_list[0])
                        for mt in range_constexpr(1, active_mt):
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                            load_x_mt(k_cur, mt, mt_rows_list[mt])
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                            compute_mt(sw0, sw1, is_e, accs[mt], mt_rows_list[mt])
                        if step + 1 < STEPS:
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )

                    store_epilogue(accs, active_mt)

                if const_expr(MAX_MT == 1):
                    run_tier(1)
                else:
                    if t_cnt <= 16:
                        run_tier(1)
                    elif t_cnt <= 32:
                        run_tier(2)
                    else:
                        run_tier(3)

        tile_idx = fx.block_idx.y
        bx = fx.block_idx.x
        if tile_idx < ntiles:
            run_task(bx, tile_idx)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        weights: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        max_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        grid = (GRID_X, max_tiles)
        rdna_mxfp4_wmma1151_v3(
            a,
            w,
            s,
            out,
            tile_meta,
            tile_off,
            sorted_routes,
            num_tiles,
            weights,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
        ).launch(grid=grid, block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def flydsl_wmma1151_v3_experts(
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
    w1_waves: int,
    max_mt: int,
) -> torch.Tensor:
    tokens, hidden = x.shape
    topk = topk_ids.shape[1]
    routes = tokens * topk
    n1, n2 = w1.shape[1], w2.shape[1]
    stream = torch.cuda.current_stream()

    x_c = x.contiguous()
    topk_ids_c = topk_ids.contiguous()
    topk_weights_c = topk_weights.contiguous()

    tile_m = max_mt * 16
    tile_meta, tile_off, sorted_routes, num_tiles = flydsl_compact_sort(
        topk_ids_c, tile_m, w1.shape[0]
    )

    inv_clamp = 1.0 / float(clamp_scale)
    neg_k = _NEG_2_LOG2E * inv_clamp

    act = torch.empty((routes, n1), device=x.device, dtype=x.dtype)
    fn1 = _build_wmma1151_v3(n1, hidden, topk, False, w1_waves, max_mt)
    fn1(
        x_c.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        s1.view(-1).view(torch.int32),
        act.view(-1),
        tile_meta,
        tile_off,
        sorted_routes,
        num_tiles,
        topk_weights_c.view(-1).view(torch.int32),
        float(clamp_scale),
        inv_clamp,
        neg_k,
        routes,
        stream,
    )

    down = torch.empty((routes, n2), device=x.device, dtype=torch.float32)
    fn2 = _build_wmma1151_v3(n2, n1, topk, True, 2, max_mt)
    fn2(
        act.view(-1).view(torch.int32),
        w2.view(-1).view(torch.int32),
        s2.view(-1).view(torch.int32),
        down.view(-1),
        tile_meta,
        tile_off,
        sorted_routes,
        num_tiles,
        topk_weights_c.view(-1).view(torch.int32),
        float(clamp_scale),
        inv_clamp,
        neg_k,
        routes,
        stream,
    )

    out = x.new_empty(x.shape) if output is None else output
    if not flydsl_sum_top10(down, tokens, hidden, out):
        raise ValueError("Invalid gfx1151 expert reduction buffers")
    return out
