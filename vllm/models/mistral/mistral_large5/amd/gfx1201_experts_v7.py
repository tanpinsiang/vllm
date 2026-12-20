# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact TP2 MXFP4 prefill for gfx1201.

Group routes by expert once. Both projections use the same unpadded row
order, and route_pos restores the original top-10 order during reduction.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from . import rdna_decode
from .gfx1201_experts import (
    _LO_EVEN0,
    _LO_EVEN1,
    _LO_ODD0,
    _LO_ODD1,
    _NEG_2_LOG2E,
    _SIGN_BYTES,
    _activate_hw,
    _decode_mxfp4_word_slow,
    _pack_bf16_pair,
    _perm,
    _raw_load_i32,
    _raw_load_v4i32,
    _store_raw_v4i32,
    _wave32_any,
    _wmma_bf16_16x16x16,
)
from .rdna_mxfp4_wmma import _lds_atomic_add_i32, _shfl_up_i32


def _raw_load_v2i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v2i32 = ir.VectorType.get([2], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        v2i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=2, dtype=fx.Int32)


def _store_raw_i32(ptr, voff_bytes, val, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            fx.Int32(val).ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _make_mxfp4_perm_tables(sb):
    """Build byte tables for E8M0 scales from 2 through 252."""
    h = sb >> 1
    odd_i = sb & 1
    hp = h + odd_i  # h+1 if odd, h   if even
    h1 = h + 1  # h+1 always
    hm = hp - 1  # h   if odd, h-1 if even
    hi_tab0 = _perm(hm, h, 0x0000040C)
    hi_tab1 = _perm(h1, hp, 0x04040000)
    is_odd = odd_i != 0
    lo_tab0 = is_odd.select(fx.Int32(_LO_ODD0), fx.Int32(_LO_EVEN0))
    lo_tab1 = is_odd.select(fx.Int32(_LO_ODD1), fx.Int32(_LO_EVEN1))
    return hi_tab0, hi_tab1, lo_tab0, lo_tab1


def _decode_mxfp4_word_fast(w, hi_tab0, hi_tab1, lo_tab0, lo_tab1):
    """Decode eight E2M1 nibbles to four packed BF16 pairs."""
    odd = w >> 4
    p0 = _perm(odd, w, 0x05010400)
    p1 = _perm(odd, w, 0x07030602)
    m0 = p0 & 0x07070707
    m1 = p1 & 0x07070707
    s0 = (p0 << 4) & _SIGN_BYTES
    s1 = (p1 << 4) & _SIGN_BYTES
    hi0 = _perm(hi_tab1, hi_tab0, m0) | s0
    hi1 = _perm(hi_tab1, hi_tab0, m1) | s1
    lo0 = _perm(lo_tab1, lo_tab0, m0)
    lo1 = _perm(lo_tab1, lo_tab0, m1)
    return [
        _perm(hi0, lo0, 0x05010400),
        _perm(hi0, lo0, 0x07030602),
        _perm(hi1, lo1, 0x05010400),
        _perm(hi1, lo1, 0x07030602),
    ]


def _check_word_edge(sw):
    """Exact check whether any of the 4 E8M0 bytes in i32 `sw` is < 2 or > 252."""
    any_e = fx.Boolean(False)
    for bi in range_constexpr(4):
        sb = (sw >> (bi * 8)) & 255
        # Unsigned wrap: (sb - 2) & 255 is 0..250 iff 2 <= sb <= 252.
        any_e = any_e | (((sb - 2) & 255) > 250)
    return any_e


@functools.cache
def _build_compact_sort_prefill(NUM_EXPERTS: int, TILE_M: int):
    # One thread per expert. Masked routes use a separate zero-output bucket.
    assert NUM_EXPERTS == 512 and TILE_M == 128
    THREADS = 512
    WAVES = THREADS // 32  # 16
    CNT_OFF = 0
    OFF_OFF = 516
    TSTART_OFF = 1032
    CUR_OFF = 1548
    WSUM_R_OFF = 2064
    WSUM_T_OFF = 2080
    TOTAL_LDS_DW = 2096

    @flyc.kernel
    def compact_sort_prefill_kernel(
        ids: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        route_pos: fx.Tensor,
        num_tiles: fx.Tensor,
        routes: fx.Int32,
    ):
        idp, metap, toffp, srtp, rposp, ntilep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (ids, tile_meta, tile_off, sorted_routes, route_pos, num_tiles)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32

        smem[CNT_OFF + tid] = fx.Int32(0)
        if tid == 0:
            smem[CNT_OFF + NUM_EXPERTS] = fx.Int32(0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        for idx in range(tid, routes, THREADS):
            e = _raw_load_i32(idp, idx * 4, 0, 0)
            bucket = (e < 0).select(fx.Int32(NUM_EXPERTS), e)
            _lds_atomic_add_i32(smem_ptr, CNT_OFF + bucket, fx.Int32(1))
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        c = smem[CNT_OFF + tid]
        tc = (c + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)

        sr = c
        st = tc
        for d in range_constexpr(5):
            step = 1 << d
            up_r = _shfl_up_i32(sr, step)
            up_t = _shfl_up_i32(st, step)
            sr = (lane >= step).select(sr + up_r, sr)
            st = (lane >= step).select(st + up_t, st)

        if lane == 31:
            smem[WSUM_R_OFF + wave] = sr
            smem[WSUM_T_OFF + wave] = st
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if wave == 0:
            wr = (lane < WAVES).select(smem[WSUM_R_OFF + lane % WAVES], fx.Int32(0))
            wt = (lane < WAVES).select(smem[WSUM_T_OFF + lane % WAVES], fx.Int32(0))
            for d in range_constexpr(4):
                step = 1 << d
                up_r = _shfl_up_i32(wr, step)
                up_t = _shfl_up_i32(wt, step)
                wr = (lane >= step).select(wr + up_r, wr)
                wt = (lane >= step).select(wt + up_t, wt)
            if lane < WAVES:
                smem[WSUM_R_OFF + lane] = wr
                smem[WSUM_T_OFF + lane] = wt
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        wave_base_r = (wave > 0).select(smem[WSUM_R_OFF + wave - 1], fx.Int32(0))
        wave_base_t = (wave > 0).select(smem[WSUM_T_OFF + wave - 1], fx.Int32(0))
        exc_r = wave_base_r + sr - c
        exc_t = wave_base_t + st - tc

        smem[OFF_OFF + tid] = exc_r
        smem[TSTART_OFF + tid] = exc_t
        smem[CUR_OFF + tid] = exc_r

        if tid == NUM_EXPERTS - 1:
            tot_r = exc_r + c
            tot_t = exc_t + tc
            pad_c = smem[CNT_OFF + NUM_EXPERTS]
            pad_tc = (pad_c + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)
            smem[OFF_OFF + NUM_EXPERTS] = tot_r
            smem[TSTART_OFF + NUM_EXPERTS] = tot_t
            smem[CUR_OFF + NUM_EXPERTS] = tot_r
            _store_raw_i32(ntilep, fx.Int32(0), tot_t + pad_tc, 0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if c > 0:
            for k in range(tc):
                t_idx = exc_t + k
                rem = c - k * fx.Int32(TILE_M)
                t_cnt = (rem < fx.Int32(TILE_M)).select(rem, fx.Int32(TILE_M))
                _store_raw_i32(metap, t_idx * 4, (tid << 16) | t_cnt, 0)
                _store_raw_i32(toffp, t_idx * 4, exc_r + k * fx.Int32(TILE_M), 0)

        if tid == 0:
            pad_c = smem[CNT_OFF + NUM_EXPERTS]
            if pad_c > 0:
                pad_tc = (pad_c + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)
                pad_base_r = smem[OFF_OFF + NUM_EXPERTS]
                pad_base_t = smem[TSTART_OFF + NUM_EXPERTS]
                for k in range(pad_tc):
                    t_idx = pad_base_t + k
                    rem = pad_c - k * fx.Int32(TILE_M)
                    t_cnt = (rem < fx.Int32(TILE_M)).select(rem, fx.Int32(TILE_M))
                    _store_raw_i32(metap, t_idx * 4, (fx.Int32(-1) << 16) | t_cnt, 0)
                    _store_raw_i32(
                        toffp, t_idx * 4, pad_base_r + k * fx.Int32(TILE_M), 0
                    )

        for idx in range(tid, routes, THREADS):
            e = _raw_load_i32(idp, idx * 4, 0, 0)
            bucket = (e < 0).select(fx.Int32(NUM_EXPERTS), e)
            pos = _lds_atomic_add_i32(smem_ptr, CUR_OFF + bucket, fx.Int32(1))
            _store_raw_i32(srtp, pos * 4, idx, 0)
            _store_raw_i32(rposp, idx * 4, pos, 0)

    @flyc.jit
    def go(
        ids: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        route_pos: fx.Tensor,
        num_tiles: fx.Tensor,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        compact_sort_prefill_kernel(
            ids, tile_meta, tile_off, sorted_routes, route_pos, num_tiles, routes
        ).launch(grid=(1,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def _compact_sort_prefill(
    topk_ids: torch.Tensor,
    tile_m: int,
    num_experts: int = 512,
):
    routes = topk_ids.numel()
    max_tiles = (routes + tile_m - 1) // tile_m + num_experts + 1
    dev = topk_ids.device
    tile_meta = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    tile_off = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    sorted_routes = torch.empty((routes,), dtype=torch.int32, device=dev)
    route_pos = torch.empty((routes,), dtype=torch.int32, device=dev)
    num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    _build_compact_sort_prefill(num_experts, tile_m)(
        topk_ids.contiguous().view(-1),
        tile_meta,
        tile_off,
        sorted_routes,
        route_pos,
        num_tiles,
        routes,
        torch.cuda.current_stream(dev),
    )
    return tile_meta, tile_off, sorted_routes, route_pos, num_tiles, max_tiles


@functools.cache
def _build_up():
    """Stage 256 columns of W and 64 columns of X in LDS."""
    N, K, TOPK = 2048, 768, 10
    BM, BK_W, BK_X, WAVES_N, NT = 128, 256, 64, 8, 1
    W_AUX, S_AUX, X_AUX, OUT_AUX = 0, 0, 0, 0
    SWIZZLE_M, X_GRP = 2, 4
    MT = BM // 16
    BN = WAVES_N * NT * 16
    assert N % BN == 0
    N_TILES_GRID = N // BN
    STEPS = K // BK_W
    SUBS = BK_W // BK_X
    KB_PER_SUB = BK_X // 32
    THREADS = WAVES_N * 32
    X_ROW_DW = BK_X // 2
    X_STAGE_DW = BM * X_ROW_DW
    W_TILE_DW = 16 * 32
    W_BASE_DW = X_STAGE_DW
    TOTAL_LDS_DW = W_BASE_DW + WAVES_N * NT * W_TILE_DW
    assert TOTAL_LDS_DW * 4 <= 65536, f"LDS {TOTAL_LDS_DW * 4}B > 64 KiB!"
    X_CHUNKS_PER_ROW = BK_X // 8
    X_TOTAL_CHUNKS = BM * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS
    W_ROW_STRIDE_B = K // 2
    S_ROW_STRIDE_B = K // 32

    @flyc.kernel
    def grouped_mxfp4_prefill_wlds_v7(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        weights: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
    ):
        ap, wp, sp, op, wtp, metap, toffp, srtp, ntilep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w,
                s,
                out,
                weights,
                tile_meta,
                tile_off,
                sorted_routes,
                num_tiles,
            )
        ]
        bx = fx.block_idx.x
        by = fx.block_idx.y
        linear = by * fx.Int32(N_TILES_GRID) + bx
        group_sz = fx.Int32(SWIZZLE_M * N_TILES_GRID)
        grp = linear // group_sz
        rem = linear % group_sz
        pid_n = rem // fx.Int32(SWIZZLE_M)
        raw_m = grp * fx.Int32(SWIZZLE_M) + rem % fx.Int32(SWIZZLE_M)
        ntiles = fx.rocdl.s_buffer_load(ntilep, 0)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))
        if raw_m < ntiles:
            tid = fx.thread_idx.x
            wk = tid // 32
            lane = tid % 32
            cc = lane % 16
            half = lane // 16
            cc_swz = cc & 7
            meta = fx.rocdl.s_buffer_load(metap, raw_m)
            expert = meta >> 16
            t_cnt = meta & 65535
            base_off = fx.rocdl.s_buffer_load(toffp, raw_m)
            n_wave_base = (pid_n * WAVES_N + wk) * (NT * 16)
            if expert < 0:
                z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                for mt in range_constexpr(MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        dst_row = base_off + m_idx
                        for nt in range_constexpr(NT):
                            n_col = n_wave_base + fx.Int32(nt * 16) + half * fx.Int32(8)
                            _store_raw_v4i32(
                                op,
                                (dst_row * fx.Int32(N) + n_col) * fx.Int32(2),
                                z4,
                                OUT_AUX,
                            )
            else:
                x_row_byte_offs = []
                x_lds_dsts = []
                x_chunk_rows = []
                for it in range_constexpr(X_LD_ITERS):
                    cid = it * THREADS + tid
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    xr_c = (xr < BM).select(xr, fx.Int32(0))
                    rt_pos = (xr_c < t_cnt).select(base_off + xr_c, base_off)
                    rt = fx.rocdl.s_buffer_load(srtp, rt_pos)
                    row_safe = rt // TOPK
                    x_row_byte_offs.append(row_safe * (K * 2) + xc * 16)
                    xc_swz = xc ^ xr_c & 7
                    x_lds_dsts.append(xr_c * X_ROW_DW + xc_swz * 4)
                    x_chunk_rows.append(xr)
                w_r = lane // 8
                w_c = lane % 8
                e_n_wave = expert * N + n_wave_base
                w_g_bases = [
                    (e_n_wave + nt * 16 + w_r) * W_ROW_STRIDE_B + w_c * 16
                    for nt in range_constexpr(NT)
                ]
                s_g_bases = [
                    (e_n_wave + nt * 16 + cc) * S_ROW_STRIDE_B
                    for nt in range_constexpr(NT)
                ]
                w_lds_bases = [
                    W_BASE_DW + (wk * NT + nt) * W_TILE_DW for nt in range_constexpr(NT)
                ]
                accs = [
                    [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                    for _ in range(MT)
                ]
                for mt in range_constexpr(MT):
                    for nt in range_constexpr(NT):
                        accs[mt][nt].fill(0)

                def issue_w(k_step):
                    k_b = k_step * (BK_W // 2)
                    return [
                        _raw_load_v4i32(
                            wp, w_g_bases[nt] + k_b, 4 * g * W_ROW_STRIDE_B, W_AUX
                        )
                        for nt in range_constexpr(NT)
                        for g in range_constexpr(4)
                    ]

                def store_w_lds(w_regs):
                    for nt in range_constexpr(NT):
                        wb = w_lds_bases[nt]
                        for g in range_constexpr(4):
                            r = 4 * g + w_r
                            c_swz = w_c ^ r & 7
                            fx.ptr_store(
                                w_regs[nt * 4 + g], smem_ptr + (wb + r * 32 + c_swz * 4)
                            )

                def issue_s(k_step):
                    return [
                        _raw_load_v2i32(sp, s_g_bases[nt] + k_step * 8, 0, S_AUX)
                        for nt in range_constexpr(NT)
                    ]

                def issue_x(k_step, sub_idx, active_mt):
                    k_b = k_step * (BK_W * 2) + sub_idx * (BK_X * 2)
                    active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                    n_it = (active_chunks + THREADS - 1) // THREADS
                    return [
                        _raw_load_v4i32(ap, x_row_byte_offs[it] + k_b, 0, X_AUX)
                        for it in range_constexpr(n_it)
                    ]

                def store_x(x_regs, active_mt):
                    active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                    n_it = (active_chunks + THREADS - 1) // THREADS
                    for it in range_constexpr(n_it):
                        if const_expr((it + 1) * THREADS <= active_chunks):
                            fx.ptr_store(x_regs[it], smem_ptr + x_lds_dsts[it])
                        else:
                            if x_chunk_rows[it] < active_mt * 16:
                                fx.ptr_store(x_regs[it], smem_ptr + x_lds_dsts[it])

                def load_x_frag(mt, k16_local):
                    row_off = (mt * 16 + cc) * X_ROW_DW
                    o12 = row_off + (k16_local * 2 + half ^ cc_swz) * 4
                    return fx.Vector.from_elements(
                        [smem[o12 + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
                    )

                def has_any_edge(s_vecs):
                    any_e = fx.Boolean(False)
                    for nt in range_constexpr(NT):
                        any_e = (
                            any_e
                            | _check_word_edge(s_vecs[nt][0])
                            | _check_word_edge(s_vecs[nt][1])
                        )
                    return _wave32_any(any_e)

                def compute_sub(s_vecs, is_edge, sub_idx, active_mt):
                    kb_base = sub_idx * fx.Int32(KB_PER_SUB)
                    if is_edge:
                        for kb_l in range(KB_PER_SUB):
                            kb_g = kb_base + kb_l
                            c_swz = kb_g ^ cc_swz
                            for nt in range_constexpr(NT):
                                hi_sw = kb_g >> 2 != 0
                                shift = (kb_g & 3) * 8
                                sw = fx.Int32(
                                    hi_sw.select(s_vecs[nt][1], s_vecs[nt][0])
                                )
                                sb = sw >> shift & 255
                                sf = (
                                    (sb == 0)
                                    .select(fx.Int32(0x00400000), sb << 23)
                                    .bitcast(fx.Float32)
                                )
                                w_off = w_lds_bases[nt] + cc * 32 + c_swz * 4
                                wf0 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_slow(smem[w_off + half], sf),
                                    fx.Int32,
                                )
                                wf1 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_slow(smem[w_off + 2 + half], sf),
                                    fx.Int32,
                                )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf0,
                                            load_x_frag(mt, kb_l * 2),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf1,
                                            load_x_frag(mt, kb_l * 2 + 1),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                    else:
                        for kb_l in range_constexpr(KB_PER_SUB):
                            kb_g = kb_base + fx.Int32(kb_l)
                            c_swz = kb_g ^ cc_swz
                            for nt in range_constexpr(NT):
                                hi_sw = kb_g >> 2 != 0
                                shift = (kb_g & 3) * 8
                                sw = fx.Int32(
                                    hi_sw.select(s_vecs[nt][1], s_vecs[nt][0])
                                )
                                sb = sw >> shift & 255
                                ht0, ht1, lt0, lt1 = _make_mxfp4_perm_tables(sb)
                                w_off = w_lds_bases[nt] + cc * 32 + c_swz * 4
                                w_a = smem[w_off + half]
                                w_b = smem[w_off + 2 + half]
                                wf0 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_fast(w_a, ht0, ht1, lt0, lt1),
                                    fx.Int32,
                                )
                                for mt0 in range_constexpr(0, active_mt, X_GRP):
                                    mt_end = min(mt0 + X_GRP, active_mt)
                                    x_blk = [
                                        load_x_frag(mt, kb_l * 2)
                                        for mt in range_constexpr(mt0, mt_end)
                                    ]
                                    for j in range_constexpr(mt_end - mt0):
                                        accs[mt0 + j][nt].store(
                                            _wmma_bf16_16x16x16(
                                                wf0,
                                                x_blk[j],
                                                accs[mt0 + j][nt].load(),
                                                True,
                                            )
                                        )
                                    if const_expr(mt_end < active_mt):
                                        fx.rocdl.sched_barrier(0)
                                wf1 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_fast(w_b, ht0, ht1, lt0, lt1),
                                    fx.Int32,
                                )
                                for mt0 in range_constexpr(0, active_mt, X_GRP):
                                    mt_end = min(mt0 + X_GRP, active_mt)
                                    x_blk = [
                                        load_x_frag(mt, kb_l * 2 + 1)
                                        for mt in range_constexpr(mt0, mt_end)
                                    ]
                                    for j in range_constexpr(mt_end - mt0):
                                        accs[mt0 + j][nt].store(
                                            _wmma_bf16_16x16x16(
                                                wf1,
                                                x_blk[j],
                                                accs[mt0 + j][nt].load(),
                                                True,
                                            )
                                        )
                                    if const_expr(mt_end < active_mt):
                                        fx.rocdl.sched_barrier(0)

                def run_k_loop(active_mt):
                    k0 = fx.Int32(0)
                    w_cur = issue_w(k0)
                    s_buf = [fx.make_rmem_tensor(2, fx.Int32) for _ in range(NT)]
                    s0 = issue_s(k0)
                    x0 = issue_x(k0, fx.Int32(0), active_mt)
                    store_w_lds(w_cur)
                    store_x(x0, active_mt)
                    for nt in range_constexpr(NT):
                        s_buf[nt].store(s0[nt])
                    fx.barrier(
                        address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                    )
                    for step in range(STEPS):
                        k_cur = step
                        has_nxt = step + 1 < STEPS
                        k_nxt = has_nxt.select(step + 1, fx.Int32(STEPS - 1))
                        s_vecs = [s_buf[nt].load() for nt in range_constexpr(NT)]
                        is_e = has_any_edge(s_vecs)
                        for sub in range(SUBS - 1):
                            x_nxt = issue_x(k_cur, sub + 1, active_mt)
                            fx.rocdl.sched_barrier(0)
                            compute_sub(s_vecs, is_e, sub, active_mt)
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                            store_x(x_nxt, active_mt)
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                        w_nxt = issue_w(k_nxt)
                        s_nxt = issue_s(k_nxt)
                        fx.rocdl.sched_barrier(0)
                        compute_sub(s_vecs, is_e, fx.Int32(SUBS - 1), active_mt)
                        if has_nxt:
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                            store_w_lds(w_nxt)
                            for nt in range_constexpr(NT):
                                s_buf[nt].store(s_nxt[nt])
                            store_x(issue_x(k_nxt, fx.Int32(0), active_mt), active_mt)
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )

                if t_cnt <= 64:
                    if t_cnt <= 32:
                        if t_cnt <= 16:
                            run_k_loop(1)
                        else:
                            run_k_loop(2)
                    elif t_cnt <= 48:
                        run_k_loop(3)
                    else:
                        run_k_loop(4)
                elif t_cnt <= 96:
                    if t_cnt <= 80:
                        run_k_loop(5)
                    else:
                        run_k_loop(6)
                elif t_cnt <= 112:
                    run_k_loop(7)
                else:
                    run_k_loop(8)
                for mt in range_constexpr(MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        dst_row = base_off + m_idx
                        for nt in range_constexpr(NT):
                            n_col = n_wave_base + fx.Int32(nt * 16) + half * fx.Int32(8)
                            av = accs[mt][nt].load()
                            act_pairs = []
                            for j in range_constexpr(4):
                                a0 = _activate_hw(
                                    av[2 * j], clamp, inv_clamp, neg_2log2e_inv_clamp
                                )
                                a1 = _activate_hw(
                                    av[2 * j + 1],
                                    clamp,
                                    inv_clamp,
                                    neg_2log2e_inv_clamp,
                                )
                                act_pairs.append(_pack_bf16_pair(a0, a1))
                            _store_raw_v4i32(
                                op,
                                (dst_row * fx.Int32(N) + n_col) * fx.Int32(2),
                                fx.Vector.from_elements(act_pairs, fx.Int32),
                                OUT_AUX,
                            )

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        weights: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        max_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        grouped_mxfp4_prefill_wlds_v7(
            a,
            w,
            s,
            out,
            weights,
            tile_meta,
            tile_off,
            sorted_routes,
            num_tiles,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
        ).launch(grid=(N_TILES_GRID, max_tiles), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_down(INVARIANT: bool):
    """Keep X in XOR-swizzled LDS and load W directly into registers."""
    N, K = 768, 2048
    BM, BK, WAVES_N, NT = 128, 128, 8, 1
    W_AUX, S_AUX, X_AUX, OUT_AUX = 0, 0, 0, 1
    X_GRP = 4
    MT = BM // 16
    BN = WAVES_N * NT * 16
    assert N % BN == 0
    N_TILES_GRID = N // BN
    STEPS = K // BK
    THREADS = WAVES_N * 32
    N_Q = BK // 64
    KB_PER_BK = BK // 32
    S_WORDS = max(1, BK // 128)
    NW_V = NT * N_Q
    NS_V = NT * S_WORDS
    X_ROW_DW = BK // 2
    TOTAL_LDS_DW = BM * X_ROW_DW
    assert TOTAL_LDS_DW * 4 <= 65536, f"LDS {TOTAL_LDS_DW * 4}B > 64 KiB!"
    X_CHUNKS_PER_ROW = BK // 8
    X_TOTAL_CHUNKS = BM * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS
    S_ROW_STRIDE_B = K // 32

    @flyc.kernel
    def grouped_mxfp4_prefill_dir_v7(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        weights: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
    ):
        ap, wp, sp, op, wtp, metap, toffp, srtp, ntilep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w,
                s,
                out,
                weights,
                tile_meta,
                tile_off,
                sorted_routes,
                num_tiles,
            )
        ]
        pid_n = fx.block_idx.x
        raw_m = fx.block_idx.y
        ntiles = fx.rocdl.s_buffer_load(ntilep, 0)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))
        if raw_m < ntiles:
            tid = fx.thread_idx.x
            wk = tid // 32
            lane = tid % 32
            cc = lane % 16
            half = lane // 16
            cc_swz = cc & 7
            meta = fx.rocdl.s_buffer_load(metap, raw_m)
            expert = meta >> 16
            t_cnt = meta & 65535
            base_off = fx.rocdl.s_buffer_load(toffp, raw_m)
            n_wave_base = (pid_n * WAVES_N + wk) * (NT * 16)
            if expert < 0:
                z4 = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
                for mt in range_constexpr(MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        dst_row = base_off + m_idx
                        for nt in range_constexpr(NT):
                            n_col = n_wave_base + fx.Int32(nt * 16) + half * fx.Int32(8)
                            _store_raw_v4i32(
                                op,
                                (dst_row * fx.Int32(N) + n_col) * fx.Int32(4),
                                z4,
                                OUT_AUX,
                            )
                            _store_raw_v4i32(
                                op,
                                (dst_row * fx.Int32(N) + n_col + fx.Int32(4))
                                * fx.Int32(4),
                                z4,
                                OUT_AUX,
                            )
            else:
                x_row_byte_offs = []
                x_lds_dsts = []
                x_chunk_rows = []
                for it in range_constexpr(X_LD_ITERS):
                    cid = it * THREADS + tid
                    xr = cid // X_CHUNKS_PER_ROW
                    xc = cid % X_CHUNKS_PER_ROW
                    xr_c = (xr < BM).select(xr, fx.Int32(0))
                    row_safe = (xr_c < t_cnt).select(base_off + xr_c, base_off)
                    x_row_byte_offs.append(row_safe * (K * 2) + xc * 16)
                    xc_swz = xc ^ xr_c & 7
                    x_lds_dsts.append(xr_c * X_ROW_DW + xc_swz * 4)
                    x_chunk_rows.append(xr)
                e_n_wave = expert * N + n_wave_base
                w_dir_bases = [
                    (e_n_wave + nt * 16 + cc) * (K // 2) + half * 16
                    for nt in range_constexpr(NT)
                ]
                s_ld_bases = [
                    (e_n_wave + nt * 16 + cc) * S_ROW_STRIDE_B
                    for nt in range_constexpr(NT)
                ]
                accs = [
                    [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                    for _ in range(MT)
                ]
                for mt in range_constexpr(MT):
                    for nt in range_constexpr(NT):
                        accs[mt][nt].fill(0)

                def step_k(s_idx):
                    if const_expr(INVARIANT):
                        group = pid_n * fx.Int32(BN) // fx.Int32(128)
                        start = group * fx.Int32(256 // BK) % fx.Int32(STEPS)
                        return (start + s_idx) % fx.Int32(STEPS)
                    return s_idx

                def issue_x(k_step, active_mt):
                    k_bytes = k_step * (BK * 2)
                    active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                    n_it = (active_chunks + THREADS - 1) // THREADS
                    return [
                        _raw_load_v4i32(ap, x_row_byte_offs[it] + k_bytes, 0, X_AUX)
                        for it in range_constexpr(n_it)
                    ]

                def store_x(x_regs, active_mt):
                    active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                    n_it = (active_chunks + THREADS - 1) // THREADS
                    for it in range_constexpr(n_it):
                        if const_expr((it + 1) * THREADS <= active_chunks):
                            fx.ptr_store(x_regs[it], smem_ptr + x_lds_dsts[it])
                        else:
                            if x_chunk_rows[it] < active_mt * 16:
                                fx.ptr_store(x_regs[it], smem_ptr + x_lds_dsts[it])

                def issue_w(k_step):
                    k_bytes = k_step * (BK // 2)
                    return [
                        _raw_load_v4i32(wp, w_dir_bases[nt] + k_bytes, q * 32, W_AUX)
                        for nt in range_constexpr(NT)
                        for q in range_constexpr(N_Q)
                    ]

                def issue_s(k_step):
                    k_sb = k_step * (BK // 32)
                    return [
                        _raw_load_i32(sp, s_ld_bases[nt] + k_sb, sw * 4, S_AUX)
                        for nt in range_constexpr(NT)
                        for sw in range_constexpr(S_WORDS)
                    ]

                def load_x_frag(mt, k16_idx):
                    row_off = (mt * 16 + cc) * X_ROW_DW
                    xc = k16_idx * 2 + half
                    c_swz = xc ^ cc_swz
                    o12 = row_off + c_swz * 4
                    return fx.Vector.from_elements(
                        [smem[o12 + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
                    )

                def get_w_pair_for_kb(w_regs, nt, kb):
                    wv = w_regs[nt * N_Q + kb // 2]
                    if const_expr(kb % 2 == 0):
                        w1_s = wv[1].shuffle_xor(16, 32)
                        w3_s = wv[3].shuffle_xor(16, 32)
                        return (
                            (half == 0).select(wv[0], w1_s),
                            (half == 0).select(wv[2], w3_s),
                        )
                    w0_s = wv[0].shuffle_xor(16, 32)
                    w2_s = wv[2].shuffle_xor(16, 32)
                    return (
                        (half == 0).select(w0_s, wv[1]),
                        (half == 0).select(w2_s, wv[3]),
                    )

                def get_sb(s_list, nt, kb):
                    return s_list[nt * S_WORDS + kb // 4] >> kb % 4 * 8 & 255

                def compute_bk(w_regs, s_list, active_mt):
                    any_e = fx.Boolean(False)
                    for si in range_constexpr(NS_V):
                        any_e = any_e | _check_word_edge(s_list[si])
                    if _wave32_any(any_e):
                        for kb in range_constexpr(KB_PER_BK):
                            for nt in range_constexpr(NT):
                                sb = get_sb(s_list, nt, kb)
                                sf = (
                                    (sb == 0)
                                    .select(fx.Int32(0x00400000), sb << 23)
                                    .bitcast(fx.Float32)
                                )
                                w0, w1 = get_w_pair_for_kb(w_regs, nt, kb)
                                wf0 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_slow(w0, sf), fx.Int32
                                )
                                wf1 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_slow(w1, sf), fx.Int32
                                )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf0,
                                            load_x_frag(mt, kb * 2),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf1,
                                            load_x_frag(mt, kb * 2 + 1),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                    else:
                        for kb in range_constexpr(KB_PER_BK):
                            for nt in range_constexpr(NT):
                                sb = get_sb(s_list, nt, kb)
                                ht0, ht1, lt0, lt1 = _make_mxfp4_perm_tables(sb)
                                w0, w1 = get_w_pair_for_kb(w_regs, nt, kb)
                                wf0 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_fast(w0, ht0, ht1, lt0, lt1),
                                    fx.Int32,
                                )
                                for mt0 in range_constexpr(0, active_mt, X_GRP):
                                    mt_end = min(mt0 + X_GRP, active_mt)
                                    x_blk = [
                                        load_x_frag(mt, kb * 2)
                                        for mt in range_constexpr(mt0, mt_end)
                                    ]
                                    for j in range_constexpr(mt_end - mt0):
                                        accs[mt0 + j][nt].store(
                                            _wmma_bf16_16x16x16(
                                                wf0,
                                                x_blk[j],
                                                accs[mt0 + j][nt].load(),
                                                True,
                                            )
                                        )
                                    if const_expr(mt_end < active_mt):
                                        fx.rocdl.sched_barrier(0)
                                wf1 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_fast(w1, ht0, ht1, lt0, lt1),
                                    fx.Int32,
                                )
                                for mt0 in range_constexpr(0, active_mt, X_GRP):
                                    mt_end = min(mt0 + X_GRP, active_mt)
                                    x_blk = [
                                        load_x_frag(mt, kb * 2 + 1)
                                        for mt in range_constexpr(mt0, mt_end)
                                    ]
                                    for j in range_constexpr(mt_end - mt0):
                                        accs[mt0 + j][nt].store(
                                            _wmma_bf16_16x16x16(
                                                wf1,
                                                x_blk[j],
                                                accs[mt0 + j][nt].load(),
                                                True,
                                            )
                                        )
                                    if const_expr(mt_end < active_mt):
                                        fx.rocdl.sched_barrier(0)

                def run_k_loop(active_mt):
                    s_buf = fx.make_rmem_tensor(NS_V, fx.Int32)
                    w_buf = [fx.make_rmem_tensor(4, fx.Int32) for _ in range(NW_V)]
                    k0 = step_k(fx.Int32(0))
                    x0 = issue_x(k0, active_mt)
                    w0 = issue_w(k0)
                    s0 = issue_s(k0)
                    store_x(x0, active_mt)
                    for vi in range_constexpr(NW_V):
                        w_buf[vi].store(w0[vi])
                    for si in range_constexpr(NS_V):
                        s_buf[si] = s0[si]
                    fx.barrier(
                        address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup
                    )
                    for step in range(STEPS):
                        has_nxt = step + 1 < STEPS
                        k_nxt = step_k(has_nxt.select(step + 1, fx.Int32(STEPS - 1)))
                        x_nxt = issue_x(k_nxt, active_mt)
                        w_nxt = issue_w(k_nxt)
                        s_nxt = issue_s(k_nxt)
                        fx.rocdl.sched_barrier(0)
                        compute_bk(
                            [w_buf[vi].load() for vi in range_constexpr(NW_V)],
                            [s_buf[si] for si in range_constexpr(NS_V)],
                            active_mt,
                        )
                        if has_nxt:
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                            store_x(x_nxt, active_mt)
                            for vi in range_constexpr(NW_V):
                                w_buf[vi].store(w_nxt[vi])
                            for si in range_constexpr(NS_V):
                                s_buf[si] = s_nxt[si]
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )

                if t_cnt <= 64:
                    if t_cnt <= 32:
                        if t_cnt <= 16:
                            run_k_loop(1)
                        else:
                            run_k_loop(2)
                    elif t_cnt <= 48:
                        run_k_loop(3)
                    else:
                        run_k_loop(4)
                elif t_cnt <= 96:
                    if t_cnt <= 80:
                        run_k_loop(5)
                    else:
                        run_k_loop(6)
                elif t_cnt <= 112:
                    run_k_loop(7)
                else:
                    run_k_loop(8)
                for mt in range_constexpr(MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        dst_row = base_off + m_idx
                        rt = _raw_load_i32(srtp, dst_row * 4, 0, 0)
                        wt = _raw_load_i32(wtp, rt * 4, 0, 0).bitcast(fx.Float32)
                        for nt in range_constexpr(NT):
                            n_col = n_wave_base + fx.Int32(nt * 16) + half * fx.Int32(8)
                            av = accs[mt][nt].load()
                            v_lo = fx.Vector.from_elements(
                                [
                                    (av[j] * wt).bitcast(fx.Int32)
                                    for j in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            v_hi = fx.Vector.from_elements(
                                [
                                    (av[j + 4] * wt).bitcast(fx.Int32)
                                    for j in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            _store_raw_v4i32(
                                op,
                                (dst_row * fx.Int32(N) + n_col) * fx.Int32(4),
                                v_lo,
                                OUT_AUX,
                            )
                            _store_raw_v4i32(
                                op,
                                (dst_row * fx.Int32(N) + n_col + fx.Int32(4))
                                * fx.Int32(4),
                                v_hi,
                                OUT_AUX,
                            )

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        weights: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        max_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        grouped_mxfp4_prefill_dir_v7(
            a,
            w,
            s,
            out,
            weights,
            tile_meta,
            tile_off,
            sorted_routes,
            num_tiles,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
        ).launch(grid=(N_TILES_GRID, max_tiles), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_sum_top10_indexed(H: int, LOAD_AUX: int):
    """Gather expert rows in the same FP32 reduction tree as the aligned path."""
    assert H % 4 == 0 and H <= 4096
    COLS4 = H // 4

    @flyc.kernel
    def sum_top10_indexed(down: fx.Tensor, route_pos: fx.Tensor, out: fx.Tensor):
        dp, rpp, op = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (down, route_pos, out)
        ]
        t = fx.block_idx.x
        c4 = fx.thread_idx.x
        col_b = c4 * 16
        row_b = H * 4
        t10 = t * 10

        pos = [fx.rocdl.s_buffer_load(rpp, t10 + i) for i in range_constexpr(10)]
        acc = [fx.Float32(0.0) for _ in range(4)]
        for i in range_constexpr(4):
            v0 = _raw_load_v4i32(dp, pos[i] * row_b + col_b, 0, LOAD_AUX)
            v4 = _raw_load_v4i32(dp, pos[i + 4] * row_b + col_b, 0, LOAD_AUX)
            if const_expr(i < 2):
                v8 = _raw_load_v4i32(dp, pos[i + 8] * row_b + col_b, 0, LOAD_AUX)
                for k in range_constexpr(4):
                    p = (v0[k].bitcast(fx.Float32) + v4[k].bitcast(fx.Float32)) + v8[
                        k
                    ].bitcast(fx.Float32)
                    acc[k] = acc[k] + p
            else:
                for k in range_constexpr(4):
                    p = v0[k].bitcast(fx.Float32) + v4[k].bitcast(fx.Float32)
                    acc[k] = acc[k] + p

        p0 = _pack_bf16_pair(acc[0].to(fx.BFloat16), acc[1].to(fx.BFloat16))
        p1 = _pack_bf16_pair(acc[2].to(fx.BFloat16), acc[3].to(fx.BFloat16))
        dst_b = (t * (H // 2) + c4 * 2) * 4
        _store_raw_i32(op, dst_b, p0, 0)
        _store_raw_i32(op, dst_b + 4, p1, 0)

    @flyc.jit
    def go(
        down: fx.Tensor,
        route_pos: fx.Tensor,
        out: fx.Tensor,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        sum_top10_indexed(down, route_pos, out).launch(
            grid=(tokens,), block=(COLS4,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def compact_prefill(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    clamp_scale: float,
    output: torch.Tensor | None,
) -> torch.Tensor | None:
    """Run the compact plan for contiguous Nano TP2 inputs, otherwise decline."""
    tokens = x.shape[0]
    if (
        not x.is_cuda
        or ids.shape != (tokens, 10)
        or weights.shape != ids.shape
        or ids.dtype != torch.int32
        or weights.dtype != torch.float32
        or not x.is_contiguous()
        or x.storage_offset() % 2
        or any(t.device != x.device for t in (ids, weights, w1, s1, w2, s2))
        or any(
            t.dtype != torch.uint8 or not t.is_contiguous() or t.storage_offset() % 4
            for t in (w1, s1, w2, s2)
        )
    ):
        return None
    if output is None:
        output = torch.empty_like(x)
    elif (
        output.shape != x.shape
        or output.device != x.device
        or output.dtype != x.dtype
        or not output.is_contiguous()
        or output.storage_offset() % 2
    ):
        return None

    meta, offsets, routes, positions, count, blocks = _compact_sort_prefill(ids, 128)
    act = x.new_empty((ids.numel(), 2048))
    down = x.new_empty((ids.numel(), 768), dtype=torch.float32)
    stream = torch.cuda.current_stream(x.device)
    inv_clamp = 1.0 / clamp_scale
    args = (
        weights.view(-1).view(torch.int32),
        meta,
        offsets,
        routes,
        count,
        clamp_scale,
        inv_clamp,
        _NEG_2_LOG2E * inv_clamp,
        blocks,
        stream,
    )
    _build_up()(
        x.view(-1).view(torch.int32),
        w1.view(-1).view(torch.int32),
        s1.view(-1).view(torch.int32),
        act.view(-1),
        *args,
    )
    _build_down(rdna_decode.INVARIANT)(
        act.view(-1).view(torch.int32),
        w2.view(-1).view(torch.int32),
        s2.view(-1).view(torch.int32),
        down.view(-1),
        *args,
    )
    _build_sum_top10_indexed(768, 1)(
        down.view(-1).view(torch.int32),
        positions,
        output.view(-1).view(torch.int32),
        tokens,
        stream,
    )
    return output
