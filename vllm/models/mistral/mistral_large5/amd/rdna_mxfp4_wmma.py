# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped MXFP4 decode for gfx1201 with 16-row BF16 WMMA tiles."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import _wmma_bf16
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from . import rdna_decode
from .rdna_mxfp4_prefill import (
    _HI_BASE_TAB0,
    _HI_BASE_TAB1,
    _LO_EVEN0,
    _LO_EVEN1,
    _LO_ODD0,
    _LO_ODD1,
    _NEG_2_LOG2E,
    _SIGN_BYTES,
    _activate_hw,
    _load_i32,
    _pack_bf16_pair,
    _perm,
    _raw_load_v4i32,
    _store_i32,
    _wave32_any,
)


def _shfl_up_i32(val, offset: int, width: int = 32):
    res, _ = gpu.shuffle(
        fx.Int32(val).ir_value(),
        fx.Int32(offset).ir_value(),
        fx.Int32(width).ir_value(),
        gpu.ShuffleMode.UP,
    )
    return fx.Int32(res)


def _lds_atomic_add_i32(smem_ptr, idx, val):
    """Atomic add on LDS i32 element; returns previous value."""
    ptr_val = smem_ptr + idx
    if hasattr(ptr_val, "ir_value"):
        ptr_val = ptr_val.ir_value()
    p = fly.to_llvm_ptr(ptr_val, 3)
    old = llvm.atomicrmw(
        llvm.AtomicBinOp.add,
        p,
        fx.Int32(val).ir_value(),
        llvm.AtomicOrdering.monotonic,
    )
    return fx.Int32(old)


def _raw_load_i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Int32(res)


def _raw_store_v4i32(ptr, voff_bytes, vec4, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = fx.Int32(voff_bytes).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4.ir_value(), rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )


def _make_mxfp4_perm_tables(sb):
    """Build byte lookup tables for E2M1 x E8M0 with 2 <= sb <= 252."""
    h = sb >> 1
    is_odd = (sb & 1) != 0
    hb0 = _perm(0, h, 0x0000000C)
    hi_tab0 = is_odd.select(hb0, _perm(h - 1, h, 0x0000040C))
    hp1 = h + 1
    hi_tab1 = is_odd.select(_perm(0, hp1, 0x00000000), _perm(hp1, h, 0x04040000))
    lo_tab0 = is_odd.select(fx.Int32(_LO_ODD0), fx.Int32(_LO_EVEN0))
    lo_tab1 = is_odd.select(fx.Int32(_LO_ODD1), fx.Int32(_LO_EVEN1))
    return hi_tab0, hi_tab1, lo_tab0, lo_tab1


def _decode_mxfp4_word_fast(w, hi_tab0, hi_tab1, lo_tab0, lo_tab1):
    odd = w >> 4
    out = []
    for p in (_perm(odd, w, 0x05010400), _perm(odd, w, 0x07030602)):
        m = p & 0x07070707
        s = (p << 4) & _SIGN_BYTES
        hi = _perm(hi_tab1, hi_tab0, m) | s
        lo = _perm(lo_tab1, lo_tab0, m)
        out.append(_perm(hi, lo, 0x05010400))
        out.append(_perm(hi, lo, 0x07030602))
    return out


def _decode_mxfp4_word_slow(w, scale_f32):
    """Decode edge scales using FP32 multiplication."""
    odd = w >> 4
    out = []
    for p in (_perm(odd, w, 0x05010400), _perm(odd, w, 0x07030602)):
        m = p & 0x07070707
        s = (p << 4) & _SIGN_BYTES
        hi = _perm(_HI_BASE_TAB1, _HI_BASE_TAB0, m) | s
        lo = _perm(_LO_ODD1, _LO_ODD0, m)
        f0 = _perm(hi, lo, 0x04000C0C).bitcast(fx.Float32) * scale_f32
        f1 = _perm(hi, lo, 0x05010C0C).bitcast(fx.Float32) * scale_f32
        f2 = _perm(hi, lo, 0x06020C0C).bitcast(fx.Float32) * scale_f32
        f3 = _perm(hi, lo, 0x07030C0C).bitcast(fx.Float32) * scale_f32
        out.append(_pack_bf16_pair(f0.to(fx.BFloat16), f1.to(fx.BFloat16)))
        out.append(_pack_bf16_pair(f2.to(fx.BFloat16), f3.to(fx.BFloat16)))
    return out


@functools.cache
def _build_compact_sort(NUM_EXPERTS: int, TILE_M: int):
    """Build single-WG 512-thread LDS compact expert-tile sorter.

    Produces a compact array of tiles `[0..num_tiles-1]`, eliminating all empty
    expert slots and splitting hot experts with `count > TILE_M` into balanced
    `TILE_M`-sized tiles. Padding routes (`expert < 0`) are grouped into tiles
    at the end with `expert = -1`.
    """
    assert NUM_EXPERTS == 512 and TILE_M >= 1
    THREADS = 512
    WAVES = THREADS // 32  # 16
    # LDS layout (i32 words):
    #   cnt[513]       : 0..512
    #   off[513]       : 516..1028
    #   tile_start[513]: 1032..1544
    #   cursor[513]    : 1548..2060
    #   wsum_r[16]     : 2064..2079
    #   wsum_t[16]     : 2080..2095
    CNT_OFF = 0
    OFF_OFF = 516
    TSTART_OFF = 1032
    CUR_OFF = 1548
    WSUM_R_OFF = 2064
    WSUM_T_OFF = 2080
    TOTAL_LDS_DW = 2096

    @flyc.kernel
    def compact_sort_kernel(
        ids: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        routes: fx.Int32,
    ):
        idp, metap, toffp, srtp, ntilep = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (ids, tile_meta, tile_off, sorted_routes, num_tiles)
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

        # 1. Zero histogram buckets 0..512.
        smem[CNT_OFF + tid] = fx.Int32(0)
        if tid == 0:
            smem[CNT_OFF + NUM_EXPERTS] = fx.Int32(0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # 2. Histogram all routes into LDS (handles arbitrary routes >= 1).
        for idx in range(tid, routes, THREADS):
            e = _load_i32(idp, idx)
            bucket = (e < 0).select(fx.Int32(NUM_EXPERTS), e)
            _lds_atomic_add_i32(smem_ptr, CNT_OFF + bucket, fx.Int32(1))
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # 3. Dual 512-wide exclusive prefix sum of `cnt[0..511]` and `tile_cnt[0..511]`.
        c = smem[CNT_OFF + tid]
        tc = (c + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)

        # Wave-level inclusive scan (5 shuffle_up steps).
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

        # Cross-wave scan on wave 0 (16 waves -> 4 shuffle_up steps).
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
            _store_i32(ntilep, fx.Int32(0), tot_t + pad_tc)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # 4. Emit compact tile descriptors for active experts (and padding if any).
        if c > 0:
            for k in range(tc):
                t_idx = exc_t + k
                rem = c - k * fx.Int32(TILE_M)
                t_cnt = (rem < fx.Int32(TILE_M)).select(rem, fx.Int32(TILE_M))
                _store_i32(metap, t_idx, (tid << 16) | t_cnt)
                _store_i32(toffp, t_idx, exc_r + k * fx.Int32(TILE_M))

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
                    _store_i32(metap, t_idx, (fx.Int32(-1) << 16) | t_cnt)
                    _store_i32(toffp, t_idx, pad_base_r + k * fx.Int32(TILE_M))

        # 5. Scatter original route indices into sorted_routes.
        for idx in range(tid, routes, THREADS):
            e = _load_i32(idp, idx)
            bucket = (e < 0).select(fx.Int32(NUM_EXPERTS), e)
            pos = _lds_atomic_add_i32(smem_ptr, CUR_OFF + bucket, fx.Int32(1))
            _store_i32(srtp, pos, idx)

    @flyc.jit
    def go(
        ids: fx.Tensor,
        tile_meta: fx.Tensor,
        tile_off: fx.Tensor,
        sorted_routes: fx.Tensor,
        num_tiles: fx.Tensor,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        compact_sort_kernel(
            ids, tile_meta, tile_off, sorted_routes, num_tiles, routes
        ).launch(grid=(1,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def _compact_sort(
    topk_ids: torch.Tensor,
    tile_m: int,
    num_experts: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort routes into compact `tile_m`-capped expert tiles in a single WG."""
    routes = topk_ids.numel()
    dev = topk_ids.device
    tile_meta = torch.empty((routes,), dtype=torch.int32, device=dev)
    tile_off = torch.empty((routes,), dtype=torch.int32, device=dev)
    sorted_routes = torch.empty((routes,), dtype=torch.int32, device=dev)
    num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    fn = _build_compact_sort(num_experts, tile_m)
    fn(
        topk_ids.contiguous().view(-1),
        tile_meta,
        tile_off,
        sorted_routes,
        num_tiles,
        routes,
        torch.cuda.current_stream(),
    )
    return tile_meta, tile_off, sorted_routes, num_tiles


@functools.cache
def _build_wmma(N: int, K: int, DOWN: bool, MAX_MT: int, INVARIANT: bool):
    WAVES = 4
    W_AUX = 1  # TH_LOAD_NT
    S_AUX = 0
    BK = 256
    assert K % BK == 0 and K >= BK
    assert MAX_MT in (1, 2, 3)
    TILE_M = MAX_MT * 16
    BN_WG = WAVES * 16
    assert N % BN_WG == 0
    GRID_X = N // BN_WG
    STEPS = K // BK
    THREADS = WAVES * 32
    KB_PER_BK = BK // 32  # 8

    #   W_LDS  : WAVES * 16 * 36 = WAVES * 576 dw (2,304 B/wave)
    #   S_LDS  : WAVES * 32 dw (128 B/wave)
    #   X_LDS  : 16 * 132 = 2,112 dw (8,448 B)
    #   RT_LDS : 48 dw + ROW_LDS : 48 dw = 96 dw (384 B)
    W_ROW_DW = 36
    W_TILE_DW = 16 * W_ROW_DW  # 576
    S_TILE_DW = 32
    X_ROW_DW = 132
    W_TOTAL_DW = WAVES * W_TILE_DW
    S_BASE_DW = W_TOTAL_DW
    S_TOTAL_DW = WAVES * S_TILE_DW
    X_BASE_DW = S_BASE_DW + S_TOTAL_DW
    X_TOTAL_DW = 16 * X_ROW_DW  # 2112
    RT_BASE_DW = X_BASE_DW + X_TOTAL_DW
    ROW_BASE_DW = RT_BASE_DW + 48
    TOTAL_LDS_DW = ROW_BASE_DW + 48

    X_CHUNKS_PER_ROW = BK // 8  # 32

    # Use the same 256-column K rotation per 128 output columns as prefill.
    GROUP = 128 // BN_WG if INVARIANT else 1

    @flyc.kernel
    def rdna_mxfp4_wmma(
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

        w_wave_lds = wk * W_TILE_DW
        s_wave_lds = S_BASE_DW + wk * S_TILE_DW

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
            n_wave_base = (bx * WAVES + wk) * 16

            # Collaboratively stage up to TILE_M route slots & input rows.
            for r_it in range(tid, TILE_M, THREADS):
                if r_it < t_cnt:
                    rt_i = _raw_load_i32(sroutes, (base_off + r_it) * 4, 0, 0)
                    fx.ptr_store(rt_i, smem_ptr + (RT_BASE_DW + r_it))
                    if const_expr(DOWN):
                        fx.ptr_store(rt_i, smem_ptr + (ROW_BASE_DW + r_it))
                    else:
                        # Floor(route / 10) for route indices below 480.
                        fx.ptr_store(
                            (rt_i * 52429) >> 19, smem_ptr + (ROW_BASE_DW + r_it)
                        )
                else:
                    fx.ptr_store(fx.Int32(0), smem_ptr + (RT_BASE_DW + r_it))
                    fx.ptr_store(fx.Int32(0), smem_ptr + (ROW_BASE_DW + r_it))
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            if e < 0:
                z4 = fx.Vector.from_elements(
                    [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
                )
                n_col = n_wave_base + half * 8
                for mt in range_constexpr(MAX_MT):
                    m_idx = mt * 16 + cc
                    if m_idx < t_cnt:
                        rt = smem[RT_BASE_DW + m_idx]
                        if const_expr(DOWN):
                            _raw_store_v4i32(op, (rt * N + n_col) * 4, z4, 0)
                            _raw_store_v4i32(op, (rt * N + n_col + 4) * 4, z4, 0)
                        else:
                            _raw_store_v4i32(op, (rt * N + n_col) * 2, z4, 0)
            else:
                e_n_wave = e * N + n_wave_base
                w_row_stride_b = K // 2
                s_row_stride_b = K // 32
                w_g_base = (e_n_wave + w_r) * w_row_stride_b + w_c * 16
                s_g_base = (e_n_wave + s_r) * s_row_stride_b + s_c * 4

                st0 = ((bx // GROUP) & (STEPS - 1)) if DOWN else fx.Int32(0)

                def step_k(s_idx):
                    if const_expr(DOWN):
                        return (s_idx + st0) & (STEPS - 1)
                    return s_idx

                def issue_w(k_step):
                    k_b = k_step * (BK // 2)
                    return [
                        _raw_load_v4i32(
                            wp, w_g_base + k_b, (4 * g) * w_row_stride_b, W_AUX
                        )
                        for g in range_constexpr(4)
                    ]

                def store_w_lds(w_regs):
                    for g in range_constexpr(4):
                        dst = w_wave_lds + (4 * g + w_r) * W_ROW_DW + w_c * 4
                        fx.ptr_store(w_regs[g], smem_ptr + dst)

                def issue_s(k_step):
                    k_sb = k_step * (BK // 32)
                    return _raw_load_i32(sp, s_g_base + k_sb, 0, S_AUX)

                def store_s_lds(s_reg):
                    fx.ptr_store(s_reg, smem_ptr + (s_wave_lds + s_r * 2 + s_c))

                def load_x_mt(k_step, mt_idx, mt_rows):
                    k_b = k_step * (BK * 2)
                    active_chunks = mt_rows * fx.Int32(X_CHUNKS_PER_ROW)
                    m_base = mt_idx * 16
                    for cid in range(tid, active_chunks, THREADS):
                        xr = cid // fx.Int32(X_CHUNKS_PER_ROW)
                        xc = cid % fx.Int32(X_CHUNKS_PER_ROW)
                        x_row = smem[ROW_BASE_DW + m_base + xr]
                        xv = _raw_load_v4i32(ap, x_row * (K * 2) + k_b + xc * 16, 0, 0)
                        fx.ptr_store(
                            xv, smem_ptr + (X_BASE_DW + xr * X_ROW_DW + xc * 4)
                        )

                def load_x_frag(x_lds_row, k16_idx):
                    off = x_lds_row + k16_idx * 8 + half * 4
                    return fx.Vector.from_elements(
                        [smem[off + i] for i in range_constexpr(4)], fx.Int32
                    )

                def read_scales_lds():
                    s_base = s_wave_lds + cc * 2
                    sw0 = smem[s_base]
                    sw1 = smem[s_base + 1]
                    any_e = fx.Boolean(False)
                    for bi in range_constexpr(4):
                        b0 = (sw0 >> (bi * 8)) & 255
                        b1 = (sw1 >> (bi * 8)) & 255
                        any_e = any_e | (b0 < 2) | (b0 > 252) | (b1 < 2) | (b1 > 252)
                    return sw0, sw1, _wave32_any(any_e)

                def compute_mt(sw0, sw1, is_edge, acc, mt_rows):
                    cc_safe = (cc < mt_rows).select(cc, fx.Int32(0))
                    x_lds_row = X_BASE_DW + cc_safe * X_ROW_DW
                    w_row_base = w_wave_lds + cc * W_ROW_DW
                    if is_edge:
                        for kb in range(KB_PER_BK):
                            xf0 = load_x_frag(x_lds_row, kb * 2)
                            xf1 = load_x_frag(x_lds_row, kb * 2 + 1)
                            hi_sw = (fx.Int32(kb) >> 2) != 0
                            shift = (kb & 3) * 8
                            sw = fx.Int32(hi_sw.select(sw1, sw0))
                            sb = (sw >> shift) & 255
                            sf = (
                                (sb == 0)
                                .select(fx.Int32(0x400000), sb << 23)
                                .bitcast(fx.Float32)
                            )
                            w_off = w_row_base + kb * 4
                            w_a = smem[w_off + half]
                            w_b = smem[w_off + 2 + half]
                            wf0 = fx.Vector.from_elements(
                                _decode_mxfp4_word_slow(w_a, sf), fx.Int32
                            )
                            wf1 = fx.Vector.from_elements(
                                _decode_mxfp4_word_slow(w_b, sf), fx.Int32
                            )
                            acc.store(_wmma_bf16(wf0, xf0, acc.load()))
                            acc.store(_wmma_bf16(wf1, xf1, acc.load()))
                    else:
                        for kb in range(KB_PER_BK):
                            xf0 = load_x_frag(x_lds_row, kb * 2)
                            xf1 = load_x_frag(x_lds_row, kb * 2 + 1)
                            hi_sw = (fx.Int32(kb) >> 2) != 0
                            shift = (kb & 3) * 8
                            sw = fx.Int32(hi_sw.select(sw1, sw0))
                            sb = (sw >> shift) & 255
                            ht0, ht1, lt0, lt1 = _make_mxfp4_perm_tables(sb)
                            w_off = w_row_base + kb * 4
                            w_a = smem[w_off + half]
                            w_b = smem[w_off + 2 + half]
                            wf0 = fx.Vector.from_elements(
                                _decode_mxfp4_word_fast(w_a, ht0, ht1, lt0, lt1),
                                fx.Int32,
                            )
                            wf1 = fx.Vector.from_elements(
                                _decode_mxfp4_word_fast(w_b, ht0, ht1, lt0, lt1),
                                fx.Int32,
                            )
                            acc.store(_wmma_bf16(wf0, xf0, acc.load()))
                            acc.store(_wmma_bf16(wf1, xf1, acc.load()))

                def store_epilogue(accs_list, active_mt):
                    n_col = n_wave_base + half * 8
                    for mt in range_constexpr(active_mt):
                        m_idx = mt * 16 + cc
                        if m_idx < t_cnt:
                            rt = smem[RT_BASE_DW + m_idx]
                            acc_m = accs_list[mt]
                            if const_expr(DOWN):
                                wt = _raw_load_i32(wtp, rt * 4, 0, 0).bitcast(
                                    fx.Float32
                                )
                                v_lo = fx.Vector.from_elements(
                                    [
                                        (acc_m[j] * wt).bitcast(fx.Int32)
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                                v_hi = fx.Vector.from_elements(
                                    [
                                        (acc_m[j + 4] * wt).bitcast(fx.Int32)
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                                _raw_store_v4i32(op, (rt * N + n_col) * 4, v_lo, 0)
                                _raw_store_v4i32(op, (rt * N + n_col + 4) * 4, v_hi, 0)
                            else:
                                act_pairs = []
                                for j in range_constexpr(4):
                                    a0 = _activate_hw(
                                        acc_m[2 * j],
                                        clamp,
                                        inv_clamp,
                                        neg_2log2e_inv_clamp,
                                    )
                                    a1 = _activate_hw(
                                        acc_m[2 * j + 1],
                                        clamp,
                                        inv_clamp,
                                        neg_2log2e_inv_clamp,
                                    )
                                    act_pairs.append(_pack_bf16_pair(a0, a1))
                                _raw_store_v4i32(
                                    op,
                                    (rt * N + n_col) * 2,
                                    fx.Vector.from_elements(act_pairs, fx.Int32),
                                    0,
                                )

                def run_tier(active_mt):
                    accs = [
                        fx.make_rmem_tensor(8, fx.Float32) for _ in range(active_mt)
                    ]
                    for mt in range_constexpr(active_mt):
                        accs[mt].fill(0)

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
        rdna_mxfp4_wmma(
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


def grouped_wmma(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    clamp: float,
) -> torch.Tensor:
    """Sort once, share each weight tile across up to 48 routes per expert."""
    max_mt = 1 if x.shape[0] <= 16 else 3
    tiles = _compact_sort(ids, max_mt * 16)
    routes = ids.numel()
    inv = 1.0 / clamp
    stream = torch.cuda.current_stream()

    def matmul(a, w, scales, down):
        n = w.shape[1]
        dtype = torch.float32 if down else x.dtype
        out = torch.empty((routes, n), device=x.device, dtype=dtype)
        _build_wmma(n, a.shape[1], down, max_mt, rdna_decode.INVARIANT)(
            a.view(-1).view(torch.int32),
            w.view(-1).view(torch.int32),
            scales.view(-1).view(torch.int32),
            out.view(-1),
            *tiles,
            weights.view(-1).view(torch.int32),
            float(clamp),
            inv,
            _NEG_2_LOG2E * inv,
            routes,
            stream,
        )
        return out

    act = matmul(x.contiguous(), w1, s1, False)
    return matmul(act, w2, s2, True)
