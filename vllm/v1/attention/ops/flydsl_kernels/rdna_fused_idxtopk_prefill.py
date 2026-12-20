# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact FP8 indexer prefill and stable top-2048 for gfx1151.

Short contexts keep a tile of scores in cache for stable top-k. Long
contexts estimate a threshold from strided samples and admit every
score above it. Select by score and relative column, then sort indices.
Underfilled or overflowing rows repeat the full selection on device.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.flydsl_kernels.rdna_fp8_mqa_prefill import (
    _decode_k16_to_wmma_pair,
    _decode_v4i32_to_8bf16x2,
    _f32_rtne_bf16_f32_fast,
    _gload_f32,
    _gload_i32,
    _gload_v4i32,
    _make_rsrc_uniform,
    _maxnum_f32,
    _raw_load_v4i32,
    _raw_store_i32,
    _readfirstlane,
    _shrui,
    _supports_mqa_prefill,
    _wave32_any,
    _wmma_bf16_gfx11,
    flydsl_fp8_mqa_prefill_logits_gfx1151,
)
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


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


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


def _gstore_i32(addr_i64, val_i32, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    llvm.store(fx.Int32(val_i32).ir_value(), ptr, alignment=align)


@flyc.jit
def _block_excl_scan_i32_256(val, wave_buf, wave_off, lane, wave):
    """Exclusive prefix sum across 256 threads (8 wave32 waves)."""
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
    """Exclusive predicate prefix sum across 256 threads via wave32 ballot+mbcnt."""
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
    """Find the first bin whose inclusive count reaches target_k."""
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


_TOPK = 2048
_F32_INF_BITS = 0x7F800000
_F32_NINF_BITS = -8388608  # 0xFF800000
_F32_NEG_MAX_BITS = -8388609  # 0xFF7FFFFF
_BIN_PINF = 31
_BIN_ZERO = 1024
_BIN_NINF = 2047
_CNT_PAD = 16  # 64 B per row counter -> zero cache-line false sharing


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


@flyc.jit
def _bitonic_sort_2048_lds_fast(buf, tid):
    """Sort 2048 indices in LDS using 256 threads and 27 barriers.

    For log_j <= 4 (j <= 16), each wave32 owns disjoint 64-element blocks in LDS
    (g = p*256 + 32*w + lane -> ix0, ix1 in [2*p*256 + 64*w .. +63]), so no
    cross-wave workgroup barrier is required inside those 45 inner substages.
    """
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


@functools.cache
def _build_sample_kth_thresh_kernel():
    """1-pass 11-bit fp16 histogram on sampled logits -> conservative tau_f32[row].

    Reset the per-row candidate counters.
    LDS: 8,512 B (7 WGs/WGP), THREADS = 256.
    """
    THREADS = 256

    @flyc.kernel
    def sample_kth_thresh_gfx1151(
        samp_addr: fx.Int64,  # [m, n_s] f32
        lo_s_addr: fx.Int64,  # [m] i32
        hi_s_addr: fx.Int64,  # [m] i32
        lo_addr: fx.Int64,  # [m] i32 (original full-N lo)
        hi_addr: fx.Int64,  # [m] i32 (original full-N hi)
        tau_addr: fx.Int64,  # [m] f32 (stored as i32 bits)
        cnt_addr: fx.Int64,  # [m * _CNT_PAD] i32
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
                # A short row needs no selection. Admit all keys for tiny samples.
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
        sample_kth_thresh_gfx1151(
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


@functools.cache
def _build_fused_thresh_filter_kernel(
    CAP: int = 5120,
    CONTIG_W: bool = True,
    K_AUX: int = 0,
):
    """Filter FP8 WMMA scores and append survivors using one atomic per wave."""
    BM_Q = 16
    BM_QH = 64
    MT = 4
    NT = 2
    BN = 256
    THREADS = 256
    ROW_DW = 64
    Q_LDS_DW = BM_QH * ROW_DW
    Q_LD_ITERS = 2
    Q_ROWS_PER_ITER = 32
    ROW_CAP_BYTES = CAP * 4

    @flyc.kernel
    def flydsl_fused_thresh_filter_gfx1151(
        q_addr: fx.Int64,
        k_addr: fx.Int64,
        sc_addr: fx.Int64,
        w_addr: fx.Int64,
        lo_addr: fx.Int64,
        hi_addr: fx.Int64,
        tau_addr: fx.Int64,  # [m] f32
        cand_ord_addr: fx.Int64,  # [m, CAP] i32
        cand_idx_addr: fx.Int64,  # [m, CAP] i32
        cnt_addr: fx.Int64,  # [m * _CNT_PAD] i32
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
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, Q_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((Q_LDS_DW,), (1,)))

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
        scale_65536 = fx.Float32(65536.0)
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

            # Load Q[16, 4, 128] into XOR-swizzled LDS.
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
                        0,
                    )
                )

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

            cand_o_rsrc = _make_rsrc_uniform(
                cand_ord_addr + fx.Int64(m_blk) * fx.Int64(ROW_CAP_BYTES),
                BM_Q * ROW_CAP_BYTES,
            )
            cand_i_rsrc = _make_rsrc_uniform(
                cand_idx_addr + fx.Int64(m_blk) * fx.Int64(ROW_CAP_BYTES),
                BM_Q * ROW_CAP_BYTES,
            )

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
                        _raw_load_v4i32(k_rsrc, k_voffs[nt], 0, K_AUX)
                        for nt in range_constexpr(NT)
                    ]
                    k_raw[1] = [
                        _raw_load_v4i32(k_rsrc, k_voffs[nt], 32, K_AUX)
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
                                    k_rsrc, k_voffs[nt], (k32 + 2) * 32, K_AUX
                                )
                                for nt in range_constexpr(NT)
                            ]
                        kb0_list = []
                        kb1_list = []
                        for nt in range_constexpr(NT):
                            kb0, kb1 = _decode_k16_to_wmma_pair(k_raw[k32][nt], half)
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

                    col_lane = n_wave_g + lane
                    sc0 = sc_regs[0]
                    sc1 = sc_regs[1]
                    all_inside = (
                        (n_wave_g >= wg_max_lo) & (n_wave_end <= wg_min_hi) & m_full
                    )
                    all_lo_zero = wg_max_lo == fx.Int32(0)

                    if all_inside & all_lo_zero:
                        for mt in range_constexpr(MT):
                            q_base = m_blk + fx.Int32(mt * 4)
                            tau_v4 = _gload_v4i32(
                                tau_addr + fx.Int64(q_base) * fx.Int64(4), align=4
                            )
                            v0 = accs[mt][0].load()
                            v1 = accs[mt][1].load()
                            w_a_l = w_a_pre[mt]
                            w_b_l = w_b_pre[mt]
                            for qi in range_constexpr(4):
                                r_c = mt * 4 + qi
                                q_row = q_base + fx.Int32(qi)
                                tau_f = tau_v4[qi].bitcast(fx.Float32)
                                d00 = _f32_rtne_bf16_f32_fast(v0[2 * qi]) * sc0
                                d01 = _f32_rtne_bf16_f32_fast(v0[2 * qi + 1]) * sc0
                                p0 = fx.Float32(
                                    fmath.fma(
                                        _maxnum_f32(d01, zero_f).ir_value(),
                                        w_b_l[qi].ir_value(),
                                        (
                                            _maxnum_f32(d00, zero_f) * w_a_l[qi]
                                        ).ir_value(),
                                    )
                                )
                                s0 = p0 + p0.shuffle_xor(16, 32)

                                d10 = _f32_rtne_bf16_f32_fast(v1[2 * qi]) * sc1
                                d11 = _f32_rtne_bf16_f32_fast(v1[2 * qi + 1]) * sc1
                                p1 = fx.Float32(
                                    fmath.fma(
                                        _maxnum_f32(d11, zero_f).ir_value(),
                                        w_b_l[qi].ir_value(),
                                        (
                                            _maxnum_f32(d10, zero_f) * w_a_l[qi]
                                        ).ir_value(),
                                    )
                                )
                                s1 = p1 + p1.shuffle_xor(16, 32)

                                val = (half == fx.Int32(0)).select(s0, s1)
                                admit = ~(val <= tau_f)
                                amask = _ballot32(admit)
                                if amask != fx.Int32(0):
                                    w_cnt = _ctpop32(amask)
                                    lane_off = _mbcnt_lo(amask, 0)
                                    base_pos = fx.Int32(0)
                                    if lane == fx.Int32(0):
                                        base_pos = _global_atomic_add_i32(
                                            cnt_addr
                                            + fx.Int64(q_row * fx.Int32(_CNT_PAD))
                                            * fx.Int64(4),
                                            w_cnt,
                                        )
                                    base_pos = _readfirstlane(base_pos)
                                    pos = base_pos + lane_off
                                    if admit & (pos < fx.Int32(CAP)):
                                        ord_v = _ord_signed_f32_from_bits(
                                            val.bitcast(fx.Int32)
                                        )
                                        r_soff = fx.Int32(r_c * ROW_CAP_BYTES)
                                        _raw_store_i32(
                                            cand_o_rsrc,
                                            pos * fx.Int32(4),
                                            ord_v,
                                            r_soff,
                                            0,
                                        )
                                        _raw_store_i32(
                                            cand_i_rsrc,
                                            pos * fx.Int32(4),
                                            col_lane,
                                            r_soff,
                                            0,
                                        )
                    else:
                        for mt in range_constexpr(MT):
                            q_base = m_blk + fx.Int32(mt * 4)
                            v0 = accs[mt][0].load()
                            v1 = accs[mt][1].load()
                            w_a_l = w_a_pre[mt]
                            w_b_l = w_b_pre[mt]
                            for qi in range_constexpr(4):
                                r_c = mt * 4 + qi
                                q_row = q_base + fx.Int32(qi)
                                q_safe = (q_row < m).select(q_row, fx.Int32(0))
                                tau_f = _gload_f32(
                                    tau_addr + fx.Int64(q_safe) * fx.Int64(4)
                                )
                                lo_q = fx.max(
                                    _gload_i32(
                                        lo_addr + fx.Int64(q_safe) * fx.Int64(4)
                                    ),
                                    fx.Int32(0),
                                )
                                hi_q = fx.min(
                                    _gload_i32(
                                        hi_addr + fx.Int64(q_safe) * fx.Int64(4)
                                    ),
                                    n,
                                )
                                d00 = _f32_rtne_bf16_f32_fast(v0[2 * qi]) * sc0
                                d01 = _f32_rtne_bf16_f32_fast(v0[2 * qi + 1]) * sc0
                                p0 = fx.Float32(
                                    fmath.fma(
                                        _maxnum_f32(d01, zero_f).ir_value(),
                                        w_b_l[qi].ir_value(),
                                        (
                                            _maxnum_f32(d00, zero_f) * w_a_l[qi]
                                        ).ir_value(),
                                    )
                                )
                                s0 = p0 + p0.shuffle_xor(16, 32)

                                d10 = _f32_rtne_bf16_f32_fast(v1[2 * qi]) * sc1
                                d11 = _f32_rtne_bf16_f32_fast(v1[2 * qi + 1]) * sc1
                                p1 = fx.Float32(
                                    fmath.fma(
                                        _maxnum_f32(d11, zero_f).ir_value(),
                                        w_b_l[qi].ir_value(),
                                        (
                                            _maxnum_f32(d10, zero_f) * w_a_l[qi]
                                        ).ir_value(),
                                    )
                                )
                                s1 = p1 + p1.shuffle_xor(16, 32)

                                val = (half == fx.Int32(0)).select(s0, s1)
                                in_m = (
                                    (q_row < m) & (col_lane >= lo_q) & (col_lane < hi_q)
                                )
                                admit = in_m & (~(val <= tau_f))
                                amask = _ballot32(admit)
                                if amask != fx.Int32(0):
                                    w_cnt = _ctpop32(amask)
                                    lane_off = _mbcnt_lo(amask, 0)
                                    base_pos = fx.Int32(0)
                                    if lane == fx.Int32(0):
                                        base_pos = _global_atomic_add_i32(
                                            cnt_addr
                                            + fx.Int64(q_row * fx.Int32(_CNT_PAD))
                                            * fx.Int64(4),
                                            w_cnt,
                                        )
                                    base_pos = _readfirstlane(base_pos)
                                    pos = base_pos + lane_off
                                    if admit & (pos < fx.Int32(CAP)):
                                        ord_v = _ord_signed_f32_from_bits(
                                            val.bitcast(fx.Int32)
                                        )
                                        rel_ix = col_lane - lo_q
                                        r_soff = fx.Int32(r_c * ROW_CAP_BYTES)
                                        _raw_store_i32(
                                            cand_o_rsrc,
                                            pos * fx.Int32(4),
                                            ord_v,
                                            r_soff,
                                            0,
                                        )
                                        _raw_store_i32(
                                            cand_i_rsrc,
                                            pos * fx.Int32(4),
                                            rel_ix,
                                            r_soff,
                                            0,
                                        )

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
        flydsl_fused_thresh_filter_gfx1151(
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


@functools.cache
def _build_cand_select_sort_kernel(CAP: int = 5120):
    """Radix selection with column tie-break and bitonic sort.

    Queue rows with too few or too many candidates for exact recomputation.
    (guaranteed 100% exact fallback for adversarial tie/skew rows).
    LDS: 8,512 B -> 7 WGs/WGP, THREADS = 256.
    """
    THREADS = 256
    ROW_CAP_BYTES = CAP * 4

    @flyc.kernel
    def cand_select_sort_gfx1151(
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
                        # Two passes cover every supported context length.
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

                    # Reuse the histogram for selected relative indices.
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
        cand_select_sort_gfx1151(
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


def _cached_topk(q, kv, weights, lo, hi, out, *, budget_mb):
    """Reuse one buffer across disjoint query tiles on the current stream."""
    m, n = q.shape[0], kv[0].shape[0]
    tile = min(m, max(16, (budget_mb << 20) // (4 * n * 16) * 16))
    buf = torch.empty((tile, n), dtype=torch.float32, device=q.device)
    for start in range(0, m, tile):
        sl = slice(start, min(start + tile, m))
        rows = sl.stop - start
        logits = flydsl_fp8_mqa_prefill_logits_gfx1151(
            q[sl], kv, weights[sl], lo[sl], hi[sl], out=buf[:rows], topk_only=True
        )
        assert logits is not None
        top_k_per_row_prefill(logits, lo[sl], hi[sl], out[sl], rows, n, 1, _TOPK)


def _sampled_topk(q, kv, weights, lo, hi, out):
    k, scale = kv
    m, n = q.shape[0], k.shape[0]
    stride = 32
    sample_k = k[::stride], scale[::stride].contiguous()
    ns = sample_k[0].shape[0]
    lo_s = (lo + stride - 1) // stride
    hi_s = (hi + stride - 1) // stride
    target = int((_TOPK / stride) * 1.55)
    tile = min(512, m)
    cap = 5120
    device = q.device
    samp = torch.empty((tile, ns), dtype=torch.float32, device=device)
    tau = torch.empty(tile, dtype=torch.float32, device=device)
    cnt = torch.empty(tile * _CNT_PAD, dtype=torch.int32, device=device)
    scores = torch.empty((tile, cap), dtype=torch.int32, device=device)
    idx = torch.empty_like(scores)
    rows = torch.empty(m, dtype=torch.int32, device=device)
    count = torch.zeros(1, dtype=torch.int32, device=device)
    threshold = _build_sample_kth_thresh_kernel()
    admit = _build_fused_thresh_filter_kernel(CAP=cap, CONTIG_W=weights.is_contiguous())
    select = _build_cand_select_sort_kernel(CAP=cap)
    stream = torch.cuda.current_stream(device)
    strip = 1 if tile <= 32 else 8
    gn = triton.cdiv(n, strip * 256)
    for start in range(0, m, tile):
        sl = slice(start, min(start + tile, m))
        cm = sl.stop - start
        q_c, w_c = q[sl], weights[sl]
        left, right = lo[sl], hi[sl]
        l_s, r_s = lo_s[sl], hi_s[sl]
        logits = flydsl_fp8_mqa_prefill_logits_gfx1151(
            q_c, sample_k, w_c, l_s, r_s, out=samp[:cm], topk_only=True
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
            triton.cdiv(cm, 16),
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

    # Only failed rows get nonempty bounds. The remaining workgroups
    # skip all logits without synchronizing the queue length to the CPU.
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
    _cached_topk(q_fb, kv, w_fb, lo_fb, hi_fb, out_fb, budget_mb=64)
    _scatter_fallback[(m,)](rows, count, out_fb, out, out.stride(0))


def try_indexer_prefill(q, kv, weights, lo, hi, out, *, sampled: bool) -> bool:
    if not _supports_mqa_prefill(q, kv, weights, lo, hi):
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
    # Cached tiles win through nine 8K chunks on Strix Halo.
    if sampled and n > 73728 and 31 * 32 * kv[0].stride(0) + 128 < 1 << 31:
        logger.info_once("Using gfx1151 sampled FP8 indexer with exact stable top-k")
        _sampled_topk(q, kv, weights, lo, hi, out)
    else:
        logger.info_once("Using gfx1151 cache-tiled FP8 indexer with stable top-k")
        _cached_topk(q, kv, weights, lo, hi, out, budget_mb=24 if n <= 98304 else 16)
    return True
