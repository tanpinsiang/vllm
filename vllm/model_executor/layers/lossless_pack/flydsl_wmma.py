# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave-private LDS and packed bf16x12 WMMA for gfx1151."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
    _NT_LOAD_AUX,
    _load_elem,
    _raw_load_v4i32,
    _store,
)
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .format import BLOCK, PackedWeight
from .gemv import _smd_dword
from .wmma import stagger_tiles


def _wmma_bf16(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


@functools.cache
def _build(M: int, N: int, K: int, HEAD: bool):
    assert 1 <= M <= 48 and N % 16 == 0 and K % 256 == 0
    STAGGER = stagger_tiles(K, HEAD)
    # Each wave shares the decoded weights across up to three WMMA tiles.
    # The FP32 head changes its K start after 32 rows.
    BM = min(M, 32) if HEAD else M
    MT = (BM + 15) // 16
    GRID_Y = (M + BM - 1) // BM
    NTILES = N // 16
    # A single wave also wins for the head with just one activation tile.
    large = NTILES >= 512 and NTILES % 4 == 0
    WAVES = 4 if large and not (HEAD and MT == 1) else 1
    # Map waves to the same K slice to share activation loads through L0.
    SAME_STAGGER = STAGGER > 1 and WAVES > 1 and NTILES % (WAVES * STAGGER) == 0
    PIPE = HEAD or K == 3072
    HAS_ODD = STAGGER > 1 or GRID_Y > 1
    STEPS = K // 256
    ROW_DW = 100  # 256 packed weights plus four dwords of padding.
    WAVE_DW = 16 * ROW_DW

    @flyc.kernel
    def packed_wmma(
        x: fx.Tensor,
        w: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
    ):
        xp, wp, ep, rp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, e, esc, y)
        ]
        shared = fx.SharedAllocator()
        smem_arr = shared.allocate(fx.Array[fx.Int32, WAVES * WAVE_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((WAVES * WAVE_DW,), (1,)))

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        if const_expr(SAME_STAGGER):
            stg = fx.block_idx.x % STAGGER
            grp = fx.block_idx.x // STAGGER
            tile = (grp * WAVES + wk) * STAGGER + stg
        else:
            tile = fx.block_idx.x * WAVES + wk

        pid_y = fx.block_idx.y
        m_base = pid_y * BM
        n = tile * 16 + cc
        wbase_lds = wk * WAVE_DW

        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(MT)]
        for mt in range_constexpr(MT):
            accs[mt].fill(0)

        x_row_bytes = [
            (((m_base + mt * 16 + cc) % M) * K * 2) for mt in range_constexpr(MT)
        ]
        e_row_off = n * (K // 256)
        if const_expr(HEAD):
            k_start0 = (pid_y * 128) % K if const_expr(GRID_Y > 1) else fx.Int32(0)
        else:
            k_start0 = (tile % STAGGER) * 128
        row_stride_bytes = K * 3 // 2

        # Period-3 base offsets for BK=256 (12 v4i32 loads/wave, only 6 addr VGPRs).
        ld256_q = []
        st256_q = []
        for q in range_constexpr(3):
            idx = q * 32 + lane
            r = idx // 24
            c = idx % 24
            ld256_q.append((tile * 16 + r) * row_stride_bytes + c * 16)
            st256_q.append(wbase_lds + r * ROW_DW + c * 4)

        rd_lds_base = wbase_lds + cc * ROW_DW + half * 3

        def issue_w256(k_start):
            k_bytes = (k_start // 2) * 3
            out = []
            for g in range_constexpr(4):
                row_add = g * 4 * row_stride_bytes
                for q in range_constexpr(3):
                    out.append(
                        _raw_load_v4i32(wp, ld256_q[q] + k_bytes, row_add, _NT_LOAD_AUX)
                    )
            return out

        def issue_w128(k_start):
            k_bytes = (k_start // 2) * 3
            out = []
            for s in range_constexpr(6):
                idx = s * 32 + lane
                r = idx // 12
                c = idx % 12
                out.append(
                    _raw_load_v4i32(
                        wp, (tile * 16 + r) * row_stride_bytes + c * 16 + k_bytes
                    )
                )
            return out

        def issue_e(k_start):
            return _load_elem(ep, e_row_off + k_start // 256, fx.Int32)

        def store_lds256(w_regs):
            for g in range_constexpr(4):
                lds_add = g * 4 * ROW_DW
                for q in range_constexpr(3):
                    fx.ptr_store(w_regs[g * 3 + q], smem_ptr + (st256_q[q] + lds_add))

        def store_lds128(w_regs):
            for s in range_constexpr(6):
                idx = s * 32 + lane
                r = idx // 12
                c = idx % 12
                fx.ptr_store(w_regs[s], smem_ptr + (wbase_lds + r * ROW_DW + c * 4))

        def decode_and_mma(k_start, base_word, nblks):
            for blk in range_constexpr(nblks):
                b = (base_word >> ((((k_start // 64) + blk) % 4) * 8)) & 255
                e2 = b * 0x00800080
                is_esc = b == 255
                for jj in range_constexpr(4):
                    j = blk * 4 + jj
                    raw4 = fx.make_rmem_tensor(4, fx.Int32)
                    if is_esc:
                        esc_idx = smem[rd_lds_base + (blk * 8) * 3 + 2]
                        vals = _raw_load_v4i32(rp, esc_idx * 128 + (jj * 2 + half) * 16)
                        for t in range_constexpr(4):
                            raw4[t] = vals[t]
                    else:
                        lo_off = rd_lds_base + j * 6
                        v0 = smem[lo_off]
                        v1 = smem[lo_off + 1]
                        v2 = smem[lo_off + 2]
                        for t in range_constexpr(4):
                            raw4[t] = _smd_dword(v0 if t < 2 else v1, v2, e2, t)
                    p_lo = []
                    p_hi = []
                    for t in range_constexpr(4):
                        d = raw4[t]
                        od = d.shuffle_xor(16, 32)
                        p_lo.append((half == 0).select(d, od))
                        p_hi.append((half == 0).select(od, d))
                    pairs = fx.Vector.from_elements(p_lo + p_hi, fx.Int32)
                    for mt in range_constexpr(MT):
                        xoff = x_row_bytes[mt] + k_start * 2 + j * 32
                        x0 = _raw_load_v4i32(xp, xoff)
                        x1 = _raw_load_v4i32(xp, xoff, 16)
                        a = fx.Vector.from_elements(
                            [x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]],
                            fx.Int32,
                        )
                        accs[mt].store(_wmma_bf16(a, pairs, accs[mt].load()))

        # An odd K stagger needs one half tile at each end.
        if const_expr(HAS_ODD):
            odd = (k_start0 & 255) != 0
            aligned = odd.select((k_start0 + 128) % K, k_start0)
            steps = odd.select(fx.Int32(STEPS - 1), fx.Int32(STEPS))
        else:
            aligned = fx.Int32(0)
            steps = fx.Int32(STEPS)

        if const_expr(PIPE):
            e_buf = fx.make_rmem_tensor(1, fx.Int32)
            if const_expr(HAS_ODD):
                if odd:
                    w0 = issue_w128(k_start0)
                    e0 = issue_e(k_start0)
                    store_lds128(w0)
                    first = issue_w256(aligned)
                    e_first = issue_e(aligned)
                    fx.rocdl.sched_barrier(0)
                    decode_and_mma(k_start0, e0, 2)
                    fx.rocdl.sched_barrier(0)
                    store_lds256(first)
                    e_buf[0] = e_first
                else:
                    first = issue_w256(aligned)
                    e_buf[0] = issue_e(aligned)
                    store_lds256(first)
            else:
                first = issue_w256(aligned)
                e_buf[0] = issue_e(aligned)
                store_lds256(first)

            for ii in range(steps - 1):
                cur = (ii * 256 + aligned) % K
                nxt = ((ii + 1) * 256 + aligned) % K
                w_next = issue_w256(nxt)
                e_next = issue_e(nxt)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, e_buf[0], 4)
                fx.rocdl.sched_barrier(0)
                store_lds256(w_next)
                e_buf[0] = e_next
            decode_and_mma(((steps - 1) * 256 + aligned) % K, e_buf[0], 4)
        else:
            # Short K projections favor occupancy over prefetching the next tile.
            if odd:
                w0 = issue_w128(k_start0)
                e0 = issue_e(k_start0)
                store_lds128(w0)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(k_start0, e0, 2)
            for ii in range(steps):
                cur = (ii * 256 + aligned) % K
                wc = issue_w256(cur)
                ec = issue_e(cur)
                store_lds256(wc)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(cur, ec, 4)

        if const_expr(HAS_ODD):  # noqa: SIM102
            if odd:
                end = k_start0 - 128
                last = issue_w128(end)
                e_last = issue_e(end)
                store_lds128(last)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(end, e_last, 2)

        for mt in range_constexpr(MT):
            for j in range_constexpr(8):
                if const_expr(mt * 16 + 2 * j < BM):
                    row_out = m_base + mt * 16 + 2 * j + half
                    if row_out < M:
                        if const_expr(HEAD):
                            _store(yp, row_out * N + n, accs[mt][j], fx.Float32)
                        else:
                            _store(
                                yp,
                                row_out * N + n,
                                accs[mt][j].to(fx.BFloat16),
                                fx.BFloat16,
                            )

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        packed_wmma(x, w, e, esc, y).launch(
            grid=(NTILES // WAVES, GRID_Y), block=(WAVES * 32,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def flydsl_wmma(
    x: torch.Tensor,
    pw: PackedWeight,
    *,
    head: bool = False,
) -> torch.Tensor:
    n, blocks = pw.e.shape
    k = blocks * BLOCK
    m = x.numel() // k
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.float32 if head else x.dtype)
    _build(m, n, k, head)(
        x.contiguous().view(-1).view(torch.int32),
        pw.p0.view(-1).view(torch.int32),
        pw.e.view(-1).view(torch.int32),
        pw.esc.view(-1).view(torch.int32),
        y.view(-1),
        torch.cuda.current_stream(),
    )
    return y
