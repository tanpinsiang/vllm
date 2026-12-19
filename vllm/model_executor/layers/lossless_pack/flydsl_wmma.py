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


def _select_waves(m: int, n: int, k: int) -> int:
    ntiles = n // 16
    # Bound per-workgroup LDS to keep at least two groups resident.
    if ntiles >= 192 and k >= 1536:
        if m <= 3 and ntiles % 4 == 0:
            return 4
        if m <= 12 and ntiles % 2 == 0:
            return 2
    return 1


@functools.cache
def _build(
    M: int,
    N: int,
    K: int,
    STAGGER: int,
    HEAD: bool,
    WAVES: int,
    SHIFT: int,
):
    assert 1 <= M <= 48
    TILES = (M + 15) // 16
    assert N % (16 * WAVES) == 0
    assert K % 256 == 0 and K >= 512

    # Use smaller K blocks to fit a wider activation tile in LDS.
    BK = 128 if M > 16 else 256
    ROW_DW = BK * 3 // 8 + 4
    X_ROW_DW = BK // 2
    WAVE_DW = 16 * ROW_DW
    X_DW = M * X_ROW_DW
    TOT_WAVE_DW = WAVE_DW + X_DW
    STEPS = K // BK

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
        smem_arr = shared.allocate(fx.Array[fx.Int32, WAVES * TOT_WAVE_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((WAVES * TOT_WAVE_DW,), (1,)))

        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16
        tile = fx.block_idx.x * WAVES + wk
        n = tile * 16 + cc

        wbase_lds = wk * TOT_WAVE_DW
        xbase_lds = wbase_lds + WAVE_DW

        acc = [fx.make_rmem_tensor(8, fx.Float32) for t in range_constexpr(TILES)]
        for t in range_constexpr(TILES):
            acc[t].fill(0)

        e_row_off = n * (K // 256)
        start = fx.Int32(SHIFT) if const_expr(HEAD) else (tile % STAGGER) * 128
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
        x_rd_base = [
            xbase_lds + (16 * t + cc % min(16, M - 16 * t)) * X_ROW_DW
            for t in range_constexpr(TILES)
        ]
        v4_ty = ir.VectorType.get([4], ir.IntegerType.get_signless(32))

        def issue_weights(k_start, width):
            k_bytes = (k_start // 2) * 3
            out = []
            if const_expr(width == 256):
                for g in range_constexpr(4):
                    row_add = g * 4 * row_stride_bytes
                    for q in range_constexpr(3):
                        out.append(
                            _raw_load_v4i32(
                                wp, ld256_q[q] + k_bytes, row_add, _NT_LOAD_AUX
                            )
                        )
            else:
                for j in range_constexpr(6):
                    idx = j * 32 + lane
                    off = (tile * 16 + idx // 12) * row_stride_bytes + idx % 12 * 16
                    out.append(_raw_load_v4i32(wp, off + k_bytes))
            return out

        def issue_e(k_start):
            return _load_elem(ep, e_row_off + k_start // 256, fx.Int32)

        def load_x(k_start, width):
            if const_expr(width == 256):
                for row in range(M):
                    xv = _raw_load_v4i32(xp, (row * K + k_start) * 2 + lane * 16)
                    fx.ptr_store(xv, smem_ptr + (xbase_lds + row * X_ROW_DW + lane * 4))
            else:
                for group in range(M // 2):
                    row = group * 2 + half
                    xv = _raw_load_v4i32(xp, (row * K + k_start) * 2 + cc * 16)
                    fx.ptr_store(xv, smem_ptr + (xbase_lds + row * X_ROW_DW + cc * 4))
                if const_expr(M % 2):  # noqa: SIM102
                    if half == 0:
                        xv = _raw_load_v4i32(xp, ((M - 1) * K + k_start) * 2 + cc * 16)
                        fx.ptr_store(
                            xv, smem_ptr + (xbase_lds + (M - 1) * X_ROW_DW + cc * 4)
                        )

        def stage(w_regs, width):
            if const_expr(width == 256):
                for g in range_constexpr(4):
                    lds_add = g * 4 * ROW_DW
                    for q in range_constexpr(3):
                        fx.ptr_store(
                            w_regs[g * 3 + q], smem_ptr + (st256_q[q] + lds_add)
                        )
            else:
                for j in range_constexpr(6):
                    idx = j * 32 + lane
                    off = wbase_lds + idx // 12 * ROW_DW + idx % 12 * 4
                    fx.ptr_store(w_regs[j], smem_ptr + off)

        def decode_and_mma(k_start, base_word, acc_t, nblks):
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
                    for tile_m in range_constexpr(TILES):
                        xoff = x_rd_base[tile_m] + j * 8
                        x0 = fx.Vector(
                            fx.ptr_load(smem_ptr + xoff, v4_ty), shape=4, dtype=fx.Int32
                        )
                        x1 = fx.Vector(
                            fx.ptr_load(smem_ptr + (xoff + 4), v4_ty),
                            shape=4,
                            dtype=fx.Int32,
                        )
                        a = fx.Vector.from_elements(
                            [x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]],
                            fx.Int32,
                        )
                        acc_t[tile_m].store(_wmma_bf16(a, pairs, acc_t[tile_m].load()))

        e_buf = fx.make_rmem_tensor(1, fx.Int32)

        # A stagger of 128 modulo 256 needs half tiles at both ends.
        if const_expr(BK == 256 and (not HEAD or SHIFT != 0)):
            odd = (start & 255) != 0
            aligned = odd.select((start + 128) % K, start)
            if odd:
                w0 = issue_weights(start, 128)
                e0 = issue_e(start)
                load_x(start, 128)
                stage(w0, 128)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(start, e0, acc, 2)
                fx.rocdl.sched_barrier(0)
            steps = odd.select(fx.Int32(STEPS - 2), fx.Int32(STEPS - 1))
        else:
            aligned = start
            steps = fx.Int32(STEPS - 1)

        first = issue_weights(aligned, BK)
        e_buf[0] = issue_e(aligned)
        load_x(aligned, BK)
        stage(first, BK)
        for ii in range(steps):
            cur = (ii * BK + aligned) % K
            nxt = ((ii + 1) * BK + aligned) % K
            w_next = issue_weights(nxt, BK)
            e_next = issue_e(nxt)
            fx.rocdl.sched_barrier(0)
            decode_and_mma(cur, e_buf[0], acc, BK // 64)
            fx.rocdl.sched_barrier(0)
            stage(w_next, BK)
            load_x(nxt, BK)
            e_buf[0] = e_next

        decode_and_mma((steps * BK + aligned) % K, e_buf[0], acc, BK // 64)
        if const_expr(BK == 256 and (not HEAD or SHIFT != 0)):  # noqa: SIM102
            if odd:
                end = start - 128
                last = issue_weights(end, 128)
                e_last = issue_e(end)
                load_x(end, 128)
                stage(last, 128)
                fx.rocdl.sched_barrier(0)
                decode_and_mma(end, e_last, acc, 2)

        for j in range_constexpr((M + 1) // 2):
            if 2 * j + half < M:
                if const_expr(HEAD):
                    _store(yp, (2 * j + half) * N + n, acc[j // 8][j % 8], fx.Float32)
                else:
                    _store(
                        yp,
                        (2 * j + half) * N + n,
                        acc[j // 8][j % 8].to(fx.BFloat16),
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
            grid=(N // (16 * WAVES),), block=(WAVES * 32,), stream=stream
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
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    y = x.new_empty((m, n), dtype=torch.float32 if head else x.dtype)
    # The head's hipBLASLt solution advances the first K tile every 32 rows.
    step = 32 if head else m
    for row in range(0, m, step):
        rows = min(step, m - row)
        waves = _select_waves(rows, n, k)
        run = _build(rows, n, k, stagger_tiles(k, head), head, waves, (row // 32) * 128)
        run(
            flat[row : row + rows].view(-1).view(torch.int32),
            pw.p0.view(-1).view(torch.int32),
            pw.e.view(-1).view(torch.int32),
            pw.esc.view(-1).view(torch.int32),
            y[row : row + rows].view(-1),
            torch.cuda.current_stream(),
        )
    return y.view(*x.shape[:-1], n)
