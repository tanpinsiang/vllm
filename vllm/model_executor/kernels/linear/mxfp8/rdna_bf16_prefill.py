# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 prefill on gfx1151 with 64-wide WMMA steps and FP32 accumulation."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .rdna_wmma import _wmma_bf16

_NT_STORE_AUX = 6  # gfx11 slc | dlc
_MAX_BUF_BYTES = (1 << 31) - 1  # AMD 32-bit signed raw buffer byte-offset limit


def _raw_load_v4i32_soff(ptr, voff_bytes, soff_bytes):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _store_raw_i32(ptr, off_i32, val_i32):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_i32) * fx.Int32(4)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            val_i32.ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(_NT_STORE_AUX).ir_value(),
        ],
        [],
        [],
    )


def _f32_to_bf16_u16_rtne(val_f32):
    return val_f32.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) & fx.Int32(0xFFFF)


# N, K -> waves along N, adjacent N tiles, K stagger axis, K splits.
_TILES = {
    (18432, 3072): (4, 6, "m", 1),
    (3072, 4096): (4, 6, "m", 1),
    (4096, 3072): (2, 8, None, 1),
    (3072, 12288): (4, 4, "n", 2),
    (3072, 1536): (2, 8, None, 1),
    (12288, 3072): (4, 6, "m", 1),
    (4608, 3072): (4, 6, "m", 1),
    (3072, 768): (2, 8, None, 1),
}


@functools.cache
def _build_dense_bf16_gemm(N: int, K: int, STRIDE: int, M_TAIL: bool):
    WN, GROUP_SIZE, K_STAGGER_MODE, SPLIT_K = _TILES[N, K]
    WM, MT, NT = 2, 4, 4
    BK = 64
    BM = WM * MT * 16
    BN = WN * NT * 16
    assert N % BN == 0, f"N={N} must be divisible by BN={BN}"
    assert K % (BK * SPLIT_K) == 0, f"K={K} must be divisible by {BK * SPLIT_K}"
    K_PER_SPLIT = K // SPLIT_K
    STEPS = K_PER_SPLIT // BK

    assert N % (BN * GROUP_SIZE) == 0
    N_GROUPS = N // (BN * GROUP_SIZE)
    WAVES = WM * WN
    THREADS = WAVES * 32
    CHUNKS_PER_ROW = 8
    A_LD_ITERS = (BM * CHUNKS_PER_ROW) // THREADS
    B_LD_ITERS = (BN * CHUNKS_PER_ROW) // THREADS
    ROWS_PER_ITER = THREADS // CHUNKS_PER_ROW

    ROW_DW = 36  # 32 dwords + 4-dword bank-conflict-free padding
    A_STAGE_DW = BM * ROW_DW
    B_STAGE_DW = BN * ROW_DW
    TOTAL_LDS_DW = A_STAGE_DW + B_STAGE_DW
    assert TOTAL_LDS_DW * 4 <= 65536

    @flyc.kernel
    def dense_bf16_gemm_gfx11(x: fx.Tensor, w: fx.Tensor, y: fx.Tensor, rows: fx.Int32):
        xp, wp, yp = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, y)]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        pid = fx.block_idx.x
        sk_id = fx.block_idx.z if const_expr(SPLIT_K > 1) else fx.Int32(0)
        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32
        cc = lane % 16
        half = lane // 16

        # Traverse consecutive N groups in opposite directions to reuse X.
        gid = fx.block_idx.y
        pid_n = gid * GROUP_SIZE + pid % GROUP_SIZE
        raw_m = pid // GROUP_SIZE
        grid_m = (rows + BM - 1) // BM
        pid_m = ((gid & 1) != 0).select(grid_m - 1 - raw_m, raw_m)
        m_blk = pid_m * fx.Int32(BM)
        n_blk = pid_n * fx.Int32(BN)
        wm_id = wave // fx.Int32(WN)
        wn_id = wave % fx.Int32(WN)
        m_wave = wm_id * fx.Int32(MT * 16)
        n_wave = wn_id * fx.Int32(NT * 16)

        ld_r0 = tid // fx.Int32(8)
        ld_c0 = tid % fx.Int32(8)
        if const_expr(not M_TAIL):
            a_g_base = (m_blk + ld_r0) * fx.Int32(K * 2) + ld_c0 * fx.Int32(16)
        else:
            a_g_offs = []
            for it in range_constexpr(A_LD_ITERS):
                row_a = m_blk + ld_r0 + fx.Int32(it * ROWS_PER_ITER)
                row_clamped = (row_a < rows).select(row_a, (rows - 1))
                a_g_offs.append(row_clamped * fx.Int32(K * 2) + ld_c0 * fx.Int32(16))

        b_g_base = (n_blk + ld_r0) * fx.Int32(STRIDE * 2) + ld_c0 * fx.Int32(16)
        lds_st_base = ld_r0 * fx.Int32(ROW_DW) + ld_c0 * fx.Int32(4)
        a_rd_base = (m_wave + cc) * fx.Int32(ROW_DW)
        b_rd_base = fx.Int32(A_STAGE_DW) + (n_wave + cc) * fx.Int32(ROW_DW)

        accs = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)] for _ in range(MT)
        ]
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                accs[mt][nt].fill(0)

        k_split_base = (
            (sk_id * fx.Int32(K_PER_SPLIT * 2))
            if const_expr(SPLIT_K > 1)
            else fx.Int32(0)
        )
        if const_expr(K_STAGGER_MODE == "n"):
            k_off0 = (pid_n * fx.Int32(3)) % fx.Int32(STEPS)
        elif const_expr(K_STAGGER_MODE == "m"):
            k_off0 = (pid_m * fx.Int32(3)) % fx.Int32(STEPS)
        else:
            k_off0 = fx.Int32(0)

        def k_step_bytes(step_idx):
            s = (
                ((step_idx + k_off0) % fx.Int32(STEPS))
                if const_expr(K_STAGGER_MODE is not None)
                else step_idx
            )
            return k_split_base + s * fx.Int32(128)

        def issue_a(kb, it):
            if const_expr(not M_TAIL):
                return _raw_load_v4i32_soff(
                    xp, a_g_base, kb + fx.Int32(it * ROWS_PER_ITER * K * 2)
                )
            return _raw_load_v4i32_soff(xp, a_g_offs[it], kb)

        def issue_b(kb, it):
            return _raw_load_v4i32_soff(
                wp, b_g_base, kb + fx.Int32(it * ROWS_PER_ITER * STRIDE * 2)
            )

        def store_ab(ar, br):
            for it in range_constexpr(A_LD_ITERS):
                fx.ptr_store(
                    ar[it],
                    smem_ptr + (lds_st_base + fx.Int32(it * ROWS_PER_ITER * ROW_DW)),
                )
            for it in range_constexpr(B_LD_ITERS):
                fx.ptr_store(
                    br[it],
                    smem_ptr
                    + (
                        fx.Int32(A_STAGE_DW)
                        + lds_st_base
                        + fx.Int32(it * ROWS_PER_ITER * ROW_DW)
                    ),
                )

        def load_a(mt, k16):
            off = a_rd_base + fx.Int32(mt * 16 * ROW_DW + k16 * 8)
            return fx.Vector.from_elements(
                [smem[off + fx.Int32(i)] for i in range_constexpr(8)], fx.Int32
            )

        def load_b(nt, k16):
            off = b_rd_base + fx.Int32(nt * 16 * ROW_DW + k16 * 8)
            return fx.Vector.from_elements(
                [smem[off + fx.Int32(i)] for i in range_constexpr(8)], fx.Int32
            )

        def compute_bk(next_kb, has_next: bool):
            a_out = (
                [issue_a(next_kb, it) for it in range_constexpr(A_LD_ITERS)]
                if const_expr(has_next)
                else None
            )
            b_out = (
                [issue_b(next_kb, it) for it in range_constexpr(B_LD_ITERS)]
                if const_expr(has_next)
                else None
            )

            # Rotate three A fragments and delay overwriting B until its last use.
            a_slots = [load_a(0, 0), load_a(1, 0), None]
            b_cur = [load_b(nt, 0) for nt in range_constexpr(NT)]
            for k16 in range_constexpr(4):
                for mt in range_constexpr(MT):
                    cur_s = (k16 * MT + mt) % 3
                    g_idx = k16 * MT + mt + 2
                    if const_expr(g_idx < 4 * MT):
                        a_slots[g_idx % 3] = load_a(g_idx % MT, g_idx // MT)
                    for nt in range_constexpr(NT):
                        accs[mt][nt].store(
                            _wmma_bf16(a_slots[cur_s], b_cur[nt], accs[mt][nt].load())
                        )
                        if const_expr(mt == MT - 1 and k16 + 1 < 4 and nt > 0):
                            b_cur[nt - 1] = load_b(nt - 1, k16 + 1)
                        if const_expr(mt == 0 and k16 > 0 and nt == 0):
                            b_cur[NT - 1] = load_b(NT - 1, k16)
            return a_out, b_out

        k0_b = k_step_bytes(fx.Int32(0))
        a0 = [issue_a(k0_b, it) for it in range_constexpr(A_LD_ITERS)]
        b0 = [issue_b(k0_b, it) for it in range_constexpr(B_LD_ITERS)]
        store_ab(a0, b0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        for step in range(STEPS - 1):
            nxt_kb = k_step_bytes(step + fx.Int32(1))
            a_nxt, b_nxt = compute_bk(nxt_kb, True)
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            store_ab(a_nxt, b_nxt)
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        compute_bk(fx.Int32(0), False)

        if const_expr(SPLIT_K == 1):
            is_even_cc = (cc & fx.Int32(1)) == fx.Int32(0)
            n_half_stride = fx.Int32(N // 2)
            for mt in range_constexpr(MT):
                row_base = m_blk + m_wave + fx.Int32(mt * 16) + half
                for nt in range_constexpr(NT):
                    col_pair = (n_blk + n_wave + fx.Int32(nt * 16) + cc) >> fx.Int32(1)
                    v = accs[mt][nt].load()
                    packed_list = []
                    for j in range_constexpr(8):
                        b0_u = _f32_to_bf16_u16_rtne(v[j])
                        b1_u = b0_u.shuffle_xor(1, 32)
                        packed_list.append(b0_u | (b1_u << fx.Int32(16)))
                    if is_even_cc:
                        for j in range_constexpr(8):
                            row_out = row_base + fx.Int32(2 * j)
                            if (not M_TAIL) or (row_out < rows):
                                _store_raw_i32(
                                    yp,
                                    row_out * n_half_stride + col_pair,
                                    packed_list[j],
                                )
        else:
            slice_off = sk_id * (rows * N)
            for mt in range_constexpr(MT):
                row_base = m_blk + m_wave + fx.Int32(mt * 16) + half
                for nt in range_constexpr(NT):
                    col = n_blk + n_wave + fx.Int32(nt * 16) + cc
                    v = accs[mt][nt].load()
                    for j in range_constexpr(8):
                        row_out = row_base + fx.Int32(2 * j)
                        if (not M_TAIL) or (row_out < rows):
                            _store_raw_i32(
                                yp,
                                slice_off + row_out * fx.Int32(N) + col,
                                v[j].bitcast(fx.Int32),
                            )

    @flyc.jit
    def go(
        x: fx.Tensor,
        w: fx.Tensor,
        y: fx.Tensor,
        rows: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        dense_bf16_gemm_gfx11(x, w, y, rows).launch(
            grid=(grid, N_GROUPS, SPLIT_K), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def flydsl_dense_bf16_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """Use WMMA on the tuned projection shapes, including padded weights."""
    if (
        x.ndim != 2
        or w.ndim != 2
        or x.size(1) != w.size(1)
        or not x.is_cuda
        or x.device != w.device
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not x.is_contiguous()
        or w.stride(1) != 1
    ):
        return None
    m, k = x.shape
    n, stride = w.size(0), w.stride(0)
    if (n, k) not in _TILES or stride not in (k, k + 64):
        return None
    if m < (4096 if n in (4096, 4608, 12288) else 2048):
        return None
    _, group, _, splits = _TILES[n, k]
    # Span the gfx11 row padding without reading past the last row.
    span = (n - 1) * stride + k
    # Include both FP32 partials in the split-K address range.
    if max(m * k * 2, span * 2, m * n * (8 if splits == 2 else 2)) > _MAX_BUF_BYTES:
        return None
    if x.storage_offset() % 8 or w.storage_offset() % 8:
        return None

    out = x.new_empty((m, n))
    dest = out if splits == 1 else x.new_empty((2, m, n), dtype=torch.float32)
    fn = _build_dense_bf16_gemm(n, k, stride, m % 128 != 0)
    fn(
        x.view(-1).view(torch.int32),
        w.as_strided((span,), (1,)).view(torch.int32),
        dest.view(-1),
        m,
        ((m + 127) // 128) * group,
        torch.cuda.current_stream(x.device),
    )
    if splits == 2:
        torch.add(dest[0], dest[1], out=out)
    return out
