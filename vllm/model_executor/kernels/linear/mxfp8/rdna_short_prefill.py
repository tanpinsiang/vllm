# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic-M BF16 and fused MXFP8 WMMA for Strix prefill."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_NT_STORE_AUX = 6  # gfx11 slc | dlc
_MAX_BUF_BYTES = (1 << 31) - 1  # AMD 32-bit signed raw buffer byte-offset limit
_SIGN_BYTES = 0x80808080 - (1 << 32)
_SIGN_HI16 = 0x80008000 - (1 << 32)

_MIN_PREFILL_M = 1024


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


def _row_buffer(tensor, nbytes):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, num_records_bytes=nbytes))


def _raw_load_v4i32_soff(ptr, voff_bytes, soff_bytes, aux=0):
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
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _raw_load_u8_soff(ptr, voff_bytes, soff_bytes, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i8 = ir.IntegerType.get_signless(8)
    res = llvm.call_intrinsic(
        i8,
        "llvm.amdgcn.raw.ptr.buffer.load.i8",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(llvm.zext(ir.IntegerType.get_signless(32), res))


def _store_raw_i32(ptr, off_i32, val_i32, aux=_NT_STORE_AUX):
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
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _f32_to_bf16_u16_rtne(val_f32):
    return val_f32.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) & fx.Int32(0xFFFF)


def _pack_bf16_pair(bf0, bf1):
    lo = bf0.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) & fx.Int32(0xFFFF)
    hi = bf1.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) << fx.Int32(16)
    return lo | hi


def _decode_byte_slow(b, scale):
    bits = ((b & fx.Int32(127)) << fx.Int32(7)) | ((b & fx.Int32(128)) << fx.Int32(8))
    f = bits.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * fx.Float32(256.0)
    val = ((b & fx.Int32(127)) == fx.Int32(127)).select(
        fx.Int32(0x7FC00000).bitcast(fx.Float32), f
    )
    return (val * scale).to(fx.BFloat16)


# Plain/expanded BF16 tiles: (N, K) -> (WM, WN, GROUP_SIZE, K_STAGGER_MODE, SPLIT_K).
# Preserve the K reduction order of the existing BF16 tiles.
_TILES = {
    (18432, 3072): (2, 4, 6, "m", 1),
    (3072, 4096): (2, 4, 6, "m", 1),
    (4096, 3072): (2, 2, 8, None, 1),
    (3072, 12288): (2, 4, 4, "n", 2),
    (3072, 1536): (2, 2, 8, None, 1),
    (12288, 3072): (2, 4, 6, "m", 1),
    (4608, 3072): (2, 4, 6, "m", 1),
    (3072, 768): (2, 2, 8, None, 1),
}

# Tuned fused MXFP8 short-M tiles (BM=256, BN=128 -> B_LD_ITERS=2, half decode work).
# Used for 1024 <= M < 2048 (all 5 MXFP8 shapes) and 2048 <= M < 4096 (the 3 newly
# covered MXFP8 shapes not previously selected by incumbent rdna_bf16_prefill).
_MXFP8_SHORT_TILES = {
    (3072, 4096): (4, 2, 8, "n", 1),
    (4096, 3072): (4, 2, 8, "n", 1),
    (3072, 12288): (4, 2, 8, "n", 3),
    (12288, 3072): (4, 2, 8, None, 1),
    (4608, 3072): (4, 2, 6, "m", 1),
}

# Shapes already selected by incumbent rdna_bf16_prefill for 2048 <= M < 4096
# where byte-identical fused MXFP8 beats _expand_weights + BF16 WMMA.
# (3072, 4096) crosses over near M~3500 for 128x256, so for M >= 2048 it falls
# through to _expand_weights + wave-masked flydsl_dense_bf16_gemm (byte-exact).
_INCUMBENT_SELECTED_2K_MXFP8 = frozenset({(3072, 12288)})


@functools.cache
def _build_dense_bf16_gemm(N: int, K: int, STRIDE: int):
    WM, WN, GROUP_SIZE, K_STAGGER_MODE, SPLIT_K = _TILES[N, K]
    MT, NT = 4, 4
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
        xp = _row_buffer(x, rows * fx.Int32(K * 2))
        wp = fx.get_iter(fx.rocdl.make_buffer_tensor(w))
        yp = (
            _row_buffer(y, rows * fx.Int32(N * 2))
            if const_expr(SPLIT_K == 1)
            else fx.get_iter(fx.rocdl.make_buffer_tensor(y))
        )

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
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        cc = lane % fx.Int32(16)
        half = lane // fx.Int32(16)

        gid = fx.block_idx.y
        pid_n = gid * fx.Int32(GROUP_SIZE) + (pid % fx.Int32(GROUP_SIZE))
        raw_m = pid // fx.Int32(GROUP_SIZE)
        grid_m = (rows + fx.Int32(BM - 1)) // fx.Int32(BM)
        pid_m = ((gid & fx.Int32(1)) != fx.Int32(0)).select(
            (grid_m - fx.Int32(1)) - raw_m, raw_m
        )
        m_blk = pid_m * fx.Int32(BM)
        n_blk = pid_n * fx.Int32(BN)
        wm_id = wave // fx.Int32(WN)
        wn_id = wave % fx.Int32(WN)
        m_wave = wm_id * fx.Int32(MT * 16)
        n_wave = wn_id * fx.Int32(NT * 16)

        # Workgroup-uniform full-tile guard + wave-uniform tail activity guards.
        full_tile = (m_blk + fx.Int32(BM)) <= rows
        wave_active = (m_blk + m_wave) < rows
        hi_mt_active = (m_blk + m_wave + fx.Int32(32)) < rows

        ld_r0 = tid // fx.Int32(8)
        ld_c0 = tid % fx.Int32(8)
        a_g_base = (m_blk + ld_r0) * fx.Int32(K * 2) + ld_c0 * fx.Int32(16)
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
            return _raw_load_v4i32_soff(
                xp, a_g_base, kb + fx.Int32(it * ROWS_PER_ITER * K * 2)
            )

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

        def compute_bk_full(next_kb, has_next: bool):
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

        def compute_bk_tail(next_kb, has_next: bool):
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
            if hi_mt_active:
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
                                _wmma_bf16(
                                    a_slots[cur_s], b_cur[nt], accs[mt][nt].load()
                                )
                            )
                            if const_expr(mt == MT - 1 and k16 + 1 < 4 and nt > 0):
                                b_cur[nt - 1] = load_b(nt - 1, k16 + 1)
                            if const_expr(mt == 0 and k16 > 0 and nt == 0):
                                b_cur[NT - 1] = load_b(NT - 1, k16)
            else:
                if wave_active:
                    for k16 in range_constexpr(4):
                        a0_v = load_a(0, k16)
                        a1_v = load_a(1, k16)
                        for nt in range_constexpr(NT):
                            b_v = load_b(nt, k16)
                            accs[0][nt].store(_wmma_bf16(a0_v, b_v, accs[0][nt].load()))
                            accs[1][nt].store(_wmma_bf16(a1_v, b_v, accs[1][nt].load()))
            return a_out, b_out

        k0_b = k_step_bytes(fx.Int32(0))
        a0 = [issue_a(k0_b, it) for it in range_constexpr(A_LD_ITERS)]
        b0 = [issue_b(k0_b, it) for it in range_constexpr(B_LD_ITERS)]
        store_ab(a0, b0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if full_tile:
            for step in range(STEPS - 1):
                nxt_kb = k_step_bytes(step + fx.Int32(1))
                a_nxt, b_nxt = compute_bk_full(nxt_kb, True)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
                store_ab(a_nxt, b_nxt)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            compute_bk_full(fx.Int32(0), False)
        else:
            for step in range(STEPS - 1):
                nxt_kb = k_step_bytes(step + fx.Int32(1))
                a_nxt, b_nxt = compute_bk_tail(nxt_kb, True)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
                store_ab(a_nxt, b_nxt)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            compute_bk_tail(fx.Int32(0), False)

        if wave_active:
            if const_expr(SPLIT_K == 1):
                is_even_cc = (cc & fx.Int32(1)) == fx.Int32(0)
                n_half_stride = fx.Int32(N // 2)
                for mt in range_constexpr(MT):
                    row_base = m_blk + m_wave + fx.Int32(mt * 16) + half
                    for nt in range_constexpr(NT):
                        col_pair = (
                            n_blk + n_wave + fx.Int32(nt * 16) + cc
                        ) >> fx.Int32(1)
                        v = accs[mt][nt].load()
                        packed_list = []
                        for j in range_constexpr(8):
                            b0_u = _f32_to_bf16_u16_rtne(v[j])
                            b1_u = b0_u.shuffle_xor(1, 32)
                            packed_list.append(b0_u | (b1_u << fx.Int32(16)))
                        if is_even_cc:
                            for j in range_constexpr(8):
                                row_out = row_base + fx.Int32(2 * j)
                                _store_raw_i32(
                                    yp,
                                    row_out * n_half_stride + col_pair,
                                    packed_list[j],
                                )
            else:
                slice_off = sk_id * (rows * fx.Int32(N))
                for mt in range_constexpr(MT):
                    row_base = m_blk + m_wave + fx.Int32(mt * 16) + half
                    for nt in range_constexpr(NT):
                        col = n_blk + n_wave + fx.Int32(nt * 16) + cc
                        v = accs[mt][nt].load()
                        for j in range_constexpr(8):
                            row_out = row_base + fx.Int32(2 * j)
                            if row_out < rows:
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


@functools.cache
def _build_fused_mxfp8_gemm(
    N: int,
    K: int,
    WM: int,
    WN: int,
    GROUP_SIZE: int,
    K_STAGGER_MODE: str | None,
    SPLIT_K: int,
):
    MT, NT = 4, 4
    BK = 64
    BM = WM * MT * 16
    BN = WN * NT * 16
    assert N % BN == 0 and K % (BK * SPLIT_K) == 0
    K_PER_SPLIT = K // SPLIT_K
    STEPS = K_PER_SPLIT // BK
    assert N % (BN * GROUP_SIZE) == 0
    N_GROUPS = N // (BN * GROUP_SIZE)
    WAVES = WM * WN
    THREADS = WAVES * 32
    A_LD_ITERS = (BM * 8) // THREADS
    B_LD_ITERS = (BN * 4) // THREADS
    A_RPI = THREADS // 8
    B_RPI = THREADS // 4
    S_STRIDE = K // 32

    ROW_DW = 36
    A_STAGE_DW = BM * ROW_DW
    B_STAGE_DW = BN * ROW_DW
    TOTAL_LDS_DW = A_STAGE_DW + B_STAGE_DW
    assert TOTAL_LDS_DW * 4 <= 65536

    @flyc.kernel
    def fused_mxfp8_gemm_gfx11(
        x: fx.Tensor,
        wq: fx.Tensor,
        sc: fx.Tensor,
        y: fx.Tensor,
        rows: fx.Int32,
    ):
        xp = _row_buffer(x, rows * fx.Int32(K * 2))
        wp = fx.get_iter(fx.rocdl.make_buffer_tensor(wq))
        sp = fx.get_iter(fx.rocdl.make_buffer_tensor(sc))
        yp = (
            _row_buffer(y, rows * fx.Int32(N * 2))
            if const_expr(SPLIT_K == 1)
            else fx.get_iter(fx.rocdl.make_buffer_tensor(y))
        )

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
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        cc = lane % fx.Int32(16)
        half = lane // fx.Int32(16)

        gid = fx.block_idx.y
        pid_n = gid * fx.Int32(GROUP_SIZE) + (pid % fx.Int32(GROUP_SIZE))
        raw_m = pid // fx.Int32(GROUP_SIZE)
        grid_m = (rows + fx.Int32(BM - 1)) // fx.Int32(BM)
        pid_m = ((gid & fx.Int32(1)) != fx.Int32(0)).select(
            (grid_m - fx.Int32(1)) - raw_m, raw_m
        )
        m_blk = pid_m * fx.Int32(BM)
        n_blk = pid_n * fx.Int32(BN)
        wm_id = wave // fx.Int32(WN)
        wn_id = wave % fx.Int32(WN)
        m_wave = wm_id * fx.Int32(MT * 16)
        n_wave = wn_id * fx.Int32(NT * 16)

        full_tile = (m_blk + fx.Int32(BM)) <= rows
        wave_active = (m_blk + m_wave) < rows
        hi_mt_active = (m_blk + m_wave + fx.Int32(32)) < rows

        ld_ra = tid // fx.Int32(8)
        ld_ca = tid % fx.Int32(8)
        a_g_base = (m_blk + ld_ra) * fx.Int32(K * 2) + ld_ca * fx.Int32(16)
        a_lds_st = ld_ra * fx.Int32(ROW_DW) + ld_ca * fx.Int32(4)

        ld_rb = tid // fx.Int32(4)
        ld_cb = tid % fx.Int32(4)
        b_g_base = (n_blk + ld_rb) * fx.Int32(K) + ld_cb * fx.Int32(16)
        s_g_base = (n_blk + ld_rb) * fx.Int32(S_STRIDE) + (ld_cb >> fx.Int32(1))
        b_lds_st = fx.Int32(A_STAGE_DW) + ld_rb * fx.Int32(ROW_DW) + ld_cb * fx.Int32(8)

        a_rd_base = (m_wave + cc) * fx.Int32(ROW_DW)
        b_rd_base = fx.Int32(A_STAGE_DW) + (n_wave + cc) * fx.Int32(ROW_DW)

        accs = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)] for _ in range(MT)
        ]
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                accs[mt][nt].fill(0)

        k_split_elems = (
            (sk_id * fx.Int32(K_PER_SPLIT)) if const_expr(SPLIT_K > 1) else fx.Int32(0)
        )
        if const_expr(K_STAGGER_MODE == "n"):
            k_off0 = (pid_n * fx.Int32(3)) % fx.Int32(STEPS)
        elif const_expr(K_STAGGER_MODE == "m"):
            k_off0 = (pid_m * fx.Int32(3)) % fx.Int32(STEPS)
        else:
            k_off0 = fx.Int32(0)

        def k_step_elems(step_idx):
            s = (
                ((step_idx + k_off0) % fx.Int32(STEPS))
                if const_expr(K_STAGGER_MODE is not None)
                else step_idx
            )
            return k_split_elems + s * fx.Int32(64)

        def issue_a(k_el, it):
            return _raw_load_v4i32_soff(
                xp, a_g_base, k_el * fx.Int32(2) + fx.Int32(it * A_RPI * K * 2)
            )

        def issue_b(k_el, it):
            return _raw_load_v4i32_soff(wp, b_g_base, k_el + fx.Int32(it * B_RPI * K))

        def issue_s(k_el, it):
            return _raw_load_u8_soff(
                sp, s_g_base, (k_el >> fx.Int32(5)) + fx.Int32(it * B_RPI * S_STRIDE)
            )

        def store_ab(ar, br, sr):
            for it in range_constexpr(A_LD_ITERS):
                fx.ptr_store(
                    ar[it],
                    smem_ptr + (a_lds_st + fx.Int32(it * A_RPI * ROW_DW)),
                )
            for it in range_constexpr(B_LD_ITERS):
                wq_v = br[it]
                sb = sr[it]
                w0, w1, w2, w3 = wq_v[0], wq_v[1], wq_v[2], wq_v[3]
                m0 = (w0 & fx.Int32(0x7F7F7F7F)) + fx.Int32(0x01010101)
                m1 = (w1 & fx.Int32(0x7F7F7F7F)) + fx.Int32(0x01010101)
                m2 = (w2 & fx.Int32(0x7F7F7F7F)) + fx.Int32(0x01010101)
                m3 = (w3 & fx.Int32(0x7F7F7F7F)) + fx.Int32(0x01010101)
                has_nan = (((m0 | m1) | (m2 | m3)) & fx.Int32(_SIGN_BYTES)) != fx.Int32(
                    0
                )

                raw8 = fx.make_rmem_tensor(8, fx.Int32)
                w4 = [w0, w1, w2, w3]
                if (sb < fx.Int32(10)) | (sb > fx.Int32(246)) | has_nan:
                    scale = (
                        (sb == fx.Int32(0))
                        .select(fx.Int32(0x00400000), sb << fx.Int32(23))
                        .bitcast(fx.Float32)
                    )
                    for wi in range_constexpr(4):
                        wd = w4[wi]
                        bf0 = _decode_byte_slow(wd & fx.Int32(255), scale)
                        bf1 = _decode_byte_slow(
                            (wd >> fx.Int32(8)) & fx.Int32(255), scale
                        )
                        bf2 = _decode_byte_slow(
                            (wd >> fx.Int32(16)) & fx.Int32(255), scale
                        )
                        bf3 = _decode_byte_slow(
                            (wd >> fx.Int32(24)) & fx.Int32(255), scale
                        )
                        raw8[wi * 2] = _pack_bf16_pair(bf0, bf1)
                        raw8[wi * 2 + 1] = _pack_bf16_pair(bf2, bf3)
                else:
                    scale256 = ((sb + fx.Int32(8)) << fx.Int32(23)).bitcast(fx.Float32)
                    for wi in range_constexpr(4):
                        wd = w4[wi]
                        f16_02 = ((wd & fx.Int32(0x007F007F)) << fx.Int32(7)) | (
                            (wd & fx.Int32(0x00800080)) << fx.Int32(8)
                        )
                        f16_13 = ((wd & fx.Int32(0x7F007F00)) >> fx.Int32(1)) | (
                            wd & fx.Int32(_SIGN_HI16)
                        )
                        v0 = (
                            f16_02.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32)
                            * scale256
                        )
                        v2 = (f16_02 >> fx.Int32(16)).to(fx.Int16).bitcast(
                            fx.Float16
                        ).to(fx.Float32) * scale256
                        v1 = (
                            f16_13.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32)
                            * scale256
                        )
                        v3 = (f16_13 >> fx.Int32(16)).to(fx.Int16).bitcast(
                            fx.Float16
                        ).to(fx.Float32) * scale256
                        raw8[wi * 2] = fx.rocdl.perm_b32(
                            v1.bitcast(fx.Int32), v0.bitcast(fx.Int32), 0x07060302
                        )
                        raw8[wi * 2 + 1] = fx.rocdl.perm_b32(
                            v3.bitcast(fx.Int32), v2.bitcast(fx.Int32), 0x07060302
                        )
                lo = fx.Vector.from_elements(
                    [raw8[0], raw8[1], raw8[2], raw8[3]], fx.Int32
                )
                hi = fx.Vector.from_elements(
                    [raw8[4], raw8[5], raw8[6], raw8[7]], fx.Int32
                )
                off = b_lds_st + fx.Int32(it * B_RPI * ROW_DW)
                fx.ptr_store(lo, smem_ptr + off)
                fx.ptr_store(hi, smem_ptr + (off + fx.Int32(4)))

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

        def compute_bk_full(next_kel, has_next: bool):
            a_out = (
                [issue_a(next_kel, it) for it in range_constexpr(A_LD_ITERS)]
                if const_expr(has_next)
                else None
            )
            b_out = (
                [issue_b(next_kel, it) for it in range_constexpr(B_LD_ITERS)]
                if const_expr(has_next)
                else None
            )
            s_out = (
                [issue_s(next_kel, it) for it in range_constexpr(B_LD_ITERS)]
                if const_expr(has_next)
                else None
            )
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
            return a_out, b_out, s_out

        def compute_bk_tail(next_kel, has_next: bool):
            a_out = (
                [issue_a(next_kel, it) for it in range_constexpr(A_LD_ITERS)]
                if const_expr(has_next)
                else None
            )
            b_out = (
                [issue_b(next_kel, it) for it in range_constexpr(B_LD_ITERS)]
                if const_expr(has_next)
                else None
            )
            s_out = (
                [issue_s(next_kel, it) for it in range_constexpr(B_LD_ITERS)]
                if const_expr(has_next)
                else None
            )
            if hi_mt_active:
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
                                _wmma_bf16(
                                    a_slots[cur_s], b_cur[nt], accs[mt][nt].load()
                                )
                            )
                            if const_expr(mt == MT - 1 and k16 + 1 < 4 and nt > 0):
                                b_cur[nt - 1] = load_b(nt - 1, k16 + 1)
                            if const_expr(mt == 0 and k16 > 0 and nt == 0):
                                b_cur[NT - 1] = load_b(NT - 1, k16)
            else:
                if wave_active:
                    for k16 in range_constexpr(4):
                        a0_v = load_a(0, k16)
                        a1_v = load_a(1, k16)
                        for nt in range_constexpr(NT):
                            b_v = load_b(nt, k16)
                            accs[0][nt].store(_wmma_bf16(a0_v, b_v, accs[0][nt].load()))
                            accs[1][nt].store(_wmma_bf16(a1_v, b_v, accs[1][nt].load()))
            return a_out, b_out, s_out

        k0 = k_step_elems(fx.Int32(0))
        a0 = [issue_a(k0, it) for it in range_constexpr(A_LD_ITERS)]
        b0 = [issue_b(k0, it) for it in range_constexpr(B_LD_ITERS)]
        s0 = [issue_s(k0, it) for it in range_constexpr(B_LD_ITERS)]
        store_ab(a0, b0, s0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        if full_tile:
            for step in range(STEPS - 1):
                nxt_k = k_step_elems(step + fx.Int32(1))
                a_nxt, b_nxt, s_nxt = compute_bk_full(nxt_k, True)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
                store_ab(a_nxt, b_nxt, s_nxt)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            compute_bk_full(fx.Int32(0), False)
        else:
            for step in range(STEPS - 1):
                nxt_k = k_step_elems(step + fx.Int32(1))
                a_nxt, b_nxt, s_nxt = compute_bk_tail(nxt_k, True)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
                store_ab(a_nxt, b_nxt, s_nxt)
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            compute_bk_tail(fx.Int32(0), False)

        if wave_active:
            if const_expr(SPLIT_K == 1):
                is_even_cc = (cc & fx.Int32(1)) == fx.Int32(0)
                n_half_stride = fx.Int32(N // 2)
                for mt in range_constexpr(MT):
                    row_base = m_blk + m_wave + fx.Int32(mt * 16) + half
                    for nt in range_constexpr(NT):
                        col_pair = (
                            n_blk + n_wave + fx.Int32(nt * 16) + cc
                        ) >> fx.Int32(1)
                        v = accs[mt][nt].load()
                        packed_list = []
                        for j in range_constexpr(8):
                            b0_u = _f32_to_bf16_u16_rtne(v[j])
                            b1_u = b0_u.shuffle_xor(1, 32)
                            packed_list.append(b0_u | (b1_u << fx.Int32(16)))
                        if is_even_cc:
                            for j in range_constexpr(8):
                                row_out = row_base + fx.Int32(2 * j)
                                _store_raw_i32(
                                    yp,
                                    row_out * n_half_stride + col_pair,
                                    packed_list[j],
                                )
            else:
                slice_off = sk_id * (rows * fx.Int32(N))
                for mt in range_constexpr(MT):
                    row_base = m_blk + m_wave + fx.Int32(mt * 16) + half
                    for nt in range_constexpr(NT):
                        col = n_blk + n_wave + fx.Int32(nt * 16) + cc
                        v = accs[mt][nt].load()
                        for j in range_constexpr(8):
                            row_out = row_base + fx.Int32(2 * j)
                            if row_out < rows:
                                _store_raw_i32(
                                    yp,
                                    slice_off + row_out * fx.Int32(N) + col,
                                    v[j].bitcast(fx.Int32),
                                )

    @flyc.jit
    def go(
        x: fx.Tensor,
        wq: fx.Tensor,
        sc: fx.Tensor,
        y: fx.Tensor,
        rows: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        fused_mxfp8_gemm_gfx11(x, wq, sc, y, rows).launch(
            grid=(grid, N_GROUPS, SPLIT_K), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_splitk_reduce(SPLIT_K: int):
    @flyc.kernel
    def splitk_reduce_gfx11(
        part: fx.Tensor, out: fx.Tensor, total_elems: fx.Int32, total_vec8: fx.Int32
    ):
        pp = fx.get_iter(fx.rocdl.make_buffer_tensor(part))
        op = fx.get_iter(fx.rocdl.make_buffer_tensor(out))
        tid = fx.block_idx.x * fx.Int32(256) + fx.thread_idx.x
        if tid < total_vec8:
            base_f32 = tid * fx.Int32(8)
            acc0 = _raw_load_v4i32_soff(
                pp, base_f32 * fx.Int32(4), fx.Int32(0), _NT_STORE_AUX
            )
            acc1 = _raw_load_v4i32_soff(
                pp, (base_f32 + fx.Int32(4)) * fx.Int32(4), fx.Int32(0), _NT_STORE_AUX
            )
            s0 = [acc0[i].bitcast(fx.Float32) for i in range_constexpr(4)]
            s1 = [acc1[i].bitcast(fx.Float32) for i in range_constexpr(4)]
            for sk in range_constexpr(1, SPLIT_K):
                off_sk = fx.Int32(sk) * total_elems * fx.Int32(4)
                v0 = _raw_load_v4i32_soff(
                    pp, base_f32 * fx.Int32(4), off_sk, _NT_STORE_AUX
                )
                v1 = _raw_load_v4i32_soff(
                    pp, (base_f32 + fx.Int32(4)) * fx.Int32(4), off_sk, _NT_STORE_AUX
                )
                for i in range_constexpr(4):
                    s0[i] = s0[i] + v0[i].bitcast(fx.Float32)
                    s1[i] = s1[i] + v1[i].bitcast(fx.Float32)
            p0 = _f32_to_bf16_u16_rtne(s0[0]) | (
                _f32_to_bf16_u16_rtne(s0[1]) << fx.Int32(16)
            )
            p1 = _f32_to_bf16_u16_rtne(s0[2]) | (
                _f32_to_bf16_u16_rtne(s0[3]) << fx.Int32(16)
            )
            p2 = _f32_to_bf16_u16_rtne(s1[0]) | (
                _f32_to_bf16_u16_rtne(s1[1]) << fx.Int32(16)
            )
            p3 = _f32_to_bf16_u16_rtne(s1[2]) | (
                _f32_to_bf16_u16_rtne(s1[3]) << fx.Int32(16)
            )
            v4 = fx.Vector.from_elements([p0, p1, p2, p3], fx.Int32)
            rsrc = fx.rocdl.get_buffer_rsrc(op)
            llvm.call_intrinsic(
                None,
                "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
                [
                    v4.ir_value(),
                    rsrc,
                    (tid * fx.Int32(16)).ir_value(),
                    fx.Int32(0).ir_value(),
                    fx.Int32(_NT_STORE_AUX).ir_value(),
                ],
                [],
                [],
            )

    @flyc.jit
    def go(
        part: fx.Tensor,
        out: fx.Tensor,
        total_elems: fx.Int32,
        total_vec8: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        splitk_reduce_gfx11(part, out, total_elems, total_vec8).launch(
            grid=(grid, 1), block=(256,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def _compile_cached(fn_partial, *sample_args) -> None:
    launcher = fn_partial.args[0]
    if not hasattr(launcher, "_cf"):
        launcher._cf = flyc.compile(launcher, *sample_args, compile_only=True)


def prewarm_rdna_prefill(
    n: int,
    k: int,
    stride: int | None = None,
    *,
    mxfp8: bool = False,
    device: torch.device | None = None,
) -> None:
    """Compile dynamic-M prefill kernels for (n, k) at startup."""
    if (n, k) not in _TILES:
        return
    if device is None:
        device = torch.device("cuda")
    if stride is None:
        stride = k
    stream = torch.cuda.current_stream(device)
    d_i32 = torch.empty((16,), device=device, dtype=torch.int32)
    d_u8 = torch.empty((16,), device=device, dtype=torch.uint8)
    d_bf16 = torch.empty((16,), device=device, dtype=torch.bfloat16)
    d_f32 = torch.empty((16,), device=device, dtype=torch.float32)

    if stride in (k, k + 64):
        _, _, _, _, splits = _TILES[n, k]
        fn_bf = _build_dense_bf16_gemm(n, k, stride)
        _compile_cached(
            fn_bf, d_i32, d_i32, d_f32 if splits > 1 else d_bf16, 1, 1, stream
        )
        if splits > 1:
            _compile_cached(
                _build_splitk_reduce(splits), d_i32, d_i32, 16, 2, 1, stream
            )

    if mxfp8 and (n, k) in _MXFP8_SHORT_TILES:
        wm, wn, group, stagger, splits = _MXFP8_SHORT_TILES[n, k]
        fn_s = _build_fused_mxfp8_gemm(n, k, wm, wn, group, stagger, splits)
        _compile_cached(
            fn_s, d_i32, d_i32, d_u8, d_f32 if splits > 1 else d_bf16, 1, 1, stream
        )
        if splits > 1:
            _compile_cached(
                _build_splitk_reduce(splits), d_i32, d_i32, 16, 2, 1, stream
            )
        if (n, k) in _INCUMBENT_SELECTED_2K_MXFP8:
            wm2, wn2, group2, stagger2, splits2 = _TILES[n, k]
            fn_2k = _build_fused_mxfp8_gemm(n, k, wm2, wn2, group2, stagger2, splits2)
            _compile_cached(
                fn_2k,
                d_i32,
                d_i32,
                d_u8,
                d_f32 if splits2 > 1 else d_bf16,
                1,
                1,
                stream,
            )
            if splits2 > 1:
                _compile_cached(
                    _build_splitk_reduce(splits2), d_i32, d_i32, 16, 2, 1, stream
                )


@functools.cache
def prewarm_all_rdna_prefill(device: torch.device) -> None:
    for n, k in _TILES:
        prewarm_rdna_prefill(n, k, k, mxfp8=(n, k) in _MXFP8_SHORT_TILES, device=device)
        if n == 18432:
            prewarm_rdna_prefill(n, k, k + 64, device=device)


def flydsl_dense_bf16_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """Use dynamic-M WMMA on the tuned projection shapes, including padded weights."""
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
    if m < _MIN_PREFILL_M or (n, k) not in _TILES or stride not in (k, k + 64):
        return None
    wm, _, group, _, splits = _TILES[n, k]
    bm = wm * 64
    span = (n - 1) * stride + k
    if (
        max(m * k * 2, span * 2, m * n * (4 * splits if splits > 1 else 2))
        > _MAX_BUF_BYTES
    ):
        return None
    if x.storage_offset() % 8 or w.storage_offset() % 8:
        return None

    out = x.new_empty((m, n))
    dest = out if splits == 1 else x.new_empty((splits, m, n), dtype=torch.float32)
    stream = torch.cuda.current_stream(x.device)
    fn = _build_dense_bf16_gemm(n, k, stride)
    fn(
        x.view(-1).view(torch.int32),
        w.as_strided((span,), (1,)).view(torch.int32),
        dest.view(-1),
        m,
        ((m + bm - 1) // bm) * group,
        stream,
    )
    if splits > 1:
        tot = m * n
        tv8 = tot // 8
        red = _build_splitk_reduce(splits)
        red(
            dest.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            tot,
            tv8,
            (tv8 + 255) // 256,
            stream,
        )
    return out


def flydsl_mxfp8_prefill_gemm(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor | None:
    """Bit-exact fused MXFP8-dequant + BF16 WMMA prefill for 1024 <= M < 4096."""
    if (
        x.ndim != 2
        or weight.ndim != 2
        or scales.ndim != 2
        or x.size(1) != weight.size(1)
        or not x.is_cuda
        or x.device != weight.device
        or x.device != scales.device
        or x.dtype != torch.bfloat16
        or weight.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or scales.dtype != torch.uint8
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not scales.is_contiguous()
    ):
        return None
    m, k = x.shape
    n = weight.size(0)
    if not (_MIN_PREFILL_M <= m < 4096):
        return None
    if (n, k) not in _MXFP8_SHORT_TILES or scales.shape != (n, k // 32):
        return None

    # Preserve 100% byte identity against incumbent rdna_bf16_prefill where selected.
    if m >= 2048 and (n, k) == (3072, 4096):
        return None
    if m >= 2048 and (n, k) in _INCUMBENT_SELECTED_2K_MXFP8:
        wm, wn, group, stagger, splits = _TILES[n, k]
    else:
        wm, wn, group, stagger, splits = _MXFP8_SHORT_TILES[n, k]

    bm = wm * 64
    if (
        max(m * k * 2, n * k, m * n * (4 * splits if splits > 1 else 2))
        > _MAX_BUF_BYTES
    ):
        return None
    if x.storage_offset() % 8 or weight.storage_offset() % 16:
        return None

    out = x.new_empty((m, n))
    dest = out if splits == 1 else x.new_empty((splits, m, n), dtype=torch.float32)
    stream = torch.cuda.current_stream(x.device)
    fn = _build_fused_mxfp8_gemm(n, k, wm, wn, group, stagger, splits)
    fn(
        x.view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1),
        dest.view(-1),
        m,
        ((m + bm - 1) // bm) * group,
        stream,
    )
    if splits > 1:
        tot = m * n
        tv8 = tot // 8
        red = _build_splitk_reduce(splits)
        red(
            dest.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            tot,
            tv8,
            (tv8 + 255) // 256,
            stream,
        )
    return out
