# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense BF16 prefill on gfx1201 with FP32 accumulation.

Stage the input in LDS and load each eight-element WMMA weight operand
directly into registers. Restrict dispatch to measured TP2 projections.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_GFX12_TH_RT = 0  # regular temporal (cached in L0/L1/L2/IC)
_GFX12_TH_NT = 1  # non-temporal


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


def _store_raw_i32(ptr, off_i32, val_i32, aux=_GFX12_TH_RT):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_i32) * fx.Int32(4)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            fx.Int32(val_i32).ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _wmma_bf16_gfx12(a, b, c):
    """Native v_wmma_f32_16x16x16_bf16 (v8bf16 operands = 4 Int32 VGPRs each)."""
    ty = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _f32_to_bf16_u16_rtne(val_f32):
    return val_f32.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) & fx.Int32(0xFFFF)


def _dpp_xor1_i32(val_i32):
    """Lane-pair swap (cc <-> cc^1) via DPP quad_perm [1,0,3,2] (0xB1)."""
    i32 = ir.IntegerType.get_signless(32)
    v = fx.Int32(val_i32).ir_value()
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.update.dpp.i32",
        [
            v,
            v,
            fx.Int32(0xB1).ir_value(),
            fx.Int32(0xF).ir_value(),
            fx.Int32(0xF).ir_value(),
            fx.Boolean(True).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(res)


# (out_features, in_features) -> (M waves, N waves, N group size)
_TILES = {
    (9216, 3072): (1, 8, 4),
    (3072, 2048): (2, 4, 8),
    (3072, 768): (2, 4, 6),
    (2048, 3072): (2, 4, 8),
    (768, 3072): (2, 4, 6),
    (6144, 3072): (1, 8, 4),
    (3072, 6144): (2, 4, 8),
    (2560, 3072): (2, 4, 5),
    (512, 3072): (1, 4, 4),
}


@functools.cache
def _build_dtvb_bf16_gemm_gfx12(
    M: int,
    N: int,
    K: int,
    WM: int = 1,
    WN: int = 4,
    MT: int = 4,
    NT: int = 2,
    BK: int = 64,
    A_CHUNK: int = 0,
    SWIZZLE_MODE: str = "N",
    GROUP_SIZE: int = 8,
    K_STAGGER_MODE: str = "none",
    OUT_AUX: int = _GFX12_TH_RT,
):
    """RDNA 4 DTVB1 double-buffered BF16 WMMA GEMM:
    - A staged in 2-buffer XOR-swizzled LDS (16 KiB for BM=64, 32 KiB for BM=128).
    - B loaded directly into v8bf16 WMMA VGPRs via buffer_load_b128 (zero B-LDS).
    - `A_CHUNK=0`: full 3-slot A rotation (optimal for MT=4, v=186).
    - `A_CHUNK>0`: stream A in smaller groups to bound register pressure.
    """
    assert BK == 64 and (N % 2) == 0 and (K % 128) == 0
    BM = WM * MT * 16
    BN = WN * NT * 16
    STEPS = K // 64
    assert STEPS >= 2 and (STEPS % 2) == 0
    M_TAIL = (M % BM) != 0
    N_TAIL = (N % BN) != 0
    GRID_M = (M + BM - 1) // BM
    GRID_N = (N + BN - 1) // BN
    TOTAL_TILES = GRID_M * GRID_N

    WAVES = WM * WN
    THREADS = WAVES * 32
    A_TOTAL = BM * 8
    A_EXACT = (A_TOTAL % THREADS) == 0
    A_LD = (A_TOTAL + THREADS - 1) // THREADS
    RPI = THREADS // 8
    USE_XOR = A_EXACT and ((RPI % 8) == 0)
    ROW_DW = 32 if USE_XOR else 36
    STAGE_DW = BM * ROW_DW
    TOT_LDS_DW = 2 * STAGE_DW
    assert TOT_LDS_DW * 4 <= 65536, f"LDS overflow: {TOT_LDS_DW * 4} B"

    @flyc.kernel
    def dtvb_bf16_gemm_gfx12(x: fx.Tensor, w: fx.Tensor, y: fx.Tensor):
        xp, wp, yp = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, y)]

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOT_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOT_LDS_DW,), (1,)))

        pid = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        cc = lane % fx.Int32(16)
        half = lane // fx.Int32(16)

        if const_expr(SWIZZLE_MODE == "N" and GROUP_SIZE > 1 and GRID_M > 1):
            grp_sz = fx.Int32(GROUP_SIZE * GRID_M)
            gid = pid // grp_sz
            first_n = gid * fx.Int32(GROUP_SIZE)
            rem_n = fx.Int32(GRID_N) - first_n
            gn = (rem_n < fx.Int32(GROUP_SIZE)).select(rem_n, fx.Int32(GROUP_SIZE))
            in_grp = pid - gid * grp_sz
            pid_n = first_n + (in_grp % gn)
            raw_m = in_grp // gn
            pid_m = ((gid & fx.Int32(1)) != fx.Int32(0)).select(
                fx.Int32(GRID_M - 1) - raw_m, raw_m
            )
        elif const_expr(SWIZZLE_MODE == "M" and GROUP_SIZE > 1 and GRID_N > 1):
            grp_sz = fx.Int32(GROUP_SIZE * GRID_N)
            gid = pid // grp_sz
            first_m = gid * fx.Int32(GROUP_SIZE)
            rem_m = fx.Int32(GRID_M) - first_m
            gm = (rem_m < fx.Int32(GROUP_SIZE)).select(rem_m, fx.Int32(GROUP_SIZE))
            in_grp = pid - gid * grp_sz
            pid_m = first_m + (in_grp % gm)
            raw_n = in_grp // gm
            pid_n = ((gid & fx.Int32(1)) != fx.Int32(0)).select(
                fx.Int32(GRID_N - 1) - raw_n, raw_n
            )
        else:
            pid_m = pid // fx.Int32(GRID_N)
            pid_n = pid % fx.Int32(GRID_N)

        m_blk = pid_m * fx.Int32(BM)
        n_blk = pid_n * fx.Int32(BN)
        wm_id = wave // fx.Int32(WN)
        wn_id = wave % fx.Int32(WN)
        m_wave = wm_id * fx.Int32(MT * 16)
        n_wave = wn_id * fx.Int32(NT * 16)
        ld_r0 = tid // fx.Int32(8)
        ld_c0 = tid % fx.Int32(8)

        def swiz(r, c):
            return (c ^ (r & fx.Int32(7))) if const_expr(USE_XOR) else c

        if const_expr(A_EXACT and not M_TAIL):
            a_g_base = (m_blk + ld_r0) * fx.Int32(K * 2) + ld_c0 * fx.Int32(16)
            a_st_base = ld_r0 * fx.Int32(ROW_DW) + swiz(ld_r0, ld_c0) * fx.Int32(4)
        else:
            a_g_offs, a_st_offs = [], []
            for it in range_constexpr(A_LD):
                cid = fx.Int32(it * THREADS) + tid
                ar = cid // fx.Int32(8)
                ac = cid % fx.Int32(8)
                ar_l = (ar < fx.Int32(BM)).select(ar, fx.Int32(BM - 1))
                ra = m_blk + ar_l
                ra_c = (ra < fx.Int32(M)).select(ra, fx.Int32(M - 1))
                a_g_offs.append(ra_c * fx.Int32(K * 2) + ac * fx.Int32(16))
                a_st_offs.append(ar_l * fx.Int32(ROW_DW) + swiz(ar_l, ac) * fx.Int32(4))

        if const_expr(not N_TAIL):
            b_g_base = (n_blk + n_wave + cc) * fx.Int32(K * 2) + half * fx.Int32(16)
        else:
            b_g_offs = []
            for nt in range_constexpr(NT):
                rb = n_blk + n_wave + fx.Int32(nt * 16) + cc
                rb_c = (rb < fx.Int32(N)).select(rb, fx.Int32(N - 1))
                b_g_offs.append(rb_c * fx.Int32(K * 2) + half * fx.Int32(16))

        if const_expr(USE_XOR):
            a_rd_k = [
                (m_wave + cc) * fx.Int32(ROW_DW)
                + swiz(cc, fx.Int32(k16 * 2) + half) * fx.Int32(4)
                for k16 in range_constexpr(4)
            ]
        else:
            a_rd_base = (m_wave + cc) * fx.Int32(ROW_DW) + half * fx.Int32(4)

        accs = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)] for _ in range(MT)
        ]
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                accs[mt][nt].fill(0)

        if const_expr(K_STAGGER_MODE == "n"):
            k_off0 = (pid_n * fx.Int32(3)) % fx.Int32(STEPS)
        elif const_expr(K_STAGGER_MODE == "m"):
            k_off0 = (pid_m * fx.Int32(3)) % fx.Int32(STEPS)
        else:
            k_off0 = fx.Int32(0)

        def k_bytes(st):
            if const_expr(K_STAGGER_MODE != "none"):
                si = st + k_off0
                s = (si >= fx.Int32(STEPS)).select(si - fx.Int32(STEPS), si)
            else:
                s = st
            return s * fx.Int32(128)

        def issue_a(kb):
            if const_expr(A_EXACT and not M_TAIL):
                return [
                    _raw_load_v4i32_soff(
                        xp, a_g_base, kb + fx.Int32(it * RPI * K * 2), 0
                    )
                    for it in range_constexpr(A_LD)
                ]
            return [
                _raw_load_v4i32_soff(xp, a_g_offs[it], kb, 0)
                for it in range_constexpr(A_LD)
            ]

        def store_a(ar, buf):
            boff = buf * STAGE_DW
            for it in range_constexpr(A_LD):
                if const_expr(A_EXACT and not M_TAIL):
                    fx.ptr_store(
                        ar[it],
                        smem_ptr + (a_st_base + fx.Int32(boff + it * RPI * ROW_DW)),
                    )
                else:
                    if const_expr(A_EXACT) or (
                        fx.Int32(it * THREADS) + tid < fx.Int32(A_TOTAL)
                    ):
                        fx.ptr_store(
                            ar[it], smem_ptr + (a_st_offs[it] + fx.Int32(boff))
                        )

        def load_a(mt, k16, buf):
            boff = buf * STAGE_DW
            if const_expr(USE_XOR):
                off = a_rd_k[k16] + fx.Int32(boff + mt * 16 * ROW_DW)
            else:
                off = a_rd_base + fx.Int32(boff + mt * 16 * ROW_DW + k16 * 8)
            return fx.Vector.from_elements(
                [smem[off + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
            )

        def issue_b(kb, k16):
            if const_expr(not N_TAIL):
                return [
                    _raw_load_v4i32_soff(
                        wp, b_g_base, kb + fx.Int32(nt * 16 * K * 2 + k16 * 32), 0
                    )
                    for nt in range_constexpr(NT)
                ]
            return [
                _raw_load_v4i32_soff(wp, b_g_offs[nt], kb + fx.Int32(k16 * 32), 0)
                for nt in range_constexpr(NT)
            ]

        def run_step(cur_kb, nxt_kb, has_next: bool, buf: int):
            b_cur = issue_b(cur_kb, 0)
            b_nxt = issue_b(cur_kb, 1)
            a_nxt = issue_a(nxt_kb) if const_expr(has_next) else None
            fx.rocdl.sched_barrier(0)
            if const_expr(A_CHUNK > 0):
                for k16 in range_constexpr(4):
                    for m0 in range_constexpr(0, MT, A_CHUNK):
                        m1 = min(m0 + A_CHUNK, MT)
                        ac = [load_a(mt, k16, buf) for mt in range_constexpr(m0, m1)]
                        if const_expr(m0 == 0 and k16 + 2 < 4):
                            b_n2 = issue_b(cur_kb, k16 + 2)
                        for idx_m, mt in enumerate(range(m0, m1)):
                            for nt in range_constexpr(NT):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx12(
                                        ac[idx_m], b_cur[nt], accs[mt][nt].load()
                                    )
                                )
                        fx.rocdl.sched_barrier(0)
                    if const_expr(k16 + 1 < 4):
                        b_cur = b_nxt
                        if const_expr(k16 + 2 < 4):
                            b_nxt = b_n2
            else:
                a_slots = [load_a(0, 0, buf), load_a(1, 0, buf), None]
                for k16 in range_constexpr(4):
                    for mt in range_constexpr(MT):
                        cur_s = (k16 * MT + mt) % 3
                        g_idx = k16 * MT + mt + 2
                        if const_expr(g_idx < 4 * MT):
                            a_slots[g_idx % 3] = load_a(g_idx % MT, g_idx // MT, buf)
                        for nt in range_constexpr(NT):
                            accs[mt][nt].store(
                                _wmma_bf16_gfx12(
                                    a_slots[cur_s], b_cur[nt], accs[mt][nt].load()
                                )
                            )
                    if const_expr(k16 + 1 < 4):
                        b_cur = b_nxt
                        if const_expr(k16 + 2 < 4):
                            b_nxt = issue_b(cur_kb, k16 + 2)
                if const_expr(has_next):
                    fx.rocdl.sched_barrier(0)
            return a_nxt

        # Prologue
        store_a(issue_a(k_bytes(fx.Int32(0))), 0)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # Double-buffered ping-pong K-loop (1 barrier per K-step, 2x unrolled)
        for pair in range(STEPS // 2 - 1):
            s0 = pair * fx.Int32(2)
            kb0 = k_bytes(s0)
            kb1 = k_bytes(s0 + fx.Int32(1))
            kb2 = k_bytes(s0 + fx.Int32(2))
            a1 = run_step(kb0, kb1, True, 0)
            store_a(a1, 1)
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            a2 = run_step(kb1, kb2, True, 1)
            store_a(a2, 0)
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        kp = k_bytes(fx.Int32(STEPS - 2))
        kl = k_bytes(fx.Int32(STEPS - 1))
        al = run_step(kp, kl, True, 0)
        store_a(al, 1)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        run_step(kl, fx.Int32(0), False, 1)

        # Packed BF16x2 epilogue via 1-cycle DPP quad_perm [1,0,3,2]
        is_even = (cc & fx.Int32(1)) == fx.Int32(0)
        n_half = fx.Int32(N // 2)
        for mt in range_constexpr(MT):
            rb = m_blk + m_wave + fx.Int32(mt * 16) + half * fx.Int32(8)
            for nt in range_constexpr(NT):
                col = n_blk + n_wave + fx.Int32(nt * 16) + cc
                cp = col >> fx.Int32(1)
                v = accs[mt][nt].load()
                pl = [
                    _f32_to_bf16_u16_rtne(v[j])
                    | (_dpp_xor1_i32(_f32_to_bf16_u16_rtne(v[j])) << fx.Int32(16))
                    for j in range_constexpr(8)
                ]
                cond_c = (
                    is_even & (col < fx.Int32(N)) if const_expr(N_TAIL) else is_even
                )
                if cond_c:
                    for j in range_constexpr(8):
                        ro = rb + fx.Int32(j)
                        if const_expr(not M_TAIL) or (ro < fx.Int32(M)):
                            _store_raw_i32(yp, ro * n_half + cp, pl[j], OUT_AUX)

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        dtvb_bf16_gemm_gfx12(x, w, y).launch(
            grid=(TOTAL_TILES, 1), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_skinny_wk_dtvb_gfx12(
    M: int,
    N: int,
    K: int,
    BM: int = 32,
    BN: int = 48,
    WAVES_K: int = 4,
    A_AUX: int = _GFX12_TH_NT,
    OUT_AUX: int = _GFX12_TH_RT,
):
    """Split K across four waves for the narrow gate projection."""
    BK = 64
    assert (BM % 16) == 0 and (BN % 16) == 0 and (N % 2) == 0 and N <= BN
    assert K % (BK * WAVES_K) == 0
    MT, NT = BM // 16, BN // 16
    K_PART = K // WAVES_K
    STEPS = K_PART // BK
    assert STEPS >= 2
    M_TAIL = (M % BM) != 0
    N_TAIL = N < BN
    GRID_M = (M + BM - 1) // BM
    THREADS = WAVES_K * 32
    ROW_DW = 32
    WAVE_DW = BM * ROW_DW
    MAIN_LDS_DW = WAVES_K * WAVE_DW
    RED_LDS_DW = WAVES_K * BM * BN
    TOT_LDS_DW = max(MAIN_LDS_DW, RED_LDS_DW)
    assert TOT_LDS_DW * 4 <= 65536
    A_LD = BM // 4

    @flyc.kernel
    def skinny_wk_dtvb_gfx12(x: fx.Tensor, w: fx.Tensor, y: fx.Tensor):
        xp, wp, yp = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, w, y)]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOT_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOT_LDS_DW,), (1,)))

        pid_m = fx.block_idx.x
        tid = fx.thread_idx.x
        wk = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        cc = lane % fx.Int32(16)
        half = lane // fx.Int32(16)

        m_blk = pid_m * fx.Int32(BM)
        k_base_b = wk * fx.Int32(K_PART * 2)
        wave_lds = wk * fx.Int32(WAVE_DW)
        r4, c8 = lane // fx.Int32(8), lane % fx.Int32(8)

        # Keep the scalar offset uniform by adding k_base_b to voff.
        if const_expr(not M_TAIL):
            a_g_base = (m_blk + r4) * fx.Int32(K * 2) + k_base_b + c8 * fx.Int32(16)
        else:
            a_g_offs = []
            for it in range_constexpr(A_LD):
                ra = m_blk + r4 + fx.Int32(it * 4)
                ra_c = (ra < fx.Int32(M)).select(ra, fx.Int32(M - 1))
                a_g_offs.append(ra_c * fx.Int32(K * 2) + k_base_b + c8 * fx.Int32(16))

        if const_expr(not N_TAIL):
            b_g_base = cc * fx.Int32(K * 2) + k_base_b + half * fx.Int32(16)
        else:
            b_g_offs = []
            for nt in range_constexpr(NT):
                rb = fx.Int32(nt * 16) + cc
                rb_c = (rb < fx.Int32(N)).select(rb, fx.Int32(N - 1))
                b_g_offs.append(rb_c * fx.Int32(K * 2) + k_base_b + half * fx.Int32(16))

        a_st_even = (
            wave_lds + r4 * fx.Int32(ROW_DW) + (c8 ^ (r4 & fx.Int32(7))) * fx.Int32(4)
        )
        a_st_odd = (
            wave_lds
            + (r4 + fx.Int32(4)) * fx.Int32(ROW_DW)
            + (c8 ^ ((r4 + fx.Int32(4)) & fx.Int32(7))) * fx.Int32(4)
        )
        a_rd_k = [
            wave_lds
            + cc * fx.Int32(ROW_DW)
            + ((fx.Int32(k16 * 2) + half) ^ (cc & fx.Int32(7))) * fx.Int32(4)
            for k16 in range_constexpr(4)
        ]

        accs = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)] for _ in range(MT)
        ]
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                accs[mt][nt].fill(0)

        def issue_a(skb):
            if const_expr(not M_TAIL):
                return [
                    _raw_load_v4i32_soff(
                        xp, a_g_base, skb + fx.Int32(it * 4 * K * 2), A_AUX
                    )
                    for it in range_constexpr(A_LD)
                ]
            return [
                _raw_load_v4i32_soff(xp, a_g_offs[it], skb, A_AUX)
                for it in range_constexpr(A_LD)
            ]

        def store_a(ar):
            for it in range_constexpr(A_LD):
                base = a_st_even if const_expr((it & 1) == 0) else a_st_odd
                fx.ptr_store(
                    ar[it], smem_ptr + (base + fx.Int32((it >> 1) * 8 * ROW_DW))
                )

        def load_a(mt, k16):
            off = a_rd_k[k16] + fx.Int32(mt * 16 * ROW_DW)
            return fx.Vector.from_elements(
                [smem[off + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
            )

        def issue_b(skb, k16):
            if const_expr(not N_TAIL):
                return [
                    _raw_load_v4i32_soff(
                        wp, b_g_base, skb + fx.Int32(nt * 16 * K * 2 + k16 * 32), 0
                    )
                    for nt in range_constexpr(NT)
                ]
            return [
                _raw_load_v4i32_soff(wp, b_g_offs[nt], skb + fx.Int32(k16 * 32), 0)
                for nt in range_constexpr(NT)
            ]

        def run_step(cur_skb, nxt_skb, has_next: bool):
            b_cur = issue_b(cur_skb, 0)
            b_nxt = issue_b(cur_skb, 1)
            a_nxt = issue_a(nxt_skb) if const_expr(has_next) else None
            fx.rocdl.sched_barrier(0)
            for k16 in range_constexpr(4):
                ak = [load_a(mt, k16) for mt in range_constexpr(MT)]
                if const_expr(k16 + 2 < 4):
                    b_n2 = issue_b(cur_skb, k16 + 2)
                for mt in range_constexpr(MT):
                    for nt in range_constexpr(NT):
                        accs[mt][nt].store(
                            _wmma_bf16_gfx12(ak[mt], b_cur[nt], accs[mt][nt].load())
                        )
                if const_expr(k16 + 1 < 4):
                    b_cur = b_nxt
                    if const_expr(k16 + 2 < 4):
                        b_nxt = b_n2
            if const_expr(has_next):
                fx.rocdl.sched_barrier(0)
            return a_nxt

        # Wave-private K-loop (ZERO workgroup barriers!)
        store_a(issue_a(fx.Int32(0)))
        fx.rocdl.sched_barrier(0)
        for step in range(STEPS - 1):
            cur_s = step * fx.Int32(128)
            nxt_s = (step + fx.Int32(1)) * fx.Int32(128)
            an = run_step(cur_s, nxt_s, True)
            store_a(an)
            fx.rocdl.sched_barrier(0)
        run_step(fx.Int32((STEPS - 1) * 128), fx.Int32(0), False)

        # Single-launch in-WG fixed-order FP32 reduction in LDS -> packed BF16x2 stores
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        for mt in range_constexpr(MT):
            for nt in range_constexpr(NT):
                v = accs[mt][nt].load()
                for j in range_constexpr(8):
                    r_loc = fx.Int32(mt * 16) + half * fx.Int32(8) + fx.Int32(j)
                    c_loc = fx.Int32(nt * 16) + cc
                    smem[wk * fx.Int32(BM * BN) + r_loc * fx.Int32(BN) + c_loc] = v[
                        j
                    ].bitcast(fx.Int32)
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        n_half = N // 2
        total_pairs = BM * n_half
        red_iters = (total_pairs + THREADS - 1) // THREADS
        for it in range_constexpr(red_iters):
            pidx = fx.Int32(it * THREADS) + tid
            if pidx < fx.Int32(total_pairs):
                r_loc = pidx // fx.Int32(n_half)
                c_pair = pidx % fx.Int32(n_half)
                base0 = r_loc * fx.Int32(BN) + c_pair * fx.Int32(2)
                s0 = smem[base0].bitcast(fx.Float32)
                s1 = smem[base0 + fx.Int32(1)].bitcast(fx.Float32)
                for w_i in range_constexpr(1, WAVES_K):
                    s0 = s0 + smem[fx.Int32(w_i * BM * BN) + base0].bitcast(fx.Float32)
                    s1 = s1 + smem[
                        fx.Int32(w_i * BM * BN) + base0 + fx.Int32(1)
                    ].bitcast(fx.Float32)
                packed = _f32_to_bf16_u16_rtne(s0) | (
                    _f32_to_bf16_u16_rtne(s1) << fx.Int32(16)
                )
                ro = m_blk + r_loc
                if const_expr(not M_TAIL) or (ro < fx.Int32(M)):
                    _store_raw_i32(yp, ro * fx.Int32(n_half) + c_pair, packed, OUT_AUX)

    @flyc.jit
    def go(x: fx.Tensor, w: fx.Tensor, y: fx.Tensor, stream: fx.Stream):
        skinny_wk_dtvb_gfx12(x, w, y).launch(
            grid=(GRID_M, 1), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, go)


def _supported_shape(m: int, n: int, k: int) -> bool:
    # Raw buffer instructions use signed 32-bit byte offsets.
    return (
        m >= 256
        and ((n, k) == (48, 3072) or (n, k) in _TILES)
        and max(m * k, n * k, m * n) * 2 < 1 << 31
    )


def flydsl_dense_bf16_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    if (
        x.ndim != 2
        or w.ndim != 2
        or x.shape[1] != w.shape[1]
        or not _supported_shape(x.shape[0], w.shape[0], x.shape[1])
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not w.is_contiguous()
        or not x.is_cuda
        or x.device != w.device
        or x.storage_offset() % 8
        or w.storage_offset() % 8
    ):
        return None
    m, k = x.shape
    n = w.shape[0]
    if (n, k) == (48, 3072):
        fn = _build_skinny_wk_dtvb_gfx12(m, n, k, A_AUX=0)
    else:
        m_waves, waves, group = _TILES[n, k]
        fn = _build_dtvb_bf16_gemm_gfx12(
            m,
            n,
            k,
            WM=m_waves,
            WN=waves,
            MT=waves,
            A_CHUNK=4 if waves == 8 else 0,
            GROUP_SIZE=group,
        )
    y = x.new_empty((m, n))
    fn(
        x.view(-1).view(torch.int32),
        w.view(-1).view(torch.int32),
        y.view(-1),
        torch.cuda.current_stream(x.device),
    )
    return y


def select_config(m: int, n: int, k: int):
    if _supported_shape(m, n, k):
        return flydsl_dense_bf16_gemm
    return None


def flydsl_dense_bf16_gemm_gfx1201(
    x: torch.Tensor, weight: torch.Tensor, *, cfg
) -> torch.Tensor:
    out = cfg(x, weight)
    if out is None:
        return torch.nn.functional.linear(x, weight)
    return out
