# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL RDNA W4A16 routed-expert prefill WMMA GEMM and top-10 reducer.

For gfx1151, use the same BF16 activation rounding and FP32 reduction
order as the Triton and PyTorch paths.

Key design elements:
  1. Zero-multiply `v_perm_b32` MXFP4->BF16 register decoder for `2 <= sb <= 252`,
     plus a single hoisted per-K-step edge branch (`sb < 2 | sb > 252`) to an exact
     FP32-scaled path handling E8M0 subnormals (`sb=0, 1`), overflows (`sb=253, 254`),
     and NaN (`sb=255`). Verified exact on all 4,096 `(nibble, sb)` pairs.
  2. Direct-to-VGPR MALL-cached (`aux=0`) `v4i32` weight loads (each expert weight is
     1.67 MiB, fitting 19x inside Strix Halo's 32 MiB MALL) paired with streaming
     output stores (`aux=_NT_STORE_AUX`) so large outputs (`act` 671 MB, `down` 252 MB)
     do not evict cached expert weights or shared activations from MALL.
  3. 4-tier M-tail dispatch (`active_mt in {1, 2, 3, 4}` for `BM=64`):
     cold experts (1..16 tokens) execute a 16-row inner loop while hot experts
     (17..64 tokens) reuse each expert weight load up to 4x in a single block.
  4. 6-instruction hardware clamped ReLU^2 epilogue (`v_exp_f32` + `v_rcp_f32`,
     `x < 0.0625` linear guard), verified bit-exact vs Triton `tldevice.tanh` across
     all 65,536 BF16 encodings.
  5. Vectorized `v4i32` top-10 FP32->BF16 reducer (`flydsl_sum_top10`) matching
     PyTorch `torch.sum`'s exact 4-partial accumulation order.

"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

# E2M1 magnitude byte lookup tables for zero-multiply v_perm_b32 MXFP4->BF16 decode.
_SIGN_BYTES = 0x80808080 - (1 << 32)
_LO_ODD0 = 0xC0800000 - (1 << 32)
_LO_ODD1 = 0xC0804000 - (1 << 32)
_LO_EVEN0 = 0x40008000
_LO_EVEN1 = 0x4000C080
_HI_BASE_TAB0 = 0x3F3F3F00
_HI_BASE_TAB1 = 0x40404040

_NEG_2_LOG2E = -2.0 * math.log2(math.e)
_NT_STORE_AUX = 6  # gfx11 slc | dlc
_MAX_BUF_BYTES = (1 << 31) - 1  # AMD 32-bit signed raw buffer byte-offset limit


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _wave32_any(cond):
    """Wave-uniform boolean: True iff any active lane in the wave32 has cond=True."""
    i32 = ir.IntegerType.get_signless(32)
    mask = llvm.call_intrinsic(
        i32, "llvm.amdgcn.ballot.i32", [fx.Boolean(cond).ir_value()], [], []
    )
    return fx.Int32(mask) != fx.Int32(0)


def _exp2_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(f32, "llvm.exp2.f32", [fx.Float32(x).ir_value()], [], [])
    )


def _rcp_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32, "llvm.amdgcn.rcp.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _load_i32(ptr, off):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, fx.Int32)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(32), fx.Int32), view, frag)
    return frag.load()[0]


def _store_i32(ptr, off, val):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, fx.Int32)
    frag.store(fx.Vector.from_elements([fx.Int32(val)], fx.Int32))
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(32), fx.Int32), frag, view)


def _store_raw_bf16(ptr, off_elems, val_bf16, aux=_NT_STORE_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_elems) * fx.Int32(2)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i16",
        [
            val_bf16.bitcast(fx.Int16).ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _store_raw_f32(ptr, off_elems, val_f32, aux=_NT_STORE_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    vo = (fx.Int32(off_elems) * fx.Int32(4)).ir_value()
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [
            val_f32.bitcast(fx.Int32).ir_value(),
            rsrc,
            vo,
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _pack_bf16_pair(bf0, bf1):
    lo = bf0.bitcast(fx.Int16).to(fx.Int32) & 0xFFFF
    hi = bf1.bitcast(fx.Int16).to(fx.Int32) << 16
    return lo | hi


def _activate_hw(val, clamp, inv_clamp, neg_2log2e_inv_clamp):
    """Bit-exact clamped squared-ReLU matching Triton `_activate` (tldevice.tanh).

    Uses `(gate > 0).select(gate, 0)` so NaN maps to `0.0` (matching Triton's
    `tl.maximum(..., 0.0)` `maxnum` semantics on all 65,536 BF16 encodings).
    """
    gate = val.to(fx.BFloat16).to(fx.Float32)
    gpos = (gate > fx.Float32(0.0)).select(gate, fx.Float32(0.0))
    e = _exp2_f32(gpos * neg_2log2e_inv_clamp)
    th = (fx.Float32(1.0) - e) * _rcp_f32(fx.Float32(1.0) + e)
    x = gpos * inv_clamp
    th_safe = (x < fx.Float32(0.0625)).select(x, th)
    clamped = (clamp * th_safe).to(fx.BFloat16).to(fx.Float32)
    return (clamped * clamped).to(fx.BFloat16)


def _wmma_bf16_gfx11(a, b, c):
    """gfx11 wave32 16x16x16 BF16->FP32 WMMA (16 BF16 = 8 i32 per lane)."""
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _decode_mxfp4_fast_perm(w0, w1, sb):
    """Decode 16 MXFP4 nibbles (w0, w1) with E8M0 scale byte `2 <= sb <= 252`.

    Uses pure `v_perm_b32` byte table lookups (zero FP32 multiplies or converts).
    Produces 8 `i32` values, each packing 2 BF16 weights `[even, odd]`.
    """
    h = sb >> 1
    is_odd = (sb & 1) != 0
    hb0 = _perm(0, h, 0x0000000C)
    hi_tab0 = is_odd.select(hb0, _perm(h - 1, h, 0x0000040C))
    hp1 = h + 1
    hi_tab1 = is_odd.select(_perm(0, hp1, 0x00000000), _perm(hp1, h, 0x04040000))
    lo_tab0 = is_odd.select(fx.Int32(_LO_ODD0), fx.Int32(_LO_EVEN0))
    lo_tab1 = is_odd.select(fx.Int32(_LO_ODD1), fx.Int32(_LO_EVEN1))
    out = []
    for w in (w0, w1):
        odd = w >> 4
        for p in (_perm(odd, w, 0x05010400), _perm(odd, w, 0x07030602)):
            m = p & 0x07070707
            s = (p << 4) & _SIGN_BYTES
            hi = _perm(hi_tab1, hi_tab0, m) | s
            lo = _perm(lo_tab1, lo_tab0, m)
            out.append(_perm(hi, lo, 0x05010400))
            out.append(_perm(hi, lo, 0x07030602))
    return out


def _decode_mxfp4_slow_list(w0, w1, sb):
    """Exact fallback decoder for edge E8M0 scales (`sb < 2` or `sb > 252`)."""
    scale = (sb == 0).select(fx.Int32(0x00400000), sb << 23).bitcast(fx.Float32)
    out = []
    for w in (w0, w1):
        odd = w >> 4
        for p in (_perm(odd, w, 0x05010400), _perm(odd, w, 0x07030602)):
            m = p & 0x07070707
            s = (p << 4) & _SIGN_BYTES
            hi = _perm(_HI_BASE_TAB1, _HI_BASE_TAB0, m) | s
            lo = _perm(_LO_ODD1, _LO_ODD0, m)
            f0 = _perm(hi, lo, 0x04000C0C).bitcast(fx.Float32) * scale
            f1 = _perm(hi, lo, 0x05010C0C).bitcast(fx.Float32) * scale
            f2 = _perm(hi, lo, 0x06020C0C).bitcast(fx.Float32) * scale
            f3 = _perm(hi, lo, 0x07030C0C).bitcast(fx.Float32) * scale
            out.append(_pack_bf16_pair(f0.to(fx.BFloat16), f1.to(fx.BFloat16)))
            out.append(_pack_bf16_pair(f2.to(fx.BFloat16), f3.to(fx.BFloat16)))
    return out


def _make_b_pair_gfx11(raw8, half):
    """Assemble duplicated-half gfx11 WMMA B operands for k0..15 and k16..31.

    On gfx1201, WMMA takes 8 BF16/lane without half duplication, so this exchange
    disappears completely.
    """
    b0_elems = []
    b1_elems = []
    for t in range_constexpr(8):
        d = raw8[t]
        od = d.shuffle_xor(16, 32)
        b0_elems.append((half == 0).select(d, od))
        b1_elems.append((half == 0).select(od, d))
    return (
        fx.Vector.from_elements(b0_elems, fx.Int32),
        fx.Vector.from_elements(b1_elems, fx.Int32),
    )


def _select_config(N: int, K: int, DOWN: bool):
    """Select the optimal (BM, BK, WAVES_N, NT, STAGES, TIERS) for gfx1151."""
    BM = 64
    TIERS = 4
    if K < 256 or K % 128 or N % 128:
        return None
    if DOWN and K >= 512 and K % 256 == 0:
        return (BM, 256, 8, 1, 1, TIERS)
    nt = 2 if N % 256 == 0 else 1
    return (BM, 128, 8, nt, 2, TIERS)


@functools.cache
def _build_prefill_matmul(
    N: int,
    K: int,
    TOPK: int,
    DOWN: bool,
    BM: int,
    BK: int,
    WAVES_N: int,
    NT: int,
    STAGES: int,
    TIERS: int,
):
    assert BM == 64 and BK in (128, 256)
    assert K % BK == 0 and K >= 2 * BK
    MT = BM // 16  # 4
    BN = WAVES_N * NT * 16
    assert N % BN == 0
    N_TILES_GRID = N // BN
    STEPS = K // BK
    THREADS = WAVES_N * 32
    N_Q = BK // 64
    KB_PER_BK = BK // 32
    S_WORDS = BK // 128
    NW_V = NT * N_Q
    NS_V = NT * S_WORDS

    # Padding LDS rows by 16 B avoids bank conflicts on 8-dword WMMA reads.
    X_ROW_DW = 68 if BK == 128 else 132
    X_STAGE_DW = ((BM * X_ROW_DW + 3) // 4) * 4
    TOTAL_LDS_DW = STAGES * X_STAGE_DW

    X_CHUNKS_PER_ROW = BK // 8  # 16 B (8 BF16) per v4i32 load
    X_TOTAL_CHUNKS = BM * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS

    @flyc.kernel
    def grouped_mxfp4_prefill_gfx11(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        route_ids: fx.Tensor,
        weights: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_padded: fx.Tensor,
        num_routes: fx.Int32,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
    ):
        ap, wp, sp, op, rdp, wtp, sidp, eidp, npadp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                a,
                w,
                s,
                out,
                route_ids,
                weights,
                sorted_ids,
                expert_ids,
                num_padded,
            )
        ]

        block = fx.block_idx.y
        pid_n = fx.block_idx.x
        npad = fx.rocdl.s_buffer_load(npadp, 0)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        if block * BM < npad:
            tid = fx.thread_idx.x
            wk = tid // 32
            lane = tid % 32
            cc = lane % 16
            half = lane // 16

            expert = fx.rocdl.s_buffer_load(eidp, block)
            n_wave_base = (pid_n * WAVES_N + wk) * (NT * 16)
            s_base = block * BM

            # Precompute coalesced activation gather byte offsets and LDS destinations.
            # Padded rows (`rt >= num_routes`) safely clamp to row 0 and are discarded
            # in the epilogue; no zero-masking is needed in the K loop.
            x_row_byte_offs = []
            x_lds_dsts = []
            x_chunk_rows = []
            for it in range_constexpr(X_LD_ITERS):
                cid = it * THREADS + tid
                xr = cid // X_CHUNKS_PER_ROW
                xc = cid % X_CHUNKS_PER_ROW
                xr_c = (xr < BM).select(xr, fx.Int32(0))
                rt = fx.rocdl.s_buffer_load(sidp, s_base + xr_c)
                row_in = rt if const_expr(DOWN) else (rt // TOPK)
                row_safe = ((xr < BM) & (rt < num_routes)).select(row_in, fx.Int32(0))
                x_row_byte_offs.append(row_safe * (K * 2) + xc * 16)
                x_lds_dsts.append(xr_c * X_ROW_DW + xc * 4)
                x_chunk_rows.append(xr)

            # Weight and scale offsets: half 0 loads k0..31, half 1 loads k32..63.
            e_n_wave = expert * N + n_wave_base
            w_dir_bases = [
                (e_n_wave + nt * 16 + cc) * (K // 2) + half * 16
                for nt in range_constexpr(NT)
            ]
            s_ld_bases = [
                (e_n_wave + nt * 16 + cc) * (K // 128) for nt in range_constexpr(NT)
            ]
            x_lds_rows = [(mt * 16 + cc) * X_ROW_DW for mt in range_constexpr(MT)]

            accs = [
                [fx.make_rmem_tensor(8, fx.Float32) for _ in range(NT)]
                for _ in range(MT)
            ]
            for mt in range_constexpr(MT):
                for nt in range_constexpr(NT):
                    accs[mt][nt].fill(0)

            def issue_x(step_idx, active_mt):
                k_bytes = step_idx * (BK * 2)
                active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                n_it = (active_chunks + THREADS - 1) // THREADS
                return [
                    _raw_load_v4i32(ap, x_row_byte_offs[it] + k_bytes, 0, 0)
                    for it in range_constexpr(n_it)
                ]

            def store_x(x_regs, stage_off, active_mt):
                active_chunks = active_mt * 16 * X_CHUNKS_PER_ROW
                n_it = (active_chunks + THREADS - 1) // THREADS
                for it in range_constexpr(n_it):
                    if const_expr((it + 1) * THREADS <= active_chunks):
                        fx.ptr_store(
                            x_regs[it], smem_ptr + (stage_off + x_lds_dsts[it])
                        )
                    else:
                        if x_chunk_rows[it] < active_mt * 16:
                            fx.ptr_store(
                                x_regs[it], smem_ptr + (stage_off + x_lds_dsts[it])
                            )

            def issue_w(step_idx):
                k_bytes = step_idx * (BK // 2)
                out_w = []
                for nt in range_constexpr(NT):
                    for q in range_constexpr(N_Q):
                        out_w.append(
                            _raw_load_v4i32(wp, w_dir_bases[nt] + k_bytes, q * 32, 0)
                        )
                return out_w

            def issue_s(step_idx):
                out_s = []
                for nt in range_constexpr(NT):
                    for sw in range_constexpr(S_WORDS):
                        out_s.append(
                            _load_i32(sp, s_ld_bases[nt] + step_idx * S_WORDS + sw)
                        )
                return out_s

            def load_x_a(stage_off, mt, k16_idx):
                off = stage_off + x_lds_rows[mt] + k16_idx * 8
                return fx.Vector.from_elements(
                    [smem[off + i] for i in range_constexpr(8)], fx.Int32
                )

            def get_w_pair(w_regs, nt, kb):
                wv = w_regs[nt * N_Q + (kb // 2)]
                if const_expr(kb % 2 == 0):
                    w2_s = wv[2].shuffle_xor(16, 32)
                    w3_s = wv[3].shuffle_xor(16, 32)
                    return (
                        (half == 0).select(wv[0], w2_s),
                        (half == 0).select(wv[1], w3_s),
                    )
                w0_s = wv[0].shuffle_xor(16, 32)
                w1_s = wv[1].shuffle_xor(16, 32)
                return (
                    (half == 0).select(w0_s, wv[2]),
                    (half == 0).select(w1_s, wv[3]),
                )

            def get_sb(s_list, nt, kb):
                sw = s_list[nt * S_WORDS + (kb // 4)]
                return (sw >> ((kb % 4) * 8)) & 255

            def has_any_edge(s_list):
                any_e = fx.Boolean(False)
                for nt in range_constexpr(NT):
                    for kb in range_constexpr(KB_PER_BK):
                        sb = get_sb(s_list, nt, kb)
                        any_e = any_e | (sb < 2) | (sb > 252)
                return _wave32_any(any_e)

            def compute_bk(stage_off, w_regs, s_list, active_mt):
                if has_any_edge(s_list):
                    for kb in range_constexpr(KB_PER_BK):
                        for nt in range_constexpr(NT):
                            sb = get_sb(s_list, nt, kb)
                            w0, w1 = get_w_pair(w_regs, nt, kb)
                            b0, b1 = _make_b_pair_gfx11(
                                _decode_mxfp4_slow_list(w0, w1, sb), half
                            )
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2),
                                        b0,
                                        accs[mt][nt].load(),
                                    )
                                )
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2 + 1),
                                        b1,
                                        accs[mt][nt].load(),
                                    )
                                )
                else:
                    for kb in range_constexpr(KB_PER_BK):
                        for nt in range_constexpr(NT):
                            sb = get_sb(s_list, nt, kb)
                            w0, w1 = get_w_pair(w_regs, nt, kb)
                            b0, b1 = _make_b_pair_gfx11(
                                _decode_mxfp4_fast_perm(w0, w1, sb), half
                            )
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2),
                                        b0,
                                        accs[mt][nt].load(),
                                    )
                                )
                            for mt in range_constexpr(active_mt):
                                accs[mt][nt].store(
                                    _wmma_bf16_gfx11(
                                        load_x_a(stage_off, mt, kb * 2 + 1),
                                        b1,
                                        accs[mt][nt].load(),
                                    )
                                )

            def run_k_loop(active_mt):
                s_buf = fx.make_rmem_tensor(NS_V, fx.Int32)
                w_buf = [fx.make_rmem_tensor(4, fx.Int32) for _ in range(NW_V)]

                x0 = issue_x(fx.Int32(0), active_mt)
                w0 = issue_w(fx.Int32(0))
                s0 = issue_s(fx.Int32(0))
                store_x(x0, fx.Int32(0), active_mt)
                for vi in range_constexpr(NW_V):
                    w_buf[vi].store(w0[vi])
                for si in range_constexpr(NS_V):
                    s_buf[si] = s0[si]
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                for step in range(STEPS):
                    has_nxt = step + 1 < STEPS
                    nxt = (has_nxt).select(step + 1, fx.Int32(STEPS - 1))
                    cur_off = (
                        (step & 1) * X_STAGE_DW
                        if const_expr(STAGES == 2)
                        else fx.Int32(0)
                    )
                    nxt_off = (
                        ((step + 1) & 1) * X_STAGE_DW
                        if const_expr(STAGES == 2)
                        else fx.Int32(0)
                    )
                    x_nxt = issue_x(nxt, active_mt)
                    w_nxt = issue_w(nxt)
                    s_nxt = issue_s(nxt)
                    fx.rocdl.sched_barrier(0)
                    compute_bk(
                        cur_off,
                        [w_buf[vi].load() for vi in range_constexpr(NW_V)],
                        [s_buf[si] for si in range_constexpr(NS_V)],
                        active_mt,
                    )
                    if has_nxt:
                        if const_expr(STAGES == 1):
                            fx.barrier(
                                address_spaces=lds_spaces,
                                scope=gpu.BarrierScope.Workgroup,
                            )
                        store_x(x_nxt, nxt_off, active_mt)
                        for vi in range_constexpr(NW_V):
                            w_buf[vi].store(w_nxt[vi])
                        for si in range_constexpr(NS_V):
                            s_buf[si] = s_nxt[si]
                        fx.barrier(
                            address_spaces=lds_spaces,
                            scope=gpu.BarrierScope.Workgroup,
                        )

            # 4-tier M-tail dispatch: `sorted_ids` within each block is
            # packed with valid routes before sentinel `num_routes`.
            if const_expr(TIERS == 4):
                r16 = fx.rocdl.s_buffer_load(sidp, s_base + 16)
                r32 = fx.rocdl.s_buffer_load(sidp, s_base + 32)
                r48 = fx.rocdl.s_buffer_load(sidp, s_base + 48)
                if r16 >= num_routes:
                    run_k_loop(1)
                elif r32 >= num_routes:
                    run_k_loop(2)
                elif r48 >= num_routes:
                    run_k_loop(3)
                else:
                    run_k_loop(4)
            else:
                run_k_loop(MT)

            # Streaming epilogue (`aux=_NT_STORE_AUX`) avoids polluting 32 MiB MALL.
            for mt in range_constexpr(MT):
                for j in range_constexpr(8):
                    r_even = fx.rocdl.s_buffer_load(sidp, s_base + mt * 16 + 2 * j)
                    r_odd = fx.rocdl.s_buffer_load(sidp, s_base + mt * 16 + 2 * j + 1)
                    rt = (half == 0).select(r_even, r_odd)
                    if rt < num_routes:
                        if const_expr(DOWN):
                            re_c = (r_even < num_routes).select(r_even, fx.Int32(0))
                            ro_c = (r_odd < num_routes).select(r_odd, fx.Int32(0))
                            wt_e = fx.rocdl.s_buffer_load(wtp, re_c).bitcast(fx.Float32)
                            wt_o = fx.rocdl.s_buffer_load(wtp, ro_c).bitcast(fx.Float32)
                            wt = (half == 0).select(wt_e, wt_o)
                            rid_e = fx.rocdl.s_buffer_load(rdp, re_c)
                            rid_o = fx.rocdl.s_buffer_load(rdp, ro_c)
                            valid = (half == 0).select(rid_e, rid_o) >= 0
                            for nt in range_constexpr(NT):
                                n_col = n_wave_base + nt * 16 + cc
                                val = valid.select(
                                    accs[mt][nt][j] * wt, fx.Float32(0.0)
                                )
                                _store_raw_f32(op, rt * N + n_col, val)
                        else:
                            for nt in range_constexpr(NT):
                                n_col = n_wave_base + nt * 16 + cc
                                res = _activate_hw(
                                    accs[mt][nt][j],
                                    clamp,
                                    inv_clamp,
                                    neg_2log2e_inv_clamp,
                                )
                                _store_raw_bf16(op, rt * N + n_col, res)

    @flyc.jit
    def go(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        route_ids: fx.Tensor,
        weights: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_padded: fx.Tensor,
        num_routes: fx.Int32,
        clamp: fx.Float32,
        inv_clamp: fx.Float32,
        neg_2log2e_inv_clamp: fx.Float32,
        blocks: fx.Int32,
        stream: fx.Stream,
    ):
        grouped_mxfp4_prefill_gfx11(
            a,
            w,
            s,
            out,
            route_ids,
            weights,
            sorted_ids,
            expert_ids,
            num_padded,
            num_routes,
            clamp,
            inv_clamp,
            neg_2log2e_inv_clamp,
        ).launch(grid=(N_TILES_GRID, blocks), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


@functools.cache
def _build_sum_top10(H: int):
    """Vectorized v4i32 bit-exact top-10 FP32->BF16 reduction matching torch.sum."""
    assert H % 4 == 0 and H <= 4096
    COLS4 = H // 4

    @flyc.kernel
    def sum_top10_v4(down: fx.Tensor, out: fx.Tensor):
        dp, op = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (down, out)]
        t = fx.block_idx.x
        c4 = fx.thread_idx.x
        base_b = (t * 10 * H + c4 * 4) * 4
        row_b = H * 4

        # Match PyTorch `torch.sum(dim=1)` exact 4-partial FP32 accumulation order.
        acc = [fx.Float32(0.0) for _ in range(4)]
        for i in range_constexpr(4):
            v0 = _raw_load_v4i32(dp, base_b + i * row_b, 0, _NT_STORE_AUX)
            v4 = _raw_load_v4i32(dp, base_b + (i + 4) * row_b, 0, _NT_STORE_AUX)
            if const_expr(i < 2):
                v8 = _raw_load_v4i32(dp, base_b + (i + 8) * row_b, 0, _NT_STORE_AUX)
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
        dst = t * (H // 2) + c4 * 2
        _store_i32(op, dst, p0)
        _store_i32(op, dst + 1, p1)

    @flyc.jit
    def go(down: fx.Tensor, out: fx.Tensor, tokens: fx.Int32, stream: fx.Stream):
        sum_top10_v4(down, out).launch(grid=(tokens,), block=(COLS4,), stream=stream)

    return functools.partial(_run_compiled, go)


def flydsl_prefill_block_size(n1: int, k1: int, n2: int, k2: int) -> int | None:
    """Return `BM=64` if both W1 and W2 are eligible for FlyDSL prefill, else None."""
    if not GFX1151:
        return None
    if _select_config(n1, k1, False) is None or _select_config(n2, k2, True) is None:
        return None
    return 64


def flydsl_prefill_matmul(
    a: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    route_ids: torch.Tensor,
    weights: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
    clamp_scale: float,
    down: bool,
) -> bool:
    """Launch grouped MXFP4 prefill WMMA. Return False to fall back."""
    if not GFX1151:
        return False
    if (
        a.dtype != torch.bfloat16
        or w.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or out.dtype != (torch.float32 if down else torch.bfloat16)
        or route_ids.dtype != torch.int32
        or weights.dtype != torch.float32
        or sorted_ids.dtype != torch.int32
        or expert_ids.dtype != torch.int32
        or num_padded.dtype != torch.int32
    ):
        return False
    if not (
        a.is_contiguous()
        and w.is_contiguous()
        and scales.is_contiguous()
        and out.is_contiguous()
        and route_ids.is_contiguous()
        and weights.is_contiguous()
        and sorted_ids.is_contiguous()
        and expert_ids.is_contiguous()
    ):
        return False
    if (
        a.nbytes > _MAX_BUF_BYTES
        or w.nbytes > _MAX_BUF_BYTES
        or scales.nbytes > _MAX_BUF_BYTES
        or out.nbytes > _MAX_BUF_BYTES
        or a.storage_offset() % 2
        or w.storage_offset() % 4
        or scales.storage_offset() % 4
    ):
        return False
    if not 0.0 < clamp_scale < math.inf:
        return False

    k = a.shape[1]
    n = w.shape[1]
    topk = route_ids.shape[1]
    routes = route_ids.numel()
    blocks = expert_ids.numel()
    if blocks == 0 or blocks > 65535 or routes == 0:
        return False
    if sorted_ids.numel() != blocks * 64:
        return False

    cfg = _select_config(n, k, down)
    if cfg is None:
        return False
    bm, bk, waves_n, nt, stages, tiers = cfg
    fn = _build_prefill_matmul(n, k, topk, down, bm, bk, waves_n, nt, stages, tiers)

    inv_clamp = 1.0 / float(clamp_scale)
    fn(
        a.view(-1).view(torch.int32),
        w.view(-1).view(torch.int32),
        scales.view(-1).view(torch.int32),
        out.view(-1),
        route_ids.view(-1),
        weights.view(-1).view(torch.int32),
        sorted_ids.view(-1),
        expert_ids.view(-1),
        num_padded.view(-1),
        routes,
        float(clamp_scale),
        inv_clamp,
        _NEG_2_LOG2E * inv_clamp,
        blocks,
        torch.cuda.current_stream(),
    )
    return True


def flydsl_sum_top10(
    down: torch.Tensor,
    tokens: int,
    hidden: int,
    output: torch.Tensor,
) -> bool:
    """Reduce the ten FP32 rows to BF16. Return False if unsupported."""
    if not GFX1151:
        return False
    if (
        down.dtype != torch.float32
        or output.dtype != torch.bfloat16
        or not down.is_contiguous()
        or not output.is_contiguous()
        or down.nbytes > _MAX_BUF_BYTES
        or output.nbytes > _MAX_BUF_BYTES
        or hidden != 768
        or output.storage_offset() % 2
        or tokens <= 0
    ):
        return False
    fn = _build_sum_top10(hidden)
    fn(
        down.view(-1).view(torch.int32),
        output.view(-1).view(torch.int32),
        tokens,
        torch.cuda.current_stream(),
    )
    return True
