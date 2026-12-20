# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA4 TP2 Nano routed experts. The 64-row alignment covers both GEMMs."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.runtime.device import get_rocm_arch

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from . import rdna_decode

# E2M1 magnitude byte lookup tables for zero-multiply v_perm_b32 MXFP4->BF16 decode.
_SIGN_BYTES = 0x80808080 - (1 << 32)
_LO_ODD0 = 0xC0800000 - (1 << 32)
_LO_ODD1 = 0xC0804000 - (1 << 32)
_LO_EVEN0 = 0x40008000
_LO_EVEN1 = 0x4000C080
_HI_BASE_TAB0 = 0x3F3F3F00
_HI_BASE_TAB1 = 0x40404040

_NEG_2_LOG2E = -2.0 * math.log2(math.e)
_MAX_BUF_BYTES = (1 << 31) - 1


def is_target_gfx12() -> bool:
    return get_rocm_arch().startswith("gfx120")


def nt_aux(is_gfx12: bool) -> int:
    return 1 if is_gfx12 else 6  # gfx12 TH_LOAD_NT/TH_STORE_NT=1, gfx11 slc|dlc=6


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _wave32_any(cond):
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


def _store_raw_v4i32(ptr, voff_bytes, vec4, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            vec4.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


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


def _store_raw_bf16(ptr, off_elems, val_bf16, aux=0):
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


def _store_raw_f32(ptr, off_elems, val_f32, aux=0):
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
    """Clamped squared-ReLU matching Triton on all BF16 values."""
    gate = val.to(fx.BFloat16).to(fx.Float32)
    gpos = (gate > fx.Float32(0.0)).select(gate, fx.Float32(0.0))
    e = _exp2_f32(gpos * neg_2log2e_inv_clamp)
    th = (fx.Float32(1.0) - e) * _rcp_f32(fx.Float32(1.0) + e)
    x = gpos * inv_clamp
    th_safe = (x < fx.Float32(0.0625)).select(x, th)
    clamped = (clamp * th_safe).to(fx.BFloat16).to(fx.Float32)
    return (clamped * clamped).to(fx.BFloat16)


def _wmma_bf16_16x16x16(a, b, c, is_gfx12: bool):
    n_bf16 = 8 if is_gfx12 else 16
    ty = ir.VectorType.get([n_bf16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _make_mxfp4_perm_tables(sb):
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
    """Decode 1 i32 (8 E2M1 nibbles) -> 4 i32 (8 BF16), zero multiplies."""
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
    """Decode eight E2M1 nibbles at extreme scales."""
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


def _make_b_pair_gfx11(raw8, half):
    b0_elems, b1_elems = [], []
    for t in range_constexpr(8):
        d = raw8[t]
        od = d.shuffle_xor(16, 32)
        b0_elems.append((half == 0).select(d, od))
        b1_elems.append((half == 0).select(od, d))
    return (
        fx.Vector.from_elements(b0_elems, fx.Int32),
        fx.Vector.from_elements(b1_elems, fx.Int32),
    )


# BM, BK, waves, N tiles, stages, row tiers and weight cache policy.
_UP = ((64, 128, 8, 2, 2, 4), 0)
_DOWN = ((64, 128, 4, 2, 2, 4), 0)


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
    IS_GFX12: bool,
    W_AUX: int = 0,
    INVARIANT: bool = False,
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
    OUT_AUX = nt_aux(IS_GFX12)

    X_ROW_DW = 68 if BK == 128 else 132
    X_STAGE_DW = ((BM * X_ROW_DW + 3) // 4) * 4
    TOTAL_LDS_DW = STAGES * X_STAGE_DW

    X_CHUNKS_PER_ROW = BK // 8
    X_TOTAL_CHUNKS = BM * X_CHUNKS_PER_ROW
    X_LD_ITERS = (X_TOTAL_CHUNKS + THREADS - 1) // THREADS

    @flyc.kernel
    def grouped_mxfp4_prefill_rdna(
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

            x_row_byte_offs = []
            x_lds_dsts = []
            x_chunk_rows = []
            for it in range_constexpr(X_LD_ITERS):
                cid = it * THREADS + tid
                xr = cid // X_CHUNKS_PER_ROW
                xc = cid % X_CHUNKS_PER_ROW
                xr_c = (xr < BM).select(xr, fx.Int32(0))
                rt = fx.rocdl.s_buffer_load(sidp, s_base + xr_c)
                if const_expr(DOWN):  # noqa: SIM108 - FlyDSL specializes this branch.
                    row_in = rt
                else:
                    row_in = rt // TOPK
                row_safe = ((xr < BM) & (rt < num_routes)).select(row_in, fx.Int32(0))
                x_row_byte_offs.append(row_safe * (K * 2) + xc * 16)
                x_lds_dsts.append(xr_c * X_ROW_DW + xc * 4)
                x_chunk_rows.append(xr)

            # Direct-to-VGPR W & S addresses: half 0 loads k0..31 (16B), half 1 loads
            # k32..63 (16B).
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
                            _raw_load_v4i32(
                                wp, w_dir_bases[nt] + k_bytes, q * 32, W_AUX
                            )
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

            def load_x_frag(stage_off, mt, k16_idx):
                off = stage_off + x_lds_rows[mt] + k16_idx * 8
                if const_expr(IS_GFX12):
                    # 1x ds_load_b128 (4 i32 = 8 BF16: k = half*8 + 0..7) — 2x less LDS
                    # BW!
                    o12 = off + half * fx.Int32(4)
                    return fx.Vector.from_elements(
                        [smem[o12 + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
                    )
                return fx.Vector.from_elements(
                    [smem[off + fx.Int32(i)] for i in range_constexpr(8)], fx.Int32
                )

            def get_w_pair_for_kb(w_regs, nt, kb):
                """Return (w_a, w_b) for 32-element group `kb`:
                - gfx1201: half=0 gets (k0..7, k16..23), half=1 gets (k8..15, k24..31).
                  Only 2 shuffle_xor(16) on packed i32 words, ZERO post-decode shuffles!
                - gfx1151: half=0 gets (k0..7, k8..15), half=1 gets (k16..23, k24..31).
                """
                wv = w_regs[nt * N_Q + (kb // 2)]
                if const_expr(IS_GFX12):
                    if const_expr(kb % 2 == 0):
                        # half=0 holds wv[0..3] = (k0..7, k8..15, k16..23, k24..31)
                        w1_s = wv[1].shuffle_xor(16, 32)
                        w3_s = wv[3].shuffle_xor(16, 32)
                        return (
                            (half == 0).select(wv[0], w1_s),
                            (half == 0).select(wv[2], w3_s),
                        )
                    # half=1 holds wv[0..3] = (k32..39, k40..47, k48..55, k56..63)
                    w0_s = wv[0].shuffle_xor(16, 32)
                    w2_s = wv[2].shuffle_xor(16, 32)
                    return (
                        (half == 0).select(w0_s, wv[1]),
                        (half == 0).select(w2_s, wv[3]),
                    )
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
                            scale_f32 = (
                                (sb == 0)
                                .select(fx.Int32(0x00400000), sb << 23)
                                .bitcast(fx.Float32)
                            )
                            w0, w1 = get_w_pair_for_kb(w_regs, nt, kb)
                            if const_expr(IS_GFX12):
                                wf0 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_slow(w0, scale_f32), fx.Int32
                                )
                                wf1 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_slow(w1, scale_f32), fx.Int32
                                )
                                # Transposed W @ X^T: acc[mt][nt] has (n = half*8 + j, m
                                # = cc)!
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf0,
                                            load_x_frag(stage_off, mt, kb * 2),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf1,
                                            load_x_frag(stage_off, mt, kb * 2 + 1),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                            else:
                                raw8 = _decode_mxfp4_word_slow(
                                    w0, scale_f32
                                ) + _decode_mxfp4_word_slow(w1, scale_f32)
                                b0, b1 = _make_b_pair_gfx11(raw8, half)
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            load_x_frag(stage_off, mt, kb * 2),
                                            b0,
                                            accs[mt][nt].load(),
                                            False,
                                        )
                                    )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            load_x_frag(stage_off, mt, kb * 2 + 1),
                                            b1,
                                            accs[mt][nt].load(),
                                            False,
                                        )
                                    )
                else:
                    for kb in range_constexpr(KB_PER_BK):
                        for nt in range_constexpr(NT):
                            sb = get_sb(s_list, nt, kb)
                            ht0, ht1, lt0, lt1 = _make_mxfp4_perm_tables(sb)
                            w0, w1 = get_w_pair_for_kb(w_regs, nt, kb)
                            if const_expr(IS_GFX12):
                                wf0 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_fast(w0, ht0, ht1, lt0, lt1),
                                    fx.Int32,
                                )
                                wf1 = fx.Vector.from_elements(
                                    _decode_mxfp4_word_fast(w1, ht0, ht1, lt0, lt1),
                                    fx.Int32,
                                )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf0,
                                            load_x_frag(stage_off, mt, kb * 2),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            wf1,
                                            load_x_frag(stage_off, mt, kb * 2 + 1),
                                            accs[mt][nt].load(),
                                            True,
                                        )
                                    )
                            else:
                                raw8 = _decode_mxfp4_word_fast(
                                    w0, ht0, ht1, lt0, lt1
                                ) + _decode_mxfp4_word_fast(w1, ht0, ht1, lt0, lt1)
                                b0, b1 = _make_b_pair_gfx11(raw8, half)
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            load_x_frag(stage_off, mt, kb * 2),
                                            b0,
                                            accs[mt][nt].load(),
                                            False,
                                        )
                                    )
                                for mt in range_constexpr(active_mt):
                                    accs[mt][nt].store(
                                        _wmma_bf16_16x16x16(
                                            load_x_frag(stage_off, mt, kb * 2 + 1),
                                            b1,
                                            accs[mt][nt].load(),
                                            False,
                                        )
                                    )

            def run_k_loop(active_mt):
                s_buf = fx.make_rmem_tensor(NS_V, fx.Int32)
                w_buf = [fx.make_rmem_tensor(4, fx.Int32) for _ in range(NW_V)]

                # Match the decode kernel's 256-column K rotation.
                start = fx.Int32(0)
                if const_expr(DOWN and INVARIANT):
                    start = (pid_n * (BN // 128) * (256 // BK)) % STEPS
                x0 = issue_x(start, active_mt)
                w0 = issue_w(start)
                s0 = issue_s(start)
                store_x(x0, fx.Int32(0), active_mt)
                for vi in range_constexpr(NW_V):
                    w_buf[vi].store(w0[vi])
                for si in range_constexpr(NS_V):
                    s_buf[si] = s0[si]
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

                for step in range(STEPS):
                    has_nxt = step + 1 < STEPS
                    nxt = fx.Boolean(has_nxt).select(step + 1, fx.Int32(STEPS - 1))
                    if const_expr(DOWN and INVARIANT):
                        nxt = (start + nxt) % STEPS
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

            # Epilogue:
            # - gfx1201 (`W @ X^T`): lane (half, cc) owns ONE route `m = mt*16 + cc` and
            #   8 CONTIGUOUS output columns `n = n_wave_base + nt*16 + half*8 + 0..7` ->
            #   1x v4i32 store (W1 BF16) or 2x v4i32 stores (W2 FP32) with TH_STORE_NT!
            # - gfx1151 (`X @ W^T`): lane (half, cc) owns col `n = cc`, rows `2*j +
            # half`.
            if const_expr(IS_GFX12):
                for mt in range_constexpr(MT):
                    rt = _raw_load_i32(
                        sidp, (s_base + fx.Int32(mt * 16) + cc) * fx.Int32(4), 0, 0
                    )
                    if rt < num_routes:
                        if const_expr(DOWN):
                            wt = _raw_load_i32(wtp, rt * fx.Int32(4), 0, 0).bitcast(
                                fx.Float32
                            )
                            valid = _raw_load_i32(
                                rdp, rt * fx.Int32(4), 0, 0
                            ) >= fx.Int32(0)
                            for nt in range_constexpr(NT):
                                n_col = (
                                    n_wave_base + fx.Int32(nt * 16) + half * fx.Int32(8)
                                )
                                av = accs[mt][nt].load()
                                v_lo = fx.Vector.from_elements(
                                    [
                                        valid.select(
                                            av[j] * wt, fx.Float32(0.0)
                                        ).bitcast(fx.Int32)
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                                v_hi = fx.Vector.from_elements(
                                    [
                                        valid.select(
                                            av[j + 4] * wt, fx.Float32(0.0)
                                        ).bitcast(fx.Int32)
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                                _store_raw_v4i32(
                                    op,
                                    (rt * fx.Int32(N) + n_col) * fx.Int32(4),
                                    v_lo,
                                    OUT_AUX,
                                )
                                _store_raw_v4i32(
                                    op,
                                    (rt * fx.Int32(N) + n_col + fx.Int32(4))
                                    * fx.Int32(4),
                                    v_hi,
                                    OUT_AUX,
                                )
                        else:
                            for nt in range_constexpr(NT):
                                n_col = (
                                    n_wave_base + fx.Int32(nt * 16) + half * fx.Int32(8)
                                )
                                av = accs[mt][nt].load()
                                act_pairs = []
                                for j in range_constexpr(4):
                                    a0 = _activate_hw(
                                        av[2 * j],
                                        clamp,
                                        inv_clamp,
                                        neg_2log2e_inv_clamp,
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
                                    (rt * fx.Int32(N) + n_col) * fx.Int32(2),
                                    fx.Vector.from_elements(act_pairs, fx.Int32),
                                    OUT_AUX,
                                )
            else:
                for mt in range_constexpr(MT):
                    for j in range_constexpr(8):
                        r_even = fx.rocdl.s_buffer_load(sidp, s_base + mt * 16 + 2 * j)
                        r_odd = fx.rocdl.s_buffer_load(
                            sidp, s_base + mt * 16 + 2 * j + 1
                        )
                        rt = (half == 0).select(r_even, r_odd)
                        if rt < num_routes:
                            if const_expr(DOWN):
                                re_c = (r_even < num_routes).select(r_even, fx.Int32(0))
                                ro_c = (r_odd < num_routes).select(r_odd, fx.Int32(0))
                                wt_e = fx.rocdl.s_buffer_load(wtp, re_c).bitcast(
                                    fx.Float32
                                )
                                wt_o = fx.rocdl.s_buffer_load(wtp, ro_c).bitcast(
                                    fx.Float32
                                )
                                wt = (half == 0).select(wt_e, wt_o)
                                rid_e = fx.rocdl.s_buffer_load(rdp, re_c)
                                rid_o = fx.rocdl.s_buffer_load(rdp, ro_c)
                                valid = (half == 0).select(rid_e, rid_o) >= 0
                                for nt in range_constexpr(NT):
                                    n_col = n_wave_base + nt * 16 + cc
                                    val = valid.select(
                                        accs[mt][nt][j] * wt, fx.Float32(0.0)
                                    )
                                    _store_raw_f32(op, rt * N + n_col, val, OUT_AUX)
                            else:
                                for nt in range_constexpr(NT):
                                    n_col = n_wave_base + nt * 16 + cc
                                    res = _activate_hw(
                                        accs[mt][nt][j],
                                        clamp,
                                        inv_clamp,
                                        neg_2log2e_inv_clamp,
                                    )
                                    _store_raw_bf16(op, rt * N + n_col, res, OUT_AUX)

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
        grouped_mxfp4_prefill_rdna(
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
def _build_sum_top10(H: int, LOAD_AUX: int):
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

        acc = [fx.Float32(0.0) for _ in range(4)]
        for i in range_constexpr(4):
            v0 = _raw_load_v4i32(dp, base_b + i * row_b, 0, LOAD_AUX)
            v4 = _raw_load_v4i32(dp, base_b + (i + 4) * row_b, 0, LOAD_AUX)
            if const_expr(i < 2):
                v8 = _raw_load_v4i32(dp, base_b + (i + 8) * row_b, 0, LOAD_AUX)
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
    ):
        return False
    if clamp_scale <= 0.0:
        return False

    is_g12 = is_target_gfx12()
    k = a.shape[1]
    n = w.shape[1]
    topk = route_ids.shape[1]
    routes = route_ids.numel()
    blocks = expert_ids.numel()
    if blocks == 0 or blocks > 65535 or routes == 0:
        return False
    if sorted_ids.numel() != blocks * 64:
        return False

    chosen, w_aux = _DOWN if down else _UP
    fn = _build_prefill_matmul(
        n, k, topk, down, *chosen, is_g12, w_aux, rdna_decode.INVARIANT
    )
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
        torch.cuda.current_stream(a.device),
    )
    return True


def flydsl_sum_top10(
    down: torch.Tensor,
    tokens: int,
    hidden: int,
    output: torch.Tensor,
) -> bool:
    if (
        down.dtype != torch.float32
        or output.dtype != torch.bfloat16
        or not down.is_contiguous()
        or not output.is_contiguous()
        or down.nbytes > _MAX_BUF_BYTES
        or output.nbytes > _MAX_BUF_BYTES
        or hidden % 4 != 0
        or hidden > 4096
        or tokens <= 0
    ):
        return False
    is_g12 = is_target_gfx12()
    fn = _build_sum_top10(hidden, nt_aux(is_g12))
    fn(
        down.view(-1).view(torch.int32),
        output.view(-1).view(torch.int32),
        tokens,
        torch.cuda.current_stream(down.device),
    )
    return True
