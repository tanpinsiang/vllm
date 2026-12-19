# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA4 TP2 GDP prefill with 16 tokens per chunk and three updates per token."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.runtime.device import get_rocm_arch

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_LOG2E = math.log2(math.e)
_HI16_MASK = 0xFFFF0000 - (1 << 32)


def is_target_gfx12() -> bool:
    return get_rocm_arch().startswith("gfx120")


def nt_store_aux(is_gfx12: bool) -> int:
    return 1 if is_gfx12 else 6


def _div3_u(x):
    """Exact floor(x / 3) for 0 <= x <= 170."""
    return (fx.Int32(x) * fx.Int32(171)) >> 9


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _bpermute_f32(lane_idx, val_f32):
    i32 = ir.IntegerType.get_signless(32)
    addr = (fx.Int32(lane_idx) << 2).ir_value()
    src = fx.Float32(val_f32).bitcast(fx.Int32).ir_value()
    res = llvm.call_intrinsic(i32, "llvm.amdgcn.ds.bpermute", [addr, src], [], [])
    return fx.Int32(res).bitcast(fx.Float32)


def _readlane_f32(val_f32, const_lane: int):
    i32 = ir.IntegerType.get_signless(32)
    src = fx.Float32(val_f32).bitcast(fx.Int32).ir_value()
    ln = fx.Int32(const_lane).ir_value()
    res = llvm.call_intrinsic(i32, "llvm.amdgcn.readlane", [src, ln], [], [])
    return fx.Int32(res).bitcast(fx.Float32)


def _exp2_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(f32, "llvm.exp2.f32", [fx.Float32(x).ir_value()], [], [])
    )


def _exp_f32(x):
    return _exp2_f32(fx.Float32(x) * fx.Float32(_LOG2E))


def _rcp_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32, "llvm.amdgcn.rcp.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def _sqrt_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(f32, "llvm.sqrt.f32", [fx.Float32(x).ir_value()], [], [])
    )


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _f32_to_bf16_u16_rtne(x):
    u = fx.Float32(x).bitcast(fx.Int32)
    r = u + fx.Int32(0x7FFF) + ((u >> 16) & fx.Int32(1))
    return (r >> 16) & fx.Int32(0xFFFF)


def _pack_f32_pair_rtne(x0, x1):
    u0 = fx.Float32(x0).bitcast(fx.Int32)
    r0 = u0 + fx.Int32(0x7FFF) + ((u0 >> 16) & fx.Int32(1))
    u1 = fx.Float32(x1).bitcast(fx.Int32)
    r1 = u1 + fx.Int32(0x7FFF) + ((u1 >> 16) & fx.Int32(1))
    return _perm(r1, r0, 0x07060302)


def _raw_load_v4i32(ptr, voff_bytes, soff_bytes=0, aux=0):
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


def _store_raw_v4i32(ptr, voff_bytes, val_v4i32, soff_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            val_v4i32.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _raw_load_f32(ptr, elem_off, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    f32 = fx.Float32.ir_type
    vo = (fx.Int32(elem_off) * fx.Int32(4)).ir_value()
    res = llvm.call_intrinsic(
        f32,
        "llvm.amdgcn.raw.ptr.buffer.load.f32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Float32(res)


def _raw_load_f32_soff(ptr, voff_bytes, soff_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    f32 = fx.Float32.ir_type
    res = llvm.call_intrinsic(
        f32,
        "llvm.amdgcn.raw.ptr.buffer.load.f32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Float32(res)


def _store_raw_f32_soff(ptr, voff_bytes, val_f32, soff_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.f32",
        [
            fx.Float32(val_f32).ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _bf16_lo_f32(word_i32):
    return (fx.Int32(word_i32) << 16).bitcast(fx.Float32)


def _bf16_hi_f32(word_i32):
    return (fx.Int32(word_i32) & fx.Int32(_HI16_MASK)).bitcast(fx.Float32)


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


def _acc_to_wmma_b(vals_8f32, half, is_gfx12: bool):
    """Repack 8 FP32 WMMA accumulator values into WMMA B operand directly in registers.

    - gfx1201: `vals_8f32[0..7]` already map to `k = half*8 + 0..7` for `col = cc` ->
      ZERO `shuffle_xor(16)` and ZERO `select`! Just 4 RTNE BF16x2 packs.
    - gfx1151: `vals_8f32[j]` maps to `k = 2*j + half` -> requires 4 `shuffle_xor(16)`.
    """
    p = [
        _pack_f32_pair_rtne(vals_8f32[2 * i], vals_8f32[2 * i + 1])
        for i in range_constexpr(4)
    ]
    if is_gfx12:
        return fx.Vector.from_elements(p, fx.Int32)
    out = []
    for i in range_constexpr(4):
        q = p[i].shuffle_xor(16, 32)
        ev = (half == 0).select(p[i], q)
        od = (half == 0).select(q, p[i])
        out.append(_perm(od, ev, 0x05040100))
        out.append(_perm(od, ev, 0x07060302))
    return fx.Vector.from_elements(out, fx.Int32)


def _l2norm_v4i32_row128(v4):
    f = []
    sq = fx.Float32(0.0)
    for j in range_constexpr(4):
        lo = _bf16_lo_f32(v4[j])
        hi = _bf16_hi_f32(v4[j])
        f.append(lo)
        f.append(hi)
        sq = _fma(lo, lo, sq)
        sq = _fma(hi, hi, sq)
    for sh in range_constexpr(4):
        sq = sq + sq.shuffle_xor(1 << sh, 32)
    inv = fx.Float32(1.0) / _sqrt_f32(sq + fx.Float32(1e-6))
    packed = [
        _pack_f32_pair_rtne(f[2 * j] * inv, f[2 * j + 1] * inv)
        for j in range_constexpr(4)
    ]
    return fx.Vector.from_elements(packed, fx.Int32)


@functools.cache
def _build_gdp_prefill(H: int, K: int, V: int, U: int, IS_GFX12: bool):
    assert K == 128 and V == 64 and U == 3
    C = 16
    Sc = 48
    WAVES = 8
    THREADS = WAVES * 32  # 256
    SCALE = float(K**-0.5)
    STORE_AUX = nt_store_aux(IS_GFX12)
    ROW_STEP = 1 if IS_GFX12 else 2

    K_STR = 68
    KT_STR = 12
    VT_STR = 12
    W_STR = 68
    Q_STR = 68
    V_STR = 36
    A_STR = 52
    AI_STR = 24
    QK_STR = 28
    O_STR = 36
    T20_STR = 20

    # Total LDS = 57,856 B (56.5 KB <= 64 KB/CU, 2 WGs/WGP in 128 KB!)
    OFF_K = 0
    SZ_K = 3 * 128 * KT_STR  # 4,608 i32
    OFF_W = OFF_K + SZ_K
    SZ_W = Sc * W_STR  # 3,264 i32
    OFF_Q = OFF_W + SZ_W
    SZ_Q = C * Q_STR  # 1,088 i32
    OFF_A = OFF_Q + SZ_Q
    SZ_A = Sc * A_STR  # 2,496 i32
    OFF_V = OFF_A + SZ_A
    SZ_V = 3 * 64 * VT_STR  # 2,304 i32
    OFF_QK = OFF_V + SZ_V
    SZ_QK = C * QK_STR  #   448 i32
    OFF_SC = OFF_QK + SZ_QK
    SZ_SC = 256
    TOTAL_LDS_DW = OFF_SC + SZ_SC  # 14,464 i32 = 57,856 B

    OFF_AIF32 = OFF_W
    OFF_T20 = OFF_W + Sc * A_STR
    OFF_RED = OFF_W
    OFF_AI_U = OFF_A
    OFF_AI_W = OFF_A + Sc * AI_STR
    OFF_O_STG = OFF_A

    @flyc.kernel
    def gdp_prefill_8wave_rdna(
        q_t: fx.Tensor,
        k_t: fx.Tensor,
        v_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        h0_t: fx.Tensor,
        o_t: fx.Tensor,
        ht_t: fx.Tensor,
        cu_t: fx.Tensor,
        sq_t: fx.Int32,
        sq_h: fx.Int32,
        sk_t: fx.Int32,
        sk_h: fx.Int32,
        sv_t: fx.Int32,
        sv_h: fx.Int32,
        sg_t: fx.Int32,
        sb_t: fx.Int32,
        sb_h: fx.Int32,
        so_t: fx.Int32,
    ):
        qp, kp, vp, gp, bp, h0p, op, htp, cup = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (q_t, k_t, v_t, g_t, beta_t, h0_t, o_t, ht_t, cu_t)
        ]

        bid = fx.block_idx.x
        seq = bid // fx.Int32(H)
        h = bid % fx.Int32(H)
        tid = fx.thread_idx.x
        wave = tid // 32
        wv = wave >> 1
        wk = wave & 1
        lane = tid % 32
        cc = lane & 15
        half = lane >> 4
        half_r = (half * fx.Int32(8)) if const_expr(IS_GFX12) else half

        bos = fx.rocdl.s_buffer_load(cup, seq)
        eos = fx.rocdl.s_buffer_load(cup, seq + fx.Int32(1))
        seq_len = eos - bos
        n_chunks = (seq_len + fx.Int32(C - 1)) // fx.Int32(C)

        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
        smem_ptr = smem_arr.ptr
        smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))

        def barrier():
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        def lds_f32_rd(idx):
            return smem[idx].bitcast(fx.Float32)

        def lds_f32_wr(idx, val):
            smem[idx] = fx.Float32(val).bitcast(fx.Int32)

        # ---- State S^T in registers: 32 FP32 VGPRs/thread ----
        # gfx1201: k = wk*64 + kt_l*16 + half*8 + 0..7 (8 contiguous FP32 -> 2x v4i32!)
        # gfx1151: k = wk*64 + kt_l*16 + 2*j + half (strided by 2 -> 8x f32 soffset)
        state = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(4)]
        h_state_base = (seq * fx.Int32(H) + h) * fx.Int32(V * K)
        v_mine = wv * fx.Int32(16) + cc
        k_half_base = wk * fx.Int32(64)
        h_base_bytes = (
            h_state_base + v_mine * fx.Int32(K) + k_half_base + half_r
        ) * fx.Int32(4)
        for kt_l in range_constexpr(4):
            if const_expr(IS_GFX12):
                v_lo = _raw_load_v4i32(h0p, h_base_bytes, (kt_l * 16) * 4, 0)
                v_hi = _raw_load_v4i32(h0p, h_base_bytes, (kt_l * 16 + 4) * 4, 0)
                vals = [v_lo[i].bitcast(fx.Float32) for i in range_constexpr(4)] + [
                    v_hi[i].bitcast(fx.Float32) for i in range_constexpr(4)
                ]
            else:
                vals = [
                    _raw_load_f32_soff(h0p, h_base_bytes, (kt_l * 16 + 2 * j) * 4, 0)
                    for j in range_constexpr(8)
                ]
            state[kt_l].store(fx.Vector.from_elements(vals, fx.Float32))

        def load_tile_row(base_off, stride_dw, row_tile, k_tile):
            off = (
                base_off
                + (row_tile * fx.Int32(16) + cc) * fx.Int32(stride_dw)
                + k_tile * fx.Int32(8)
            )
            if const_expr(IS_GFX12):
                # 1x ds_load_b128 (4 i32 = 8 BF16: k = half*8 + 0..7) — 2x less LDS BW!
                o12 = off + half * fx.Int32(4)
                return fx.Vector.from_elements(
                    [smem[o12 + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
                )
            return fx.Vector.from_elements(
                [smem[off + fx.Int32(i)] for i in range_constexpr(8)], fx.Int32
            )

        def fp32_mm16_rows_vec(
            a_base, a_str, b_base, b_str, r_off, n_pairs, acc_init=None, negate=False
        ):
            acc = [
                (fx.Float32(0.0) if acc_init is None else acc_init[j])
                for j in range_constexpr(n_pairs)
            ]
            a_row_base = fx.Int32(a_base) + (r_off + half) * fx.Int32(a_str)
            b_col_base = fx.Int32(b_base) + cc
            for k4 in range_constexpr(4):
                b0 = lds_f32_rd(b_col_base + fx.Int32((k4 * 4 + 0) * b_str))
                b1 = lds_f32_rd(b_col_base + fx.Int32((k4 * 4 + 1) * b_str))
                b2 = lds_f32_rd(b_col_base + fx.Int32((k4 * 4 + 2) * b_str))
                b3 = lds_f32_rd(b_col_base + fx.Int32((k4 * 4 + 3) * b_str))
                for j in range_constexpr(n_pairs):
                    row_off = a_row_base + fx.Int32(2 * j * a_str + k4 * 4)
                    a0 = lds_f32_rd(row_off)
                    a1 = lds_f32_rd(row_off + fx.Int32(1))
                    a2 = lds_f32_rd(row_off + fx.Int32(2))
                    a3 = lds_f32_rd(row_off + fx.Int32(3))
                    v = _fma(a0, b0, acc[j])
                    v = _fma(a1, b1, v)
                    v = _fma(a2, b2, v)
                    acc[j] = _fma(a3, b3, v)
            if const_expr(negate):
                acc = [fx.Float32(0.0) - acc[j] for j in range_constexpr(n_pairs)]
            return acc

        def store_fp32_rows(dst_base, dst_str, r_off, n_pairs, vals):
            base = fx.Int32(dst_base) + (r_off + half) * fx.Int32(dst_str) + cc
            for j in range_constexpr(n_pairs):
                lds_f32_wr(base + fx.Int32(2 * j * dst_str), vals[j])

        def pack_wmma_tile_bf16(vec_8f):
            out_dw = []
            for j in range_constexpr(8):
                bm = _f32_to_bf16_u16_rtne(vec_8f[j])
                bo = bm.shuffle_xor(1, 32)
                out_dw.append(bm | (bo << 16))
            return out_dw

        def write_packed_tile_lds(dst_base, dst_str, rb, col_tile, packed_8dw):
            s = smem
            col_dw = col_tile * fx.Int32(8) + (cc >> 1)
            base = (
                fx.Int32(dst_base + rb * 16 * dst_str)
                + half_r * fx.Int32(dst_str)
                + col_dw
            )
            if is_even_cc:
                for j in range_constexpr(8):
                    s[base + fx.Int32(j * ROW_STEP * dst_str)] = packed_8dw[j]

        kkt_rb = (wave >= fx.Int32(3)).select(
            fx.Int32(2), (wave >= fx.Int32(1)).select(fx.Int32(1), fx.Int32(0))
        )
        kkt_cb = (wave == fx.Int32(5)).select(
            fx.Int32(2),
            ((wave == fx.Int32(2)) | (wave == fx.Int32(4))).select(
                fx.Int32(1), fx.Int32(0)
            ),
        )
        kkt_is_diag = kkt_rb == kkt_cb

        is_even_cc = (cc & 1) == 0
        is_hi_cc = (cc & 1) != 0
        v_col_dw_u = wv * fx.Int32(8) + (cc >> 1)

        # Precompute 1-VGPR constant-offset LDS base pointers for Phase 5
        red_row_base = (
            fx.Int32(OFF_RED) + wv * fx.Int32(64 * 16) + half_r * fx.Int32(16) + cc
        )
        u_row_base = fx.Int32(OFF_V) + half_r * fx.Int32(V_STR) + v_col_dw_u
        o_row_base = fx.Int32(OFF_O_STG) + half_r * fx.Int32(O_STR) + v_col_dw_u
        sc16_base = fx.Int32(OFF_SC + 16) + half_r
        sc32_base = fx.Int32(OFF_SC + 32) + half_r

        zero_v4 = fx.Vector.from_elements(
            [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
        )
        zero_v8f = fx.Vector.from_elements(
            [fx.Float32(0.0) for _ in range_constexpr(8)], fx.Float32
        )

        def issue_chunk(c_idx):
            c0_p = c_idx * fx.Int32(C)
            rem_p = seq_len - c0_p
            lc_p = (rem_p < fx.Int32(C)).select(rem_p, fx.Int32(C))
            lsc_p = lc_p * fx.Int32(3)

            kl = tid & 15
            kr0 = tid >> 4
            vl = tid & 7
            vr0 = tid >> 3

            k_r = []
            for it in range_constexpr(3):
                sr = fx.Int32(it * 16) + kr0
                tok = _div3_u(sr)
                u_idx = sr - tok * fx.Int32(3)
                valid = sr < lsc_p
                g_tok = bos + c0_p + valid.select(tok, fx.Int32(0))
                k_off = (
                    g_tok * sk_t
                    + h * sk_h
                    + valid.select(u_idx, fx.Int32(0)) * fx.Int32(128)
                    + kl * fx.Int32(8)
                )
                k_r.append(_raw_load_v4i32(kp, k_off * fx.Int32(2), 0, 0))

            vq = kr0 < lc_p
            gq_tok = bos + c0_p + vq.select(kr0, fx.Int32(0))
            q_r = _raw_load_v4i32(
                qp, (gq_tok * sq_t + h * sq_h + kl * fx.Int32(8)) * fx.Int32(2), 0, 0
            )

            v0_tok = _div3_u(vr0)
            v0_u = vr0 - v0_tok * fx.Int32(3)
            v0_val = vr0 < lsc_p
            gv0_tok = bos + c0_p + v0_val.select(v0_tok, fx.Int32(0))
            v_r0 = _raw_load_v4i32(
                vp,
                (
                    gv0_tok * sv_t
                    + h * sv_h
                    + v0_val.select(v0_u, fx.Int32(0)) * fx.Int32(64)
                    + vl * fx.Int32(8)
                )
                * fx.Int32(2),
                0,
                0,
            )
            vr1 = fx.Int32(32) + (vr0 & 15)
            v1_tok = _div3_u(vr1)
            v1_u = vr1 - v1_tok * fx.Int32(3)
            v1_val = vr1 < lsc_p
            gv1_tok = bos + c0_p + v1_val.select(v1_tok, fx.Int32(0))
            v_r1 = _raw_load_v4i32(
                vp,
                (
                    gv1_tok * sv_t
                    + h * sv_h
                    + v1_val.select(v1_u, fx.Int32(0)) * fx.Int32(64)
                    + vl * fx.Int32(8)
                )
                * fx.Int32(2),
                0,
                0,
            )

            tg = (tid < fx.Int32(C)).select(tid, fx.Int32(0))
            vg = (tid < lc_p) & (tid < fx.Int32(C))
            gg_tok = bos + c0_p + vg.select(tg, fx.Int32(0))
            g_val = vg.select(_raw_load_f32(gp, gg_tok * sg_t + h, 0), fx.Float32(0.0))

            tb = (tid < fx.Int32(Sc)).select(tid, fx.Int32(0))
            btok = _div3_u(tb)
            bu = tb - btok * fx.Int32(3)
            vb = (tid < lsc_p) & (tid < fx.Int32(Sc))
            gb_tok = bos + c0_p + vb.select(btok, fx.Int32(0))
            b_val = vb.select(
                _raw_load_f32(bp, gb_tok * sb_t + h * sb_h + bu, 0), fx.Float32(0.0)
            )

            return k_r, q_r, v_r0, v_r1, g_val, b_val

        def norm_and_store_lds(regs, lc_cur, lsc_cur):
            s_loc = smem
            k_r, q_r, v_r0, v_r1, g_val, b_val = regs
            kl = tid & 15
            kr0 = tid >> 4
            vl = tid & 7
            vr0 = tid >> 3
            for it in range_constexpr(3):
                sr = fx.Int32(it * 16) + kr0
                norm_k = (sr < lsc_cur).select(_l2norm_v4i32_row128(k_r[it]), zero_v4)
                fx.ptr_store(
                    norm_k,
                    smem_ptr
                    + (fx.Int32(OFF_K) + sr * fx.Int32(K_STR) + kl * fx.Int32(4)),
                )
            norm_q = (kr0 < lc_cur).select(_l2norm_v4i32_row128(q_r), zero_v4)
            fx.ptr_store(
                norm_q,
                smem_ptr + (fx.Int32(OFF_Q) + kr0 * fx.Int32(Q_STR) + kl * fx.Int32(4)),
            )
            fx.ptr_store(
                (vr0 < lsc_cur).select(v_r0, zero_v4),
                smem_ptr + (fx.Int32(OFF_V) + vr0 * fx.Int32(V_STR) + vl * fx.Int32(4)),
            )
            if tid < fx.Int32(128):
                vr1 = fx.Int32(32) + vr0
                fx.ptr_store(
                    (vr1 < lsc_cur).select(v_r1, zero_v4),
                    smem_ptr
                    + (fx.Int32(OFF_V) + vr1 * fx.Int32(V_STR) + vl * fx.Int32(4)),
                )
            if wave == 0:
                cs = g_val
                for d in (1, 2, 4, 8):
                    src = (lane >= fx.Int32(d)).select(lane - fx.Int32(d), fx.Int32(0))
                    oth = _bpermute_f32(src, cs)
                    cs = (lane >= fx.Int32(d)).select(cs + oth, cs)
                glast = _bpermute_f32(fx.Int32(15), cs)
                if half == 0:
                    eg = _exp_f32(cs)
                    dec_t = (lane < lc_cur).select(
                        _exp_f32(glast - cs), fx.Float32(0.0)
                    )
                    s_loc[OFF_SC + lane] = cs.bitcast(fx.Int32)
                    s_loc[OFF_SC + 16 + lane] = eg.bitcast(fx.Int32)
                    s3 = lane * fx.Int32(3)
                    s_loc[OFF_SC + 32 + s3] = dec_t.bitcast(fx.Int32)
                    s_loc[OFF_SC + 32 + s3 + fx.Int32(1)] = dec_t.bitcast(fx.Int32)
                    s_loc[OFF_SC + 32 + s3 + fx.Int32(2)] = dec_t.bitcast(fx.Int32)
                    s_loc[OFF_SC + 176 + s3] = cs.bitcast(fx.Int32)
                    s_loc[OFF_SC + 176 + s3 + fx.Int32(1)] = cs.bitcast(fx.Int32)
                    s_loc[OFF_SC + 176 + s3 + fx.Int32(2)] = cs.bitcast(fx.Int32)
                    if lane == 15:
                        s_loc[OFF_SC + 224] = eg.bitcast(fx.Int32)
            if tid < fx.Int32(Sc):
                s_loc[OFF_SC + 80 + tid] = fx.Float32(b_val).bitcast(fx.Int32)

        def compute_qk_tile(st_tile, lc_cur, lsc_cur):
            s_qk = smem
            qk_acc = zero_v8f
            for kt in range_constexpr(8):
                qk_acc = _wmma_bf16_16x16x16(
                    load_tile_row(OFF_Q, Q_STR, fx.Int32(0), fx.Int32(kt)),
                    load_tile_row(OFF_K, K_STR, st_tile, fx.Int32(kt)),
                    qk_acc,
                    IS_GFX12,
                )
            k_step = st_tile * fx.Int32(16) + cc
            g_k = lds_f32_rd(OFF_SC + 176 + k_step)
            sc0_base = fx.Int32(OFF_SC) + half_r
            g_q_list = [
                lds_f32_rd(sc0_base + fx.Int32(j * ROW_STEP))
                for j in range_constexpr(8)
            ]
            packed_qk = []
            for j in range_constexpr(8):
                q_tok = half_r + fx.Int32(j * ROW_STEP)
                causal = (
                    ((q_tok * fx.Int32(3) + fx.Int32(2)) >= k_step)
                    & (k_step < lsc_cur)
                    & (q_tok < lc_cur)
                )
                val = causal.select(
                    qk_acc[j] * _exp_f32(g_q_list[j] - g_k), fx.Float32(0.0)
                )
                bm = _f32_to_bf16_u16_rtne(val)
                bo = bm.shuffle_xor(1, 32)
                packed_qk.append(bm | (bo << 16))
            qk_row_base = (
                fx.Int32(OFF_QK)
                + half_r * fx.Int32(QK_STR)
                + st_tile * fx.Int32(8)
                + (cc >> 1)
            )
            if is_even_cc:
                for j in range_constexpr(8):
                    s_qk[qk_row_base + fx.Int32(j * ROW_STEP * QK_STR)] = packed_qk[j]

        if n_chunks > fx.Int32(0):
            lc0 = (seq_len < fx.Int32(C)).select(seq_len, fx.Int32(C))
            norm_and_store_lds(issue_chunk(fx.Int32(0)), lc0, lc0 * fx.Int32(3))
            barrier()

            # ======================== MAIN CHUNK LOOP ========================
            for chunk_idx in range(n_chunks):
                c0 = chunk_idx * fx.Int32(C)
                rem = seq_len - c0
                lc = (rem < fx.Int32(C)).select(rem, fx.Int32(C))
                lsc = lc * fx.Int32(3)

                if tid < fx.Int32(Sc):
                    bv = lds_f32_rd(OFF_SC + 80 + tid)
                    eg = lds_f32_rd(OFF_SC + 16 + _div3_u(tid))
                    lds_f32_wr(OFF_SC + 128 + tid, bv * eg)

                # ---- Phase 2: K@K^T (waves 0..5) + Q@K^T[0..1] (waves 6..7) ----
                if wave < fx.Int32(6):
                    acc = zero_v8f
                    for kt in range_constexpr(8):
                        acc = _wmma_bf16_16x16x16(
                            load_tile_row(OFF_K, K_STR, kkt_rb, fx.Int32(kt)),
                            load_tile_row(OFF_K, K_STR, kkt_cb, fx.Int32(kt)),
                            acc,
                            IS_GFX12,
                        )
                    c_idx = kkt_cb * fx.Int32(16) + cc
                    rb_base_r = kkt_rb * fx.Int32(16) + half_r
                    g_c = lds_f32_rd(OFF_SC + 176 + c_idx)
                    g_r_list = [
                        lds_f32_rd(
                            fx.Int32(OFF_SC + 176) + rb_base_r + fx.Int32(j * ROW_STEP)
                        )
                        for j in range_constexpr(8)
                    ]
                    b_r_list = [
                        lds_f32_rd(
                            fx.Int32(OFF_SC + 80) + rb_base_r + fx.Int32(j * ROW_STEP)
                        )
                        for j in range_constexpr(8)
                    ]
                    out_a = []
                    for j in range_constexpr(8):
                        r_idx = rb_base_r + fx.Int32(j * ROW_STEP)
                        val = acc[j] * _exp_f32(g_r_list[j] - g_c) * b_r_list[j]
                        m_ok = (
                            kkt_is_diag.select(r_idx > c_idx, fx.Boolean(True))
                            & (r_idx < lsc)
                            & (c_idx < lsc)
                        )
                        out_a.append(m_ok.select(val, fx.Float32(0.0)))
                    a_dst_base = fx.Int32(OFF_A) + rb_base_r * fx.Int32(A_STR) + c_idx
                    for j in range_constexpr(8):
                        lds_f32_wr(
                            a_dst_base + fx.Int32(j * ROW_STEP * A_STR), out_a[j]
                        )
                else:
                    compute_qk_tile(wave - fx.Int32(6), lc, lsc)

                barrier()

                # ---- Phase 3a: ZERO-LDS v_readlane 16x16 inversions (waves 0..2) +
                # QK[2] (wave 3) ----
                if wave < fx.Int32(3):
                    blk_off = wave * fx.Int32(16)
                    c_col = cc
                    diag_a_col = fx.Int32(OFF_A) + blk_off * fx.Int32(A_STR + 1) + c_col
                    neg_a = [fx.Float32(0.0)]
                    for r in range_constexpr(1, 16):
                        a_rc = lds_f32_rd(diag_a_col + fx.Int32(r * A_STR))
                        neg_a.append(
                            (c_col < fx.Int32(r)).select(
                                fx.Float32(0.0) - a_rc, fx.Float32(0.0)
                            )
                        )

                    inv = [
                        (c_col == 0).select(fx.Float32(1.0), fx.Float32(0.0)),
                        neg_a[1],
                    ]
                    for r in range_constexpr(2, 16):
                        acc_r = neg_a[r]
                        for kk in range_constexpr(1, r):
                            a_rk = _readlane_f32(neg_a[r], kk)
                            acc_r = _fma(a_rk, inv[kk], acc_r)
                        inv.append((c_col < fx.Int32(r)).select(acc_r, fx.Float32(0.0)))

                    if half == 0:
                        diag_ai_col = (
                            fx.Int32(OFF_AIF32) + blk_off * fx.Int32(A_STR + 1) + c_col
                        )
                        for r in range_constexpr(16):
                            v_out = (c_col == fx.Int32(r)).select(
                                fx.Float32(1.0), inv[r]
                            )
                            lds_f32_wr(diag_ai_col + fx.Int32(r * A_STR), v_out)
                elif wave == fx.Int32(3):
                    compute_qk_tile(fx.Int32(2), lc, lsc)

                barrier()

                # ---- Bank-conflict-free dual K -> K^T and V -> (beta*V)^T in-place LDS
                # transposes ----
                gt0 = tid >> 6
                cdw0 = tid & 63
                k_src0 = fx.Int32(OFF_K) + gt0 * fx.Int32(8 * K_STR) + cdw0
                ev0, od0 = [], []
                for pi in range_constexpr(4):
                    w0 = smem[k_src0 + fx.Int32((2 * pi) * K_STR)]
                    w1 = smem[k_src0 + fx.Int32((2 * pi + 1) * K_STR)]
                    ev0.append(_perm(w1, w0, 0x05040100))
                    od0.append(_perm(w1, w0, 0x07060302))

                gt1 = fx.Int32(4) + ((tid & 127) >> 6)
                k_src1 = fx.Int32(OFF_K) + gt1 * fx.Int32(8 * K_STR) + cdw0
                ev1_k, od1_k = [], []
                for pi in range_constexpr(4):
                    w0 = smem[k_src1 + fx.Int32((2 * pi) * K_STR)]
                    w1 = smem[k_src1 + fx.Int32((2 * pi + 1) * K_STR)]
                    ev1_k.append(_perm(w1, w0, 0x05040100))
                    od1_k.append(_perm(w1, w0, 0x07060302))

                gv_cl = (tid < fx.Int32(192)).select(tid >> 5, fx.Int32(0))
                v_cdw = tid & 31
                v_src = fx.Int32(OFF_V) + gv_cl * fx.Int32(8 * V_STR) + v_cdw
                b_src = fx.Int32(OFF_SC + 80) + gv_cl * fx.Int32(8)
                ev_v, od_v = [], []
                for pi in range_constexpr(4):
                    w0 = smem[v_src + fx.Int32((2 * pi) * V_STR)]
                    w1 = smem[v_src + fx.Int32((2 * pi + 1) * V_STR)]
                    b0 = lds_f32_rd(b_src + fx.Int32(2 * pi))
                    b1 = lds_f32_rd(b_src + fx.Int32(2 * pi + 1))
                    ev_v.append(
                        _pack_f32_pair_rtne(
                            _bf16_lo_f32(w0) * b0, _bf16_lo_f32(w1) * b1
                        )
                    )
                    od_v.append(
                        _pack_f32_pair_rtne(
                            _bf16_hi_f32(w0) * b0, _bf16_hi_f32(w1) * b1
                        )
                    )

                barrier()

                st0 = gt0 >> 1
                ht0 = gt0 & 1
                k_dst0 = (
                    fx.Int32(OFF_K)
                    + st0 * fx.Int32(128 * KT_STR)
                    + (cdw0 * fx.Int32(2)) * fx.Int32(KT_STR)
                    + ht0 * fx.Int32(4)
                )
                fx.ptr_store(fx.Vector.from_elements(ev0, fx.Int32), smem_ptr + k_dst0)
                fx.ptr_store(
                    fx.Vector.from_elements(od0, fx.Int32),
                    smem_ptr + k_dst0 + fx.Int32(KT_STR),
                )
                if tid < fx.Int32(128):
                    ht1 = (tid >> 6) & 1
                    k_dst1 = (
                        fx.Int32(OFF_K + 2 * 128 * KT_STR)
                        + (cdw0 * fx.Int32(2)) * fx.Int32(KT_STR)
                        + ht1 * fx.Int32(4)
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(ev1_k, fx.Int32), smem_ptr + k_dst1
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(od1_k, fx.Int32),
                        smem_ptr + k_dst1 + fx.Int32(KT_STR),
                    )
                if tid < fx.Int32(192):
                    gv = tid >> 5
                    stv = gv >> 1
                    htv = gv & 1
                    v_dst = (
                        fx.Int32(OFF_V)
                        + stv * fx.Int32(64 * VT_STR)
                        + (v_cdw * fx.Int32(2)) * fx.Int32(VT_STR)
                        + htv * fx.Int32(4)
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(ev_v, fx.Int32), smem_ptr + v_dst
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(od_v, fx.Int32),
                        smem_ptr + v_dst + fx.Int32(VT_STR),
                    )

                # ---- Phase 3b1: T10, T21, T20 (6 waves, 4-wide FP32) ----
                if wave < fx.Int32(2):
                    rh = wave * fx.Int32(8)
                    t10 = fp32_mm16_rows_vec(
                        OFF_AIF32 + 16 * A_STR + 16,
                        A_STR,
                        OFF_A + 16 * A_STR + 0,
                        A_STR,
                        rh,
                        4,
                    )
                    store_fp32_rows(OFF_AIF32 + 16 * A_STR + 0, A_STR, rh, 4, t10)
                elif wave < fx.Int32(4):
                    rh = (wave - fx.Int32(2)) * fx.Int32(8)
                    t21 = fp32_mm16_rows_vec(
                        OFF_AIF32 + 32 * A_STR + 32,
                        A_STR,
                        OFF_A + 32 * A_STR + 16,
                        A_STR,
                        rh,
                        4,
                    )
                    store_fp32_rows(OFF_AIF32 + 32 * A_STR + 16, A_STR, rh, 4, t21)
                elif wave < fx.Int32(6):
                    rh = (wave - fx.Int32(4)) * fx.Int32(8)
                    t20 = fp32_mm16_rows_vec(
                        OFF_A + 32 * A_STR + 0,
                        A_STR,
                        OFF_AIF32 + 0 * A_STR + 0,
                        A_STR,
                        rh,
                        4,
                    )
                    store_fp32_rows(OFF_T20, T20_STR, rh, 4, t20)

                barrier()

                # ---- Phase 3b2: Ai_10, Ai_21 ----
                if wave < fx.Int32(2):
                    rh = wave * fx.Int32(8)
                    ai10 = fp32_mm16_rows_vec(
                        OFF_AIF32 + 16 * A_STR + 0,
                        A_STR,
                        OFF_AIF32 + 0 * A_STR + 0,
                        A_STR,
                        rh,
                        4,
                        negate=True,
                    )
                    store_fp32_rows(OFF_AIF32 + 16 * A_STR + 0, A_STR, rh, 4, ai10)
                elif wave < fx.Int32(4):
                    rh = (wave - fx.Int32(2)) * fx.Int32(8)
                    ai21 = fp32_mm16_rows_vec(
                        OFF_AIF32 + 32 * A_STR + 16,
                        A_STR,
                        OFF_AIF32 + 16 * A_STR + 16,
                        A_STR,
                        rh,
                        4,
                        negate=True,
                    )
                    store_fp32_rows(OFF_AIF32 + 32 * A_STR + 16, A_STR, rh, 4, ai21)

                barrier()

                # ---- Phase 3c1: U20 = T20 + A21 @ Ai10 ----
                if wave < fx.Int32(4):
                    rh = wave * fx.Int32(4)
                    t20_base = fx.Int32(OFF_T20) + (rh + half) * fx.Int32(T20_STR) + cc
                    t20_c = [
                        lds_f32_rd(t20_base + fx.Int32(2 * j * T20_STR))
                        for j in range_constexpr(2)
                    ]
                    u20 = fp32_mm16_rows_vec(
                        OFF_A + 32 * A_STR + 16,
                        A_STR,
                        OFF_AIF32 + 16 * A_STR + 0,
                        A_STR,
                        rh,
                        2,
                        acc_init=t20_c,
                    )
                    store_fp32_rows(OFF_T20, T20_STR, rh, 2, u20)

                barrier()

                # ---- Phase 3c2: Ai20 = -D2 @ U20 ----
                if wave < fx.Int32(4):
                    rh = wave * fx.Int32(4)
                    ai20 = fp32_mm16_rows_vec(
                        OFF_AIF32 + 32 * A_STR + 32,
                        A_STR,
                        OFF_T20,
                        T20_STR,
                        rh,
                        2,
                        negate=True,
                    )
                    store_fp32_rows(OFF_AIF32 + 32 * A_STR + 0, A_STR, rh, 2, ai20)

                barrier()

                # ---- Phase 3d: Batched read -> pack BOTH Ai_U AND Ai_W -> batched
                # store ----
                c_pair_pk = lane & 7
                r_init_pk = lane >> 3
                if wave < fx.Int32(6):
                    src_b = (
                        fx.Int32(OFF_AIF32)
                        + kkt_rb * fx.Int32(16 * A_STR)
                        + kkt_cb * fx.Int32(16)
                        + r_init_pk * fx.Int32(A_STR)
                        + c_pair_pk * fx.Int32(2)
                    )
                    dst_u = (
                        fx.Int32(OFF_AI_U)
                        + kkt_rb * fx.Int32(16 * AI_STR)
                        + kkt_cb * fx.Int32(8)
                        + r_init_pk * fx.Int32(AI_STR)
                        + c_pair_pk
                    )
                    dst_w = dst_u + fx.Int32(Sc * AI_STR)
                    col_c0 = kkt_cb * fx.Int32(16) + c_pair_pk * fx.Int32(2)
                    sc0 = lds_f32_rd(fx.Int32(OFF_SC + 128) + col_c0)
                    sc1 = lds_f32_rd(fx.Int32(OFF_SC + 128) + col_c0 + fx.Int32(1))
                    v0s = [
                        lds_f32_rd(src_b + fx.Int32(it * 4 * A_STR))
                        for it in range_constexpr(4)
                    ]
                    v1s = [
                        lds_f32_rd(src_b + fx.Int32(it * 4 * A_STR + 1))
                        for it in range_constexpr(4)
                    ]
                    pu_s = [
                        _pack_f32_pair_rtne(v0s[it], v1s[it])
                        for it in range_constexpr(4)
                    ]
                    pw_s = [
                        _pack_f32_pair_rtne(v0s[it] * sc0, v1s[it] * sc1)
                        for it in range_constexpr(4)
                    ]
                    for it in range_constexpr(4):
                        smem[dst_u + fx.Int32(it * 4 * AI_STR)] = pu_s[it]
                        smem[dst_w + fx.Int32(it * 4 * AI_STR)] = pw_s[it]

                barrier()
                fx.rocdl.sched_barrier(0)

                # ---- Phase 4: ZERO-ALIASING WMMA W = Ai_W @ K^T AND U = Ai_U @
                # (beta*V)^T ----
                kb0 = load_tile_row(OFF_K + 0 * 128 * KT_STR, KT_STR, wave, fx.Int32(0))
                kb1 = load_tile_row(OFF_K + 1 * 128 * KT_STR, KT_STR, wave, fx.Int32(0))
                kb2 = load_tile_row(OFF_K + 2 * 128 * KT_STR, KT_STR, wave, fx.Int32(0))

                w0 = _wmma_bf16_16x16x16(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(0), fx.Int32(0)),
                    kb0,
                    zero_v8f,
                    IS_GFX12,
                )
                pw0 = pack_wmma_tile_bf16(w0)

                w1 = _wmma_bf16_16x16x16(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(1), fx.Int32(0)),
                    kb0,
                    zero_v8f,
                    IS_GFX12,
                )
                w1 = _wmma_bf16_16x16x16(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(1), fx.Int32(1)),
                    kb1,
                    w1,
                    IS_GFX12,
                )
                pw1 = pack_wmma_tile_bf16(w1)

                w2 = _wmma_bf16_16x16x16(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(2), fx.Int32(0)),
                    kb0,
                    zero_v8f,
                    IS_GFX12,
                )
                w2 = _wmma_bf16_16x16x16(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(2), fx.Int32(1)),
                    kb1,
                    w2,
                    IS_GFX12,
                )
                w2 = _wmma_bf16_16x16x16(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(2), fx.Int32(2)),
                    kb2,
                    w2,
                    IS_GFX12,
                )
                pw2 = pack_wmma_tile_bf16(w2)

                vb0 = load_tile_row(OFF_V + 0 * 64 * VT_STR, VT_STR, wv, fx.Int32(0))
                vb1 = load_tile_row(OFF_V + 1 * 64 * VT_STR, VT_STR, wv, fx.Int32(0))
                if wk == 0:
                    u0 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(0), fx.Int32(0)),
                        vb0,
                        zero_v8f,
                        IS_GFX12,
                    )
                    pu0 = pack_wmma_tile_bf16(u0)
                    u1 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(1), fx.Int32(0)),
                        vb0,
                        zero_v8f,
                        IS_GFX12,
                    )
                    u1 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(1), fx.Int32(1)),
                        vb1,
                        u1,
                        IS_GFX12,
                    )
                    pu1 = pack_wmma_tile_bf16(u1)
                    barrier()
                    write_packed_tile_lds(OFF_W, W_STR, 0, wave, pw0)
                    write_packed_tile_lds(OFF_W, W_STR, 1, wave, pw1)
                    write_packed_tile_lds(OFF_W, W_STR, 2, wave, pw2)
                    write_packed_tile_lds(OFF_V, V_STR, 0, wv, pu0)
                    write_packed_tile_lds(OFF_V, V_STR, 1, wv, pu1)
                else:
                    vb2 = load_tile_row(
                        OFF_V + 2 * 64 * VT_STR, VT_STR, wv, fx.Int32(0)
                    )
                    u2 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(2), fx.Int32(0)),
                        vb0,
                        zero_v8f,
                        IS_GFX12,
                    )
                    u2 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(2), fx.Int32(1)),
                        vb1,
                        u2,
                        IS_GFX12,
                    )
                    u2 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(2), fx.Int32(2)),
                        vb2,
                        u2,
                        IS_GFX12,
                    )
                    pu2 = pack_wmma_tile_bf16(u2)
                    barrier()
                    write_packed_tile_lds(OFF_W, W_STR, 0, wave, pw0)
                    write_packed_tile_lds(OFF_W, W_STR, 1, wave, pw1)
                    write_packed_tile_lds(OFF_W, W_STR, 2, wave, pw2)
                    write_packed_tile_lds(OFF_V, V_STR, 2, wv, pu2)

                barrier()
                fx.rocdl.sched_barrier(0)

                # ---- Phase 5: Prefetch next chunk + W@S^T + Q@S^T + LEAN V_new/O + S^T
                # ----
                has_nxt = (chunk_idx + fx.Int32(1)) < n_chunks
                nxt_idx = has_nxt.select(chunk_idx + fx.Int32(1), fx.Int32(0))
                nxt_regs = issue_chunk(nxt_idx)
                fx.rocdl.sched_barrier(0)

                ws0 = zero_v8f
                ws1 = zero_v8f
                ws2 = zero_v8f
                qs = zero_v8f
                for kt_l in range_constexpr(4):
                    kt_g = wk * fx.Int32(4) + fx.Int32(kt_l)
                    b_s = _acc_to_wmma_b(state[kt_l].load(), half, IS_GFX12)
                    ws0 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_W, W_STR, fx.Int32(0), kt_g),
                        b_s,
                        ws0,
                        IS_GFX12,
                    )
                    ws1 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_W, W_STR, fx.Int32(1), kt_g),
                        b_s,
                        ws1,
                        IS_GFX12,
                    )
                    ws2 = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_W, W_STR, fx.Int32(2), kt_g),
                        b_s,
                        ws2,
                        IS_GFX12,
                    )
                    qs = _wmma_bf16_16x16x16(
                        load_tile_row(OFF_Q, Q_STR, fx.Int32(0), kt_g),
                        b_s,
                        qs,
                        IS_GFX12,
                    )

                barrier()

                if wk == 1:
                    for rb, wv_vec in ((0, ws0), (1, ws1), (2, ws2), (3, qs)):
                        for j in range_constexpr(8):
                            lds_f32_wr(
                                red_row_base + fx.Int32((rb * 16 + j * ROW_STEP) * 16),
                                wv_vec[j],
                            )
                barrier()

                if wk == 0:
                    vn_all = []
                    o_intra = zero_v8f
                    ws_tuple = (ws0, ws1, ws2)
                    for rb in range_constexpr(3):
                        u_rb = [
                            smem[
                                u_row_base + fx.Int32((rb * 16 + j * ROW_STEP) * V_STR)
                            ]
                            for j in range_constexpr(8)
                        ]
                        wso_rb = [
                            lds_f32_rd(
                                red_row_base + fx.Int32((rb * 16 + j * ROW_STEP) * 16)
                            )
                            for j in range_constexpr(8)
                        ]
                        qk_rb = load_tile_row(OFF_QK, QK_STR, fx.Int32(0), fx.Int32(rb))
                        vn_s = []
                        for j in range_constexpr(8):
                            uw = u_rb[j]
                            uv = is_hi_cc.select(_bf16_hi_f32(uw), _bf16_lo_f32(uw))
                            vn_s.append(uv - (ws_tuple[rb][j] + wso_rb[j]))
                        vn_all.append(vn_s)
                        o_intra = _wmma_bf16_16x16x16(
                            qk_rb,
                            _acc_to_wmma_b(vn_s, half, IS_GFX12),
                            o_intra,
                            IS_GFX12,
                        )

                    qso_all = [
                        lds_f32_rd(red_row_base + fx.Int32((48 + j * ROW_STEP) * 16))
                        for j in range_constexpr(8)
                    ]
                    egq_all = [
                        lds_f32_rd(sc16_base + fx.Int32(j * ROW_STEP))
                        for j in range_constexpr(8)
                    ]
                    o_packed = []
                    for j in range_constexpr(8):
                        out_val = (
                            (qs[j] + qso_all[j]) * egq_all[j] + o_intra[j]
                        ) * fx.Float32(SCALE)
                        bm = _f32_to_bf16_u16_rtne(out_val)
                        bo = bm.shuffle_xor(1, 32)
                        o_packed.append(bm | (bo << 16))

                    s_o = smem
                    for rb in range_constexpr(3):
                        for j in range_constexpr(8):
                            lds_f32_wr(
                                red_row_base + fx.Int32((rb * 16 + j * ROW_STEP) * 16),
                                vn_all[rb][j],
                            )
                    if is_even_cc:
                        for j in range_constexpr(8):
                            s_o[o_row_base + fx.Int32(j * ROW_STEP * O_STR)] = o_packed[
                                j
                            ]

                barrier()

                # Blast O[16, 64] to global RIGHT HERE (overlaps with S^T update)
                if tid < fx.Int32(128):
                    o_tok = tid >> 3
                    o_c4 = tid & 7
                    if o_tok < lc:
                        ob = (
                            fx.Int32(OFF_O_STG)
                            + o_tok * fx.Int32(O_STR)
                            + o_c4 * fx.Int32(4)
                        )
                        ov4 = fx.Vector.from_elements(
                            [smem[ob + fx.Int32(j)] for j in range_constexpr(4)],
                            fx.Int32,
                        )
                        g_otok = bos + c0 + o_tok
                        _store_raw_v4i32(
                            op,
                            (g_otok * so_t + h * fx.Int32(64) + o_c4 * fx.Int32(8))
                            * fx.Int32(2),
                            ov4,
                            0,
                            STORE_AUX,
                        )

                # Update FP32 state S^T (12 WMMAs/wave)
                exp_glast = lds_f32_rd(OFF_SC + 224)
                for kt_l in range_constexpr(4):
                    s_old = state[kt_l].load()
                    state[kt_l].store(
                        fx.Vector.from_elements(
                            [s_old[j] * exp_glast for j in range_constexpr(8)],
                            fx.Float32,
                        )
                    )

                for st in range_constexpr(3):
                    vn_rd = [
                        lds_f32_rd(
                            red_row_base + fx.Int32((st * 16 + j * ROW_STEP) * 16)
                        )
                        for j in range_constexpr(8)
                    ]
                    dg_rd = [
                        lds_f32_rd(sc32_base + fx.Int32(st * 16 + j * ROW_STEP))
                        for j in range_constexpr(8)
                    ]
                    vdec = [vn_rd[j] * dg_rd[j] for j in range_constexpr(8)]
                    b_vd = _acc_to_wmma_b(vdec, half, IS_GFX12)
                    kt_st_base = OFF_K + st * 128 * KT_STR
                    for kt_l in range_constexpr(4):
                        kt_g = wk * fx.Int32(4) + fx.Int32(kt_l)
                        kt_a = load_tile_row(kt_st_base, KT_STR, kt_g, fx.Int32(0))
                        state[kt_l].store(
                            _wmma_bf16_16x16x16(
                                kt_a, b_vd, state[kt_l].load(), IS_GFX12
                            )
                        )

                barrier()

                if has_nxt:
                    rem_n = seq_len - (chunk_idx + fx.Int32(1)) * fx.Int32(C)
                    lc_n = (rem_n < fx.Int32(C)).select(rem_n, fx.Int32(C))
                    norm_and_store_lds(nxt_regs, lc_n, lc_n * fx.Int32(3))
                    barrier()

        # Final FP32 state store
        for kt_l in range_constexpr(4):
            s_fin = state[kt_l].load()
            if const_expr(IS_GFX12):
                v_lo = fx.Vector.from_elements(
                    [s_fin[i].bitcast(fx.Int32) for i in range_constexpr(4)], fx.Int32
                )
                v_hi = fx.Vector.from_elements(
                    [s_fin[i + 4].bitcast(fx.Int32) for i in range_constexpr(4)],
                    fx.Int32,
                )
                _store_raw_v4i32(htp, h_base_bytes, v_lo, (kt_l * 16) * 4, 0)
                _store_raw_v4i32(htp, h_base_bytes, v_hi, (kt_l * 16 + 4) * 4, 0)
            else:
                for j in range_constexpr(8):
                    _store_raw_f32_soff(
                        htp, h_base_bytes, s_fin[j], (kt_l * 16 + 2 * j) * 4, 0
                    )

    @flyc.jit
    def go(
        q_t: fx.Tensor,
        k_t: fx.Tensor,
        v_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        h0_t: fx.Tensor,
        o_t: fx.Tensor,
        ht_t: fx.Tensor,
        cu_t: fx.Tensor,
        sq_t: fx.Int32,
        sq_h: fx.Int32,
        sk_t: fx.Int32,
        sk_h: fx.Int32,
        sv_t: fx.Int32,
        sv_h: fx.Int32,
        sg_t: fx.Int32,
        sb_t: fx.Int32,
        sb_h: fx.Int32,
        so_t: fx.Int32,
        num_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gdp_prefill_8wave_rdna(
            q_t,
            k_t,
            v_t,
            g_t,
            beta_t,
            h0_t,
            o_t,
            ht_t,
            cu_t,
            sq_t,
            sq_h,
            sk_t,
            sk_h,
            sv_t,
            sv_h,
            sg_t,
            sb_t,
            sb_h,
            so_t,
        ).launch(grid=(num_blocks,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def _flat_span_view(t: torch.Tensor) -> torch.Tensor:
    """Always return a 1D view covering the full strided span so FlyDSL's cached
    C-ABI always receives ndim=1 tensors and raw buffer descriptors never clamp."""
    if t.is_contiguous():
        return t.view(-1)
    span = 1 + sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()) if sz > 0)
    return t.as_strided((span,), (1,))


def gdp_prefill_flydsl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads, updates, value_dim = v.shape
    key_dim = k.shape[-1]
    assert key_dim == 128 and value_dim == 64 and updates == 3
    if not tokens:
        return q.new_empty(0, heads, value_dim), initial_state.float().clone()
    is_g12 = is_target_gfx12()
    g_f32 = g if g.dtype == torch.float32 else g.float()
    beta_f32 = beta if beta.dtype == torch.float32 else beta.float()
    h0_f32 = (
        initial_state
        if (initial_state.dtype == torch.float32 and initial_state.is_contiguous())
        else initial_state.float().contiguous()
    )
    cu_i32 = (
        cu_seqlens
        if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous())
        else cu_seqlens.to(torch.int32).contiguous()
    )
    N = cu_i32.numel() - 1
    out = q.new_empty(tokens, heads, value_dim)
    final_state = torch.empty(
        (N, heads, value_dim, key_dim), device=q.device, dtype=torch.float32
    )
    launcher = _build_gdp_prefill(heads, key_dim, value_dim, updates, is_g12)
    launcher(
        _flat_span_view(q),
        _flat_span_view(k),
        _flat_span_view(v),
        _flat_span_view(g_f32),
        _flat_span_view(beta_f32),
        h0_f32,
        out,
        final_state,
        cu_i32,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        g_f32.stride(0),
        beta_f32.stride(0),
        beta_f32.stride(1),
        out.stride(0),
        N * heads,
        torch.cuda.current_stream(q.device),
    )
    return out, final_state
