# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused 8-wave FlyDSL chunked Gated DeltaProduct (GDP, U=3) prefill kernel for gfx1151.

Native Householder-product (U=3) chunked prefill kernel with C=16 tokens (Sc=48
steps = 3x16 WMMA tiles) per chunk, eliminating 3x Q/O expansion, keeping all
chunk temporaries (W, U, A, Ai, QK, V_new) in 56.5 KB LDS (2 WGs/WGP in 128 KB)
and the FP32 recurrent state S^T (128x64) in 32 FP32 VGPRs/thread across all
chunks with 0 bytes of scratch spill.

Supports arbitrary non-contiguous views (e.g., mixed_conv splits from gdp.py)
and contiguous tensors directly, varlen packed batches, and empty sequences.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.logger import init_logger
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

logger = init_logger(__name__)

_LOG2E = math.log2(math.e)
_HI16_MASK = 0xFFFF0000 - (1 << 32)
_NT_STORE_AUX = 6  # gfx11 slc | dlc (on gfx1201, switch to 1 = TH_STORE_NT)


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


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v4i32 = ir.VectorType.get([4], i32)
    res = llvm.call_intrinsic(
        v4i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(imm_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Int32)


def _store_raw_v4i32(ptr, voff_bytes, val_v4i32, aux=_NT_STORE_AUX):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [
            val_v4i32.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(0).ir_value(),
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
    """raw_ptr_buffer_load with constant byte offset in soffset (0 extra VGPRs!)."""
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
    """raw_ptr_buffer_store with constant byte offset in soffset (0 extra VGPRs!)."""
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


def _wmma_bf16_gfx11(a, b, c):
    ty = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def _acc_to_wmma_b_gfx11(vals_8f32, half):
    p = [
        _pack_f32_pair_rtne(vals_8f32[2 * i], vals_8f32[2 * i + 1])
        for i in range_constexpr(4)
    ]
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


def _exp2_mul_triton(x, c):
    """Match Triton exp2 including the denormal range."""
    xc = fx.Float32(x) * fx.Float32(c)
    need = xc < fx.Float32(-126.0)
    a = _fma(x, fx.Float32(c), need.select(fx.Float32(64.0), fx.Float32(0.0)))
    e = fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type, "llvm.amdgcn.exp2.f32", [a.ir_value()], [], []
        )
    )
    sh = need.select(fx.Int32(-64), fx.Int32(0))
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.ldexp.f32.i32",
            [e.ir_value(), sh.ir_value()],
            [],
            [],
        )
    )


def _silu_conv_triton(acc):
    """Exact Triton _causal_conv1d_fwd_kernel SiLU: acc / (1 + tl.exp(-acc))."""
    e = _exp2_mul_triton(acc, -_LOG2E)
    return fx.Float32(acc) / (fx.Float32(1.0) + e)


def _bf16_mul_as_f32(a, b):
    # gfx1151 truncates BF16 products before FP32 accumulation.
    u = (fx.Float32(a) * fx.Float32(b)).bitcast(fx.Int32)
    return (u & fx.Int32(_HI16_MASK)).bitcast(fx.Float32)


def _raw_load_u16_bits(ptr, elem_off, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i16 = ir.IntegerType.get_signless(16)
    res = llvm.call_intrinsic(
        i16,
        "llvm.amdgcn.raw.ptr.buffer.load.i16",
        [
            rsrc,
            (fx.Int32(elem_off) * fx.Int32(2)).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(arith.extui(fx.Int32.ir_type, res))


def _store_raw_u16_bits(ptr, elem_off, u16_i32, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i16 = ir.IntegerType.get_signless(16)
    v16 = arith.trunci(i16, fx.Int32(u16_i32).ir_value())
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i16",
        [
            v16,
            rsrc,
            (fx.Int32(elem_off) * fx.Int32(2)).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


@functools.cache
def _build_gdp_prefill_gfx11(H: int, K: int, V: int, U: int, FUSE_CONV: bool = False):
    assert K == 128 and V == 64 and U == 3
    C = 16
    Sc = 48
    WAVES = 8
    THREADS = WAVES * 32  # 256
    SCALE = float(K**-0.5)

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

    # Total LDS = 57,856 B (56.5 KB <= 64 KB/WG, 2 WGs/WGP in 128 KB!)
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

    if FUSE_CONV:
        # Place Q, V and the gates before one contiguous scratch area.
        # The convolution window aliases W, A and QK before the GDP steps.
        OFF_Q = SZ_K
        OFF_V = OFF_Q + SZ_Q
        OFF_SC = OFF_V + SZ_V
        OFF_W = OFF_SC + SZ_SC
        OFF_A = OFF_W + SZ_W
        OFF_QK = OFF_A + SZ_A
        OFF_WIN_K = OFF_W
        OFF_WIN_Q = OFF_WIN_K + 19 * 192
        OFF_WIN_V = OFF_WIN_Q + 19 * 64
        OFF_HALO_Q = OFF_WIN_V + 19 * 96
        OFF_HALO_K = OFF_HALO_Q + 3 * 64
        OFF_HALO_V = OFF_HALO_K + 3 * 192
        TOTAL_LDS_DW = OFF_HALO_V + 3 * 96

    OFF_AIF32 = OFF_W
    OFF_T20 = OFF_W + Sc * A_STR
    OFF_RED = OFF_W
    OFF_AI_U = OFF_A
    OFF_AI_W = OFF_A + Sc * AI_STR
    # Keep fused output staging clear of all four 64 x 16 reductions.
    OFF_O_STG = OFF_RED + 4096 if FUSE_CONV else OFF_A

    name = "gdp_conv_8wave_gfx11" if FUSE_CONV else "gdp_prefill_8wave_gfx11"

    @flyc.kernel(name=name)
    def gdp_prefill_8wave_gfx11(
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
        cw_t: fx.Tensor,
        cs_t: fx.Tensor,
        slots_t: fx.Tensor,
        hi_t: fx.Tensor,
        ssm_stride: fx.Int64,
        scs_seq: fx.Int64,
        scs_dim: fx.Int32,
        scs_tok: fx.Int32,
        cs_slot_span: fx.Int32,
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

        # ---- State S^T in registers: 32 FP32 VGPRs/thread, 1 base VGPR + soffset! ----
        state = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(4)]
        if const_expr(FUSE_CONV):
            slotsp = fx.get_iter(fx.rocdl.make_buffer_tensor(slots_t))
            hip = fx.get_iter(fx.rocdl.make_buffer_tensor(hi_t))
            slot = fx.rocdl.s_buffer_load(slotsp, seq)
            has_init = fx.rocdl.s_buffer_load(hip, seq) != fx.Int32(0)
            active = (seq_len > fx.Int32(0)) & (slot != fx.Int32(0))
            n_chunks = active.select(n_chunks, fx.Int32(0))
            # Rebase each slot with a wide address before using buffer loads.
            ssm_view = fx.make_view(
                fx.get_iter(h0_t) + fx.Int64(slot) * ssm_stride,
                fx.make_layout(H * V * K, 1),
            )
            ssm_ptr = fx.get_iter(fx.rocdl.make_buffer_tensor(ssm_view, max_size=False))
            h_state_base = h * fx.Int32(V * K)
        else:
            h_state_base = (seq * fx.Int32(H) + h) * fx.Int32(V * K)
        v_mine = wv * fx.Int32(16) + cc
        k_half_base = wk * fx.Int32(64)
        h_base_bytes = (
            h_state_base + v_mine * fx.Int32(K) + k_half_base + half
        ) * fx.Int32(4)

        def load_state(ptr):
            for kt_l in range_constexpr(4):
                vals = [
                    _raw_load_f32_soff(ptr, h_base_bytes, (kt_l * 16 + 2 * j) * 4, 0)
                    for j in range_constexpr(8)
                ]
                state[kt_l].store(fx.Vector.from_elements(vals, fx.Float32))

        if const_expr(FUSE_CONV):
            if has_init:
                load_state(ssm_ptr)
            else:
                for kt_l in range_constexpr(4):
                    state[kt_l].store(
                        fx.Vector.from_elements(
                            [fx.Float32(0.0) for _ in range_constexpr(8)], fx.Float32
                        )
                    )
        else:
            load_state(h0p)

        def load_tile_row(base_off, stride_dw, row_tile, k_tile):
            off = (
                base_off
                + (row_tile * fx.Int32(16) + cc) * fx.Int32(stride_dw)
                + k_tile * fx.Int32(8)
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
                + half * fx.Int32(dst_str)
                + col_dw
            )
            if is_even_cc:
                for j in range_constexpr(8):
                    s[base + fx.Int32(2 * j * dst_str)] = packed_8dw[j]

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

        # Precompute 1-VGPR constant-offset LDS base pointers for Phase 5!
        red_row_base = (
            fx.Int32(OFF_RED) + wv * fx.Int32(64 * 16) + half * fx.Int32(16) + cc
        )
        u_row_base = fx.Int32(OFF_V) + half * fx.Int32(V_STR) + v_col_dw_u
        o_row_base = fx.Int32(OFF_O_STG) + half * fx.Int32(O_STR) + v_col_dw_u
        sc16_base = fx.Int32(OFF_SC + 16) + half
        sc32_base = fx.Int32(OFF_SC + 32) + half

        zero_v4 = fx.Vector.from_elements(
            [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
        )
        zero_v8f = fx.Vector.from_elements(
            [fx.Float32(0.0) for _ in range_constexpr(8)], fx.Float32
        )

        if const_expr(FUSE_CONV):
            q_ch0 = h * fx.Int32(K)
            k_ch0 = fx.Int32(H * K) + h * fx.Int32(U * K)
            v_ch0 = fx.Int32(H * K * (1 + U)) + h * fx.Int32(U * V)
            v4i32_ty = fx.Vector.make_type(4, fx.Int32)
            if active:
                cs_view_init = fx.make_view(
                    fx.get_iter(cs_t) + fx.Int64(slot) * scs_seq,
                    fx.make_layout(cs_slot_span, 1),
                )
                csp_init = fx.get_iter(
                    fx.rocdl.make_buffer_tensor(cs_view_init, max_size=False)
                )

                def load_cs_pair(ch_even, t_idx):
                    res = fx.Int32(0)
                    if has_init:
                        lo = _raw_load_u16_bits(
                            csp_init, ch_even * scs_dim + t_idx * scs_tok
                        )
                        hi = _raw_load_u16_bits(
                            csp_init,
                            (ch_even + fx.Int32(1)) * scs_dim + t_idx * scs_tok,
                        )
                        res = lo | (hi << 16)
                    return res

                if tid < fx.Int32(192):
                    tq = tid >> 6
                    dq = tid & 63
                    smem[fx.Int32(OFF_HALO_Q) + tid] = load_cs_pair(
                        q_ch0 + dq * fx.Int32(2), tq
                    )
                for it in range_constexpr(3):
                    idx = fx.Int32(it * 256) + tid
                    if idx < fx.Int32(576):
                        tk = idx // fx.Int32(192)
                        dk = idx % fx.Int32(192)
                        smem[fx.Int32(OFF_HALO_K) + idx] = load_cs_pair(
                            k_ch0 + dk * fx.Int32(2), tk
                        )
                for it in range_constexpr(2):
                    idx = fx.Int32(it * 256) + tid
                    if idx < fx.Int32(288):
                        tv = idx // fx.Int32(96)
                        dv = idx % fx.Int32(96)
                        smem[fx.Int32(OFF_HALO_V) + idx] = load_cs_pair(
                            v_ch0 + dv * fx.Int32(2), tv
                        )

            barrier()

        def conv4_v4i32(cwp_loc, x0, x1, x2, x3, ch_base):
            w_bytes = ch_base * fx.Int32(8)
            out_dws = []
            for j in range_constexpr(4):
                wj = _raw_load_v4i32(cwp_loc, w_bytes, j * 16, 0)
                p0 = _bf16_mul_as_f32(_bf16_lo_f32(x0[j]), _bf16_lo_f32(wj[0]))
                p1 = _bf16_mul_as_f32(_bf16_lo_f32(x1[j]), _bf16_hi_f32(wj[0]))
                p2 = _bf16_mul_as_f32(_bf16_lo_f32(x2[j]), _bf16_lo_f32(wj[1]))
                p3 = _bf16_mul_as_f32(_bf16_lo_f32(x3[j]), _bf16_hi_f32(wj[1]))
                acc0 = (((fx.Float32(0.0) + p0) + p1) + p2) + p3
                y0 = _silu_conv_triton(acc0)
                q0 = _bf16_mul_as_f32(_bf16_hi_f32(x0[j]), _bf16_lo_f32(wj[2]))
                q1 = _bf16_mul_as_f32(_bf16_hi_f32(x1[j]), _bf16_hi_f32(wj[2]))
                q2 = _bf16_mul_as_f32(_bf16_hi_f32(x2[j]), _bf16_lo_f32(wj[3]))
                q3 = _bf16_mul_as_f32(_bf16_hi_f32(x3[j]), _bf16_hi_f32(wj[3]))
                acc1 = (((fx.Float32(0.0) + q0) + q1) + q2) + q3
                y1 = _silu_conv_triton(acc1)
                out_dws.append(_pack_f32_pair_rtne(y0, y1))
            return fx.Vector.from_elements(out_dws, fx.Int32)

        def store_gates(g_val, b_val, lc_cur):
            s_loc = smem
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

        def copy_history(start, restore):
            # Three BF16 rows per head, copied a vector at a time.
            def copy_rows(window, history, width):
                if tid < fx.Int32(3 * width // 4):
                    hp = smem_ptr + (fx.Int32(history) + tid * fx.Int32(4))
                    wp = smem_ptr + (
                        fx.Int32(window) + start * fx.Int32(width) + tid * fx.Int32(4)
                    )
                    if const_expr(restore):
                        fx.ptr_store(fx.ptr_load(hp, result_type=v4i32_ty), wp)
                    else:
                        fx.ptr_store(fx.ptr_load(wp, result_type=v4i32_ty), hp)

            copy_rows(OFF_WIN_Q, OFF_HALO_Q, 64)
            copy_rows(OFF_WIN_K, OFF_HALO_K, 192)
            copy_rows(OFF_WIN_V, OFF_HALO_V, 96)

        def stage_raw_to_lds(regs, lc_cur):
            k_r, q_r, v_r0, v_r1, g_val, b_val = regs
            kl = tid & 15
            kr0 = tid >> 4
            vl = tid & 7
            vr0 = tid >> 3
            v0_tok = vr0 & 15
            v0_u = vr0 >> 4

            fx.ptr_store(
                q_r,
                smem_ptr
                + (
                    fx.Int32(OFF_WIN_Q + 3 * 64) + kr0 * fx.Int32(64) + kl * fx.Int32(4)
                ),
            )
            for u in range_constexpr(3):
                fx.ptr_store(
                    k_r[u],
                    smem_ptr
                    + (
                        fx.Int32(OFF_WIN_K + 3 * 192 + u * 64)
                        + kr0 * fx.Int32(192)
                        + kl * fx.Int32(4)
                    ),
                )
            fx.ptr_store(
                v_r0,
                smem_ptr
                + (
                    fx.Int32(OFF_WIN_V + 3 * 96)
                    + v0_tok * fx.Int32(96)
                    + v0_u * fx.Int32(32)
                    + vl * fx.Int32(4)
                ),
            )
            if tid < fx.Int32(128):
                fx.ptr_store(
                    v_r1,
                    smem_ptr
                    + (
                        fx.Int32(OFF_WIN_V + 3 * 96 + 64)
                        + v0_tok * fx.Int32(96)
                        + vl * fx.Int32(4)
                    ),
                )

            copy_history(fx.Int32(0), True)
            store_gates(g_val, b_val, lc_cur)

        def issue_chunk(c_idx):
            c0_p = c_idx * fx.Int32(C)
            rem_p = seq_len - c0_p
            lc_p = (rem_p < fx.Int32(C)).select(rem_p, fx.Int32(C))
            lsc_p = lc_p * fx.Int32(3)

            kl = tid & 15
            kr0 = tid >> 4
            vl = tid & 7
            vr0 = tid >> 3
            if const_expr(FUSE_CONV):
                v0_tok = vr0 & 15
                v0_u = vr0 >> 4

                vq = kr0 < lc_p
                gq_tok = bos + c0_p + vq.select(kr0, fx.Int32(0))
                row_base_q = gq_tok * sq_t
                q_r = _raw_load_v4i32(
                    qp, (row_base_q + q_ch0 + kl * fx.Int32(8)) * fx.Int32(2), 0, 0
                )
                k_r = [
                    _raw_load_v4i32(
                        qp,
                        (row_base_q + k_ch0 + fx.Int32(u * 128) + kl * fx.Int32(8))
                        * fx.Int32(2),
                        0,
                        0,
                    )
                    for u in range_constexpr(3)
                ]

                v0_val = v0_tok < lc_p
                gv0_tok = bos + c0_p + v0_val.select(v0_tok, fx.Int32(0))
                row_base_v = gv0_tok * sq_t
                v_r0 = _raw_load_v4i32(
                    qp,
                    (row_base_v + v_ch0 + v0_u * fx.Int32(64) + vl * fx.Int32(8))
                    * fx.Int32(2),
                    0,
                    0,
                )
                v1_off = (
                    row_base_v + v_ch0 + fx.Int32(128) + vl * fx.Int32(8)
                ) * fx.Int32(2)
                v_r1 = _raw_load_v4i32(qp, v1_off, 0, 0)

            else:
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
                    qp,
                    (gq_tok * sq_t + h * sq_h + kl * fx.Int32(8)) * fx.Int32(2),
                    0,
                    0,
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
            store_gates(g_val, b_val, lc_cur)

        def compute_qk_tile(st_tile, lc_cur, lsc_cur):
            s_qk = smem
            qk_acc = zero_v8f
            for kt in range_constexpr(8):
                qk_acc = _wmma_bf16_gfx11(
                    load_tile_row(OFF_Q, Q_STR, fx.Int32(0), fx.Int32(kt)),
                    load_tile_row(OFF_K, K_STR, st_tile, fx.Int32(kt)),
                    qk_acc,
                )
            k_step = st_tile * fx.Int32(16) + cc
            g_k = lds_f32_rd(OFF_SC + 176 + k_step)
            sc0_base = fx.Int32(OFF_SC) + half
            g_q_list = [
                lds_f32_rd(sc0_base + fx.Int32(2 * j)) for j in range_constexpr(8)
            ]
            packed_qk = []
            for j in range_constexpr(8):
                q_tok = fx.Int32(2 * j) + half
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
                + half * fx.Int32(QK_STR)
                + st_tile * fx.Int32(8)
                + (cc >> 1)
            )
            if is_even_cc:
                for j in range_constexpr(8):
                    s_qk[qk_row_base + fx.Int32(2 * j * QK_STR)] = packed_qk[j]

        if n_chunks > fx.Int32(0):
            lc0 = (seq_len < fx.Int32(C)).select(seq_len, fx.Int32(C))
            if const_expr(FUSE_CONV):
                stage_raw_to_lds(issue_chunk(fx.Int32(0)), lc0)
            else:
                norm_and_store_lds(issue_chunk(fx.Int32(0)), lc0, lc0 * fx.Int32(3))
            barrier()

            # ======================== MAIN CHUNK LOOP ========================
            for chunk_idx in range(n_chunks):
                c0 = chunk_idx * fx.Int32(C)
                rem = seq_len - c0
                lc = (rem < fx.Int32(C)).select(rem, fx.Int32(C))
                lsc = lc * fx.Int32(3)

                if const_expr(FUSE_CONV):
                    cwp_loc = fx.get_iter(fx.rocdl.make_buffer_tensor(cw_t))
                    kl_c = tid & 15
                    kr0_c = tid >> 4
                    vl_c = tid & 7
                    vr0_c = tid >> 3
                    v0_tok_c = vr0_c & 15
                    v0_u_c = vr0_c >> 4

                    for qk_i in range(fx.Int32(4)):
                        is_q = fx.Int32(qk_i) == fx.Int32(0)
                        u_k = qk_i - fx.Int32(1)
                        win_str_qk = is_q.select(fx.Int32(64), fx.Int32(192))
                        win_base_qk = is_q.select(
                            fx.Int32(OFF_WIN_Q)
                            + kr0_c * fx.Int32(64)
                            + kl_c * fx.Int32(4),
                            fx.Int32(OFF_WIN_K)
                            + kr0_c * fx.Int32(192)
                            + u_k * fx.Int32(64)
                            + kl_c * fx.Int32(4),
                        )
                        qk_p = smem_ptr + win_base_qk
                        t0 = fx.ptr_load(qk_p, result_type=v4i32_ty)
                        t1 = fx.ptr_load(qk_p + win_str_qk, result_type=v4i32_ty)
                        t2 = fx.ptr_load(
                            qk_p + win_str_qk * fx.Int32(2), result_type=v4i32_ty
                        )
                        t3 = fx.ptr_load(
                            qk_p + win_str_qk * fx.Int32(3), result_type=v4i32_ty
                        )
                        ch_qk = is_q.select(
                            q_ch0 + kl_c * fx.Int32(8),
                            k_ch0 + u_k * fx.Int32(128) + kl_c * fx.Int32(8),
                        )
                        qk_conv = conv4_v4i32(cwp_loc, t0, t1, t2, t3, ch_qk)
                        sr_qk = is_q.select(kr0_c, kr0_c * fx.Int32(3) + u_k)
                        lim_qk = is_q.select(lc, lsc)
                        norm_qk = (sr_qk < lim_qk).select(
                            _l2norm_v4i32_row128(qk_conv), zero_v4
                        )
                        dst_qk = is_q.select(
                            fx.Int32(OFF_Q)
                            + kr0_c * fx.Int32(Q_STR)
                            + kl_c * fx.Int32(4),
                            fx.Int32(OFF_K)
                            + sr_qk * fx.Int32(K_STR)
                            + kl_c * fx.Int32(4),
                        )
                        fx.ptr_store(norm_qk, smem_ptr + dst_qk)

                    n_v_it = (tid < fx.Int32(128)).select(fx.Int32(2), fx.Int32(1))
                    for vi in range(n_v_it):
                        u_v = (fx.Int32(vi) == fx.Int32(0)).select(v0_u_c, fx.Int32(2))
                        vc_v = u_v * fx.Int32(32) + vl_c * fx.Int32(4)
                        v_win_p = smem_ptr + (
                            fx.Int32(OFF_WIN_V) + v0_tok_c * fx.Int32(96) + vc_v
                        )
                        vt0 = fx.ptr_load(v_win_p, result_type=v4i32_ty)
                        vt1 = fx.ptr_load(v_win_p + fx.Int32(96), result_type=v4i32_ty)
                        vt2 = fx.ptr_load(v_win_p + fx.Int32(192), result_type=v4i32_ty)
                        vt3 = fx.ptr_load(v_win_p + fx.Int32(288), result_type=v4i32_ty)
                        v_conv = conv4_v4i32(
                            cwp_loc,
                            vt0,
                            vt1,
                            vt2,
                            vt3,
                            v_ch0 + u_v * fx.Int32(64) + vl_c * fx.Int32(8),
                        )
                        sr_v = v0_tok_c * fx.Int32(3) + u_v
                        fx.ptr_store(
                            (sr_v < lsc).select(v_conv, zero_v4),
                            smem_ptr
                            + (
                                fx.Int32(OFF_V)
                                + sr_v * fx.Int32(V_STR)
                                + vl_c * fx.Int32(4)
                            ),
                        )

                    copy_history(lc, False)
                    barrier()

                if tid < fx.Int32(Sc):
                    bv = lds_f32_rd(OFF_SC + 80 + tid)
                    eg = lds_f32_rd(OFF_SC + 16 + _div3_u(tid))
                    lds_f32_wr(OFF_SC + 128 + tid, bv * eg)

                # ---- Phase 2: K@K^T (waves 0..5) + Q@K^T[0..1] (waves 6..7) ----
                if wave < fx.Int32(6):
                    acc = zero_v8f
                    for kt in range_constexpr(8):
                        acc = _wmma_bf16_gfx11(
                            load_tile_row(OFF_K, K_STR, kkt_rb, fx.Int32(kt)),
                            load_tile_row(OFF_K, K_STR, kkt_cb, fx.Int32(kt)),
                            acc,
                        )
                    c_idx = kkt_cb * fx.Int32(16) + cc
                    rb_base_r = kkt_rb * fx.Int32(16) + half
                    g_c = lds_f32_rd(OFF_SC + 176 + c_idx)
                    g_r_list = [
                        lds_f32_rd(fx.Int32(OFF_SC + 176) + rb_base_r + fx.Int32(2 * j))
                        for j in range_constexpr(8)
                    ]
                    b_r_list = [
                        lds_f32_rd(fx.Int32(OFF_SC + 80) + rb_base_r + fx.Int32(2 * j))
                        for j in range_constexpr(8)
                    ]
                    out_a = []
                    for j in range_constexpr(8):
                        r_idx = rb_base_r + fx.Int32(2 * j)
                        val = acc[j] * _exp_f32(g_r_list[j] - g_c) * b_r_list[j]
                        m_ok = (
                            kkt_is_diag.select(r_idx > c_idx, fx.Boolean(True))
                            & (r_idx < lsc)
                            & (c_idx < lsc)
                        )
                        out_a.append(m_ok.select(val, fx.Float32(0.0)))
                    a_dst_base = fx.Int32(OFF_A) + rb_base_r * fx.Int32(A_STR) + c_idx
                    for j in range_constexpr(8):
                        lds_f32_wr(a_dst_base + fx.Int32(2 * j * A_STR), out_a[j])
                else:
                    compute_qk_tile(wave - fx.Int32(6), lc, lsc)

                barrier()

                # Phase 3a. Invert 16x16 tiles on waves 0..2 and form QK[2] on wave 3.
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

                # Transpose K and beta*V in place in LDS.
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

                # Phase 3d. Pack Ai_U and Ai_W before the batched stores.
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

                # Phase 4. WMMA W = Ai_W @ K^T and U = Ai_U @ (beta*V)^T.
                kb0 = load_tile_row(OFF_K + 0 * 128 * KT_STR, KT_STR, wave, fx.Int32(0))
                kb1 = load_tile_row(OFF_K + 1 * 128 * KT_STR, KT_STR, wave, fx.Int32(0))
                kb2 = load_tile_row(OFF_K + 2 * 128 * KT_STR, KT_STR, wave, fx.Int32(0))

                w0 = _wmma_bf16_gfx11(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(0), fx.Int32(0)),
                    kb0,
                    zero_v8f,
                )
                pw0 = pack_wmma_tile_bf16(w0)

                w1 = _wmma_bf16_gfx11(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(1), fx.Int32(0)),
                    kb0,
                    zero_v8f,
                )
                w1 = _wmma_bf16_gfx11(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(1), fx.Int32(1)), kb1, w1
                )
                pw1 = pack_wmma_tile_bf16(w1)

                w2 = _wmma_bf16_gfx11(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(2), fx.Int32(0)),
                    kb0,
                    zero_v8f,
                )
                w2 = _wmma_bf16_gfx11(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(2), fx.Int32(1)), kb1, w2
                )
                w2 = _wmma_bf16_gfx11(
                    load_tile_row(OFF_AI_W, AI_STR, fx.Int32(2), fx.Int32(2)), kb2, w2
                )
                pw2 = pack_wmma_tile_bf16(w2)

                vb0 = load_tile_row(OFF_V + 0 * 64 * VT_STR, VT_STR, wv, fx.Int32(0))
                vb1 = load_tile_row(OFF_V + 1 * 64 * VT_STR, VT_STR, wv, fx.Int32(0))
                if wk == 0:
                    u0 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(0), fx.Int32(0)),
                        vb0,
                        zero_v8f,
                    )
                    pu0 = pack_wmma_tile_bf16(u0)
                    u1 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(1), fx.Int32(0)),
                        vb0,
                        zero_v8f,
                    )
                    u1 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(1), fx.Int32(1)),
                        vb1,
                        u1,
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
                    u2 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(2), fx.Int32(0)),
                        vb0,
                        zero_v8f,
                    )
                    u2 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(2), fx.Int32(1)),
                        vb1,
                        u2,
                    )
                    u2 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_AI_U, AI_STR, fx.Int32(2), fx.Int32(2)),
                        vb2,
                        u2,
                    )
                    pu2 = pack_wmma_tile_bf16(u2)
                    barrier()
                    write_packed_tile_lds(OFF_W, W_STR, 0, wave, pw0)
                    write_packed_tile_lds(OFF_W, W_STR, 1, wave, pw1)
                    write_packed_tile_lds(OFF_W, W_STR, 2, wave, pw2)
                    write_packed_tile_lds(OFF_V, V_STR, 2, wv, pu2)

                barrier()
                fx.rocdl.sched_barrier(0)

                # Phase 5. Prefetch next chunk and compute V_new, O, S^T.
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
                    b_s = _acc_to_wmma_b_gfx11(state[kt_l].load(), half)
                    ws0 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_W, W_STR, fx.Int32(0), kt_g), b_s, ws0
                    )
                    ws1 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_W, W_STR, fx.Int32(1), kt_g), b_s, ws1
                    )
                    ws2 = _wmma_bf16_gfx11(
                        load_tile_row(OFF_W, W_STR, fx.Int32(2), kt_g), b_s, ws2
                    )
                    qs = _wmma_bf16_gfx11(
                        load_tile_row(OFF_Q, Q_STR, fx.Int32(0), kt_g), b_s, qs
                    )

                barrier()

                if wk == 1:
                    for rb, wv_vec in ((0, ws0), (1, ws1), (2, ws2), (3, qs)):
                        for j in range_constexpr(8):
                            lds_f32_wr(
                                red_row_base + fx.Int32((rb * 16 + 2 * j) * 16),
                                wv_vec[j],
                            )
                barrier()

                # Stream V_new and O_intra with constant offsets.
                if wk == 0:
                    vn_all = []
                    o_intra = zero_v8f
                    ws_tuple = (ws0, ws1, ws2)
                    for rb in range_constexpr(3):
                        # Read one row block of U, wso and qk (24 VGPRs).
                        u_rb = [
                            smem[u_row_base + fx.Int32((rb * 16 + 2 * j) * V_STR)]
                            for j in range_constexpr(8)
                        ]
                        wso_rb = [
                            lds_f32_rd(red_row_base + fx.Int32((rb * 16 + 2 * j) * 16))
                            for j in range_constexpr(8)
                        ]
                        qk_rb = load_tile_row(OFF_QK, QK_STR, fx.Int32(0), fx.Int32(rb))
                        vn_s = []
                        for j in range_constexpr(8):
                            uw = u_rb[j]
                            uv = is_hi_cc.select(_bf16_hi_f32(uw), _bf16_lo_f32(uw))
                            vn_s.append(uv - (ws_tuple[rb][j] + wso_rb[j]))
                        vn_all.append(vn_s)
                        o_intra = _wmma_bf16_gfx11(
                            qk_rb, _acc_to_wmma_b_gfx11(vn_s, half), o_intra
                        )

                    qso_all = [
                        lds_f32_rd(red_row_base + fx.Int32((48 + 2 * j) * 16))
                        for j in range_constexpr(8)
                    ]
                    egq_all = [
                        lds_f32_rd(sc16_base + fx.Int32(2 * j))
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

                    # ALL reads done! Emit contiguous ds_store burst with 1-VGPR bases!
                    s_o = smem
                    for rb in range_constexpr(3):
                        for j in range_constexpr(8):
                            lds_f32_wr(
                                red_row_base + fx.Int32((rb * 16 + 2 * j) * 16),
                                vn_all[rb][j],
                            )
                    if is_even_cc:
                        for j in range_constexpr(8):
                            s_o[o_row_base + fx.Int32(2 * j * O_STR)] = o_packed[j]

                barrier()

                # Blast O[16, 64] to global RIGHT HERE (overlaps with S^T update!)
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
                            _NT_STORE_AUX,
                        )

                # Update FP32 state S^T (12 WMMAs/wave, 1-VGPR constant-offset reads!)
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
                        lds_f32_rd(red_row_base + fx.Int32((st * 16 + 2 * j) * 16))
                        for j in range_constexpr(8)
                    ]
                    dg_rd = [
                        lds_f32_rd(sc32_base + fx.Int32(st * 16 + 2 * j))
                        for j in range_constexpr(8)
                    ]
                    vdec = [vn_rd[j] * dg_rd[j] for j in range_constexpr(8)]
                    b_vd = _acc_to_wmma_b_gfx11(vdec, half)
                    kt_st_base = OFF_K + st * 128 * KT_STR
                    for kt_l in range_constexpr(4):
                        kt_g = wk * fx.Int32(4) + fx.Int32(kt_l)
                        kt_a = load_tile_row(kt_st_base, KT_STR, kt_g, fx.Int32(0))
                        state[kt_l].store(
                            _wmma_bf16_gfx11(kt_a, b_vd, state[kt_l].load())
                        )

                barrier()

                if has_nxt:
                    rem_n = seq_len - (chunk_idx + fx.Int32(1)) * fx.Int32(C)
                    lc_n = (rem_n < fx.Int32(C)).select(rem_n, fx.Int32(C))
                    if const_expr(FUSE_CONV):
                        stage_raw_to_lds(nxt_regs, lc_n)
                    else:
                        norm_and_store_lds(nxt_regs, lc_n, lc_n * fx.Int32(3))
                    barrier()

            if const_expr(FUSE_CONV):
                cs_view_fin = fx.make_view(
                    fx.get_iter(cs_t) + fx.Int64(slot) * scs_seq,
                    fx.make_layout(cs_slot_span, 1),
                )
                csp_fin = fx.get_iter(
                    fx.rocdl.make_buffer_tensor(cs_view_fin, max_size=False)
                )

                def store_cs_pair(ch_even, t_idx, packed_dw):
                    _store_raw_u16_bits(
                        csp_fin,
                        ch_even * scs_dim + t_idx * scs_tok,
                        packed_dw & fx.Int32(0xFFFF),
                        0,
                    )
                    _store_raw_u16_bits(
                        csp_fin,
                        (ch_even + fx.Int32(1)) * scs_dim + t_idx * scs_tok,
                        (packed_dw >> 16) & fx.Int32(0xFFFF),
                        0,
                    )

                if tid < fx.Int32(192):
                    tq = tid >> 6
                    dq = tid & 63
                    store_cs_pair(
                        q_ch0 + dq * fx.Int32(2), tq, smem[fx.Int32(OFF_HALO_Q) + tid]
                    )
                for it in range_constexpr(3):
                    idx = fx.Int32(it * 256) + tid
                    if idx < fx.Int32(576):
                        tk = idx // fx.Int32(192)
                        dk = idx % fx.Int32(192)
                        store_cs_pair(
                            k_ch0 + dk * fx.Int32(2),
                            tk,
                            smem[fx.Int32(OFF_HALO_K) + idx],
                        )
                for it in range_constexpr(2):
                    idx = fx.Int32(it * 256) + tid
                    if idx < fx.Int32(288):
                        tv = idx // fx.Int32(96)
                        dv = idx % fx.Int32(96)
                        store_cs_pair(
                            v_ch0 + dv * fx.Int32(2),
                            tv,
                            smem[fx.Int32(OFF_HALO_V) + idx],
                        )

        def store_state(ptr):
            for kt_l in range_constexpr(4):
                s_fin = state[kt_l].load()
                for j in range_constexpr(8):
                    _store_raw_f32_soff(
                        ptr, h_base_bytes, s_fin[j], (kt_l * 16 + 2 * j) * 4, 0
                    )

        if const_expr(FUSE_CONV):
            if slot != fx.Int32(0):
                store_state(ssm_ptr)
        else:
            store_state(htp)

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
        gdp_prefill_8wave_gfx11(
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
            q_t,
            q_t,
            cu_t,
            cu_t,
            fx.Int64(0),
            fx.Int64(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
        ).launch(grid=(num_blocks,), block=(THREADS,), stream=stream)

    @flyc.jit
    def go_conv(
        x_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        h0_t: fx.Tensor,
        o_t: fx.Tensor,
        cu_t: fx.Tensor,
        sx_t: fx.Int32,
        cw_t: fx.Tensor,
        cs_t: fx.Tensor,
        slots_t: fx.Tensor,
        hi_t: fx.Tensor,
        ssm_stride: fx.Int64,
        scs_seq: fx.Int64,
        scs_dim: fx.Int32,
        scs_tok: fx.Int32,
        cs_slot_span: fx.Int32,
        num_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gdp_prefill_8wave_gfx11(
            x_t,
            x_t,
            x_t,
            g_t,
            beta_t,
            h0_t,
            o_t,
            h0_t,
            cu_t,
            sx_t,
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(H),
            fx.Int32(H * U),
            fx.Int32(U),
            fx.Int32(H * V),
            cw_t,
            cs_t,
            slots_t,
            hi_t,
            ssm_stride,
            scs_seq,
            scs_dim,
            scs_tok,
            cs_slot_span,
        ).launch(grid=(num_blocks,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go_conv if FUSE_CONV else go)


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
    launcher = _build_gdp_prefill_gfx11(heads, key_dim, value_dim, updates)
    launcher(
        q,
        k,
        v,
        g_f32,
        beta_f32,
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
        torch.cuda.current_stream(),
    )
    return out, final_state


def try_gdp_conv_prefill(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm: torch.Tensor,
    slots: torch.Tensor,
    has_state: torch.Tensor,
    starts: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Run pure prefill with a width-four SiLU convolution."""
    tokens, heads = g.shape
    seqs = slots.numel()
    if (
        not 256 <= tokens <= 8192
        or heads != 24
        or x.shape != (tokens, 16896)
        or x.stride(1) != 1
        or x.stride(0) % 8
        or tokens * x.stride(0) * 2 >= 1 << 31
        or conv_weight.shape != (16896, 4)
        or not conv_weight.is_contiguous()
        or conv_state.ndim != 3
        or conv_state.shape[1] != 16896
        or conv_state.shape[2] < 3
        or ssm.shape[0] != conv_state.shape[0]
        or ssm.shape[1:] != (24, 64, 128)
        or ssm.stride()[1:] != (64 * 128, 128, 1)
        or ssm.dtype != torch.float32
        or beta.shape != (tokens, 24, 3)
        or out.shape != (tokens, 24, 64)
        or not out.is_contiguous()
        or not seqs
        or starts.shape != (seqs + 1,)
        or slots.shape != (seqs,)
        or has_state.shape != (seqs,)
        or has_state.dtype != torch.bool
        or any(t.dtype != torch.bfloat16 for t in (x, conv_weight, conv_state, out))
    ):
        return False
    span = 1 + sum(
        (n - 1) * s for n, s in zip(conv_state.shape[1:], conv_state.stride()[1:])
    )
    if span * 2 >= 1 << 31:
        return False
    logger.info_once("Using gfx1151 FlyDSL convolution and GDP prefill")
    # A single MTP slot retains its block-table stride after contiguous().
    slots = slots.to(torch.int32).contiguous().as_strided((seqs,), (1,))
    _build_gdp_prefill_gfx11(heads, 128, 64, 3, True)(
        x,
        g.float().contiguous(),
        beta.float().contiguous(),
        ssm,
        out,
        starts.to(torch.int32).contiguous(),
        x.stride(0),
        conv_weight,
        conv_state,
        slots,
        has_state.to(torch.int32).contiguous(),
        ssm.stride(0),
        *conv_state.stride(),
        span,
        seqs * heads,
        torch.cuda.current_stream(),
    )
    return True
