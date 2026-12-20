# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TP2 GDP prefill for gfx1201.

Process 64 chunks at a time. The first kernel convolves and prepares
independent chunks. The recurrent scan consumes them in sequence, applies
gated RMSNorm and updates both states before the next group of chunks.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .gfx1201_gdp import (
    _bf16_hi_f32,
    _bf16_lo_f32,
    _bpermute_f32,
    _div3_u,
    _exp_f32,
    _f32_to_bf16_u16_rtne,
    _fma,
    _pack_f32_pair_rtne,
    _perm,
    _raw_load_f32,
    _raw_load_f32_soff,
    _raw_load_v4i32,
    _readlane_f32,
    _store_raw_f32_soff,
    _store_raw_v4i32,
    _wmma_bf16_16x16x16,
    nt_store_aux,
)

_LOG2E = math.log2(math.e)
_NEG_LOG2E = -_LOG2E


def _div6_u(x):
    """Exact floor(x / 6) for 0 <= x <= 127."""
    return (fx.Int32(x) * fx.Int32(43)) >> 8


def _f32_intr(name, x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(f32, name, [fx.Float32(x).ir_value()], [], [])
    )


def _exp2_mul_triton(x, c):
    """Match Triton tl.exp(x * c / LOG2E), shifting underflows by 64."""
    xc = fx.Float32(x) * fx.Float32(c)
    need = xc < fx.Float32(-126.0)
    a = _fma(x, fx.Float32(c), need.select(fx.Float32(64.0), fx.Float32(0.0)))
    e = _f32_intr("llvm.amdgcn.exp2.f32", a)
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
    e = _exp2_mul_triton(acc, _NEG_LOG2E)
    return fx.Float32(acc) / (fx.Float32(1.0) + e)


def _rsq_f32(x):
    return _f32_intr("llvm.amdgcn.rsq.f32", x)


def _sqrt_f32(x):
    return _f32_intr("llvm.sqrt.f32", x)


def _bf16_mul_fdot2_f32(a_u16_in_i32, b_u16_in_i32):
    """Exact gfx1201 hardware `v_dot2_bf16_bf16(lo16(a), lo16(b), 0)` widened to FP32.

    Matches Triton `_causal_conv1d_fwd_kernel` (`matrix_x * matrix_w`) on gfx1201
    instruction-for-instruction.
    """
    bf16 = ir.BF16Type.get()
    v2bf16 = ir.VectorType.get([2], bf16)
    i16 = ir.IntegerType.get_signless(16)
    a_lo = (fx.Int32(a_u16_in_i32) & fx.Int32(0xFFFF)).ir_value()
    b_lo = (fx.Int32(b_u16_in_i32) & fx.Int32(0xFFFF)).ir_value()
    va = llvm.bitcast(v2bf16, a_lo)
    vb = llvm.bitcast(v2bf16, b_lo)
    z0 = llvm.bitcast(bf16, arith.constant(i16, 0))
    res_bf16 = llvm.call_intrinsic(
        bf16, "llvm.amdgcn.fdot2.bf16.bf16", [va, vb, z0], [], []
    )
    res_i16 = llvm.bitcast(i16, res_bf16)
    res_i32 = fx.Int32(arith.extui(fx.Int32.ir_type, res_i16))
    return (res_i32 << 16).bitcast(fx.Float32)


def _bf16_mul_f32_pair(xw_i32, w0_i32, w0_hi: bool, x_hi: bool, mul_mode: str):
    assert mul_mode == "fdot2"
    a_u16 = (fx.Int32(xw_i32) >> 16) if x_hi else fx.Int32(xw_i32)
    b_u16 = (fx.Int32(w0_i32) >> 16) if w0_hi else fx.Int32(w0_i32)
    return _bf16_mul_fdot2_f32(a_u16, b_u16)


def _raw_load_v2i32(ptr, voff_bytes, soff_bytes=0, aux=0):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    v2i32 = ir.VectorType.get([2], i32)
    res = llvm.call_intrinsic(
        v2i32,
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
        [
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )
    return fx.Vector(res, shape=2, dtype=fx.Int32)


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


def _raw_load_i32_scalar(ptr, elem_off):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = fx.Int32.ir_type
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [
            rsrc,
            (fx.Int32(elem_off) * fx.Int32(4)).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(0).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(res)


def _raw_load_u8(ptr, elem_off):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i8 = ir.IntegerType.get_signless(8)
    res = llvm.call_intrinsic(
        i8,
        "llvm.amdgcn.raw.ptr.buffer.load.i8",
        [
            rsrc,
            fx.Int32(elem_off).ir_value(),
            fx.Int32(0).ir_value(),
            fx.Int32(0).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(arith.extui(fx.Int32.ir_type, res))


def _acc_to_wmma_b(vals_8f32, half, is_gfx12: bool):
    """Exact same WMMA-B repack as incumbent gfx1201_gdp.py."""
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
    """Exact same L2-norm as incumbent gfx1201_gdp._l2norm_v4i32_row128."""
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


def _conv4_vec(cwp_loc, x0, x1, x2, x3, ch_base, n_dwords: int, mul_mode: str):
    """Width-4 causal conv + SiLU over `n_dwords` packed BF16x2 dwords (4 or 2 dwords).

    Pipelined: issues all weight loads, accumulates all tap dots, then computes SiLU
    so RDNA4 dual-issues ALU and overlaps transcendental latencies.
    """
    w_bytes = ch_base * fx.Int32(8)
    ws = [
        _raw_load_v4i32(cwp_loc, w_bytes, j * 16, 0) for j in range_constexpr(n_dwords)
    ]
    accs = []
    for j in range_constexpr(n_dwords):
        wj = ws[j]
        p0 = _bf16_mul_f32_pair(x0[j], wj[0], False, False, mul_mode)
        p1 = _bf16_mul_f32_pair(x1[j], wj[0], True, False, mul_mode)
        p2 = _bf16_mul_f32_pair(x2[j], wj[1], False, False, mul_mode)
        p3 = _bf16_mul_f32_pair(x3[j], wj[1], True, False, mul_mode)
        acc0 = (((fx.Float32(0.0) + p0) + p1) + p2) + p3
        q0 = _bf16_mul_f32_pair(x0[j], wj[2], False, True, mul_mode)
        q1 = _bf16_mul_f32_pair(x1[j], wj[2], True, True, mul_mode)
        q2 = _bf16_mul_f32_pair(x2[j], wj[3], False, True, mul_mode)
        q3 = _bf16_mul_f32_pair(x3[j], wj[3], True, True, mul_mode)
        acc1 = (((fx.Float32(0.0) + q0) + q1) + q2) + q3
        accs.append((acc0, acc1))
    out_dws = []
    for j in range_constexpr(n_dwords):
        a0, a1 = accs[j]
        y0 = _silu_conv_triton(a0)
        y1 = _silu_conv_triton(a1)
        out_dws.append(_pack_f32_pair_rtne(y0, y1))
    return fx.Vector.from_elements(out_dws, fx.Int32)


def _onorm_gate_x(ox, oz, onorm_mode: str):
    assert onorm_mode == "fla"
    # "fla": matches layer_norm_fwd_kernel (`x *= z * tl.sigmoid(z)`)
    sig = fx.Float32(1.0) / (fx.Float32(1.0) + _exp2_mul_triton(oz, _NEG_LOG2E))
    return fx.Float32(ox) * (fx.Float32(oz) * sig)


def _onorm_v4i32_math(ov4, gv4, wv4, rms_eps, onorm_mode: str):
    """Exact 128-bit vectorized gated RMSNorm math for 8 contiguous columns (`v4i32`).

    Matches Triton `layer_norm_fwd_kernel` (`sizePerThread=[1,8], threadsPerWarp=[4,8],
    num_warps=1`) instruction-for-instruction on both gfx1151 and gfx1201:
      - 4x pairwise FMA (`fma(g1,g1,g0*g0)`) -> binary add -> XOR (4,2,1)
      - v_fma_f32(sq, 1/64, eps) -> v_rsq_f32 -> RTNE packed v4i32.
    """
    gxs = []
    for j in range_constexpr(4):
        gxs.append(
            _onorm_gate_x(_bf16_lo_f32(ov4[j]), _bf16_lo_f32(gv4[j]), onorm_mode)
        )
        gxs.append(
            _onorm_gate_x(_bf16_hi_f32(ov4[j]), _bf16_hi_f32(gv4[j]), onorm_mode)
        )
    p0 = _fma(gxs[0], gxs[0], gxs[1] * gxs[1])
    p1 = _fma(gxs[2], gxs[2], gxs[3] * gxs[3])
    p2 = _fma(gxs[4], gxs[4], gxs[5] * gxs[5])
    p3 = _fma(gxs[6], gxs[6], gxs[7] * gxs[7])
    sq_o = (p0 + p1) + (p2 + p3)
    for d_sh in (4, 2, 1):
        sq_o = sq_o + sq_o.shuffle_xor(d_sh, 32)
    rstd = _rsq_f32(_fma(sq_o, fx.Float32(1.0 / 64.0), rms_eps))
    out_dws = []
    for j in range_constexpr(4):
        y0 = (gxs[2 * j] * rstd) * _bf16_lo_f32(wv4[j])
        y1 = (gxs[2 * j + 1] * rstd) * _bf16_hi_f32(wv4[j])
        out_dws.append(_pack_f32_pair_rtne(y0, y1))
    return fx.Vector.from_elements(out_dws, fx.Int32)


# Shared workspace layout constants for 2-kernel MALL-tiled split design
_WS_W = 0  # 48 * 64 = 3,072 i32 (12,288 B)
_WS_KT = 3072  # 3 * 128 * 8 = 3,072 i32 (12,288 B)
_WS_U = 6144  # 48 * 32 = 1,536 i32 (6,144 B)
_WS_Q = 7680  # 16 * 64 = 1,024 i32 (4,096 B)
_WS_QK = 8704  # 16 * 24 = 384 i32 (1,536 B)
_WS_SC = 9088  # 64 i32 (256 B): eg[0..15], dec_t[16..31], exp_glast[32]
_WS_SLOT_DW = 9152  # 36,608 B per chunk slot (256-byte aligned)
_WS_SLOT_BYTES = _WS_SLOT_DW * 4


# Parallel conv1d, L2 normalization, KKT solve and W/U.
@functools.cache
def _build_gdp_split_prep(
    H: int, K: int, V: int, U: int, IS_GFX12: bool, MUL_MODE: str, X_AUX: int = 0
):
    assert K == 128 and V == 64 and U == 3
    C = 16
    Sc = 48
    WAVES = 8
    THREADS = WAVES * 32  # 256
    Q_DIM = H * K
    K_DIM = H * U * K
    SG_T = H
    SB_T = H * U
    SB_H = U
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
    T20_STR = 20

    # LDS = 14,944 dwords = 59,776 B (58.375 KiB <= 64 KiB; no OFF_HALO needed!)
    OFF_K = 0
    SZ_K = 3 * 128 * KT_STR  # 4,608
    OFF_Q = OFF_K + SZ_K  # 4,608
    SZ_Q = C * Q_STR  # 1,088
    OFF_V = OFF_Q + SZ_Q  # 5,696
    SZ_V = 3 * 64 * VT_STR  # 2,304
    OFF_SC = OFF_V + SZ_V  # 8,000
    SZ_SC = 256  #   256
    # Scratch [8,256 .. 14,944): 6,688 i32 dead in Phase 1, holds [W, A, QK] in Phases
    # 2..4
    OFF_W = OFF_SC + SZ_SC  # 8,256
    SZ_W = Sc * W_STR  # 3,264
    OFF_A = OFF_W + SZ_W  # 11,520
    SZ_A = Sc * A_STR  # 2,496
    OFF_QK = OFF_A + SZ_A  # 14,016
    TOTAL_LDS_DW = OFF_W + 6688  # 14,944 i32 = 59,776 B

    OFF_AIF32 = OFF_W
    OFF_T20 = OFF_W + Sc * A_STR
    OFF_AI_U = OFF_A
    OFF_AI_W = OFF_A + Sc * AI_STR

    OFF_WIN_K = OFF_W  # 19 * 192 = 3,648
    OFF_WIN_Q = OFF_WIN_K + 3648  # 19 *  64 = 1,216
    OFF_WIN_V = OFF_WIN_Q + 1216  # 19 *  96 = 1,824

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gdp_split_prep_gfx12(
        x_t: fx.Tensor,
        cw_t: fx.Tensor,
        cs_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        ws_t: fx.Tensor,
        slots_t: fx.Tensor,
        hi_t: fx.Tensor,
        cu_t: fx.Tensor,
        sx_t: fx.Int32,
        scs_seq: fx.Int64,
        scs_dim: fx.Int32,
        scs_tok: fx.Int32,
        cs_slot_span: fx.Int32,
        c_start: fx.Int32,
        stage_chunks: fx.Int32,
        null_block_id: fx.Int32,
    ):
        bid = fx.block_idx.x
        h = bid % fx.Int32(H)
        sc_seq = bid // fx.Int32(H)
        c_local = sc_seq % stage_chunks
        seq = sc_seq // stage_chunks
        sh = seq * fx.Int32(H) + h
        c_idx = c_start + c_local

        tid = fx.thread_idx.x
        wave = tid // 32
        wv = wave >> 1
        wk = wave & 1
        lane = tid % 32
        cc = lane & 15
        half = lane >> 4
        half_r = (half * fx.Int32(8)) if const_expr(IS_GFX12) else half

        cup = fx.get_iter(fx.rocdl.make_buffer_tensor(cu_t))
        slotsp = fx.get_iter(fx.rocdl.make_buffer_tensor(slots_t))
        hip = fx.get_iter(fx.rocdl.make_buffer_tensor(hi_t))
        bos = fx.rocdl.s_buffer_load(cup, seq)
        eos = fx.rocdl.s_buffer_load(cup, seq + fx.Int32(1))
        seq_len = eos - bos
        slot = _raw_load_i32_scalar(slotsp, seq)
        c0 = c_idx * fx.Int32(C)

        if (c0 < seq_len) & (slot != null_block_id):
            rem = seq_len - c0
            lc = (rem < fx.Int32(C)).select(rem, fx.Int32(C))
            lsc = lc * fx.Int32(3)
            has_init = _raw_load_u8(hip, seq) != fx.Int32(0)

            q_ch0 = h * fx.Int32(K)
            k_ch0 = fx.Int32(Q_DIM) + h * fx.Int32(U * K)
            v_ch0 = fx.Int32(Q_DIM + K_DIM) + h * fx.Int32(U * V)

            shared = fx.SharedAllocator()
            lds_spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
            smem_arr = shared.allocate(fx.Array[fx.Int32, TOTAL_LDS_DW, 16]).peek()
            smem_ptr = smem_arr.ptr
            smem = smem_arr.view(fx.make_layout((TOTAL_LDS_DW,), (1,)))
            v4i32_ty = fx.Vector.make_type(4, fx.Int32)
            v2i32_ty = fx.Vector.make_type(2, fx.Int32)

            def barrier():
                fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

            def lds_f32_rd(idx):
                return smem[idx].bitcast(fx.Float32)

            def lds_f32_wr(idx, val):
                smem[idx] = fx.Float32(val).bitcast(fx.Int32)

            zero_v4 = fx.Vector.from_elements(
                [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
            )
            zero_v2 = fx.Vector.from_elements([fx.Int32(0), fx.Int32(0)], fx.Int32)
            zero_v8f = fx.Vector.from_elements(
                [fx.Float32(0.0) for _ in range_constexpr(8)], fx.Float32
            )

            xp = fx.get_iter(fx.rocdl.make_buffer_tensor(x_t))
            gp = fx.get_iter(fx.rocdl.make_buffer_tensor(g_t))
            bp = fx.get_iter(fx.rocdl.make_buffer_tensor(beta_t))
            cwp = fx.get_iter(fx.rocdl.make_buffer_tensor(cw_t))

            kl = tid & 15
            kr0 = tid >> 4

            # ---- Stage 16 raw tokens (rows 3..18) + 3 halo tokens (rows 0..2) ----
            vq = kr0 < lc
            gq_tok = bos + c0 + vq.select(kr0, fx.Int32(0))
            row_base = gq_tok * sx_t
            q_r = _raw_load_v4i32(
                xp, (row_base + q_ch0 + kl * fx.Int32(8)) * fx.Int32(2), 0, X_AUX
            )
            k_r = [
                _raw_load_v4i32(
                    xp,
                    (row_base + k_ch0 + fx.Int32(u * 128) + kl * fx.Int32(8))
                    * fx.Int32(2),
                    0,
                    X_AUX,
                )
                for u in range_constexpr(3)
            ]
            v_r = [
                _raw_load_v2i32(
                    xp,
                    (row_base + v_ch0 + fx.Int32(u * 64) + kl * fx.Int32(4))
                    * fx.Int32(2),
                    0,
                    X_AUX,
                )
                for u in range_constexpr(3)
            ]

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
                    v_r[u],
                    smem_ptr
                    + (
                        fx.Int32(OFF_WIN_V + 3 * 96 + u * 32)
                        + kr0 * fx.Int32(96)
                        + kl * fx.Int32(2)
                    ),
                )

            # Halo rows 0..2: from x_t when c_idx > 0, else from conv_state[slot] / 0
            if c_idx > fx.Int32(0):
                if kr0 < fx.Int32(3):
                    h_row_base = (bos + c0 - fx.Int32(3) + kr0) * sx_t
                    fx.ptr_store(
                        _raw_load_v4i32(
                            xp,
                            (h_row_base + q_ch0 + kl * fx.Int32(8)) * fx.Int32(2),
                            0,
                            0,
                        ),
                        smem_ptr
                        + (fx.Int32(OFF_WIN_Q) + kr0 * fx.Int32(64) + kl * fx.Int32(4)),
                    )
                    for u in range_constexpr(3):
                        fx.ptr_store(
                            _raw_load_v4i32(
                                xp,
                                (
                                    h_row_base
                                    + k_ch0
                                    + fx.Int32(u * 128)
                                    + kl * fx.Int32(8)
                                )
                                * fx.Int32(2),
                                0,
                                0,
                            ),
                            smem_ptr
                            + (
                                fx.Int32(OFF_WIN_K + u * 64)
                                + kr0 * fx.Int32(192)
                                + kl * fx.Int32(4)
                            ),
                        )
                        fx.ptr_store(
                            _raw_load_v2i32(
                                xp,
                                (
                                    h_row_base
                                    + v_ch0
                                    + fx.Int32(u * 64)
                                    + kl * fx.Int32(4)
                                )
                                * fx.Int32(2),
                                0,
                                0,
                            ),
                            smem_ptr
                            + (
                                fx.Int32(OFF_WIN_V + u * 32)
                                + kr0 * fx.Int32(96)
                                + kl * fx.Int32(2)
                            ),
                        )
            else:
                cs_view = fx.make_view(
                    fx.get_iter(cs_t) + fx.Int64(slot) * scs_seq,
                    fx.make_layout(cs_slot_span, 1),
                )
                csp = fx.get_iter(fx.rocdl.make_buffer_tensor(cs_view, max_size=False))

                def load_cs_pair(ch_even, t_idx):
                    res = fx.Int32(0)
                    if has_init:
                        lo = _raw_load_u16_bits(
                            csp, ch_even * scs_dim + t_idx * scs_tok
                        )
                        hi = _raw_load_u16_bits(
                            csp, (ch_even + fx.Int32(1)) * scs_dim + t_idx * scs_tok
                        )
                        res = lo | (hi << 16)
                    return res

                if tid < fx.Int32(192):
                    tq = tid >> 6
                    dq = tid & 63
                    smem[fx.Int32(OFF_WIN_Q) + tid] = load_cs_pair(
                        q_ch0 + dq * fx.Int32(2), tq
                    )
                for it in range_constexpr(3):
                    idx = fx.Int32(it * 256) + tid
                    if idx < fx.Int32(576):
                        tk = idx // fx.Int32(192)
                        dk = idx % fx.Int32(192)
                        smem[fx.Int32(OFF_WIN_K) + idx] = load_cs_pair(
                            k_ch0 + dk * fx.Int32(2), tk
                        )
                for it in range_constexpr(2):
                    idx = fx.Int32(it * 256) + tid
                    if idx < fx.Int32(288):
                        tv = idx // fx.Int32(96)
                        dv = idx % fx.Int32(96)
                        smem[fx.Int32(OFF_WIN_V) + idx] = load_cs_pair(
                            v_ch0 + dv * fx.Int32(2), tv
                        )

            # Load g and beta into OFF_SC
            if tid < fx.Int32(C):
                vg = tid < lc
                gg_tok = bos + c0 + vg.select(tid, fx.Int32(0))
                g_val = vg.select(
                    _raw_load_f32(gp, gg_tok * fx.Int32(SG_T) + h, 0), fx.Float32(0.0)
                )
                smem[OFF_SC + tid] = g_val.bitcast(fx.Int32)
            if tid < fx.Int32(Sc):
                btok = _div3_u(tid)
                bu = tid - btok * fx.Int32(3)
                vb = tid < lsc
                gb_tok = bos + c0 + vb.select(btok, fx.Int32(0))
                b_val = vb.select(
                    _raw_load_f32(
                        bp, gb_tok * fx.Int32(SB_T) + h * fx.Int32(SB_H) + bu, 0
                    ),
                    fx.Float32(0.0),
                )
                smem[OFF_SC + 80 + tid] = b_val.bitcast(fx.Int32)

            barrier()

            # ---- Phase 1: Conv1d + SiLU -> BF16 -> L2-norm + g cumsum ----
            for qk_i in range(fx.Int32(4)):
                is_q = fx.Int32(qk_i) == fx.Int32(0)
                u_k = qk_i - fx.Int32(1)
                win_str_qk = is_q.select(fx.Int32(64), fx.Int32(192))
                win_base_qk = is_q.select(
                    fx.Int32(OFF_WIN_Q) + kr0 * fx.Int32(64) + kl * fx.Int32(4),
                    fx.Int32(OFF_WIN_K)
                    + kr0 * fx.Int32(192)
                    + u_k * fx.Int32(64)
                    + kl * fx.Int32(4),
                )
                qk_p = smem_ptr + win_base_qk
                t0 = fx.ptr_load(qk_p, result_type=v4i32_ty)
                t1 = fx.ptr_load(qk_p + win_str_qk, result_type=v4i32_ty)
                t2 = fx.ptr_load(qk_p + win_str_qk * fx.Int32(2), result_type=v4i32_ty)
                t3 = fx.ptr_load(qk_p + win_str_qk * fx.Int32(3), result_type=v4i32_ty)
                ch_qk = is_q.select(
                    q_ch0 + kl * fx.Int32(8),
                    k_ch0 + u_k * fx.Int32(128) + kl * fx.Int32(8),
                )
                qk_conv = _conv4_vec(cwp, t0, t1, t2, t3, ch_qk, 4, MUL_MODE)
                sr_qk = is_q.select(kr0, kr0 * fx.Int32(3) + u_k)
                lim_qk = is_q.select(lc, lsc)
                norm_qk = (sr_qk < lim_qk).select(
                    _l2norm_v4i32_row128(qk_conv), zero_v4
                )
                dst_qk = is_q.select(
                    fx.Int32(OFF_Q) + kr0 * fx.Int32(Q_STR) + kl * fx.Int32(4),
                    fx.Int32(OFF_K) + sr_qk * fx.Int32(K_STR) + kl * fx.Int32(4),
                )
                fx.ptr_store(norm_qk, smem_ptr + dst_qk)

            # Load-balanced V conv: ALL 256 threads do 3 updates x 4 BF16 (2 dwords) =
            # 12 elems
            for u_v in range(fx.Int32(3)):
                v_win_p = smem_ptr + (
                    fx.Int32(OFF_WIN_V)
                    + kr0 * fx.Int32(96)
                    + u_v * fx.Int32(32)
                    + kl * fx.Int32(2)
                )
                vt0 = fx.ptr_load(v_win_p, result_type=v2i32_ty)
                vt1 = fx.ptr_load(v_win_p + fx.Int32(96), result_type=v2i32_ty)
                vt2 = fx.ptr_load(v_win_p + fx.Int32(192), result_type=v2i32_ty)
                vt3 = fx.ptr_load(v_win_p + fx.Int32(288), result_type=v2i32_ty)
                v_conv = _conv4_vec(
                    cwp,
                    vt0,
                    vt1,
                    vt2,
                    vt3,
                    v_ch0 + u_v * fx.Int32(64) + kl * fx.Int32(4),
                    2,
                    MUL_MODE,
                )
                sr_v = kr0 * fx.Int32(3) + u_v
                fx.ptr_store(
                    (sr_v < lsc).select(v_conv, zero_v2),
                    smem_ptr
                    + (fx.Int32(OFF_V) + sr_v * fx.Int32(V_STR) + kl * fx.Int32(2)),
                )

            if wave == 0:
                cs = (half == 0).select(lds_f32_rd(OFF_SC + cc), fx.Float32(0.0))
                for d in (1, 2, 4, 8):
                    src = (lane >= fx.Int32(d)).select(lane - fx.Int32(d), fx.Int32(0))
                    oth = _bpermute_f32(src, cs)
                    cs = (lane >= fx.Int32(d)).select(cs + oth, cs)
                glast = _bpermute_f32(fx.Int32(15), cs)
                if half == 0:
                    eg = _exp_f32(cs)
                    dec_t = (lane < lc).select(_exp_f32(glast - cs), fx.Float32(0.0))
                    smem[OFF_SC + lane] = cs.bitcast(fx.Int32)
                    smem[OFF_SC + 16 + lane] = eg.bitcast(fx.Int32)
                    s3 = lane * fx.Int32(3)
                    smem[OFF_SC + 32 + s3] = dec_t.bitcast(fx.Int32)
                    smem[OFF_SC + 32 + s3 + fx.Int32(1)] = dec_t.bitcast(fx.Int32)
                    smem[OFF_SC + 32 + s3 + fx.Int32(2)] = dec_t.bitcast(fx.Int32)
                    smem[OFF_SC + 176 + s3] = cs.bitcast(fx.Int32)
                    smem[OFF_SC + 176 + s3 + fx.Int32(1)] = cs.bitcast(fx.Int32)
                    smem[OFF_SC + 176 + s3 + fx.Int32(2)] = cs.bitcast(fx.Int32)
                    if lane == 15:
                        smem[OFF_SC + 224] = eg.bitcast(fx.Int32)

            barrier()

            def load_tile_row(base_off, stride_dw, row_tile, k_tile):
                off = (
                    base_off
                    + (row_tile * fx.Int32(16) + cc) * fx.Int32(stride_dw)
                    + k_tile * fx.Int32(8)
                )
                if const_expr(IS_GFX12):
                    o12 = off + half * fx.Int32(4)
                    return fx.Vector.from_elements(
                        [smem[o12 + fx.Int32(i)] for i in range_constexpr(4)], fx.Int32
                    )
                return fx.Vector.from_elements(
                    [smem[off + fx.Int32(i)] for i in range_constexpr(8)], fx.Int32
                )

            def fp32_mm16_rows_vec(
                a_base,
                a_str,
                b_base,
                b_str,
                r_off,
                n_pairs,
                acc_init=None,
                negate=False,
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

            is_even_cc = (cc & 1) == 0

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

            def compute_qk_tile(st_tile):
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
                        & (k_step < lsc)
                        & (q_tok < lc)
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
                        s_qk[qk_row_base + fx.Int32(j * ROW_STEP * QK_STR)] = packed_qk[
                            j
                        ]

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
                c_col_i = kkt_cb * fx.Int32(16) + cc
                rb_base_r = kkt_rb * fx.Int32(16) + half_r
                g_c = lds_f32_rd(OFF_SC + 176 + c_col_i)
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
                        kkt_is_diag.select(r_idx > c_col_i, fx.Boolean(True))
                        & (r_idx < lsc)
                        & (c_col_i < lsc)
                    )
                    out_a.append(m_ok.select(val, fx.Float32(0.0)))
                a_dst_base = fx.Int32(OFF_A) + rb_base_r * fx.Int32(A_STR) + c_col_i
                for j in range_constexpr(8):
                    lds_f32_wr(a_dst_base + fx.Int32(j * ROW_STEP * A_STR), out_a[j])
            else:
                compute_qk_tile(wave - fx.Int32(6))

            barrier()

            # ---- Phase 3a: 16x16 inversions (waves 0..2) + QK[2] (wave 3) ----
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
                        v_out = (c_col == fx.Int32(r)).select(fx.Float32(1.0), inv[r])
                        lds_f32_wr(diag_ai_col + fx.Int32(r * A_STR), v_out)
            elif wave == fx.Int32(3):
                compute_qk_tile(fx.Int32(2))

            barrier()

            # ---- Dual K -> K^T and V -> (beta*V)^T in-place LDS transposes ----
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
                    _pack_f32_pair_rtne(_bf16_lo_f32(w0) * b0, _bf16_lo_f32(w1) * b1)
                )
                od_v.append(
                    _pack_f32_pair_rtne(_bf16_hi_f32(w0) * b0, _bf16_hi_f32(w1) * b1)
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
                fx.ptr_store(fx.Vector.from_elements(ev_v, fx.Int32), smem_ptr + v_dst)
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

            # ---- Phase 3b2: Ai_10, Ai_21 (ALL 8 WAVES! 2x faster, bit-identical) ----
            if wave < fx.Int32(4):
                rh = wave * fx.Int32(4)
                ai10 = fp32_mm16_rows_vec(
                    OFF_AIF32 + 16 * A_STR + 0,
                    A_STR,
                    OFF_AIF32 + 0 * A_STR + 0,
                    A_STR,
                    rh,
                    2,
                    negate=True,
                )
                store_fp32_rows(OFF_AIF32 + 16 * A_STR + 0, A_STR, rh, 2, ai10)
            else:
                rh = (wave - fx.Int32(4)) * fx.Int32(4)
                ai21 = fp32_mm16_rows_vec(
                    OFF_AIF32 + 32 * A_STR + 16,
                    A_STR,
                    OFF_AIF32 + 16 * A_STR + 16,
                    A_STR,
                    rh,
                    2,
                    negate=True,
                )
                store_fp32_rows(OFF_AIF32 + 32 * A_STR + 16, A_STR, rh, 2, ai21)

            barrier()

            # ---- Phase 3c1: U20 = T20 + A21 @ Ai10 (ALL 8 WAVES! 2x faster) ----
            rh_c = wave * fx.Int32(2)
            t20_base = fx.Int32(OFF_T20) + (rh_c + half) * fx.Int32(T20_STR) + cc
            t20_c = [lds_f32_rd(t20_base)]
            u20 = fp32_mm16_rows_vec(
                OFF_A + 32 * A_STR + 16,
                A_STR,
                OFF_AIF32 + 16 * A_STR + 0,
                A_STR,
                rh_c,
                1,
                acc_init=t20_c,
            )
            store_fp32_rows(OFF_T20, T20_STR, rh_c, 1, u20)

            barrier()

            # ---- Phase 3c2: Ai20 = -D2 @ U20 (ALL 8 WAVES! 2x faster) ----
            ai20 = fp32_mm16_rows_vec(
                OFF_AIF32 + 32 * A_STR + 32,
                A_STR,
                OFF_T20,
                T20_STR,
                rh_c,
                1,
                negate=True,
            )
            store_fp32_rows(OFF_AIF32 + 32 * A_STR + 0, A_STR, rh_c, 1, ai20)

            barrier()

            # ---- Phase 3d: Pack Ai_U and Ai_W ----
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
                    _pack_f32_pair_rtne(v0s[it], v1s[it]) for it in range_constexpr(4)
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

            # ---- Phase 4: WMMA W = Ai_W @ K^T and U = Ai_U @ (beta*V)^T ----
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
                vb2 = load_tile_row(OFF_V + 2 * 64 * VT_STR, VT_STR, wv, fx.Int32(0))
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

            # Blast compact [W, KT, U, Q, QK, SC] to MALL-resident workspace (aux=0!)
            wsp = fx.get_iter(fx.rocdl.make_buffer_tensor(ws_t))
            ws_base_bytes = (sh * stage_chunks + c_local) * fx.Int32(_WS_SLOT_BYTES)

            for it in range_constexpr(3):
                vi = fx.Int32(it * 256) + tid
                w_row = vi >> 4
                w_c4 = vi & 15
                w_vec = fx.ptr_load(
                    smem_ptr
                    + (fx.Int32(OFF_W) + w_row * fx.Int32(W_STR) + w_c4 * fx.Int32(4)),
                    result_type=v4i32_ty,
                )
                _store_raw_v4i32(
                    wsp,
                    ws_base_bytes + (fx.Int32(_WS_W) + vi * fx.Int32(4)) * fx.Int32(4),
                    w_vec,
                    0,
                    0,
                )

                kt_row = vi >> 1
                kt_h4 = vi & 1
                kt_vec = fx.ptr_load(
                    smem_ptr
                    + (
                        fx.Int32(OFF_K)
                        + kt_row * fx.Int32(KT_STR)
                        + kt_h4 * fx.Int32(4)
                    ),
                    result_type=v4i32_ty,
                )
                _store_raw_v4i32(
                    wsp,
                    ws_base_bytes + (fx.Int32(_WS_KT) + vi * fx.Int32(4)) * fx.Int32(4),
                    kt_vec,
                    0,
                    0,
                )

            u_row0 = tid >> 3
            u_c4_0 = tid & 7
            u_vec0 = fx.ptr_load(
                smem_ptr
                + (fx.Int32(OFF_V) + u_row0 * fx.Int32(V_STR) + u_c4_0 * fx.Int32(4)),
                result_type=v4i32_ty,
            )
            _store_raw_v4i32(
                wsp,
                ws_base_bytes + (fx.Int32(_WS_U) + tid * fx.Int32(4)) * fx.Int32(4),
                u_vec0,
                0,
                0,
            )
            if tid < fx.Int32(128):
                vi1 = fx.Int32(256) + tid
                u_row1 = vi1 >> 3
                u_c4_1 = vi1 & 7
                u_vec1 = fx.ptr_load(
                    smem_ptr
                    + (
                        fx.Int32(OFF_V)
                        + u_row1 * fx.Int32(V_STR)
                        + u_c4_1 * fx.Int32(4)
                    ),
                    result_type=v4i32_ty,
                )
                _store_raw_v4i32(
                    wsp,
                    ws_base_bytes + (fx.Int32(_WS_U) + vi1 * fx.Int32(4)) * fx.Int32(4),
                    u_vec1,
                    0,
                    0,
                )

            q_vec = fx.ptr_load(
                smem_ptr + (fx.Int32(OFF_Q) + kr0 * fx.Int32(Q_STR) + kl * fx.Int32(4)),
                result_type=v4i32_ty,
            )
            _store_raw_v4i32(
                wsp,
                ws_base_bytes + (fx.Int32(_WS_Q) + tid * fx.Int32(4)) * fx.Int32(4),
                q_vec,
                0,
                0,
            )

            if tid < fx.Int32(96):
                qk_r = _div6_u(tid)
                qk_c4 = tid - qk_r * fx.Int32(6)
                qk_vec = fx.ptr_load(
                    smem_ptr
                    + (
                        fx.Int32(OFF_QK) + qk_r * fx.Int32(QK_STR) + qk_c4 * fx.Int32(4)
                    ),
                    result_type=v4i32_ty,
                )
                _store_raw_v4i32(
                    wsp,
                    ws_base_bytes
                    + (fx.Int32(_WS_QK) + tid * fx.Int32(4)) * fx.Int32(4),
                    qk_vec,
                    0,
                    0,
                )

            if tid < fx.Int32(33):
                sc_val = (tid < fx.Int32(16)).select(
                    lds_f32_rd(OFF_SC + 16 + tid),
                    (tid < fx.Int32(32)).select(
                        lds_f32_rd(OFF_SC + 32 + (tid - fx.Int32(16)) * fx.Int32(3)),
                        lds_f32_rd(OFF_SC + 224),
                    ),
                )
                _store_raw_f32_soff(
                    wsp,
                    ws_base_bytes + (fx.Int32(_WS_SC) + tid) * fx.Int32(4),
                    sc_val,
                    0,
                    0,
                )

    @flyc.jit
    def go(
        x_t: fx.Tensor,
        cw_t: fx.Tensor,
        cs_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        ws_t: fx.Tensor,
        slots_t: fx.Tensor,
        hi_t: fx.Tensor,
        cu_t: fx.Tensor,
        sx_t: fx.Int32,
        scs_seq: fx.Int64,
        scs_dim: fx.Int32,
        scs_tok: fx.Int32,
        cs_slot_span: fx.Int32,
        c_start: fx.Int32,
        stage_chunks: fx.Int32,
        null_block_id: fx.Int32,
        num_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gdp_split_prep_gfx12(
            x_t,
            cw_t,
            cs_t,
            g_t,
            beta_t,
            ws_t,
            slots_t,
            hi_t,
            cu_t,
            sx_t,
            scs_seq,
            scs_dim,
            scs_tok,
            cs_slot_span,
            c_start,
            stage_chunks,
            null_block_id,
        ).launch(grid=(num_blocks,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


# Recurrent scan, gated RMSNorm and state updates.
@functools.cache
def _build_gdp_split_scan(
    H: int,
    K: int,
    V: int,
    U: int,
    IS_GFX12: bool,
    FUSE_ONORM: bool,
    ONORM_MODE: str,
    WS_RD_AUX: int = 0,
    GATE_AUX: int = 0,
):
    assert K == 128 and V == 64 and U == 3
    C = 16
    WAVES = 8
    THREADS = WAVES * 32  # 256
    SCALE = float(K**-0.5)

    Q_DIM = H * K
    K_DIM = H * U * K
    OUT_DIM = H * V
    SO_T = OUT_DIM
    SSM_SLOT_ELEMS = H * V * K
    STORE_AUX = nt_store_aux(IS_GFX12)
    ROW_STEP = 1 if IS_GFX12 else 2

    KT_STR = 12
    W_STR = 68
    Q_STR = 68
    V_STR = 36
    QK_STR = 28
    O_STR = 36

    # Un-aliased LDS = 15,968 dwords = 63,872 B (62.375 KiB <= 64 KiB):
    # Separates OFF_W from OFF_RED and double-buffers OFF_SC (2x80 dw), cutting
    # per-chunk workgroup barriers from 5 down to 3!
    OFF_KT = 0  # 3 * 128 * 12 = 4,608
    OFF_Q = 4608  # 16 * 68 = 1,088
    OFF_U = 5696  # 48 * 36 = 1,728
    OFF_QK = 7424  # 16 * 28 = 448
    OFF_SC = (
        7872  # 2 * 80 = 160 dwords (ping-pong eg[0..15], dec_t[16..63], exp_glast[64])
    )
    SC_STRIDE = 80
    OFF_W = 8032  # 48 * 68 = 3,264
    OFF_RED = 11296  # 4 * 64 * 16 = 4,096 (un-aliased from OFF_W!)
    OFF_O_STG = 15392  # 16 * 36 = 576
    TOTAL_LDS_DW = OFF_O_STG + C * O_STR  # 15,968 i32 = 63,872 B

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gdp_split_scan_gfx12(
        x_t: fx.Tensor,
        cs_t: fx.Tensor,
        ws_t: fx.Tensor,
        gate_t: fx.Tensor,
        ow_t: fx.Tensor,
        ssm_t: fx.Tensor,
        o_t: fx.Tensor,
        slots_t: fx.Tensor,
        hi_t: fx.Tensor,
        cu_t: fx.Tensor,
        sx_t: fx.Int32,
        sgate_t: fx.Int32,
        scs_seq: fx.Int64,
        scs_dim: fx.Int32,
        scs_tok: fx.Int32,
        cs_slot_span: fx.Int32,
        sssm_seq: fx.Int64,
        rms_eps: fx.Float32,
        c_start: fx.Int32,
        stage_chunks: fx.Int32,
        is_first: fx.Int32,
        is_last: fx.Int32,
        null_block_id: fx.Int32,
    ):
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

        cup = fx.get_iter(fx.rocdl.make_buffer_tensor(cu_t))
        slotsp = fx.get_iter(fx.rocdl.make_buffer_tensor(slots_t))
        hip = fx.get_iter(fx.rocdl.make_buffer_tensor(hi_t))
        bos = fx.rocdl.s_buffer_load(cup, seq)
        eos = fx.rocdl.s_buffer_load(cup, seq + fx.Int32(1))
        seq_len = eos - bos
        slot = _raw_load_i32_scalar(slotsp, seq)
        has_init = _raw_load_u8(hip, seq) != fx.Int32(0)

        if (seq_len > fx.Int32(0)) & (slot != null_block_id):
            n_chunks_tot = (seq_len + fx.Int32(C - 1)) // fx.Int32(C)
            rem_c = n_chunks_tot - c_start
            n_iter = (rem_c <= fx.Int32(0)).select(
                fx.Int32(0),
                (rem_c < stage_chunks).select(rem_c, stage_chunks),
            )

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

            if n_iter > fx.Int32(0):
                state = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(4)]
                h_state_base = h * fx.Int32(V * K)
                v_mine = wv * fx.Int32(16) + cc
                k_half_base = wk * fx.Int32(64)
                h_base_bytes = (
                    h_state_base + v_mine * fx.Int32(K) + k_half_base + half_r
                ) * fx.Int32(4)
                zero_v8f = fx.Vector.from_elements(
                    [fx.Float32(0.0) for _ in range_constexpr(8)], fx.Float32
                )

                load_ssm = (is_first == fx.Int32(0)) | has_init
                if load_ssm:
                    ssm_view_init = fx.make_view(
                        fx.get_iter(ssm_t) + fx.Int64(slot) * sssm_seq,
                        fx.make_layout(SSM_SLOT_ELEMS, 1),
                    )
                    ssmp_init = fx.get_iter(
                        fx.rocdl.make_buffer_tensor(ssm_view_init, max_size=False)
                    )
                    for kt_l in range_constexpr(4):
                        if const_expr(IS_GFX12):
                            v_lo = _raw_load_v4i32(
                                ssmp_init, h_base_bytes, (kt_l * 16) * 4, 0
                            )
                            v_hi = _raw_load_v4i32(
                                ssmp_init, h_base_bytes, (kt_l * 16 + 4) * 4, 0
                            )
                            vals = [
                                v_lo[i].bitcast(fx.Float32) for i in range_constexpr(4)
                            ] + [
                                v_hi[i].bitcast(fx.Float32) for i in range_constexpr(4)
                            ]
                        else:
                            vals = [
                                _raw_load_f32_soff(
                                    ssmp_init, h_base_bytes, (kt_l * 16 + 2 * j) * 4, 0
                                )
                                for j in range_constexpr(8)
                            ]
                        state[kt_l].store(fx.Vector.from_elements(vals, fx.Float32))
                else:
                    for kt_l in range_constexpr(4):
                        state[kt_l].store(zero_v8f)

                wsp = fx.get_iter(fx.rocdl.make_buffer_tensor(ws_t))
                ws_sh_base = bid * stage_chunks * fx.Int32(_WS_SLOT_BYTES)

                def load_tile_row(base_off, stride_dw, row_tile, k_tile):
                    off = (
                        base_off
                        + (row_tile * fx.Int32(16) + cc) * fx.Int32(stride_dw)
                        + k_tile * fx.Int32(8)
                    )
                    if const_expr(IS_GFX12):
                        o12 = off + half * fx.Int32(4)
                        return fx.Vector.from_elements(
                            [smem[o12 + fx.Int32(i)] for i in range_constexpr(4)],
                            fx.Int32,
                        )
                    return fx.Vector.from_elements(
                        [smem[off + fx.Int32(i)] for i in range_constexpr(8)], fx.Int32
                    )

                is_even_cc = (cc & 1) == 0
                is_hi_cc = (cc & 1) != 0
                v_col_dw_u = wv * fx.Int32(8) + (cc >> 1)
                red_row_base = (
                    fx.Int32(OFF_RED)
                    + wv * fx.Int32(64 * 16)
                    + half_r * fx.Int32(16)
                    + cc
                )
                u_row_base = fx.Int32(OFF_U) + half_r * fx.Int32(V_STR) + v_col_dw_u
                o_row_base = fx.Int32(OFF_O_STG) + half_r * fx.Int32(O_STR) + v_col_dw_u
                sc_eg_base = fx.Int32(OFF_SC) + half_r
                sc_dec_base = fx.Int32(OFF_SC + 16) + half_r

                kl = tid & 15
                kr0 = tid >> 4
                qk_r_t = _div6_u((tid < fx.Int32(96)).select(tid, fx.Int32(0)))
                qk_c4_t = (tid < fx.Int32(96)).select(
                    tid, fx.Int32(0)
                ) - qk_r_t * fx.Int32(6)

                def issue_wquqk_sc(cl_idx):
                    wb = ws_sh_base + cl_idx * fx.Int32(_WS_SLOT_BYTES)
                    w_vecs = [
                        _raw_load_v4i32(
                            wsp,
                            wb
                            + (
                                fx.Int32(_WS_W)
                                + (fx.Int32(it * 256) + tid) * fx.Int32(4)
                            )
                            * fx.Int32(4),
                            0,
                            WS_RD_AUX,
                        )
                        for it in range_constexpr(3)
                    ]
                    q_vec = _raw_load_v4i32(
                        wsp,
                        wb + (fx.Int32(_WS_Q) + tid * fx.Int32(4)) * fx.Int32(4),
                        0,
                        WS_RD_AUX,
                    )
                    u_v0 = _raw_load_v4i32(
                        wsp,
                        wb + (fx.Int32(_WS_U) + tid * fx.Int32(4)) * fx.Int32(4),
                        0,
                        WS_RD_AUX,
                    )
                    u1_idx = (tid < fx.Int32(128)).select(
                        fx.Int32(256) + tid, fx.Int32(0)
                    )
                    u_v1 = _raw_load_v4i32(
                        wsp,
                        wb + (fx.Int32(_WS_U) + u1_idx * fx.Int32(4)) * fx.Int32(4),
                        0,
                        WS_RD_AUX,
                    )
                    qk_idx = (tid < fx.Int32(96)).select(tid, fx.Int32(0))
                    qk_v = _raw_load_v4i32(
                        wsp,
                        wb + (fx.Int32(_WS_QK) + qk_idx * fx.Int32(4)) * fx.Int32(4),
                        0,
                        WS_RD_AUX,
                    )
                    sc_idx = (tid < fx.Int32(33)).select(tid, fx.Int32(0))
                    sc_v = _raw_load_f32_soff(
                        wsp,
                        wb + (fx.Int32(_WS_SC) + sc_idx) * fx.Int32(4),
                        0,
                        WS_RD_AUX,
                    )
                    return w_vecs, q_vec, u_v0, u_v1, qk_v, sc_v

                def store_wquqk_sc(pkt, sc_slot):
                    w_vecs, q_vec, u_v0, u_v1, qk_v, sc_v = pkt
                    sc_base = fx.Int32(OFF_SC) + sc_slot * fx.Int32(SC_STRIDE)
                    for it in range_constexpr(3):
                        vi = fx.Int32(it * 256) + tid
                        fx.ptr_store(
                            w_vecs[it],
                            smem_ptr
                            + (
                                fx.Int32(OFF_W)
                                + (vi >> 4) * fx.Int32(W_STR)
                                + (vi & 15) * fx.Int32(4)
                            ),
                        )
                    fx.ptr_store(
                        q_vec,
                        smem_ptr
                        + (fx.Int32(OFF_Q) + kr0 * fx.Int32(Q_STR) + kl * fx.Int32(4)),
                    )
                    fx.ptr_store(
                        u_v0,
                        smem_ptr
                        + (
                            fx.Int32(OFF_U)
                            + (tid >> 3) * fx.Int32(V_STR)
                            + (tid & 7) * fx.Int32(4)
                        ),
                    )
                    if tid < fx.Int32(128):
                        vi1 = fx.Int32(256) + tid
                        fx.ptr_store(
                            u_v1,
                            smem_ptr
                            + (
                                fx.Int32(OFF_U)
                                + (vi1 >> 3) * fx.Int32(V_STR)
                                + (vi1 & 7) * fx.Int32(4)
                            ),
                        )
                    if tid < fx.Int32(96):
                        fx.ptr_store(
                            qk_v,
                            smem_ptr
                            + (
                                fx.Int32(OFF_QK)
                                + qk_r_t * fx.Int32(QK_STR)
                                + qk_c4_t * fx.Int32(4)
                            ),
                        )
                    if tid < fx.Int32(16):
                        lds_f32_wr(sc_base + tid, sc_v)
                    elif tid < fx.Int32(32):
                        s3 = (tid - fx.Int32(16)) * fx.Int32(3)
                        lds_f32_wr(sc_base + fx.Int32(16) + s3, sc_v)
                        lds_f32_wr(sc_base + fx.Int32(16) + s3 + fx.Int32(1), sc_v)
                        lds_f32_wr(sc_base + fx.Int32(16) + s3 + fx.Int32(2), sc_v)
                    elif tid == fx.Int32(32):
                        lds_f32_wr(sc_base + fx.Int32(64), sc_v)

                # Hoist o_norm weights + buffer descriptors outside chunk loop
                op_loc = fx.get_iter(fx.rocdl.make_buffer_tensor(o_t))
                o_tok_t = tid >> 3
                o_c4_t = tid & 7
                gate_reg = fx.make_rmem_tensor(4, fx.Int32)
                if const_expr(FUSE_ONORM):
                    gatep_loc = fx.get_iter(fx.rocdl.make_buffer_tensor(gate_t))
                    owp_loc = fx.get_iter(fx.rocdl.make_buffer_tensor(ow_t))
                    wv4_hoist = _raw_load_v4i32(
                        owp_loc,
                        (h * fx.Int32(64) + o_c4_t * fx.Int32(8)) * fx.Int32(2),
                        0,
                        0,
                    )

                # Load chunk 0 packet into LDS (SC slot 0)
                store_wquqk_sc(issue_wquqk_sc(fx.Int32(0)), fx.Int32(0))
                barrier()

                for c_local in range(n_iter):
                    c_idx = c_start + c_local
                    c0 = c_idx * fx.Int32(C)
                    rem = seq_len - c0
                    lc = (rem < fx.Int32(C)).select(rem, fx.Int32(C))
                    sc_cur_off = (c_local & fx.Int32(1)) * fx.Int32(SC_STRIDE)

                    # Issue KT[c_local] load from MALL + gate[c_local] prefetch
                    # overlapped with Phase 5a
                    wb_cur = ws_sh_base + c_local * fx.Int32(_WS_SLOT_BYTES)
                    kt_vecs = [
                        _raw_load_v4i32(
                            wsp,
                            wb_cur
                            + (
                                fx.Int32(_WS_KT)
                                + (fx.Int32(it * 256) + tid) * fx.Int32(4)
                            )
                            * fx.Int32(4),
                            0,
                            WS_RD_AUX,
                        )
                        for it in range_constexpr(3)
                    ]
                    if const_expr(FUSE_ONORM):  # noqa: SIM102
                        if tid < fx.Int32(128):  # noqa: SIM102
                            if o_tok_t < lc:
                                g_otok_p = bos + c0 + o_tok_t
                                gate_reg.store(
                                    _raw_load_v4i32(
                                        gatep_loc,
                                        (
                                            g_otok_p * sgate_t
                                            + h * fx.Int32(64)
                                            + o_c4_t * fx.Int32(8)
                                        )
                                        * fx.Int32(2),
                                        0,
                                        GATE_AUX,
                                    )
                                )
                    fx.rocdl.sched_barrier(0)

                    # ---- Phase 5a: W@S^T + Q@S^T (16 WMMAs/wave) ----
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

                    # Store prefetched KT[c_local] into OFF_KT + wk==1 reduction into
                    # OFF_RED
                    # (OFF_RED is un-aliased from OFF_W -> single barrier covers both!)
                    for it in range_constexpr(3):
                        vi = fx.Int32(it * 256) + tid
                        fx.ptr_store(
                            kt_vecs[it],
                            smem_ptr
                            + (
                                fx.Int32(OFF_KT)
                                + (vi >> 1) * fx.Int32(KT_STR)
                                + (vi & 1) * fx.Int32(4)
                            ),
                        )

                    if wk == 1:
                        for rb, wv_vec in ((0, ws0), (1, ws1), (2, ws2), (3, qs)):
                            for j in range_constexpr(8):
                                lds_f32_wr(
                                    red_row_base
                                    + fx.Int32((rb * 16 + j * ROW_STEP) * 16),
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
                                    u_row_base
                                    + fx.Int32((rb * 16 + j * ROW_STEP) * V_STR)
                                ]
                                for j in range_constexpr(8)
                            ]
                            wso_rb = [
                                lds_f32_rd(
                                    red_row_base
                                    + fx.Int32((rb * 16 + j * ROW_STEP) * 16)
                                )
                                for j in range_constexpr(8)
                            ]
                            qk_rb = load_tile_row(
                                OFF_QK, QK_STR, fx.Int32(0), fx.Int32(rb)
                            )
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
                            lds_f32_rd(
                                red_row_base + fx.Int32((48 + j * ROW_STEP) * 16)
                            )
                            for j in range_constexpr(8)
                        ]
                        egq_all = [
                            lds_f32_rd(sc_eg_base + sc_cur_off + fx.Int32(j * ROW_STEP))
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
                                    red_row_base
                                    + fx.Int32((rb * 16 + j * ROW_STEP) * 16),
                                    vn_all[rb][j],
                                )
                        if is_even_cc:
                            for j in range_constexpr(8):
                                s_o[o_row_base + fx.Int32(j * ROW_STEP * O_STR)] = (
                                    o_packed[j]
                                )

                    barrier()

                    # Prefetch next chunk's [W, Q, U, QK, SC] overlapped with o_norm +
                    # S^T WMMAs
                    has_nxt = (c_local + fx.Int32(1)) < n_iter
                    nxt_cl = has_nxt.select(c_local + fx.Int32(1), fx.Int32(0))
                    nxt_pkt = issue_wquqk_sc(nxt_cl)
                    fx.rocdl.sched_barrier(0)

                    # Output store or Fused Gated Output RMSNorm (using prefetched gate
                    # & hoisted weights)
                    if const_expr(FUSE_ONORM):
                        if tid < fx.Int32(128):  # noqa: SIM102
                            if o_tok_t < lc:
                                ob = (
                                    fx.Int32(OFF_O_STG)
                                    + o_tok_t * fx.Int32(O_STR)
                                    + o_c4_t * fx.Int32(4)
                                )
                                ov4 = fx.Vector.from_elements(
                                    [
                                        smem[ob + fx.Int32(j)]
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                                g_otok = bos + c0 + o_tok_t
                                out_v4 = _onorm_v4i32_math(
                                    ov4, gate_reg.load(), wv4_hoist, rms_eps, ONORM_MODE
                                )
                                _store_raw_v4i32(
                                    op_loc,
                                    (
                                        g_otok * fx.Int32(SO_T)
                                        + h * fx.Int32(64)
                                        + o_c4_t * fx.Int32(8)
                                    )
                                    * fx.Int32(2),
                                    out_v4,
                                    0,
                                    STORE_AUX,
                                )
                    else:
                        if tid < fx.Int32(128):  # noqa: SIM102
                            if o_tok_t < lc:
                                ob = (
                                    fx.Int32(OFF_O_STG)
                                    + o_tok_t * fx.Int32(O_STR)
                                    + o_c4_t * fx.Int32(4)
                                )
                                ov4 = fx.Vector.from_elements(
                                    [
                                        smem[ob + fx.Int32(j)]
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                                g_otok = bos + c0 + o_tok_t
                                _store_raw_v4i32(
                                    op_loc,
                                    (
                                        g_otok * fx.Int32(SO_T)
                                        + h * fx.Int32(64)
                                        + o_c4_t * fx.Int32(8)
                                    )
                                    * fx.Int32(2),
                                    ov4,
                                    0,
                                    STORE_AUX,
                                )

                    # ---- Phase 5c: Update FP32 state S^T (12 WMMAs/wave) ----
                    exp_glast = lds_f32_rd(fx.Int32(OFF_SC + 64) + sc_cur_off)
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
                            lds_f32_rd(
                                sc_dec_base
                                + sc_cur_off
                                + fx.Int32(st * 16 + j * ROW_STEP)
                            )
                            for j in range_constexpr(8)
                        ]
                        vdec = [vn_rd[j] * dg_rd[j] for j in range_constexpr(8)]
                        b_vd = _acc_to_wmma_b(vdec, half, IS_GFX12)
                        kt_st_base = OFF_KT + st * 128 * KT_STR
                        for kt_l in range_constexpr(4):
                            kt_g = wk * fx.Int32(4) + fx.Int32(kt_l)
                            kt_a = load_tile_row(kt_st_base, KT_STR, kt_g, fx.Int32(0))
                            state[kt_l].store(
                                _wmma_bf16_16x16x16(
                                    kt_a, b_vd, state[kt_l].load(), IS_GFX12
                                )
                            )

                    # OFF_W/Q/U/QK are dead since Phase 5b barrier, OFF_SC is double-
                    # buffered,
                    # and OFF_RED/OFF_O_STG are un-aliased -> write next packet directly
                    if has_nxt:
                        store_wquqk_sc(nxt_pkt, (c_local + fx.Int32(1)) & fx.Int32(1))
                        barrier()

                # ---- Store FP32 ssm_state in-place ----
                ssm_view_fin = fx.make_view(
                    fx.get_iter(ssm_t) + fx.Int64(slot) * sssm_seq,
                    fx.make_layout(SSM_SLOT_ELEMS, 1),
                )
                ssmp_fin = fx.get_iter(
                    fx.rocdl.make_buffer_tensor(ssm_view_fin, max_size=False)
                )
                for kt_l in range_constexpr(4):
                    s_fin = state[kt_l].load()
                    if const_expr(IS_GFX12):
                        v_lo = fx.Vector.from_elements(
                            [s_fin[i].bitcast(fx.Int32) for i in range_constexpr(4)],
                            fx.Int32,
                        )
                        v_hi = fx.Vector.from_elements(
                            [
                                s_fin[i + 4].bitcast(fx.Int32)
                                for i in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        _store_raw_v4i32(
                            ssmp_fin, h_base_bytes, v_lo, (kt_l * 16) * 4, 0
                        )
                        _store_raw_v4i32(
                            ssmp_fin, h_base_bytes, v_hi, (kt_l * 16 + 4) * 4, 0
                        )
                    else:
                        for j in range_constexpr(8):
                            _store_raw_f32_soff(
                                ssmp_fin,
                                h_base_bytes,
                                s_fin[j],
                                (kt_l * 16 + 2 * j) * 4,
                                0,
                            )

            # ---- Race-free conv_state epilogue on the final stage ----
            if is_last != fx.Int32(0):
                xp_e = fx.get_iter(fx.rocdl.make_buffer_tensor(x_t))
                cs_view_e = fx.make_view(
                    fx.get_iter(cs_t) + fx.Int64(slot) * scs_seq,
                    fx.make_layout(cs_slot_span, 1),
                )
                csp_e = fx.get_iter(
                    fx.rocdl.make_buffer_tensor(cs_view_e, max_size=False)
                )
                q_ch0 = h * fx.Int32(K)
                k_ch0 = fx.Int32(Q_DIM) + h * fx.Int32(U * K)
                v_ch0 = fx.Int32(Q_DIM + K_DIM) + h * fx.Int32(U * V)

                # 704 channels per head -> 3 iters x 256 threads = 768 >= 704!
                # Each thread handles 1 channel per iter, all 3 time slots (0, 1, 2)
                # read into registers FIRST -> zero aliasing on in-place shift when
                # seq_len < 3
                for ci in range_constexpr(3):
                    local_ch = fx.Int32(ci * 256) + tid
                    if local_ch < fx.Int32(704):
                        g_ch = (local_ch < fx.Int32(128)).select(
                            q_ch0 + local_ch,
                            (local_ch < fx.Int32(512)).select(
                                k_ch0 + (local_ch - fx.Int32(128)),
                                v_ch0 + (local_ch - fx.Int32(512)),
                            ),
                        )
                        vals_3 = []
                        for p in range_constexpr(3):
                            rel = seq_len - fx.Int32(3 - p)
                            in_x = rel >= fx.Int32(0)
                            x_tok = bos + in_x.select(rel, fx.Int32(0))
                            v_x = _raw_load_u16_bits(xp_e, x_tok * sx_t + g_ch, 0)
                            old_p = fx.Int32(p) + seq_len
                            in_old = (~in_x) & has_init & (old_p < fx.Int32(3))
                            v_old = in_old.select(
                                _raw_load_u16_bits(
                                    csp_e, g_ch * scs_dim + old_p * scs_tok, 0
                                ),
                                fx.Int32(0),
                            )
                            vals_3.append(in_x.select(v_x, v_old))
                        for p in range_constexpr(3):
                            _store_raw_u16_bits(
                                csp_e,
                                g_ch * scs_dim + fx.Int32(p) * scs_tok,
                                vals_3[p],
                                0,
                            )

    @flyc.jit
    def go(
        x_t: fx.Tensor,
        cs_t: fx.Tensor,
        ws_t: fx.Tensor,
        gate_t: fx.Tensor,
        ow_t: fx.Tensor,
        ssm_t: fx.Tensor,
        o_t: fx.Tensor,
        slots_t: fx.Tensor,
        hi_t: fx.Tensor,
        cu_t: fx.Tensor,
        sx_t: fx.Int32,
        sgate_t: fx.Int32,
        scs_seq: fx.Int64,
        scs_dim: fx.Int32,
        scs_tok: fx.Int32,
        cs_slot_span: fx.Int32,
        sssm_seq: fx.Int64,
        rms_eps: fx.Float32,
        c_start: fx.Int32,
        stage_chunks: fx.Int32,
        is_first: fx.Int32,
        is_last: fx.Int32,
        null_block_id: fx.Int32,
        num_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gdp_split_scan_gfx12(
            x_t,
            cs_t,
            ws_t,
            gate_t,
            ow_t,
            ssm_t,
            o_t,
            slots_t,
            hi_t,
            cu_t,
            sx_t,
            sgate_t,
            scs_seq,
            scs_dim,
            scs_tok,
            cs_slot_span,
            sssm_seq,
            rms_eps,
            c_start,
            stage_chunks,
            is_first,
            is_last,
            null_block_id,
        ).launch(grid=(num_blocks,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, go)


def _flat_span_view(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous():
        return t.view(-1)
    span = 1 + sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()) if sz > 0)
    return t.as_strided((span,), (1,))


def gdp_conv_norm_prefill_supported(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    gate: torch.Tensor,
    o_norm_weight: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    heads: int = 12,
) -> bool:
    tokens = mixed_qkv.shape[0]
    conv_dim = heads * (128 + 3 * 128 + 3 * 64)  # 8448 for H=12
    out_dim = heads * 64  # 768 for H=12
    if (
        tokens != 4096
        or mixed_qkv.shape != (tokens, conv_dim)
        or conv_weight.shape != (conv_dim, 4)
        or not conv_weight.is_contiguous()
        or conv_state.ndim != 3
        or conv_state.shape[1] != conv_dim
        or conv_state.shape[2] < 3
        or g.shape != (tokens, heads)
        or beta.shape != (tokens, heads, 3)
        or ssm_state.ndim != 4
        or ssm_state.shape[1:] != (heads, 64, 128)
        or output.shape != (tokens, out_dim)
        or not output.is_contiguous()
        or cu_seqlens.ndim != 1
        or cu_seqlens.numel() != 2
    ):
        return False

    if (
        gate is None
        or o_norm_weight is None
        or gate.shape != (tokens, out_dim)
        or o_norm_weight.shape != (out_dim,)
        or not o_norm_weight.is_contiguous()
        or gate.dtype != torch.bfloat16
        or o_norm_weight.dtype != torch.bfloat16
        or gate.stride(-1) != 1
        or gate.stride(0) % 8 != 0
        or gate.storage_offset() % 8 != 0
    ):
        return False
    if any(
        t.dtype != torch.bfloat16 for t in (mixed_qkv, conv_weight, conv_state, output)
    ):
        return False
    if ssm_state.dtype != torch.float32 or tuple(ssm_state.stride()[1:]) != (
        64 * 128,
        128,
        1,
    ):
        return False
    if mixed_qkv.stride(-1) != 1 or mixed_qkv.stride(0) % 8 != 0:
        return False
    checks = [(mixed_qkv, 2), (output, 2), (g, 4), (beta, 4)]
    checks.append((gate, 2))
    for t, elem_sz in checks:
        span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        if max(span, t.numel()) * elem_sz >= (1 << 31):
            return False
    return True


def gdp_conv_norm_prefill_flydsl(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    gate: torch.Tensor,
    o_norm_weight: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-5,
    null_block_id: int = 0,
) -> torch.Tensor:
    """In-place fused causal_conv1d + GDP chunk prefill and gated RMSNorm."""
    tokens = mixed_qkv.shape[0]
    heads = g.shape[1]
    if not tokens:
        return output

    g_f32 = (
        g
        if (g.dtype == torch.float32 and g.is_contiguous())
        else g.float().contiguous()
    )
    beta_f32 = (
        beta
        if (beta.dtype == torch.float32 and beta.is_contiguous())
        else beta.float().contiguous()
    )
    cu_i32 = (
        cu_seqlens
        if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous())
        else cu_seqlens.to(torch.int32).contiguous()
    )
    slots_i32 = (
        cache_indices
        if (cache_indices.dtype == torch.int32 and cache_indices.is_contiguous())
        else cache_indices.to(torch.int32).contiguous()
    )
    hi_u8 = (
        has_initial_state.view(torch.uint8).contiguous()
        if has_initial_state.dtype == torch.bool
        else has_initial_state.to(torch.uint8).contiguous()
    )
    N = cu_i32.numel() - 1

    cs_flat = torch.as_strided(
        conv_state,
        (conv_state.untyped_storage().nbytes() // 2 - conv_state.storage_offset(),),
        (1,),
        conv_state.storage_offset(),
    )
    cs_slot_span = (
        1
        + (conv_state.shape[1] - 1) * conv_state.stride(1)
        + (conv_state.shape[2] - 1) * conv_state.stride(2)
    )
    ssm_flat = torch.as_strided(
        ssm_state,
        (ssm_state.untyped_storage().nbytes() // 4 - ssm_state.storage_offset(),),
        (1,),
        ssm_state.storage_offset(),
    )

    x_view = _flat_span_view(mixed_qkv)
    gate_view = _flat_span_view(gate)
    ow_view = o_norm_weight
    sgate_t = gate.stride(0)
    stream = torch.cuda.current_stream(mixed_qkv.device)

    # 2-kernel MALL-tiled chunk-parallel execution
    max_chunks = (tokens + 15) // 16
    stage_chunks = 64
    ws = output.new_empty((N * stage_chunks * heads * _WS_SLOT_DW,), dtype=torch.int32)
    prep_fn = _build_gdp_split_prep(heads, 128, 64, 3, True, "fdot2", 1)
    scan_fn = _build_gdp_split_scan(heads, 128, 64, 3, True, True, "fla", 1, 1)

    c_start = 0
    while c_start < max_chunks:
        cur_sc = min(stage_chunks, max_chunks - c_start)
        is_first = 1 if c_start == 0 else 0
        is_last = 1 if (c_start + cur_sc >= max_chunks) else 0
        prep_fn(
            x_view,
            conv_weight,
            cs_flat,
            g_f32,
            beta_f32,
            ws,
            slots_i32,
            hi_u8,
            cu_i32,
            mixed_qkv.stride(0),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            cs_slot_span,
            c_start,
            cur_sc,
            int(null_block_id),
            N * cur_sc * heads,
            stream,
        )
        scan_fn(
            x_view,
            cs_flat,
            ws,
            gate_view,
            ow_view,
            ssm_flat,
            output,
            slots_i32,
            hi_u8,
            cu_i32,
            mixed_qkv.stride(0),
            sgate_t,
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            cs_slot_span,
            ssm_state.stride(0),
            float(rms_norm_eps),
            c_start,
            cur_sc,
            is_first,
            is_last,
            int(null_block_id),
            N * heads,
            stream,
        )
        c_start += cur_sc
    return output


def try_prefill(layer, meta, mixed_qkv, gate_logits, gate, output) -> bool:
    slots = meta.prefill_state_indices
    starts = meta.prefill_query_start_loc
    initial = meta.prefill_has_initial_state
    if slots is None or starts is None or initial is None:
        return False
    n = meta.num_prefill_tokens
    conv_state, conv_weight = layer._conv_state_and_weight()
    g, beta = layer._gates(gate_logits[:n])
    tensors = (
        mixed_qkv[:n],
        conv_weight,
        conv_state,
        gate[:n],
        layer.o_norm.weight,
        g,
        beta,
        layer.kv_cache[1],
    )
    if not gdp_conv_norm_prefill_supported(*tensors, output[:n], starts[:2]):
        return False
    gdp_conv_norm_prefill_flydsl(
        *tensors,
        slots[:1],
        initial[:1],
        starts[:2],
        output[:n],
        rms_norm_eps=layer.o_norm.eps,
    )
    output[n:].zero_()
    return True
