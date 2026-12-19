# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL gfx950 GDP decode/verify step for NemoChonk-Nano speculative windows.

Same semantics and bits as `rdna_decode._gdp_step` on the speculative path: per
(sequence, head, value-row tile) the window starts from slot slots[seq, accepted - 1];
every token applies the softplus decay, three sequential Householder (delta-rule)
updates with L2-normalised keys, stores the state snapshot to slots[seq, step] (if >
0) and the readout with the scaled, normalised query. Graph-padding rows are zeroed; a
null initial slot writes zero outputs and no state. Bit-exact with the Triton kernel
by construction (checked against it on every finite bf16 gate value with every layer's
A_log / dt_bias): the reduction trees are Triton's (squared norms: pairs (d, d+1),
then d-bits 4,3,2,1,5,6; state dots: in-lane (p0+p2)+(p1+p3), then lanes xor
16,8,4,2,1), the kernel is compiled with fp contraction as Triton's AMD backend does
(fp-contract=fast), exp2 follows its underflow-range lowering, divisions are IEEE (one
true division per divisor plus the exact Markstein correction), and softplus is the
gfx950 instruction sequence Triton emits for `where(dt > 20, dt, log1p(exp(dt)))` (its
bundled ocml log1p) as inline assembly.

Work split: a block (W waves) owns (64 / LPR) * W * VITER value rows of one head of
one sequence. The window's keys and query are normalised once per block (one vector
per half-wave) and its gates once (first wave), shared through LDS; each state row is
then carried through the window by LPR lanes holding 128 / LPR fp32 each (LPR = 32 for
the latency-bound single-sequence case, 8 otherwise: 4x less cross-lane reduction work
per element, the batched kernel being VALU-bound). Every input and the slot row are
loaded before the recurrence, so no load waits behind the per-step snapshot / output
stores; stores are masked with out-of-range buffer offsets, so the only
synchronisation is one barrier.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

_DEFAULT_STREAM = fx.Stream(None)
_LOG2E = 1.4426950408889634
_NEG_LOG2E = -1.4426950408889634
_QSCALE = 128.0**-0.5
MAX_WINDOW = 4

# Deployed softplus `where(dt > 20, dt, log1p(exp(dt)))` exactly as Triton's AMD
# backend emits it for gfx950
# (Triton-bundled ocml log1p, fp-contract=fast): the instruction sequence of a
# softplus-only Triton kernel, dt in
# v18, result in v0. Kept verbatim so every input maps to the deployed bits (the
# toolkit LLVM and ocml differ in ulps).
_SOFTPLUS_ASM = """s_mov_b32 s5, 0xc2fc0000
v_mov_b32_e32 v2, 0x42800000
v_not_b32_e32 v3, 63
s_mov_b32 s6, 0x3f2aaaab
v_mov_b32_e32 v11, 0x3ecc95a3
s_mov_b32 s0, 0x3f317218
s_mov_b32 s1, 2.0
s_mov_b32 s7, 0x7f800000
v_mov_b32_e32 v17, 0x7f800000
s_mov_b32 s11, 0x33800000
s_mov_b32 s4, 0x41a00000
v_mul_f32_e32 v0, 0x3fb8aa3b, v18
v_cmp_gt_f32_e32 vcc, s5, v0
s_nop 1
v_cndmask_b32_e32 v0, 0, v2, vcc
v_fmac_f32_e32 v0, 0x3fb8aa3b, v18
v_exp_f32_e32 v0, v0
v_cndmask_b32_e32 v1, 0, v3, vcc
v_ldexp_f32 v19, v0, v1
v_add_f32_e32 v2, 1.0, v19
v_add_f32_e32 v3, -1.0, v2
v_cvt_f64_f32_e32 v[0:1], v2
v_frexp_mant_f32_e32 v4, v2
v_sub_f32_e32 v5, v3, v2
v_frexp_exp_i32_f64_e32 v0, v[0:1]
v_cmp_gt_f32_e32 vcc, s6, v4
v_sub_f32_e32 v3, v19, v3
v_add_f32_e32 v1, 1.0, v5
v_subbrev_co_u32_e32 v4, vcc, 0, v0, vcc
v_add_f32_e32 v1, v3, v1
v_sub_u32_e32 v3, 0, v4
v_ldexp_f32 v2, v2, v3
v_cvt_f32_i32_e32 v0, v4
v_add_f32_e32 v4, -1.0, v2
v_add_f32_e32 v5, 1.0, v2
v_ldexp_f32 v1, v1, v3
v_add_f32_e32 v3, 1.0, v4
v_add_f32_e32 v6, -1.0, v5
v_sub_f32_e32 v3, v2, v3
v_sub_f32_e32 v2, v2, v6
v_add_f32_e32 v6, v1, v3
v_add_f32_e32 v1, v1, v2
v_add_f32_e32 v12, v5, v1
v_rcp_f32_e32 v13, v12
v_add_f32_e32 v3, v4, v6
v_sub_f32_e32 v2, v5, v12
v_sub_f32_e32 v4, v4, v3
v_add_f32_e32 v1, v1, v2
v_mul_f32_e32 v2, v3, v13
v_add_f32_e32 v10, v6, v4
v_mul_f32_e32 v4, v12, v2
v_fma_f32 v6, v2, v12, -v4
v_fmac_f32_e32 v6, v2, v1
v_fma_f32 v2, v12, v2, v6
v_sub_f32_e32 v5, v3, v2
v_mov_b32_e32 v7, v2
v_pk_add_f32 v[8:9], v[2:3], v[4:5] neg_lo:[0,1] neg_hi:[0,1]
v_cmp_neq_f32_e32 vcc, s7, v19
v_pk_add_f32 v[6:7], v[8:9], v[6:7] neg_lo:[0,1] neg_hi:[0,1]
s_nop 0
v_add_f32_e32 v2, v10, v7
v_add_f32_e32 v6, v6, v2
v_add_f32_e32 v7, v5, v6
v_mul_f32_e32 v9, v13, v7
v_mul_f32_e32 v4, v12, v9
v_fma_f32 v8, v9, v12, -v4
v_sub_f32_e32 v5, v5, v7
v_fmac_f32_e32 v8, v9, v1
v_fma_f32 v2, v3, v13, v9
v_add_f32_e32 v14, v6, v5
v_fma_f32 v6, v12, v9, v8
v_fma_f32 v3, -v3, v13, v2
v_sub_f32_e32 v5, v7, v6
v_fma_f32 v10, v13, v7, -v3
v_mov_b32_e32 v9, v6
v_pk_add_f32 v[6:7], v[6:7], v[4:5] neg_lo:[0,1] neg_hi:[0,1]
s_nop 0
v_pk_add_f32 v[6:7], v[6:7], v[8:9] neg_lo:[0,1] neg_hi:[0,1]
s_nop 0
v_add_f32_e32 v1, v14, v7
v_add_f32_e32 v1, v6, v1
v_add_f32_e32 v1, v5, v1
v_fmac_f32_e32 v10, v13, v1
v_add_f32_e32 v1, v2, v10
v_mul_f32_e32 v7, v1, v1
v_pk_mul_f32 v[4:5], v[0:1], s[0:1]
v_fmac_f32_e32 v11, 0x3e9b6dac, v7
v_mul_f32_e32 v9, v1, v7
v_fma_f32 v8, v0, s0, -v4
v_mov_b32_e32 v3, v5
v_fmaak_f32 v5, v7, v11, 0x3f2aaada
v_fmamk_f32 v8, v0, 0xb102e308, v8
v_mul_f32_e32 v9, v9, v5
v_pk_fma_f32 v[12:13], v[0:1], s[0:1], v[8:9]
v_mov_b32_e32 v6, v1
v_mov_b32_e32 v7, v13
v_mov_b32_e32 v11, v9
v_pk_add_f32 v[2:3], v[6:7], v[2:3] neg_lo:[0,1] neg_hi:[0,1]
v_pk_mov_b32 v[14:15], v[12:13], v[12:13] op_sel:[1,0]
v_pk_add_f32 v[2:3], v[10:11], v[2:3] neg_lo:[0,1] neg_hi:[0,1]
v_pk_fma_f32 v[0:1], v[0:1], s[0:1], v[12:13] neg_lo:[1,0,0] neg_hi:[1,0,0]
v_fmac_f32_e32 v3, 2.0, v2
v_mov_b32_e32 v5, v3
v_mov_b32_e32 v6, v14
v_mov_b32_e32 v14, v3
v_pk_add_f32 v[2:3], v[12:13], v[4:5]
v_mov_b32_e32 v9, v12
v_mov_b32_e32 v1, v3
v_pk_add_f32 v[4:5], v[8:9], v[0:1] neg_lo:[0,1] neg_hi:[0,1]
v_pk_add_f32 v[0:1], v[8:9], v[0:1]
v_mov_b32_e32 v2, v4
v_sub_f32_e32 v7, v1, v12
v_mov_b32_e32 v0, v3
v_sub_f32_e32 v3, v3, v7
v_pk_add_f32 v[6:7], v[0:1], v[6:7] neg_lo:[0,1] neg_hi:[0,1]
v_mov_b32_e32 v5, v1
v_pk_add_f32 v[6:7], v[14:15], v[6:7] neg_lo:[0,1] neg_hi:[0,1]
s_nop 0
v_pk_add_f32 v[2:3], v[2:3], v[6:7]
s_nop 0
v_add_f32_e32 v7, v2, v3
v_add_f32_e32 v3, v1, v7
v_pk_add_f32 v[0:1], v[2:3], v[4:5] neg_lo:[0,1] neg_hi:[0,1]
s_nop 0
v_sub_f32_e32 v2, v2, v0
v_pk_add_f32 v[0:1], v[6:7], v[0:1] neg_lo:[0,1] neg_hi:[0,1]
v_sub_f32_e32 v2, v4, v2
v_add_f32_e32 v0, v0, v2
v_add_f32_e32 v0, v0, v1
v_add_f32_e32 v0, v3, v0
v_cndmask_b32_e32 v0, v17, v0, vcc
v_cmp_lt_f32_e64 vcc, |v19|, s11
s_nop 0
v_cndmask_b32_e32 v0, v0, v19, vcc
v_cmp_lt_f32_e32 vcc, s4, v18
s_nop 1
v_cndmask_b32_e32 v0, v0, v18, vcc
"""
_SOFTPLUS_CONSTRAINTS = (
    "={v0},{v18},"
    + ",".join(f"~{{v{i}}}" for i in [*range(1, 16), 17, 19])
    + ",~{s0},~{s1},~{s4},~{s5},~{s6},~{s7},~{s11},~{vcc}"
)


def _softplus(dt):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Float32(dt).ir_value()],
            _SOFTPLUS_ASM,
            _SOFTPLUS_CONSTRAINTS,
            has_side_effects=False,
        )
    )


@flyc.jit
def _load_vec(buf, offset, width: fx.Constexpr[int], dtype: fx.Constexpr):
    view = fx.make_view(fx.get_iter(buf) + offset, fx.make_layout(width, 1))
    reg = fx.make_rmem_tensor(width, dtype)
    fx.copy_atom_call(
        fx.make_copy_atom(fx.rocdl.BufferCopy(width * dtype.width), dtype), view, reg
    )
    return reg.load()


@flyc.jit
def _store_vec(buf, offset, value, dtype: fx.Constexpr):
    reg = fx.make_rmem_tensor(value.numel, dtype)
    reg.store(value)
    view = fx.make_view(fx.get_iter(buf) + offset, fx.make_layout(value.numel, 1))
    fx.copy_atom_call(
        fx.make_copy_atom(fx.rocdl.BufferCopy(value.numel * dtype.width), dtype),
        reg,
        view,
    )


def _f32_intr(name, x):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, name, [fx.Float32(x).ir_value()], [], [])
    )


def _exp2_mul(x, c):
    """exp2(x * c) exactly as Triton's AMD backend emits llvm.exp2 of a fused product:
    underflow-range inputs (RN(x * c) < -126) are shifted by +64 inside the fma and the
    result scaled back by 2^-64."""
    need = (x * fx.Float32(c)) < fx.Float32(-126.0)
    a = fmath.fma(x, fx.Float32(c), need.select(fx.Float32(64.0), fx.Float32(0.0)))
    e = _f32_intr("llvm.amdgcn.exp2.f32", a)
    sh = need.select(fx.Int32(-64), fx.Int32(0))
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.ldexp.f32.i32", [e.ir_value(), sh.ir_value()], [], []
        )
    )


def _exp(x):  # tl.exp on AMD
    return _exp2_mul(x, _LOG2E)


def _sigmoid(x):  # tl.sigmoid on AMD
    return fx.Float32(1.0) / (fx.Float32(1.0) + _exp2_mul(x, _NEG_LOG2E))


def _div_rn(x, d, r):
    """X / d, bit-identical to the IEEE division, from r = 1.0 / d (one true division
    per divisor): the quotient estimate plus its exact fma residual times RN(1/d) rounds
    correctly (Markstein)."""
    q = x * r
    return fmath.fma(fmath.fma(-q, d, x), r, q)


def _xshfl(v, off):
    """Lane (lane ^ off)'s f32 for off < 16 via DPP."""
    x = v.bitcast(fx.Int32)
    if off == 8:
        y = fx.Int32(update_dpp_i32(x, x, 0x118, 0xF, 0xC, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x108, 0xF, 0x3, False))
    elif off == 4:
        y = fx.Int32(update_dpp_i32(x, x, 0x114, 0xF, 0xA, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x104, 0xF, 0x5, False))
    elif off == 2:
        y = fx.Int32(update_dpp_i32(x, x, 0x4E, 0xF, 0xF, False))
    else:
        y = fx.Int32(update_dpp_i32(x, x, 0xB1, 0xF, 0xF, False))
    return y.bitcast(fx.Float32)


def _xadd16(v):
    """V + lane(lane ^ 16)'s v via v_permlane16_swap."""
    x = v.bitcast(fx.Int32)
    pr = rocdl.permlane16_swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(x),
        as_ir_value(x),
        False,
        False,
    )
    a = fx.Int32(llvm.extractvalue(T.i32, pr, [0])).bitcast(fx.Float32)
    b = fx.Int32(llvm.extractvalue(T.i32, pr, [1])).bitcast(fx.Float32)
    return a + b


def _red(v, offs):
    for off in offs:
        v = _xadd16(v) if off == 16 else v + _xshfl(v, off)
    return v


def _rowdot(a, b):
    """sum_d a[d] b[d] over a row held as LPR lanes x 128/LPR elements (element 4 LPR m
    + 4 lane + j at index 4 m + j), with the deployed reduction tree: d-bits 1, 0 in
    lane, then 6, 5, 4, 3, 2 (in lane while the bit selects m, then across lanes)."""
    # Triton contracts (s0 k0 + s2 k2) as fma(s0, k0, s2 k2): spelled out so
    # vectorisation cannot flip it.
    g = [
        fx.Float32(fmath.fma(a[4 * m], b[4 * m], a[4 * m + 2] * b[4 * m + 2]))
        + fx.Float32(fmath.fma(a[4 * m + 1], b[4 * m + 1], a[4 * m + 3] * b[4 * m + 3]))
        for m in range(len(a) // 4)
    ]
    if len(g) == 1:
        return _red(g[0], (16, 8, 4, 2, 1))
    return _red((g[0] + g[2]) + (g[1] + g[3]), (4, 2, 1))


@functools.lru_cache(maxsize=256)
def _build(H, TS, P, W, VITER, LPR, stride_x, stride_g, stride_state):
    RPW = 64 // LPR  # state rows per wave
    M = 32 // LPR  # 4-element groups per lane per row
    ROWS_BLK = RPW * W * VITER
    NVB = 64 // ROWS_BLK
    BLOCK = 64 * W
    SLOT_ELEMS = H * 64 * 128
    NV = 4 * TS  # normalised vectors per window: 3 keys + the scaled query per token
    ROUNDS = -(-NV // (2 * W))
    SC_OFF = NV * 128
    assert 64 % ROWS_BLK == 0 and 4 * TS <= BLOCK

    @fx.struct
    class Smem:
        work: fx.Array[fx.Float32, NV * 128 + NV + 4, 16]

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def gdp_window_flydsl(
        qkv: fx.Tensor,
        gates: fx.Tensor,
        a_log: fx.Tensor,
        dt_bias: fx.Tensor,
        state: fx.Tensor,
        slots: fx.Tensor,
        out: fx.Tensor,
        starts: fx.Tensor,
        accepted: fx.Tensor,
        nseq: fx.Int32,
        tokens: fx.Int32,
        stride_slot: fx.Int32,
        stride_step: fx.Int32,
        out_elems: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bx = fx.Int32(fx.block_idx.x)
        seq = fx.Int32(fx.block_idx.y)
        h = bx // NVB
        vb = (bx % NVB) * ROWS_BLK
        lane = tid % 64
        kl = lane % 32
        hw = tid // 32
        d0 = kl * 4  # prep layout: 32 lanes x 4 contiguous elements per vector
        rl = (
            lane % LPR
        )  # recurrence layout: LPR lanes per row, elements 4 LPR m + 4 rl + j
        lead = rl == 0
        rows = [
            vb + i * (RPW * W) + (tid // 64) * RPW + lane // LPR for i in range(VITER)
        ]
        e0 = rl * 4
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(Smem).peek()
        xs = lds.work.ptr
        v4f = fx.Vector.make_type(4, fx.Float32)

        live = fx.Int32(starts[nseq])
        start = fx.Int32(starts[seq])
        end = fx.Int32(starts[seq + 1])
        acc = fx.Int32(accepted[seq])
        sl = [fx.Int32(slots[seq * stride_slot + j * stride_step]) for j in range(TS)]
        length = end - start

        qb = fx.rocdl.make_buffer_tensor(qkv, max_size=False)
        gb = fx.rocdl.make_buffer_tensor(gates, max_size=False)
        ob = fx.rocdl.make_buffer_tensor(out, max_size=False)

        # Prep loads: half-wave hw normalises vectors hw, hw + 2W, ... (vector = token
        # * 4 + j, j == 3 the query).
        vids = [hw + r * (2 * W) for r in range(ROUNDS)]
        vraw = []
        for r in range_constexpr(ROUNDS):
            vt = vids[r] // 4
            vj = vids[r] % 4
            base = (vj == 3).select(h * 128, (H + h * 3 + vj) * 128)
            vraw.append(
                _load_vec(qb, (start + vt) * stride_x + base + d0, 4, fx.BFloat16)
            )
        # Gate scalars: thread s < 4 TS -> token s // 4; s % 4 == 0 the decay, else
        # beta (s % 4 - 1).
        st_t = tid // 4
        st_j = tid % 4
        goff = (st_j == 0).select(h, H + h * 3 + st_j - 1)
        graw = _load_vec(gb, (start + st_t) * stride_g + goff, 1, fx.BFloat16)
        log_a = fx.Float32(a_log[h])
        bias = fx.Float32(dt_bias[h])
        vals = [
            [
                [
                    _load_vec(
                        qb,
                        (start + t) * stride_x + H * 512 + (h * 3 + j) * 64 + rows[i],
                        1,
                        fx.BFloat16,
                    )
                    for i in range(VITER)
                ]
                for j in range(3)
            ]
            for t in range(TS)
        ]

        slot0 = sl[0]
        for j in range_constexpr(1, TS):
            slot0 = (acc == j + 1).select(sl[j], slot0)
        has = (length > 0) & (slot0 > 0)
        sbase = h * (64 * 128) + e0
        s0v = fx.make_view(
            fx.get_iter(state) + fx.Int64(has.select(slot0, 0)) * stride_state,
            fx.make_layout(SLOT_ELEMS, 1),
        )
        s0b = fx.rocdl.make_buffer_tensor(s0v, max_size=False)
        st = []
        for i in range_constexpr(VITER):
            row_st = []
            for m in range_constexpr(M):
                v4 = _load_vec(
                    s0b,
                    has.select(sbase + rows[i] * 128 + 4 * LPR * m, SLOT_ELEMS),
                    4,
                    fx.Float32,
                )
                row_st += [fx.Float32(v4[e]) for e in range(4)]
            st.append(row_st)

        # Graph-padding rows [live, tokens): program seq owns rows live + seq + p *
        # nseq.
        for p in range_constexpr(P):
            prow = live + seq + p * nseq
            pz = (prow < tokens) & lead
            for i in range_constexpr(VITER):
                off = pz.select(prow * (H * 64) + h * 64 + rows[i], out_elems)
                _store_vec(
                    ob,
                    off,
                    fx.Vector.from_elements([fx.BFloat16(0.0)], fx.BFloat16),
                    fx.BFloat16,
                )

        for r in range_constexpr(ROUNDS):
            kf = [fx.Float32(vraw[r][e].to(fx.Float32)) for e in range(4)]
            # Unfused squares, as Triton (its squares are a packed multiply whose lanes
            # are then added).
            sq = [
                _f32_intr("llvm.arithmetic.fence.f32", kf[e] * kf[e]) for e in range(4)
            ]
            pa = sq[0] + sq[1]
            pb = sq[2] + sq[3]
            ssum = _red(_red(pa, (4, 2, 1)) + _red(pb, (4, 2, 1)), (8, 16))
            rn = _f32_intr("llvm.amdgcn.sqrt.f32", ssum + fx.Float32(1.0e-6))
            rr = fx.Float32(1.0) / rn
            isq = (vids[r] % 4) == 3
            nv = []
            for e in range_constexpr(4):
                x = fx.Float32(_div_rn(kf[e], rn, rr))
                nv.append(isq.select(x * fx.Float32(_QSCALE), x))
            widx = (vids[r] < NV).select(
                vids[r] * 128 + d0, SC_OFF + NV
            )  # 4 spare words past the scalars
            fx.ptr_store(fx.Vector.from_elements(nv, fx.Float32), xs + widx)
        # Gate scalars in the first wave only (wave-uniform branch): softplus is a
        # 126-instruction block.
        if tid < 64:
            gval = fx.Float32(graw[0].to(fx.Float32))
            dt = gval + bias
            sp = _softplus(dt)
            decay = _exp(-_exp(log_a) * sp)
            scal = (st_j == 0).select(decay, _sigmoid(gval))
            if tid < NV:
                fx.ptr_store(scal, xs + (SC_OFF + tid))
        fx.gpu.barrier()

        for t in range_constexpr(TS):
            kn = [
                [
                    fx.Float32(x)
                    for m in range(M)
                    for x in fx.ptr_load(
                        xs + ((t * 4 + j) * 128 + 4 * LPR * m + e0), result_type=v4f
                    )
                ]
                for j in range(3)
            ]
            qs = [
                fx.Float32(x)
                for m in range(M)
                for x in fx.ptr_load(
                    xs + ((t * 4 + 3) * 128 + 4 * LPR * m + e0), result_type=v4f
                )
            ]
            decay_t = fx.Float32(fx.ptr_load(xs + (SC_OFF + t * 4)))
            beta = [
                fx.Float32(fx.ptr_load(xs + (SC_OFF + t * 4 + 1 + j))) for j in range(3)
            ]
            slot_t = sl[t]
            wst = has & (length > t) & (slot_t > 0)
            stv = fx.make_view(
                fx.get_iter(state) + fx.Int64(wst.select(slot_t, 0)) * stride_state,
                fx.make_layout(SLOT_ELEMS, 1),
            )
            stb = fx.rocdl.make_buffer_tensor(stv, max_size=False)
            wout = (length > t) & lead
            for i in range_constexpr(VITER):
                s = [st[i][e] * decay_t for e in range(4 * M)]
                for j in range_constexpr(3):
                    dot = _rowdot(s, kn[j])
                    vv = fx.Float32(vals[t][j][i][0].to(fx.Float32))
                    delta = (vv - dot) * beta[j]
                    s = [
                        fx.Float32(fmath.fma(delta, kn[j][e], s[e]))
                        for e in range(4 * M)
                    ]
                st[i] = s
                for m in range_constexpr(M):
                    _store_vec(
                        stb,
                        wst.select(sbase + rows[i] * 128 + 4 * LPR * m, SLOT_ELEMS),
                        fx.Vector.from_elements(s[4 * m : 4 * m + 4], fx.Float32),
                        fx.Float32,
                    )
                o = _rowdot(s, qs)
                o = has.select(o, fx.Float32(0.0))
                ooff = wout.select((start + t) * (H * 64) + h * 64 + rows[i], out_elems)
                _store_vec(
                    ob,
                    ooff,
                    fx.Vector.from_elements([o.to(fx.BFloat16)], fx.BFloat16),
                    fx.BFloat16,
                )

    @flyc.jit
    def launch(
        qkv: fx.Tensor,
        gates: fx.Tensor,
        a_log: fx.Tensor,
        dt_bias: fx.Tensor,
        state: fx.Tensor,
        slots: fx.Tensor,
        out: fx.Tensor,
        starts: fx.Tensor,
        accepted: fx.Tensor,
        nseq: fx.Int32,
        tokens: fx.Int32,
        stride_slot: fx.Int32,
        stride_step: fx.Int32,
        out_elems: fx.Int32,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        gdp_window_flydsl(
            qkv,
            gates,
            a_log,
            dt_bias,
            state,
            slots,
            out,
            starts,
            accepted,
            nseq,
            tokens,
            stride_slot,
            stride_step,
            out_elems,
        ).launch(grid=(H * NVB, nseq), block=(BLOCK,), stream=stream)

    return launch


@functools.cache
def _num_cus():
    return torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count


def _geometry(heads, nseq):
    """(waves per block, row groups per lane, lanes per state row), screened on MI355X:
    the latency-bound single-sequence TP2 case keeps 32 lanes per row (short in-lane
    chains); larger batches use 8 lanes x 16 elements."""
    if heads * nseq <= 12:
        return 4, 1, 32
    # 4-wave blocks of 32 rows; between one and two blocks per CU, 8-wave blocks (64
    # rows) balance better.
    blocks = heads * 2 * nseq
    if _num_cus() < blocks <= 2 * _num_cus():
        return 8, 1, 8
    return 4, 1, 8


def supported(qkv, gates, state, slots, output, accepted):
    return (
        accepted is not None
        and slots.size(0) > 0
        and qkv.dtype == gates.dtype == output.dtype == torch.bfloat16
        and slots.size(1) <= MAX_WINDOW
        and qkv.is_contiguous()
        and gates.is_contiguous()
        and slots.is_contiguous()
        and output.is_contiguous()
        and state.dtype == torch.float32
        and tuple(state.stride()[1:]) == (64 * 128, 128, 1)
    )


def gdp_step_window(qkv, gates, a_log, dt_bias, state, slots, output, starts, accepted):
    heads = a_log.numel()
    nseq = slots.size(0)
    ntok = qkv.size(0)
    w, viter, lpr = _geometry(heads, nseq)
    launch = _build(
        heads,
        slots.size(1),
        -(-ntok // nseq),
        w,
        viter,
        lpr,
        qkv.stride(0),
        gates.stride(0),
        state.stride(0),
    )
    args = (
        qkv.view(-1),
        gates.view(-1),
        a_log,
        dt_bias,
        state,
        slots.view(-1),
        output.view(-1),
        starts,
        accepted,
    )
    key = (
        qkv.device.index,
        tuple((t.dtype, t.ndim, t.stride().index(1)) for t in args),
    )
    # Triton's AMD backend compiles with fp-contract=fast; contracting the same
    # expressions keeps the bits.
    with CompilationContext.compile_hints({"fastmath": "contract"}):
        _run_compiled(
            launch,
            *args,
            fx.Int32(nseq),
            fx.Int32(ntok),
            fx.Int32(slots.stride(0)),
            fx.Int32(slots.stride(1)),
            fx.Int32(output.numel()),
            fx.Stream(torch.cuda.current_stream(qkv.device)),
            specialization_key=key,
        )
