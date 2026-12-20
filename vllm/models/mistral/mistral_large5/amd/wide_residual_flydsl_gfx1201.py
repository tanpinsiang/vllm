# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Three-stream BF16 residual updates and fused RMSNorm for gfx1201 prefill."""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_H = 3072
_S = 3
_ROW_ELEMS_S = _S * _H  # 9216
_ROW_BYTES_H = _H * 2  # 6144 bytes per [H] BF16 row
_ROW_BYTES_S = _ROW_ELEMS_S * 2  # 18432 bytes per [3, H] BF16 row
_HI16_MASK = -65536  # 0xFFFF0000 as signed i32
_LOG2E_NEG = -1.4426950216293335  # 0xbfb8aa3b (float32(-log2(e)))
_INV_2_64 = 5.421010862427522e-20  # 2^-64 (0x1f800000)

# gfx1201 buffer temporal-hint `aux` constants (do NOT pass gfx11 slc=2 here!)
GFX12_TH_RT = 0  # Regular temporal (default cached)
GFX12_TH_NT = 1  # Non-temporal streaming
GFX12_TH_LU = 3  # Last-use (discard after load)
GFX12_TH_NT_RT = 4  # Bypass L0/L1, regular in MALL
GFX12_TH_RT_NT = 5  # Regular in L0/L1, non-temporal in MALL

# Default gfx1201 production config (tuned on R9700 gfx1201 silicon: ~600 GB/s across
# V0..V6)
DEFAULT_THREADS = 256
DEFAULT_STREAM_LOAD_AUX = GFX12_TH_NT
DEFAULT_STREAM_STORE_AUX = GFX12_TH_NT
DEFAULT_UPDATE_LOAD_AUX = GFX12_TH_NT
DEFAULT_OUT_AUX = GFX12_TH_RT
DEFAULT_FMA_ORDER = 0


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _shrui(a, b):
    return fx.Int32(arith.shrui(fx.Int32(a).ir_value(), fx.Int32(b).ir_value()))


def _readfirstlane(val_i32):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.readfirstlane", [fx.Int32(val_i32).ir_value()], [], []
        )
    )


def _readfirstlane_i64(val_i64):
    lo = _readfirstlane((val_i64 & fx.Int64(0xFFFFFFFF)).to(fx.Int32))
    hi = _readfirstlane(((val_i64 >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)).to(fx.Int32))
    return (hi.to(fx.Int64) << fx.Int64(32)) | (lo.to(fx.Int64) & fx.Int64(0xFFFFFFFF))


def _readfirstlane_f32(val_f32):
    return _readfirstlane(fx.Float32(val_f32).bitcast(fx.Int32)).bitcast(fx.Float32)


def _readlane_f32(val_f32, const_lane: int):
    i32 = ir.IntegerType.get_signless(32)
    src = fx.Float32(val_f32).bitcast(fx.Int32).ir_value()
    ln = fx.Int32(const_lane).ir_value()
    res = llvm.call_intrinsic(i32, "llvm.amdgcn.readlane", [src, ln], [], [])
    return fx.Int32(res).bitcast(fx.Float32)


def _dpp_row_shr_f32(val_f32, shift: int):
    """Exact RDNA wave32 DPP row_shr:shift with bound_ctrl=1 (out-of-row -> 0.0)."""
    i32 = ir.IntegerType.get_signless(32)
    i1 = ir.IntegerType.get_signless(1)
    src = fx.Float32(val_f32).bitcast(fx.Int32).ir_value()
    zero = fx.Int32(0).ir_value()
    ctrl = fx.Int32(0x110 + shift).ir_value()
    rmask = fx.Int32(0xF).ir_value()
    bmask = fx.Int32(0xF).ir_value()
    bctrl = arith.constant(i1, 1)
    res = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.update.dpp.i32",
        [zero, src, ctrl, rmask, bmask, bctrl],
        [],
        [],
    )
    return fx.Int32(res).bitcast(fx.Float32)


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _exp2_f32(x):
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(f32, "llvm.exp2.f32", [fx.Float32(x).ir_value()], [], [])
    )


def _rsq_f32(x):
    """Exact hardware v_rsq_f32_e32 (matches Triton tl.rsqrt on gfx1151 & gfx1201)."""
    f32 = fx.Float32.ir_type
    return fx.Float32(
        llvm.call_intrinsic(
            f32, "llvm.amdgcn.rsq.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def _fdiv_ieee(a, b):
    """Exact IEEE-754 FP32 division (matches Triton / on gfx1151 & gfx1201)."""
    return fx.Float32(arith.divf(fx.Float32(a).ir_value(), fx.Float32(b).ir_value()))


def _triton_sigmoid_f32(x):
    """Bit-identical match to Triton 3.8.0 tl.sigmoid(x) on RDNA3.5 & RDNA4."""
    neg_log2e = fx.Float32(_LOG2E_NEG)
    t = fx.Float32(x) * neg_log2e
    cond = arith.cmpf(
        arith.CmpFPredicate.OGT, fx.Float32(-126.0).ir_value(), t.ir_value()
    )
    bias = fx.Float32(
        arith.select(cond, fx.Float32(64.0).ir_value(), fx.Float32(0.0).ir_value())
    )
    scale = fx.Float32(
        arith.select(cond, fx.Float32(_INV_2_64).ir_value(), fx.Float32(1.0).ir_value())
    )
    e = _exp2_f32(_fma(neg_log2e, x, bias))
    denom = _fma(e, scale, fx.Float32(1.0))
    return _fdiv_ieee(fx.Float32(1.0), denom)


def _make_rsrc_uniform(base_i64, num_records_bytes=0x7FFFFFFF):
    u_base = _readfirstlane_i64(base_i64)
    pt = fx.PointerType.get(
        fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
    )
    view = fx.make_view(fx.inttoptr(pt, u_base), fx.make_layout((0xFFFFFFFF,), (1,)))
    bt = fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(bt))


def _raw_load_v4i32(rsrc, voff_bytes, soff_bytes=0, aux=0):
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


def _raw_store_v4i32(rsrc, voff_bytes, val_v4i32, soff_bytes=0, aux=0):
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


def _raw_load_v2i32(rsrc, voff_bytes, soff_bytes=0, aux=0):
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


def _raw_store_v2i32(rsrc, voff_bytes, val_v2i32, soff_bytes=0, aux=0):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
        [
            val_v2i32.ir_value(),
            rsrc,
            fx.Int32(voff_bytes).ir_value(),
            fx.Int32(soff_bytes).ir_value(),
            fx.Int32(aux).ir_value(),
        ],
        [],
        [],
    )


def _gload_f32(addr_i64, align=4):
    ptr = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), addr_i64.ir_value())
    return fx.Float32(llvm.load(fx.Float32.ir_type, ptr, alignment=align))


def _unpack_bf16x2_to_f32(word_i32):
    """Unpack packed bf16x2 (i32) -> (lo_f32, hi_f32) in 2 VALU ops."""
    lo = (fx.Int32(word_i32) << fx.Int32(16)).bitcast(fx.Float32)
    hi = (fx.Int32(word_i32) & fx.Int32(_HI16_MASK)).bitcast(fx.Float32)
    return lo, hi


def _pack_f32_pair_rtne(x0, x1):
    """Exact RTNE f32 -> bf16x2 packing for finite FP32 values."""
    u0 = fx.Float32(x0).bitcast(fx.Int32)
    r0 = u0 + fx.Int32(0x7FFF) + (_shrui(u0, fx.Int32(16)) & fx.Int32(1))
    u1 = fx.Float32(x1).bitcast(fx.Int32)
    r1 = u1 + fx.Int32(0x7FFF) + (_shrui(u1, fx.Int32(16)) & fx.Int32(1))
    return _perm(r1, r0, 0x07060302)


def _load_vec_f32(rsrc, voff, soff, aux, n_words: int):
    """Unpack BF16 pairs into FP32 values."""
    if n_words == 4:
        v = _raw_load_v4i32(rsrc, voff, soff, aux)
    else:
        v = _raw_load_v2i32(rsrc, voff, soff, aux)
    out = []
    for p in range_constexpr(n_words):
        lo, hi = _unpack_bf16x2_to_f32(v[p])
        out.append(lo)
        out.append(hi)
    return out


def _store_vec_bf16(rsrc, voff, vals_f32, soff, aux, n_words: int):
    """Round to BF16 and store pairs with b128 or b64."""
    words = []
    for p in range_constexpr(n_words):
        words.append(_pack_f32_pair_rtne(vals_f32[2 * p], vals_f32[2 * p + 1]))
    vec = fx.Vector.from_elements(words, fx.Int32)
    if n_words == 4:
        _raw_store_v4i32(rsrc, voff, vec, soff, aux)
    else:
        _raw_store_v2i32(rsrc, voff, vec, soff, aux)
    return words


def _wave32_inductor_reduce(val_f32):
    """Exact Inductor wave32 reduction: row_shr 8,4,2,1 + lane15+lane31."""
    v = val_f32 + _dpp_row_shr_f32(val_f32, 8)
    v = v + _dpp_row_shr_f32(v, 4)
    v = v + _dpp_row_shr_f32(v, 2)
    v = v + _dpp_row_shr_f32(v, 1)
    s_lo = _readlane_f32(v, 15)
    s_hi = _readlane_f32(v, 31)
    return s_hi + s_lo


@functools.cache
def _build_wide_residual_kernel(
    *,
    WRITE_MODE: int,
    HAS_EXTRA_U2: bool,
    STORE_STREAMS: bool,
    ROUND_S_BF16: bool,
    NUM_READS: int,
    THREADS: int = DEFAULT_THREADS,
    STREAM_LOAD_AUX: int = DEFAULT_STREAM_LOAD_AUX,
    STREAM_STORE_AUX: int = DEFAULT_STREAM_STORE_AUX,
    UPDATE_LOAD_AUX: int = DEFAULT_UPDATE_LOAD_AUX,
    OUT_AUX: int = DEFAULT_OUT_AUX,
    FMA_ORDER: int = DEFAULT_FMA_ORDER,
):
    """Build the selected residual update and normalization kernel."""
    assert WRITE_MODE in (0, 1, 2)
    assert NUM_READS in (1, 2)
    assert THREADS in (128, 256)
    VEC = 1024 // THREADS  # 8 for THREADS=128 (b128), 4 for THREADS=256 (b64)
    N_WORDS = VEC // 2  # 4 i32s (16 B) or 2 i32s (8 B)
    N_WAVES = THREADS // 32  # 4 or 8
    IW_PER_WAVE = 8 // N_WAVES  # 2 Inductor waves per HW wave (128T), or 1 (256T)
    LDS_ELEMS = NUM_READS * 1024 + NUM_READS * 8  # 1032 (4.1 KiB) or 2064 (8.3 KiB)
    kname = (
        f"flydsl_wideres1201_w{WRITE_MODE}_ex{int(HAS_EXTRA_U2)}"
        f"_st{int(STORE_STREAMS)}_rb{int(ROUND_S_BF16)}"
        f"_r{NUM_READS}_t{THREADS}_la{STREAM_LOAD_AUX}_sa{STREAM_STORE_AUX}"
        f"_ua{UPDATE_LOAD_AUX}_oa{OUT_AUX}_fo{FMA_ORDER}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def wideres_kernel(
        streams_addr: fx.Int64,
        new_streams_addr: fx.Int64,
        u1_addr: fx.Int64,
        u2_addr: fx.Int64,
        u2_extra_addr: fx.Int64,
        wl1_addr: fx.Int64,
        retl1_addr: fx.Int64,
        wl2_addr: fx.Int64,
        retl2_addr: fx.Int64,
        rl0_addr: fx.Int64,
        w0_addr: fx.Int64,
        out0_addr: fx.Int64,
        rl1_addr: fx.Int64,
        w1_addr: fx.Int64,
        out1_addr: fx.Int64,
        max_forget: fx.Float32,
        eps0: fx.Float32,
        eps1: fx.Float32,
    ):
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        smem_arr = shared.allocate(fx.Array[fx.Float32, LDS_ELEMS, 16]).peek()
        smem_ptr = smem_arr.ptr

        row = fx.block_idx.x.to(fx.Int64)
        tid = fx.thread_idx.x
        wave = tid >> fx.Int32(5)
        lane = tid & fx.Int32(31)

        # Single addressing VGPR for ALL global b128/b64 loads & stores
        voff = tid * fx.Int32(VEC * 2)  # bytes within 1024-elem (2048-byte) block

        # Uniform 64-bit per-row descriptors hoisted into SGPRs
        row_s_off = row * fx.Int64(_ROW_BYTES_S)
        row_h_off = row * fx.Int64(_ROW_BYTES_H)
        s_rsrc = _make_rsrc_uniform(streams_addr + row_s_off, _ROW_BYTES_S)
        if const_expr(STORE_STREAMS):
            ns_rsrc = _make_rsrc_uniform(new_streams_addr + row_s_off, _ROW_BYTES_S)
        if const_expr(WRITE_MODE >= 1):
            u1_rsrc = _make_rsrc_uniform(u1_addr + row_h_off, _ROW_BYTES_H)
        if const_expr(WRITE_MODE == 2):
            u2_rsrc = _make_rsrc_uniform(u2_addr + row_h_off, _ROW_BYTES_H)
            if const_expr(HAS_EXTRA_U2):
                u2e_rsrc = _make_rsrc_uniform(u2_extra_addr + row_h_off, _ROW_BYTES_H)

        w0_rsrc = _make_rsrc_uniform(w0_addr, _ROW_BYTES_H)
        out0_rsrc = _make_rsrc_uniform(out0_addr + row_h_off, _ROW_BYTES_H)
        if const_expr(NUM_READS == 2):
            w1_rsrc = _make_rsrc_uniform(w1_addr, _ROW_BYTES_H)
            out1_rsrc = _make_rsrc_uniform(out1_addr + row_h_off, _ROW_BYTES_H)

        # Broadcast scalar gate factors once per row (in SGPRs)
        neg_mf = fx.Float32(0.0) - max_forget
        one_f = fx.Float32(1.0)
        two_f = fx.Float32(2.0)

        w1_g = []
        r1_g = []
        if const_expr(WRITE_MODE >= 1):
            for s in range_constexpr(3):
                wl = _gload_f32(wl1_addr + fx.Int64(s * 4))
                rl = _gload_f32(retl1_addr + fx.Int64(s * 4))
                w1_g.append(_readfirstlane_f32(_triton_sigmoid_f32(wl) * two_f))
                r1_g.append(
                    _readfirstlane_f32(
                        _fma(neg_mf, _triton_sigmoid_f32(fx.Float32(0.0) - rl), one_f)
                    )
                )

        w2_g = []
        r2_g = []
        if const_expr(WRITE_MODE == 2):
            for s in range_constexpr(3):
                wl = _gload_f32(wl2_addr + fx.Int64(s * 4))
                rl = _gload_f32(retl2_addr + fx.Int64(s * 4))
                w2_g.append(_readfirstlane_f32(_triton_sigmoid_f32(wl) * two_f))
                r2_g.append(
                    _readfirstlane_f32(
                        _fma(neg_mf, _triton_sigmoid_f32(fx.Float32(0.0) - rl), one_f)
                    )
                )

        f0 = []
        for s in range_constexpr(3):
            f0.append(
                _readfirstlane_f32(
                    _triton_sigmoid_f32(_gload_f32(rl0_addr + fx.Int64(s * 4)))
                )
            )

        f1 = []
        if const_expr(NUM_READS == 2):
            for s in range_constexpr(3):
                f1.append(
                    _readfirstlane_f32(
                        _triton_sigmoid_f32(_gload_f32(rl1_addr + fx.Int64(s * 4)))
                    )
                )

        # For FMA_ORDER=3: elements in Inductor slot 0 (col % 1024 < 256) swap
        # (f0,s0)/(f1,s1)
        is_slot0 = (tid < fx.Int32(256 // VEC)) if FMA_ORDER == 3 else None

        # Pass 1: single streaming pass over streams (+ updates), keeping mix in VGPRs
        mix0_all = []  # 3 * VEC FP32 VGPRs
        mix1_all = []  # 3 * VEC FP32 VGPRs (if NUM_READS == 2)
        acc0 = [fx.Float32(0.0)] * VEC
        acc1 = [fx.Float32(0.0)] * VEC

        for it in range_constexpr(3):
            it_off = it * 2048  # 1024 BF16 elements = 2048 bytes
            s0 = _load_vec_f32(
                s_rsrc, voff, 0 * _ROW_BYTES_H + it_off, STREAM_LOAD_AUX, N_WORDS
            )
            s1 = _load_vec_f32(
                s_rsrc, voff, 1 * _ROW_BYTES_H + it_off, STREAM_LOAD_AUX, N_WORDS
            )
            s2 = _load_vec_f32(
                s_rsrc, voff, 2 * _ROW_BYTES_H + it_off, STREAM_LOAD_AUX, N_WORDS
            )

            if const_expr(WRITE_MODE >= 1):
                u1 = _load_vec_f32(u1_rsrc, voff, it_off, UPDATE_LOAD_AUX, N_WORDS)
                s0 = [
                    _fma(u1[e], w1_g[0], s0[e] * r1_g[0]) for e in range_constexpr(VEC)
                ]
                s1 = [
                    _fma(u1[e], w1_g[1], s1[e] * r1_g[1]) for e in range_constexpr(VEC)
                ]
                s2 = [
                    _fma(u1[e], w1_g[2], s2[e] * r1_g[2]) for e in range_constexpr(VEC)
                ]

            if const_expr(WRITE_MODE == 2):
                u2 = _load_vec_f32(u2_rsrc, voff, it_off, UPDATE_LOAD_AUX, N_WORDS)
                if const_expr(HAS_EXTRA_U2):
                    u2e = _load_vec_f32(
                        u2e_rsrc, voff, it_off, UPDATE_LOAD_AUX, N_WORDS
                    )
                    u2 = [u2[e] + u2e[e] for e in range_constexpr(VEC)]
                s0 = [
                    _fma(u2[e], w2_g[0], s0[e] * r2_g[0]) for e in range_constexpr(VEC)
                ]
                s1 = [
                    _fma(u2[e], w2_g[1], s1[e] * r2_g[1]) for e in range_constexpr(VEC)
                ]
                s2 = [
                    _fma(u2[e], w2_g[2], s2[e] * r2_g[2]) for e in range_constexpr(VEC)
                ]

            if const_expr(STORE_STREAMS or ROUND_S_BF16):
                # Exact RTNE BF16 round at layer boundary before next-block read
                if const_expr(STORE_STREAMS):
                    w_s0 = _store_vec_bf16(
                        ns_rsrc,
                        voff,
                        s0,
                        0 * _ROW_BYTES_H + it_off,
                        STREAM_STORE_AUX,
                        N_WORDS,
                    )
                    w_s1 = _store_vec_bf16(
                        ns_rsrc,
                        voff,
                        s1,
                        1 * _ROW_BYTES_H + it_off,
                        STREAM_STORE_AUX,
                        N_WORDS,
                    )
                    w_s2 = _store_vec_bf16(
                        ns_rsrc,
                        voff,
                        s2,
                        2 * _ROW_BYTES_H + it_off,
                        STREAM_STORE_AUX,
                        N_WORDS,
                    )
                else:
                    w_s0 = [
                        _pack_f32_pair_rtne(s0[2 * p], s0[2 * p + 1])
                        for p in range_constexpr(N_WORDS)
                    ]
                    w_s1 = [
                        _pack_f32_pair_rtne(s1[2 * p], s1[2 * p + 1])
                        for p in range_constexpr(N_WORDS)
                    ]
                    w_s2 = [
                        _pack_f32_pair_rtne(s2[2 * p], s2[2 * p + 1])
                        for p in range_constexpr(N_WORDS)
                    ]
                s0_r, s1_r, s2_r = [], [], []
                for p in range_constexpr(N_WORDS):
                    lo0, hi0 = _unpack_bf16x2_to_f32(w_s0[p])
                    lo1, hi1 = _unpack_bf16x2_to_f32(w_s1[p])
                    lo2, hi2 = _unpack_bf16x2_to_f32(w_s2[p])
                    s0_r.extend((lo0, hi0))
                    s1_r.extend((lo1, hi1))
                    s2_r.extend((lo2, hi2))
                s0, s1, s2 = s0_r, s1_r, s2_r

            # Mix 0
            for e in range_constexpr(VEC):
                if const_expr(FMA_ORDER == 0):
                    m0 = _fma(f0[2], s2[e], _fma(f0[0], s0[e], f0[1] * s1[e]))
                elif const_expr(FMA_ORDER == 1):
                    m0 = _fma(f0[2], s2[e], _fma(f0[1], s1[e], f0[0] * s0[e]))
                elif const_expr(FMA_ORDER == 3):
                    p01 = _fma(f0[0], s0[e], f0[1] * s1[e])
                    p10 = _fma(f0[1], s1[e], f0[0] * s0[e])
                    m0 = _fma(f0[2], s2[e], is_slot0.select(p10, p01))
                else:
                    m0 = ((f0[0] * s0[e]) + (f0[1] * s1[e])) + (f0[2] * s2[e])
                mix0_all.append(m0)
                if const_expr(it == 0):
                    acc0[e] = m0 * m0
                else:
                    acc0[e] = _fma(m0, m0, acc0[e])

            if const_expr(NUM_READS == 2):
                for e in range_constexpr(VEC):
                    if const_expr(FMA_ORDER == 0):
                        m1 = _fma(f1[2], s2[e], _fma(f1[0], s0[e], f1[1] * s1[e]))
                    elif const_expr(FMA_ORDER == 1):
                        m1 = _fma(f1[2], s2[e], _fma(f1[1], s1[e], f1[0] * s0[e]))
                    elif const_expr(FMA_ORDER == 3):
                        p01 = _fma(f1[0], s0[e], f1[1] * s1[e])
                        p10 = _fma(f1[1], s1[e], f1[0] * s0[e])
                        m1 = _fma(f1[2], s2[e], is_slot0.select(p10, p01))
                    else:
                        m1 = ((f1[0] * s0[e]) + (f1[1] * s1[e])) + (f1[2] * s2[e])
                    mix1_all.append(m1)
                    if const_expr(it == 0):
                        acc1[e] = m1 * m1
                    else:
                        acc1[e] = _fma(m1, m1, acc1[e])

        # Stage partial sums to LDS for exact Inductor R0_BLOCK=1024, nw=8 reduction
        # tree
        lds_base = tid * fx.Int32(VEC)
        for p in range_constexpr(VEC // 4):
            v4_0 = fx.Vector.from_elements(acc0[4 * p : 4 * p + 4], fx.Float32)
            fx.ptr_store(v4_0, smem_ptr + (lds_base + fx.Int32(4 * p)))
        if const_expr(NUM_READS == 2):
            for p in range_constexpr(VEC // 4):
                v4_1 = fx.Vector.from_elements(acc1[4 * p : 4 * p + 4], fx.Float32)
                fx.ptr_store(
                    v4_1, smem_ptr + (fx.Int32(1024) + lds_base + fx.Int32(4 * p))
                )

        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # Reduce Inductor's 8 waves (32 lanes each, 4 slots spaced by 256 in LDS)
        wsum0_off = NUM_READS * 1024
        wsum1_off = NUM_READS * 1024 + 8
        for sub in range_constexpr(IW_PER_WAVE):
            iw = wave * fx.Int32(IW_PER_WAVE) + fx.Int32(sub)
            idx = iw * fx.Int32(32) + lane
            a0 = fx.ptr_load(smem_ptr + idx)
            a1 = fx.ptr_load(smem_ptr + (idx + fx.Int32(256)))
            a2 = fx.ptr_load(smem_ptr + (idx + fx.Int32(512)))
            a3 = fx.ptr_load(smem_ptr + (idx + fx.Int32(768)))
            v = (a0 + a1) + (a2 + a3)
            ws = _wave32_inductor_reduce(v)
            if lane == fx.Int32(0):
                fx.ptr_store(ws, smem_ptr + (fx.Int32(wsum0_off) + iw))

            if const_expr(NUM_READS == 2):
                b0 = fx.ptr_load(smem_ptr + (fx.Int32(1024) + idx))
                b1 = fx.ptr_load(smem_ptr + (fx.Int32(1280) + idx))
                b2 = fx.ptr_load(smem_ptr + (fx.Int32(1536) + idx))
                b3 = fx.ptr_load(smem_ptr + (fx.Int32(1792) + idx))
                v1 = (b0 + b1) + (b2 + b3)
                ws1 = _wave32_inductor_reduce(v1)
                if lane == fx.Int32(0):
                    fx.ptr_store(ws1, smem_ptr + (fx.Int32(wsum1_off) + iw))

        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        # Cross-wave reduction matching Inductor's exact row_xmask:4 -> 2 -> 1 tree
        def _reduce_8_waves(base_off: int):
            w = [
                fx.ptr_load(smem_ptr + fx.Int32(base_off + k))
                for k in range_constexpr(8)
            ]
            c0 = w[0] + w[4]
            c1 = w[1] + w[5]
            c2 = w[2] + w[6]
            c3 = w[3] + w[7]
            return (c0 + c2) + (c1 + c3)

        tot0 = _reduce_8_waves(wsum0_off)
        inv0 = _readfirstlane_f32(_rsq_f32(_fdiv_ieee(tot0, fx.Float32(3072.0)) + eps0))

        for it in range_constexpr(3):
            it_off = it * 2048
            wt0 = _load_vec_f32(w0_rsrc, voff, it_off, 0, N_WORDS)
            y0 = [
                (mix0_all[it * VEC + e] * inv0) * wt0[e] for e in range_constexpr(VEC)
            ]
            _store_vec_bf16(out0_rsrc, voff, y0, it_off, OUT_AUX, N_WORDS)

        if const_expr(NUM_READS == 2):
            tot1 = _reduce_8_waves(wsum1_off)
            inv1 = _readfirstlane_f32(
                _rsq_f32(_fdiv_ieee(tot1, fx.Float32(3072.0)) + eps1)
            )
            for it in range_constexpr(3):
                it_off = it * 2048
                wt1 = _load_vec_f32(w1_rsrc, voff, it_off, 0, N_WORDS)
                y1 = [
                    (mix1_all[it * VEC + e] * inv1) * wt1[e]
                    for e in range_constexpr(VEC)
                ]
                _store_vec_bf16(out1_rsrc, voff, y1, it_off, OUT_AUX, N_WORDS)

    @flyc.jit
    def launch(
        streams_addr: fx.Int64,
        new_streams_addr: fx.Int64,
        u1_addr: fx.Int64,
        u2_addr: fx.Int64,
        u2_extra_addr: fx.Int64,
        wl1_addr: fx.Int64,
        retl1_addr: fx.Int64,
        wl2_addr: fx.Int64,
        retl2_addr: fx.Int64,
        rl0_addr: fx.Int64,
        w0_addr: fx.Int64,
        out0_addr: fx.Int64,
        rl1_addr: fx.Int64,
        w1_addr: fx.Int64,
        out1_addr: fx.Int64,
        max_forget: fx.Float32,
        eps0: fx.Float32,
        eps1: fx.Float32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        wideres_kernel(
            streams_addr,
            new_streams_addr,
            u1_addr,
            u2_addr,
            u2_extra_addr,
            wl1_addr,
            retl1_addr,
            wl2_addr,
            retl2_addr,
            rl0_addr,
            w0_addr,
            out0_addr,
            rl1_addr,
            w1_addr,
            out1_addr,
            max_forget,
            eps0,
            eps1,
        ).launch(grid=[m, 1, 1], block=[THREADS, 1, 1], stream=stream)

    return launch


def dispatch_wide_residual(
    streams: torch.Tensor,
    *,
    write_mode: int,
    u1: torch.Tensor | None = None,
    wl1: torch.Tensor | None = None,
    retl1: torch.Tensor | None = None,
    u2: torch.Tensor | None = None,
    u2_extra: torch.Tensor | None = None,
    wl2: torch.Tensor | None = None,
    retl2: torch.Tensor | None = None,
    max_forget: float = 0.1,
    store_streams: bool = False,
    round_s_bf16: bool = False,
    rl0: torch.Tensor,
    w0: torch.Tensor,
    eps0: float = 1e-5,
    rl1: torch.Tensor | None = None,
    w1: torch.Tensor | None = None,
    eps1: float = 1e-5,
    threads: int = DEFAULT_THREADS,
    stream_load_aux: int = DEFAULT_STREAM_LOAD_AUX,
    stream_store_aux: int = DEFAULT_STREAM_STORE_AUX,
    update_load_aux: int = DEFAULT_UPDATE_LOAD_AUX,
    out_aux: int = DEFAULT_OUT_AUX,
    fma_order: int = DEFAULT_FMA_ORDER,
    new_streams: torch.Tensor | None = None,
    out0: torch.Tensor | None = None,
    out1: torch.Tensor | None = None,
):
    """Launch with optional buffer reuse and in-place writes."""
    m = streams.shape[0]
    num_reads = 2 if rl1 is not None else 1
    has_extra_u2 = u2_extra is not None
    if store_streams and new_streams is None:
        new_streams = torch.empty_like(streams)
    if out0 is None:
        out0 = streams.new_empty((m, _H))
    if num_reads == 2 and out1 is None:
        out1 = streams.new_empty((m, _H))

    fn = _build_wide_residual_kernel(
        WRITE_MODE=write_mode,
        HAS_EXTRA_U2=has_extra_u2,
        STORE_STREAMS=store_streams,
        ROUND_S_BF16=round_s_bf16,
        NUM_READS=num_reads,
        THREADS=threads,
        STREAM_LOAD_AUX=stream_load_aux,
        STREAM_STORE_AUX=stream_store_aux,
        UPDATE_LOAD_AUX=update_load_aux,
        OUT_AUX=out_aux,
        FMA_ORDER=fma_order,
    )
    _run_compiled(
        fn,
        streams.data_ptr(),
        new_streams.data_ptr() if store_streams else 0,
        u1.data_ptr() if u1 is not None else 0,
        u2.data_ptr() if u2 is not None else 0,
        u2_extra.data_ptr() if u2_extra is not None else 0,
        wl1.data_ptr() if wl1 is not None else 0,
        retl1.data_ptr() if retl1 is not None else 0,
        wl2.data_ptr() if wl2 is not None else 0,
        retl2.data_ptr() if retl2 is not None else 0,
        rl0.data_ptr(),
        w0.data_ptr(),
        out0.data_ptr(),
        rl1.data_ptr() if rl1 is not None else 0,
        w1.data_ptr() if w1 is not None else 0,
        out1.data_ptr() if num_reads == 2 else 0,
        float(max_forget),
        float(eps0),
        float(eps1),
        m,
        torch.cuda.current_stream(streams.device),
    )
    if num_reads == 2:
        return (new_streams if store_streams else streams), out0, out1
    return (new_streams if store_streams else streams), out0


def wide_residual_step(
    streams: torch.Tensor,
    u1: torch.Tensor | None,
    wl1: torch.Tensor | None,
    retl1: torch.Tensor | None,
    u2: torch.Tensor | None,
    u2_extra: torch.Tensor | None,
    wl2: torch.Tensor | None,
    retl2: torch.Tensor | None,
    rl0: torch.Tensor,
    w0: torch.Tensor,
    rl1: torch.Tensor | None,
    w1: torch.Tensor | None,
    write_mode: int,
    store_streams: bool,
    round_s_bf16: bool,
    max_forget: float,
    eps0: float,
    eps1: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in vLLM custom-op entry point matching `rdna_wide_residual.py`."""
    streams = streams.contiguous()
    if u1 is not None:
        u1 = u1.to(torch.bfloat16).contiguous()
    if u2 is not None:
        u2 = u2.to(torch.bfloat16).contiguous()
    if u2_extra is not None:
        u2_extra = u2_extra.to(torch.bfloat16).contiguous()
    if wl1 is not None:
        wl1 = wl1.float().contiguous()
    if retl1 is not None:
        retl1 = retl1.float().contiguous()
    if wl2 is not None:
        wl2 = wl2.float().contiguous()
    if retl2 is not None:
        retl2 = retl2.float().contiguous()
    rl0 = rl0.float().contiguous()
    w0 = w0.to(torch.bfloat16).contiguous()
    if rl1 is not None:
        rl1 = rl1.float().contiguous()
    if w1 is not None:
        w1 = w1.to(torch.bfloat16).contiguous()

    m = streams.shape[0]
    num_reads = 2 if rl1 is not None else 1
    new_streams = (
        torch.empty_like(streams) if store_streams else streams.new_empty((0,))
    )
    out0 = streams.new_empty((m, _H))
    out1 = streams.new_empty((m, _H)) if num_reads == 2 else streams.new_empty((0,))

    dispatch_wide_residual(
        streams,
        write_mode=write_mode,
        u1=u1,
        wl1=wl1,
        retl1=retl1,
        u2=u2,
        u2_extra=u2_extra,
        wl2=wl2,
        retl2=retl2,
        max_forget=max_forget,
        store_streams=store_streams,
        round_s_bf16=round_s_bf16,
        rl0=rl0,
        w0=w0,
        eps0=eps0,
        rl1=rl1,
        w1=w1,
        eps1=eps1,
        new_streams=new_streams if store_streams else None,
        out0=out0,
        out1=out1 if num_reads == 2 else None,
    )
    return new_streams, out0, out1
