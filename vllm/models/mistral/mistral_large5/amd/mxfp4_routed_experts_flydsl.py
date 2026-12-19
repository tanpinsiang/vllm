# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scaled MFMA decode for ML5 MXFP8 activations and MXFP4 experts on gfx950."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter import dtypes
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_chain_cooperative import _pin_accumulators
from aiter.ops.flydsl.kernels.qkv_front_common import (
    _bits,
    _maxnum,
    _pk_bf16,
    _xmax,
    _xor_lane,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.utility import fp4_utils
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

CM_NT = 3  # SC0 | NT non-temporal streaming modifier
TINY_F32 = float(torch.finfo(torch.float32).tiny)


def preshuffle_expert_weights(
    w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack weights and scales in the AITER layout, preserving parameter shapes."""
    E, INTER, _ = w1.shape
    H = w2.shape[1]
    assert (
        H % 256 == 0
        and INTER % 256 == 0
        and (E * INTER) % 256 == 0
        and (E * H) % 256 == 0
    )
    w1_sh = shuffle_weight(w1.view(dtypes.fp4x2), layout=(16, 16))
    w2_sh = shuffle_weight(w2.view(dtypes.fp4x2), layout=(16, 16))
    s1_sh = fp4_utils.e8m0_shuffle(s1.reshape(E * INTER, H // 32).view(dtypes.fp8_e8m0))
    s2_sh = fp4_utils.e8m0_shuffle(s2.reshape(E * H, INTER // 32).view(dtypes.fp8_e8m0))
    return tuple(
        a.view(torch.uint8).view_as(b)
        for a, b in zip((w1_sh, s1_sh, w2_sh, s2_sh), (w1, s1, w2, s2), strict=True)
    )


def _round_bf16_f32(x):
    pk = _pk_bf16(x, fx.Float32(0.0))
    return (pk << fx.Int32(16)).bitcast(fx.Float32)


def _clamped_relu2_exact(acc, clamp=16.0):
    """Exact match to Triton `_activate(acc, clamp)` + BF16 intermediate rounding."""
    gate = _round_bf16_f32(acc)
    zero = fx.Float32(0.0)
    pos = gate > zero
    g_pos = pos.select(gate, zero)
    t = fx.math.tanh(g_pos * fx.Float32(1.0 / clamp))
    clamped_bf16 = _round_bf16_f32(fx.Float32(clamp) * t)
    relu = _maxnum(clamped_bf16, zero)
    sq = _round_bf16_f32(relu * relu)
    return pos.select(sq, zero)


def _e8m0_and_rescale_from_amax(amax_f32):
    """Bit-exact match to Triton `_quant_mxfp8_tile` E8M0 scale + reciprocal."""
    # Use half the FP8 maximum so the boundary between E8M0 codes 0 and 1
    # stays normal in FP32. Subtracting one bit before extracting the
    # exponent implements ceil(log2(amax / 448)) + 127, including ties.
    v = _maxnum(amax_f32 / fx.Float32(224.0), fx.Float32(TINY_F32))
    sb = (_bits(v) - fx.Int32(1)).shrui(fx.Int32(23))
    rescale = ((fx.Int32(254) - sb) << fx.Int32(23)).bitcast(fx.Float32)
    return sb, rescale


def _e4m3_pair(a, b):
    """Pack a pair of FP8 bytes in the low 16 bits."""
    pk = _rocdl_ops.cvt_scalef32_pk_fp8_f32(
        T.vec(2, T.i16),
        fx.as_ir_value(Vec.filled(2, 0, fx.Int16)),
        fx.as_ir_value(fx.Float32(a)),
        fx.as_ir_value(fx.Float32(b)),
        fx.as_ir_value(fx.Float32(1.0)),
        False,
    )
    return Vec(pk).bitcast(fx.Int32)[0] & fx.Int32(0xFFFF)


def _ds_bpermute_i32(lane_idx_i32, val_i32):
    """Wave64 cross-lane read via LLVM intrinsic (auto-emits s_waitcnt lgkmcnt)."""
    addr = lane_idx_i32 << fx.Int32(2)
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.ds.bpermute",
            [fx.as_ir_value(addr), fx.as_ir_value(val_i32)],
            [],
            [],
        )
    )


def _mfma_fp8_fp4(a_vec, w_vec, acc, sa, sw, opsel_b, opsel_hi_b):
    """Scaled 16x16x128 MFMA with FP8 activations and FP4 weights."""
    src2 = "$0" if acc is not None else "0"
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
        f"op_sel:[0,{opsel_b},0] op_sel_hi:[0,{opsel_hi_b},0] cbsz:0 blgp:4"
    )
    ops = [
        fx.as_ir_value(a_vec),
        fx.as_ir_value(w_vec),
        fx.as_ir_value(sa),
        fx.as_ir_value(sw),
    ]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(fx.as_ir_value(acc))
        cons += ",0"
    return llvm.inline_asm(
        Vec.make_type(4, fx.Float32), ops, asm, cons, has_side_effects=True
    )


def _lds_ptr(base_i32, elem_ty, byte_off=None, align=4):
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align)
    if byte_off is not None:
        bty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, align)
        base = fx.inttoptr(bty, fx.Int32(base_i32))
        return fx.recast_iter(ptr_ty, fx.add_offset(base, fx.Int32(byte_off)))
    return fx.inttoptr(ptr_ty, fx.Int32(base_i32))


@functools.cache
def compile_prep_quant_sort(
    E: int = 512,
    H: int = 768,
    BM: int = 16,
    MAX_ITERS: int = 2,
    MAX_BLKS_PER_E: int = 10,
):
    """Pack routes in workgroup zero. Quantize one input per remaining group."""
    assert E == 512 and H == 768
    LDS_BYTES = 4160

    @fx.struct
    class PrepSmem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(
        name=f"ml5_prep_e{E}_bm{BM}_mi{MAX_ITERS}_mb{MAX_BLKS_PER_E}",
        known_block_size=[512, 1, 1],
    )
    def kernel(
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_ids: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
    ):
        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        lds_raw = fx.SharedAllocator().allocate(PrepSmem).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        if bx == fx.Int32(0):
            wave = tid // 64
            lane = tid % 64
            cnt_ptr_tid = _lds_ptr(lds_base, T.i32, tid * fx.Int32(4), align=4)
            fx.ptr_store(fx.Int32(0), cnt_ptr_tid)
            fx.gpu.barrier()

            ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=routes * 4
            )
            my_e = []
            my_pos = []
            for it in range_constexpr(MAX_ITERS):
                r = tid + fx.Int32(it * 512)
                ev = fx.Int32(-1)
                pv = fx.Int32(0)
                if r < routes:
                    ev = fx.Int32(
                        buffer_ops.buffer_load(ids_rsrc, r, vec_width=1, dtype=fx.Int32)
                    )
                    if ev >= fx.Int32(0):
                        p_e = _lds_ptr(lds_base, T.i32, ev * fx.Int32(4), align=4)
                        pv = fx.Int32(
                            fx.atomic_add(
                                p_e, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Workgroup
                            )
                        )
                my_e.append(ev)
                my_pos.append(pv)

            fx.gpu.barrier()

            c_e = fx.Int32(fx.ptr_load(cnt_ptr_tid, result_type=T.i32))
            n_blk = (c_e + fx.Int32(BM - 1)) // fx.Int32(BM)

            # Wave64 inclusive scan using llvm.amdgcn.ds.bpermute.
            val = n_blk
            for step in range_constexpr(6):
                d = 1 << step
                src_lane = (lane >= fx.Int32(d)).select(lane - fx.Int32(d), fx.Int32(0))
                prev = _ds_bpermute_i32(src_lane, val)
                val = val + (lane >= fx.Int32(d)).select(prev, fx.Int32(0))

            if lane == fx.Int32(63):
                fx.ptr_store(
                    val,
                    _lds_ptr(
                        lds_base, T.i32, fx.Int32(4096) + wave * fx.Int32(4), align=4
                    ),
                )
            fx.gpu.barrier()

            wave_off = fx.Int32(0)
            for w in range_constexpr(7):
                ws_v = fx.Int32(
                    fx.ptr_load(
                        _lds_ptr(
                            lds_base, T.i32, fx.Int32(4096) + fx.Int32(w * 4), align=4
                        ),
                        result_type=T.i32,
                    )
                )
                wave_off = wave_off + (fx.Int32(w) < wave).select(ws_v, fx.Int32(0))

            blk_off = wave_off + val - n_blk
            off_ptr_tid = _lds_ptr(
                lds_base, T.i32, fx.Int32(2048) + tid * fx.Int32(4), align=4
            )
            fx.ptr_store(blk_off, off_ptr_tid)

            if tid == fx.Int32(511):
                tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_total_blks, num_records_bytes=4
                )
                buffer_ops.buffer_store(wave_off + val, tot_rsrc, fx.Int32(0))

            be_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_expert, num_records_bytes=max_blks * 4
            )
            bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_count, num_records_bytes=max_blks * 4
            )
            if c_e > fx.Int32(0):
                for b in range_constexpr(MAX_BLKS_PER_E):
                    rem = c_e - fx.Int32(b * BM)
                    if rem > fx.Int32(0):
                        cnt_b = (rem > fx.Int32(BM)).select(fx.Int32(BM), rem)
                        buffer_ops.buffer_store(tid, be_rsrc, blk_off + fx.Int32(b))
                        buffer_ops.buffer_store(cnt_b, bc_rsrc, blk_off + fx.Int32(b))

            fx.gpu.barrier()

            br_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_routes, num_records_bytes=max_blks * BM * 4
            )
            for it in range_constexpr(MAX_ITERS):
                ev = my_e[it]
                if ev >= fx.Int32(0):
                    r = tid + fx.Int32(it * 512)
                    e_blk_off = fx.Int32(
                        fx.ptr_load(
                            _lds_ptr(
                                lds_base,
                                T.i32,
                                fx.Int32(2048) + ev * fx.Int32(4),
                                align=4,
                            ),
                            result_type=T.i32,
                        )
                    )
                    pv = my_pos[it]
                    buffer_ops.buffer_store(
                        r,
                        br_rsrc,
                        (e_blk_off + pv // fx.Int32(BM)) * fx.Int32(BM)
                        + (pv % fx.Int32(BM)),
                    )
        else:
            if tid < fx.Int32(384):
                tok = bx - fx.Int32(1)
                blk = tid // 16
                k16 = tid % 16
                x_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_x, num_records_bytes=m_tokens * H * 2
                )
                xq_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_xq, num_records_bytes=m_tokens * H
                )
                xs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_xs, num_records_bytes=m_tokens * (H // 32)
                )
                dw_idx = (
                    tok * fx.Int32(H) + blk * fx.Int32(32) + k16 * fx.Int32(2)
                ) // fx.Int32(2)
                pk = fx.Int32(
                    buffer_ops.buffer_load(x_rsrc, dw_idx, vec_width=1, dtype=fx.Int32)
                )
                x0 = (pk << fx.Int32(16)).bitcast(fx.Float32)
                x1 = (pk & fx.Int32(-65536)).bitcast(fx.Float32)
                ax0 = fx.Float32(
                    llvm.call_intrinsic(
                        T.f32, "llvm.fabs.f32", [fx.as_ir_value(x0)], [], []
                    )
                )
                ax1 = fx.Float32(
                    llvm.call_intrinsic(
                        T.f32, "llvm.fabs.f32", [fx.as_ir_value(x1)], [], []
                    )
                )
                am = _maxnum(ax0, ax1)
                am = _xmax(am, 1)
                am = _xmax(am, 2)
                am = _xmax(am, 4)
                am = _xmax(am, 8)
                sb, rescale = _e8m0_and_rescale_from_amax(am)
                pair16 = _e4m3_pair(x0 * rescale, x1 * rescale).to(fx.Int16)
                buffer_ops.buffer_store(pair16, xq_rsrc, dw_idx)
                if k16 == fx.Int32(0):
                    buffer_ops.buffer_store(
                        sb.to(fx.Int8), xs_rsrc, tok * fx.Int32(H // 32) + blk
                    )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_ids: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x,
            arg_xq,
            arg_xs,
            arg_ids,
            arg_blk_expert,
            arg_blk_count,
            arg_blk_routes,
            arg_total_blks,
            routes,
            m_tokens,
            max_blks,
        ).launch(grid=(m_tokens + 1, 1, 1), block=(512, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_stage1_w1_act_quant(
    *,
    E: int = 512,
    H: int = 768,
    INTER: int = 2048,
    TOPK: int = 10,
    WAVES: int = 4,
    BN_PER_WAVE: int = 32,
    LA: int = 4,
    CLAMP: float = 16.0,
    STRIDED: bool = False,
):
    """Compute W1, clamped ReLU squared and per-32 MXFP8 quantization."""
    BN_WG = WAVES * BN_PER_WAVE
    assert H == 768 and INTER % BN_WG == 0 and BN_PER_WAVE % 32 == 0
    N_TILES = INTER // BN_WG
    N_TILES16 = BN_PER_WAVE // 16
    N_PAIRS = BN_PER_WAVE // 32
    K_STEPS = H // 128
    K_SCB = H // 256
    THREADS = WAVES * 64
    W1_EXPERT_BYTES = (INTER // 16) * K_STEPS * 1024
    S1_EXPERT_BYTES = (INTER // 32) * K_SCB * 256

    name = f"ml5_s1_i{INTER}_w{WAVES}_bw{BN_PER_WAVE}_la{LA}_st{int(STRIDED)}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64 if const_expr(WAVES > 1) else fx.Int32(0)
        lane = tid % 64 if const_expr(WAVES > 1) else tid
        l16 = lane % 16
        q16 = lane // 16
        n_blk = fx.block_idx.x

        tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_total_blks, num_records_bytes=4
        )
        total_blks = fx.Int32(
            buffer_ops.buffer_load(
                tot_rsrc, fx.Int32(0), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )

        be_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_expert, num_records_bytes=max_blks * 4
        )
        bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_count, num_records_bytes=max_blks * 4
        )
        br_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_routes, num_records_bytes=max_blks * 16 * 4
        )
        xq_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_xq, num_records_bytes=m_tokens * H
        )
        xs_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_xs, num_records_bytes=m_tokens * (H // 32)
        )
        actq_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_actq, num_records_bytes=max_blks * 16 * INTER
        )
        acts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_acts, num_records_bytes=max_blks * 16 * (INTER // 32)
        )

        sc_lane = q16 * fx.Int32(16) + l16
        w_lane_dw = (q16 * fx.Int32(256) + l16 * fx.Int32(16)) // fx.Int32(4)
        n_base32 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_PAIRS)
        n_base16 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_TILES16)

        def do_blk(blk):
            e = fx.Int32(
                buffer_ops.buffer_load(
                    be_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            cnt = fx.Int32(
                buffer_ops.buffer_load(
                    bc_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

            w1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w1 + fx.Int64(e) * fx.Int64(W1_EXPERT_BYTES),
                num_records_bytes=W1_EXPERT_BYTES,
            )
            s1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_s1 + fx.Int64(e) * fx.Int64(S1_EXPERT_BYTES),
                num_records_bytes=S1_EXPERT_BYTES,
            )

            s1_vals = [
                [
                    fx.Int32(
                        buffer_ops.buffer_load(
                            s1_rsrc,
                            ((n_base32 + fx.Int32(cp)) * fx.Int32(K_SCB) + fx.Int32(kb))
                            * fx.Int32(64)
                            + sc_lane,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for kb in range_constexpr(K_SCB)
                ]
                for cp in range_constexpr(N_PAIRS)
            ]

            def load_w1_k(ks):
                return [
                    Vec(
                        buffer_ops.buffer_load(
                            w1_rsrc,
                            (
                                (n_base16 + fx.Int32(ni)) * fx.Int32(K_STEPS)
                                + fx.Int32(ks)
                            )
                            * fx.Int32(256)
                            + w_lane_dw,
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for ni in range_constexpr(N_TILES16)
                ]

            w1_q = {ks: load_w1_k(ks) for ks in range_constexpr(min(LA, K_STEPS))}

            valid_m = l16 < cnt
            r_m = fx.Int32(
                buffer_ops.buffer_load(
                    br_rsrc,
                    blk * fx.Int32(16) + l16,
                    vec_width=1,
                    dtype=fx.Int32,
                    mask=valid_m,
                )
            )
            tok_m = valid_m.select(r_m // fx.Int32(TOPK), fx.Int32(0))

            xs_dw_base = tok_m * fx.Int32(6)
            xs_v4 = Vec(
                buffer_ops.buffer_load(
                    xs_rsrc, xs_dw_base, vec_width=4, dtype=fx.Int32, mask=valid_m
                )
            )
            xs_v2 = Vec(
                buffer_ops.buffer_load(
                    xs_rsrc,
                    xs_dw_base + fx.Int32(4),
                    vec_width=2,
                    dtype=fx.Int32,
                    mask=valid_m,
                )
            )
            xs_dws = [
                fx.Int32(xs_v4[0]),
                fx.Int32(xs_v4[1]),
                fx.Int32(xs_v4[2]),
                fx.Int32(xs_v4[3]),
                fx.Int32(xs_v2[0]),
                fx.Int32(xs_v2[1]),
            ]

            a_row_dw = (tok_m * fx.Int32(H) + q16 * fx.Int32(16)) // fx.Int32(4)

            def load_a_k(ks):
                a0 = Vec(
                    buffer_ops.buffer_load(
                        xq_rsrc,
                        a_row_dw + fx.Int32(ks * 32),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                a1 = Vec(
                    buffer_ops.buffer_load(
                        xq_rsrc,
                        a_row_dw + fx.Int32(ks * 32 + 16),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                return Vec.from_elements(
                    [a0[j] for j in range(4)] + [a1[j] for j in range(4)], fx.Int32
                )

            a_q = {0: load_a_k(0), 1: load_a_k(1)}
            accs = [None] * N_TILES16
            for ks in range_constexpr(K_STEPS):
                if const_expr(ks + LA < K_STEPS):
                    w1_q[ks + LA] = load_w1_k(ks + LA)
                if const_expr(ks + 2 < K_STEPS):
                    a_q[ks + 2] = load_a_k(ks + 2)
                sa = valid_m.select(
                    (xs_dws[ks].shrui(q16 * fx.Int32(8))) & fx.Int32(0xFF),
                    fx.Int32(127),
                )
                w_cur = w1_q[ks]
                a_cur = a_q[ks]
                kb = ks // 2
                k_hi = ks % 2
                for ni in range_constexpr(N_TILES16):
                    accs[ni] = _mfma_fp8_fp4(
                        a_cur,
                        w_cur[ni],
                        accs[ni],
                        sa,
                        s1_vals[ni // 2][kb],
                        ni % 2,
                        k_hi,
                    )

            accs = _pin_accumulators(accs)

            row_base = q16 * fx.Int32(4)
            if row_base < cnt:
                for ri in range_constexpr(4):
                    row = row_base + fx.Int32(ri)
                    if row < cnt:
                        out_row = blk * fx.Int32(16) + row
                        for cp in range_constexpr(N_PAIRS):
                            v0 = _clamped_relu2_exact(
                                fx.Float32(Vec(accs[2 * cp])[ri]), CLAMP
                            )
                            v1 = _clamped_relu2_exact(
                                fx.Float32(Vec(accs[2 * cp + 1])[ri]), CLAMP
                            )
                            am = _maxnum(v0, v1)
                            am = _xmax(am, 1)
                            am = _xmax(am, 2)
                            am = _xmax(am, 4)
                            am = _xmax(am, 8)
                            sb, rescale = _e8m0_and_rescale_from_amax(am)
                            q01 = _e4m3_pair(v0 * rescale, v1 * rescale)
                            q0 = q01 & fx.Int32(0xFF)
                            q1 = q01.shrui(fx.Int32(8))
                            col_base = (n_base32 + fx.Int32(cp)) * fx.Int32(32)
                            p0_16 = q0 | (_xor_lane(q0, 1, None) << fx.Int32(8))
                            dw0 = p0_16 | (_xor_lane(p0_16, 2, None) << fx.Int32(16))
                            p1_16 = q1 | (_xor_lane(q1, 1, None) << fx.Int32(8))
                            dw1 = p1_16 | (_xor_lane(p1_16, 2, None) << fx.Int32(16))
                            if (l16 & fx.Int32(3)) == fx.Int32(0):
                                dw_base = (
                                    out_row * fx.Int32(INTER) + col_base + l16
                                ) // fx.Int32(4)
                                buffer_ops.buffer_store(dw0, actq_rsrc, dw_base)
                                buffer_ops.buffer_store(
                                    dw1, actq_rsrc, dw_base + fx.Int32(4)
                                )
                            if l16 == fx.Int32(0):
                                buffer_ops.buffer_store(
                                    sb.to(fx.Int8),
                                    acts_rsrc,
                                    out_row * fx.Int32(INTER // 32)
                                    + n_base32
                                    + fx.Int32(cp),
                                )

        if const_expr(not STRIDED):
            blk = fx.block_idx.y
            if blk < total_blks:
                do_blk(blk)
        else:
            for it in range_constexpr(4):
                blk = fx.block_idx.y + fx.Int32(it) * gy
                if blk < total_blks:
                    do_blk(blk)

    @flyc.jit
    def launch(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_xq,
            arg_xs,
            arg_w1,
            arg_s1,
            arg_blk_expert,
            arg_blk_count,
            arg_blk_routes,
            arg_total_blks,
            arg_actq,
            arg_acts,
            m_tokens,
            max_blks,
            gy,
        ).launch(grid=(N_TILES, gy, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_stage2_w2(
    *,
    E: int = 512,
    H: int = 768,
    INTER: int = 2048,
    TOPK: int = 10,
    WAVES: int = 1,
    BN_PER_WAVE: int = 32,
    LA: int = 5,
    A_LA: int = 2,
    STRIDED: bool = False,
):
    """Compute W2 and apply route weights in FP32."""
    BN_WG = WAVES * BN_PER_WAVE
    assert H == 768 and H % BN_WG == 0 and BN_PER_WAVE % 32 == 0
    K_STEPS = INTER // 128
    K_SCB = INTER // 256
    assert K_STEPS % 4 == 0
    N_TILES = H // BN_WG
    N_TILES16 = BN_PER_WAVE // 16
    N_PAIRS = BN_PER_WAVE // 32
    THREADS = WAVES * 64
    W2_EXPERT_BYTES = (H // 16) * K_STEPS * 1024
    S2_EXPERT_BYTES = (H // 32) * K_SCB * 256

    name = f"ml5_s2_i{INTER}_w{WAVES}_bw{BN_PER_WAVE}_la{LA}_ala{A_LA}_st{int(STRIDED)}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_wts: fx.Int64,
        arg_down: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64 if const_expr(WAVES > 1) else fx.Int32(0)
        lane = tid % 64 if const_expr(WAVES > 1) else tid
        l16 = lane % 16
        q16 = lane // 16
        n_blk = fx.block_idx.x

        tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_total_blks, num_records_bytes=4
        )
        total_blks = fx.Int32(
            buffer_ops.buffer_load(
                tot_rsrc, fx.Int32(0), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )

        be_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_expert, num_records_bytes=max_blks * 4
        )
        bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_count, num_records_bytes=max_blks * 4
        )
        actq_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_actq, num_records_bytes=max_blks * 16 * INTER
        )
        acts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_acts, num_records_bytes=max_blks * 16 * (INTER // 32)
        )
        wts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_wts, num_records_bytes=routes * 4
        )
        br_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_routes, num_records_bytes=max_blks * 16 * 4
        )
        down_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_down, num_records_bytes=routes * H * 4
        )

        sc_lane = q16 * fx.Int32(16) + l16
        w_lane_dw = (q16 * fx.Int32(256) + l16 * fx.Int32(16)) // fx.Int32(4)
        n_base32 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_PAIRS)
        n_base16 = (n_blk * fx.Int32(WAVES) + wave) * fx.Int32(N_TILES16)

        def do_blk(blk):
            e = fx.Int32(
                buffer_ops.buffer_load(
                    be_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            cnt = fx.Int32(
                buffer_ops.buffer_load(
                    bc_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

            w2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w2 + fx.Int64(e) * fx.Int64(W2_EXPERT_BYTES),
                num_records_bytes=W2_EXPERT_BYTES,
            )
            s2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_s2 + fx.Int64(e) * fx.Int64(S2_EXPERT_BYTES),
                num_records_bytes=S2_EXPERT_BYTES,
            )

            def load_w2_k(ks):
                return [
                    Vec(
                        buffer_ops.buffer_load(
                            w2_rsrc,
                            (
                                (n_base16 + fx.Int32(ni)) * fx.Int32(K_STEPS)
                                + fx.Int32(ks)
                            )
                            * fx.Int32(256)
                            + w_lane_dw,
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for ni in range_constexpr(N_TILES16)
                ]

            def load_s2_kb(kb):
                return [
                    fx.Int32(
                        buffer_ops.buffer_load(
                            s2_rsrc,
                            ((n_base32 + fx.Int32(cp)) * fx.Int32(K_SCB) + fx.Int32(kb))
                            * fx.Int32(64)
                            + sc_lane,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for cp in range_constexpr(N_PAIRS)
                ]

            S2_LA = (LA + 1) // 2 + 1
            w2_q = {ks: load_w2_k(ks) for ks in range_constexpr(min(LA, K_STEPS))}
            s2_q = {kb: load_s2_kb(kb) for kb in range_constexpr(min(S2_LA, K_SCB))}

            valid_m = l16 < cnt
            in_row = blk * fx.Int32(16) + l16
            a_row_dw = (in_row * fx.Int32(INTER) + q16 * fx.Int32(16)) // fx.Int32(4)
            as_row_dw = (in_row * fx.Int32(INTER // 32)) // fx.Int32(4)

            row_base = q16 * fx.Int32(4)
            r_ids_v4 = Vec(
                buffer_ops.buffer_load(
                    br_rsrc,
                    blk * fx.Int32(16) + row_base,
                    vec_width=4,
                    dtype=fx.Int32,
                    mask=(row_base < cnt),
                )
            )
            pre_rids = [fx.Int32(r_ids_v4[ri]) for ri in range_constexpr(4)]
            pre_wts = None

            def load_a_k(ks):
                a0 = Vec(
                    buffer_ops.buffer_load(
                        actq_rsrc,
                        a_row_dw + fx.Int32(ks * 32),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                a1 = Vec(
                    buffer_ops.buffer_load(
                        actq_rsrc,
                        a_row_dw + fx.Int32(ks * 32 + 16),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                return Vec.from_elements(
                    [a0[j] for j in range(4)] + [a1[j] for j in range(4)], fx.Int32
                )

            def load_as_g4(g4):
                v4 = Vec(
                    buffer_ops.buffer_load(
                        acts_rsrc,
                        as_row_dw + fx.Int32(g4 * 4),
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=valid_m,
                    )
                )
                return [fx.Int32(v4[j]) for j in range(4)]

            a_q = {ks: load_a_k(ks) for ks in range_constexpr(min(A_LA, K_STEPS))}
            as_q = {0: load_as_g4(0)}
            if const_expr(K_STEPS > 4):
                as_q[1] = load_as_g4(1)

            accs = [None] * N_TILES16
            for ks in range_constexpr(K_STEPS):
                if const_expr(ks + LA < K_STEPS):
                    w2_q[ks + LA] = load_w2_k(ks + LA)
                if const_expr(ks + A_LA < K_STEPS):
                    a_q[ks + A_LA] = load_a_k(ks + A_LA)
                kb = ks // 2
                k_hi = ks % 2
                if const_expr(k_hi == 0 and kb + S2_LA < K_SCB):
                    s2_q[kb + S2_LA] = load_s2_kb(kb + S2_LA)
                g4 = ks // 4
                if const_expr(ks % 4 == 0 and g4 + 2 < K_STEPS // 4):
                    as_q[g4 + 2] = load_as_g4(g4 + 2)
                if const_expr(ks == K_STEPS - 4):
                    pre_wts = [
                        fx.Float32(
                            buffer_ops.buffer_load(
                                wts_rsrc,
                                pre_rids[ri],
                                vec_width=1,
                                dtype=fx.Float32,
                                mask=((row_base + fx.Int32(ri)) < cnt),
                            )
                        )
                        for ri in range_constexpr(4)
                    ]

                as_dw = as_q[g4][ks % 4]
                sa = valid_m.select(
                    (as_dw.shrui(q16 * fx.Int32(8))) & fx.Int32(0xFF), fx.Int32(127)
                )
                a_cur = a_q[ks]
                w_cur = w2_q[ks]
                s_cur = s2_q[kb]
                for ni in range_constexpr(N_TILES16):
                    accs[ni] = _mfma_fp8_fp4(
                        a_cur, w_cur[ni], accs[ni], sa, s_cur[ni // 2], ni % 2, k_hi
                    )

            accs = _pin_accumulators(accs)

            if row_base < cnt:
                for ri in range_constexpr(4):
                    row = row_base + fx.Int32(ri)
                    if row < cnt:
                        r_id = pre_rids[ri]
                        wt = pre_wts[ri]
                        for ni in range_constexpr(N_TILES16):
                            val = fx.Float32(Vec(accs[ni])[ri]) * wt
                            col = (n_base16 + fx.Int32(ni)) * fx.Int32(16) + l16
                            buffer_ops.buffer_store(
                                val, down_rsrc, r_id * fx.Int32(H) + col
                            )

        if const_expr(not STRIDED):
            blk = fx.block_idx.y
            if blk < total_blks:
                do_blk(blk)
        else:
            for it in range_constexpr(4):
                blk = fx.block_idx.y + fx.Int32(it) * gy
                if blk < total_blks:
                    do_blk(blk)

    @flyc.jit
    def launch(
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_wts: fx.Int64,
        arg_down: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        max_blks: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_actq,
            arg_acts,
            arg_w2,
            arg_s2,
            arg_blk_expert,
            arg_blk_count,
            arg_blk_routes,
            arg_total_blks,
            arg_wts,
            arg_down,
            routes,
            m_tokens,
            max_blks,
            gy,
        ).launch(grid=(N_TILES, gy, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_sum_top10(H: int = 768):
    """Reduce ten masked routes in the same order as Triton."""
    assert H == 768

    @flyc.kernel(name="ml5_sum_top10_h768", known_block_size=[192, 1, 1])
    def kernel(
        arg_down: fx.Int64, arg_ids: fx.Int64, arg_out: fx.Int64, m_tokens: fx.Int32
    ):
        t = fx.block_idx.x
        tid = fx.thread_idx.x
        d_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_down, num_records_bytes=m_tokens * 10 * H * 4
        )
        ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_ids, num_records_bytes=m_tokens * 10 * 4
        )
        o_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=m_tokens * H * 2
        )
        base = t * fx.Int32(10 * H) + tid * fx.Int32(4)

        valids = [
            fx.Int32(
                buffer_ops.buffer_load(
                    ids_rsrc,
                    t * fx.Int32(10) + fx.Int32(i),
                    vec_width=1,
                    dtype=fx.Int32,
                    is_scalar=True,
                )
            )
            >= fx.Int32(0)
            for i in range_constexpr(10)
        ]
        vs = [
            Vec(
                buffer_ops.buffer_load(
                    d_rsrc,
                    base + fx.Int32(i * H),
                    vec_width=4,
                    dtype=fx.Float32,
                    mask=valids[i],
                )
            )
            for i in range_constexpr(10)
        ]
        res = []
        for c in range_constexpr(4):
            acc = fx.Float32(0.0)
            for i in range_constexpr(4):
                p = fx.Float32(vs[i][c]) + fx.Float32(vs[i + 4][c])
                if const_expr(i < 2):
                    p = p + fx.Float32(vs[i + 8][c])
                acc = acc + p
            res.append(acc)
        out2 = Vec.from_elements(
            [_pk_bf16(res[0], res[1]), _pk_bf16(res[2], res[3])], fx.Int32
        )
        buffer_ops.buffer_store(out2, o_rsrc, t * fx.Int32(H // 2) + tid * fx.Int32(2))

    @flyc.jit
    def launch(
        arg_down: fx.Int64,
        arg_ids: fx.Int64,
        arg_out: fx.Int64,
        m_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(arg_down, arg_ids, arg_out, m_tokens).launch(
            grid=(m_tokens, 1, 1), block=(192, 1, 1), stream=stream
        )

    return launch


def fused_mxfp4_experts_flydsl(
    x: torch.Tensor,
    w1_sh: torch.Tensor,
    s1_sh: torch.Tensor,
    w2_sh: torch.Tensor,
    s2_sh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Group routes by expert and reduce W2 in the original routing order."""
    M, H = x.shape
    E, INTER, _ = w1_sh.shape
    topk = topk_ids.shape[1]
    routes = M * topk
    assert E == 512 and H == 768 and INTER in (2048, 4096) and topk == 10
    assert M <= 160 and x.dtype == torch.bfloat16
    assert topk_ids.shape == topk_weights.shape == (M, topk)
    assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
    x = x.contiguous()
    if output is None:
        output = torch.empty_like(x)
    assert output.shape == x.shape
    assert output.is_contiguous() and output.dtype == x.dtype
    if M == 0:
        return output

    st = torch.cuda.current_stream(x.device)

    # Top-10 IDs are distinct within a token. At most 160 rows can select
    # any expert, so ten blocks of 16 rows always suffice.
    max_iters = (routes + 511) // 512
    max_blks = min(routes, E) + routes // 16 + 4
    xq = x.new_empty((M, H), dtype=torch.uint8)
    xs = x.new_empty((M, H // 32), dtype=torch.uint8)
    blk_expert = topk_ids.new_empty((max_blks,))
    blk_count = topk_ids.new_empty((max_blks,))
    blk_routes = topk_ids.new_empty((max_blks * 16,))
    total_blks = topk_ids.new_empty((1,))
    actq = xq.new_empty((max_blks * 16, INTER))
    acts = xs.new_empty((max_blks * 16, INTER // 32))
    down = topk_weights.new_empty((routes, H))

    kp = compile_prep_quant_sort(
        E=E, H=H, BM=16, MAX_ITERS=max_iters, MAX_BLKS_PER_E=10
    )

    if routes <= 160:
        # Limit idle workgroups when many routes share experts.
        w1_w, la1 = 2, 4
        if INTER <= 2048:
            bw2, la2, ala2 = (64, 3, 2) if routes <= 80 else (32, 5, 2)
        else:
            bw2, la2, ala2 = 32, 4, 2
        strided = max_blks > 128
        gy = min(max_blks, 128)
    elif routes <= 320:
        # M=32 (c8 MTP3): 4 waves/WG on W1, 1 wave BW=32 LA=5 on W2, GY=128 cap
        w1_w, la1 = 4, (6 if INTER > 2048 else 4)
        bw2, la2, ala2 = 32, 5, 2
        strided = True
        gy = min(max_blks, 128)
    else:
        w1_w, la1 = 4, (6 if INTER > 2048 else 4)
        bw2, la2, ala2 = 32, (4 if INTER > 2048 else 6), (2 if INTER > 2048 else 3)
        strided = False
        gy = max_blks

    k1 = compile_stage1_w1_act_quant(
        E=E,
        H=H,
        INTER=INTER,
        TOPK=topk,
        WAVES=w1_w,
        BN_PER_WAVE=32,
        LA=la1,
        CLAMP=clamp_scale,
        STRIDED=strided,
    )
    k2 = compile_stage2_w2(
        E=E,
        H=H,
        INTER=INTER,
        TOPK=topk,
        WAVES=1,
        BN_PER_WAVE=bw2,
        LA=la2,
        A_LA=ala2,
        STRIDED=strided,
    )
    ksum = compile_sum_top10(H=H)

    kp(
        x.data_ptr(),
        xq.data_ptr(),
        xs.data_ptr(),
        topk_ids.data_ptr(),
        blk_expert.data_ptr(),
        blk_count.data_ptr(),
        blk_routes.data_ptr(),
        total_blks.data_ptr(),
        routes,
        M,
        max_blks,
        st,
    )
    k1(
        xq.data_ptr(),
        xs.data_ptr(),
        w1_sh.data_ptr(),
        s1_sh.data_ptr(),
        blk_expert.data_ptr(),
        blk_count.data_ptr(),
        blk_routes.data_ptr(),
        total_blks.data_ptr(),
        actq.data_ptr(),
        acts.data_ptr(),
        M,
        max_blks,
        gy,
        st,
    )
    k2(
        actq.data_ptr(),
        acts.data_ptr(),
        w2_sh.data_ptr(),
        s2_sh.data_ptr(),
        blk_expert.data_ptr(),
        blk_count.data_ptr(),
        blk_routes.data_ptr(),
        total_blks.data_ptr(),
        topk_weights.data_ptr(),
        down.data_ptr(),
        routes,
        M,
        max_blks,
        gy,
        st,
    )
    ksum(down.data_ptr(), topk_ids.data_ptr(), output.data_ptr(), M, st)
    return output
