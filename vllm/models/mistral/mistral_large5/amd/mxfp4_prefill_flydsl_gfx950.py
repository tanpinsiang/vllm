# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact grouped 32x32x64 MFMA FlyDSL prefill for ML5 MXFP4 experts on gfx950.

Targets prefill (M > 160, primary M=8192) on MI355X (gfx950) with AITER preshuffled
(16, 16) MXFP4 weights and e8m0_shuffle scales.

Bit-exactness contract (vs Triton `_expert_gemm` + `mxfp8_e4m3_quantize` +
     `reduce_experts`):
  1. Input MXFP8 quantization (`xq`, `xs`): exact match to `_quant_mxfp8_tile`.
  2. GEMM1 & GEMM2 MFMA: uses native `rocdl.mfma.scale.f32.32x32x64.f8f6f4` with
     `src0=W(fp4_e2m1)`, `src1=A(fp8_e4m3)` in sequential K=64 order — identical
     instruction and accumulation order to Triton prefill (`BM >= 32`).
  3. Activation + MXFP8 epilogue: exact BF16 intermediate rounding, tanh clamp,
     ReLU^2, E8M0 scale, and E4M3FN RNE bytes.
  4. Compact zero-padding sorted activation layout (`actq [routes, INTER]`,
     `acts [routes, INTER//32]`): eliminates all padding rows and makes Stage-1
     stores and Stage-2 loads sequential.
  5. Top-10 reduction: exact 4-partial-sum FP32 order matching
     `torch.sum(dim=1).to(bf16)`.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import _bits, _maxnum, _pk_bf16, _xmax
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

CM_DEFAULT = 0
CM_NT = 3  # SC0 | NT non-temporal streaming modifier
TINY_F32 = float(torch.finfo(torch.float32).tiny)


@dataclass(frozen=True)
class PrefillConfig:
    bm: int = 128
    # Stage 1 (W1): M_WAVES * BM_WAVE == bm, N_WAVES * BN_WAVE == bn1
    s1_m_waves: int = 2
    s1_n_waves: int = 2
    s1_bn_wave: int = 128
    s1_la_w: int = 2
    s1_la_a: int = 2
    s1_w_cm: int = 0
    s1_lds_epilogue: bool = True
    s1_xcd_remap: bool = True
    # Stage 2 (W2): M_WAVES * BM_WAVE == bm, N_WAVES * BN_WAVE == bn2
    s2_m_waves: int = 2
    s2_n_waves: int = 2
    s2_bn_wave: int = 128
    s2_la_w: int = 2
    s2_la_a: int = 2
    s2_w_cm: int = 0
    s2_a_cm: int = 0
    s2_lds_epilogue: bool = False
    s2_xcd_remap: bool = True
    num_parts: int = 64


# Winning default tuned on MI355X (gfx950) across TP2 & TP1:
# BM=64; Stage 1: 2x2 waves, BN=256, LDS coalesced epilogue;
# Stage 2: 1x6 waves, BN=768 (full hidden in 1 WG, N_TILES=1 -> actq read 1x!), LDS
# coalesced epilogue.
PRESET_BEST_BM64 = PrefillConfig(
    bm=64,
    s1_m_waves=2,
    s1_n_waves=2,
    s1_bn_wave=128,
    s1_la_w=2,
    s1_la_a=2,
    s1_lds_epilogue=True,
    s2_m_waves=1,
    s2_n_waves=6,
    s2_bn_wave=128,
    s2_la_w=2,
    s2_la_a=2,
    s2_lds_epilogue=True,
)
PRESET_BM128_BN256 = PrefillConfig(
    bm=128,
    s1_m_waves=2,
    s1_n_waves=2,
    s1_bn_wave=128,
    s1_la_w=2,
    s1_la_a=2,
    s1_lds_epilogue=True,
    s2_m_waves=2,
    s2_n_waves=2,
    s2_bn_wave=128,
    s2_la_w=2,
    s2_la_a=2,
    s2_lds_epilogue=False,
)
PRESET_BM64_BN256 = PrefillConfig(
    bm=64,
    s1_m_waves=2,
    s1_n_waves=2,
    s1_bn_wave=128,
    s1_la_w=2,
    s1_la_a=2,
    s1_lds_epilogue=True,
    s2_m_waves=2,
    s2_n_waves=2,
    s2_bn_wave=128,
    s2_la_w=2,
    s2_la_a=2,
    s2_lds_epilogue=False,
)
PRESET_BM64_BN128 = PrefillConfig(
    bm=64,
    s1_m_waves=2,
    s1_n_waves=2,
    s1_bn_wave=64,
    s1_la_w=3,
    s1_la_a=2,
    s1_lds_epilogue=True,
    s2_m_waves=2,
    s2_n_waves=2,
    s2_bn_wave=64,
    s2_la_w=3,
    s2_la_a=2,
    s2_lds_epilogue=False,
)
PRESET_BM128_BN128 = PrefillConfig(
    bm=128,
    s1_m_waves=2,
    s1_n_waves=2,
    s1_bn_wave=64,
    s1_la_w=2,
    s1_la_a=2,
    s1_lds_epilogue=True,
    s2_m_waves=2,
    s2_n_waves=2,
    s2_bn_wave=64,
    s2_la_w=2,
    s2_la_a=2,
    s2_lds_epilogue=False,
)


def _lds_ptr(base_i32, elem_ty, byte_off=None, align=4):
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align)
    if byte_off is not None:
        bty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, align)
        base = fx.inttoptr(bty, fx.Int32(base_i32))
        return fx.recast_iter(ptr_ty, fx.add_offset(base, fx.Int32(byte_off)))
    return fx.inttoptr(ptr_ty, fx.Int32(base_i32))


def _v_perm_b32(hi_i32, lo_i32, sel_i32):
    """AMDGPU v_perm_b32: byte select from {hi[3:0], lo[3:0]}."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.perm",
            [fx.as_ir_value(hi_i32), fx.as_ir_value(lo_i32), fx.as_ir_value(sel_i32)],
            [],
            [],
        )
    )


def _ds_bpermute_i32(lane_idx_i32, val_i32):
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


def _round_bf16_f32(x):
    """Native MLIR f32 -> bf16 -> f32 round-to-nearest-even (full LLVM XDL hazard
    tracking).
    """
    bf = fx.BFloat16(fx.Float32(x))
    return fx.Float32(bf)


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
    v = _maxnum(amax_f32 / fx.Float32(224.0), fx.Float32(TINY_F32))
    sb = (_bits(v) - fx.Int32(1)).shrui(fx.Int32(23))
    sb = (sb > fx.Int32(254)).select(fx.Int32(254), sb)
    rescale = ((fx.Int32(254) - sb) << fx.Int32(23)).bitcast(fx.Float32)
    return sb, rescale


def _e4m3_pair(a, b):
    """Pack a pair of FP8 E4M3FN bytes in the low 16 bits (RNE)."""
    pk = _rocdl_ops.cvt_scalef32_pk_fp8_f32(
        T.vec(2, T.i16),
        fx.as_ir_value(Vec.filled(2, 0, fx.Int16)),
        fx.as_ir_value(fx.Float32(a)),
        fx.as_ir_value(fx.Float32(b)),
        fx.as_ir_value(fx.Float32(1.0)),
        False,
    )
    return Vec(pk).bitcast(fx.Int32)[0] & fx.Int32(0xFFFF)


def _mfma32_fp4_fp8(w_vec, a_vec, acc, sw, sa, opsel: int):
    """Native rocdl scaled 32x32x64 MFMA: src0=W(FP4), src1=A(FP8), opsel in 0..3."""
    c_val = acc if acc is not None else fx.as_ir_value(Vec.filled(16, 0.0, fx.Float32))
    return _rocdl_ops.mfma_scale_f32_32x32x64_f8f6f4_(
        T.vec(16, T.f32),
        fx.as_ir_value(w_vec),
        fx.as_ir_value(a_vec),
        c_val,
        ir.Attribute.parse("#rocdl.matrix_format<fp4_e2m1>"),
        ir.Attribute.parse("#rocdl.matrix_format<fp8_e4m3>"),
        opsel,
        fx.as_ir_value(sw),
        opsel,
        fx.as_ir_value(sa),
    )


# (Wave64 scan is inlined inside @flyc.kernel so FlyDSL AST rewriter handles dynamic
# `if`.)


@functools.cache
def compile_prefill_quant_hist(E: int = 512, H: int = 768, NUM_PARTS: int = 64):
    """Fused input MXFP8 quantizer + Pass-1 parallel expert histogram.

    WGs 0..NUM_PARTS-1: count routes per expert into partials[g, E].
    WGs NUM_PARTS..NUM_PARTS+ceil(M/2)-1: MXFP8-quantize 2 BF16 tokens per WG.
    """
    assert E == 512 and H == 768
    LDS_BYTES = E * 4  # 2048 bytes

    @fx.struct
    class HistSmem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(
        name=f"ml5_pf_qh_e{E}_p{NUM_PARTS}",
        known_block_size=[512, 1, 1],
    )
    def kernel(
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_ids: fx.Int64,
        arg_partials: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        chunk_size: fx.Int32,
    ):
        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        lds_raw = fx.SharedAllocator().allocate(HistSmem).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        if bx < fx.Int32(NUM_PARTS):
            p_tid = _lds_ptr(lds_base, T.i32, tid * fx.Int32(4), align=4)
            fx.ptr_store(fx.Int32(0), p_tid)
            fx.gpu.barrier()

            ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=routes * fx.Int32(4)
            )
            start = bx * chunk_size
            end_raw = start + chunk_size
            end = (end_raw < routes).select(end_raw, routes)

            r = start + tid
            while r < end:
                ev = fx.Int32(
                    buffer_ops.buffer_load(ids_rsrc, r, vec_width=1, dtype=fx.Int32)
                )
                if ev >= fx.Int32(0):
                    p_e = _lds_ptr(lds_base, T.i32, ev * fx.Int32(4), align=4)
                    fx.atomic_add(
                        p_e, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Workgroup
                    )
                r = r + fx.Int32(512)

            fx.gpu.barrier()
            cnt = fx.Int32(fx.ptr_load(p_tid, result_type=T.i32))
            part_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_partials, num_records_bytes=NUM_PARTS * E * 4
            )
            buffer_ops.buffer_store(cnt, part_rsrc, bx * fx.Int32(E) + tid)
        else:
            if tid < fx.Int32(384):
                tok = (bx - fx.Int32(NUM_PARTS)) * fx.Int32(2) + (tid // fx.Int32(192))
                if tok < m_tokens:
                    lt = tid % fx.Int32(192)
                    blk = lt // fx.Int32(8)
                    lane8 = lt % fx.Int32(8)
                    x_rsrc = buffer_ops.create_buffer_resource_from_addr(
                        arg_x + fx.Int64(tok) * fx.Int64(H * 2),
                        num_records_bytes=H * 2,
                    )
                    xq_rsrc = buffer_ops.create_buffer_resource_from_addr(
                        arg_xq + fx.Int64(tok) * fx.Int64(H),
                        num_records_bytes=H,
                    )
                    xs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                        arg_xs + fx.Int64(tok) * fx.Int64(H // 32),
                        num_records_bytes=H // 32,
                    )
                    pk = Vec(
                        buffer_ops.buffer_load(
                            x_rsrc,
                            blk * fx.Int32(16) + lane8 * fx.Int32(2),
                            vec_width=2,
                            dtype=fx.Int32,
                        )
                    )
                    pk0 = fx.Int32(pk[0])
                    pk1 = fx.Int32(pk[1])
                    x0 = (pk0 << fx.Int32(16)).bitcast(fx.Float32)
                    x1 = (pk0 & fx.Int32(-65536)).bitcast(fx.Float32)
                    x2 = (pk1 << fx.Int32(16)).bitcast(fx.Float32)
                    x3 = (pk1 & fx.Int32(-65536)).bitcast(fx.Float32)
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
                    ax2 = fx.Float32(
                        llvm.call_intrinsic(
                            T.f32, "llvm.fabs.f32", [fx.as_ir_value(x2)], [], []
                        )
                    )
                    ax3 = fx.Float32(
                        llvm.call_intrinsic(
                            T.f32, "llvm.fabs.f32", [fx.as_ir_value(x3)], [], []
                        )
                    )
                    am = _maxnum(_maxnum(ax0, ax1), _maxnum(ax2, ax3))
                    am = _xmax(am, 1)
                    am = _xmax(am, 2)
                    am = _xmax(am, 4)
                    sb, rescale = _e8m0_and_rescale_from_amax(am)
                    lo16 = _e4m3_pair(x0 * rescale, x1 * rescale)
                    hi16 = _e4m3_pair(x2 * rescale, x3 * rescale)
                    dw = lo16 | (hi16 << fx.Int32(16))
                    buffer_ops.buffer_store(dw, xq_rsrc, blk * fx.Int32(8) + lane8)
                    if lane8 == fx.Int32(0):
                        buffer_ops.buffer_store(sb.to(fx.Int8), xs_rsrc, blk)

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_ids: fx.Int64,
        arg_partials: fx.Int64,
        routes: fx.Int32,
        m_tokens: fx.Int32,
        chunk_size: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x, arg_xq, arg_xs, arg_ids, arg_partials, routes, m_tokens, chunk_size
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    return flyc.compile(
        launch,
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int32(1),
        fx.Int32(1),
        fx.Int32(1),
        fx.Int32(1),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_prefill_scan_blocks(E: int = 512, BM: int = 128, NUM_PARTS: int = 64):
    """Single-WG scan: converts partials into per-partition offsets and compact block
    table.
    """
    assert E == 512
    LDS_BYTES = 64

    @fx.struct
    class ScanSmem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(
        name=f"ml5_pf_scan_e{E}_bm{BM}_p{NUM_PARTS}",
        known_block_size=[512, 1, 1],
    )
    def kernel(
        arg_partials: fx.Int64,
        arg_exp_row_off: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        max_blks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lds_raw = fx.SharedAllocator().allocate(ScanSmem).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        part_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_partials, num_records_bytes=NUM_PARTS * E * 4
        )
        ero_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_exp_row_off, num_records_bytes=E * 4
        )

        # Exclusive prefix sum across partitions for expert tid
        c_e = fx.Int32(0)
        for g in range_constexpr(NUM_PARTS):
            idx = fx.Int32(g * E) + tid
            v = fx.Int32(
                buffer_ops.buffer_load(part_rsrc, idx, vec_width=1, dtype=fx.Int32)
            )
            buffer_ops.buffer_store(c_e, part_rsrc, idx)
            c_e = c_e + v

        wave = tid // 64
        lane = tid % 64

        # 512-thread exclusive scan of c_e -> row_off_e
        inc_r = c_e
        for step in range_constexpr(6):
            d = 1 << step
            src_lane = (lane >= fx.Int32(d)).select(lane - fx.Int32(d), fx.Int32(0))
            prev = _ds_bpermute_i32(src_lane, inc_r)
            inc_r = inc_r + (lane >= fx.Int32(d)).select(prev, fx.Int32(0))
        if lane == fx.Int32(63):
            fx.ptr_store(inc_r, _lds_ptr(lds_base, T.i32, wave * fx.Int32(4), align=4))
        fx.gpu.barrier()
        wave_off_r = fx.Int32(0)
        for w in range_constexpr(7):
            ws_v = fx.Int32(
                fx.ptr_load(
                    _lds_ptr(lds_base, T.i32, fx.Int32(w * 4), align=4),
                    result_type=T.i32,
                )
            )
            wave_off_r = wave_off_r + (fx.Int32(w) < wave).select(ws_v, fx.Int32(0))
        row_off_e = wave_off_r + inc_r - c_e
        buffer_ops.buffer_store(row_off_e, ero_rsrc, tid)

        # 512-thread exclusive scan of n_blks -> blk_off_e, total_blks
        n_blks = (c_e + fx.Int32(BM - 1)) // fx.Int32(BM)
        inc_b = n_blks
        for step in range_constexpr(6):
            d = 1 << step
            src_lane = (lane >= fx.Int32(d)).select(lane - fx.Int32(d), fx.Int32(0))
            prev = _ds_bpermute_i32(src_lane, inc_b)
            inc_b = inc_b + (lane >= fx.Int32(d)).select(prev, fx.Int32(0))
        if lane == fx.Int32(63):
            fx.ptr_store(
                inc_b,
                _lds_ptr(lds_base, T.i32, fx.Int32(32) + wave * fx.Int32(4), align=4),
            )
        fx.gpu.barrier()
        wave_off_b = fx.Int32(0)
        for w in range_constexpr(7):
            ws_v = fx.Int32(
                fx.ptr_load(
                    _lds_ptr(lds_base, T.i32, fx.Int32(32 + w * 4), align=4),
                    result_type=T.i32,
                )
            )
            wave_off_b = wave_off_b + (fx.Int32(w) < wave).select(ws_v, fx.Int32(0))
        blk_off_e = wave_off_b + inc_b - n_blks
        tot_blks_inc = wave_off_b + inc_b

        if tid == fx.Int32(511):
            tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_total_blks, num_records_bytes=4
            )
            buffer_ops.buffer_store(tot_blks_inc, tot_rsrc, fx.Int32(0))

        be_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_expert, num_records_bytes=max_blks * fx.Int32(4)
        )
        bs_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_start, num_records_bytes=max_blks * fx.Int32(4)
        )
        bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_blk_count, num_records_bytes=max_blks * fx.Int32(4)
        )

        b = fx.Int32(0)
        while b < n_blks:
            rem = c_e - b * fx.Int32(BM)
            cnt_b = (rem > fx.Int32(BM)).select(fx.Int32(BM), rem)
            blk = blk_off_e + b
            buffer_ops.buffer_store(tid, be_rsrc, blk)
            buffer_ops.buffer_store(row_off_e + b * fx.Int32(BM), bs_rsrc, blk)
            buffer_ops.buffer_store(cnt_b, bc_rsrc, blk)
            b = b + fx.Int32(1)

    @flyc.jit
    def launch(
        arg_partials: fx.Int64,
        arg_exp_row_off: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        max_blks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_partials,
            arg_exp_row_off,
            arg_blk_expert,
            arg_blk_start,
            arg_blk_count,
            arg_total_blks,
            max_blks,
        ).launch(grid=(1, 1, 1), block=(512, 1, 1), stream=stream)

    return flyc.compile(
        launch,
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int32(1),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_prefill_scatter_routes(E: int = 512, TOPK: int = 10, NUM_PARTS: int = 64):
    """Scatter sorted routes, token IDs and weights in parallel."""
    assert E == 512
    LDS_BYTES = E * 4  # 2048 bytes

    @fx.struct
    class ScatterSmem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(
        name=f"ml5_pf_scat_e{E}_k{TOPK}_p{NUM_PARTS}",
        known_block_size=[512, 1, 1],
    )
    def kernel(
        arg_ids: fx.Int64,
        arg_wts: fx.Int64,
        arg_partials: fx.Int64,
        arg_exp_row_off: fx.Int64,
        arg_sorted_routes: fx.Int64,
        arg_sorted_tok: fx.Int64,
        arg_sorted_wt: fx.Int64,
        routes: fx.Int32,
        chunk_size: fx.Int32,
    ):
        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        lds_raw = fx.SharedAllocator().allocate(ScatterSmem).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        part_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_partials, num_records_bytes=NUM_PARTS * E * 4
        )
        ero_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_exp_row_off, num_records_bytes=E * 4
        )
        p_off = fx.Int32(
            buffer_ops.buffer_load(
                part_rsrc, bx * fx.Int32(E) + tid, vec_width=1, dtype=fx.Int32
            )
        )
        e_off = fx.Int32(
            buffer_ops.buffer_load(ero_rsrc, tid, vec_width=1, dtype=fx.Int32)
        )
        fx.ptr_store(
            p_off + e_off, _lds_ptr(lds_base, T.i32, tid * fx.Int32(4), align=4)
        )
        fx.gpu.barrier()

        ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_ids, num_records_bytes=routes * fx.Int32(4)
        )
        wts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_wts, num_records_bytes=routes * fx.Int32(4)
        )
        sr_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sorted_routes, num_records_bytes=routes * fx.Int32(4)
        )
        st_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sorted_tok, num_records_bytes=routes * fx.Int32(4)
        )
        sw_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sorted_wt, num_records_bytes=routes * fx.Int32(4)
        )

        start = bx * chunk_size
        end_raw = start + chunk_size
        end = (end_raw < routes).select(end_raw, routes)

        r = start + tid
        while r < end:
            ev = fx.Int32(
                buffer_ops.buffer_load(ids_rsrc, r, vec_width=1, dtype=fx.Int32)
            )
            if ev >= fx.Int32(0):
                wt = fx.Float32(
                    buffer_ops.buffer_load(wts_rsrc, r, vec_width=1, dtype=fx.Float32)
                )
                p_e = _lds_ptr(lds_base, T.i32, ev * fx.Int32(4), align=4)
                pos = fx.Int32(
                    fx.atomic_add(
                        p_e, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Workgroup
                    )
                )
                buffer_ops.buffer_store(r, sr_rsrc, pos)
                buffer_ops.buffer_store(r // fx.Int32(TOPK), st_rsrc, pos)
                buffer_ops.buffer_store(wt, sw_rsrc, pos)
            r = r + fx.Int32(512)

    @flyc.jit
    def launch(
        arg_ids: fx.Int64,
        arg_wts: fx.Int64,
        arg_partials: fx.Int64,
        arg_exp_row_off: fx.Int64,
        arg_sorted_routes: fx.Int64,
        arg_sorted_tok: fx.Int64,
        arg_sorted_wt: fx.Int64,
        routes: fx.Int32,
        chunk_size: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_ids,
            arg_wts,
            arg_partials,
            arg_exp_row_off,
            arg_sorted_routes,
            arg_sorted_tok,
            arg_sorted_wt,
            routes,
            chunk_size,
        ).launch(grid=(NUM_PARTS, 1, 1), block=(512, 1, 1), stream=stream)

    return flyc.compile(
        launch,
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int32(1),
        fx.Int32(1),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_prefill_stage1_w1(
    *,
    E: int = 512,
    H: int = 768,
    INTER: int = 2048,
    BM: int = 128,
    M_WAVES: int = 2,
    N_WAVES: int = 2,
    BN_WAVE: int = 128,
    LA_W: int = 2,
    LA_A: int = 2,
    W_CM: int = 0,
    CLAMP: float = 16.0,
    LDS_EPILOGUE: bool = True,
    XCD_REMAP: bool = True,
):
    """Grouped 32x32x64 MFMA GEMM1 + bit-exact clamped ReLU^2 + MXFP8 quant."""
    BM_WAVE = BM // M_WAVES
    BN_WG = N_WAVES * BN_WAVE
    assert H == 768 and BM % M_WAVES == 0 and BM_WAVE % 32 == 0
    assert INTER % BN_WG == 0 and BN_WAVE in (64, 128)
    M_SUBS = BM_WAVE // 32
    N_SUBS = BN_WAVE // 32
    N_TILES = INTER // BN_WG
    K_STEPS = H // 64  # 12
    K_32 = H // 32  # 24
    K_SCB = H // 256  # 3
    WAVES = M_WAVES * N_WAVES
    THREADS = WAVES * 64
    W1_EXPERT_BYTES = INTER * (H // 2)
    S1_EXPERT_BYTES = INTER * (H // 32)

    # Per-wave private LDS transpose slice for coalesced 128B/64B actq stores:
    # 32 rows x (BN_WAVE // 4 + 1) dwords (padded by +1 dw/row to eliminate bank
    # conflicts)
    STRIDE_DW = BN_WAVE // 4 + 1
    WAVE_LDS_BYTES = 32 * STRIDE_DW * 4
    LDS_BYTES = WAVES * WAVE_LDS_BYTES if LDS_EPILOGUE else 16

    @fx.struct
    class S1Smem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    name = (
        f"ml5_pfs1_i{INTER}_bm{BM}_mw{M_WAVES}_nw{N_WAVES}_bnw{BN_WAVE}"
        f"_lw{LA_W}_la{LA_A}_cm{W_CM}_lds{int(LDS_EPILOGUE)}_xcd{int(XCD_REMAP)}"
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_tok: fx.Int64,
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        m_tokens: fx.Int32,
        routes: fx.Int32,
        max_blks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        m_wave = wave // N_WAVES if const_expr(M_WAVES > 1) else fx.Int32(0)
        n_wave = wave % N_WAVES if const_expr(N_WAVES > 1) else fx.Int32(0)

        tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_total_blks, num_records_bytes=4
        )
        total_blks = fx.Int32(
            buffer_ops.buffer_load(
                tot_rsrc, fx.Int32(0), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )

        if const_expr(LDS_EPILOGUE):
            lds_raw = fx.SharedAllocator().allocate(S1Smem).peek().raw.ptr
            lds_wave_base = fx.Int32(fx.ptrtoint(lds_raw)) + wave * fx.Int32(
                WAVE_LDS_BYTES
            )
        if const_expr(XCD_REMAP):
            wg = fx.block_idx.x
            xcd = wg % fx.Int32(8)
            slot = wg // fx.Int32(8)
            n_blk = slot % fx.Int32(N_TILES)
            blk_in_xcd = slot // fx.Int32(N_TILES)
            blks_per_xcd = (total_blks + fx.Int32(7)) // fx.Int32(8)
            blk = xcd * blks_per_xcd + blk_in_xcd
            blk_valid = (blk_in_xcd < blks_per_xcd) & (blk < total_blks)
        else:
            n_blk = fx.block_idx.x
            blk = fx.block_idx.y
            blk_valid = blk < total_blks
        if blk_valid:
            be_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_expert, num_records_bytes=max_blks * fx.Int32(4)
            )
            bs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_start, num_records_bytes=max_blks * fx.Int32(4)
            )
            bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_count, num_records_bytes=max_blks * fx.Int32(4)
            )

            e = fx.Int32(
                buffer_ops.buffer_load(
                    be_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            bstart = fx.Int32(
                buffer_ops.buffer_load(
                    bs_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            cnt = fx.Int32(
                buffer_ops.buffer_load(
                    bc_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

            m_wave_off = m_wave * fx.Int32(BM_WAVE)
            if m_wave_off < cnt:
                l32 = lane % 32
                h32 = lane // 32
                n_hi = l32 // 16
                n16 = l32 % 16

                w1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_w1 + fx.Int64(e) * fx.Int64(W1_EXPERT_BYTES),
                    num_records_bytes=W1_EXPERT_BYTES,
                )
                s1_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_s1 + fx.Int64(e) * fx.Int64(S1_EXPERT_BYTES),
                    num_records_bytes=S1_EXPERT_BYTES,
                )
                xq_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_xq, num_records_bytes=m_tokens * fx.Int32(H)
                )
                xs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_xs, num_records_bytes=m_tokens * fx.Int32(H // 32)
                )
                st_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_sorted_tok + fx.Int64(bstart) * fx.Int64(4),
                    num_records_bytes=BM * 4,
                )

                n_base32 = (n_blk * fx.Int32(N_WAVES) + n_wave) * fx.Int32(N_SUBS)

                # Preload all W1 scales (K_SCB = 3 per n_sub) and pack 4 k64 bytes via
                # v_perm_b32
                perm_sel_w = fx.Int32(0x06020400) + n_hi * fx.Int32(0x01010101)
                sw = []
                for ns in range_constexpr(N_SUBS):
                    n32 = n_base32 + fx.Int32(ns)
                    sw_ns = []
                    for kb in range_constexpr(K_SCB):
                        base_sc = (n32 * fx.Int32(K_SCB) + fx.Int32(kb)) * fx.Int32(64)
                        dw0 = fx.Int32(
                            buffer_ops.buffer_load(
                                s1_rsrc,
                                base_sc + h32 * fx.Int32(16) + n16,
                                vec_width=1,
                                dtype=fx.Int32,
                                cache_modifier=W_CM,
                            )
                        )
                        dw1 = fx.Int32(
                            buffer_ops.buffer_load(
                                s1_rsrc,
                                base_sc + (fx.Int32(2) + h32) * fx.Int32(16) + n16,
                                vec_width=1,
                                dtype=fx.Int32,
                                cache_modifier=W_CM,
                            )
                        )
                        sw_ns.append(_v_perm_b32(dw1, dw0, perm_sel_w))
                    sw.append(sw_ns)

                # Load token indices and all A scales (K_SCB = 3 per m_sub)
                perm_sel_a = fx.Int32(0x06040200) + h32 * fx.Int32(0x01010101)
                valid_m = []
                sa = []
                a_base_dw = []
                for ms in range_constexpr(M_SUBS):
                    row_in_blk = m_wave_off + fx.Int32(ms * 32) + l32
                    vm = row_in_blk < cnt
                    valid_m.append(vm)
                    tok_m = fx.Int32(
                        buffer_ops.buffer_load(
                            st_rsrc, row_in_blk, vec_width=1, dtype=fx.Int32, mask=vm
                        )
                    )
                    xs_dw_base = tok_m * fx.Int32(6)
                    xs_v4 = Vec(
                        buffer_ops.buffer_load(
                            xs_rsrc, xs_dw_base, vec_width=4, dtype=fx.Int32, mask=vm
                        )
                    )
                    xs_v2 = Vec(
                        buffer_ops.buffer_load(
                            xs_rsrc,
                            xs_dw_base + fx.Int32(4),
                            vec_width=2,
                            dtype=fx.Int32,
                            mask=vm,
                        )
                    )
                    sa_ms = [
                        vm.select(
                            _v_perm_b32(
                                fx.Int32(xs_v4[1]), fx.Int32(xs_v4[0]), perm_sel_a
                            ),
                            fx.Int32(0x7F7F7F7F),
                        ),
                        vm.select(
                            _v_perm_b32(
                                fx.Int32(xs_v4[3]), fx.Int32(xs_v4[2]), perm_sel_a
                            ),
                            fx.Int32(0x7F7F7F7F),
                        ),
                        vm.select(
                            _v_perm_b32(
                                fx.Int32(xs_v2[1]), fx.Int32(xs_v2[0]), perm_sel_a
                            ),
                            fx.Int32(0x7F7F7F7F),
                        ),
                    ]
                    sa.append(sa_ms)
                    a_base_dw.append(tok_m * fx.Int32(H // 4) + h32 * fx.Int32(4))

                w_base_dw = [
                    ((n_base32 + fx.Int32(ns)) * fx.Int32(2) + n_hi)
                    * fx.Int32(K_32 * 64)
                    + h32 * fx.Int32(64)
                    + n16 * fx.Int32(4)
                    for ns in range_constexpr(N_SUBS)
                ]

                def load_w(k64: int):
                    return [
                        Vec(
                            buffer_ops.buffer_load(
                                w1_rsrc,
                                w_base_dw[ns],
                                vec_width=4,
                                dtype=fx.Int32,
                                cache_modifier=W_CM,
                                soffset_bytes=k64 * 512,
                            )
                        )
                        for ns in range_constexpr(N_SUBS)
                    ]

                def load_a(k64: int):
                    res = []
                    for ms in range_constexpr(M_SUBS):
                        vm = valid_m[ms]
                        a0 = Vec(
                            buffer_ops.buffer_load(
                                xq_rsrc,
                                a_base_dw[ms],
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=vm,
                                soffset_bytes=k64 * 64,
                            )
                        )
                        a1 = Vec(
                            buffer_ops.buffer_load(
                                xq_rsrc,
                                a_base_dw[ms] + fx.Int32(8),
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=vm,
                                soffset_bytes=k64 * 64,
                            )
                        )
                        res.append(
                            Vec.from_elements(
                                [a0[j] for j in range(4)] + [a1[j] for j in range(4)],
                                fx.Int32,
                            )
                        )
                    return res

                w_q = {k64: load_w(k64) for k64 in range_constexpr(min(LA_W, K_STEPS))}
                a_q = {k64: load_a(k64) for k64 in range_constexpr(min(LA_A, K_STEPS))}
                accs = [[None for _ in range(N_SUBS)] for _ in range(M_SUBS)]

                for k64 in range_constexpr(K_STEPS):
                    if const_expr(k64 + LA_W < K_STEPS):
                        w_q[k64 + LA_W] = load_w(k64 + LA_W)
                    if const_expr(k64 + LA_A < K_STEPS):
                        a_q[k64 + LA_A] = load_a(k64 + LA_A)
                    w_cur = w_q[k64]
                    a_cur = a_q[k64]
                    kb = k64 // 4
                    opsel = k64 % 4
                    for ms in range_constexpr(M_SUBS):
                        for ns in range_constexpr(N_SUBS):
                            accs[ms][ns] = _mfma32_fp4_fp8(
                                w_cur[ns],
                                a_cur[ms],
                                accs[ms][ns],
                                sw[ns][kb],
                                sa[ms][kb],
                                opsel,
                            )

                # Epilogue: clamped ReLU^2 + MXFP8 quant + sorted store
                actq_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_actq + fx.Int64(bstart) * fx.Int64(INTER),
                    num_records_bytes=BM * INTER,
                )
                acts_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_acts + fx.Int64(bstart) * fx.Int64(INTER // 32),
                    num_records_bytes=BM * (INTER // 32),
                )

                peer_lane = lane ^ fx.Int32(32)

                for ms in range_constexpr(M_SUBS):
                    row_in_blk = m_wave_off + fx.Int32(ms * 32) + l32
                    vm = valid_m[ms]
                    sbs = []
                    for ns in range_constexpr(N_SUBS):
                        v = Vec(accs[ms][ns])
                        act_vals = [
                            _clamped_relu2_exact(fx.Float32(v[i]), CLAMP)
                            for i in range_constexpr(16)
                        ]
                        # Balanced max tree over 16 values
                        m0 = [
                            _maxnum(act_vals[2 * i], act_vals[2 * i + 1])
                            for i in range_constexpr(8)
                        ]
                        m1 = [
                            _maxnum(m0[2 * i], m0[2 * i + 1])
                            for i in range_constexpr(4)
                        ]
                        m2 = [
                            _maxnum(m1[2 * i], m1[2 * i + 1])
                            for i in range_constexpr(2)
                        ]
                        am = _maxnum(m2[0], m2[1])
                        am_peer = _ds_bpermute_i32(peer_lane, _bits(am)).bitcast(
                            fx.Float32
                        )
                        am = _maxnum(am, am_peer)
                        sb, rescale = _e8m0_and_rescale_from_amax(am)
                        sbs.append(sb)
                        dws = []
                        for g in range_constexpr(4):
                            lo16 = _e4m3_pair(
                                act_vals[4 * g + 0] * rescale,
                                act_vals[4 * g + 1] * rescale,
                            )
                            hi16 = _e4m3_pair(
                                act_vals[4 * g + 2] * rescale,
                                act_vals[4 * g + 3] * rescale,
                            )
                            dws.append(lo16 | (hi16 << fx.Int32(16)))
                        if const_expr(LDS_EPILOGUE):
                            lds_row_off = (
                                l32 * fx.Int32(STRIDE_DW * 4)
                                + fx.Int32(ns * 32)
                                + h32 * fx.Int32(4)
                            )
                            for g in range_constexpr(4):
                                fx.ptr_store(
                                    dws[g],
                                    _lds_ptr(
                                        lds_wave_base,
                                        T.i32,
                                        lds_row_off + fx.Int32(g * 8),
                                        align=4,
                                    ),
                                )
                        else:
                            if vm:
                                dw_base = (
                                    row_in_blk * fx.Int32(INTER)
                                    + (n_base32 + fx.Int32(ns)) * fx.Int32(32)
                                ) // fx.Int32(4) + h32
                                for g in range_constexpr(4):
                                    buffer_ops.buffer_store(
                                        dws[g], actq_rsrc, dw_base + fx.Int32(g * 2)
                                    )

                    # Store packed E8M0 scale bytes for row_in_blk (lane h32 == 0)
                    if vm:  # noqa: SIM102 - nested FlyDSL predicates
                        if h32 == fx.Int32(0):
                            if const_expr(N_SUBS == 4):
                                sb_dw = (
                                    sbs[0]
                                    | (sbs[1] << fx.Int32(8))
                                    | (sbs[2] << fx.Int32(16))
                                    | (sbs[3] << fx.Int32(24))
                                )
                                buffer_ops.buffer_store(
                                    sb_dw,
                                    acts_rsrc,
                                    row_in_blk * fx.Int32(INTER // 128)
                                    + (n_base32 // fx.Int32(4)),
                                )
                            else:
                                sb_16 = (sbs[0] | (sbs[1] << fx.Int32(8))).to(fx.Int16)
                                buffer_ops.buffer_store(
                                    sb_16,
                                    acts_rsrc,
                                    row_in_blk * fx.Int32(INTER // 64)
                                    + (n_base32 // fx.Int32(2)),
                                )

                    # Intra-wave coalesced store from private wave LDS (no s_barrier
                    # needed!)
                    if const_expr(LDS_EPILOGUE):
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        if const_expr(BN_WAVE == 128):
                            # 8 lanes per row x 16 bytes = 128B full cache line per row,
                            # 8 rows/iter
                            r_loc = lane // 8
                            c_loc = lane % 8
                            for r_it in range_constexpr(4):
                                rr = fx.Int32(r_it * 8) + r_loc
                                row_out = m_wave_off + fx.Int32(ms * 32) + rr
                                if row_out < cnt:
                                    lds_off = rr * fx.Int32(
                                        STRIDE_DW * 4
                                    ) + c_loc * fx.Int32(16)
                                    v0 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base, T.i32, lds_off, align=4
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    v1 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.i32,
                                                lds_off + fx.Int32(4),
                                                align=4,
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    v2 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.i32,
                                                lds_off + fx.Int32(8),
                                                align=4,
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    v3 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.i32,
                                                lds_off + fx.Int32(12),
                                                align=4,
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    vec4 = Vec.from_elements([v0, v1, v2, v3], fx.Int32)
                                    dst_dw = (
                                        row_out * fx.Int32(INTER)
                                        + n_base32 * fx.Int32(32)
                                    ) // fx.Int32(4) + c_loc * fx.Int32(4)
                                    buffer_ops.buffer_store(vec4, actq_rsrc, dst_dw)
                        else:
                            # BN_WAVE == 64: 4 lanes per row x 16 bytes = 64B, 16
                            # rows/iter
                            r_loc = lane // 4
                            c_loc = lane % 4
                            for r_it in range_constexpr(2):
                                rr = fx.Int32(r_it * 16) + r_loc
                                row_out = m_wave_off + fx.Int32(ms * 32) + rr
                                if row_out < cnt:
                                    lds_off = rr * fx.Int32(
                                        STRIDE_DW * 4
                                    ) + c_loc * fx.Int32(16)
                                    v0 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base, T.i32, lds_off, align=4
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    v1 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.i32,
                                                lds_off + fx.Int32(4),
                                                align=4,
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    v2 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.i32,
                                                lds_off + fx.Int32(8),
                                                align=4,
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    v3 = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.i32,
                                                lds_off + fx.Int32(12),
                                                align=4,
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    vec4 = Vec.from_elements([v0, v1, v2, v3], fx.Int32)
                                    dst_dw = (
                                        row_out * fx.Int32(INTER)
                                        + n_base32 * fx.Int32(32)
                                    ) // fx.Int32(4) + c_loc * fx.Int32(4)
                                    buffer_ops.buffer_store(vec4, actq_rsrc, dst_dw)
                        if const_expr(M_SUBS > 1):
                            fx.rocdl.s_waitcnt(lgkmcnt=0)

    @flyc.jit
    def launch(
        arg_xq: fx.Int64,
        arg_xs: fx.Int64,
        arg_w1: fx.Int64,
        arg_s1: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_tok: fx.Int64,
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        m_tokens: fx.Int32,
        routes: fx.Int32,
        max_blks: fx.Int32,
        gx: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_xq,
            arg_xs,
            arg_w1,
            arg_s1,
            arg_blk_expert,
            arg_blk_start,
            arg_blk_count,
            arg_total_blks,
            arg_sorted_tok,
            arg_actq,
            arg_acts,
            m_tokens,
            routes,
            max_blks,
        ).launch(grid=(gx, gy, 1), block=(THREADS, 1, 1), stream=stream)

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 11),
        *([fx.Int32(1)] * 5),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_prefill_stage2_w2(
    *,
    E: int = 512,
    H: int = 768,
    INTER: int = 2048,
    BM: int = 128,
    M_WAVES: int = 2,
    N_WAVES: int = 2,
    BN_WAVE: int = 128,
    LA_W: int = 2,
    LA_A: int = 2,
    W_CM: int = 0,
    A_CM: int = 0,
    LDS_EPILOGUE: bool = False,
    XCD_REMAP: bool = True,
):
    """Grouped 32x32x64 MFMA GEMM2 on sorted actq/acts + FP32 weighted route scatter."""
    BM_WAVE = BM // M_WAVES
    BN_WG = N_WAVES * BN_WAVE
    assert H == 768 and INTER % 256 == 0 and BM % M_WAVES == 0 and BM_WAVE % 32 == 0
    assert H % BN_WG == 0 and BN_WAVE in (64, 128)
    M_SUBS = BM_WAVE // 32
    N_SUBS = BN_WAVE // 32
    N_TILES = H // BN_WG
    K_STEPS = INTER // 64
    K_32 = INTER // 32
    K_SCB = INTER // 256
    WAVES = M_WAVES * N_WAVES
    THREADS = WAVES * 64
    W2_EXPERT_BYTES = H * (INTER // 2)
    S2_EXPERT_BYTES = H * (INTER // 32)

    # Optional per-wave private LDS for 128B-coalesced FP32 scatter (1 N_SUB = 32x32 f32
    # = 4 KB + 128B r_ids)
    S2_STRIDE_F = 33  # +1 float padding per row -> 0 bank conflicts
    WAVE_LDS_BYTES = 32 * S2_STRIDE_F * 4 + 128
    LDS_BYTES = WAVES * WAVE_LDS_BYTES if LDS_EPILOGUE else 16

    @fx.struct
    class S2Smem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    name = (
        f"ml5_pfs2_i{INTER}_bm{BM}_mw{M_WAVES}_nw{N_WAVES}_bnw{BN_WAVE}"
        f"_lw{LA_W}_la{LA_A}_wcm{W_CM}_acm{A_CM}"
        f"_lds{int(LDS_EPILOGUE)}_xcd{int(XCD_REMAP)}"
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_routes: fx.Int64,
        arg_sorted_wt: fx.Int64,
        arg_down: fx.Int64,
        routes: fx.Int32,
        max_blks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        m_wave = wave // N_WAVES if const_expr(M_WAVES > 1) else fx.Int32(0)
        n_wave = wave % N_WAVES if const_expr(N_WAVES > 1) else fx.Int32(0)

        tot_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_total_blks, num_records_bytes=4
        )
        total_blks = fx.Int32(
            buffer_ops.buffer_load(
                tot_rsrc, fx.Int32(0), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )

        if const_expr(LDS_EPILOGUE):
            lds_raw = fx.SharedAllocator().allocate(S2Smem).peek().raw.ptr
            lds_wave_base = fx.Int32(fx.ptrtoint(lds_raw)) + wave * fx.Int32(
                WAVE_LDS_BYTES
            )
            lds_rids_base = lds_wave_base + fx.Int32(32 * S2_STRIDE_F * 4)
        if const_expr(XCD_REMAP):
            wg = fx.block_idx.x
            xcd = wg % fx.Int32(8)
            slot = wg // fx.Int32(8)
            n_blk = slot % fx.Int32(N_TILES)
            blk_in_xcd = slot // fx.Int32(N_TILES)
            blks_per_xcd = (total_blks + fx.Int32(7)) // fx.Int32(8)
            blk = xcd * blks_per_xcd + blk_in_xcd
            blk_valid = (blk_in_xcd < blks_per_xcd) & (blk < total_blks)
        else:
            n_blk = fx.block_idx.x
            blk = fx.block_idx.y
            blk_valid = blk < total_blks
        if blk_valid:
            be_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_expert, num_records_bytes=max_blks * fx.Int32(4)
            )
            bs_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_start, num_records_bytes=max_blks * fx.Int32(4)
            )
            bc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_blk_count, num_records_bytes=max_blks * fx.Int32(4)
            )

            e = fx.Int32(
                buffer_ops.buffer_load(
                    be_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            bstart = fx.Int32(
                buffer_ops.buffer_load(
                    bs_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            cnt = fx.Int32(
                buffer_ops.buffer_load(
                    bc_rsrc, blk, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

            m_wave_off = m_wave * fx.Int32(BM_WAVE)
            if m_wave_off < cnt:
                l32 = lane % 32
                h32 = lane // 32
                n_hi = l32 // 16
                n16 = l32 % 16

                w2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_w2 + fx.Int64(e) * fx.Int64(W2_EXPERT_BYTES),
                    num_records_bytes=W2_EXPERT_BYTES,
                )
                s2_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_s2 + fx.Int64(e) * fx.Int64(S2_EXPERT_BYTES),
                    num_records_bytes=S2_EXPERT_BYTES,
                )
                actq_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_actq + fx.Int64(bstart) * fx.Int64(INTER),
                    num_records_bytes=BM * INTER,
                )
                acts_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_acts + fx.Int64(bstart) * fx.Int64(INTER // 32),
                    num_records_bytes=BM * (INTER // 32),
                )
                sr_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_sorted_routes + fx.Int64(bstart) * fx.Int64(4),
                    num_records_bytes=BM * 4,
                )
                sw_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_sorted_wt + fx.Int64(bstart) * fx.Int64(4),
                    num_records_bytes=BM * 4,
                )
                down_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_down, num_records_bytes=routes * fx.Int32(H * 4)
                )

                n_base32 = (n_blk * fx.Int32(N_WAVES) + n_wave) * fx.Int32(N_SUBS)
                perm_sel_w = fx.Int32(0x06020400) + n_hi * fx.Int32(0x01010101)
                perm_sel_a = fx.Int32(0x06040200) + h32 * fx.Int32(0x01010101)

                valid_m = []
                a_base_dw = []
                as_base_dw = []
                for ms in range_constexpr(M_SUBS):
                    row_in_blk = m_wave_off + fx.Int32(ms * 32) + l32
                    vm = row_in_blk < cnt
                    valid_m.append(vm)
                    a_base_dw.append(
                        row_in_blk * fx.Int32(INTER // 4) + h32 * fx.Int32(4)
                    )
                    as_base_dw.append(row_in_blk * fx.Int32(INTER // 128))

                w_base_dw = [
                    ((n_base32 + fx.Int32(ns)) * fx.Int32(2) + n_hi)
                    * fx.Int32(K_32 * 64)
                    + h32 * fx.Int32(64)
                    + n16 * fx.Int32(4)
                    for ns in range_constexpr(N_SUBS)
                ]
                s_base_dw = [
                    (n_base32 + fx.Int32(ns)) * fx.Int32(K_SCB * 64)
                    + h32 * fx.Int32(16)
                    + n16
                    for ns in range_constexpr(N_SUBS)
                ]

                def load_w(k64: int):
                    return [
                        Vec(
                            buffer_ops.buffer_load(
                                w2_rsrc,
                                w_base_dw[ns],
                                vec_width=4,
                                dtype=fx.Int32,
                                cache_modifier=W_CM,
                                soffset_bytes=k64 * 512,
                            )
                        )
                        for ns in range_constexpr(N_SUBS)
                    ]

                def load_a(k64: int):
                    res = []
                    for ms in range_constexpr(M_SUBS):
                        vm = valid_m[ms]
                        a0 = Vec(
                            buffer_ops.buffer_load(
                                actq_rsrc,
                                a_base_dw[ms],
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=vm,
                                cache_modifier=A_CM,
                                soffset_bytes=k64 * 64,
                            )
                        )
                        a1 = Vec(
                            buffer_ops.buffer_load(
                                actq_rsrc,
                                a_base_dw[ms] + fx.Int32(8),
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=vm,
                                cache_modifier=A_CM,
                                soffset_bytes=k64 * 64,
                            )
                        )
                        res.append(
                            Vec.from_elements(
                                [a0[j] for j in range(4)] + [a1[j] for j in range(4)],
                                fx.Int32,
                            )
                        )
                    return res

                def load_sw_kb(kb: int):
                    res = []
                    for ns in range_constexpr(N_SUBS):
                        dw0 = fx.Int32(
                            buffer_ops.buffer_load(
                                s2_rsrc,
                                s_base_dw[ns],
                                vec_width=1,
                                dtype=fx.Int32,
                                cache_modifier=W_CM,
                                soffset_bytes=kb * 256,
                            )
                        )
                        dw1 = fx.Int32(
                            buffer_ops.buffer_load(
                                s2_rsrc,
                                s_base_dw[ns] + fx.Int32(32),
                                vec_width=1,
                                dtype=fx.Int32,
                                cache_modifier=W_CM,
                                soffset_bytes=kb * 256,
                            )
                        )
                        res.append(_v_perm_b32(dw1, dw0, perm_sel_w))
                    return res

                def load_sa_kb(kb: int):
                    res = []
                    for ms in range_constexpr(M_SUBS):
                        vm = valid_m[ms]
                        v2 = Vec(
                            buffer_ops.buffer_load(
                                acts_rsrc,
                                as_base_dw[ms],
                                vec_width=2,
                                dtype=fx.Int32,
                                mask=vm,
                                cache_modifier=A_CM,
                                soffset_bytes=kb * 8,
                            )
                        )
                        res.append(
                            vm.select(
                                _v_perm_b32(
                                    fx.Int32(v2[1]), fx.Int32(v2[0]), perm_sel_a
                                ),
                                fx.Int32(0x7F7F7F7F),
                            )
                        )
                    return res

                S_LA = 2
                w_q = {k64: load_w(k64) for k64 in range_constexpr(min(LA_W, K_STEPS))}
                a_q = {k64: load_a(k64) for k64 in range_constexpr(min(LA_A, K_STEPS))}
                sw_q = {kb: load_sw_kb(kb) for kb in range_constexpr(min(S_LA, K_SCB))}
                sa_q = {kb: load_sa_kb(kb) for kb in range_constexpr(min(S_LA, K_SCB))}
                accs = [[None for _ in range(N_SUBS)] for _ in range(M_SUBS)]

                pre_rids = None
                pre_wts = None

                for k64 in range_constexpr(K_STEPS):
                    if const_expr(k64 + LA_W < K_STEPS):
                        w_q[k64 + LA_W] = load_w(k64 + LA_W)
                    if const_expr(k64 + LA_A < K_STEPS):
                        a_q[k64 + LA_A] = load_a(k64 + LA_A)
                    kb = k64 // 4
                    opsel = k64 % 4
                    if const_expr(opsel == 0 and kb + S_LA < K_SCB):
                        sw_q[kb + S_LA] = load_sw_kb(kb + S_LA)
                        sa_q[kb + S_LA] = load_sa_kb(kb + S_LA)
                    if const_expr(k64 == K_STEPS - 4):
                        pre_rids = [
                            fx.Int32(
                                buffer_ops.buffer_load(
                                    sr_rsrc,
                                    m_wave_off + fx.Int32(ms * 32) + l32,
                                    vec_width=1,
                                    dtype=fx.Int32,
                                    mask=valid_m[ms],
                                )
                            )
                            for ms in range_constexpr(M_SUBS)
                        ]
                        pre_wts = [
                            fx.Float32(
                                buffer_ops.buffer_load(
                                    sw_rsrc,
                                    m_wave_off + fx.Int32(ms * 32) + l32,
                                    vec_width=1,
                                    dtype=fx.Float32,
                                    mask=valid_m[ms],
                                )
                            )
                            for ms in range_constexpr(M_SUBS)
                        ]

                    w_cur = w_q[k64]
                    a_cur = a_q[k64]
                    sw_cur = sw_q[kb]
                    sa_cur = sa_q[kb]
                    for ms in range_constexpr(M_SUBS):
                        for ns in range_constexpr(N_SUBS):
                            accs[ms][ns] = _mfma32_fp4_fp8(
                                w_cur[ns],
                                a_cur[ms],
                                accs[ms][ns],
                                sw_cur[ns],
                                sa_cur[ms],
                                opsel,
                            )

                for ms in range_constexpr(M_SUBS):
                    vm = valid_m[ms]
                    r_id = pre_rids[ms]
                    wt = pre_wts[ms]
                    if const_expr(LDS_EPILOGUE):
                        if h32 == fx.Int32(0):
                            fx.ptr_store(
                                r_id,
                                _lds_ptr(
                                    lds_rids_base, T.i32, l32 * fx.Int32(4), align=4
                                ),
                            )
                        r_loc = lane // 8
                        c_loc = lane % 8
                        for ns in range_constexpr(N_SUBS):
                            v = Vec(accs[ms][ns])
                            for g in range_constexpr(4):
                                row_off = l32 * fx.Int32(S2_STRIDE_F * 4) + (
                                    fx.Int32(g * 8) + h32 * fx.Int32(4)
                                ) * fx.Int32(4)
                                for r in range_constexpr(4):
                                    fx.ptr_store(
                                        fx.Float32(v[4 * g + r]) * wt,
                                        _lds_ptr(
                                            lds_wave_base,
                                            T.f32,
                                            row_off + fx.Int32(r * 4),
                                            align=4,
                                        ),
                                    )
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            col_base = (n_base32 + fx.Int32(ns)) * fx.Int32(32)
                            for r_it in range_constexpr(4):
                                rr = fx.Int32(r_it * 8) + r_loc
                                row_blk = m_wave_off + fx.Int32(ms * 32) + rr
                                if row_blk < cnt:
                                    rid_r = fx.Int32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_rids_base,
                                                T.i32,
                                                rr * fx.Int32(4),
                                                align=4,
                                            ),
                                            result_type=T.i32,
                                        )
                                    )
                                    lds_off = rr * fx.Int32(
                                        S2_STRIDE_F * 4
                                    ) + c_loc * fx.Int32(16)
                                    f0 = fx.Float32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base, T.f32, lds_off, align=4
                                            ),
                                            result_type=T.f32,
                                        )
                                    )
                                    f1 = fx.Float32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.f32,
                                                lds_off + fx.Int32(4),
                                                align=4,
                                            ),
                                            result_type=T.f32,
                                        )
                                    )
                                    f2 = fx.Float32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.f32,
                                                lds_off + fx.Int32(8),
                                                align=4,
                                            ),
                                            result_type=T.f32,
                                        )
                                    )
                                    f3 = fx.Float32(
                                        fx.ptr_load(
                                            _lds_ptr(
                                                lds_wave_base,
                                                T.f32,
                                                lds_off + fx.Int32(12),
                                                align=4,
                                            ),
                                            result_type=T.f32,
                                        )
                                    )
                                    out4 = Vec.from_elements(
                                        [f0, f1, f2, f3], fx.Float32
                                    )
                                    buffer_ops.buffer_store(
                                        out4,
                                        down_rsrc,
                                        rid_r * fx.Int32(H)
                                        + col_base
                                        + c_loc * fx.Int32(4),
                                    )
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                    else:
                        if vm:
                            row_base = r_id * fx.Int32(H)
                            for ns in range_constexpr(N_SUBS):
                                v = Vec(accs[ms][ns])
                                col_base = (
                                    row_base
                                    + (n_base32 + fx.Int32(ns)) * fx.Int32(32)
                                    + h32 * fx.Int32(4)
                                )
                                for g in range_constexpr(4):
                                    out4 = Vec.from_elements(
                                        [
                                            fx.Float32(v[4 * g + 0]) * wt,
                                            fx.Float32(v[4 * g + 1]) * wt,
                                            fx.Float32(v[4 * g + 2]) * wt,
                                            fx.Float32(v[4 * g + 3]) * wt,
                                        ],
                                        fx.Float32,
                                    )
                                    buffer_ops.buffer_store(
                                        out4, down_rsrc, col_base + fx.Int32(g * 8)
                                    )

    @flyc.jit
    def launch(
        arg_actq: fx.Int64,
        arg_acts: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_start: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_total_blks: fx.Int64,
        arg_sorted_routes: fx.Int64,
        arg_sorted_wt: fx.Int64,
        arg_down: fx.Int64,
        routes: fx.Int32,
        max_blks: fx.Int32,
        gx: fx.Int32,
        gy: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_actq,
            arg_acts,
            arg_w2,
            arg_s2,
            arg_blk_expert,
            arg_blk_start,
            arg_blk_count,
            arg_total_blks,
            arg_sorted_routes,
            arg_sorted_wt,
            arg_down,
            routes,
            max_blks,
        ).launch(grid=(gx, gy, 1), block=(THREADS, 1, 1), stream=stream)

    return flyc.compile(
        launch,
        *([fx.Int64(0)] * 11),
        *([fx.Int32(1)] * 4),
        fx.Stream(0),
        compile_only=True,
    )


@functools.cache
def compile_prefill_sum_top10(H: int = 768):
    """Reduce the top 10 in FP32 with 64-bit offsets and streaming reads."""
    assert H == 768

    @flyc.kernel(name="ml5_pf_sum_top10_h768", known_block_size=[192, 1, 1])
    def kernel(
        arg_down: fx.Int64,
        arg_ids: fx.Int64,
        arg_out: fx.Int64,
        m_tokens: fx.Int32,
    ):
        t = fx.block_idx.x
        tid = fx.thread_idx.x
        d_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_down + fx.Int64(t) * fx.Int64(10 * H * 4),
            num_records_bytes=10 * H * 4,
        )
        ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_ids + fx.Int64(t) * fx.Int64(10 * 4),
            num_records_bytes=10 * 4,
        )
        o_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_out + fx.Int64(t) * fx.Int64(H * 2),
            num_records_bytes=H * 2,
        )
        col = tid * fx.Int32(4)

        valids = [
            fx.Int32(
                buffer_ops.buffer_load(
                    ids_rsrc,
                    fx.Int32(i),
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
                    col + fx.Int32(i * H),
                    vec_width=4,
                    dtype=fx.Float32,
                    mask=valids[i],
                    cache_modifier=CM_NT,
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
        buffer_ops.buffer_store(out2, o_rsrc, tid * fx.Int32(2))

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

    return flyc.compile(
        launch,
        fx.Int64(0),
        fx.Int64(0),
        fx.Int64(0),
        fx.Int32(1),
        fx.Stream(0),
        compile_only=True,
    )


def select_prefill_config(tokens: int, inter: int) -> PrefillConfig:
    """Select tuned tile config for gfx950 prefill (M > 160)."""
    return PRESET_BEST_BM64


def fused_mxfp4_experts_prefill_flydsl(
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
    config: PrefillConfig | None = None,
) -> torch.Tensor:
    """Run bit-exact gfx950 FlyDSL 32x32x64 grouped-MFMA prefill experts."""
    M, H = x.shape
    E, INTER, _ = w1_sh.shape
    topk = topk_ids.shape[1]
    routes = M * topk
    assert E == 512 and H == 768 and INTER in (2048, 4096) and topk == 10
    assert x.dtype == torch.bfloat16
    assert topk_ids.shape == topk_weights.shape == (M, topk)
    assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32

    x = x.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    if output is None:
        output = torch.empty_like(x)
    assert (
        output.shape == x.shape and output.is_contiguous() and output.dtype == x.dtype
    )
    if M == 0:
        return output

    cfg = select_prefill_config(M, INTER) if config is None else config
    bm = cfg.bm
    num_parts = cfg.num_parts
    st = torch.cuda.current_stream(x.device)

    max_blks = (routes + bm - 1) // bm + E
    chunk_size = (routes + num_parts - 1) // num_parts
    qh_grid_x = num_parts + (M + 1) // 2

    xq = x.new_empty((M, H), dtype=torch.uint8)
    xs = x.new_empty((M, H // 32), dtype=torch.uint8)
    partials = topk_ids.new_empty((num_parts, E))
    exp_row_off = topk_ids.new_empty((E,))
    blk_expert = topk_ids.new_empty((max_blks,))
    blk_start = topk_ids.new_empty((max_blks,))
    blk_count = topk_ids.new_empty((max_blks,))
    total_blks = topk_ids.new_empty((1,))
    sorted_routes = topk_ids.new_empty((routes,))
    sorted_tok = topk_ids.new_empty((routes,))
    sorted_wt = topk_weights.new_empty((routes,))
    actq = xq.new_empty((routes, INTER))
    acts = xs.new_empty((routes, INTER // 32))
    down = topk_weights.new_empty((routes, H))

    k_qh = compile_prefill_quant_hist(E=E, H=H, NUM_PARTS=num_parts)
    k_scan = compile_prefill_scan_blocks(E=E, BM=bm, NUM_PARTS=num_parts)
    k_scat = compile_prefill_scatter_routes(E=E, TOPK=topk, NUM_PARTS=num_parts)
    k_s1 = compile_prefill_stage1_w1(
        E=E,
        H=H,
        INTER=INTER,
        BM=bm,
        M_WAVES=cfg.s1_m_waves,
        N_WAVES=cfg.s1_n_waves,
        BN_WAVE=cfg.s1_bn_wave,
        LA_W=cfg.s1_la_w,
        LA_A=cfg.s1_la_a,
        W_CM=cfg.s1_w_cm,
        CLAMP=clamp_scale,
        LDS_EPILOGUE=cfg.s1_lds_epilogue,
        XCD_REMAP=cfg.s1_xcd_remap,
    )
    k_s2 = compile_prefill_stage2_w2(
        E=E,
        H=H,
        INTER=INTER,
        BM=bm,
        M_WAVES=cfg.s2_m_waves,
        N_WAVES=cfg.s2_n_waves,
        BN_WAVE=cfg.s2_bn_wave,
        LA_W=cfg.s2_la_w,
        LA_A=cfg.s2_la_a,
        W_CM=cfg.s2_w_cm,
        A_CM=cfg.s2_a_cm,
        LDS_EPILOGUE=cfg.s2_lds_epilogue,
        XCD_REMAP=cfg.s2_xcd_remap,
    )
    k_sum = compile_prefill_sum_top10(H=H)

    s1_n_tiles = INTER // (cfg.s1_n_waves * cfg.s1_bn_wave)
    s2_n_tiles = H // (cfg.s2_n_waves * cfg.s2_bn_wave)
    if cfg.s1_xcd_remap:
        blks_per_xcd = (max_blks + 7) // 8
        s1_gx, s1_gy = 8 * blks_per_xcd * s1_n_tiles, 1
    else:
        s1_gx, s1_gy = s1_n_tiles, max_blks

    if cfg.s2_xcd_remap:
        blks_per_xcd = (max_blks + 7) // 8
        s2_gx, s2_gy = 8 * blks_per_xcd * s2_n_tiles, 1
    else:
        s2_gx, s2_gy = s2_n_tiles, max_blks

    k_qh(
        x.data_ptr(),
        xq.data_ptr(),
        xs.data_ptr(),
        topk_ids.data_ptr(),
        partials.data_ptr(),
        routes,
        M,
        chunk_size,
        qh_grid_x,
        st,
    )
    k_scan(
        partials.data_ptr(),
        exp_row_off.data_ptr(),
        blk_expert.data_ptr(),
        blk_start.data_ptr(),
        blk_count.data_ptr(),
        total_blks.data_ptr(),
        max_blks,
        st,
    )
    k_scat(
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        partials.data_ptr(),
        exp_row_off.data_ptr(),
        sorted_routes.data_ptr(),
        sorted_tok.data_ptr(),
        sorted_wt.data_ptr(),
        routes,
        chunk_size,
        st,
    )
    k_s1(
        xq.data_ptr(),
        xs.data_ptr(),
        w1_sh.data_ptr(),
        s1_sh.data_ptr(),
        blk_expert.data_ptr(),
        blk_start.data_ptr(),
        blk_count.data_ptr(),
        total_blks.data_ptr(),
        sorted_tok.data_ptr(),
        actq.data_ptr(),
        acts.data_ptr(),
        M,
        routes,
        max_blks,
        s1_gx,
        s1_gy,
        st,
    )
    k_s2(
        actq.data_ptr(),
        acts.data_ptr(),
        w2_sh.data_ptr(),
        s2_sh.data_ptr(),
        blk_expert.data_ptr(),
        blk_start.data_ptr(),
        blk_count.data_ptr(),
        total_blks.data_ptr(),
        sorted_routes.data_ptr(),
        sorted_wt.data_ptr(),
        down.data_ptr(),
        routes,
        max_blks,
        s2_gx,
        s2_gy,
        st,
    )
    k_sum(down.data_ptr(), topk_ids.data_ptr(), output.data_ptr(), M, st)
    return output
