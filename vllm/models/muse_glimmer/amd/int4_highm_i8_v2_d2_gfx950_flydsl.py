# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Design 2 CDNA4 (gfx950 / MI355X) Pure FlyDSL High-M INT4 W4A8/I8 Kernels:

  - **Design 2A (`pp8`): 8-Wave (`2x4`) Disjoint-Half Async-G2S Ping-Pong**
      * `128x128_2x4w_pp8` (`sk=1,2,3`), `128x256_2x4w_pp8` (`sk=1,2`),
        `256x128_2x4w_pp8` (`sk=1,2`, `BK=64` half-stage -> `34.8 KiB` LDS,
        `wm=4, wn=1` halving `unpack_u4` & `ws` FP16 VALU!), and fused
        `swiglu 128x128h_2x4w_pp8` (`34.8 KiB` LDS vs V1's `98 KiB`!).
      * Pure MLIR `rocdl.raw_ptr_buffer_load_async_lds` + `asyncmark`/
        `wait_asyncmark` into disjoint per-wavegroup `A_lo`/`A_hi` LDS halves
        (0 `va` VGPRs, 0 `A` `ds_write`, 0 B LDS, 2x L1 B reuse across
        `wave_m=0,1`).
      * Staggered by 1 `s_barrier` + `s_setprio(1)` MFMA bursts with
        **100% peer-MFMA-overlapped 1-quad-streaming `dequant` in Panel 0
        Phase A** (`0x4B400000` packed `v_pk_add_f32` bias trick, `vb_next`
        issued before `dequant` -> 0 `vmcnt(0)`, `sched_barrier(0)` before
        `read_a` -> 0 spills!).
      * Bijective **2D XCD-aware macro-tile swizzle** (`GM=4`, 0 padded WGs)
        keeping both `A` and `B` hot in each XCD's 4 MiB L2 cache at `M=2048/8192`.

  - **Design 2B (`s2`): 4-Wave 2-Stage Async-G2S Ring + 2D XCD Swizzle**
      * `64x64_2x2w_s2`, `128x64_2x2w_s2`, `64x128_1x4w_s2`, `96x128_1x4w_s2`,
        `128x128_1x4w_s2`, `64x256_1x4w_s2`, and fused `64x128h_1x4w_s2`,
        `128x64h_2x2w_s2`.
      * Drops `va` VGPRs to 0 (`-8..-16` VGPRs), unlocking **4 WGs/CU** on
        `64x64`/`128x64`/`64x128` (`<= 128` VGPRs) and **3 WGs/CU** on `96x128`
        (`<= 164` VGPRs), while using `0x4B400000` packed bias on `128x128`,
        `64x256`, and fused SwiGLU tiles (`<= 220` VGPRs, 2 WGs/CU).
"""

import functools
from types import SimpleNamespace

from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

GROUP = 256
_BLOCK_K = 128
_CDNA_BUF_FLAGS = (7 << 12) | (4 << 15)
_OOB_SENTINEL = 0x7FFFFF00


@functools.cache
def _fly():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith, llvm, rocdl, scf
    from flydsl._mlir.ir import Attribute, IndexType, InsertionPoint, Type
    from flydsl.expr import const_expr, range_constexpr
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    def uniform_i32(v):
        return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(v))))

    def uniform_i64(v):
        v64 = fx.Int64(v)
        lo = uniform_i32(v64.to(fx.Int32))
        hi = uniform_i32((v64 >> fx.Int64(32)).to(fx.Int32))
        return (hi.to(fx.Int64) << fx.Int64(32)) | (
            lo.to(fx.Int64) & fx.Int64(0xFFFFFFFF)
        )

    def make_rsrc(addr_i64, num_records_i32):
        u_addr = uniform_i64(addr_i64)
        u_nrec = uniform_i32(num_records_i32)
        base_ptr = llvm.IntToPtrOp(
            Type.parse("!llvm.ptr"), fx.as_ir_value(u_addr)
        ).result
        stride = arith.ConstantOp(T.i16, 0).result
        flags = arith.ConstantOp(T.i32, _CDNA_BUF_FLAGS).result
        return rocdl.MakeBufferRsrcOp(
            Type.parse("!llvm.ptr<8>"),
            base_ptr,
            stride,
            fx.as_ir_value(u_nrec),
            flags,
        ).result

    def lds_ptr(base_i32, off_i32=None):
        addr = (
            fx.Int32(base_i32)
            if off_i32 is None
            else (fx.Int32(base_i32) + fx.Int32(off_i32))
        )
        return llvm.IntToPtrOp(Type.parse("!llvm.ptr<3>"), fx.as_ir_value(addr)).result

    def dma_g2s_async_b128(rsrc, lds_off_uniform_i32, voff_bytes, soff_bytes, cpol=0):
        lds_p = lds_ptr(uniform_i32(lds_off_uniform_i32))
        aux = ir.IntegerAttr.get(T.i32, cpol)
        rocdl.raw_ptr_buffer_load_async_lds(
            rsrc,
            lds_p,
            arith.ConstantOp(T.i32, 16).result,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            arith.ConstantOp(T.i32, 0).result,
            aux=aux,
        )

    def buf_load_v4i32(rsrc, voff_bytes, soff_bytes, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return rocdl.RawPtrBufferLoadOp(
            T.vec(4, T.i32),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=aux,
        ).result

    def buf_load_i32(rsrc, voff_bytes, soff_bytes, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return fx.Int32(
            rocdl.RawPtrBufferLoadOp(
                T.i32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_load_f32(rsrc, voff_bytes, soff_bytes, cpol=0):
        aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
        return fx.Float32(
            rocdl.RawPtrBufferLoadOp(
                T.f32,
                rsrc,
                fx.as_ir_value(fx.Int32(voff_bytes)),
                fx.as_ir_value(uniform_i32(soff_bytes)),
                aux=aux,
            ).result
        )

    def buf_store_v4i32(val, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(val),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def buf_store_f32(val, rsrc, voff_bytes, soff_bytes):
        rocdl.raw_ptr_buffer_store(
            fx.as_ir_value(fx.Float32(val)),
            rsrc,
            fx.as_ir_value(fx.Int32(voff_bytes)),
            fx.as_ir_value(uniform_i32(soff_bytes)),
            aux=ir.IntegerAttr.get(T.i32, 0),
        )

    def lds_store_v4i32(val, base_i32, off_i32):
        llvm.StoreOp(fx.as_ir_value(val), lds_ptr(base_i32, off_i32), alignment=16)

    def lds_store_v2i32(val, base_i32, off_i32):
        llvm.StoreOp(fx.as_ir_value(val), lds_ptr(base_i32, off_i32), alignment=8)

    def lds_store_i32(val, base_i32, off_i32):
        llvm.StoreOp(
            fx.as_ir_value(fx.Int32(val)), lds_ptr(base_i32, off_i32), alignment=4
        )

    def lds_load_v4i32(base_i32, off_i32):
        return llvm.LoadOp(
            T.vec(4, T.i32), lds_ptr(base_i32, off_i32), alignment=16
        ).result

    def fma2(a, b, c):
        return llvm.call_intrinsic(
            T.vec(2, T.f32),
            "llvm.fma.v2f32",
            [fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(c)],
            [],
            [],
        )

    def fabs_f32(a):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32, "llvm.fabs.f32", [fx.as_ir_value(fx.Float32(a))], [], []
            )
        )

    def maxnum_f32(a, b):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.maxnum.f32",
                [fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))],
                [],
                [],
            )
        )

    def unpack_f16_pair(word_i32):
        w = fx.Int32(word_i32)
        lo_h = llvm.BitcastOp(T.f16, fx.as_ir_value(w.to(fx.Int16))).result
        hi_h = llvm.BitcastOp(
            T.f16, fx.as_ir_value(w.shrui(fx.Int32(16)).to(fx.Int16))
        ).result
        return (
            fx.Float32(arith.ExtFOp(T.f32, lo_h).result),
            fx.Float32(arith.ExtFOp(T.f32, hi_h).result),
        )

    def pair_f32(a, b):
        return fx.as_ir_value(
            Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
        )

    def pk_bf16(a, b):
        return fx.Int32(
            fx.rocdl.cvt_pk_bf16_f32(
                fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
            )
        )

    def permlane32_swap_i32(val_i32, is_upper32):
        vi = fx.Int32(val_i32)
        st_ty = Type.parse("!llvm.struct<(i32, i32)>")
        sw = llvm.call_intrinsic(
            st_ty,
            "llvm.amdgcn.permlane32.swap",
            [
                fx.as_ir_value(vi),
                fx.as_ir_value(vi),
                fx.as_ir_value(fx.Boolean(False)),
                fx.as_ir_value(fx.Boolean(False)),
            ],
            [],
            [],
        )
        s0 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [0]).result)
        s1 = fx.Int32(llvm.ExtractValueOp(T.i32, sw, [1]).result)
        return is_upper32.select(s0, s1)

    def mfma32_i8(src0_v4i32, src1_v4i32, acc_v16i32):
        return rocdl.mfma_i32_32x32x32_i8_(
            T.vec(16, T.i32),
            fx.as_ir_value(src0_v4i32),
            fx.as_ir_value(src1_v4i32),
            fx.as_ir_value(acc_v16i32),
            0,
            0,
            Attribute.parse("#rocdl.mfma_perm_b<none>"),
        )

    def i32_to_f32(val):
        return fx.Float32(arith.SIToFPOp(T.f32, fx.as_ir_value(fx.Int32(val))).result)

    def unpack_u4_pair(w0_i32, w1_i32):
        i32 = fx.Int32
        mask = i32(0x0F0F0F0F)
        a = i32(w0_i32)
        b = i32(w1_i32)
        return fx.as_ir_value(
            Vec.from_elements(
                [a & mask, a.shrui(i32(4)) & mask, b & mask, b.shrui(i32(4)) & mask],
                i32,
            )
        )

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        ir=ir,
        arith=arith,
        llvm=llvm,
        rocdl=rocdl,
        scf=scf,
        IndexType=IndexType,
        InsertionPoint=InsertionPoint,
        T=T,
        Vec=Vec,
        const_expr=const_expr,
        range_constexpr=range_constexpr,
        uniform_i32=uniform_i32,
        uniform_i64=uniform_i64,
        make_rsrc=make_rsrc,
        dma_g2s_async_b128=dma_g2s_async_b128,
        buf_load_v4i32=buf_load_v4i32,
        buf_load_i32=buf_load_i32,
        buf_load_f32=buf_load_f32,
        buf_store_v4i32=buf_store_v4i32,
        buf_store_f32=buf_store_f32,
        lds_store_v4i32=lds_store_v4i32,
        lds_store_v2i32=lds_store_v2i32,
        lds_store_i32=lds_store_i32,
        lds_load_v4i32=lds_load_v4i32,
        fma2=fma2,
        fabs_f32=fabs_f32,
        maxnum_f32=maxnum_f32,
        unpack_f16_pair=unpack_f16_pair,
        pair_f32=pair_f32,
        pk_bf16=pk_bf16,
        permlane32_swap_i32=permlane32_swap_i32,
        mfma32_i8=mfma32_i8,
        i32_to_f32=i32_to_f32,
        unpack_u4_pair=unpack_u4_pair,
    )


def _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, gm: int):
    """Bijective 8-XCD-aware 2D macro-tile swizzle (ZERO padded WGs!).

    Assigns each XCD (`wg & 7`) a contiguous slice of `total / 8` WGs ordered
    in 2D row-strips of height `gm`, keeping BOTH `A` and `B` hot inside each
    XCD's 4 MiB L2 cache (4x-8x lower HBM traffic at M=2048/8192).
    """
    i32 = fx.Int32
    total = f.uniform_i32(m_blocks * n_blocks)
    xcd = f.uniform_i32(wg & i32(7))
    loc = f.uniform_i32(wg.shrui(i32(3)))
    q = f.uniform_i32(total.shrui(i32(3)))
    r = f.uniform_i32(total & i32(7))
    start = f.uniform_i32(xcd * q + (xcd < r).select(xcd, r))
    lin = f.uniform_i32(start + loc)

    strip_tiles = f.uniform_i32(i32(gm) * n_blocks)
    strip = f.uniform_i32(lin // strip_tiles)
    rem = f.uniform_i32(lin % strip_tiles)
    m_start = f.uniform_i32(strip * i32(gm))
    m_left = f.uniform_i32(m_blocks - m_start)
    cur_gm = f.uniform_i32((m_left < i32(gm)).select(m_left, i32(gm)))
    m_block = f.uniform_i32(m_start + (rem % cur_gm))
    n_block = f.uniform_i32(rem // cur_gm)
    return m_block, n_block


def _dequant_stream(
    f,
    fx,
    Vec,
    dots,
    sx_l,
    ws_l,
    acc,
    lds_ws_wave,
    lane_x4,
    h,
    wm: int,
    wn: int,
    *,
    use_bias: bool,
    wrong_offset: bool = False,
):
    """Stream 1 quad at a time from wave-private LDS (`ws` staging, 0 barriers)
    with optional `0x4B400000` packed `v_pk_add_f32` unbias."""
    i32, f32 = fx.Int32, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    unbias2 = Vec.filled(2, -12582912.0, f32)
    out_acc = list(acc)
    sx_pairs = [f.pair_f32(sx_l[mi], sx_l[mi]) for mi in range_constexpr(wm)]
    h_x16 = h * i32(16)

    for ni in range_constexpr(wn):
        f.lds_store_i32(ws_l[ni], lds_ws_wave, lane_x4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        elems_mi = [[] for _ in range(wm)]
        for q in range_constexpr(4):
            wq = Vec(f.lds_load_v4i32(lds_ws_wave, i32(q * 32) + h_x16))
            sc0, of0 = f.unpack_f16_pair(wq[0])
            sc1, of1 = f.unpack_f16_pair(wq[1])
            sc2, of2 = f.unpack_f16_pair(wq[2])
            sc3, of3 = f.unpack_f16_pair(wq[3])
            if const_expr(wrong_offset):
                of0 = of1 = of2 = of3 = f32(0.0)
            sc01, sc23 = f.pair_f32(sc0, sc1), f.pair_f32(sc2, sc3)
            of01, of23 = f.pair_f32(of0, of1), f.pair_f32(of2, of3)
            base = q * 4
            for mi in range_constexpr(wm):
                idx = mi * wn + ni
                dv = Vec(dots[idx])
                av = Vec(out_acc[idx])
                sx2 = sx_pairs[mi]
                if const_expr(use_bias):
                    p0 = (
                        Vec(
                            f.pair_f32(
                                i32(dv[base + 0]).bitcast(f32),
                                i32(dv[base + 1]).bitcast(f32),
                            )
                        )
                        + unbias2
                    )
                    p1 = (
                        Vec(
                            f.pair_f32(
                                i32(dv[base + 2]).bitcast(f32),
                                i32(dv[base + 3]).bitcast(f32),
                            )
                        )
                        + unbias2
                    )
                else:
                    p0 = f.pair_f32(
                        f.i32_to_f32(dv[base + 0]), f.i32_to_f32(dv[base + 1])
                    )
                    p1 = f.pair_f32(
                        f.i32_to_f32(dv[base + 2]), f.i32_to_f32(dv[base + 3])
                    )
                t0 = f.fma2(of01, sx2, p0)
                t1 = f.fma2(of23, sx2, p1)
                n0 = Vec(
                    f.fma2(sc01, t0, f.pair_f32(av[base + 0], av[base + 1]))
                )
                n1 = Vec(
                    f.fma2(sc23, t1, f.pair_f32(av[base + 2], av[base + 3]))
                )
                elems_mi[mi].extend([f32(n0[0]), f32(n0[1]), f32(n1[0]), f32(n1[1])])
        for mi in range_constexpr(wm):
            out_acc[mi * wn + ni] = fx.as_ir_value(Vec.from_elements(elems_mi[mi], f32))
        if const_expr(wn > 1):
            fx.rocdl.sched_barrier(0)
    return out_acc


def _dequant_pinned(
    f,
    fx,
    Vec,
    cond_i1,
    dots,
    sx_l,
    ws_l,
    acc,
    lds_ws_wave,
    lane_x4,
    h,
    wm: int,
    wn: int,
    *,
    use_bias: bool,
    wrong_offset: bool = False,
):
    """Materialize `_dequant_stream` before an `scf.IfOp` merge PHI so LLVM
    `MachineSink` cannot sink `dequant(G-2)` past the final group's MFMAs
    (which would otherwise keep both `dots_{G-2}` and `dots_{G-1}` live!)."""
    scf = f.scf
    res_tys = [fx.as_ir_value(v).type for v in acc]
    if_op = scf.IfOp(fx.as_ir_value(cond_i1), res_tys, has_else=True)
    with f.InsertionPoint(if_op.then_block):
        out = _dequant_stream(
            f,
            fx,
            Vec,
            dots,
            sx_l,
            ws_l,
            acc,
            lds_ws_wave,
            lane_x4,
            h,
            wm,
            wn,
            use_bias=use_bias,
            wrong_offset=wrong_offset,
        )
        scf.YieldOp([fx.as_ir_value(v) for v in out])
    with f.InsertionPoint(if_op.else_block):
        scf.YieldOp([fx.as_ir_value(v) for v in acc])
    return list(if_op.results)


def _epilogue_cshuffle_gemm(
    f,
    fx,
    Vec,
    acc,
    *,
    sk: int,
    wm: int,
    wn: int,
    wave,
    wave_m,
    wave_n,
    lane,
    l32,
    h,
    smem,
    row0,
    col0,
    m_rows,
    n_cols,
    tile_m_live,
    split_id,
    p_xs,
    p_y,
):
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob = i32(_OOB_SENTINEL)

    if const_expr(sk == 1):
        xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
        y_buf = f.make_rsrc(
            p_y + i64(row0) * i64(n_cols) * i64(2), tile_m_live * n_cols * i32(2)
        )
        lds_c = f.uniform_i32(smem + wave * i32(2048))
        c_r16 = lane.shrui(i32(2))
        c_q = lane & i32(3)
        l32_mod4 = l32 & i32(3)
        h_x8 = h * i32(8)
        l32_x64 = l32 * i32(64)

        for mi in range_constexpr(wm):
            m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
            row_scale = f.buf_load_f32(xs_buf, (m_base + l32) * i32(4), 0, 0)
            for ni in range_constexpr(wn):
                n_base = f.uniform_i32(
                    col0 + (wave_n * i32(wn) + i32(ni)) * i32(32)
                )
                av = Vec(acc[mi * wn + ni])
                for q in range_constexpr(4):
                    base = q * 4
                    w0 = f.pk_bf16(
                        f32(av[base + 0]) * row_scale,
                        f32(av[base + 1]) * row_scale,
                    )
                    w1 = f.pk_bf16(
                        f32(av[base + 2]) * row_scale,
                        f32(av[base + 3]) * row_scale,
                    )
                    q_swz = i32(q) ^ l32_mod4
                    f.lds_store_v2i32(
                        Vec.from_elements([w0, w1], i32),
                        lds_c,
                        l32_x64 + q_swz * i32(16) + h_x8,
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                for half in range_constexpr(2):
                    r_loc = c_r16 + i32(half * 16)
                    q_swz = c_q ^ (r_loc & i32(3))
                    v4 = f.lds_load_v4i32(lds_c, r_loc * i32(64) + q_swz * i32(16))
                    r_tile = m_base + r_loc
                    voff = (r_tile * n_cols + n_base + c_q * i32(8)) * i32(2)
                    f.buf_store_v4i32(
                        v4, y_buf, (r_tile < tile_m_live).select(voff, oob), 0
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
    else:
        plane_elems = i64(m_rows) * i64(n_cols)
        y_buf = f.make_rsrc(
            p_y + (i64(split_id) * plane_elems + i64(row0) * i64(n_cols)) * i64(4),
            tile_m_live * n_cols * i32(4),
        )
        lds_c = f.uniform_i32(smem + wave * i32(4096))
        c_r8 = lane.shrui(i32(3))
        c_v = lane & i32(7)
        l32_mod8 = l32 & i32(7)
        l32_x128 = l32 * i32(128)
        h_i = h

        for mi in range_constexpr(wm):
            m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
            for ni in range_constexpr(wn):
                n_base = f.uniform_i32(
                    col0 + (wave_n * i32(wn) + i32(ni)) * i32(32)
                )
                av = Vec(acc[mi * wn + ni])
                for q in range_constexpr(4):
                    base = q * 4
                    v_idx = (i32(q * 2) + h_i) ^ l32_mod8
                    f.lds_store_v4i32(
                        Vec.from_elements(
                            [
                                f32(av[base + 0]).bitcast(i32),
                                f32(av[base + 1]).bitcast(i32),
                                f32(av[base + 2]).bitcast(i32),
                                f32(av[base + 3]).bitcast(i32),
                            ],
                            i32,
                        ),
                        lds_c,
                        l32_x128 + v_idx * i32(16),
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                for sub in range_constexpr(4):
                    r_loc = c_r8 + i32(sub * 8)
                    v_swz = c_v ^ (r_loc & i32(7))
                    v4 = f.lds_load_v4i32(lds_c, r_loc * i32(128) + v_swz * i32(16))
                    r_tile = m_base + r_loc
                    voff = (r_tile * n_cols + n_base + c_v * i32(4)) * i32(4)
                    f.buf_store_v4i32(
                        v4, y_buf, (r_tile < tile_m_live).select(voff, oob), 0
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)


def _epilogue_cshuffle_swiglu(
    f,
    fx,
    Vec,
    ag,
    au,
    *,
    wm: int,
    nw: int,
    wave,
    wave_m,
    wave_n,
    lane,
    l32,
    h,
    smem,
    row0,
    col0,
    n_block,
    n_half,
    tile_m_live,
    p_xs,
    p_lut,
    p_h,
    p_peaks,
    drop_silu: bool,
):
    i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
    const_expr, range_constexpr = f.const_expr, f.range_constexpr
    oob = i32(_OOB_SENTINEL)

    xs_buf = f.make_rsrc(p_xs + i64(row0) * i64(4), tile_m_live * i32(4))
    lut_buf = f.make_rsrc(p_lut, i32(2 * 65536))
    h_buf = f.make_rsrc(
        p_h + i64(row0) * i64(n_half) * i64(2), tile_m_live * n_half * i32(2)
    )
    n_peaks = f.uniform_i32(n_half.shrui(i32(5)))
    peak_col = f.uniform_i32(n_block * i32(nw) + wave_n)
    peaks_buf = f.make_rsrc(
        p_peaks + i64(row0) * i64(n_peaks) * i64(4), tile_m_live * n_peaks * i32(4)
    )
    lds_c = f.uniform_i32(smem + wave * i32(2048))
    n_base = f.uniform_i32(col0 + wave_n * i32(32))
    c_r16 = lane.shrui(i32(2))
    c_q = lane & i32(3)
    l32_mod4 = l32 & i32(3)
    h_x8 = h * i32(8)
    l32_x64 = l32 * i32(64)
    is_upper32 = lane >= i32(32)
    is_lo32 = h == i32(0)

    for mi in range_constexpr(wm):
        m_base = f.uniform_i32((wave_m * i32(wm) + i32(mi)) * i32(32))
        row_scale = f.buf_load_f32(xs_buf, (m_base + l32) * i32(4), 0, 0)
        gv, uv = Vec(ag[mi]), Vec(au[mi])
        row_peak = f32(0.0)

        for q in range_constexpr(4):
            base = q * 4
            h_vals = []
            for e in range_constexpr(4):
                g_f32 = f32(gv[base + e]) * row_scale
                u_f32 = f32(uv[base + e]) * row_scale
                gu_pk = f.pk_bf16(g_f32, u_f32)
                g_code = gu_pk & i32(0xFFFF)
                u_bf16_f32 = (gu_pk & i32(-65536)).bitcast(f32)
                if const_expr(drop_silu):
                    silu_f32 = (g_code << i32(16)).bitcast(f32)
                else:
                    lut_w = f.buf_load_i32(
                        lut_buf, (g_code & i32(-2)) * i32(2), 0, 0
                    )
                    silu_bits = ((g_code & i32(1)) == i32(0)).select(
                        lut_w << i32(16), lut_w & i32(-65536)
                    )
                    silu_f32 = silu_bits.bitcast(f32)
                h_vals.append(silu_f32 * u_bf16_f32)
            w0 = f.pk_bf16(h_vals[0], h_vals[1])
            w1 = f.pk_bf16(h_vals[2], h_vals[3])
            row_peak = f.maxnum_f32(
                row_peak, f.fabs_f32((w0 << i32(16)).bitcast(f32))
            )
            row_peak = f.maxnum_f32(
                row_peak, f.fabs_f32((w0 & i32(-65536)).bitcast(f32))
            )
            row_peak = f.maxnum_f32(
                row_peak, f.fabs_f32((w1 << i32(16)).bitcast(f32))
            )
            row_peak = f.maxnum_f32(
                row_peak, f.fabs_f32((w1 & i32(-65536)).bitcast(f32))
            )
            q_swz = i32(q) ^ l32_mod4
            f.lds_store_v2i32(
                Vec.from_elements([w0, w1], i32),
                lds_c,
                l32_x64 + q_swz * i32(16) + h_x8,
            )

        peer_peak = f.permlane32_swap_i32(
            row_peak.bitcast(i32), is_upper32
        ).bitcast(f32)
        tile_peak = f.maxnum_f32(row_peak, peer_peak)
        r_pk = m_base + l32
        pk_voff = (r_pk * n_peaks + peak_col) * i32(4)
        f.buf_store_f32(
            tile_peak,
            peaks_buf,
            (is_lo32 & (r_pk < tile_m_live)).select(pk_voff, oob),
            0,
        )

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        for half in range_constexpr(2):
            r_loc = c_r16 + i32(half * 16)
            q_swz = c_q ^ (r_loc & i32(3))
            v4 = f.lds_load_v4i32(lds_c, r_loc * i32(64) + q_swz * i32(16))
            r_tile = m_base + r_loc
            voff = (r_tile * n_half + n_base + c_q * i32(8)) * i32(2)
            f.buf_store_v4i32(
                v4, h_buf, (r_tile < tile_m_live).select(voff, oob), 0
            )
        fx.rocdl.s_waitcnt(lgkmcnt=0)


# ---------------------------------------------------------------------------
# Design 2A (`pp8`): 8-Wave Disjoint-Half Async-G2S Ping-Pong Standalone GEMM
#   * Supports `bm == 128` (BK=128 half-stage: 128x128, 128x256)
#     AND `bm == 256` (BK=64 half-stage: 256x128, wm=4, wn=1)!
#   * Both fit in 34,816 B LDS, 0 spills, 0 vmcnt(0), 100% peer-MFMA-overlapped
#     Phase-A dequant + 0x4B400000 packed bias + 2D XCD swizzle!
# ---------------------------------------------------------------------------


@functools.cache
def build_v2_d2_gemm_pp8(
    c,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    assert c.pipe == "pp8" and c.mw == 2 and c.nw == 4 and c.k % GROUP == 0
    assert (c.bm == 128 and c.bn in (128, 256)) or (c.bm == 256 and c.bn == 128)
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0
    groups_local = groups_total // c.sk
    assert groups_local >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    wm, wn = c.wm, c.wn  # (2,1), (2,2), or (4,1)
    is_bm256 = c.bm == 256
    b_n32_cnt = c.bn // 32
    n_acc = wm * wn

    use_bias = n_acc >= 4
    # Disjoint 16 KiB per wavegroup (2 stages x 8,192 B) + 8*256 B ws scratch = 34,816 B
    half_stage = 8192
    wg_stride = 2 * half_stage  # 16,384 B
    ws_off = 2 * wg_stride  # 32,768 B
    smem_bytes = ws_off + 8 * 256  # 34,816 B

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v2_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))  # 0..7
        wave_m = f.uniform_i32(wave.shrui(i32(2)))  # 0 or 1
        wave_n = f.uniform_i32(wave & i32(3))  # 0..3

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)

        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)

        if const_expr(c.swizzle):
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, 4)
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
        g_base = (
            f.uniform_i32(split_id * i32(groups_local))
            if const_expr(c.sk > 1)
            else i32(0)
        )

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        b_n32_base = f.uniform_i32(n_block * i32(b_n32_cnt))
        b_buf = f.make_rsrc(
            p_qw + i64(b_n32_base) * i64(16 * c.k), i32(b_n32_cnt * 16 * c.k)
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            i32(b_n32_cnt * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_my_half = f.uniform_i32(smem + wave_m * i32(wg_stride))
        lds_ws_wave = f.uniform_i32(smem + i32(ws_off) + wave * i32(256))
        oob = i32(_OOB_SENTINEL)

        b_base_soffs = [
            f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(16 * c.k))
            for ni in range_constexpr(wn)
        ]
        ws_base_soffs = [
            f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(groups_total * 128))
            for ni in range_constexpr(wn)
        ]

        sx_voffs = []
        sx_counts = []
        for mi in range_constexpr(wm):
            m32_g = f.uniform_i32(wave_m * i32(wm) + i32(mi))
            sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            valid = (sub_rem > i32(0)) & (l32 < cnt)
            sx_voffs.append(
                valid.select((m32_g * i32(32 * groups_total) + l32) * i32(4), oob)
            )
            sx_counts.append(cnt)

        def load_b(k64_abs):
            k_off = f.uniform_i32(k64_abs * i32(1024))
            return [
                f.buf_load_v4i32(
                    b_buf,
                    lane_x16,
                    f.uniform_i32(b_base_soffs[ni] + k_off),
                    c.weight_cache,
                )
                for ni in range_constexpr(wn)
            ]

        def load_meta(g_abs):
            sx_l = [
                f.buf_load_f32(
                    sx_buf,
                    sx_voffs[mi],
                    f.uniform_i32(g_abs * sx_counts[mi] * i32(4)),
                    0,
                )
                for mi in range_constexpr(wm)
            ]
            g_w = f.uniform_i32(g_abs * i32(128))
            ws_l = [
                f.buf_load_i32(
                    ws_buf, l32_x4, f.uniform_i32(ws_base_soffs[ni] + g_w), 0
                )
                for ni in range_constexpr(wn)
            ]
            return sx_l, ws_l

        init_dots_v16 = fx.as_ir_value(
            Vec.filled(16, 0x4B400000 if use_bias else 0, i32)
        )
        zero_v16f = fx.as_ir_value(Vec.filled(16, 0.0, f32))

        def mfma_k64_reg(a_pair, vb, dots, is_first: bool):
            out_dots = list(dots)
            for step in range_constexpr(2):
                first_k = is_first and (step == 0)
                a_ops = a_pair[step]
                b_ops = [
                    f.unpack_u4_pair(Vec(vb[ni])[2 * step], Vec(vb[ni])[2 * step + 1])
                    for ni in range_constexpr(wn)
                ]
                for ni in range_constexpr(wn):
                    for mi in range_constexpr(wm):
                        idx = mi * wn + ni
                        c_in = init_dots_v16 if const_expr(first_k) else out_dots[idx]
                        out_dots[idx] = f.mfma32_i8(b_ops[ni], a_ops[mi], c_in)
            return out_dots

        if const_expr(not is_bm256):
            # --- bm == 128 (`128x128` & `128x256`): BK=128 half-stage (4 bar/group) ---
            lds_dma_base = f.uniform_i32(lds_my_half + wave_n * i32(2048))
            a_voffs = []
            for mloc in range_constexpr(2):
                m32_g = f.uniform_i32(wave_m * i32(2) + i32(mloc))
                sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
                cnt = sx_counts[mloc]
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = m32_g * i32(32 * c.k) + ((wave_n * i32(2) + h) * cnt + own) * i32(16)
                a_voffs.append((sub_rem > i32(0)).select(voff, oob))

            def dma_a_half(stage: int, panel):
                for mloc in range_constexpr(2):
                    lds_off = f.uniform_i32(
                        lds_dma_base + i32(stage * half_stage + mloc * 1024)
                    )
                    soff = f.uniform_i32(panel * sx_counts[mloc] * i32(128))
                    f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[mloc], soff, 0)
                rocdl.asyncmark()

            def read_a_panel(stage: int):
                a_p = f.uniform_i32(lds_my_half + i32(stage * half_stage)) + lane_x16
                return [
                    [
                        f.lds_load_v4i32(a_p, i32((k32 * 2 + mi) * 1024))
                        for mi in range_constexpr(2)
                    ]
                    for k32 in range_constexpr(4)
                ]

            def pp_group_128(
                g_abs,
                is_first_grp: bool,
                has_next: bool,
                acc,
                dots_p,
                sx_p,
                ws_p,
                vb0,
                sx_c,
                ws_c,
            ):
                p_cur = f.uniform_i32(g_abs << i32(1))
                k64_cur = f.uniform_i32(g_abs << i32(2))

                # Panel 0 Phase A (prio=0): issue vb1 FIRST (0 vmcnt(0)!), then
                # peer-MFMA-overlapped dequant_stream, sched_barrier, then read_a!
                vb1 = load_b(f.uniform_i32(k64_cur + i32(1)))
                if const_expr(not is_first_grp):
                    acc = _dequant_stream(
                        f,
                        fx,
                        Vec,
                        dots_p,
                        sx_p,
                        ws_p,
                        acc,
                        lds_ws_wave,
                        lane_x4,
                        h,
                        2,
                        wn,
                        use_bias=use_bias,
                        wrong_offset=wrong_offset,
                    )
                    fx.rocdl.sched_barrier(0)
                a_p0 = read_a_panel(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # Panel 0 Phase B (prio=1: MFMA burst!)
                if const_expr(has_next):
                    dma_a_half(0, f.uniform_i32(p_cur + i32(2)))
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dots = mfma_k64_reg(a_p0[0:2], vb0, [init_dots_v16] * n_acc, True)
                fx.rocdl.s_setprio(0)
                vb2 = load_b(f.uniform_i32(k64_cur + i32(2)))
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dots = mfma_k64_reg(a_p0[2:4], vb1, dots, False)
                fx.rocdl.s_setprio(0)
                rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # Panel 1 Phase A (prio=0)
                vb3 = load_b(f.uniform_i32(k64_cur + i32(3)))
                a_p1 = read_a_panel(1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()

                # Panel 1 Phase B (prio=1: MFMA burst!)
                if const_expr(has_next):
                    dma_a_half(1, f.uniform_i32(p_cur + i32(3)))
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dots = mfma_k64_reg(a_p1[0:2], vb2, dots, False)
                fx.rocdl.s_setprio(0)
                if const_expr(has_next):
                    vb_n = load_b(f.uniform_i32(k64_cur + i32(4)))
                    sx_n, ws_n = load_meta(f.uniform_i32(g_abs + i32(1)))
                else:
                    vb_n, sx_n, ws_n = vb0, sx_c, ws_c
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_setprio(1)
                dots = mfma_k64_reg(a_p1[2:4], vb3, dots, False)
                fx.rocdl.s_setprio(0)
                if const_expr(has_next):
                    rocdl.wait_asyncmark(1)
                if const_expr(not inject_race):
                    fx.rocdl.s_barrier()
                return acc, dots, sx_c, ws_c, vb_n, sx_n, ws_n

            p0 = f.uniform_i32(g_base << i32(1))
            k64_0 = f.uniform_i32(g_base << i32(2))
            dma_a_half(0, p0)
            vb0 = load_b(k64_0)
            sx0, ws0 = load_meta(g_base)
            dma_a_half(1, f.uniform_i32(p0 + i32(1)))
            rocdl.wait_asyncmark(1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
                if wave_m == i32(1):
                    fx.rocdl.s_barrier()

            acc, dp, sxp, wsp, vbn, sxn, wsn = pp_group_128(
                g_base,
                True,
                True,
                [zero_v16f] * n_acc,
                [init_dots_v16] * n_acc,
                sx0,
                ws0,
                vb0,
                sx0,
                ws0,
            )

            def _pk(a_l, d_l, sxp_l, wsp_l, vb_l, sxc_l, wsc_l):
                return [
                    fx.as_ir_value(v)
                    for v in (*a_l, *d_l, *sxp_l, *wsp_l, *vb_l, *sxc_l, *wsc_l)
                ]

            def _upk(vals):
                o = 0
                a_l = vals[o : o + n_acc]
                o += n_acc
                d_l = vals[o : o + n_acc]
                o += n_acc
                sxp_l = [f32(v) for v in vals[o : o + 2]]
                o += 2
                wsp_l = [i32(v) for v in vals[o : o + wn]]
                o += wn
                vb_l = vals[o : o + wn]
                o += wn
                sxc_l = [f32(v) for v in vals[o : o + 2]]
                o += 2
                wsc_l = [i32(v) for v in vals[o : o + wn]]
                return a_l, d_l, sxp_l, wsp_l, vb_l, sxc_l, wsc_l

            if const_expr(groups_local > 2):
                idx_ty = f.IndexType.get()
                loop = scf.ForOp(
                    arith.ConstantOp(idx_ty, 1).result,
                    arith.ConstantOp(idx_ty, groups_local - 1).result,
                    arith.ConstantOp(idx_ty, 1).result,
                    _pk(acc, dp, sxp, wsp, vbn, sxn, wsn),
                )
                with f.InsertionPoint(loop.body):
                    iv = f.uniform_i32(
                        arith.IndexCastOp(T.i32, loop.induction_variable).result
                    )
                    st = pp_group_128(
                        f.uniform_i32(g_base + iv),
                        False,
                        True,
                        *_upk(list(loop.inner_iter_args)),
                    )
                    scf.YieldOp(_pk(*st))
                acc, dp, sxp, wsp, vbn, sxn, wsn = _upk(list(loop.results))

            acc = _dequant_pinned(
                f,
                fx,
                Vec,
                m_rows > i32(0),
                dp,
                sxp,
                wsp,
                acc,
                lds_ws_wave,
                lane_x4,
                h,
                2,
                wn,
                use_bias=use_bias,
                wrong_offset=wrong_offset,
            )
            acc, dp, sxp, wsp, _, _, _ = pp_group_128(
                f.uniform_i32(g_base + i32(groups_local - 1)),
                True,
                False,
                acc,
                dp,
                sxp,
                wsp,
                vbn,
                sxn,
                wsn,
            )
            if const_expr(not inject_race):
                if wave_m == i32(0):
                    fx.rocdl.s_barrier()
            acc = _dequant_stream(
                f,
                fx,
                Vec,
                dp,
                sxp,
                wsp,
                acc,
                lds_ws_wave,
                lane_x4,
                h,
                2,
                wn,
                use_bias=use_bias,
                wrong_offset=wrong_offset,
            )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
        else:
            # --- bm == 256 (`256x128_2x4w_pp8`): BK=64 half-stage (34.8 KiB LDS!) ---
            # wm=4, wn=1 -> HALF unpack_u4 & ws FP16 VALU (704c VALU << 1024c MFMA)!
            k32_loc = f.uniform_i32(wave_n.shrui(i32(1)))
            m_pair = f.uniform_i32(wave_n & i32(1))
            lds_dma_base = f.uniform_i32(
                lds_my_half + (k32_loc * i32(4) + m_pair * i32(2)) * i32(1024)
            )
            dma_voffs, dma_counts = [], []
            for j in range_constexpr(2):
                m32_g = f.uniform_i32(wave_m * i32(4) + m_pair * i32(2) + i32(j))
                sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
                cnt = f.uniform_i32(
                    (sub_rem < i32(32)).select(
                        (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                    )
                )
                own = (l32 < cnt).select(l32, cnt - i32(1))
                voff = m32_g * i32(32 * c.k) + (h * cnt + own) * i32(16)
                dma_voffs.append((sub_rem > i32(0)).select(voff, oob))
                dma_counts.append(cnt)

            def dma_a_k64(stage: int, k64_abs):
                k32_abs = f.uniform_i32((k64_abs << i32(1)) + k32_loc)
                for j in range_constexpr(2):
                    lds_off = f.uniform_i32(
                        lds_dma_base + i32(stage * half_stage + j * 1024)
                    )
                    soff = f.uniform_i32(k32_abs * dma_counts[j] * i32(32))
                    f.dma_g2s_async_b128(a_buf, lds_off, dma_voffs[j], soff, 0)
                rocdl.asyncmark()

            def read_a_k64(stage: int):
                a_p = f.uniform_i32(lds_my_half + i32(stage * half_stage)) + lane_x16
                return [
                    [
                        f.lds_load_v4i32(a_p, i32((step * 4 + mi) * 1024))
                        for mi in range_constexpr(4)
                    ]
                    for step in range_constexpr(2)
                ]

            def pp_group_256(
                g_abs,
                is_first_grp: bool,
                has_next: bool,
                acc,
                dots_p,
                sx_p,
                ws_p,
                vb0,
                sx_c,
                ws_c,
            ):
                k64_0 = f.uniform_i32(g_abs << i32(2))
                dots = [init_dots_v16] * 4
                vb_cur = vb0
                sx_n, ws_n = sx_c, ws_c
                for sub in range_constexpr(4):
                    st = sub & 1
                    is_last_sub = sub == 3
                    has_dma = has_next or (sub < 2)
                    has_vb_nxt = has_next or (not is_last_sub)

                    # Phase A (prio=0): load vb_nxt first (0 vmcnt(0)!), overlap dequant at sub==0!
                    if const_expr(has_vb_nxt):
                        vb_nxt = load_b(f.uniform_i32(k64_0 + i32(sub + 1)))
                    else:
                        vb_nxt = vb_cur
                    if const_expr((sub == 0) and (not is_first_grp)):
                        acc = _dequant_stream(
                            f,
                            fx,
                            Vec,
                            dots_p,
                            sx_p,
                            ws_p,
                            acc,
                            lds_ws_wave,
                            lane_x4,
                            h,
                            4,
                            1,
                            use_bias=True,
                            wrong_offset=wrong_offset,
                        )
                        fx.rocdl.sched_barrier(0)
                    a_k = read_a_k64(st)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()

                    # Phase B (prio=1: MFMA burst!)
                    if const_expr(has_dma):
                        dma_a_k64(st, f.uniform_i32(k64_0 + i32(sub + 2)))
                    if const_expr(is_last_sub and has_next):
                        sx_n, ws_n = load_meta(f.uniform_i32(g_abs + i32(1)))
                    fx.rocdl.sched_barrier(0)
                    fx.rocdl.s_setprio(1)
                    dots = mfma_k64_reg(a_k, vb_cur, dots, sub == 0)
                    fx.rocdl.s_setprio(0)
                    if const_expr(has_dma):
                        rocdl.wait_asyncmark(1)
                    elif const_expr(sub == 2):
                        rocdl.wait_asyncmark(0)
                    if const_expr(not inject_race):
                        fx.rocdl.s_barrier()
                    vb_cur = vb_nxt
                return acc, dots, sx_c, ws_c, vb_cur, sx_n, ws_n

            k64_p0 = f.uniform_i32(g_base << i32(2))
            dma_a_k64(0, k64_p0)
            vb0 = load_b(k64_p0)
            sx0, ws0 = load_meta(g_base)
            dma_a_k64(1, f.uniform_i32(k64_p0 + i32(1)))
            rocdl.wait_asyncmark(1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
                if wave_m == i32(1):
                    fx.rocdl.s_barrier()

            acc, dp, sxp, wsp, vbn, sxn, wsn = pp_group_256(
                g_base,
                True,
                True,
                [zero_v16f] * 4,
                [init_dots_v16] * 4,
                sx0,
                ws0,
                vb0,
                sx0,
                ws0,
            )

            def _pk256(a_l, d_l, sxp_l, wsp_l, vb_l, sxc_l, wsc_l):
                return [
                    fx.as_ir_value(v)
                    for v in (*a_l, *d_l, *sxp_l, *wsp_l, *vb_l, *sxc_l, *wsc_l)
                ]

            def _upk256(vals):
                return (
                    vals[0:4],
                    vals[4:8],
                    [f32(v) for v in vals[8:12]],
                    [i32(vals[12])],
                    [vals[13]],
                    [f32(v) for v in vals[14:18]],
                    [i32(vals[18])],
                )

            if const_expr(groups_local > 2):
                idx_ty = f.IndexType.get()
                loop = scf.ForOp(
                    arith.ConstantOp(idx_ty, 1).result,
                    arith.ConstantOp(idx_ty, groups_local - 1).result,
                    arith.ConstantOp(idx_ty, 1).result,
                    _pk256(acc, dp, sxp, wsp, vbn, sxn, wsn),
                )
                with f.InsertionPoint(loop.body):
                    iv = f.uniform_i32(
                        arith.IndexCastOp(T.i32, loop.induction_variable).result
                    )
                    st = pp_group_256(
                        f.uniform_i32(g_base + iv),
                        False,
                        True,
                        *_upk256(list(loop.inner_iter_args)),
                    )
                    scf.YieldOp(_pk256(*st))
                acc, dp, sxp, wsp, vbn, sxn, wsn = _upk256(list(loop.results))

            acc = _dequant_pinned(
                f,
                fx,
                Vec,
                m_rows > i32(0),
                dp,
                sxp,
                wsp,
                acc,
                lds_ws_wave,
                lane_x4,
                h,
                4,
                1,
                use_bias=True,
                wrong_offset=wrong_offset,
            )
            acc, dp, sxp, wsp, _, _, _ = pp_group_256(
                f.uniform_i32(g_base + i32(groups_local - 1)),
                True,
                False,
                acc,
                dp,
                sxp,
                wsp,
                vbn,
                sxn,
                wsn,
            )
            if const_expr(not inject_race):
                if wave_m == i32(0):
                    fx.rocdl.s_barrier()
            acc = _dequant_stream(
                f,
                fx,
                Vec,
                dp,
                sxp,
                wsp,
                acc,
                lds_ws_wave,
                lane_x4,
                h,
                4,
                1,
                use_bias=True,
                wrong_offset=wrong_offset,
            )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

        _epilogue_cshuffle_gemm(
            f,
            fx,
            Vec,
            acc,
            sk=c.sk,
            wm=wm,
            wn=wn,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=lane,
            l32=l32,
            h=h,
            smem=smem,
            row0=row0,
            col0=col0,
            m_rows=m_rows,
            n_cols=n_cols,
            tile_m_live=tile_m_live,
            split_id=split_id,
            p_xs=p_xs,
            p_y=p_y,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_y=p_y,
        ).launch(grid=(grid_x, c.sk, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Design 2A (`pp8`): 8-Wave Disjoint-Half Async-G2S Ping-Pong Fused SwiGLU
# ---------------------------------------------------------------------------


@functools.cache
def build_v2_d2_fused_swiglu_pp8(
    c,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    assert (
        c.pipe == "pp8"
        and c.bm == 128
        and c.bn_half == 128
        and c.mw == 2
        and c.nw == 4
        and c.k % GROUP == 0
    )
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 512
    half_stage = 8192
    wg_stride = 2 * half_stage
    ws_off = 2 * wg_stride
    smem_bytes = ws_off + 8 * 256  # 34,816 B (2.8x smaller than V1's 98 KiB!)

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v2_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_half",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_m = f.uniform_i32(wave.shrui(i32(2)))
        wave_n = f.uniform_i32(wave & i32(3))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)

        wg = f.uniform_i32(fx.block_idx.x)
        if const_expr(c.swizzle):
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, 4)
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        row0 = f.uniform_i32(m_block * i32(128))
        col0 = f.uniform_i32(n_block * i32(128))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(128)).select(rem_m, i32(128)))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        wave_n32_g = f.uniform_i32(n_block * i32(4) + wave_n)
        wave_n32_u = f.uniform_i32(wave_n32_g + half_n32_total)

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        bg_buf = f.make_rsrc(p_qw + i64(wave_n32_g) * i64(16 * c.k), i32(16 * c.k))
        bu_buf = f.make_rsrc(p_qw + i64(wave_n32_u) * i64(16 * c.k), i32(16 * c.k))
        wsg_buf = f.make_rsrc(
            p_ws + i64(wave_n32_g) * i64(groups_total * 128), i32(groups_total * 128)
        )
        wsu_buf = f.make_rsrc(
            p_ws + i64(wave_n32_u) * i64(groups_total * 128), i32(groups_total * 128)
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_my_half = f.uniform_i32(smem + wave_m * i32(wg_stride))
        lds_dma_base = f.uniform_i32(lds_my_half + wave_n * i32(2048))
        lds_ws_wave = f.uniform_i32(smem + i32(ws_off) + wave * i32(256))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_counts, sx_voffs = [], [], []
        for mloc in range_constexpr(2):
            m32_g = f.uniform_i32(wave_m * i32(2) + i32(mloc))
            sub_rem = f.uniform_i32(rem_m - m32_g * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = m32_g * i32(32 * c.k) + ((wave_n * i32(2) + h) * cnt + own) * i32(16)
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_counts.append(cnt)
            sx_voffs.append(
                ((sub_rem > i32(0)) & (l32 < cnt)).select(
                    (m32_g * i32(32 * groups_total) + l32) * i32(4), oob
                )
            )

        def dma_a_half(stage: int, panel):
            for mloc in range_constexpr(2):
                lds_off = f.uniform_i32(
                    lds_dma_base + i32(stage * half_stage + mloc * 1024)
                )
                soff = f.uniform_i32(panel * a_counts[mloc] * i32(128))
                f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[mloc], soff, 0)
            rocdl.asyncmark()

        def read_a_panel(stage: int):
            a_p = f.uniform_i32(lds_my_half + i32(stage * half_stage)) + lane_x16
            return [
                [
                    f.lds_load_v4i32(a_p, i32((k32 * 2 + mi) * 1024))
                    for mi in range_constexpr(2)
                ]
                for k32 in range_constexpr(4)
            ]

        def load_b_pair(k64_abs):
            k_off = f.uniform_i32(k64_abs * i32(1024))
            return (
                f.buf_load_v4i32(bg_buf, lane_x16, k_off, c.weight_cache),
                f.buf_load_v4i32(bu_buf, lane_x16, k_off, c.weight_cache),
            )

        def load_meta(g_abs):
            sx_l = [
                f.buf_load_f32(
                    sx_buf,
                    sx_voffs[mi],
                    f.uniform_i32(g_abs * a_counts[mi] * i32(4)),
                    0,
                )
                for mi in range_constexpr(2)
            ]
            g_off = f.uniform_i32(g_abs * i32(128))
            return (
                sx_l,
                f.buf_load_i32(wsg_buf, l32_x4, g_off, 0),
                f.buf_load_i32(wsu_buf, l32_x4, g_off, 0),
            )

        bias_v16 = fx.as_ir_value(Vec.filled(16, 0x4B400000, i32))
        zero_v16f = fx.as_ir_value(Vec.filled(16, 0.0, f32))

        def mfma_k64_pair(a_pair, vbg, vbu, dg, du, is_first: bool):
            out_dg, out_du = list(dg), list(du)
            vg, vu = Vec(vbg), Vec(vbu)
            for step in range_constexpr(2):
                first_k = is_first and (step == 0)
                a_ops = a_pair[step]
                bg_op = f.unpack_u4_pair(vg[2 * step], vg[2 * step + 1])
                bu_op = f.unpack_u4_pair(vu[2 * step], vu[2 * step + 1])
                for mi in range_constexpr(2):
                    c_in = bias_v16 if const_expr(first_k) else out_dg[mi]
                    out_dg[mi] = f.mfma32_i8(bg_op, a_ops[mi], c_in)
                for mi in range_constexpr(2):
                    c_in = bias_v16 if const_expr(first_k) else out_du[mi]
                    out_du[mi] = f.mfma32_i8(bu_op, a_ops[mi], c_in)
            return out_dg, out_du

        def pp_group_step(
            g_abs,
            is_first_grp: bool,
            has_next: bool,
            ag,
            au,
            dg_p,
            du_p,
            sx_p,
            wsg_p,
            wsu_p,
            vbg0,
            vbu0,
            sx_c,
            wsg_c,
            wsu_c,
        ):
            p_cur = f.uniform_i32(g_abs << i32(1))
            k64_cur = f.uniform_i32(g_abs << i32(2))

            # Panel 0 Phase A (prio=0): issue vbg1/vbu1 FIRST (0 vmcnt(0)!), then
            # 100% peer-MFMA-overlapped dequant, sched_barrier, then read_a!
            vbg1, vbu1 = load_b_pair(f.uniform_i32(k64_cur + i32(1)))
            if const_expr(not is_first_grp):
                ag = _dequant_stream(
                    f, fx, Vec, dg_p, sx_p, [wsg_p], ag, lds_ws_wave, lane_x4, h, 2, 1, use_bias=True
                )
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                au = _dequant_stream(
                    f, fx, Vec, du_p, sx_p, [wsu_p], au, lds_ws_wave, lane_x4, h, 2, 1, use_bias=True
                )
                fx.rocdl.sched_barrier(0)
            a_p0 = read_a_panel(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # Panel 0 Phase B (prio=1: MFMA burst!)
            if const_expr(has_next):
                dma_a_half(0, f.uniform_i32(p_cur + i32(2)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(
                a_p0[0:2], vbg0, vbu0, [bias_v16] * 2, [bias_v16] * 2, True
            )
            fx.rocdl.s_setprio(0)
            vbg2, vbu2 = load_b_pair(f.uniform_i32(k64_cur + i32(2)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(a_p0[2:4], vbg1, vbu1, dg, du, False)
            fx.rocdl.s_setprio(0)
            rocdl.wait_asyncmark(1 if const_expr(has_next) else 0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # Panel 1 Phase A (prio=0)
            vbg3, vbu3 = load_b_pair(f.uniform_i32(k64_cur + i32(3)))
            a_p1 = read_a_panel(1)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            # Panel 1 Phase B (prio=1: MFMA burst!)
            if const_expr(has_next):
                dma_a_half(1, f.uniform_i32(p_cur + i32(3)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(a_p1[0:2], vbg2, vbu2, dg, du, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                vbg_n, vbu_n = load_b_pair(f.uniform_i32(k64_cur + i32(4)))
                sx_n, wsg_n, wsu_n = load_meta(f.uniform_i32(g_abs + i32(1)))
            else:
                vbg_n, vbu_n, sx_n, wsg_n, wsu_n = vbg0, vbu0, sx_c, wsg_c, wsu_c
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(a_p1[2:4], vbg3, vbu3, dg, du, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                rocdl.wait_asyncmark(1)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            return ag, au, dg, du, sx_c, wsg_c, wsu_c, vbg_n, vbu_n, sx_n, wsg_n, wsu_n

        dma_a_half(0, i32(0))
        vbg0, vbu0 = load_b_pair(i32(0))
        sx0, wsg0, wsu0 = load_meta(i32(0))
        dma_a_half(1, i32(1))
        rocdl.wait_asyncmark(1)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()
            if wave_m == i32(1):
                fx.rocdl.s_barrier()

        ag, au, dgp, dup, sxp, wsgp, wsup, vbgn, vbun, sxn, wsgn, wsun = pp_group_step(
            i32(0),
            True,
            True,
            [zero_v16f] * 2,
            [zero_v16f] * 2,
            [bias_v16] * 2,
            [bias_v16] * 2,
            sx0,
            wsg0,
            wsu0,
            vbg0,
            vbu0,
            sx0,
            wsg0,
            wsu0,
        )

        def _pk(*args):
            out = []
            for a in args:
                if isinstance(a, (list, tuple)):
                    out.extend(fx.as_ir_value(x) for x in a)
                else:
                    out.append(fx.as_ir_value(a))
            return out

        def _upk(v):
            return (
                v[0:2],
                v[2:4],
                v[4:6],
                v[6:8],
                [f32(v[8]), f32(v[9])],
                i32(v[10]),
                i32(v[11]),
                v[12],
                v[13],
                [f32(v[14]), f32(v[15])],
                i32(v[16]),
                i32(v[17]),
            )

        if const_expr(groups_total > 2):
            idx_ty = f.IndexType.get()
            loop = scf.ForOp(
                arith.ConstantOp(idx_ty, 1).result,
                arith.ConstantOp(idx_ty, groups_total - 1).result,
                arith.ConstantOp(idx_ty, 1).result,
                _pk(ag, au, dgp, dup, sxp, wsgp, wsup, vbgn, vbun, sxn, wsgn, wsun),
            )
            with f.InsertionPoint(loop.body):
                iv = f.uniform_i32(
                    arith.IndexCastOp(T.i32, loop.induction_variable).result
                )
                st = pp_group_step(iv, False, True, *_upk(list(loop.inner_iter_args)))
                scf.YieldOp(_pk(*st))
            ag, au, dgp, dup, sxp, wsgp, wsup, vbgn, vbun, sxn, wsgn, wsun = _upk(
                list(loop.results)
            )

        ag = _dequant_pinned(
            f, fx, Vec, m_rows > i32(0), dgp, sxp, [wsgp], ag, lds_ws_wave, lane_x4, h, 2, 1, use_bias=True
        )
        au = _dequant_pinned(
            f, fx, Vec, m_rows > i32(0), dup, sxp, [wsup], au, lds_ws_wave, lane_x4, h, 2, 1, use_bias=True
        )
        ag, au, dgp, dup, sxp, wsgp, wsup, _, _, _, _, _ = pp_group_step(
            i32(groups_total - 1),
            True,
            False,
            ag,
            au,
            dgp,
            dup,
            sxp,
            wsgp,
            wsup,
            vbgn,
            vbun,
            sxn,
            wsgn,
            wsun,
        )
        if const_expr(not inject_race):
            if wave_m == i32(0):
                fx.rocdl.s_barrier()
        ag = _dequant_stream(
            f, fx, Vec, dgp, sxp, [wsgp], ag, lds_ws_wave, lane_x4, h, 2, 1, use_bias=True
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        au = _dequant_stream(
            f, fx, Vec, dup, sxp, [wsup], au, lds_ws_wave, lane_x4, h, 2, 1, use_bias=True
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        _epilogue_cshuffle_swiglu(
            f,
            fx,
            Vec,
            ag,
            au,
            wm=2,
            nw=4,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=lane,
            l32=l32,
            h=h,
            smem=smem,
            row0=row0,
            col0=col0,
            n_block=n_block,
            n_half=n_half,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_lut=p_lut,
            p_h=p_h,
            p_peaks=p_peaks,
            drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_half=n_half,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_lut=p_lut,
            p_h=p_h,
            p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Design 2B (`s2`): 4-Wave 2-Stage Async-G2S Ring + 2D XCD Swizzle GEMM
# ---------------------------------------------------------------------------


@functools.cache
def build_v2_d2_gemm_s2(
    c,
    *,
    preload: bool = False,
    inject_race: bool = False,
    wrong_offset: bool = False,
):
    assert c.pipe == "s2" and c.mw * c.nw == 4 and c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total % c.sk == 0
    groups_local = groups_total // c.sk
    assert groups_local >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm, wn = c.wm, c.wn
    m32_cnt = c.bm // 32
    b_n32_cnt = c.bn // 32
    n_acc = wm * wn
    # Keep <=128 VGPR (4 WGs/CU) on 64x64/128x64/64x128 and <=164 VGPR (3 WGs/CU)
    # on 96x128; use packed 0x4B400000 bias on 128x128 & 64x256 (already 2 WGs/CU).
    use_bias = n_acc >= 4
    gm = 4 if c.bm >= 128 else 8

    a_stage_bytes = c.bm * _BLOCK_K
    ws_scratch_off = 2 * a_stage_bytes
    smem_bytes = ws_scratch_off + 4 * 256  # 17K / 25K / 33K

    mut = ("_race" if inject_race else "") + ("_badOff" if wrong_offset else "")
    name = f"glimmer_mi355x_int4_v2_gemm_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_cols",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)

        wg = f.uniform_i32(fx.block_idx.x)
        split_id = f.uniform_i32(fx.block_idx.y) if const_expr(c.sk > 1) else i32(0)

        if const_expr(c.swizzle):
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, gm)
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
        g_base = (
            f.uniform_i32(split_id * i32(groups_local))
            if const_expr(c.sk > 1)
            else i32(0)
        )

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        b_n32_base = f.uniform_i32(n_block * i32(b_n32_cnt))
        b_buf = f.make_rsrc(
            p_qw + i64(b_n32_base) * i64(16 * c.k), i32(b_n32_cnt * 16 * c.k)
        )
        ws_buf = f.make_rsrc(
            p_ws + i64(b_n32_base) * i64(groups_total * 128),
            i32(b_n32_cnt * groups_total * 128),
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_dma_base = f.uniform_i32(smem + wave * i32(m32_cnt * 1024))
        lds_ws_wave = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(256))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_counts = [], []
        for m32 in range_constexpr(m32_cnt):
            sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_counts.append(cnt)

        a_rd_base = f.uniform_i32(wave_m * i32(wm * 1024)) + lane_x16
        b_base_soffs = [
            f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(16 * c.k))
            for ni in range_constexpr(wn)
        ]
        ws_base_soffs = [
            f.uniform_i32((wave_n * i32(wn) + i32(ni)) * i32(groups_total * 128))
            for ni in range_constexpr(wn)
        ]

        sx_voffs, sx_counts = [], []
        for mi in range_constexpr(wm):
            m32 = f.uniform_i32(wave_m * i32(wm) + i32(mi))
            sub_rem = f.uniform_i32(rem_m - m32 * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            valid = (sub_rem > i32(0)) & (l32 < cnt)
            sx_voffs.append(
                valid.select((m32 * i32(32 * groups_total) + l32) * i32(4), oob)
            )
            sx_counts.append(cnt)

        def dma_a_stage(stage: int, panel):
            for m32 in range_constexpr(m32_cnt):
                lds_off = f.uniform_i32(
                    lds_dma_base + i32(stage * a_stage_bytes + m32 * 1024)
                )
                soff = f.uniform_i32(panel * a_counts[m32] * i32(128))
                f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[m32], soff, 0)
            rocdl.asyncmark()

        def load_b(k64_abs):
            k_off = f.uniform_i32(k64_abs * i32(1024))
            return [
                f.buf_load_v4i32(
                    b_buf,
                    lane_x16,
                    f.uniform_i32(b_base_soffs[ni] + k_off),
                    c.weight_cache,
                )
                for ni in range_constexpr(wn)
            ]

        def load_meta(g_abs):
            sx_l = [
                f.buf_load_f32(
                    sx_buf,
                    sx_voffs[mi],
                    f.uniform_i32(g_abs * sx_counts[mi] * i32(4)),
                    0,
                )
                for mi in range_constexpr(wm)
            ]
            g_w = f.uniform_i32(g_abs * i32(128))
            ws_l = [
                f.buf_load_i32(
                    ws_buf, l32_x4, f.uniform_i32(ws_base_soffs[ni] + g_w), 0
                )
                for ni in range_constexpr(wn)
            ]
            return sx_l, ws_l

        init_dot = fx.as_ir_value(Vec.filled(16, 0x4B400000 if use_bias else 0, i32))
        zero_v16f = fx.as_ir_value(Vec.filled(16, 0.0, f32))

        def mfma_k64(stage: int, k64_in_panel: int, vb, dots, is_first: bool):
            a_p = f.uniform_i32(smem + i32(stage * a_stage_bytes)) + a_rd_base
            out_dots = list(dots)
            for step in range_constexpr(2):
                k32 = k64_in_panel * 2 + step
                first_k = is_first and (step == 0)
                if const_expr(wn == 1):
                    v4 = Vec(vb[0])
                    b_op = f.unpack_u4_pair(v4[2 * step], v4[2 * step + 1])
                    a_cur = f.lds_load_v4i32(a_p, i32(k32 * m32_cnt * 1024))
                    for mi in range_constexpr(wm):
                        if const_expr(mi + 1 < wm):
                            a_nxt = f.lds_load_v4i32(
                                a_p, i32((k32 * m32_cnt + mi + 1) * 1024)
                            )
                        c_in = init_dot if const_expr(first_k) else out_dots[mi]
                        out_dots[mi] = f.mfma32_i8(b_op, a_cur, c_in)
                        if const_expr(mi + 1 < wm):
                            a_cur = a_nxt
                else:
                    v4_0 = Vec(vb[0])
                    b_ops = [f.unpack_u4_pair(v4_0[2 * step], v4_0[2 * step + 1])]
                    a_ops = [
                        f.lds_load_v4i32(a_p, i32((k32 * m32_cnt + mi) * 1024))
                        for mi in range_constexpr(wm)
                    ]
                    for ni in range_constexpr(1, wn):
                        v4_n = Vec(vb[ni])
                        b_ops.append(
                            f.unpack_u4_pair(v4_n[2 * step], v4_n[2 * step + 1])
                        )
                    for ni in range_constexpr(wn):
                        for mi in range_constexpr(wm):
                            idx = mi * wn + ni
                            c_in = init_dot if const_expr(first_k) else out_dots[idx]
                            out_dots[idx] = f.mfma32_i8(b_ops[ni], a_ops[mi], c_in)
            return out_dots

        def s2_group_step(g_abs, has_next: bool, acc, vb0, vb1):
            p_cur = f.uniform_i32(g_abs << i32(1))
            k64_cur = f.uniform_i32(g_abs << i32(2))

            dma_a_stage(1, f.uniform_i32(p_cur + i32(1)))
            sx_cur, ws_cur = load_meta(g_abs)
            vb2 = load_b(f.uniform_i32(k64_cur + i32(2)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots = mfma_k64(0, 0, vb0, [init_dot] * n_acc, True)
            fx.rocdl.s_setprio(0)
            vb3 = load_b(f.uniform_i32(k64_cur + i32(3)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots = mfma_k64(0, 1, vb1, dots, False)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_a_stage(0, f.uniform_i32(p_cur + i32(2)))
                vb_n0 = load_b(f.uniform_i32(k64_cur + i32(4)))
            else:
                vb_n0 = vb0
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots = mfma_k64(1, 0, vb2, dots, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                vb_n1 = load_b(f.uniform_i32(k64_cur + i32(5)))
            else:
                vb_n1 = vb1
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dots = mfma_k64(1, 1, vb3, dots, False)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)

            acc = _dequant_stream(
                f,
                fx,
                Vec,
                dots,
                sx_cur,
                ws_cur,
                acc,
                lds_ws_wave,
                lane_x4,
                h,
                wm,
                wn,
                use_bias=use_bias,
                wrong_offset=wrong_offset,
            )
            if const_expr(has_next):
                rocdl.wait_asyncmark(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            return acc, vb_n0, vb_n1

        p0 = f.uniform_i32(g_base << i32(1))
        k64_0 = f.uniform_i32(g_base << i32(2))
        dma_a_stage(0, p0)
        vb0 = load_b(k64_0)
        vb1 = load_b(f.uniform_i32(k64_0 + i32(1)))
        rocdl.wait_asyncmark(0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        def _pk(a_l, b0_l, b1_l):
            return [fx.as_ir_value(v) for v in (*a_l, *b0_l, *b1_l)]

        def _upk(vals):
            o = 0
            a_l = vals[o : o + n_acc]
            o += n_acc
            b0_l = vals[o : o + wn]
            o += wn
            b1_l = vals[o : o + wn]
            return a_l, b0_l, b1_l

        idx_ty = f.IndexType.get()
        loop = scf.ForOp(
            arith.ConstantOp(idx_ty, 0).result,
            arith.ConstantOp(idx_ty, groups_local - 1).result,
            arith.ConstantOp(idx_ty, 1).result,
            _pk([zero_v16f] * n_acc, vb0, vb1),
        )
        with f.InsertionPoint(loop.body):
            iv = f.uniform_i32(
                arith.IndexCastOp(T.i32, loop.induction_variable).result
            )
            ca, cb0, cb1 = s2_group_step(
                f.uniform_i32(g_base + iv), True, *_upk(list(loop.inner_iter_args))
            )
            scf.YieldOp(_pk(ca, cb0, cb1))
        acc, vb0, vb1 = _upk(list(loop.results))
        acc, _, _ = s2_group_step(
            f.uniform_i32(g_base + i32(groups_local - 1)), False, acc, vb0, vb1
        )

        _epilogue_cshuffle_gemm(
            f,
            fx,
            Vec,
            acc,
            sk=c.sk,
            wm=wm,
            wn=wn,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=lane,
            l32=l32,
            h=h,
            smem=smem,
            row0=row0,
            col0=col0,
            m_rows=m_rows,
            n_cols=n_cols,
            tile_m_live=tile_m_live,
            split_id=split_id,
            p_xs=p_xs,
            p_y=p_y,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_y=p_y,
        ).launch(grid=(grid_x, c.sk, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


# ---------------------------------------------------------------------------
# Design 2B (`s2`): 4-Wave 2-Stage Async-G2S Ring + 2D XCD Swizzle Fused SwiGLU
# ---------------------------------------------------------------------------


@functools.cache
def build_v2_d2_fused_swiglu_s2(
    c,
    *,
    preload: bool = False,
    inject_race: bool = False,
    drop_silu: bool = False,
):
    assert c.pipe == "s2" and c.mw * c.nw == 4 and c.bn_half // c.nw == 32
    assert c.k % GROUP == 0
    groups_total = c.k // GROUP
    assert groups_total >= 2

    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    arith, rocdl, scf = f.arith, f.rocdl, f.scf
    const_expr, range_constexpr = f.const_expr, f.range_constexpr

    threads = 256
    wm = c.wm
    m32_cnt = c.bm // 32
    b_n32_half = c.bn_half // 32
    gm = 4 if c.bm >= 128 else 8

    a_stage_bytes = c.bm * _BLOCK_K
    ws_scratch_off = 2 * a_stage_bytes
    smem_bytes = ws_scratch_off + 4 * 256

    mut = ("_race" if inject_race else "") + ("_dropsilu" if drop_silu else "")
    name = f"glimmer_mi355x_int4_v2_swiglu_{c.tag}{mut}"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, smem_bytes, 16]

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    @kernargs_first(
        "p_qx",
        "p_qw",
        "p_sx",
        "p_ws",
        "m_rows",
        "n_half",
        "m_blocks",
        "n_blocks",
        force=preload,
    )
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        i32, i64, f32 = fx.Int32, fx.Int64, fx.Float32
        tid = fx.thread_idx.x
        lane = tid & i32(63)
        wave = f.uniform_i32(tid.shrui(i32(6)))
        wave_m = f.uniform_i32(wave // i32(c.nw))
        wave_n = f.uniform_i32(wave % i32(c.nw))

        l32 = lane & i32(31)
        h = lane.shrui(i32(5))
        lane_x16 = lane * i32(16)
        lane_x4 = lane * i32(4)
        l32_x4 = l32 * i32(4)

        wg = f.uniform_i32(fx.block_idx.x)
        if const_expr(c.swizzle):
            m_block, n_block = _xcd_2d_swizzle(f, fx, wg, m_blocks, n_blocks, gm)
        else:
            m_block = f.uniform_i32(wg // n_blocks)
            n_block = f.uniform_i32(wg % n_blocks)

        row0 = f.uniform_i32(m_block * i32(c.bm))
        col0 = f.uniform_i32(n_block * i32(c.bn_half))
        rem_m = f.uniform_i32(m_rows - row0)
        tile_m_live = f.uniform_i32((rem_m < i32(c.bm)).select(rem_m, i32(c.bm)))
        half_n32_total = f.uniform_i32(n_half.shrui(i32(5)))
        wave_n32_g = f.uniform_i32(n_block * i32(b_n32_half) + wave_n)
        wave_n32_u = f.uniform_i32(wave_n32_g + half_n32_total)

        a_buf = f.make_rsrc(p_qx + i64(row0) * i64(c.k), tile_m_live * i32(c.k))
        sx_buf = f.make_rsrc(
            p_sx + i64(row0) * i64(groups_total * 4),
            tile_m_live * i32(groups_total * 4),
        )
        bg_buf = f.make_rsrc(p_qw + i64(wave_n32_g) * i64(16 * c.k), i32(16 * c.k))
        bu_buf = f.make_rsrc(p_qw + i64(wave_n32_u) * i64(16 * c.k), i32(16 * c.k))
        wsg_buf = f.make_rsrc(
            p_ws + i64(wave_n32_g) * i64(groups_total * 128), i32(groups_total * 128)
        )
        wsu_buf = f.make_rsrc(
            p_ws + i64(wave_n32_u) * i64(groups_total * 128), i32(groups_total * 128)
        )

        smem_raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = f.uniform_i32(i32(fx.ptrtoint(smem_raw)))
        lds_dma_base = f.uniform_i32(smem + wave * i32(m32_cnt * 1024))
        lds_ws_wave = f.uniform_i32(smem + i32(ws_scratch_off) + wave * i32(256))
        oob = i32(_OOB_SENTINEL)

        a_voffs, a_counts = [], []
        for m32 in range_constexpr(m32_cnt):
            sub_rem = f.uniform_i32(rem_m - i32(m32 * 32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            own = (l32 < cnt).select(l32, cnt - i32(1))
            voff = i32(m32 * 32 * c.k) + ((wave * i32(2) + h) * cnt + own) * i32(16)
            a_voffs.append((sub_rem > i32(0)).select(voff, oob))
            a_counts.append(cnt)

        a_rd_base = f.uniform_i32(wave_m * i32(wm * 1024)) + lane_x16
        sx_voffs, sx_counts = [], []
        for mi in range_constexpr(wm):
            m32 = f.uniform_i32(wave_m * i32(wm) + i32(mi))
            sub_rem = f.uniform_i32(rem_m - m32 * i32(32))
            cnt = f.uniform_i32(
                (sub_rem < i32(32)).select(
                    (sub_rem > i32(1)).select(sub_rem, i32(1)), i32(32)
                )
            )
            valid = (sub_rem > i32(0)) & (l32 < cnt)
            sx_voffs.append(
                valid.select((m32 * i32(32 * groups_total) + l32) * i32(4), oob)
            )
            sx_counts.append(cnt)

        def dma_a_stage(stage: int, panel):
            for m32 in range_constexpr(m32_cnt):
                lds_off = f.uniform_i32(
                    lds_dma_base + i32(stage * a_stage_bytes + m32 * 1024)
                )
                soff = f.uniform_i32(panel * a_counts[m32] * i32(128))
                f.dma_g2s_async_b128(a_buf, lds_off, a_voffs[m32], soff, 0)
            rocdl.asyncmark()

        def load_b_pair(k64_abs):
            k_off = f.uniform_i32(k64_abs * i32(1024))
            return (
                f.buf_load_v4i32(bg_buf, lane_x16, k_off, c.weight_cache),
                f.buf_load_v4i32(bu_buf, lane_x16, k_off, c.weight_cache),
            )

        def load_meta(g_abs):
            sx_l = [
                f.buf_load_f32(
                    sx_buf,
                    sx_voffs[mi],
                    f.uniform_i32(g_abs * sx_counts[mi] * i32(4)),
                    0,
                )
                for mi in range_constexpr(wm)
            ]
            g_off = f.uniform_i32(g_abs * i32(128))
            return (
                sx_l,
                f.buf_load_i32(wsg_buf, l32_x4, g_off, 0),
                f.buf_load_i32(wsu_buf, l32_x4, g_off, 0),
            )

        bias_v16 = fx.as_ir_value(Vec.filled(16, 0x4B400000, i32))
        zero_v16f = fx.as_ir_value(Vec.filled(16, 0.0, f32))

        def mfma_k64_pair(stage: int, k64_in_panel: int, vbg, vbu, dg, du, is_first: bool):
            a_p = f.uniform_i32(smem + i32(stage * a_stage_bytes)) + a_rd_base
            out_dg, out_du = list(dg), list(du)
            vg, vu = Vec(vbg), Vec(vbu)
            for step in range_constexpr(2):
                k32 = k64_in_panel * 2 + step
                first_k = is_first and (step == 0)
                bg_op = f.unpack_u4_pair(vg[2 * step], vg[2 * step + 1])
                a_ops = [
                    f.lds_load_v4i32(a_p, i32((k32 * m32_cnt + mi) * 1024))
                    for mi in range_constexpr(wm)
                ]
                bu_op = f.unpack_u4_pair(vu[2 * step], vu[2 * step + 1])
                for mi in range_constexpr(wm):
                    c_in = bias_v16 if const_expr(first_k) else out_dg[mi]
                    out_dg[mi] = f.mfma32_i8(bg_op, a_ops[mi], c_in)
                for mi in range_constexpr(wm):
                    c_in = bias_v16 if const_expr(first_k) else out_du[mi]
                    out_du[mi] = f.mfma32_i8(bu_op, a_ops[mi], c_in)
            return out_dg, out_du

        def s2_group_step(g_abs, has_next: bool, ag, au, vbg0, vbu0, vbg1, vbu1):
            p_cur = f.uniform_i32(g_abs << i32(1))
            k64_cur = f.uniform_i32(g_abs << i32(2))

            dma_a_stage(1, f.uniform_i32(p_cur + i32(1)))
            sx_cur, wsg_cur, wsu_cur = load_meta(g_abs)
            vbg2, vbu2 = load_b_pair(f.uniform_i32(k64_cur + i32(2)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(
                0, 0, vbg0, vbu0, [bias_v16] * wm, [bias_v16] * wm, True
            )
            fx.rocdl.s_setprio(0)
            vbg3, vbu3 = load_b_pair(f.uniform_i32(k64_cur + i32(3)))
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(0, 1, vbg1, vbu1, dg, du, False)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)
            rocdl.wait_asyncmark(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()

            if const_expr(has_next):
                dma_a_stage(0, f.uniform_i32(p_cur + i32(2)))
                vbg_n0, vbu_n0 = load_b_pair(f.uniform_i32(k64_cur + i32(4)))
            else:
                vbg_n0, vbu_n0 = vbg0, vbu0
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(1, 0, vbg2, vbu2, dg, du, False)
            fx.rocdl.s_setprio(0)
            if const_expr(has_next):
                vbg_n1, vbu_n1 = load_b_pair(f.uniform_i32(k64_cur + i32(5)))
            else:
                vbg_n1, vbu_n1 = vbg1, vbu1
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_setprio(1)
            dg, du = mfma_k64_pair(1, 1, vbg3, vbu3, dg, du, False)
            fx.rocdl.s_setprio(0)
            fx.rocdl.sched_barrier(0)

            ag = _dequant_stream(
                f, fx, Vec, dg, sx_cur, [wsg_cur], ag, lds_ws_wave, lane_x4, h, wm, 1, use_bias=True
            )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            au = _dequant_stream(
                f, fx, Vec, du, sx_cur, [wsu_cur], au, lds_ws_wave, lane_x4, h, wm, 1, use_bias=True
            )
            if const_expr(has_next):
                rocdl.wait_asyncmark(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            if const_expr(not inject_race):
                fx.rocdl.s_barrier()
            return ag, au, vbg_n0, vbu_n0, vbg_n1, vbu_n1

        dma_a_stage(0, i32(0))
        vbg0, vbu0 = load_b_pair(i32(0))
        vbg1, vbu1 = load_b_pair(i32(1))
        rocdl.wait_asyncmark(0)
        if const_expr(not inject_race):
            fx.rocdl.s_barrier()

        def _pk(ag_l, au_l, g0, u0, g1, u1):
            return [fx.as_ir_value(x) for x in (*ag_l, *au_l, g0, u0, g1, u1)]

        def _upk(v):
            return v[0:wm], v[wm : 2 * wm], v[2 * wm], v[2 * wm + 1], v[2 * wm + 2], v[2 * wm + 3]

        idx_ty = f.IndexType.get()
        loop = scf.ForOp(
            arith.ConstantOp(idx_ty, 0).result,
            arith.ConstantOp(idx_ty, groups_total - 1).result,
            arith.ConstantOp(idx_ty, 1).result,
            _pk([zero_v16f] * wm, [zero_v16f] * wm, vbg0, vbu0, vbg1, vbu1),
        )
        with f.InsertionPoint(loop.body):
            iv = f.uniform_i32(
                arith.IndexCastOp(T.i32, loop.induction_variable).result
            )
            st = s2_group_step(iv, True, *_upk(list(loop.inner_iter_args)))
            scf.YieldOp(_pk(*st))
        ag, au, vbg0, vbu0, vbg1, vbu1 = _upk(list(loop.results))
        ag, au, _, _, _, _ = s2_group_step(
            i32(groups_total - 1), False, ag, au, vbg0, vbu0, vbg1, vbu1
        )

        _epilogue_cshuffle_swiglu(
            f,
            fx,
            Vec,
            ag,
            au,
            wm=wm,
            nw=c.nw,
            wave=wave,
            wave_m=wave_m,
            wave_n=wave_n,
            lane=lane,
            l32=l32,
            h=h,
            smem=smem,
            row0=row0,
            col0=col0,
            n_block=n_block,
            n_half=n_half,
            tile_m_live=tile_m_live,
            p_xs=p_xs,
            p_lut=p_lut,
            p_h=p_h,
            p_peaks=p_peaks,
            drop_silu=drop_silu,
        )

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_half: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_qw=p_qw,
            p_sx=p_sx,
            p_ws=p_ws,
            m_rows=m_rows,
            n_half=n_half,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
            p_xs=p_xs,
            p_lut=p_lut,
            p_h=p_h,
            p_peaks=p_peaks,
        ).launch(grid=(grid_x, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)
