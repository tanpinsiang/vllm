# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL RDNA packed MXFP8 linear and BF16 output head decode GEMV."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.platforms.rocm import on_gfx1151, on_gfx1201
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_SIGN_BYTES = 0x80808080 - (1 << 32)
_HI16_MASK = 0xFFFF0000 - (1 << 32)
_NT_LOAD_AUX = 1 if on_gfx1201() else 6  # gfx12 TH_LOAD_NT, gfx11 slc | dlc


def _load_elem(ptr, off, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), view, frag)
    return frag.load()[0]


def _raw_load_v4i32(ptr, voff_bytes, imm_bytes=0, aux=0):
    return _raw_load_i32(ptr, voff_bytes, imm_bytes, aux, 4)


def _raw_load_i32(ptr, voff_bytes, imm_bytes, aux, width):
    rsrc = fx.rocdl.get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    vec = ir.VectorType.get([width], i32)
    vo = (fx.Int32(voff_bytes) + fx.Int32(imm_bytes)).ir_value()
    res = llvm.call_intrinsic(
        vec,
        f"llvm.amdgcn.raw.ptr.buffer.load.v{width}i32",
        [rsrc, vo, fx.Int32(0).ir_value(), fx.Int32(aux).ir_value()],
        [],
        [],
    )
    return fx.Vector(res, shape=width, dtype=fx.Int32)


def _store(ptr, off, val, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    frag.store(fx.Vector.from_elements([val], dtype))
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), frag, view)


def _load_bias(bp, idx, bias_bf16: bool):
    if bias_bf16:
        return _load_elem(bp, idx, fx.BFloat16).to(fx.Float32)
    return _load_elem(bp, idx, fx.Float32)


def _dot2_bf16(a_i32, b_i32, acc):
    pair_ty = ir.VectorType.get([2], fx.BFloat16.ir_type)
    la = llvm.bitcast(pair_ty, fx.Int32(a_i32).ir_value())
    lb = llvm.bitcast(pair_ty, fx.Int32(b_i32).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, la, lb, acc.ir_value())
    )


def _decode_byte_slow(b, scale):
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    f = bits.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * 256.0
    val = ((b & 127) == 127).select(fx.Int32(0x7FC00000).bitcast(fx.Float32), f)
    return (val * scale).to(fx.BFloat16).to(fx.Float32)


def _decode_byte_fast(b, scale256):
    bits = ((b & 127) << 7) | ((b & 128) << 8)
    return bits.to(fx.Int16).bitcast(fx.Float16).to(fx.Float32) * scale256


def _fma_x16(wv, xl, xh, acc):
    for j in range_constexpr(4):
        x0 = (xl[j] << 16).bitcast(fx.Float32)
        x1 = (xl[j] & _HI16_MASK).bitcast(fx.Float32)
        acc = fx.Float32(fmath.fma(wv[2 * j].ir_value(), x0.ir_value(), acc.ir_value()))
        acc = fx.Float32(
            fmath.fma(wv[2 * j + 1].ir_value(), x1.ir_value(), acc.ir_value())
        )
    for j in range_constexpr(4):
        x0 = (xh[j] << 16).bitcast(fx.Float32)
        x1 = (xh[j] & _HI16_MASK).bitcast(fx.Float32)
        acc = fx.Float32(
            fmath.fma(wv[8 + 2 * j].ir_value(), x0.ir_value(), acc.ir_value())
        )
        acc = fx.Float32(
            fmath.fma(wv[8 + 2 * j + 1].ir_value(), x1.ir_value(), acc.ir_value())
        )
    return acc


@functools.cache
def _build_bf16(M: int, N: int, K: int, HAS_BIAS: bool, BIAS_BF16: bool):
    if K % 1536 == 0:
        WAVES_K = 6
    elif K % 1024 == 0:
        WAVES_K = 4
    else:
        WAVES_K = 2
    MIN_ROWS = 5 if on_gfx1201() else 3
    NR = 2 if M >= MIN_ROWS and N % 2 == 0 else 1
    THREADS_K = 32 * WAVES_K
    BYTES_K = K * 2
    STEP_BYTES = THREADS_K * 16
    STEPS = BYTES_K // STEP_BYTES
    UNROLL = STEPS <= 2

    @flyc.kernel
    def rdna_bf16_gemv(a_t: fx.Tensor, w_t: fx.Tensor, b_t: fx.Tensor, o_t: fx.Tensor):
        xp, wp, bp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a_t, w_t, b_t, o_t)
        ]
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        partials = (
            shared.allocate(fx.Array[fx.Float32, NR * M * WAVES_K, 16])
            .peek()
            .view(fx.make_layout((NR * M, WAVES_K), (WAVES_K, 1)))
        )

        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        wk = tid // 32
        lane = tid % 32
        n_base = bx * NR
        t_bytes = tid * 16
        accs = fx.make_rmem_tensor(NR * M, fx.Float32)
        accs.fill(0)

        if const_expr(UNROLL):
            x_all = [
                [
                    _raw_load_v4i32(xp, m * BYTES_K + t_bytes, s * STEP_BYTES, 0)
                    for m in range_constexpr(M)
                ]
                for s in range_constexpr(STEPS)
            ]
            fx.rocdl.sched_barrier(0)
            w_all = []
            for s in range_constexpr(STEPS):
                w_all.append(
                    [
                        _raw_load_v4i32(
                            wp,
                            (n_base + r) * BYTES_K + t_bytes,
                            s * STEP_BYTES,
                            _NT_LOAD_AUX,
                        )
                        for r in range_constexpr(NR)
                    ]
                )
                fx.rocdl.sched_barrier(0)

            for s in range_constexpr(STEPS):
                for r in range_constexpr(NR):
                    wv = w_all[s][r]
                    for m in range_constexpr(M):
                        xv = x_all[s][m]
                        acc = accs[r * M + m]
                        for j in range_constexpr(4):
                            acc = _dot2_bf16(wv[j], xv[j], acc)
                        accs[r * M + m] = acc
        else:
            for s in range(STEPS):
                off = s * STEP_BYTES + t_bytes
                xv_m = [
                    _raw_load_v4i32(xp, m * BYTES_K + off, 0, 0)
                    for m in range_constexpr(M)
                ]
                wv_r = [
                    _raw_load_v4i32(wp, (n_base + r) * BYTES_K + off, 0, _NT_LOAD_AUX)
                    for r in range_constexpr(NR)
                ]
                fx.rocdl.sched_barrier(0)
                for r in range_constexpr(NR):
                    wv = wv_r[r]
                    for m in range_constexpr(M):
                        xv = xv_m[m]
                        acc = accs[r * M + m]
                        for j in range_constexpr(4):
                            acc = _dot2_bf16(wv[j], xv[j], acc)
                        accs[r * M + m] = acc

        for rm in range_constexpr(NR * M):
            v = accs[rm]
            for j in range_constexpr(5):
                v = v + v.shuffle_xor(1 << j, 32)
            if lane == 0:
                partials[rm, wk] = v

        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        if tid < NR * M:
            r = tid // M
            m = tid % M
            rn = n_base + r
            tot = partials[tid, 0]
            for p_i in range_constexpr(WAVES_K - 1):
                tot = tot + partials[tid, p_i + 1]
            if const_expr(HAS_BIAS):
                tot = tot + _load_bias(bp, rn, BIAS_BF16)
            _store(yp, m * N + rn, tot, fx.Float32)

    @flyc.jit
    def run(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        b_t: fx.Tensor,
        o_t: fx.Tensor,
        stream: fx.Stream,
    ):
        rdna_bf16_gemv(a_t, w_t, b_t, o_t).launch(
            grid=(N // NR,), block=(32 * WAVES_K,), stream=stream
        )

    return (
        functools.partial(_run_compiled, run) if on_gfx1151() or on_gfx1201() else run
    )


@functools.cache
def _build_mxfp8(M: int, N: int, K: int, HAS_BIAS: bool, BIAS_BF16: bool):
    if on_gfx1201() and K % 1536 == 0:
        wk, wn = 3, 1
    elif K % 1024 != 0:
        wk, wn = 1, (4 if N % 4 == 0 else (2 if N % 2 == 0 else 1))
    elif N <= 512:
        wk, wn = (4 if K % 2048 == 0 else 2), 1
    elif K % 4096 == 0:
        wk, wn = 4, 1
    else:
        wk, wn = 2, (2 if N % 2 == 0 else 1)

    WAVES = wk * wn
    THREADS_K = 32 * wk
    STEP_K = THREADS_K * 16
    STEPS = K // STEP_K
    SW = (K % 2048 == 0) and STEPS > 1
    POW2_STEPS = (STEPS & (STEPS - 1)) == 0
    PRELOAD_X = M <= 4 or (on_gfx1201() and M <= 8)

    @flyc.kernel
    def rdna_mxfp8_gemv(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        b_t: fx.Tensor,
        o_t: fx.Tensor,
    ):
        xp, qp, sp, bp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a_t, w_t, s_t, b_t, o_t)
        ]
        if const_expr(wk > 1):
            shared = fx.SharedAllocator()
            lds_spaces = ir.ArrayAttr.get(
                [ir.Attribute.parse("#gpu.address_space<workgroup>")]
            )
            partials = (
                shared.allocate(fx.Array[fx.Float32, wn * M * wk, 16])
                .peek()
                .view(fx.make_layout((wn * M, wk), (wk, 1)))
            )

        bx = fx.block_idx.x
        tid = fx.thread_idx.x
        wave = tid // 32
        lane = tid % 32
        w_k = wave % wk
        w_n = wave // wk
        tk = w_k * 32 + lane
        rn = bx * wn + w_n

        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)
        st0 = (
            (rn & (STEPS - 1))
            if (SW and POW2_STEPS)
            else ((rn % STEPS) if SW else fx.Int32(0))
        )

        for st in range(STEPS):
            if const_expr(SW):
                si = (
                    ((st0 + st) & (STEPS - 1))
                    if POW2_STEPS
                    else (st0 + st >= STEPS).select(st0 + st - STEPS, st0 + st)
                )
            else:
                si = st
            off = si * STEP_K + tk * 16
            if const_expr(PRELOAD_X):
                xl_m = [
                    _raw_load_v4i32(xp, (m * K + off) * 2, 0, 0)
                    for m in range_constexpr(M)
                ]
                xh_m = [
                    _raw_load_v4i32(xp, (m * K + off) * 2, 16, 0)
                    for m in range_constexpr(M)
                ]
            w4 = _raw_load_v4i32(qp, rn * K + off, 0, _NT_LOAD_AUX)
            sb_u8 = _load_elem(sp, rn * (K // 32) + off // 32, fx.Uint8)
            fx.rocdl.sched_barrier(0)

            sb = sb_u8.to(fx.Int32) & 255
            m0 = (w4[0] & 0x7F7F7F7F) + 0x01010101
            m1 = (w4[1] & 0x7F7F7F7F) + 0x01010101
            m2 = (w4[2] & 0x7F7F7F7F) + 0x01010101
            m3 = (w4[3] & 0x7F7F7F7F) + 0x01010101
            has_nan = (((m0 | m1) | (m2 | m3)) & _SIGN_BYTES) != 0
            vals = fx.make_rmem_tensor(16, fx.Float32)
            if (sb < 10) | (sb > 246) | has_nan:
                scale = (
                    (sb == 0).select(fx.Int32(0x400000), sb << 23).bitcast(fx.Float32)
                )
                for wi in range_constexpr(4):
                    wd = w4[wi]
                    for bi in range_constexpr(4):
                        vals[wi * 4 + bi] = _decode_byte_slow(
                            (wd >> (8 * bi)) & 255, scale
                        )
            else:
                scale256 = ((sb + 8) << 23).bitcast(fx.Float32)
                for wi in range_constexpr(4):
                    wd = w4[wi]
                    for bi in range_constexpr(4):
                        vals[wi * 4 + bi] = _decode_byte_fast(
                            (wd >> (8 * bi)) & 255, scale256
                        )
            wv = vals.load()
            for m in range_constexpr(M):
                if const_expr(PRELOAD_X):
                    xl, xh = xl_m[m], xh_m[m]
                else:
                    xl = _raw_load_v4i32(xp, (m * K + off) * 2, 0, 0)
                    xh = _raw_load_v4i32(xp, (m * K + off) * 2, 16, 0)
                accs[m] = _fma_x16(wv, xl, xh, accs[m])

        for m in range_constexpr(M):
            v = accs[m]
            for j in range_constexpr(5):
                v = v + v.shuffle_xor(1 << j, 32)
            if lane == 0:
                if const_expr(wk == 1):
                    if const_expr(HAS_BIAS):
                        v = v + _load_bias(bp, rn, BIAS_BF16)
                    _store(yp, m * N + rn, v.to(fx.BFloat16), fx.BFloat16)
                else:
                    partials[w_n * M + m, w_k] = v

        if const_expr(wk > 1):
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            if tid < wn * M:
                wn_i = tid // M
                m_i = tid % M
                rn_out = bx * wn + wn_i
                tot = partials[tid, 0]
                for p_i in range_constexpr(wk - 1):
                    tot = tot + partials[tid, p_i + 1]
                if const_expr(HAS_BIAS):
                    tot = tot + _load_bias(bp, rn_out, BIAS_BF16)
                _store(yp, m_i * N + rn_out, tot.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def run(
        a_t: fx.Tensor,
        w_t: fx.Tensor,
        s_t: fx.Tensor,
        b_t: fx.Tensor,
        o_t: fx.Tensor,
        stream: fx.Stream,
    ):
        rdna_mxfp8_gemv(a_t, w_t, s_t, b_t, o_t).launch(
            grid=(N // wn,), block=(32 * WAVES,), stream=stream
        )

    return (
        functools.partial(_run_compiled, run) if on_gfx1151() or on_gfx1201() else run
    )


def flydsl_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    n, k = weight.shape
    if (
        not n
        or not k
        or k % 512
        or x.dtype != torch.bfloat16
        or x.shape[-1] != k
        or not weight.is_contiguous()
    ):
        return None
    m = x.numel() // k
    if (
        m <= 0
        or n * k * weight.element_size() >= 2**31
        or m * k * 2 >= 2**31
        or (
            bias is not None
            and (
                bias.shape != (n,)
                or not bias.is_contiguous()
                or bias.dtype not in (torch.bfloat16, torch.float32)
            )
        )
    ):
        return None

    has_bias = bias is not None
    bias_bf16 = bias is None or bias.dtype == torch.bfloat16
    x_c = x.contiguous()
    b_arg = (bias if bias is not None else x_c).view(-1)
    stream = torch.cuda.current_stream()

    if scales is None:
        if weight.dtype != torch.bfloat16 or m > (8 if on_gfx1201() else 4):
            return None
        out = torch.empty((*x.shape[:-1], n), dtype=torch.float32, device=x.device)
        _build_bf16(m, n, k, has_bias, bias_bf16)(
            x_c.view(-1).view(torch.int32),
            weight.view(-1).view(torch.int32),
            b_arg,
            out.view(-1),
            stream,
        )
        return out

    if (
        m > 16
        or scales.dtype != torch.uint8
        or not scales.is_contiguous()
        or scales.shape != (n, k // 32)
    ):
        return None
    out = torch.empty((*x.shape[:-1], n), dtype=torch.bfloat16, device=x.device)
    _build_mxfp8(m, n, k, has_bias, bias_bf16)(
        x_c.view(-1).view(torch.int32),
        weight.view(torch.uint8).view(-1).view(torch.int32),
        scales.view(-1),
        b_arg,
        out.view(-1),
        stream,
    )
    return out
