# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL RDNA W4A16 routed-expert decode GEMV for Mistral Large 5."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath

from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151, GFX1201
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_SIGN_MASK = 0x80808080 - (1 << 32)
_HI16_MASK = 0xFFFF0000 - (1 << 32)
_LO_TAB0 = 0xC0804000 - (1 << 32)
_LO_TAB1 = 0xC0800000 - (1 << 32)
_NT_LOAD_AUX = 1 if GFX1201 else 6  # gfx12 TH_LOAD_NT, gfx11 slc | dlc


def _load_u8(ptr, off):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, fx.Uint8)
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(8), fx.Uint8), view, frag)
    return frag.load()[0]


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


def _store(ptr, off, val, dtype):
    view = fx.make_view(ptr + off, fx.make_layout(1, 1))
    frag = fx.make_rmem_tensor(1, dtype)
    frag.store(fx.Vector.from_elements([val], dtype))
    fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopy(dtype.width), dtype), frag, view)


def _perm(hi, lo, sel):
    return fx.Int32(fx.rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _dot2(a, b, acc):
    pair = ir.VectorType.get([2], fx.BFloat16.ir_type)
    lhs = llvm.bitcast(pair, a.ir_value())
    rhs = llvm.bitcast(pair, b.ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, lhs, rhs, acc.ir_value())
    )


def _dot8(w, x4):
    mag0 = w & 0x07070707
    sign0 = (w << 4) & _SIGN_MASK
    hi0 = _perm(0x40404040, 0x3F3F3F00, mag0) | sign0
    lo0 = _perm(_LO_TAB0, _LO_TAB1, mag0)
    mag1 = (w >> 4) & 0x07070707
    sign1 = w & _SIGN_MASK
    hi1 = _perm(0x40404040, 0x3F3F3F00, mag1) | sign1
    lo1 = _perm(_LO_TAB0, _LO_TAB1, mag1)
    even = fx.Float32(0.0)
    odd = fx.Float32(0.0)
    if const_expr(GFX1201):
        for j in range_constexpr(2):
            sel = 0x05010400 + j * 0x02020202
            v0 = _perm(hi0, lo0, sel)
            v1 = _perm(hi1, lo1, sel)
            even = _dot2(_perm(v1, v0, 0x05040100), x4[2 * j], even)
            odd = _dot2(_perm(v1, v0, 0x07060302), x4[2 * j + 1], odd)
        return even + odd
    for j in range_constexpr(4):
        sel = 0x04000C0C + 0x01010000 * j
        v0 = _perm(hi0, lo0, sel).bitcast(fx.Float32)
        v1 = _perm(hi1, lo1, sel).bitcast(fx.Float32)
        xe = (x4[j] << 16).bitcast(fx.Float32)
        xo = (x4[j] & _HI16_MASK).bitcast(fx.Float32)
        if j == 0:
            even = v0 * xe
            odd = v1 * xo
        else:
            even = fx.Float32(fmath.fma(v0.ir_value(), xe.ir_value(), even.ir_value()))
            odd = fx.Float32(fmath.fma(v1.ir_value(), xo.ir_value(), odd.ir_value()))
    return even + odd


def _dot32(w, x, scale, acc):
    sb = scale.to(fx.Int32) & 255
    sf = (sb == 0).select(fx.Int32(0x400000), sb << 23).bitcast(fx.Float32)
    tot = (_dot8(w[0], x[0]) + _dot8(w[1], x[1])) + (
        _dot8(w[2], x[2]) + _dot8(w[3], x[3])
    )
    return fx.Float32(fmath.fma(tot.ir_value(), sf.ir_value(), acc.ir_value()))


def _activate(val, clamp):
    gate = val.to(fx.BFloat16).to(fx.Float32)
    t = clamp * fx.math.tanh(gate / clamp)
    relu = t.to(fx.BFloat16).to(fx.Float32).maximumf(fx.Float32(0.0))
    return (relu * relu).to(fx.BFloat16)


@functools.cache
def _build(N: int, K: int, TOPK: int, DOWN: bool, GROUPED: bool, WAVES_PER_GROUP: int):
    GROUPS = K // 32
    max_lanes = 32 if (DOWN and K >= 1024) else 8
    LANES = next(
        lanes
        for lanes in (32, 16, 8, 4, 2, 1)
        if lanes <= max_lanes and GROUPS % lanes == 0
    )
    SUB = 32 // LANES
    NR = 2 if (not (GFX1201 or GROUPED) and DOWN and LANES == 32 and N % 8 == 0) else 1
    BN_WAVE = SUB * NR
    WAVES = WAVES_PER_GROUP if N % (WAVES_PER_GROUP * BN_WAVE) == 0 else 1
    BN_WG = WAVES * BN_WAVE
    GRID_X = (N + BN_WG - 1) // BN_WG
    TAIL_N = N % BN_WG != 0
    STEPS = GROUPS // LANES
    LOG = LANES.bit_length() - 1
    STAGGER = DOWN and STEPS > 1 and (STEPS & (STEPS - 1)) == 0

    @flyc.kernel
    def rdna_mxfp4_gemv(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        weights: fx.Tensor,
        clamp: fx.Float32,
    ):
        x, q, sc, y, idx, p = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (a, w, s, out, ids, weights)
        ]
        bx = fx.block_idx.x
        slot = fx.block_idx.y
        tid = fx.thread_idx.x
        wave = tid // 32
        t_in_w = tid % 32
        lane = t_in_w % LANES
        sub = t_in_w // LANES
        n_base = bx * BN_WG + wave * BN_WAVE + sub
        if const_expr(GROUPED):
            meta = fx.rocdl.s_buffer_load(idx, slot * 2)
            e = meta >> 16
            count = meta & 65535
        else:
            e = fx.rocdl.s_buffer_load(idx, slot)
        if e < 0:
            if const_expr(GROUPED):
                slot = fx.rocdl.s_buffer_load(idx, slot * 2 + 1)
            if lane == 0:
                for r in range_constexpr(NR):
                    nn = n_base + r * SUB
                    if const_expr(TAIL_N):
                        if nn < N:
                            if const_expr(DOWN):
                                _store(y, slot * N + nn, fx.Float32(0.0), fx.Float32)
                            else:
                                z = fx.Float32(0.0).to(fx.BFloat16)
                                _store(y, slot * N + nn, z, fx.BFloat16)
                    else:
                        if const_expr(DOWN):
                            _store(y, slot * N + nn, fx.Float32(0.0), fx.Float32)
                        else:
                            z = fx.Float32(0.0).to(fx.BFloat16)
                            _store(y, slot * N + nn, z, fx.BFloat16)
        elif const_expr(GROUPED):
            if count > 0:
                # Keep all packed weights in registers across the expert's routes.
                words = []
                scales = []
                offsets = []
                for st in range_constexpr(STEPS):
                    # Match the ungrouped GEMV's K reduction order.
                    if const_expr(DOWN):
                        col = n_base if GFX1201 else n_base // 2
                        step = (st + col // 4 + col % 4) & (STEPS - 1)
                    else:
                        step = st
                    g = lane + step * LANES
                    offsets.append(g)
                    base = (e * N + n_base) * GROUPS + g
                    words.append(_raw_load_v4i32(q, base * 16, 0, _NT_LOAD_AUX))
                    scales.append(_load_u8(sc, base))
                fx.rocdl.sched_barrier(0)
                for it in range(count):
                    route = fx.rocdl.s_buffer_load(idx, (slot + it) * 2 + 1)
                    row = route // (1 if DOWN else TOPK)
                    val = fx.Float32(0.0)
                    for st in range_constexpr(STEPS):
                        off = (row * GROUPS + offsets[st]) * 64
                        xs = [
                            _raw_load_v4i32(x, off, j * 16) for j in range_constexpr(4)
                        ]
                        val = _dot32(words[st], xs, scales[st], val)
                    for j in range_constexpr(LOG):
                        val = val + val.shuffle_xor(1 << j, 32)
                    if lane == 0:
                        dst = route * N + n_base
                        if const_expr(DOWN):
                            wt = fx.rocdl.s_buffer_load(p, route).bitcast(fx.Float32)
                            _store(y, dst, val * wt, fx.Float32)
                        else:
                            _store(y, dst, _activate(val, clamp), fx.BFloat16)
        else:
            row = slot // (1 if DOWN else TOPK)
            e_base = e * N
            accs = fx.make_rmem_tensor(NR, fx.Float32)
            accs.fill(0)
            for st in range(STEPS):
                st_idx = ((st + bx + wave) & (STEPS - 1)) if STAGGER else st
                g = lane + st_idx * LANES
                x_off = (row * GROUPS + g) * 64
                x_step = [
                    _raw_load_v4i32(x, x_off, j * 16, 0) for j in range_constexpr(4)
                ]
                w_r = []
                s_r = []
                for r in range_constexpr(NR):
                    nn = n_base + r * SUB
                    nn_safe = fx.min(nn, fx.Int32(N - 1)) if TAIL_N else nn
                    base = (e_base + nn_safe) * GROUPS + g
                    w_r.append(_raw_load_v4i32(q, base * 16, 0, _NT_LOAD_AUX))
                    s_r.append(_load_u8(sc, base))
                fx.rocdl.sched_barrier(0)
                for r in range_constexpr(NR):
                    accs[r] = _dot32(w_r[r], x_step, s_r[r], accs[r])
            if const_expr(DOWN):
                wt = fx.rocdl.s_buffer_load(p, slot).bitcast(fx.Float32)
            for r in range_constexpr(NR):
                val = accs[r]
                for j in range_constexpr(LOG):
                    val = val + val.shuffle_xor(1 << j, 32)
                if lane == 0:
                    nn = n_base + r * SUB
                    if const_expr(DOWN):
                        res = val * wt
                        if const_expr(TAIL_N):
                            if nn < N:
                                _store(y, slot * N + nn, res, fx.Float32)
                        else:
                            _store(y, slot * N + nn, res, fx.Float32)
                    else:
                        res = _activate(val, clamp)
                        if const_expr(TAIL_N):
                            if nn < N:
                                _store(y, slot * N + nn, res, fx.BFloat16)
                        else:
                            _store(y, slot * N + nn, res, fx.BFloat16)

    @flyc.jit
    def run(
        a: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        out: fx.Tensor,
        ids: fx.Tensor,
        weights: fx.Tensor,
        clamp: fx.Float32,
        routes: fx.Int32,
        stream: fx.Stream,
    ):
        rdna_mxfp4_gemv(a, w, s, out, ids, weights, clamp).launch(
            grid=(GRID_X, routes), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run) if GFX1151 or GFX1201 else run


def flydsl_decode_matmul(
    a: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    clamp: float,
    down: bool,
    groups: torch.Tensor | None = None,
) -> bool:
    k, n = a.shape[1], w.shape[1]
    routes = ids.numel()
    if (
        not routes
        or not n
        or k % 32
        or a.dtype != torch.bfloat16
        or w.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or ids.dtype != torch.int32
        or weights.dtype != torch.float32
        or not (w.is_contiguous() and scales.is_contiguous() and out.is_contiguous())
        or w.numel() >= 2**31
        or a.numel() * 2 >= 2**31
        or out.numel() * out.element_size() >= 2**31
    ):
        return False
    tp2 = GFX1201 and groups is not None and (n, k) in ((2048, 768), (768, 2048))
    waves = 8 if tp2 and ids.shape[0] <= 32 else 4
    run = _build(n, k, ids.shape[1], down, groups is not None, waves)
    run(
        a.contiguous().view(-1).view(torch.int32),
        w.view(-1).view(torch.int32),
        scales.view(-1),
        out.view(-1),
        (ids if groups is None else groups).contiguous().view(-1),
        weights.contiguous().view(-1),
        float(clamp),
        routes,
        torch.cuda.current_stream(),
    )
    return True
