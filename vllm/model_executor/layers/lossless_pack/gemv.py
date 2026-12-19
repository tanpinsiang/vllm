# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA wave32 bf16x12 wvSplitK and FP32 logits."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.expr import const_expr, range_constexpr

from vllm.model_executor.kernels.linear.mxfp8.rdna_flydsl import (
    _NT_LOAD_AUX,
    _dot2_bf16,
    _load_elem,
    _raw_load_i32,
    _raw_load_v4i32,
    _store,
)
from vllm.platforms.rocm import on_gfx1151
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .format import PackedWeight


def _smd_dword(s, d, e2, j):
    # Duplicate bytes to put sign and mantissa in their BF16 positions.
    b = (2 * j) & 3
    sel = b | (b << 8) | ((b + 1) << 16) | ((b + 1) << 24)
    t = fx.Int32(fx.rocdl.perm_b32(fx.Int32(0), s, fx.Int32(sel)))
    shift = 7 - 4 * j
    offsets = (d << shift if shift > 0 else d >> -shift) & 0x07800780
    return (t & (0x807F807F - (1 << 32))) | (e2 - offsets)


def _pair(u, v):
    x0 = (u << 16).bitcast(fx.Float32)
    x1 = (u & -65536).bitcast(fx.Float32)
    y0 = (v << 16).bitcast(fx.Float32)
    y1 = (v & -65536).bitcast(fx.Float32)
    return x0 * y0 + x1 * y1


@functools.cache
def _build(M: int, N: int, K: int, HEAD: bool, STRIX: bool, WAVES: int):
    # Match each reference reduction, including wvSplitK's A_CHUNK.
    GROUPS = 2 if STRIX and not HEAD and K >= 1024 else 1
    PARTS = WAVES if HEAD else 1
    ROWS = WAVES // PARTS
    STEPS = K // (256 * GROUPS * PARTS)

    @flyc.kernel
    def packed_gemv(
        a: fx.Tensor, p0: fx.Tensor, e: fx.Tensor, esc: fx.Tensor, y: fx.Tensor
    ):
        xp, wp, ep, rp, yp = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (a, p0, e, esc, y)
        ]
        tid = fx.thread_idx.x
        lane = tid % 32
        wk = tid // 32
        row = fx.block_idx.x * ROWS + wk // PARTS
        part = wk % PARTS
        shared = fx.SharedAllocator()
        lds_spaces = ir.ArrayAttr.get(
            [ir.Attribute.parse("#gpu.address_space<workgroup>")]
        )
        partials = (
            shared.allocate(fx.Array[fx.Float32, M * PARTS, 16])
            .peek()
            .view(fx.make_layout((M, PARTS), (PARTS, 1)))
        )
        # Four adjacent 64-value bases in each wave-uniform word.
        bases = [
            _load_elem(ep, row * (K // 256) + (s * PARTS + part) * GROUPS + g, fx.Int32)
            for s in range_constexpr(STEPS)
            for g in range_constexpr(GROUPS)
        ]
        off = (part * 32 + lane) * GROUPS
        records = [
            _raw_load_i32(
                wp,
                (row * (K // 8) + off) * 12,
                (s * PARTS * 32 * GROUPS + g) * 12,
                _NT_LOAD_AUX,
                3,
            )
            for s in range_constexpr(STEPS)
            for g in range_constexpr(GROUPS)
        ]
        fx.rocdl.sched_barrier(0)
        accs = fx.make_rmem_tensor(M, fx.Float32)
        accs.fill(0)
        for s in range_constexpr(STEPS):
            word = bases[s * GROUPS]
            if const_expr(GROUPS == 2):
                word = (lane < 16).select(word, bases[s * GROUPS + 1])
            base = (word >> (((lane * GROUPS // 8) % 4) * 8)) & 255
            e2 = base * 0x00800080
            pairs = fx.make_rmem_tensor(4 * GROUPS, fx.Int32)
            if base == 255:
                for g in range_constexpr(GROUPS):
                    idx = records[s * GROUPS + g][2]
                    raw = _raw_load_v4i32(rp, idx * 128 + ((off + g) % 8) * 16)
                    for j in range_constexpr(4):
                        pairs[g * 4 + j] = raw[j]
            else:
                for g in range_constexpr(GROUPS):
                    rec = records[s * GROUPS + g]
                    for j in range_constexpr(4):
                        pairs[g * 4 + j] = _smd_dword(rec[j // 2], rec[2], e2, j)
            for m in range_constexpr(M):
                v = accs[m]
                for g in range_constexpr(GROUPS):
                    xv = _raw_load_v4i32(
                        xp, off * 16, m * K * 2 + s * (K * 2 // STEPS) + g * 16
                    )
                    if const_expr(HEAD and STRIX):
                        vs = [_pair(pairs[j], xv[j]) for j in range_constexpr(4)]
                        v = v + ((vs[0] + vs[1]) + (vs[2] + vs[3]))
                    else:
                        for j in range_constexpr(4):
                            v = _dot2_bf16(pairs[g * 4 + j], xv[j], v)
                accs[m] = v
        for m in range_constexpr(M):
            v = accs[m]
            if const_expr(HEAD and not STRIX):
                for j in range_constexpr(5):
                    v = v + v.shuffle_xor(1 << j, 32)
            else:
                for j in range_constexpr(4):
                    v = v + v.shuffle_xor(8 >> j, 32)
                v = v + v.shuffle_xor(16, 32)
            if lane == 0:
                if const_expr(HEAD):
                    partials[m, wk] = v
                else:
                    _store(
                        yp,
                        m * N + row,
                        (v + fx.Float32(0.0)).to(fx.BFloat16),
                        fx.BFloat16,
                    )
        if const_expr(HEAD):
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
            if tid < M:
                if const_expr(STRIX):
                    result = (partials[tid, 0] + partials[tid, 2]) + (
                        partials[tid, 1] + partials[tid, 3]
                    )
                else:
                    result = partials[tid, 0]
                    for j in range_constexpr(PARTS - 1):
                        result = result + partials[tid, j + 1]
                _store(yp, tid * N + row, result, fx.Float32)

    @flyc.jit
    def run(
        a: fx.Tensor,
        p0: fx.Tensor,
        e: fx.Tensor,
        esc: fx.Tensor,
        y: fx.Tensor,
        stream: fx.Stream,
    ):
        packed_gemv(a, p0, e, esc, y).launch(
            grid=(N // ROWS,), block=(32 * WAVES,), stream=stream
        )

    return functools.partial(_run_compiled, run)


def gemm(x: torch.Tensor, pw: PackedWeight, *, head: bool = False) -> torch.Tensor:
    n, b = pw.e.shape
    k = b * 64
    m = x.numel() // k
    strix = on_gfx1151()
    waves = (4 if strix else 6) if head else 4
    y = x.new_empty((m, n), dtype=torch.float32 if head else torch.bfloat16)
    _build(m, n, k, head, strix, waves)(
        x.contiguous().view(-1).view(torch.int32),
        pw.p0.view(-1).view(torch.int32),
        pw.e.view(-1).view(torch.int32),
        pw.esc.view(-1).view(torch.int32),
        y.view(-1),
        torch.cuda.current_stream(),
    )
    return y
