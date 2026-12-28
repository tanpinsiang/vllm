# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A8 and W4A16 kernels for fractional_q4 weights on RDNA 4.

A signed INT8 activation is `16 * high + low`, with a signed and an unsigned
nibble. Both nibbles meet the packed UINT4 weights in
`v_wmma_i32_16x16x32_iu4`, so weights go from memory to the instruction without
unpacking. The high nibbles of a K256 group run first; shifting the accumulator
left by four bits before the low nibbles run gives the exact INT32 dot product.
One or two rows use `v_dot4_i32_iu8` on the same weight layout instead.

Every path rounds in the same order, so a row does not depend on how many other
rows run with it:

    part = fma(ws, fma(off, sx, dot), part)     over the groups of a segment
    y = bf16(xs * (0 + part_0 + part_1 + ...))  over the segments, in order
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.platforms.rocm import on_gfx1201
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .int4 import Int4Kernels

GROUP = 256
# `pack` keeps 32 outputs together. One K256 group of such a strip has 4,096
# bytes of codes, 64 of scales and 64 of offsets.
_CODE_BYTES, _FACTOR_BYTES = 4096, 64
_LOW, _HIGH = 0x0F0F0F0F, 0xF0F0F0F0 - (1 << 32)


def segment_groups(groups: int) -> int:
    """Groups summed in one FP32 chain. Waves that split K split at segments."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


def _i32(value):
    return fx.Int32(value).ir_value()


def _uniform(value):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(
            i32, "llvm.amdgcn.readfirstlane.i32", [_i32(value)], [], []
        )
    )


def _flag(value: bool):
    i1 = ir.IntegerType.get_signless(1)
    return llvm.mlir_constant(ir.IntegerAttr.get(i1, int(value)))


def _lane_id():
    i32 = ir.IntegerType.get_signless(32)
    raw = llvm.call_intrinsic(
        i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], []
    )
    # Prevent LLVM from CSE'ing mbcnt_lo back to prologue threadIdx.x (v0),
    # which would keep v0 live across the entire K-loop.
    res = llvm.inline_asm(i32, [raw], "", "=v,0", has_side_effects=True)
    return fx.Int32(res[0] if isinstance(res, (list, tuple)) else res)


def _bf16_pair(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, v0.to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, v1.to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)

def _load_f16_raw(ptr, offset, soffset=0):
    """One FP16 value kept raw so the load stays asynchronous across WMMAs."""
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)]
    return fx.Float16(
        llvm.call_intrinsic(
            ir.F16Type.get(), "llvm.amdgcn.raw.ptr.buffer.load.f16", args, [], []
        )
    )

def _f16_to_f32(value):
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, value.ir_value()))

def _wmma_iu8(a, b, acc, sign_a: bool, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a, b = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x16_iu8_(
        v8, a, b, acc.ir_value(), sign_a=sign_a, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)

def _flag(value: bool):
    i1 = ir.IntegerType.get_signless(1)
    return llvm.mlir_constant(ir.IntegerAttr.get(i1, int(value)))


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(hint)]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _store4(ptr, offset, words):
    vec = fx.Vector.from_elements(words, fx.Int32)
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(0),
        _i32(0),
    ]
    llvm.call_intrinsic(None, "llvm.amdgcn.raw.ptr.buffer.store.v4i32", args, [], [])


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _bits_f32(word):
    return fx.Int32(word).bitcast(fx.Float32)


def _load_f16(ptr, offset):
    """One FP16 value as FP32."""
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(0), _i32(0)]
    name = "llvm.amdgcn.raw.ptr.buffer.load.f16"
    half = llvm.call_intrinsic(ir.F16Type.get(), name, args, [], [])
    return fx.Float32(llvm.fpext(fx.Float32.ir_type, half))


def _code_offset(tile, k: int, block, pos):
    """Byte offset of 16 bytes: 32 codes of output `16 * tile + pos`."""
    return tile // 2 * (k * 16) + block * 512 + (tile % 2 * 16 + pos) * 16


def _factor_offset(tile, groups: int, pos):
    return tile // 2 * (groups * _FACTOR_BYTES) + (tile % 2 * 16 + pos) * 2


def _wmma_iu4(a, b, acc, signed: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a, b = [fx.Vector.from_elements(v, fx.Int32).ir_value() for v in (a, b)]
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a, b, acc.ir_value(), sign_a=signed, sign_b=False, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _dot4(a, b, acc):
    """INT8 a times UINT8 b, four at a time."""
    args = [_flag(True), _i32(a), _flag(False), _i32(b), _i32(acc), _flag(False)]
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(llvm.call_intrinsic(i32, "llvm.amdgcn.sudot4", args, [], []))


def _nibbles(words):
    """16 INT8 values -> their high and low nibbles, in the weights' order."""
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr, arr.view(fx.make_layout((count,), (1,)))


def _barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


@functools.cache
def _build_act_quant(K: int):
    UNITS, G, THREADS = K // 16, K // GROUP, 256
    PASSES = -(-UNITS // THREADS)

    @flyc.kernel
    def glimmer_int4_act_quant(
        x: fx.Tensor, qx: fx.Tensor, xs: fx.Tensor, sx: fx.Tensor
    ):
        xp, qp = _buffers(x, qx)
        shared = fx.SharedAllocator()
        _, peaks = _lds(shared, THREADS // 32, fx.Int32)
        tid = fx.thread_idx.x
        row = fx.block_idx.x
        words = fx.make_rmem_tensor(PASSES * 8, fx.Int32)
        peak = fx.Int32(0)

        def top(a, b):
            return (a > b).select(a, b)

        # Sixteen inputs per lane and pass. Sixteen lanes cover one group.
        for p in range_constexpr(PASSES):
            unit = tid + p * THREADS
            valid = unit < UNITS
            offset = (row * K + valid.select(unit, fx.Int32(0)) * 16) * 2
            for i in range_constexpr(2):
                vec = _load(xp, offset + 16 * i)
                for j in range_constexpr(4):
                    word = valid.select(fx.Int32(vec[j]), fx.Int32(0))
                    words[p * 8 + i * 4 + j] = word
                    peak = top(peak, word & 0x7FFF)
                    peak = top(peak, (word >> 16) & 0x7FFF)
        for step in (16, 8, 4, 2, 1):
            peak = top(peak, fx.Int32(peak.shuffle_xor(step, 32)))
        if tid % 32 == 0:
            peaks[tid // 32] = peak
        _barrier()
        peak = fx.Int32(0)
        for i in range_constexpr(THREADS // 32):
            peak = top(peak, fx.Int32(peaks[i]))

        # One residual step makes both quotients correctly rounded.
        amax = _bits_f32(peak << 16)
        rcp127 = fx.Float32(1.0 / 127.0)
        quot = amax * rcp127
        quot = _fma(_fma(-quot, 127.0, amax), rcp127, quot)
        floor = fx.Float32(2.0**-24)
        quot = (quot > floor).select(quot, floor)
        f16 = llvm.fptrunc(ir.F16Type.get(), quot.ir_value())
        scale = fx.Float32(llvm.fpext(fx.Float32.ir_type, f16))
        inv = fx.Float32(
            llvm.call_intrinsic(
                fx.Float32.ir_type, "llvm.amdgcn.rcp.f32", [scale.ir_value()], [], []
            )
        )

        def quantize(value):
            q = value * inv
            q = _fma(_fma(-q, scale, value), inv, q)
            q = fx.Float32(fmath.roundeven(q.ir_value()))
            code = fx.Int32(llvm.fptosi(ir.IntegerType.get_signless(32), q.ir_value()))
            code = (code > 127).select(fx.Int32(127), code)
            return (code < -127).select(fx.Int32(-127), code)

        for p in range_constexpr(PASSES):
            unit = tid + p * THREADS
            total = fx.Int32(0)
            packed = []
            for i in range_constexpr(4):
                a, b = (
                    fx.Int32(words[p * 8 + 2 * i]),
                    fx.Int32(words[p * 8 + 2 * i + 1]),
                )
                codes = [
                    quantize(_bits_f32(v))
                    for v in (a << 16, a & -65536, b << 16, b & -65536)
                ]
                word = fx.Int32(0)
                for j in range_constexpr(4):
                    total = total + codes[j]
                    word = word | ((codes[j] & 255) << (8 * j))
                packed.append(word)
            for step in (8, 4, 2, 1):
                total = total + fx.Int32(total.shuffle_xor(step, 32))
            if unit < UNITS:
                _store4(qp, row * K + unit * 16, packed)
                if tid % 16 == 0:
                    sx[row * G + unit // 16] = total
        if tid == 0:
            xs[row] = scale

    @flyc.jit
    def launch(
        x: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_act_quant(x, qx, xs, sx).launch(
            grid=(rows,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.int32)
    if m == 0:
        return qx, xs, sx
    _build_act_quant(k)(
        # The row stride of a one-row tensor is arbitrary.
        x.as_strided((m * k,), (1,)),
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return qx, xs, sx


@functools.cache
def _build_stream(K: int, rows: int, tiles: int, waves: int, hint: int):
    """Stream each weight once from memory for a band of up to `rows` rows.

    A wave owns `tiles` blocks of 16 outputs. `waves` waves split K at segment
    boundaries and add their parts through LDS.
    """
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves == 0
    WAVE_SEGS = SEGS // waves
    WAVE_G = WAVE_SEGS * SEG
    DOT = rows < 16
    BANDS = 1 if DOT else rows // 16
    ROWS_LANE = rows if DOT else 8
    THREADS = 32 * waves
    COLS = 16 * tiles

    @flyc.kernel
    def glimmer_int4_w4a8_stream(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        if const_expr(waves > 1):
            part_ptr, parts = _lds(shared, SEGS * rows * COLS, fx.Float32)
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        pos, half = lane % 16, lane // 16
        tile0 = fx.block_idx.x * tiles
        row0 = fx.block_idx.y * rows
        group0 = wave * WAVE_G

        def clamp(row):
            # Rows past the end read row 0. Their outputs are dropped.
            return (row < m).select(row, fx.Int32(0))

        # Rows whose partial sums this lane holds, per band of 16.
        if const_expr(DOT):
            local = [[fx.Int32(i) for i in range(ROWS_LANE)]]
            x_rows = [clamp(row0 + i) for i in range(ROWS_LANE)]
        else:
            local = [[half * 8 + b * 16 + i for i in range(8)] for b in range(BANDS)]
            x_rows = [clamp(row0 + b * 16 + pos) for b in range(BANDS)]
        x_base = [r * K + group0 * GROUP + half * 32 for r in x_rows]
        s_base = [[(clamp(row0 + r) * G + group0) * 4 for r in band] for band in local]
        # The two halves of a wave read neighbouring K32 blocks.
        w_base = [
            _code_offset(tile0 + j, K, group0 * 8 + half, pos) for j in range(tiles)
        ]
        f_base = [
            _factor_offset(tile0 + j, G, pos) + group0 * _FACTOR_BYTES
            for j in range(tiles)
        ]

        XW, WW, SW = len(x_rows) * 32, tiles * 16, BANDS * ROWS_LANE
        x_buf = fx.make_rmem_tensor(XW, fx.Int32)
        w_buf = fx.make_rmem_tensor(WW, fx.Int32)
        s_buf = fx.make_rmem_tensor(SW, fx.Int32)
        f_buf = fx.make_rmem_tensor(2 * tiles, fx.Float32)

        def fetch(g):
            codes = [
                _load(wp, base + g * _CODE_BYTES + s * 1024, 4, hint)
                for base in w_base
                for s in range(4)
            ]
            fs = [_load_f16(p, b + g * _FACTOR_BYTES) for b in f_base for p in (fp, zp)]
            vs = [
                _load(xp, base + g * GROUP + s * 64 + t * 16)
                for base in x_base
                for s in range(4)
                for t in range(2)
            ]
            ss = [_load(sp, base + g * 4, 1) for band in s_base for base in band]
            for i, vec in enumerate(codes):
                for j in range_constexpr(4):
                    w_buf[i * 4 + j] = vec[j]
            for i, vec in enumerate(vs):
                for j in range_constexpr(4):
                    x_buf[i * 4 + j] = vec[j]
            for i, word in enumerate(fs):
                f_buf[i] = word
            for i, word in enumerate(ss):
                s_buf[i] = word

        def dot_rows(x, w):
            sums = []
            for r in range_constexpr(ROWS_LANE):
                acc = fx.Int32(0)
                for i in range_constexpr(16):
                    acc = _dot4(x[r * 32 + 2 * i], w[i] & _LOW, acc)
                    acc = _dot4(x[r * 32 + 2 * i + 1], (w[i] >> 4) & _LOW, acc)
                # Each half of the wave holds half of the group.
                sums.append(acc + fx.Int32(acc.shuffle_xor(16, 32)))
            return sums

        def wmma_rows(planes, w):
            acc = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
            for plane in range_constexpr(2):
                if const_expr(plane):
                    acc = fx.Vector.from_elements(
                        [fx.Int32(acc[i]) << 4 for i in range(8)], fx.Int32
                    )
                for t in range_constexpr(8):
                    acc = _wmma_iu4(planes[t][plane], w[2 * t :][:2], acc, plane == 0)
            return [fx.Int32(acc[i]) for i in range(8)]

        def group_dots(x, w):
            """INT32 dot products [band][tile] -> the lane's rows."""
            result = []
            for b in range_constexpr(BANDS):
                planes = (
                    None
                    if DOT
                    else [_nibbles(x[b * 32 + 4 * t :][:4]) for t in range(8)]
                )
                line = []
                for j in range_constexpr(tiles):
                    if const_expr(DOT):
                        line.append(dot_rows(x, w[j * 16 :][:16]))
                    else:
                        line.append(wmma_rows(planes, w[j * 16 :][:16]))
                result.append(line)
            return result

        CELLS = BANDS * tiles * ROWS_LANE
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        total.fill(0)

        fetch(fx.Int32(0))
        for seg in range(WAVE_SEGS):
            part.fill(0)
            for step in range(SEG):
                g = seg * SEG + step
                x = [fx.Int32(x_buf[i]) for i in range(XW)]
                w = [fx.Int32(w_buf[i]) for i in range(WW)]
                f = [fx.Float32(f_buf[i]) for i in range(2 * tiles)]
                s = [fx.Int32(s_buf[i]).to(fx.Float32) for i in range(SW)]
                if g + 1 < WAVE_G:
                    fetch(g + 1)
                dots = group_dots(x, w)
                for j in range_constexpr(tiles):
                    scale, offset = f[2 * j], f[2 * j + 1]
                    for b in range_constexpr(BANDS):
                        for i in range_constexpr(ROWS_LANE):
                            c = (b * tiles + j) * ROWS_LANE + i
                            dot = dots[b][j][i].to(fx.Float32)
                            value = _fma(offset, s[b * ROWS_LANE + i], dot)
                            part[c] = _fma(scale, value, part[c])
            if const_expr(waves > 1):
                if const_expr(DOT):  # noqa: SIM108
                    owner = half == 0
                else:
                    owner = lane >= 0
                if owner:
                    base = (wave * WAVE_SEGS + seg) * rows * COLS
                    for b in range_constexpr(BANDS):
                        for j in range_constexpr(tiles):
                            for i in range_constexpr(ROWS_LANE):
                                idx = base + local[b][i] * COLS + j * 16 + pos
                                value = fx.Float32(
                                    part[(b * tiles + j) * ROWS_LANE + i]
                                )
                                fx.ptr_store(value, part_ptr + idx)
            else:
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        def emit(row, col, value):
            if row < m:
                scaled = value * fx.Float32(xs[row])
                fx.ptr_store(scaled.to(fx.BFloat16), op + (row * n + col))

        if const_expr(waves > 1):
            _barrier()
            cells = rows * COLS
            for p in range_constexpr(-(-cells // THREADS)):
                cell = tid + p * THREADS
                if cell < cells:
                    value = fx.Float32(0.0)
                    for seg in range_constexpr(SEGS):
                        value = value + fx.Float32(parts[seg * cells + cell])
                    emit(row0 + cell // COLS, tile0 * 16 + cell % COLS, value)
        else:
            if const_expr(DOT):  # noqa: SIM108
                owner = half == 0
            else:
                owner = lane >= 0
            if owner:
                for b in range_constexpr(BANDS):
                    for j in range_constexpr(tiles):
                        for i in range_constexpr(ROWS_LANE):
                            emit(
                                row0 + local[b][i],
                                (tile0 + j) * 16 + pos,
                                fx.Float32(total[(b * tiles + j) * ROWS_LANE + i]),
                            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_w4a8_stream(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n, grid_m), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


@functools.cache
def _build_staged(
    K: int,
    tiles: int,
    rows: int = 64,
    bands: int = 2,
    wave_tiles: int = 2,
    hint: int = 0,
    double_buffer: bool = True,
    tail: bool = False,
):
    """Stage each K256 group through shared LDS and preserve FP32 group order."""
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    ROWS, BANDS, WAVE_TILES = rows, bands, wave_tiles
    ROW_GROUPS = ROWS // (16 * BANDS)
    assert ROWS % (16 * BANDS) == 0 and tiles % WAVE_TILES == 0
    WAVES = ROW_GROUPS * (tiles // WAVE_TILES)
    assert (ROWS // 4) % WAVES == 0 and (tiles * 4) % WAVES == 0
    THREADS = 32 * WAVES
    X_DW, W_DW = (ROWS // 16) * 1024, tiles * 512
    BUF_DW = X_DW + W_DW
    X_COPIES, W_COPIES = (ROWS // 4) // WAVES, tiles * 4 // WAVES
    BUFFERS = 2 if double_buffer else 1
    assert BUFFERS * BUF_DW * 4 <= 64 * 1024

    @flyc.kernel
    def glimmer_int4_w4a8_staged(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        lds, _ = _lds(shared, BUFFERS * BUF_DW, fx.Int32)
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        pos, half = lane % 16, lane // 16
        row0 = fx.block_idx.x * ROWS
        tile0 = fx.block_idx.y * tiles
        band0 = wave % ROW_GROUPS * BANDS
        wtile0 = wave // ROW_GROUPS * WAVE_TILES

        def clamp(row):
            return (row < m).select(row, fx.Int32(0))

        def clamp_tile(tile):
            if const_expr(tail):
                return (tile < n // 16).select(tile, fx.Int32(0))
            return tile

        # Staging: each copy moves 512 bytes, one 16-byte word group per lane.
        x_copy = [wave * X_COPIES + c for c in range(X_COPIES)]
        w_copy = [wave * W_COPIES + c for c in range(W_COPIES)]
        x_base = [
            clamp(row0 + c // 4 * 16 + pos) * K + c % 4 * 64 + half * 32 for c in x_copy
        ]
        w_base = [
            _code_offset(clamp_tile(tile0 + c // 4), K, c % 4 * 2 + half, pos)
            for c in w_copy
        ]
        rows = [
            [row0 + (band0 + b) * 16 + half * 8 + i for i in range(8)]
            for b in range(BANDS)
        ]
        s_base = [[clamp(r) * G * 4 for r in band] for band in rows]
        f_base = [
            _factor_offset(clamp_tile(tile0 + wtile0 + j), G, pos)
            for j in range(WAVE_TILES)
        ]

        COPY_W = (2 * X_COPIES + W_COPIES) * 4
        hold = fx.make_rmem_tensor(COPY_W, fx.Int32)
        s_buf = fx.make_rmem_tensor(BANDS * 8, fx.Int32)
        f_buf = fx.make_rmem_tensor(2 * WAVE_TILES, fx.Float32)

        def fetch(g):
            vecs = [_load(xp, b + g * GROUP + t * 16) for b in x_base for t in range(2)]
            vecs += [_load(wp, b + g * _CODE_BYTES, hint=hint) for b in w_base]
            fs = [_load_f16(p, b + g * _FACTOR_BYTES) for b in f_base for p in (fp, zp)]
            ss = [_load(sp, b + g * 4, 1) for band in s_base for b in band]
            for i, vec in enumerate(vecs):
                for j in range_constexpr(4):
                    hold[i * 4 + j] = vec[j]
            for i, word in enumerate(fs):
                f_buf[i] = word
            for i, word in enumerate(ss):
                s_buf[i] = word

        def put(addr, words):
            fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), lds + addr)

        CELLS = BANDS * WAVE_TILES * 8
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        total.fill(0)
        fetch(fx.Int32(0))
        for seg in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g = seg * SEG + step
                buf = g % BUFFERS * BUF_DW
                # x: [band][nibble plane][K64 step][lane]; w: [tile][K64 step][lane]
                for c in range_constexpr(X_COPIES):
                    words = [fx.Int32(hold[c * 8 + i]) for i in range(8)]
                    first, second = _nibbles(words[:4]), _nibbles(words[4:])
                    addr = x_copy[c] // 4 * 1024 + x_copy[c] % 4 * 128 + lane * 4
                    for plane in range_constexpr(2):
                        put(buf + addr + plane * 512, first[plane] + second[plane])
                for c in range_constexpr(W_COPIES):
                    words = [fx.Int32(hold[X_COPIES * 8 + c * 4 + i]) for i in range(4)]
                    put(buf + X_DW + w_copy[c] * 128 + lane * 4, words)
                f = [fx.Float32(f_buf[i]) for i in range(2 * WAVE_TILES)]
                s = [fx.Int32(s_buf[i]).to(fx.Float32) for i in range(BANDS * 8)]
                if g + 1 < G:
                    fetch(g + 1)
                _barrier()
                acc = [fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)] * (
                    BANDS * WAVE_TILES
                )
                for plane in range_constexpr(2):
                    if const_expr(plane):
                        acc = [
                            fx.Vector.from_elements(
                                [fx.Int32(a[i]) << 4 for i in range(8)], fx.Int32
                            )
                            for a in acc
                        ]
                    for k in range_constexpr(4):
                        x4 = [
                            fx.ptr_load(
                                lds
                                + (
                                    buf
                                    + ((band0 + b) * 2 + plane) * 512
                                    + k * 128
                                    + lane * 4
                                ),
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                            for b in range_constexpr(BANDS)
                        ]
                        w4 = [
                            fx.ptr_load(
                                lds
                                + (
                                    buf + X_DW + (wtile0 + j) * 512 + k * 128 + lane * 4
                                ),
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                            for j in range_constexpr(WAVE_TILES)
                        ]
                        for t in range_constexpr(2):
                            for b in range_constexpr(BANDS):
                                for j in range_constexpr(WAVE_TILES):
                                    c = b * WAVE_TILES + j
                                    acc[c] = _wmma_iu4(
                                        [x4[b][2 * t], x4[b][2 * t + 1]],
                                        [w4[j][2 * t], w4[j][2 * t + 1]],
                                        acc[c],
                                        signed=plane == 0,
                                    )
                        # Keep the reads of later steps from piling up in registers.
                        fx.rocdl.sched_barrier(0)
                for j in range_constexpr(WAVE_TILES):
                    scale, offset = f[2 * j], f[2 * j + 1]
                    for b in range_constexpr(BANDS):
                        for i in range_constexpr(8):
                            c = b * WAVE_TILES + j
                            dot = fx.Int32(acc[c][i]).to(fx.Float32)
                            value = _fma(offset, s[b * 8 + i], dot)
                            part[c * 8 + i] = _fma(scale, value, part[c * 8 + i])
                if const_expr(not double_buffer):
                    _barrier()
            for c in range_constexpr(CELLS):
                total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        for b in range_constexpr(BANDS):
            for i in range_constexpr(8):
                row = rows[b][i]
                if row < m:
                    scale = fx.Float32(xs[row])
                    for j in range_constexpr(WAVE_TILES):
                        col = (tile0 + wtile0 + j) * 16 + pos
                        value = fx.Float32(total[(b * WAVE_TILES + j) * 8 + i])
                        rounded = (value * scale).to(fx.BFloat16)
                        if const_expr(tail):
                            if col < n:
                                fx.ptr_store(rounded, op + (row * n + col))
                        else:
                            fx.ptr_store(rounded, op + (row * n + col))

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        # Bands of one weight block run together, so its bytes stay in L2.
        glimmer_int4_w4a8_staged(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_m, grid_n), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


@dataclass(frozen=True)
class StagedV2Config:
    """Zero-scratch A-direct (weights-only LDS) W4A8 tile for RDNA 4 (gfx1201)."""

    bm: int
    bn: int
    waves_m: int
    waves_n: int
    k_stage: int = 64
    mode: str = "iu8"
    group_n: int = 8
    db_b: bool = False
    hint: int = 0


STAGED_V2_SWEEP_CONFIGS: tuple[tuple[str, StagedV2Config], ...] = (
    # Large-M prefill (BN=128): A-direct iu8 (16.5-32.5 KiB LDS, 0 spills)
    ("ad_iu8_256x128_16w_k64_db", StagedV2Config(256, 128, 8, 2, 64, "iu8", 8, True)),
    (
        "ad_iu8_256x128_16w_k64_gn4_db",
        StagedV2Config(256, 128, 8, 2, 64, "iu8", 4, True),
    ),
    ("ad_iu8_256x128_32w_k64", StagedV2Config(256, 128, 16, 2, 64, "iu8", 8, False)),
    ("ad_iu8_256x128_32w_k128", StagedV2Config(256, 128, 16, 2, 128, "iu8", 8, False)),
    ("ad_iu8_128x128_16w_k64", StagedV2Config(128, 128, 8, 2, 64, "iu8", 8, False)),
    ("ad_iu8_128x128_16w_k64_db", StagedV2Config(128, 128, 8, 2, 64, "iu8", 8, True)),
    ("ad_iu8_128x128_16w_k64_gn4", StagedV2Config(128, 128, 8, 2, 64, "iu8", 4, False)),
    ("ad_iu8_128x128_16w_k128", StagedV2Config(128, 128, 8, 2, 128, "iu8", 8, False)),
    ("ad_iu8_128x128_16w_4x4_k64", StagedV2Config(128, 128, 4, 4, 64, "iu8", 8, False)),
    ("ad_iu8_64x128_8w_k64", StagedV2Config(64, 128, 4, 2, 64, "iu8", 8, False)),
    # Large-M head-to-head A-direct iu4 comparison (packed UINT4 in LDS, 16.5 KiB)
    ("ad_iu4_128x128_16w_k128", StagedV2Config(128, 128, 8, 2, 128, "iu4", 8, False)),
    ("ad_iu4_256x128_32w_k128", StagedV2Config(256, 128, 16, 2, 128, "iu4", 8, False)),
    ("ad_iu4_64x128_16w_4x4_k128", StagedV2Config(64, 128, 4, 4, 128, "iu4", 8, False)),
    # Mid-M CU-matched BN=112 (60 WGs on N=6656 for o_proj / down_proj on 64 CUs)
    ("ad_iu8_32x112_4w_k64", StagedV2Config(32, 112, 2, 2, 64, "iu8", 4, False)),
    ("ad_iu8_64x112_8w_k64", StagedV2Config(64, 112, 4, 2, 64, "iu8", 4, False)),
    ("ad_iu8_128x112_16w_k64", StagedV2Config(128, 112, 8, 2, 64, "iu8", 4, False)),
    ("ad_iu8_128x112_8w_wn1_k64", StagedV2Config(128, 112, 8, 1, 64, "iu8", 4, False)),
    # Mid-M CU-matched BN=144 (61 WGs on N=8704 for qkv_proj on 64 CUs)
    ("ad_iu8_32x144_6w_k64", StagedV2Config(32, 144, 2, 3, 64, "iu8", 4, False)),
    ("ad_iu8_64x144_12w_k64", StagedV2Config(64, 144, 4, 3, 64, "iu8", 4, False)),
    ("ad_iu8_96x144_18w_k64", StagedV2Config(96, 144, 6, 3, 64, "iu8", 4, False)),
    ("ad_iu8_128x144_24w_k64", StagedV2Config(128, 144, 8, 3, 64, "iu8", 4, False)),
    ("ad_iu8_192x144_18w_k64_db", StagedV2Config(192, 144, 6, 3, 64, "iu8", 4, True)),
    ("ad_iu4_96x144_18w_k128", StagedV2Config(96, 144, 6, 3, 128, "iu4", 4, False)),
)


def pick_staged_v2(rows: int, n: int, k: int) -> StagedV2Config:
    """Select a zero-scratch, A-direct W4A8 tile for `(rows, n, k)` on R9700."""
    gn = 8 if k <= 8192 else 4
    # Mid-M (M <= 128, c8/c16): CU-matched BN so WGs ~= 60 on R9700's 64 CUs.
    if rows <= 128:
        if 4096 < n <= 7168:
            # N=6656 (o_proj, down_proj): ceil(6656 / 112) = 60 WGs.
            if rows <= 32:
                return StagedV2Config(32, 112, 2, 2, 64, "iu8", 4, False)
            if rows <= 64:
                return StagedV2Config(64, 112, 4, 2, 64, "iu8", 4, False)
            return StagedV2Config(128, 112, 8, 2, 64, "iu8", 4, False)
        if 7168 < n <= 9216:
            # N=8704 (qkv_proj): ceil(8704 / 144) = 61 WGs.
            if rows <= 32:
                return StagedV2Config(32, 144, 2, 3, 64, "iu8", 4, False)
            if rows <= 64:
                return StagedV2Config(64, 144, 4, 3, 64, "iu8", 4, False)
            if rows <= 96:
                return StagedV2Config(96, 144, 6, 3, 64, "iu8", 4, False)
            return StagedV2Config(128, 144, 8, 3, 64, "iu8", 4, False)
        if rows <= 64:
            return StagedV2Config(64, 128, 4, 2, 64, "iu8", gn, False)
        return StagedV2Config(128, 128, 8, 2, 64, "iu8", gn, False)
    # Large-M prefill (M > 128): high weight-reuse A-direct tiles.
    if rows >= 512 and n >= 16384:
        return StagedV2Config(256, 128, 8, 2, 64, "iu8", gn, True)
    return StagedV2Config(128, 128, 8, 2, 64, "iu8", gn, False)


_R9700_MEASURED_TILES = {
    (8704, 6656): {
        48: 'ad_iu8_32x144_6w_k64',
        64: 'ad_iu8_64x128_8w_k64',
        96: None,
        128: None,
        512: None,
        1024: None,
        2048: None,
    },
    (6656, 4096): {
        96: 'ad_iu4_96x144_18w_k128',
        128: 'ad_iu8_128x128_16w_k128',
        512: None,
        1024: 'ad_iu8_128x128_16w_k64',
        2048: 'ad_iu8_128x128_16w_k64_gn4',
    },
    (39936, 6656): {
        96: 'ad_iu4_96x144_18w_k128',
        128: 'ad_iu8_128x128_16w_k64',
        256: 'ad_iu8_128x128_16w_k64',
        512: 'ad_iu8_128x128_16w_k64_gn4',
        1024: 'ad_iu8_256x128_16w_k64_db',
        2048: 'ad_iu8_128x128_16w_k64',
    },
    (6656, 19968): {
        96: 'ad_iu4_96x144_18w_k128',
        512: 'ad_iu8_128x128_16w_k64_gn4',
        1024: 'ad_iu8_128x128_16w_k64',
        2048: 'ad_iu8_128x128_16w_k64_gn4',
    },
}
# TP2 sharded widths use the measured default tiles. QKV also lost at M=128.
_TP2_FIRST_K3_ROW = {
    (4352, 6656): 512,
    (6656, 2048): 128,
    (19968, 6656): 128,
    (6656, 9984): 128,
    (101024, 6656): 128,
}
_STAGED_V2_BY_NAME = dict(STAGED_V2_SWEEP_CONFIGS)


def _r9700_measured_tile(rows: int, n: int, k: int) -> StagedV2Config | None:
    """Use cold-ring winners on measured decode rows and large prefill buckets."""
    tp2_minimum = _TP2_FIRST_K3_ROW.get((n, k))
    if tp2_minimum is not None:
        # The TP2 gate-up 1024-row band regressed in the cold silicon retest.
        if (n, k) == (19968, 6656) and 768 <= rows < 1536:
            return None
        return pick_staged_v2(rows, n, k) if rows >= tp2_minimum else None
    if rows >= 1536:
        bucket = 2048
    elif rows >= 768:
        bucket = 1024
    elif rows >= 512:
        bucket = 512
    else:
        bucket = rows
    tiles = _R9700_MEASURED_TILES.get((n, k), {})
    if bucket not in tiles:
        return None
    name = tiles[bucket]
    if name is None:
        return pick_staged_v2(bucket, n, k)
    return _STAGED_V2_BY_NAME[name]


@functools.cache
def _build_staged_v2(K: int, cfg: StagedV2Config):
    """Zero-scratch A-direct (weights-only LDS) W4A8 GEMM for RDNA 4 (gfx1201).

    Design inspired by TensorFold's Apache-2.0 RDNA 4 A-direct prefill and
    CU-matched tiling kernels (weights-only double-buffered LDS, A/B-swapped
    `v_wmma_i32_16x16x16_iu8`, `mbcnt_lo` lane re-materialization, and
    `BN=112`/`144` exact-CU-fill tiles), implemented natively in FlyDSL for
    vLLM's exact `GROUP=256` `pack()` layout and segmented FP32 reduction order
    with zero weight repacking and bit-exact parity (`diff_elems == 0`).

    Key microarchitectural properties:
    - Activations (`qx`) stream directly from global/L1 into wave registers
      (`buffer_load_b64` ping-pong for `iu8`, `buffer_load_b128` for `iu4`);
      ONLY weights (and 4*BN bytes of per-group `ws`/`off`) occupy LDS
      (`14.4-19.0 KiB` for `k_stage=64`, eliminating `_build_staged`'s 64 KiB
      LDS cap and 256-VGPR / 664-B scratch spill).
    - A/B-swapped WMMA (`wmma(W, X, acc)`) maps each lane to 1 row x 8
      contiguous outputs: `sx` requires only `TM` scalar loads per group,
      `ws`/`off` load in vectorized 128-bit LDS chunks (`v_fma_mix_f32`), and
      the epilogue writes coalesced 16-byte `global_store_b128` (8 BF16s).
    - 512-byte-strided (`stride64`) LDS panel layout + unconditional clamped
      weight prefetch keep `wfetch` at the tail of `gfx1201`'s `loadcnt` FIFO
      (`s_wait_loadcnt >= 1` across WMMAs and dequant) with 0 spills and
      <=119 VGPRs (`12` w/SIMD) on `128x128`/`256x128_32w`/`128x112` and
      <=94 VGPRs (`16` w/SIMD) on `96x144`/`128x144`.
    """
    bm, bn = cfg.bm, cfg.bn
    waves_m, waves_n = cfg.waves_m, cfg.waves_n
    k_stage, mode, group_n = cfg.k_stage, cfg.mode, cfg.group_n
    db_b, hint = cfg.db_b, cfg.hint

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BN_TILES = bn // 16
    assert bn % 16 == 0 and bm % (16 * waves_m) == 0
    TM = bm // (16 * waves_m)
    TN = (BN_TILES + waves_n - 1) // waves_n
    EVEN_WN = BN_TILES % waves_n == 0
    assert bn <= THREADS

    IS_IU8 = mode == "iu8"
    assert mode in ("iu8", "iu4") and k_stage in (64, 128)
    K_UNIT = 32 if IS_IU8 else 64
    STAGES_PER_G = GROUP // k_stage
    K_STEPS = k_stage // K_UNIT
    assert STAGES_PER_G >= 2 and STAGES_PER_G % 2 == 0

    B_UNITS = K_STEPS * BN_TILES
    # 128 dwords (512 bytes) per [k_step, tile] panel in both modes:
    # - iu8: t=0 at [0..63] (lane*2), t=1 at [64..127] (64 + lane*2) -> every
    #   (k_step, tile) and p0/p1 offset is a multiple of 512 B (stride64).
    # - iu4: [k64, tile, lane] of v4i32 (128 dwords -> ds_load_b128).
    STAGE_DW = B_UNITS * 128
    B_PER_WAVE = (B_UNITS + WAVES - 1) // WAVES
    B_EXACT = B_UNITS == B_PER_WAVE * WAVES
    DW_PER_UNIT = 2 if IS_IU8 else 4
    HOLD_DW = B_PER_WAVE * DW_PER_UNIT
    CELLS = TM * TN * 8
    F_WAVES = (bn + 31) // 32
    F_EXACT = bn % 32 == 0

    @fx.struct
    class Smem:
        p0: fx.Array[fx.Int32, STAGE_DW, 16]
        p1: fx.Array[fx.Int32, STAGE_DW, 16]
        ws: fx.Array[fx.Float16, bn, 16]
        off: fx.Array[fx.Float16, bn, 16]

    kname = (
        f"glimmer_w4a8_v2_{mode}_k{K}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_{'db' if db_b else 'sb'}_h{hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def glimmer_int4_w4a8_staged_v2(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        panels = (lds.p0.ptr, lds.p1.ptr)
        ws_ptr, off_ptr = lds.ws.ptr, lds.off.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid // 32)
        lane = tid % 32
        pos, half = lane % 16, lane // 16

        pid = _uniform(fx.block_idx.x)
        if const_expr(group_n > 1):
            strip_size = _uniform(grid_m * group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * group_n)
            rem_n_blk = _uniform(grid_n - first_n)
            gsz_n = _uniform(
                (rem_n_blk < group_n).select(rem_n_blk, fx.Int32(group_n))
            )
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)
        else:
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * bm)
        tile0 = _uniform(n_block * BN_TILES)
        n_tiles = _uniform(n // 16)
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)
        band0 = _uniform(wm * TM)
        wtile0 = _uniform(wn * TN)

        def clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def clamp_t(t):
            return (t < n_tiles).select(t, fx.Int32(0))

        # Direct global offsets for activations A (qx). sx and ws/off offsets
        # are computed lazily once per K=256 group to keep VGPRs minimal.
        x_voffs = []
        for b in range_constexpr(TM):
            r = clamp_m(row0 + (band0 + b) * 16 + pos)
            x_voffs.append(r * K + half * 16)

        # Weight staging offsets (weights-only in LDS).
        w_voffs, w_lds_offs = [], []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave * B_PER_WAVE + c) if const_expr(B_PER_WAVE > 1) else wave
            u_safe = _uniform((u < B_UNITS).select(u, fx.Int32(0)))
            u_k = _uniform(u_safe // BN_TILES)
            u_t = _uniform(u_safe % BN_TILES)
            t = clamp_t(tile0 + u_t)
            blk = u_k if const_expr(IS_IU8) else u_k * 2
            w_voffs.append(_code_offset(t, K, blk, pos) + half * 8)
            if const_expr(IS_IU8):
                w_lds_offs.append(u_safe * 128 + lane * 2)
            else:
                w_lds_offs.append(u_safe * 128 + lane * 4)

        if const_expr(IS_IU8):
            w_rd_base_t0 = wtile0 * 128 + lane * 2
            w_rd_base_t1 = w_rd_base_t0 + 64
        else:
            w_rd_base = wtile0 * 128 + lane * 4

        f_wave_ok = wave < F_WAVES
        hold = fx.make_rmem_tensor(HOLD_DW, fx.Int32)

        def _wfetch_unit(hold, idx: int, b_soff):
            v0 = _load(wp, w_voffs[idx], width=2, hint=hint, soffset=b_soff)
            if const_expr(IS_IU8):
                hold[idx * 2 + 0] = v0[0]
                hold[idx * 2 + 1] = v0[1]
            else:
                v1 = _load(wp, w_voffs[idx] + 512, width=2, hint=hint, soffset=b_soff)
                hold[idx * 4 + 0] = v0[0]
                hold[idx * 4 + 1] = v0[1]
                hold[idx * 4 + 2] = v1[0]
                hold[idx * 4 + 3] = v1[1]

        def wfetch(hold, g, s_idx: int):
            b_soff = _uniform(
                g * _CODE_BYTES + s_idx * (K_STEPS * (512 if IS_IU8 else 1024))
            )
            for c in range_constexpr(B_PER_WAVE):
                if const_expr(B_EXACT):
                    _wfetch_unit(hold, c, b_soff)
                else:
                    u = (
                        _uniform(wave * B_PER_WAVE + c)
                        if const_expr(B_PER_WAVE > 1)
                        else wave
                    )
                    if u < B_UNITS:
                        _wfetch_unit(hold, c, b_soff)

        def wstore(hold, buf_idx: int):
            p = panels[buf_idx]
            for c in range_constexpr(B_PER_WAVE):
                if const_expr(IS_IU8):
                    w0 = fx.Int32(hold[c * 2 + 0])
                    w1 = fx.Int32(hold[c * 2 + 1])
                    v_t0 = fx.Vector.from_elements(
                        [w0 & _LOW, (w0 >> 4) & _LOW], fx.Int32
                    )
                    v_t1 = fx.Vector.from_elements(
                        [w1 & _LOW, (w1 >> 4) & _LOW], fx.Int32
                    )
                    if const_expr(B_EXACT):
                        fx.ptr_store(v_t0, p + w_lds_offs[c])
                        fx.ptr_store(v_t1, p + (w_lds_offs[c] + 64))
                    else:
                        u = (
                            _uniform(wave * B_PER_WAVE + c)
                            if const_expr(B_PER_WAVE > 1)
                            else wave
                        )
                        if u < B_UNITS:
                            fx.ptr_store(v_t0, p + w_lds_offs[c])
                            fx.ptr_store(v_t1, p + (w_lds_offs[c] + 64))
                else:
                    words = [fx.Int32(hold[c * 4 + i]) for i in range_constexpr(4)]
                    vec = fx.Vector.from_elements(words, fx.Int32)
                    if const_expr(B_EXACT):
                        fx.ptr_store(vec, p + w_lds_offs[c])
                    else:
                        u = (
                            _uniform(wave * B_PER_WAVE + c)
                            if const_expr(B_PER_WAVE > 1)
                            else wave
                        )
                        if u < B_UNITS:
                            fx.ptr_store(vec, p + w_lds_offs[c])

        v2i32 = fx.Vector.make_type(2, fx.Int32)
        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        def _load_factors_raw(g):
            ws_raw = fx.Float16(0.0)
            off_raw = fx.Float16(0.0)
            f_tid = wave * 32 + _lane_id()
            f_ok = (f_tid < bn) if const_expr(not F_EXACT) else f_wave_ok
            f_tid0 = f_ok.select(f_tid, fx.Int32(0))
            f_tile = clamp_t(tile0 + f_tid0 // 16)
            f_voff = _factor_offset(f_tile, G, f_tid0 % 16)
            f_soff = _uniform(g * _FACTOR_BYTES)
            if f_ok:
                ws_raw = _load_f16_raw(fp, f_voff, f_soff)
                off_raw = _load_f16_raw(zp, f_voff, f_soff)
            return ws_raw, off_raw

        def _store_factors_lds(ws_raw, off_raw):
            f_tid = wave * 32 + _lane_id()
            f_ok = (f_tid < bn) if const_expr(not F_EXACT) else f_wave_ok
            if f_ok:
                fx.ptr_store(ws_raw, ws_ptr + f_tid)
                fx.ptr_store(off_raw, off_ptr + f_tid)

        def _load_sx_raw(g):
            sx_pos = _lane_id() % 16
            sx_soff = _uniform(g * 4)
            return [
                _load(
                    sp,
                    clamp_m(row0 + (band0 + b) * 16 + sx_pos) * (G * 4),
                    width=1,
                    soffset=sx_soff,
                )
                for b in range_constexpr(TM)
            ]

        def _issue_wfetch_next(hold, g, g_nxt, s_idx: int):
            if const_expr(s_idx + 2 < STAGES_PER_G):
                wfetch(hold, g, s_idx + 2)
            elif const_expr(s_idx + 2 == STAGES_PER_G):
                wfetch(hold, g_nxt, 0)
            else:
                wfetch(hold, g_nxt, 1)

        def _load_x_k_iu8(g, s_idx: int, k: int):
            # Two independent v2i32 loads (t=0, t=1) so t=0's 2*TM VGPRs are
            # reclaimed immediately after t=0 WMMAs before next K=32 prefetch.
            soff0 = _uniform(g * GROUP + s_idx * k_stage + k * 32)
            soff1 = _uniform(g * GROUP + s_idx * k_stage + k * 32 + 8)
            x_t0 = [
                _load(xp, x_voffs[b], width=2, soffset=soff0)
                for b in range_constexpr(TM)
            ]
            x_t1 = [
                _load(xp, x_voffs[b], width=2, soffset=soff1)
                for b in range_constexpr(TM)
            ]
            return x_t0, x_t1

        def _load_b_one_iu8(p, rd_base, k_off: int, j: int, t: int):
            if const_expr(EVEN_WN or j < TN - 1):
                return fx.ptr_load(p + (rd_base + k_off + j * 128), result_type=v2i32)
            tl = _uniform(wtile0 + j)
            tl_s = _uniform((tl < BN_TILES).select(tl, fx.Int32(0)))
            return fx.ptr_load(
                p + (tl_s * 128 + lane * 2 + (k_off + (64 if t else 0))),
                result_type=v2i32,
            )

        def _wmma_pair_iu8(b_pair, x_slice, j0: int, count: int, acc):
            for b in range_constexpr(TM):
                xv = x_slice[b]
                x2 = [fx.Int32(xv[0]), fx.Int32(xv[1])]
                for ji in range_constexpr(count):
                    j = j0 + ji
                    c = b * TN + j
                    bv = b_pair[ji]
                    acc[c] = _wmma_iu8(
                        [fx.Int32(bv[0]), fx.Int32(bv[1])], x2, acc[c], False, True
                    )
            return acc

        def _wmma_t_slice_iu8(p, x_slice, k_off: int, t: int, acc):
            rd_base = w_rd_base_t0 if const_expr(t == 0) else w_rd_base_t1
            if const_expr(db_b and TN >= 3):
                b_cur = [
                    _load_b_one_iu8(p, rd_base, k_off, j, t)
                    for j in range_constexpr(0, min(2, TN))
                ]
                for j0 in range_constexpr(0, TN, 2):
                    j_end = min(j0 + 2, TN)
                    b_nxt = None
                    if const_expr(j0 + 2 < TN):
                        b_nxt = [
                            _load_b_one_iu8(p, rd_base, k_off, j, t)
                            for j in range_constexpr(j0 + 2, min(j0 + 4, TN))
                        ]
                    acc = _wmma_pair_iu8(b_cur, x_slice, j0, j_end - j0, acc)
                    fx.rocdl.sched_barrier(0)
                    if const_expr(j0 + 2 < TN):
                        b_cur = b_nxt
            else:
                for j0 in range_constexpr(0, TN, 2):
                    j_end = min(j0 + 2, TN)
                    b_pair = [
                        _load_b_one_iu8(p, rd_base, k_off, j, t)
                        for j in range_constexpr(j0, j_end)
                    ]
                    acc = _wmma_pair_iu8(b_pair, x_slice, j0, j_end - j0, acc)
                    fx.rocdl.sched_barrier(0)
            return acc

        def run_stage_iu8(hold, g, g_nxt, s_idx: int, cur_buf: int, nxt_buf: int, acc):
            p = panels[cur_buf]
            is_first = s_idx == 0
            is_last = s_idx == STAGES_PER_G - 1

            # Commit older wfetch(st+1) -> p[nxt_buf] first so unpacked VGPRs
            # die before rx / wfetch(st+2) allocate.
            wstore(hold, nxt_buf)

            rx_t0, rx_t1 = _load_x_k_iu8(g, s_idx, 0)
            ws_raw, off_raw = (
                _load_factors_raw(g)
                if const_expr(is_first)
                else (fx.Float16(0.0), fx.Float16(0.0))
            )

            fx.rocdl.sched_barrier(0)
            sx_raw = None

            for k in range_constexpr(K_STEPS):
                k_off = k * BN_TILES * 128
                acc = _wmma_t_slice_iu8(p, rx_t0, k_off, 0, acc)

                nxt_t0, nxt_t1 = None, None
                if const_expr(k + 1 < K_STEPS):
                    nxt_t0, nxt_t1 = _load_x_k_iu8(g, s_idx, k + 1)
                if const_expr(k == K_STEPS - 2):
                    if const_expr(is_last):
                        sx_raw = _load_sx_raw(g)
                    _issue_wfetch_next(hold, g, g_nxt, s_idx)
                    fx.rocdl.sched_barrier(0)

                acc = _wmma_t_slice_iu8(p, rx_t1, k_off, 1, acc)
                if const_expr(k + 1 < K_STEPS):
                    rx_t0, rx_t1 = nxt_t0, nxt_t1

            if const_expr(is_first):
                _store_factors_lds(ws_raw, off_raw)
            return acc, sx_raw

        def load_x_stage_iu4(g, s_idx: int):
            rx = []
            for k in range_constexpr(K_STEPS):
                s0 = _uniform(g * GROUP + s_idx * k_stage + k * 64)
                s1 = _uniform(g * GROUP + s_idx * k_stage + k * 64 + 32)
                r0 = [
                    _load(xp, x_voffs[b], width=4, soffset=s0)
                    for b in range_constexpr(TM)
                ]
                r1 = [
                    _load(xp, x_voffs[b], width=4, soffset=s1)
                    for b in range_constexpr(TM)
                ]
                rx.append((r0, r1))
            return rx

        def compute_iu4(buf_idx: int, rx, acc_hi, acc_lo):
            p = panels[buf_idx]
            for k in range_constexpr(K_STEPS):
                k_off = k * BN_TILES * 128
                r0, r1 = rx[k]
                p0 = [
                    _nibbles([fx.Int32(r0[b][i]) for i in range_constexpr(4)])
                    for b in range_constexpr(TM)
                ]
                p1 = [
                    _nibbles([fx.Int32(r1[b][i]) for i in range_constexpr(4)])
                    for b in range_constexpr(TM)
                ]
                for j in range_constexpr(TN):
                    if const_expr(EVEN_WN or j < TN - 1):
                        bw = fx.ptr_load(
                            p + (w_rd_base + k_off + j * 128), result_type=v4i32
                        )
                    else:
                        tl = _uniform(wtile0 + j)
                        tl_s = _uniform((tl < BN_TILES).select(tl, fx.Int32(0)))
                        bw = fx.ptr_load(
                            p + (tl_s * 128 + lane * 4 + k_off), result_type=v4i32
                        )
                    b0 = [fx.Int32(bw[0]), fx.Int32(bw[1])]
                    b1 = [fx.Int32(bw[2]), fx.Int32(bw[3])]
                    for b in range_constexpr(TM):
                        c = b * TN + j
                        acc_hi[c] = _wmma_iu4(b0, p0[b][0], acc_hi[c], False, True)
                        acc_lo[c] = _wmma_iu4(b0, p0[b][1], acc_lo[c], False, False)
                        acc_hi[c] = _wmma_iu4(b1, p1[b][0], acc_hi[c], False, True)
                        acc_lo[c] = _wmma_iu4(b1, p1[b][1], acc_lo[c], False, False)
                    fx.rocdl.sched_barrier(0)
            return acc_hi, acc_lo

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        total.fill(0)

        # Prologue: fill p0 with (g=0, s=0), then prefetch (g=0, s=1) into hold.
        wfetch(hold, fx.Int32(0), 0)
        wstore(hold, 0)
        _barrier()
        wfetch(hold, fx.Int32(0), 1)

        for seg in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g = _uniform(seg * SEG + step)
                # Clamped next-group index keeps wfetch 100% unconditional so
                # LLVM keeps loadcnt >= 1 across WMMAs and dequant.
                g_nxt = _uniform((g + 1 < G).select(g + 1, fx.Int32(0)))
                if const_expr(IS_IU8):
                    acc = [zero_v8] * (TM * TN)
                else:
                    acc_hi = [zero_v8] * (TM * TN)
                    acc_lo = [zero_v8] * (TM * TN)

                for s_idx in range_constexpr(STAGES_PER_G):
                    cur_buf = s_idx % 2
                    nxt_buf = 1 - cur_buf
                    is_first = s_idx == 0
                    is_last = s_idx == STAGES_PER_G - 1

                    if const_expr(IS_IU8):
                        acc, sx_raw = run_stage_iu8(
                            hold, g, g_nxt, s_idx, cur_buf, nxt_buf, acc
                        )
                    else:
                        wstore(hold, nxt_buf)
                        rx = load_x_stage_iu4(g, s_idx)
                        ws_raw, off_raw = (
                            _load_factors_raw(g)
                            if const_expr(is_first)
                            else (fx.Float16(0.0), fx.Float16(0.0))
                        )
                        if const_expr(is_last):
                            sx_raw = _load_sx_raw(g)
                        _issue_wfetch_next(hold, g, g_nxt, s_idx)
                        fx.rocdl.sched_barrier(0)
                        acc_hi, acc_lo = compute_iu4(cur_buf, rx, acc_hi, acc_lo)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(is_first):
                            _store_factors_lds(ws_raw, off_raw)

                    # Exact per-group FP32 reduction in the last stage of group g.
                    if const_expr(is_last):
                        dq_half = _lane_id() // 16
                        f_rd_base = wtile0 * 16 + dq_half * 8
                        sx_f = [sx_raw[b].to(fx.Float32) for b in range_constexpr(TM)]
                        for j in range_constexpr(TN):
                            if const_expr(EVEN_WN or j < TN - 1):
                                f_base_j = f_rd_base + j * 16
                            else:
                                tl = _uniform(wtile0 + j)
                                tl_s = _uniform((tl < BN_TILES).select(tl, fx.Int32(0)))
                                f_base_j = tl_s * 16 + dq_half * 8
                            ws_v = [
                                _f16_to_f32(
                                    fx.ptr_load(
                                        ws_ptr + (f_base_j + i), result_type=fx.Float16
                                    )
                                )
                                for i in range_constexpr(8)
                            ]
                            off_v = [
                                _f16_to_f32(
                                    fx.ptr_load(
                                        off_ptr + (f_base_j + i), result_type=fx.Float16
                                    )
                                )
                                for i in range_constexpr(8)
                            ]
                            for b in range_constexpr(TM):
                                c = b * TN + j
                                s_b = sx_f[b]
                                for i in range_constexpr(8):
                                    if const_expr(IS_IU8):
                                        dot = fx.Int32(acc[c][i]).to(fx.Float32)
                                    else:
                                        dot = (
                                            (fx.Int32(acc_hi[c][i]) << 4)
                                            + fx.Int32(acc_lo[c][i])
                                        ).to(fx.Float32)
                                    val = _fma(off_v[i], s_b, dot)
                                    part[c * 8 + i] = _fma(
                                        ws_v[i], val, part[c * 8 + i]
                                    )
                            fx.rocdl.sched_barrier(0)
                    _barrier()

            for c in range_constexpr(CELLS):
                total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        # Coalesced 16-byte (8 BF16) epilogue stores; re-materialize lane via
        # mbcnt_lo so prologue row/half VGPRs do not cross the K-loop.
        ep_lane = _lane_id()
        ep_pos, ep_half = ep_lane % 16, ep_lane // 16
        n_i32 = fx.Int64(n // 2)
        for b in range_constexpr(TM):
            row = row0 + (band0 + b) * 16 + ep_pos
            if row < m:
                scale = fx.Float32(xs[row])
                row_off = fx.Int64(row) * n_i32
                for j in range_constexpr(TN):
                    tl = _uniform(wtile0 + j)
                    col0 = (tile0 + tl) * 16 + ep_half * 8
                    col_ok = (
                        (col0 < n)
                        if const_expr(EVEN_WN or j < TN - 1)
                        else ((tl < BN_TILES) & (col0 < n))
                    )
                    if col_ok:
                        c = b * TN + j
                        words = [
                            _bf16_pair(
                                fx.Float32(total[c * 8 + 2 * e]) * scale,
                                fx.Float32(total[c * 8 + 2 * e + 1]) * scale,
                            )
                            for e in range_constexpr(4)
                        ]
                        fx.ptr_store(
                            fx.Vector.from_elements(words, fx.Int32),
                            op + (row_off + fx.Int64(col0 // 2)),
                        )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_w4a8_staged_v2(
            qx, xs, sx, qw, ws, off, out, m, n, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n,), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


def _config(rows: int, n: int, k: int) -> tuple[int, ...]:
    """The schedule of a shape. Eight outcomes at most per K, so few compiles.

    One value stages through LDS with that many 16-output tiles per workgroup.
    Four values stream: rows per band, tiles per wave, waves that split K and
    the cache hint of the weight loads.
    """
    # Cold-ring winners reproduced in both gfx1201 measurement sessions.
    if (rows, n, k) == (32, 8704, 6656):
        return (8, 32, 1, 2, 0, False)
    if (rows, n, k) == (32, 6656, 4096):
        return (4, 32, 1, 2, 0, True)
    if (rows, n, k) == (32, 6656, 19968):
        return (8, 32, 1, 2, 0, False)
    if (rows, n, k) == (64, 8704, 6656):
        return (8, 32, 1, 2, 0, False)
    if (rows, n, k) == (64, 6656, 4096):
        return (8, 64, 2, 2, 1, True)
    if (
        envs.VLLM_ROCM_GLIMMER_INT4_RDNA4_LARGEM
        and n == 202048
        and k == 6656
        and 64 <= rows <= 2048
    ):
        return (8,)
    if rows > 16 and n % 64 == 0:
        return (8 if n % 128 == 0 else 4,)
    band = rows if rows <= 2 else 16
    # Small grids split K to fill the 128 SIMDs with several waves each.
    segments = k // GROUP // segment_groups(k // GROUP)
    return band, 2, segments if n <= 8704 else 1, 1


# Turn 10/11 cold-ring winners by TP2 local projection and dispatch band.
# Strictly TP2 M=16/32/64 only; TP1 and M>=128 stay on the baseline K3 path.
_TP2_M16_TILES = {
    (4352, 6656): {16: (1, 2, 1), 32: (1, 2, 1)},
    (19968, 6656): {16: (2, 2, 1), 32: (1, 1, 1)},
    (6656, 9984): {16: (1, 1, 1), 32: (1, 3, 1)},
    (101024, 6656): {32: (1, 1, 1)},
}


def w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    config: tuple[int, ...] | StagedV2Config | None = None,
    *,
    use_pinned_v3: bool = True,
) -> torch.Tensor:
    """Y = xs * sum_g ws * (qx . qw + off * sx), [M, N] in BF16.

    `config` overrides the schedule of `_config`.
    """
    m, k = qx.shape
    n = ws.shape[0]
    if config is not None and type(config).__name__ == "V3Config":
        from . import int4_rdna4_v3_flydsl

        return int4_rdna4_v3_flydsl.w4a8_v3(qx, xs, sx, qw, ws, off, config=config)
    if config is not None and not isinstance(config, (tuple, StagedV2Config)):
        if type(config).__name__ == "M16V4Config":
            from . import int4_rdna4_m16_v4_flydsl

            return int4_rdna4_m16_v4_flydsl.w4a8_m16_v4(
                qx, xs, sx, qw, ws, off, config=config
            )
        if type(config).__name__ == "C16PrefillV4Config":
            from . import int4_rdna4_c16_prefill_v4_flydsl

            return int4_rdna4_c16_prefill_v4_flydsl.w4a8_v4(
                qx, xs, sx, qw, ws, off, config=config
            )
        from . import int4_r9700_w4a8_v5_flydsl, int4_rdna4_v2_flydsl

        if isinstance(config, int4_r9700_w4a8_v5_flydsl.V5TileConfig):
            return int4_r9700_w4a8_v5_flydsl.w4a8_v5(
                qx, xs, sx, qw, ws, off, config=config
            )
        if isinstance(config, int4_rdna4_v2_flydsl.K3V2Config):
            return int4_rdna4_v2_flydsl.w4a8_k3v2(qx, xs, sx, qw, ws, off, config)
        if isinstance(config, int4_rdna4_v2_flydsl.PipelinedM16Config):
            return int4_rdna4_v2_flydsl.w4a8_pipelined_m16(
                qx, xs, sx, qw, ws, off, config
            )
    if config is None and envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_bw_midm_flydsl as bw_midm

        bw_cfg = bw_midm.pick_r9700_bw_midm_w4a8(m, n, k)
        if bw_cfg is not None:
            return bw_midm.r9700_bw_midm_w4a8(qx, xs, sx, qw, ws, off, config=bw_cfg)
    if config is None and envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_midm_flydsl as midm

        midm_cfg = midm.pick_r9700_midm_w4a8(m, n, k)
        if midm_cfg is not None:
            return midm.r9700_midm_w4a8(qx, xs, sx, qw, ws, off, config=midm_cfg)
    if config is None and envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B and on_gfx1201():
        from . import int4_r9700_largem_v6b_flydsl as v6b

        v6b_cfg = v6b.pick_r9700_largem_v6b_lin(m, n, k)
        if v6b_cfg is not None:
            return v6b.w4a8_largem_lin_v6b(qx, xs, sx, qw, ws, off, config=v6b_cfg)
    if config is None and envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6 and on_gfx1201():
        from . import int4_r9700_largem_gu_v6_flydsl as v6

        v6_cfg = v6.pick_largem_lin_v6_config(m, n, k)
        if v6_cfg is not None:
            return v6.w4a8_largem_lin_v6(qx, xs, sx, qw, ws, off, config=v6_cfg)
    if config is None and envs.VLLM_ROCM_GLIMMER_R9700_W4A8_V5 and on_gfx1201():
        from . import int4_r9700_w4a8_v5_flydsl as v5

        v5_cfg = v5.pick_w4a8_v5_config(m, n, k)
        if v5_cfg is not None:
            return v5.w4a8_v5(qx, xs, sx, qw, ws, off, config=v5_cfg)
    if config is None and on_gfx1201() and envs.VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2:
        from . import lmhead_w4a8_rdna_v2_flydsl as lmhead_v2

        if lmhead_v2.supports_lmhead_w4a8_v2(m, n, k):
            return lmhead_v2.lmhead_w4a8_v2(qx, xs, sx, qw, ws, off)
    if config is None and on_gfx1201():
        if envs.VLLM_ROCM_GLIMMER_RDNA4_W4A8_M16_V4 and 1 <= m <= 16:
            from . import int4_rdna4_m16_v4_flydsl as v4_m16

            v4_config = v4_m16.pick_m16_v4_config(m, n, k)
            if v4_config is not None:
                return v4_m16.w4a8_m16_v4(qx, xs, sx, qw, ws, off, config=v4_config)
        if envs.VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4 and m >= 33:
            from . import int4_rdna4_c16_prefill_v4_flydsl as v4_prefill

            v4_config = v4_prefill.pick_w4a8_v4_config(m, n, k)
            if v4_config is not None:
                return v4_prefill.w4a8_v4(qx, xs, sx, qw, ws, off, config=v4_config)
    if (
        use_pinned_v3
        and config is None
        and envs.VLLM_ROCM_GLIMMER_RDNA4_W4A8_V3
        and on_gfx1201()
    ):
        from . import int4_rdna4_v3_flydsl

        if envs.VLLM_ROCM_GLIMMER_INT4_TP:
            from .int4_rdna4_v3_tp2_winners import TP2_WINNERS

            measured = TP2_WINNERS.get((m, n, k)) if m >= 48 else None
            if measured is not None:
                return int4_rdna4_v3_flydsl.w4a8_v3(
                    qx, xs, sx, qw, ws, off, config=measured
                )
        else:
            pinned = int4_rdna4_v3_flydsl.pinned_v3_config(m, n, k)
            if pinned is not None:
                return int4_rdna4_v3_flydsl.w4a8_v3(
                    qx, xs, sx, qw, ws, off, config=pinned
                )
    if config is None and on_gfx1201() and envs.VLLM_ROCM_GLIMMER_INT4_TP:
        from . import int4_rdna4_v2_flydsl as fast

        if envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_M16 and 2 <= m <= 32:
            band = 16 if m <= 16 else 32
            tile = _TP2_M16_TILES.get((n, k), {}).get(band)
            if tile is not None:
                return fast.w4a8_pipelined_m16(
                    qx, xs, sx, qw, ws, off, fast.PipelinedM16Config(band, *tile)
                )
        if envs.VLLM_ROCM_GLIMMER_RDNA4_K3_V2 and 48 <= m <= 96:
            if (n, k) == (4352, 6656):
                config = fast.K3V2Config(64, 32, 2, 2, 256, 1, 4, 0)
            elif (n, k) == (101024, 6656):
                config = fast.K3V2Config(64, 64, 2, 2, 256, 1, 4, 0)
            if config is not None:
                return fast.w4a8_k3v2(qx, xs, sx, qw, ws, off, config)
    if config is None and envs.VLLM_ROCM_GLIMMER_RDNA4_FAST_LARGEM and on_gfx1201():
        config = _r9700_measured_tile(m, n, k)
    if config is None and envs.VLLM_ROCM_GLIMMER_INT4_RDNA4_HIP_LARGEM and on_gfx1201():
        from . import int4_rdna4_hip

        hip = int4_rdna4_hip.w4a8(qx, xs, sx, qw, ws, off, segment_groups(k // GROUP))
        if hip is not None:
            return hip
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    config = config or _config(m, n, k)
    stream = torch.cuda.current_stream()
    if isinstance(config, StagedV2Config):
        args_v2 = (
            qx.view(-1).view(torch.int32),
            xs,
            sx.view(-1),
            qw.view(-1).view(torch.int32),
            ws.view(-1),
            off.view(-1),
            out.view(-1).view(torch.int32),
            m,
            n,
        )
        _build_staged_v2(k, config)(
            *args_v2, -(-m // config.bm), -(-n // config.bn), stream
        )
        return out
    args = (
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        out.view(-1),
        m,
        n,
    )
    if len(config) in (1, 6):
        tiles, rows, bands, wave_tiles, hint, double_buffer = (
            (config[0], 64, 2, 2, 0, True) if len(config) == 1 else config
        )
        columns = 16 * tiles
        tail = n % columns != 0
        assert n % 16 == 0
        _build_staged(k, tiles, rows, bands, wave_tiles, hint, double_buffer, tail)(
            *args, -(-m // rows), -(-n // columns), stream
        )
    else:
        rows, tiles, waves, hint = config
        _build_stream(k, rows, tiles, waves, hint)(
            *args, n // (16 * tiles), -(-m // rows), stream
        )
    return out


def pack(
    op: str, packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-tile the checkpoint bytes once. Codes and factors keep their values.

    The layout is the one the RDNA 3 kernels use. Codes: [N / 32, K / 32, 32
    outputs, 16 bytes]. In each word the low nibbles hold K = 0..3 and the high
    nibbles K = 4..7, so masks alone line them up with INT8 activations.
    Factors: [N / 32, G, 32 outputs].
    """
    n, half = packed.shape
    codes = torch.empty_like(packed)
    # Large projections go through in pieces to bound the scratch memory.
    for i in range(0, n, 4096):
        b0, b1, b2, b3 = packed[i : i + 4096].unflatten(-1, (-1, 4)).unbind(-1)
        words = (
            (b0 & 15) | (b2 << 4),
            (b0 >> 4) | (b2 & 240),
            (b1 & 15) | (b3 << 4),
            (b1 >> 4) | (b3 & 240),
        )
        strips = torch.stack(words, dim=-1).view(-1, 32, half // 16, 16)
        codes[i : i + 4096] = strips.transpose(1, 2).reshape(-1, half)

    def tile(factor):
        return factor.view(n // 32, 32, -1).transpose(1, 2).reshape(n, -1)

    return codes, tile(scale), tile(offset)


def _bf16_operand(word, scale, offset):
    """Eight codes in the K order of the checkpoint, rounded after dequantizing."""
    i16 = ir.IntegerType.get_signless(16)
    vec16 = ir.VectorType.get([8], i16)
    values = []
    for j in range_constexpr(8):
        shift = (j % 4 * 2 + j // 4) * 4
        code = (word >> shift) & 15
        real = (code.to(fx.Float32) + offset) * scale
        values.append(real.to(fx.BFloat16))
    vector = fx.Vector.from_elements(values, fx.BFloat16).ir_value()
    return llvm.bitcast(vec16, vector)


@functools.cache
def _build_w4a16(k: int, gfx12: bool):
    groups = k // GROUP
    operand_width = 8 if gfx12 else 16
    intrinsic = f"llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v{operand_width}i16"

    @flyc.kernel
    def glimmer_int4_w4a16(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, wp, sp, zp = _buffers(x, qw, ws, off)
        op = fx.get_iter(out)
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        half, pos = lane // 16, lane % 16
        tile = fx.block_idx.x * 2 + wave
        row0 = fx.block_idx.y * 16
        row = row0 + pos
        x_base = (row < m).select(row, fx.Int32(0)) * k * 2
        w_base = _code_offset(tile, k, fx.Int32(0), pos)
        factor = _factor_offset(tile, groups, pos)
        vec8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        vec8f32 = ir.VectorType.get([8], ir.F32Type.get())
        acc = fx.make_rmem_tensor(8, fx.Float32)
        acc.fill(0)

        def bits16(left, right):
            vec16 = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
            mask = ir.DenseI32ArrayAttr.get(list(range(16)))
            return llvm.ShuffleVectorOp(vec16, left, right, mask).result

        for g in range(groups):
            scale = _load_f16(sp, factor + g * _FACTOR_BYTES)
            offset = _load_f16(zp, factor + g * _FACTOR_BYTES)
            for block in range(8):
                weights = _load(wp, w_base + g * _CODE_BYTES + block * 512)
                for step in range_constexpr(2):
                    x_at = x_base + (g * GROUP + block * 32 + step * 16) * 2
                    if const_expr(gfx12):
                        a = llvm.bitcast(
                            vec8i16, _load(xp, x_at + half * 16).ir_value()
                        )
                        word = fx.Int32(weights[step * 2 + half])
                        b = _bf16_operand(word, scale, offset)
                    else:
                        a_lo = llvm.bitcast(vec8i16, _load(xp, x_at).ir_value())
                        a_hi = llvm.bitcast(vec8i16, _load(xp, x_at + 16).ir_value())
                        a = bits16(a_lo, a_hi)
                        first = step * 2
                        b_lo = _bf16_operand(fx.Int32(weights[first]), scale, offset)
                        b_hi = _bf16_operand(
                            fx.Int32(weights[first + 1]), scale, offset
                        )
                        b = bits16(b_lo, b_hi)
                    old = fx.Vector.from_elements(
                        [fx.Float32(acc[e]) for e in range(8)], fx.Float32
                    )
                    value = llvm.call_intrinsic(
                        vec8f32,
                        intrinsic,
                        [a, b, old.ir_value()],
                        [],
                        [],
                    )
                    new = fx.Vector(value, shape=8, dtype=fx.Float32)
                    for e in range_constexpr(8):
                        acc[e] = new[e]

        col = tile * 16 + pos
        for e in range_constexpr(8):
            out_row = row0 + (half * 8 + e if const_expr(gfx12) else 2 * e + half)
            if out_row < m:
                value = fx.Float32(acc[e]).to(fx.BFloat16)
                fx.ptr_store(value, op + (out_row * n + col))

    @flyc.jit
    def launch(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_w4a16(x, qw, ws, off, out, m, n).launch(
            grid=(grid_n, grid_m), block=(64,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


# (N, K, M) silicon pins for gfx1201 TP1. Unlisted routes use the existing stack.
_DRAFTER_V3_TP1_PINS = {(6656, 4096, 1): {'depth': 2,
                   'family': 'm16',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 0,
                   'waves_m': 1,
                   'waves_n': 7},
 (39936, 6656, 1): {'depth': 3,
                    'family': 'm16',
                    'lds_cap_kb': 0,
                    'tm': 1,
                    'tn': 1,
                    'w_hint': 1,
                    'waves_m': 1,
                    'waves_n': 4}}


_DRAFTER_V3_TP1_RANGES = {(6144, 6656): [(1,
                 2,
                 {'depth': 3,
                  'family': 'm16',
                  'lds_cap_kb': 0,
                  'tm': 1,
                  'tn': 1,
                  'w_hint': 1,
                  'waves_m': 1,
                  'waves_n': 4}),
                (3,
                 16,
                 {'depth': 3,
                  'family': 'm16',
                  'lds_cap_kb': 0,
                  'tm': 1,
                  'tn': 1,
                  'w_hint': 1,
                  'waves_m': 1,
                  'waves_n': 4}),
                (17,
                 32,
                 {'depth': 2,
                  'family': 'm32',
                  'lds_cap_kb': 0,
                  'tm': 1,
                  'tn': 1,
                  'w_hint': 0,
                  'waves_m': 1,
                  'waves_n': 8}),
                (33,
                 96,
                 {'depth': 2,
                  'family': 'midm',
                  'lds_cap_kb': 0,
                  'tm': 2,
                  'tn': 1,
                  'w_hint': 1,
                  'waves_m': 2,
                  'waves_n': 4})],
 (6656, 4096): [(1,
                 2,
                 {'depth': 2,
                  'family': 'm16',
                  'lds_cap_kb': 0,
                  'tm': 1,
                  'tn': 1,
                  'w_hint': 0,
                  'waves_m': 1,
                  'waves_n': 7}),
                (3,
                 16,
                 {'depth': 2,
                  'family': 'm16',
                  'lds_cap_kb': 0,
                  'tm': 1,
                  'tn': 1,
                  'w_hint': 0,
                  'waves_m': 1,
                  'waves_n': 8}),
                (17,
                 32,
                 {'depth': 2,
                  'family': 'm32',
                  'lds_cap_kb': 0,
                  'tm': 1,
                  'tn': 1,
                  'w_hint': 0,
                  'waves_m': 1,
                  'waves_n': 4}),
                (33,
                 96,
                 {'depth': 2,
                  'family': 'midm',
                  'lds_cap_kb': 0,
                  'tm': 2,
                  'tn': 2,
                  'w_hint': 0,
                  'waves_m': 2,
                  'waves_n': 4})],
 (6656, 19968): [(3,
                  16,
                  {'depth': 3,
                   'family': 'm16',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 1,
                   'waves_m': 1,
                   'waves_n': 8}),
                 (17,
                  32,
                  {'depth': 2,
                   'family': 'm32',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 0,
                   'waves_m': 1,
                   'waves_n': 8}),
                 (33,
                  96,
                  {'depth': 2,
                   'family': 'midm',
                   'lds_cap_kb': 0,
                   'tm': 2,
                   'tn': 2,
                   'w_hint': 0,
                   'waves_m': 2,
                   'waves_n': 4})],
 (6656, 33280): [(17,
                  32,
                  {'depth': 2,
                   'family': 'm32',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 0,
                   'waves_m': 1,
                   'waves_n': 8}),
                 (33,
                  96,
                  {'depth': 2,
                   'family': 'midm',
                   'lds_cap_kb': 0,
                   'tm': 2,
                   'tn': 2,
                   'w_hint': 0,
                   'waves_m': 2,
                   'waves_n': 4})],
 (10240, 6656): [(1,
                  2,
                  {'depth': 3,
                   'family': 'm16',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 1,
                   'waves_m': 1,
                   'waves_n': 4}),
                 (3,
                  16,
                  {'depth': 3,
                   'family': 'm16',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 1,
                   'waves_m': 1,
                   'waves_n': 4}),
                 (17,
                  32,
                  {'depth': 2,
                   'family': 'm32',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 1,
                   'waves_m': 1,
                   'waves_n': 4}),
                 (33,
                  96,
                  {'depth': 2,
                   'family': 'midm',
                   'lds_cap_kb': 0,
                   'tm': 2,
                   'tn': 2,
                   'w_hint': 0,
                   'waves_m': 2,
                   'waves_n': 4})],
 (39936, 6656): [(1,
                  2,
                  {'depth': 3,
                   'family': 'm16',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 1,
                   'waves_m': 1,
                   'waves_n': 4}),
                 (3,
                  16,
                  {'depth': 2,
                   'family': 'm16',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 0,
                   'waves_m': 1,
                   'waves_n': 4}),
                 (17,
                  32,
                  {'depth': 2,
                   'family': 'm32',
                   'lds_cap_kb': 0,
                   'tm': 1,
                   'tn': 1,
                   'w_hint': 0,
                   'waves_m': 1,
                   'waves_n': 8})]}


_R9700_TP2_DRAFTER_V3_WINNERS = frozenset(
    {
        (1, 3072, 6656),
        (1, 5120, 6656),
        (1, 6656, 2048),
        (1, 19968, 6656),
        (16, 3072, 6656),
        (16, 5120, 6656),
        (16, 6656, 2048),
        (16, 6656, 9984),
        (16, 19968, 6656),
        (32, 5120, 6656),
        (32, 6656, 2048),
        (32, 6656, 9984),
        (32, 19968, 6656),
        (64, 3072, 6656),
        (64, 3328, 33280),
        (64, 5120, 6656),
        (64, 6656, 2048),
        (64, 6656, 9984),
        (64, 19968, 6656),
    }
)


def w4a16(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    gfx12: bool = True,
) -> torch.Tensor:
    """Multiply BF16 activations by checkpoint weights dequantized to BF16."""
    m, k = x.shape
    n = ws.shape[0]
    if gfx12 and envs.VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4 and on_gfx1201():
        from . import int4_rdna_drafter_w4a16_v4_flydsl as v4

        cfg = v4.select(m, n, k, fused=False)
        if cfg is not None:
            return v4.project(x, qw, ws, off, cfg)
    if envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3 and m > 0:
        from . import int4_rdna_drafter_w4a16_v3_flydsl as w4a16_v3

        if envs.VLLM_ROCM_GLIMMER_INT4_TP:
            if (m, n, k) in _R9700_TP2_DRAFTER_V3_WINNERS:
                return w4a16_v3.w4a16_drafter_v3(
                    x,
                    qw,
                    ws,
                    off,
                    is_gfx12=gfx12,
                    centered=False,
                    is_strix=False,
                )
        else:
            pinned = None
            for low, high, candidate in _DRAFTER_V3_TP1_RANGES.get((n, k), ()):
                if low <= m <= high:
                    pinned = candidate
                    break
            if pinned is None:
                pinned = _DRAFTER_V3_TP1_PINS.get((n, k, m))
            if pinned is not None:
                config = w4a16_v3.DrafterW4A16V3Config(**pinned) if pinned else None
                return w4a16_v3.w4a16_drafter_v3(
                    x,
                    qw,
                    ws,
                    off,
                    is_gfx12=gfx12,
                    centered=False,
                    is_strix=False,
                    config=config,
                )
    if envs.VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16 and 0 < m <= 32:
        from . import int4_rdna_w4a16_flydsl as w4a16_fly

        return w4a16_fly.w4a16_onepass(
            x,
            qw,
            ws,
            off,
            is_gfx12=gfx12,
            centered=False,
            is_strix=False,
        )
    if envs.VLLM_ROCM_GLIMMER_DRAFTER_LARGEM and on_gfx1201():
        from . import int4_rdna4_hip

        hip = int4_rdna4_hip.w4a16(x, qw, ws, off)
        if hip is not None:
            return hip
    out = x.new_empty((m, n))
    if m == 0:
        return out
    x = x.contiguous().view(-1)
    if x.storage_offset() % 8:
        x = x.clone()
    _build_w4a16(k, gfx12)(
        x,
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        out.view(-1),
        m,
        n,
        n // 32,
        (m + 15) // 16,
        torch.cuda.current_stream(),
    )
    return out


@functools.cache
def _build_stream_swiglu(
    K: int,
    rows: int,
    waves_n: int,
    hint: int,
    single_round: bool = False,
):
    """Fused RDNA4 W4A8 stream gate+up matmul + exact BF16 SwiGLU + tile peak.

    Each wave pairs gate 16-col tile `out_tile16` with up tile
    `half_tiles16 + out_tile16` using the exact existing `pack()` layout and
    `SEG = segment_groups(K // 256)` FP32 reduction order (`diff_bytes == 0`).

    Pipelines loads at the 64-column sub-step (`s = 0..3`) granularity instead
    of buffering an entire 256-column group in registers, cutting peak VGPRs
    from 228-242 down to < 128 (2x wave occupancy on gfx1201, 0 spills).
    """
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    DOT = rows < 16
    BANDS = 1 if DOT else rows // 16
    ROWS_LANE = rows if DOT else 8
    THREADS = 32 * waves_n

    @flyc.kernel
    def glimmer_int4_w4a8_stream_swiglu(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        f32_ty = ir.F32Type.get()
        bf16_ty = ir.BF16Type.get()
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pp = fx.get_iter(peaks)
        shared = fx.SharedAllocator()
        if const_expr(waves_n > 1):
            peak_ptr, peak_lds = _lds(shared, waves_n * rows, fx.Float32)
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        pos, half = lane % 16, lane // 16
        half_n = n // 2
        half_tiles16 = n // 32
        out_tile16 = fx.block_idx.x * waves_n + wave
        tile_ok = out_tile16 < half_tiles16
        out_tile16_safe = tile_ok.select(out_tile16, half_tiles16 - 1)
        row0 = fx.block_idx.y * rows

        def clamp(row):
            return (row < m).select(row, fx.Int32(0))

        if const_expr(DOT):
            x_rows = [clamp(row0 + i) for i in range(ROWS_LANE)]
        else:
            x_rows = [clamp(row0 + b * 16 + pos) for b in range(BANDS)]
        x_base = [r * K + half * 32 for r in x_rows]
        pair_tiles = (out_tile16_safe, out_tile16_safe + half_tiles16)
        w_base = [_code_offset(t, K, half, pos) for t in pair_tiles]
        f_base = [_factor_offset(t, G, pos) for t in pair_tiles]

        # Prefetch only the HBM-bound weights (8 VGPRs = 4 gate + 4 up per
        # 64-col sub-step); activations are tiny ([<=16, K], L1/L2 hot) and
        # loaded on demand inside the runtime sub_i loop, keeping peak VGPRs
        # well below 128 for 12+ waves/SIMD on gfx1201 with zero spills.
        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        def fetch_w(g, sub_i):
            w_off = g * _CODE_BYTES + sub_i * 1024
            wg = _load(wp, w_base[0] + w_off, 4, hint)
            wu = _load(wp, w_base[1] + w_off, 4, hint)
            for j in range_constexpr(4):
                w_buf[j] = wg[j]
                w_buf[4 + j] = wu[j]

        CELLS = BANDS * 2 * ROWS_LANE
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        total.fill(0)
        g_hi_r = fx.make_rmem_tensor(BANDS * ROWS_LANE, fx.Int32)
        u_hi_r = fx.make_rmem_tensor(BANDS * ROWS_LANE, fx.Int32)
        if const_expr(not DOT):
            g_lo_r = fx.make_rmem_tensor(BANDS * ROWS_LANE, fx.Int32)
            u_lo_r = fx.make_rmem_tensor(BANDS * ROWS_LANE, fx.Int32)
        # Keep loads and compute interleaved per 64-col sub-step so LLVM does
        # not hoist all 4 sub-steps' loads into 100+ VGPRs simultaneously.
        fetch_w(fx.Int32(0), fx.Int32(0))
        for seg in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g = seg * SEG + step
                g_hi_r.fill(0)
                u_hi_r.fill(0)
                if const_expr(not DOT):
                    g_lo_r.fill(0)
                    u_lo_r.fill(0)

                for sub_i in range(4):
                    w_cur = [fx.Int32(w_buf[i]) for i in range(8)]
                    x_off = g * GROUP + sub_i * 64
                    if const_expr(not DOT):
                        xs_vecs = [
                            _load(xp, base + x_off + t * 16)
                            for base in x_base
                            for t in range(2)
                        ]
                    if sub_i < 3:
                        fetch_w(g, sub_i + 1)
                    else:
                        if g + 1 < G:
                            fetch_w(g + 1, fx.Int32(0))
                    fx.rocdl.sched_barrier(0)

                    if const_expr(DOT):
                        for r in range_constexpr(ROWS_LANE):
                            ag = fx.Int32(g_hi_r[r])
                            au = fx.Int32(u_hi_r[r])
                            v0 = _load(xp, x_base[r] + x_off)
                            v1 = _load(xp, x_base[r] + x_off + 16)
                            for i in range_constexpr(2):
                                x0 = fx.Int32(v0[2 * i])
                                x1 = fx.Int32(v0[2 * i + 1])
                                wg_w = w_cur[i]
                                wu_w = w_cur[4 + i]
                                ag = _dot4(x0, wg_w & _LOW, ag)
                                ag = _dot4(x1, (wg_w >> 4) & _LOW, ag)
                                au = _dot4(x0, wu_w & _LOW, au)
                                au = _dot4(x1, (wu_w >> 4) & _LOW, au)
                            for i in range_constexpr(2):
                                x0 = fx.Int32(v1[2 * i])
                                x1 = fx.Int32(v1[2 * i + 1])
                                wg_w = w_cur[2 + i]
                                wu_w = w_cur[6 + i]
                                ag = _dot4(x0, wg_w & _LOW, ag)
                                ag = _dot4(x1, (wg_w >> 4) & _LOW, ag)
                                au = _dot4(x0, wu_w & _LOW, au)
                                au = _dot4(x1, (wu_w >> 4) & _LOW, au)
                            g_hi_r[r] = ag
                            u_hi_r[r] = au
                            fx.rocdl.sched_barrier(0)
                    else:
                        for b in range_constexpr(BANDS):
                            v0, v1 = xs_vecs[2 * b], xs_vecs[2 * b + 1]
                            p0 = _nibbles([fx.Int32(v0[i]) for i in range(4)])
                            p1 = _nibbles([fx.Int32(v1[i]) for i in range(4)])
                            # Accumulate exact hi & lo nibble sums directly across
                            # the 4 sub-steps: sum((hi<<4)+lo) == (sum(hi)<<4)+sum(lo).
                            gh = fx.Vector.from_elements(
                                [fx.Int32(g_hi_r[b * 8 + i]) for i in range(8)],
                                fx.Int32,
                            )
                            gh = _wmma_iu4(p0[0], w_cur[0:2], gh, True)
                            gh = _wmma_iu4(p1[0], w_cur[2:4], gh, True)
                            for i in range_constexpr(8):
                                g_hi_r[b * 8 + i] = fx.Int32(gh[i])
                            gl = fx.Vector.from_elements(
                                [fx.Int32(g_lo_r[b * 8 + i]) for i in range(8)],
                                fx.Int32,
                            )
                            gl = _wmma_iu4(p0[1], w_cur[0:2], gl, False)
                            gl = _wmma_iu4(p1[1], w_cur[2:4], gl, False)
                            for i in range_constexpr(8):
                                g_lo_r[b * 8 + i] = fx.Int32(gl[i])
                            uh = fx.Vector.from_elements(
                                [fx.Int32(u_hi_r[b * 8 + i]) for i in range(8)],
                                fx.Int32,
                            )
                            uh = _wmma_iu4(p0[0], w_cur[4:6], uh, True)
                            uh = _wmma_iu4(p1[0], w_cur[6:8], uh, True)
                            for i in range_constexpr(8):
                                u_hi_r[b * 8 + i] = fx.Int32(uh[i])
                            ul = fx.Vector.from_elements(
                                [fx.Int32(u_lo_r[b * 8 + i]) for i in range(8)],
                                fx.Int32,
                            )
                            ul = _wmma_iu4(p0[1], w_cur[4:6], ul, False)
                            ul = _wmma_iu4(p1[1], w_cur[6:8], ul, False)
                            for i in range_constexpr(8):
                                u_lo_r[b * 8 + i] = fx.Int32(ul[i])
                    fx.rocdl.sched_barrier(0)

                # Load group factors & row sums after sub_i finishes so they
                # never overlap with inner-loop x/w/WMMA registers.
                fs = [
                    _load_f16(p, b + g * _FACTOR_BYTES)
                    for b in f_base
                    for p in (fp, zp)
                ]
                ss = []
                for b in range_constexpr(BANDS):
                    for i in range_constexpr(ROWS_LANE):
                        lr = (
                            fx.Int32(i)
                            if const_expr(DOT)
                            else half * 8 + b * 16 + i
                        )
                        s_off = (clamp(row0 + lr) * G + g) * 4
                        ss.append(_load(sp, s_off, 1))
                s_f32 = [fx.Int32(word).to(fx.Float32) for word in ss]
                for j in range_constexpr(2):
                    scale, offset = fs[2 * j], fs[2 * j + 1]
                    for b in range_constexpr(BANDS):
                        for i in range_constexpr(ROWS_LANE):
                            c = (b * 2 + j) * ROWS_LANE + i
                            if const_expr(DOT):
                                raw_acc = fx.Int32(
                                    g_hi_r[i] if j == 0 else u_hi_r[i]
                                )
                                dot_i = raw_acc + fx.Int32(raw_acc.shuffle_xor(16, 32))
                            else:
                                idx = b * ROWS_LANE + i
                                hi_v = fx.Int32(g_hi_r[idx] if j == 0 else u_hi_r[idx])
                                lo_v = fx.Int32(g_lo_r[idx] if j == 0 else u_lo_r[idx])
                                dot_i = (hi_v << 4) + lo_v
                            dot = dot_i.to(fx.Float32)
                            value = _fma(offset, s_f32[b * ROWS_LANE + i], dot)
                            part[c] = _fma(scale, value, part[c])
            for c in range_constexpr(CELLS):
                total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        def bf16_f32(val):
            return fx.Float32(llvm.fpext(f32_ty, llvm.fptrunc(bf16_ty, val.ir_value())))

        col = out_tile16_safe * 16 + pos
        owner = half == 0 if const_expr(DOT) else lane >= 0
        if owner:
            for b in range_constexpr(BANDS):
                for i in range_constexpr(ROWS_LANE):
                    lr = fx.Int32(i) if const_expr(DOT) else half * 8 + b * 16 + i
                    row = row0 + lr
                    r_safe = clamp(row)
                    xs_r = fx.Float32(xs[r_safe])
                    g_acc = fx.Float32(total[(b * 2 + 0) * ROWS_LANE + i])
                    u_acc = fx.Float32(total[(b * 2 + 1) * ROWS_LANE + i])
                    g_bf16 = bf16_f32(g_acc * xs_r)
                    u_bf16 = bf16_f32(u_acc * xs_r)
                    exp_v = fx.Float32(llvm.intr_exp((-g_bf16).ir_value()))
                    act = g_bf16 / (fx.Float32(1.0) + exp_v)
                    if const_expr(not single_round):
                        act = bf16_f32(act)
                    h_raw = llvm.fptrunc(bf16_ty, (act * u_bf16).ir_value())
                    h_val = fx.Float32(llvm.fpext(f32_ty, h_raw))
                    if (row < m) & tile_ok:
                        fx.ptr_store(fx.BFloat16(h_raw), hp + (row * half_n + col))
                    p = fx.Float32(llvm.intr_fabs(h_val.ir_value()))
                    p = tile_ok.select(p, fx.Float32(0.0))
                    for dist in (8, 4, 2, 1):
                        peer = fx.gpu.shuffle_xor(p, dist, 32)
                        p = fx.Float32(llvm.intr_maxnum(p.ir_value(), peer.ir_value()))
                    if const_expr(waves_n == 1):
                        if (pos == 0) & (row < m):
                            fx.ptr_store(p, pp + (row * grid_n + fx.block_idx.x))
                    else:
                        if pos == 0:
                            fx.ptr_store(p, peak_ptr + (wave * rows + lr))

        if const_expr(waves_n > 1):
            _barrier()
            if wave == 0:
                for r_pass in range_constexpr(-(-rows // 32)):
                    lr = lane + r_pass * 32
                    if lr < rows:
                        p = fx.Float32(peak_lds[lr])
                        for w_i in range_constexpr(1, waves_n):
                            other = fx.Float32(peak_lds[w_i * rows + lr])
                            p = fx.Float32(
                                llvm.intr_maxnum(p.ir_value(), other.ir_value())
                            )
                        row = row0 + lr
                        if row < m:
                            fx.ptr_store(p, pp + (row * grid_n + fx.block_idx.x))

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_w4a8_stream_swiglu(
            qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_n
        ).launch(grid=(grid_n, grid_m), block=(THREADS,), stream=stream)

    return functools.partial(_run_compiled, launch)


def _store2(ptr, offset, words):
    vec = fx.Vector.from_elements(words, fx.Int32)
    args = [
        vec.ir_value(),
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(0),
        _i32(0),
    ]
    llvm.call_intrinsic(None, "llvm.amdgcn.raw.ptr.buffer.store.v2i32", args, [], [])


@functools.cache
def _build_reduce_row_peaks(peak_tiles: int):
    """Single-wave32 per-row tile-peak reducer (`[M, T] -> [M, 1]` FP32).

    Zero LDS, zero barriers, zero atomics. Feeds TP2 global shared peak gather.
    """
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    P_ITERS = -(-N_V4 // 32) if VEC4 else -(-peak_tiles // 32)

    @flyc.kernel
    def glimmer_int4_reduce_row_peaks(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
    ):
        (pp,) = _buffers(tile_peaks)
        rp = fx.get_iter(row_peaks)
        row = fx.block_idx.x
        lane = fx.thread_idx.x
        p_row_byte = row * (peak_tiles * 4)

        p_loads = []
        if const_expr(VEC4):
            for it in range_constexpr(P_ITERS):
                idx = it * 32 + lane
                if const_expr((it + 1) * 32 <= N_V4):
                    p_loads.append((True, _load(pp, p_row_byte + idx * 16, 4)))
                else:
                    idx_safe = (idx < N_V4).select(idx, fx.Int32(N_V4 - 1))
                    p_loads.append(
                        (idx < N_V4, _load(pp, p_row_byte + idx_safe * 16, 4))
                    )
        else:
            for it in range_constexpr(P_ITERS):
                idx = it * 32 + lane
                if const_expr((it + 1) * 32 <= peak_tiles):
                    p_loads.append((True, _load(pp, p_row_byte + idx * 4, 1)))
                else:
                    idx_safe = (idx < peak_tiles).select(idx, fx.Int32(peak_tiles - 1))
                    p_loads.append(
                        (idx < peak_tiles, _load(pp, p_row_byte + idx_safe * 4, 1))
                    )

        peak = fx.Float32(0.0)
        if const_expr(VEC4):
            for cond, vec in p_loads:
                lp = fx.Float32(0.0)
                for e in range_constexpr(4):
                    val = _bits_f32(vec[e])
                    lp = fx.Float32(llvm.intr_maxnum(lp.ir_value(), val.ir_value()))
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
        else:
            for cond, word in p_loads:
                lp = _bits_f32(word)
                if not isinstance(cond, bool):
                    lp = cond.select(lp, fx.Float32(0.0))
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))

        for dist in (16, 8, 4, 2, 1):
            peer = fx.gpu.shuffle_xor(peak, dist, 32)
            peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

        if lane == 0:
            fx.ptr_store(peak, rp + row)

    @flyc.jit
    def launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_reduce_row_peaks(tile_peaks, row_peaks).launch(
            grid=(rows,), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


@functools.cache
def _build_peak_act_quant(K: int, peak_tiles: int, groups_per_wg: int = 2):
    """Single-wave32 multi-WG INT8 quantizer using precomputed row/tile peaks.

    Supports both TP1 tile peaks (`peak_tiles == T`) and TP2 global gathered
    rank peaks (`peak_tiles == 2`, 0-shuffle fast path). Zero LDS, zero
    barriers, zero atomics. Uses exact IEEE-754 FP32 division (`v / scale`) and
    `rint` matching `fuse_mlp_flydsl`.
    """
    G = K // GROUP
    N_BLOCKS = -(-G // groups_per_wg)
    VEC4 = peak_tiles % 4 == 0
    N_V4 = peak_tiles // 4
    P_ITERS = -(-N_V4 // 32) if VEC4 else -(-peak_tiles // 32)

    @flyc.kernel
    def glimmer_int4_peak_act_quant(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
    ):
        f32_ty = ir.F32Type.get()
        f16_ty = ir.F16Type.get()
        i32_ty = ir.IntegerType.get_signless(32)
        hp, pp, qp = _buffers(h, peaks, qx)
        xsp = fx.get_iter(xs)
        sxp = fx.get_iter(sx)
        wg_g = fx.block_idx.x
        row = fx.block_idx.y
        lane = fx.thread_idx.x

        # Hoist all h_bf16 loads and peaks loads together in one wave.
        h_vecs = []
        for j in range_constexpr(groups_per_wg):
            g = wg_g * groups_per_wg + j
            g_safe = (
                g
                if const_expr(G % groups_per_wg == 0)
                else (g < G).select(g, fx.Int32(G - 1))
            )
            h_vecs.append(_load(hp, (row * K + g_safe * GROUP + lane * 8) * 2, 4))

        p_row_byte = row * (peak_tiles * 4)
        if const_expr(peak_tiles == 2):
            p0 = _bits_f32(_load(pp, p_row_byte, 1))
            p1 = _bits_f32(_load(pp, p_row_byte + 4, 1))
            peak = fx.Float32(llvm.intr_maxnum(p0.ir_value(), p1.ir_value()))
        else:
            p_loads = []
            if const_expr(VEC4):
                for it in range_constexpr(P_ITERS):
                    idx = it * 32 + lane
                    if const_expr((it + 1) * 32 <= N_V4):
                        p_loads.append((True, _load(pp, p_row_byte + idx * 16, 4)))
                    else:
                        idx_safe = (idx < N_V4).select(idx, fx.Int32(N_V4 - 1))
                        p_loads.append(
                            (idx < N_V4, _load(pp, p_row_byte + idx_safe * 16, 4))
                        )
            else:
                for it in range_constexpr(P_ITERS):
                    idx = it * 32 + lane
                    if const_expr((it + 1) * 32 <= peak_tiles):
                        p_loads.append((True, _load(pp, p_row_byte + idx * 4, 1)))
                    else:
                        idx_safe = (idx < peak_tiles).select(
                            idx, fx.Int32(peak_tiles - 1)
                        )
                        p_loads.append(
                            (idx < peak_tiles, _load(pp, p_row_byte + idx_safe * 4, 1))
                        )

            peak = fx.Float32(0.0)
            if const_expr(VEC4):
                for cond, vec in p_loads:
                    lp = fx.Float32(0.0)
                    for e in range_constexpr(4):
                        val = _bits_f32(vec[e])
                        lp = fx.Float32(llvm.intr_maxnum(lp.ir_value(), val.ir_value()))
                    if not isinstance(cond, bool):
                        lp = cond.select(lp, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))
            else:
                for cond, word in p_loads:
                    lp = _bits_f32(word)
                    if not isinstance(cond, bool):
                        lp = cond.select(lp, fx.Float32(0.0))
                    peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), lp.ir_value()))

            for dist in (16, 8, 4, 2, 1):
                peer = fx.gpu.shuffle_xor(peak, dist, 32)
                peak = fx.Float32(llvm.intr_maxnum(peak.ir_value(), peer.ir_value()))

        quot = peak / fx.Float32(127.0)
        scale = fx.Float32(
            llvm.intr_maxnum(quot.ir_value(), fx.Float32(2.0**-24).ir_value())
        )
        scale = fx.Float32(llvm.fpext(f32_ty, llvm.fptrunc(f16_ty, scale.ir_value())))
        if (wg_g == 0) & (lane == 0):
            fx.ptr_store(scale, xsp + row)

        def quantize_val(v):
            q = llvm.intr_rint((v / scale).ir_value())
            q = llvm.intr_minnum(q, fx.Float32(127.0).ir_value())
            q = llvm.intr_maxnum(q, fx.Float32(-127.0).ir_value())
            return fx.Int32(llvm.fptosi(i32_ty, q))

        for j in range_constexpr(groups_per_wg):
            g = wg_g * groups_per_wg + j

            def _emit_group(hv, grp, sx_ptr):
                total = fx.Int32(0)
                words = []
                for pair_i in range_constexpr(2):
                    w0 = fx.Int32(hv[2 * pair_i])
                    w1 = fx.Int32(hv[2 * pair_i + 1])
                    codes = [
                        quantize_val(_bits_f32(bits))
                        for bits in (w0 << 16, w0 & -65536, w1 << 16, w1 & -65536)
                    ]
                    packed = fx.Int32(0)
                    for e in range_constexpr(4):
                        total = total + codes[e]
                        packed = packed | ((codes[e] & 255) << (8 * e))
                    words.append(packed)
                _store2(qp, row * K + grp * GROUP + lane * 8, words)
                for dist in (16, 8, 4, 2, 1):
                    total = total + fx.Int32(total.shuffle_xor(dist, 32))
                if lane == 0:
                    fx.ptr_store(total, sx_ptr + (row * G + grp))

            if const_expr(G % groups_per_wg == 0):
                _emit_group(h_vecs[j], g, sxp)
            else:
                if g < G:
                    _emit_group(h_vecs[j], g, sxp)

    @flyc.jit
    def launch(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_peak_act_quant(h, peaks, qx, xs, sx).launch(
            grid=(N_BLOCKS, rows), block=(32,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def w4a8_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of RDNA4 fused SwiGLU -> (h_out [M, N/2] BF16, tile_peaks [M, T])."""
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    rows = 2 if m <= 2 else 16
    waves_n = 4
    half_tiles16 = half_n // 16
    grid_n = -(-half_tiles16 // waves_n)
    grid_m = -(-m // rows)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    stream = torch.cuda.current_stream()
    _build_stream_swiglu(k, rows, waves_n, 1, bool(single_round))(
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        h_out.view(-1),
        peaks.view(-1),
        m,
        n,
        grid_n,
        grid_m,
        stream,
    )
    return h_out, peaks


def reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    """Reduce compact `[M, T]` tile peaks into `[M, 1]` local row maxima."""
    m, peak_tiles = tile_peaks.shape
    row_peaks = tile_peaks.new_empty((m, 1), dtype=torch.float32)
    _build_reduce_row_peaks(peak_tiles)(
        tile_peaks.view(-1),
        row_peaks.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return row_peaks


def peak_act_quant(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    groups_per_wg: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase 2 of RDNA4 fused SwiGLU: multi-WG exact INT8 quantization."""
    m, half_n = h_out.shape
    peak_tiles = peaks.shape[1]
    groups = half_n // GROUP
    if groups_per_wg is None:
        groups_per_wg = 2 if (groups >= 64 and groups % 2 == 0) else 1
    qx_out = h_out.new_empty((m, half_n), dtype=torch.int8)
    xs_out = h_out.new_empty((m,), dtype=torch.float32)
    sx_out = h_out.new_empty((m, groups), dtype=torch.int32)
    _build_peak_act_quant(half_n, peak_tiles, groups_per_wg)(
        h_out.view(-1),
        peaks.view(-1),
        qx_out.view(-1).view(torch.int32),
        xs_out,
        sx_out.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return qx_out, xs_out, sx_out


def select_iu4_swiglu_pin(rows: int, n: int, k: int):
    if not envs.VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3:
        return None
    if (n, k) == (39936, 6656):
        from .int4_rdna4_iu4_swiglu_flydsl import tp1_iu4_swiglu_pin

        return tp1_iu4_swiglu_pin(rows)
    if (n, k) == (19968, 6656) and envs.VLLM_ROCM_GLIMMER_INT4_TP:
        from .int4_rdna4_iu4_swiglu_flydsl import pick_iu4_swiglu_config

        return pick_iu4_swiglu_config(rows, n, k)
    return None


def use_swiglu_v2(
    rows: int, n: int, k: int, tp_size: int | None = None
) -> bool:
    """Unified R9700 TP1 & TP2 silicon-pinned SwiGLU dispatch gate."""
    if envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B and on_gfx1201():
        from .int4_r9700_largem_v6b_flydsl import pick_r9700_largem_v6b_gu

        if pick_r9700_largem_v6b_gu(rows, n, k) is not None:
            return True
    if (
        envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6
        or envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6
    ) and on_gfx1201():
        from .int4_r9700_largem_gu_v6_flydsl import pick_largem_gu_v6_config

        if pick_largem_gu_v6_config(rows, n, k) is not None:
            return True
    if select_iu4_swiglu_pin(rows, n, k) is not None:
        return True
    if (n, k) == (39936, 6656):
        # 1x R9700 TP1 silicon winners (r97-g1-22): M=1, 32, 512, 1024.
        # Retain legacy SwiGLU at M=2..16 and baseline K3 elsewhere.
        return (
            rows in (1, 32) and envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
        ) or (
            rows in (512, 1024)
            and envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU
        )
    if (n, k) == (19968, 6656):
        # 2x R9700 TP2 silicon winners (cr97-g0-15): M=1, 8, 32; K3v2 OFF on TP2.
        from .int4_rdna4_swiglu_v2_flydsl import TP2_PIPELINED_SWIGLU

        return (
            rows in TP2_PIPELINED_SWIGLU
            and envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
        )
    if envs.VLLM_ROCM_GLIMMER_INT4_TP or tp_size == 2:
        return False
    return (
        1 <= rows <= 32 and envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
    ) or (rows >= 48 and envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU)


def w4a8_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    single_round: bool = False,
    parallel: bool = False,
    peak_gather=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused RDNA4 W4A8 gate+up matmul + BF16 SwiGLU + multi-WG INT8 quant.

    When `parallel=True` (TP2), reduces tile peaks to `[M, 1]`, gathers global
    row peaks `[M, 2]` across both ranks via `tensor_model_parallel_all_gather`
    (or injected `peak_gather` for off-GPU verification), and quantizes with
    the exact global shared row scale.
    """
    m, k = qx.shape
    n = ws.shape[0]
    if envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2 and on_gfx1201():
        from . import int4_r9700_splitwave_gu_v2_flydsl as swg_v2

        sw2_cfg = swg_v2.pick_r9700_splitwave_gu_v2(m, n, k)
        if sw2_cfg is not None:
            return swg_v2.r9700_splitwave_gu_v2_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
                config=sw2_cfg,
            )
    if envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_bw_midm_flydsl as bw_midm

        bw_sw = bw_midm.pick_r9700_bw_midm_swiglu(m, n, k)
        if bw_sw is not None:
            return bw_midm.r9700_bw_midm_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
                config=bw_sw,
            )
    if envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_midm_flydsl as midm

        midm_sw = midm.pick_r9700_midm_swiglu(m, n, k)
        if midm_sw is not None:
            return midm.r9700_midm_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
                config=midm_sw,
            )
    if envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B and on_gfx1201():
        from . import int4_r9700_largem_v6b_flydsl as gu6b

        gu6b_cfg = gu6b.pick_r9700_largem_v6b_gu(m, n, k)
        if gu6b_cfg is not None:
            return gu6b.w4a8_largem_gu_v6b_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
                config=gu6b_cfg,
            )
    if (
        envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6
        or envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6
    ) and on_gfx1201():
        from . import int4_r9700_largem_gu_v6_flydsl as gu6

        gu6_cfg = gu6.pick_largem_gu_v6_config(m, n, k)
        if gu6_cfg is not None:
            return gu6.w4a8_largem_gu_v6_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
                config=gu6_cfg,
            )
    if envs.VLLM_ROCM_GLIMMER_R9700_SWIGLU_QUANT_V5 and on_gfx1201():
        from . import int4_r9700_swiglu_quant_v5_flydsl as sw5

        sw5_cfg = sw5.pick_swiglu_quant_v5_config(m, n, k)
        if sw5_cfg is not None:
            return sw5.w4a8_swiglu_quant_v5(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
                config=sw5_cfg,
            )
    pin = select_iu4_swiglu_pin(m, n, k)
    if pin is not None:
        from .int4_rdna4_iu4_swiglu_flydsl import w4a8_iu4_swiglu_quant

        return w4a8_iu4_swiglu_quant(
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            single_round=single_round,
            parallel=parallel,
            peak_gather=peak_gather,
            config=pin,
        )
    if use_swiglu_v2(m, n, k):
        from . import int4_rdna4_swiglu_v2_flydsl as sw

        if (n, k) == (19968, 6656):
            config = sw.TP2_PIPELINED_SWIGLU.get(m)
            if config is not None:
                return sw.w4a8_pipelined_swiglu_quant(
                    qx,
                    xs,
                    sx,
                    qw,
                    ws,
                    off,
                    single_round=single_round,
                    parallel=parallel,
                    peak_gather=peak_gather,
                    config=config,
                )
        else:
            return sw.w4a8_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                single_round=single_round,
                parallel=parallel,
                peak_gather=peak_gather,
            )
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    # Strictly cap gfx1201 fused SwiGLU to 2 <= M <= 16: at M > 16 unfused
    # w4a8 switches to the LDS-staged kernel (single weight pass for 32-64 rows)
    # whereas stream_swiglu would stream weights twice per 32 rows.
    if m < 2 or m > 16 or n % (2 * GROUP) != 0:
        from .fuse_mlp import fused_silu_and_mul_int8_quant

        gate_up = w4a8(qx, xs, sx, qw, ws, off)
        return tuple(
            fused_silu_and_mul_int8_quant(
                gate_up, "flydsl", parallel=parallel, single_round=single_round
            )
        )
    h_out, tile_peaks = w4a8_swiglu_peaks(
        qx, xs, sx, qw, ws, off, single_round=single_round
    )
    if parallel:
        if peak_gather is None and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
            from .rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_reduce_peak_quant,
            )

            fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
            if fused_res is not None:
                return fused_res
        local_peaks = reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"Glimmer TP2 fused SwiGLU requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return peak_act_quant(h_out, global_peaks)
    return peak_act_quant(h_out, tile_peaks)


def warm_up_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_round: bool = False,
) -> None:
    """Compile the RDNA4 fused SwiGLU + peak_quant schedules at startup."""
    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    if (n, k) == (39936, 6656) and envs.VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3:
        from .int4_rdna4_iu4_swiglu_flydsl import (
            _TP1_IU4_PINS,
            w4a8_iu4_swiglu_quant,
        )

        for rows, _, _ in _TP1_IU4_PINS:
            cfg = select_iu4_swiglu_pin(rows, n, k)
            x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
            qx, xs, sx = act_quant(x)
            for sr in (False, True):
                w4a8_iu4_swiglu_quant(
                    qx, xs, sx, qw, ws, off, single_round=sr, config=cfg
                )
    elif (
        (n, k) == (19968, 6656)
        and envs.VLLM_ROCM_GLIMMER_RDNA4_IU4_SWIGLU_V3
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
    ):
        from .int4_rdna4_iu4_swiglu_flydsl import warm_up_iu4_swiglu_v3

        warm_up_iu4_swiglu_v3(qw, ws, off)

    if (
        envs.VLLM_ROCM_GLIMMER_RDNA_FUSED_SWIGLU
        or envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SWIGLU
    ):
        for rows in (2, 16):
            x = torch.zeros((rows, k), dtype=torch.bfloat16).to(qw.device)
            qx, xs, sx = act_quant(x)
            h_out, tile_peaks = w4a8_swiglu_peaks(
                qx, xs, sx, qw, ws, off, single_round=single_round
            )
            peak_act_quant(h_out, tile_peaks)
            if parallel:
                reduce_row_peaks(tile_peaks)
                dummy_global = torch.zeros((rows, 2), dtype=torch.float32).to(
                    qw.device
                )
                peak_act_quant(h_out, dummy_global)
    if (
        envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU
        or envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU
    ) and on_gfx1201():
        from . import int4_rdna4_swiglu_v2_flydsl as sw

        if (n, k) == (19968, 6656):
            if envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU:
                for rows, cfg in sw.TP2_PIPELINED_SWIGLU.items():
                    x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
                    qx, xs, sx = act_quant(x)
                    for par in (False, True):
                        sw.w4a8_pipelined_swiglu_quant(
                            qx,
                            xs,
                            sx,
                            qw,
                            ws,
                            off,
                            single_round=single_round,
                            parallel=par,
                            peak_gather=lambda peaks: torch.cat((peaks, peaks), dim=1),
                            config=cfg,
                        )
        elif (n, k) == (39936, 6656):
            if envs.VLLM_ROCM_GLIMMER_RDNA4_PIPELINED_SWIGLU:
                for rows in (1, 32):
                    x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
                    sw.w4a8_pipelined_swiglu_quant(
                        *act_quant(x), qw, ws, off, single_round=single_round
                    )
            if envs.VLLM_ROCM_GLIMMER_RDNA4_K3V2_FUSED_SWIGLU:
                x512 = torch.zeros((512, k), dtype=torch.bfloat16, device=qw.device)
                sw.w4a8_k3v2_swiglu_quant(
                    *act_quant(x512),
                    qw,
                    ws,
                    off,
                    single_round=single_round,
                    config=sw.pick_k3v2_swiglu_config(512, n, k),
                )
        elif not envs.VLLM_ROCM_GLIMMER_INT4_TP:
            sw.warm_up_swiglu_v2(qw, ws, off)
    if envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2 and on_gfx1201():
        from . import int4_r9700_splitwave_gu_v2_flydsl as swg_v2

        swg_v2.warm_up_r9700_splitwave_gu_v2(
            qw, ws, off, parallel=parallel, single_rounds=(False, True)
        )
    if envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_bw_midm_flydsl as bw_midm

        bw_midm.warm_up_r9700_bw_midm_swiglu(
            qw, ws, off, parallel=parallel, single_rounds=(False, True)
        )
    if envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_midm_flydsl as midm

        midm.warm_up_r9700_midm_swiglu(
            qw, ws, off, parallel=parallel, single_rounds=(False, True)
        )
    if envs.VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4 and on_gfx1201():
        from . import int4_rdna4_c16_prefill_v4_flydsl

        int4_rdna4_c16_prefill_v4_flydsl.warm_up_swiglu_v4(
            qw, ws, off, parallel=parallel, single_round=single_round
        )


def w4a16_swiglu(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    gfx12: bool = True,
) -> torch.Tensor:
    """Fused W4A16 gate+up + BF16 SwiGLU for RDNA 4."""
    if gfx12 and envs.VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4 and on_gfx1201():
        from . import int4_rdna_drafter_w4a16_v4_flydsl as v4

        cfg = v4.select(x.shape[0], ws.shape[0], x.shape[1], fused=True)
        if cfg is not None:
            return v4.project(x, qw, ws, off, cfg)
    if gfx12 and envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_bw_midm_flydsl as bw_midm

        m, k = x.shape
        n = ws.shape[0]
        bw_cfg = bw_midm.pick_r9700_bw_midm_w4a16_swiglu(m, n, k)
        if bw_cfg is not None:
            return bw_midm.r9700_bw_midm_w4a16_swiglu(
                x, qw, ws, off, config=bw_cfg
            )
    from . import int4_rdna_w4a16_flydsl as w4a16_fly

    return w4a16_fly.w4a16_swiglu(
        x,
        qw,
        ws,
        off,
        is_gfx12=gfx12,
        centered=False,
        is_strix=False,
    )


def warm_up_w4a16_swiglu(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Compile RDNA 4 fused W4A16 drafter SwiGLU variants before serving."""
    from . import int4_rdna_w4a16_flydsl as w4a16_fly

    w4a16_fly.warm_up_w4a16_swiglu(
        qw, ws, off, is_gfx12=True, centered=False, is_strix=False
    )
    if envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1 and on_gfx1201():
        from . import int4_r9700_bw_midm_flydsl as bw_midm

        bw_midm.warm_up_r9700_bw_midm_w4a16_swiglu(qw, ws, off)


def warm_up(op: str, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Compile the schedules used by this packed layer before serving starts."""
    k = qw.shape[1] * 2
    if op == "w4a16":
        if envs.VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4 and on_gfx1201():
            from . import int4_rdna_drafter_w4a16_v4_flydsl as v4

            v4.warm_up(qw, ws, off)
        if envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3:
            from . import int4_rdna_drafter_w4a16_v3_flydsl as w4a16_v3

            w4a16_v3.warm_up_drafter_w4a16_v3(
                qw, ws, off, is_gfx12=True, centered=False, is_strix=False
            )
            if not envs.VLLM_ROCM_GLIMMER_INT4_TP:
                n = ws.shape[0]
                for rows, _, pinned in _DRAFTER_V3_TP1_RANGES.get((n, k), ()):
                    x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
                    config = w4a16_v3.DrafterW4A16V3Config(**pinned)
                    w4a16_v3.w4a16_drafter_v3(
                        x,
                        qw,
                        ws,
                        off,
                        is_gfx12=True,
                        centered=False,
                        config=config,
                    )
                for (pin_n, pin_k, rows), pinned in _DRAFTER_V3_TP1_PINS.items():
                    if (pin_n, pin_k) != (n, k):
                        continue
                    x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
                    config = (
                        w4a16_v3.DrafterW4A16V3Config(**pinned) if pinned else None
                    )
                    w4a16_v3.w4a16_drafter_v3(
                        x,
                        qw,
                        ws,
                        off,
                        is_gfx12=True,
                        centered=False,
                        config=config,
                    )
        if envs.VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16:
            from . import int4_rdna_w4a16_flydsl as w4a16_fly

            w4a16_fly.warm_up_w4a16(
                qw, ws, off, is_gfx12=True, centered=False, is_strix=False
            )
            return
        x = torch.zeros((16, k), dtype=torch.bfloat16, device=qw.device)
        w4a16(x, qw, ws, off)
        return
    if on_gfx1201() and envs.VLLM_ROCM_GLIMMER_RDNA_LMHEAD_W4A8_V2:
        from . import lmhead_w4a8_rdna_v2_flydsl as lmhead_v2

        lmhead_v2.warm_up_lmhead_w4a8_v2(qw, ws, off)
    if envs.VLLM_ROCM_GLIMMER_RDNA4_W4A8_V3 and on_gfx1201():
        from . import int4_rdna4_v3_flydsl

        if envs.VLLM_ROCM_GLIMMER_INT4_TP:
            int4_rdna4_v3_flydsl.warm_up_v3_pins(qw, ws, off)
        else:
            int4_rdna4_v3_flydsl.warm_up_pinned_v3(qw, ws, off)
    for rows in (1, 2, 16, 32, 64, 128):
        x = torch.zeros((rows, k), dtype=torch.bfloat16, device=qw.device)
        w4a8(*act_quant(x), qw, ws, off, use_pinned_v3=False)
    if on_gfx1201() and envs.VLLM_ROCM_GLIMMER_RDNA4_W4A8_M16_V4:
        from . import int4_rdna4_m16_v4_flydsl

        int4_rdna4_m16_v4_flydsl.warm_up_m16_v4(qw, ws, off)
    if on_gfx1201() and envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1:
        from . import int4_r9700_bw_midm_flydsl as bw_midm

        bw_midm.warm_up_r9700_bw_midm_w4a8(qw, ws, off)
    if on_gfx1201() and envs.VLLM_ROCM_GLIMMER_R9700_MIDM_V1:
        from . import int4_r9700_midm_flydsl as midm

        midm.warm_up_r9700_midm_w4a8(qw, ws, off)
    if on_gfx1201() and envs.VLLM_ROCM_GLIMMER_RDNA4_C16_PREFILL_V4:
        from . import int4_rdna4_c16_prefill_v4_flydsl

        int4_rdna4_c16_prefill_v4_flydsl.warm_up_w4a8_v4(qw, ws, off)
    if (
        on_gfx1201()
        and envs.VLLM_ROCM_GLIMMER_INT4_TP
        and envs.VLLM_ROCM_GLIMMER_RDNA4_K3_V2
    ):
        # Warm 33..47 fallback bucket too so every M >= 1 has 0 late JIT.
        x40 = torch.zeros((40, k), dtype=torch.bfloat16, device=qw.device)
        w4a8(*act_quant(x40), qw, ws, off)
    if envs.VLLM_ROCM_GLIMMER_RDNA4_FAST_LARGEM and on_gfx1201():
        n = ws.shape[0]
        configs = {
            _r9700_measured_tile(rows, n, k)
            for rows in (
                (128, 512, 1024, 2048)
                if (n, k) in _TP2_FIRST_K3_ROW
                else _R9700_MEASURED_TILES.get((n, k), ())
            )
        }
        configs.discard(None)
        x = torch.zeros((17, k), dtype=torch.bfloat16, device=qw.device)
        qx, xs, sx = act_quant(x)
        for cfg in sorted(
            configs, key=lambda c: (c.bm, c.bn, c.k_stage, c.mode, c.group_n, c.db_b)
        ):
            w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def supports(op: str, n: int, k: int) -> bool:
    if n <= 0 or n % 32 or k <= 0 or k % GROUP:
        return False
    return (op == "w4a8" and k // 16 <= 2048) or (op == "w4a16" and k <= 33280)


KERNELS = Int4Kernels(
    act_quant=act_quant,
    w4a8=w4a8,
    w4a16=w4a16,
    supports=supports,
    pack=pack,
    warm_up=warm_up,
    w4a8_swiglu_quant=w4a8_swiglu_quant,
    warm_up_swiglu=warm_up_swiglu,
    w4a16_swiglu=w4a16_swiglu,
    warm_up_w4a16_swiglu=warm_up_w4a16_swiglu,
)
