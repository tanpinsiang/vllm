# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A8 GEMM for prompt processing on RDNA 3, 3.5 and 4 (fractional_q4).

An INT8 activation is 16 * high + low, with a signed and an unsigned nibble.
Both nibbles multiply the packed UINT4 weights with IU4 WMMA, so weights reach
the instruction exactly as they lie in memory: no masks, no shifts, no LDS. On
RDNA 3 two IU4 passes cost the same matrix cycles as one IU8 pass.

`planes` splits the activations once per launch. The nibble order copies the
weight strips of `int4_rdna3.pack`: in each 32-bit word the low nibbles hold
K = 0..3 and the high nibbles K = 4..7.

    qp  [M / 16, K / 32, 2 planes, 16 rows, 16 bytes]     high plane first
    sf  [M / 16, G + 1, 16 rows] FP32                     group sums, then xs

`gemm` gives every wave 16 * TILES_M rows by 32 columns. Rounding follows the
decode kernels of int4_rdna3 or int4_rdna4 (`shares`), so a token gets the same
bits whether it is decoded or part of a prompt.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .int4_rdna3_kernels import (
    GROUP,
    _at,
    _base,
    _f32,
    _fma,
    _gep,
    _load,
    _min,
    _raw,
    _run,
    _stream,
    _ty,
    _uniform,
    _vec,
    _zeros,
    llvm,
)

# 1.5 * 2^23. Added to a small INT32 it leaves the bits of an exact FP32 sum.
_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000


def _row_slot(gfx12):
    """Position of row r of a 16-row tile among (lane half, WMMA result slot).

    GFX11 results hold row 2 * slot + half, GFX12 results row 8 * half + slot.
    """
    return (lambda r: r) if gfx12 else (lambda r: (r % 2) * 8 + r // 2)


@flyc.kernel
def _planes(qx, xs, sx, qp, sf, m, k: fx.Constexpr, *, GFX12: fx.Constexpr):
    """Split 16 rows into nibble planes. One 256-lane workgroup per 16 rows."""
    groups = k // GROUP
    band = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    line = thread % 16
    # Rows past M repeat the last row; their products are never stored.
    row = _min(band * 16 + line, fx.Uint32(_raw(m)) - 1)
    source = _gep(_gep(_base(qx), row * k), thread // 16 * 32)
    target = _gep(_gep(_base(qp), band * (16 * k)), thread // 16 * 512 + line * 16)
    mask = fx.Uint32(0x0F0F0F0F)
    flip = fx.Uint32(0xF0F0F0F0)

    def _split_block(src, dst):
        high = llvm.mlir_undef(_vec(4, "i32"))
        low = llvm.mlir_undef(_vec(4, "i32"))
        for half in fx.range_constexpr(2):
            data = _load(_gep(src, half * 16), _vec(4, "i32"), 4)
            for pair in fx.range_constexpr(2):
                d0 = fx.Uint32(_at(data, 2 * pair))
                d1 = fx.Uint32(_at(data, 2 * pair + 1))
                slot = _raw(fx.Int32(2 * half + pair))
                word = ((d0 >> 4) & mask) | (d1 & flip)
                high = llvm.insertelement(high, _raw(word), slot)
                word = (d0 & mask) | ((d1 << 4) & flip)
                low = llvm.insertelement(low, _raw(word), slot)
        llvm.store(high, dst, alignment=16)
        llvm.store(low, _gep(dst, 256), alignment=16)

    for step in range(k // 512):
        _split_block(
            _gep(source, fx.Uint32(_raw(step)) * 512),
            _gep(target, fx.Uint32(_raw(step)) * 8192),
        )
    if fx.const_expr(k % 512 != 0):
        # k is a multiple of GROUP (256); odd group counts (e.g., TP2 down_proj
        # k=9984 = 39 * 256) leave 256 trailing columns handled by threads 0..127.
        tail = k // 512
        if thread < 128:
            _split_block(_gep(source, tail * 512), _gep(target, tail * 8192))

    place = _row_slot(GFX12)(line)
    out = _gep(_gep(_base(sf), band * ((groups + 1) * 64)), place * 4)
    sums = _gep(_base(sx), row * (groups * 4))
    for step in range(fx.ceildiv(groups, 16).value):
        group = fx.Uint32(_raw(step)) * 16 + thread // 16
        if group < groups:
            value = llvm.sitofp(_ty("f32"), _load(_gep(sums, group * 4), _ty("i32"), 4))
            llvm.store(value, _gep(out, group * 64), alignment=4)
    if thread < 16:
        value = _load(_gep(_base(xs), row * 4), _ty("f32"), 4)
        llvm.store(value, _gep(out, groups * 64), alignment=4)


@flyc.jit
def _launch_planes(
    qx,
    xs,
    sx,
    qp,
    sf,
    m: fx.Int32,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    GFX12: fx.Constexpr,
):
    _planes(qx, xs, sx, qp, sf, m, k, GFX12=GFX12).launch(
        grid=((m + 15) // 16, 1, 1), block=(256, 1, 1), stream=stream
    )


def _iu4(a, b, acc, signed, gfx12):
    op = fx.rocdl.wmma_i32_16x16x32_iu4_ if gfx12 else fx.rocdl.wmma_i32_16x16x16_iu4_
    return op(_vec(8, "i32"), a, b, acc, sign_a=signed, sign_b=False, clamp=False)


def _pair(vector, index):
    """Words 2 * index and 2 * index + 1, without a copy."""
    mask = [2 * index, 2 * index + 1]
    return llvm.shufflevector(_vec(2, "i32"), vector, vector, mask)


def _map8(vector, function):
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(8):
        value = _raw(function(fx.Uint32(_at(vector, i))))
        out = llvm.insertelement(out, value, _raw(fx.Int32(i)))
    return out


@flyc.kernel
def _gemm(
    qp,
    sf,
    qw,
    ws,
    off,
    y,
    m,
    bands,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    TILES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    LEAD: fx.Constexpr,
    ENDS: fx.Constexpr,
    GFX12: fx.Constexpr,
):
    """One wave: 16 * TILES_M rows by 32 columns, all of K, registers only.

    A workgroup holds WAVES_N waves with the same rows, so its activations come
    from L0. Workgroups of `bands` neighbouring row blocks and one column block
    run together: they share weight strips in L2 while the band's activations
    stay there.
    """
    groups = k // GROUP
    R = 16 * TILES_M
    # K32 blocks of one group a lane reads per plane. A GFX12 instruction takes
    # K32, and the two halves of the wave hold different blocks.
    BLOCKS, STRIDE = (4, 1024) if GFX12 else (8, 512)
    STAGES = 2 * BLOCKS
    m = fx.Uint32(_raw(m))
    bands = fx.Uint32(_raw(bands))
    rows = (m + (R - 1)) // R
    cols = fx.ceildiv(n, 32 * WAVES_N).value
    block = fx.Uint32(fx.block_idx.x)
    band = block // (bands * cols)
    first = band * bands
    # The last band can be narrower.
    width = _min(bands, rows - first)
    rest = block - first * cols
    row_block = first + rest % width
    wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
    tile = rest // width * WAVES_N + wave
    tile_ok = tile < n // 32
    tile = _min(tile, fx.Uint32(n // 32 - 1))
    lane = fx.Uint32(fx.thread_idx.x) % 32
    line, half = lane % 16, lane // 16
    shift = half * (512 if GFX12 else 0)

    codes = [
        _gep(_gep(_base(qw), tile * (16 * k)), line * 16 + shift + col * 256)
        for col in fx.range_constexpr(2)
    ]
    # Repeat the final input tile when the last workgroup has fewer than TILES_M.
    last_tile = (m + 15) // 16 - 1
    row_tiles = [
        _min(row_block * TILES_M + row, last_tile)
        for row in fx.range_constexpr(TILES_M)
    ]
    acts = [
        _gep(_gep(_base(qp), row * (16 * k)), line * 16 + shift) for row in row_tiles
    ]
    sums = [
        _gep(_gep(_base(sf), row * ((groups + 1) * 64)), half * 32) for row in row_tiles
    ]
    factors = [
        _gep(_gep(_base(t), tile * (groups * 64)), line * 2 + col * 32)
        for t in (ws, off)
        for col in fx.range_constexpr(2)
    ]

    def fetch(group, stage):
        """Act tiles, then weight tiles, of one K32 block and plane.

        One group is 4,096 bytes per 16-row tile and per 32-column strip.
        """
        plane, index = stage // BLOCKS, stage % BLOCKS
        at = group * 4096
        return [
            _load(_gep(_gep(p, at), index * STRIDE + plane * 256), _vec(4, "i32"), 16)
            for p in acts
        ] + [
            _load(_gep(_gep(p, at), index * STRIDE), _vec(4, "i32"), 16) for p in codes
        ]

    CELLS = TILES_M * 2 * 8
    part = fx.make_rmem_tensor(CELLS, fx.Float32)
    total = fx.make_rmem_tensor(CELLS, fx.Float32)
    part.fill(0)
    total.fill(0)
    WORDS = (TILES_M + 2) * 4
    queue = fx.make_rmem_tensor(LEAD * WORDS, fx.Int32)

    def save(slot, vecs):
        for i, vec in enumerate(vecs):
            for j in fx.range_constexpr(4):
                queue[slot * WORDS + i * 4 + j] = fx.Int32(_at(vec, j))

    def restore(slot):
        vecs = []
        for i in fx.range_constexpr(TILES_M + 2):
            vec = llvm.mlir_undef(_vec(4, "i32"))
            for j in fx.range_constexpr(4):
                word = fx.Int32(queue[slot * WORDS + i * 4 + j])
                vec = llvm.insertelement(vec, _raw(word), _raw(fx.Int32(j)))
            vecs.append(vec)
        return vecs

    for slot in fx.range_constexpr(LEAD):
        save(slot, fetch(fx.Uint32(0), slot))

    for step in range(groups):
        group = fx.Uint32(_raw(step))
        after = _min(group + 1, fx.Uint32(groups - 1))
        waiting = [restore(slot) for slot in range(LEAD)]
        fs = [_f32(_load(_gep(p, group * 64), _ty("f16"), 2)) for p in factors]
        acc = [[_zeros(8, "i32") for _ in range(2)] for _ in range(TILES_M)]
        xsums = None
        for stage in fx.range_constexpr(STAGES):
            if fx.const_expr(stage == BLOCKS):
                # High plane done: scale it and add the FP32 conversion bias.
                for row in fx.range_constexpr(TILES_M):
                    for col in fx.range_constexpr(2):
                        acc[row][col] = _map8(
                            acc[row][col],
                            lambda v: (v << 4) + fx.Uint32(_MAGIC_BITS),
                        )
            ahead = stage + LEAD
            if fx.const_expr(ahead < STAGES):
                waiting.append(fetch(group, ahead))
            else:
                waiting.append(fetch(after, ahead - STAGES))
            if fx.const_expr(stage == STAGES - 2):
                xsums = [
                    [
                        _load(_gep(p, group * 64 + 16 * i), _vec(4, "f32"), 16)
                        for i in fx.range_constexpr(2)
                    ]
                    for p in sums
                ]
            now = waiting.pop(0)
            a, w = now[:TILES_M], now[TILES_M:]
            for t in fx.range_constexpr(2):
                for row in fx.range_constexpr(TILES_M):
                    for col in fx.range_constexpr(2):
                        acc[row][col] = _iu4(
                            _pair(a[row], t),
                            _pair(w[col], t),
                            acc[row][col],
                            stage < BLOCKS,
                            GFX12,
                        )
            # Keep later loads and products behind this block.
            fx.rocdl.sched_barrier(0)
        for slot in fx.range_constexpr(LEAD):
            save(slot, waiting[slot])
        for row in fx.range_constexpr(TILES_M):
            for col in fx.range_constexpr(2):
                scale, offset = fs[col], fs[2 + col]
                for v in fx.range_constexpr(8):
                    word = llvm.bitcast(_ty("f32"), _at(acc[row][col], v))
                    dot = fx.Float32(word) - fx.Float32(_MAGIC)
                    sum_x = fx.Float32(_at(xsums[row][v // 4], v % 4))
                    cell = (row * 2 + col) * 8 + v
                    part[cell] = _fma(scale, _fma(offset, sum_x, dot), part[cell])
        if fx.const_expr(len(ENDS) > 1):
            last = group == ENDS[0]
            for end in ENDS[1:]:
                last = last | (group == end)
            if last:
                for cell in fx.range_constexpr(CELLS):
                    total[cell] = fx.Float32(total[cell]) + fx.Float32(part[cell])
                    part[cell] = fx.Float32(0)

    result = total if len(ENDS) > 1 else part
    y_ptr = _gep(_base(y), (tile * 32 + line) * 2)
    for row in fx.range_constexpr(TILES_M):
        scales = [
            _load(_gep(sums[row], groups * 64 + 16 * i), _vec(4, "f32"), 16)
            for i in fx.range_constexpr(2)
        ]
        for v in fx.range_constexpr(8):
            inside = half * 8 + v if GFX12 else half + 2 * v
            target = row_block * R + row * 16 + inside
            if (target < m) & tile_ok:
                row_ptr = _gep(y_ptr, target * (n * 2))
                for col in fx.range_constexpr(2):
                    value = fx.Float32(result[(row * 2 + col) * 8 + v])
                    value = value * fx.Float32(_at(scales[v // 4], v % 4))
                    llvm.store(
                        llvm.fptrunc(_ty("bf16"), _raw(value)),
                        _gep(row_ptr, col * 32),
                        alignment=2,
                    )


@flyc.jit
def _launch_gemm(
    qp,
    sf,
    qw,
    ws,
    off,
    y,
    m: fx.Int32,
    bands: fx.Int32,
    extra_smem: fx.Int32,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    TILES_M: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    LEAD: fx.Constexpr,
    ENDS: fx.Constexpr,
    GFX12: fx.Constexpr,
):
    blocks = (m + (16 * TILES_M - 1)) // (16 * TILES_M)
    blocks = blocks * fx.ceildiv(n, 32 * WAVES_N).value
    _gemm(
        qp,
        sf,
        qw,
        ws,
        off,
        y,
        m,
        bands,
        n,
        k,
        TILES_M=TILES_M,
        WAVES_N=WAVES_N,
        LEAD=LEAD,
        ENDS=ENDS,
        GFX12=GFX12,
    ).launch(
        grid=(blocks, 1, 1),
        block=(32 * WAVES_N, 1, 1),
        smem=extra_smem,
        stream=stream,
    )


def shares(n, k, gfx12=False):
    """Last group of every FP32 chain, as the decode kernels split K."""
    groups = k // GROUP
    if gfx12:
        size = next((s for s in (13, 8) if groups % s == 0), groups)
        return tuple(range(size - 1, groups, size))
    parts = 1 if n > 16384 else 4
    short, extra = divmod(groups, parts)
    ends, last = [], -1
    for part in range(parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def planes(qx, xs, sx, gfx12=False):
    m, k = qx.shape
    if k % GROUP != 0:
        raise ValueError(f"Glimmer INT4 planes requires k % {GROUP} == 0, got k={k}")
    tiles = -(-m // 16)
    qp = torch.empty((tiles, 16 * k), dtype=torch.int8, device=qx.device)
    sf = torch.empty(
        (tiles, (k // GROUP + 1) * 16), dtype=torch.float32, device=qx.device
    )
    args = (m, k, _stream(qx))
    options = {"GFX12": gfx12}
    _run("planes", _launch_planes, (qx, xs, sx, qp, sf), range(5), args, options)
    return qp, sf


def gemm(
    qp,
    sf,
    qw,
    ws,
    off,
    m,
    tiles_m=3,
    waves_n=8,
    lead=2,
    band_rows=256,
    gfx12=False,
    ends=None,
    extra_smem=0,
):
    n, k = ws.shape[0], qw.shape[1] * 2
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qp.device)
    options = {
        "TILES_M": tiles_m,
        "WAVES_N": waves_n,
        "LEAD": lead,
        "ENDS": ends or shares(n, k, gfx12),
        "GFX12": gfx12,
    }
    bands = max(1, band_rows // (16 * tiles_m))
    args = (m, bands, extra_smem, n, k, _stream(qp))
    tensors = (qp, sf, qw, ws, off, y)
    name = "prefill_gemm"
    _run_dynamic(name, _launch_gemm, tensors, (0, 1, 5), args, options, runtime=3)
    return y


def _run_dynamic(name, launch, tensors, dynamic, args, options, runtime):
    """`_run`, for launches whose first `runtime` scalars change per call."""
    from . import int4_rdna3_kernels as base

    key = (name, tensors[0].device, args[runtime:-1], tuple(options.items()))
    compiled = base._compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *args, **options)
    if compiled is not None:
        base._compiled[key] = compiled


def w4a8(qx, xs, sx, qw, ws, off, gfx12=False, **shape):
    qp, sf = planes(qx, xs, sx, gfx12)
    return gemm(qp, sf, qw, ws, off, qx.shape[0], gfx12=gfx12, **shape)
