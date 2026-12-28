# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT4-weight x INT8-activation kernels for Muse Glimmer on CDNA4 (gfx950).

    y[m, n] = bf16(xs[m] * sum_g ws[n, g] * (D[m, n, g] + off[n, g] * sx[m, g]))

D is the exact INT32 dot product of one 256-column group. It runs on
`v_mfma_i32_32x32x32_i8`, which does twice the MACs per clock of the BF16
matrix instruction. Weights stay 4-bit in memory and expand to bytes in
registers: `pack` re-tiles the nibbles once after loading so that this takes
three VALU operations per eight weights.

The FP32 part has one fixed order for every M: groups in sequence inside a
chunk of `_CHUNK[K]` groups, then chunks in sequence. A row therefore gives the
same bits in any batch. With `split`, each wave of a workgroup takes one chunk;
without it, each wave takes one (M, N) tile and walks all chunks.

Codes and group sums are stored in tiles of up to 32 rows (R rows in a tile):
codes `[tile][K / 16][R][16 bytes]`, sums `[tile][G][R]` as FP32 bits.
"""

import functools
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.models.muse_glimmer.amd.int4 import Int4Kernels
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    enabled as preload_enabled,
)
from vllm.models.muse_glimmer.amd.kernarg_preload import (
    kernargs_first,
    preload_kernargs,
)

GROUP = 256
# Groups per chunk for the full and input-sharded Glimmer widths.
_CHUNK = {2048: 4, 4096: 8, 6656: 13, 9984: 13, 19968: 13}
_XCDS = 8
_DRAFT_CHUNK = {4096: 8, 6656: 13, 19968: 13, 33280: 13}


@dataclass(frozen=True)
class GemmConfig:
    """One compiled variant. A wave owns ms x ns blocks of 32 x 32 outputs."""

    k: int
    rows: int  # rows of the epilogue: 1, 4, 8, 16 or 32 for ms = 1, else 32 * ms
    ms: int = 1
    ns: int = 1
    split: bool = True
    mw: int = 1  # waves along M and N, only without split
    nw: int = 1
    la_w: int = 6  # read-ahead in steps of 64 columns
    la_a: int = 4  # read-ahead in steps of 32 columns
    weight_cache: int = 0


# (M, N, K) -> (weight/input read-ahead, weight cache policy).
_MEDIUM_INT4_TILES = {
    (32, 39936, 6656): (3, 2),
    (64, 39936, 6656): (5, 2),
    (128, 39936, 6656): (5, 2),
    (256, 39936, 6656): (5, 2),
    (128, 8704, 6656): (5, 0),
    (256, 6656, 4096): (3, 0),
}


def pick_config(m: int, n: int, k: int) -> GemmConfig:
    """Select the measured gfx950 tile for each projection and row range."""
    if envs.VLLM_ROCM_GLIMMER_MEDIUM_INT4_TILES:
        tile = _MEDIUM_INT4_TILES.get((m, n, k))
        if tile is not None:
            ahead, policy = tile
            rows = 32 if m == 32 else 64
            return GemmConfig(
                k, rows, ms=rows // 32, ns=2, la_w=ahead, la_a=ahead,
                weight_cache=policy,
            )
    if m <= 32:
        stream = envs.VLLM_ROCM_GLIMMER_STREAM_W4A8 and m <= 16
        policy = 2 if stream else 0
        head = (n, k) == (202048, 6656)
        if (
            envs.VLLM_ROCM_GLIMMER_INT4_TUNE_M16
            and m == 16
            and (n, k) in ((39936, 6656), (202048, 6656))
        ):
            return GemmConfig(k, 16, ns=2, la_w=5, la_a=4, weight_cache=policy)
        if envs.VLLM_ROCM_GLIMMER_SMALL_INT4_TILES:
            if (m == 16 and (n, k) == (39936, 6656)) or (
                head and (m == 16 or (m == 15 and stream))
            ):
                return GemmConfig(k, 16, ns=2, la_w=5, la_a=4, weight_cache=policy)
            if m == 16 and (n, k) == (6656, 19968):
                return GemmConfig(k, 16, la_w=5, la_a=4, weight_cache=policy)
        rows = next(r for r in (1, 4, 8, 16, 32) if m <= r)
        return GemmConfig(k, rows, weight_cache=policy)
    if (
        envs.VLLM_ROCM_GLIMMER_SMALL_INT4_TILES
        and m == 512
        and (n, k) in ((8704, 6656), (6656, 4096))
    ):
        return GemmConfig(k, 64, ms=2, ns=2, la_w=5, la_a=4)
    if k == 19968:
        if m >= 1024:
            return GemmConfig(k, 64, ms=2, ns=2, split=False, nw=2, la_w=2, la_a=2)
        return GemmConfig(k, 64, ms=2, la_w=3, la_a=3)
    if m <= 128:
        ahead = 3 if (n, k) == (8704, 6656) else 2
        return GemmConfig(k, 64, ms=2, la_w=ahead, la_a=ahead)
    if k == 4096 and m <= 256:
        return GemmConfig(k, 64, ms=2, ns=2, la_w=2, la_a=2)
    ns = 2 if n >= 39936 or m >= (2048 if k == 4096 else 1024) else 1
    return GemmConfig(k, 64, ms=2, ns=ns, la_w=5, la_a=4)


def pack(
    op: str, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-tile [N, K / 2] nibbles and interleave scale and offset. Same values.

    Each tile has layout `[K / 64][2 halves of 16 columns][32 rows][2 steps][8 bytes]`.
    """
    if op == "w4a16":
        return pack_w4a16(qw, ws, off, envs.VLLM_ROCM_GLIMMER_W4A16_MODE)
    n, half = qw.shape
    k = half * 2
    if qw.is_contiguous():
        from .int4_gfx950_triton import pack_w4a8_bytes

        out = pack_w4a8_bytes(qw)
    else:
        out = torch.empty_like(qw)
        rows = 4096
        for i in range(0, n, rows):
            q = qw[i : i + rows]
            b = q.reshape(-1, 4)
            lo, hi = b & 15, b >> 4
            # Byte j of a word holds columns j (low nibble) and j + 4 (high nibble).
            first = torch.stack((lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]), 1)
            second = torch.stack((lo[:, 2], hi[:, 2], lo[:, 3], hi[:, 3]), 1)
            b = (first | (second << 4)).view(-1, 32, k // 64, 2, 2, 8)
            out[i : i + rows] = b.permute(0, 2, 4, 1, 3, 5).reshape(q.shape)
    pair = torch.stack((ws, off), -1).view(n // 32, 32, k // GROUP, 2)
    pair = pair.transpose(1, 2).contiguous().view(n, k // GROUP, 2)
    return out, pair, off.new_empty(0)


def codes_row_major(qx: torch.Tensor) -> torch.Tensor:
    """Codes of `act_quant` in row-major order, for tests."""
    m, k = qx.shape
    tiles = [
        t.reshape(k // 16, -1, 16).transpose(0, 1).reshape(-1, k) for t in qx.split(32)
    ]
    return torch.cat(tiles)


def sums_row_major(sx: torch.Tensor) -> torch.Tensor:
    m, g = sx.shape
    tiles = [t.reshape(g, -1).t() for t in sx.view(torch.float32).split(32)]
    return torch.cat(tiles).to(torch.int32)


# --------------------------------------------------------------------------
# FlyDSL kernels
# --------------------------------------------------------------------------


@functools.cache
def _fly():
    """FlyDSL names and small helpers, imported on first use."""
    from types import SimpleNamespace

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops
    from flydsl._mlir.dialects import llvm
    from flydsl._mlir.dialects import rocdl as ops
    from flydsl.expr.typing import T
    from flydsl.expr.typing import Vector as Vec

    def call(ty, name, *args):
        return llvm.call_intrinsic(ty, name, [fx.as_ir_value(a) for a in args], [], [])

    def rsrc(addr, size):
        return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=size)

    def load(res, byte_off, width, soffset=None, cache_modifier=0):
        """Dwords at voffset + soffset bytes. Reads past the buffer give zero."""
        v = buffer_ops.buffer_load(
            res,
            byte_off // fx.Int32(4),
            vec_width=width,
            dtype=fx.Int32,
            cache_modifier=cache_modifier,
            soffset_bytes=None if soffset is None else fx.as_ir_value(soffset),
        )
        return fx.Int32(v) if width == 1 else Vec(v)

    def lds(base, byte_off, ty, align=4):
        ptr = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, align)
        p = fx.add_offset(fx.inttoptr(ptr, fx.Int32(base)), fx.Int32(byte_off))
        return fx.recast_iter(fx.PointerType.get(ty, fx.AddressSpace.Shared, align), p)

    def half(word, high):
        """One F16 half of a word as FP32."""
        word = fx.Int32(word)
        bits = word.shrui(fx.Int32(16)) if high else word
        return fx.Float32(bits.to(fx.Int16).bitcast(fx.Float16))

    def pair(a, b):
        return fx.as_ir_value(Vec.from_elements([a, b], fx.Float32))

    def bf16_word(v):
        """Two FP32 values to BF16 (round half to even), packed in a word."""
        lo, hi = (fx.BFloat16(fx.Float32(x)).bitcast(fx.Int16).to(fx.Int32) for x in v)
        return (lo & fx.Int32(0xFFFF)) | (hi << fx.Int32(16))

    return SimpleNamespace(
        flyc=flyc,
        fx=fx,
        ops=ops,
        T=T,
        Vec=Vec,
        call=call,
        rsrc=rsrc,
        load=load,
        lds=lds,
        half=half,
        pair=pair,
        bf16_word=bf16_word,
        buffer_store=buffer_ops.buffer_store,
        fma2=lambda a, b, c: call(T.vec(2, T.f32), "llvm.fma.v2f32", a, b, c),
        uniform=lambda v: fx.Int32(
            call(T.i32, "llvm.amdgcn.readfirstlane.i32", fx.Int32(v))
        ),
    )


@functools.cache
def build_gemm(c: GemmConfig, preload: bool = False):
    """The GEMM for one tile config. M and N are run-time values."""
    f = _fly()
    fx, Vec, T = f.fx, f.Vec, f.T
    from flydsl._mlir.ir import Attribute
    from flydsl.expr import const_expr, range_constexpr

    k, ms, ns = c.k, c.ms, c.ns
    groups, chunk = k // GROUP, _CHUNK[k]
    chunks = groups // chunk
    waves = chunks if c.split else c.mw * c.nw
    threads = waves * 64
    steps = GROUP // 32
    # At least 8 rows, so that lanes 32 to 63 need no branch around their stores:
    # LLVM would sink the whole FP32 part into it and spill registers.
    tile_bytes = max(c.rows, 8) * 32 * ns * 4
    # The words of a 32 x 32 block that hold live rows: lane bit 5 and the
    # register index select row (word // 4) * 8 + (lane // 32) * 4 + word % 4.
    quads = -(-min(c.rows, 32) // 8)
    per_quad = min(c.rows, 4)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, waves * tile_bytes, 16]

    name = (
        f"glimmer_w4a8_k{k}_r{c.rows}_m{ms}n{ns}_{'s' if c.split else 'w'}"
        f"{c.mw}x{c.nw}_la{c.la_w}_{c.la_a}"
    )

    if c.weight_cache:
        name += f"_cache{c.weight_cache}"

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
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        p_qw: fx.Int64,
        p_ws: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
    ):
        i32 = fx.Int32
        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = f.uniform(tid // i32(64))
        # Workgroups go round-robin to the XCDs. Keep all M blocks of one
        # weight tile on one XCD, so its L2 reads the tile once.
        wg = fx.block_idx.x
        slot = wg // i32(_XCDS)
        m_block = slot % m_blocks
        n_block = (slot // m_blocks) * i32(_XCDS) + wg % i32(_XCDS)
        if n_block < n_blocks:
            first_chunk = wave if const_expr(c.split) else i32(0)
            mw = i32(0) if const_expr(c.split) else wave // i32(c.nw)
            nw = i32(0) if const_expr(c.split) else wave % i32(c.nw)
            m_tile = (m_block * i32(c.mw) + mw) * i32(ms)
            n_tile = (n_block * i32(c.nw) + nw) * i32(ns)
            l32 = lane % i32(32)
            h = lane // i32(32)
            raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            lds_all = i32(fx.ptrtoint(raw))
            lds_own = lds_all + wave * i32(tile_bytes)

            qx = f.rsrc(p_qx, m_rows * i32(k))
            xs = f.rsrc(p_xs, m_rows * i32(4))
            sx = f.rsrc(p_sx, m_rows * i32(groups * 4))
            qw = f.rsrc(p_qw, n_cols * i32(k // 2))
            ws = f.rsrc(p_ws, n_cols * i32(groups * 4))
            y = f.rsrc(p_y, m_rows * n_cols * i32(2))

            # Tile base, rows in the tile, and the row each lane reads.
            row0, tile_rows, a_voff = [], [], []
            for a in range_constexpr(ms):
                r0 = (m_tile + i32(a)) * i32(32)
                left = m_rows - r0
                r = (left < i32(32)).select(left, i32(32))
                r = (r > i32(1)).select(r, i32(1))
                own = (l32 < r).select(l32, r - i32(1))
                row0.append(r0)
                tile_rows.append(r)
                a_voff.append(own * i32(16) + h * r * i32(16))

            def load_w(step64):
                off = first_chunk * i32(chunk * 4) + i32(step64)
                return [
                    f.load(
                        qw,
                        lane * i32(16),
                        4,
                        (n_tile + i32(b)) * i32(16 * k) + off * i32(1024),
                        cache_modifier=c.weight_cache,
                    )
                    for b in range_constexpr(ns)
                ]

            def load_a(step32):
                off = first_chunk * i32(chunk * 8) + i32(step32)
                return [
                    f.load(
                        qx,
                        a_voff[a],
                        4,
                        row0[a] * i32(k) + off * tile_rows[a] * i32(32),
                    )
                    for a in range_constexpr(ms)
                ]

            def load_sums(g):
                """Group sums of the live rows as FP32, four per quad."""
                g = first_chunk * i32(chunk) + i32(g)
                out = []
                for a in range_constexpr(ms):
                    for q in range_constexpr(quads):
                        base = row0[a] * i32(groups) + g * tile_rows[a] + i32(q * 8)
                        v = f.load(sx, h * i32(16), 4, base * i32(4))
                        out.append(
                            [
                                i32(v[j]).bitcast(fx.Float32)
                                for j in range_constexpr(per_quad)
                            ]
                        )
                return out

            def load_scales(g):
                g = first_chunk * i32(chunk) + i32(g)
                out = []
                for b in range_constexpr(ns):
                    base = (n_tile + i32(b)) * i32(groups * 128) + g * i32(128)
                    w = f.load(ws, l32 * i32(4), 1, base)
                    out.append((f.half(w, False), f.half(w, True)))
                return out

            mask = i32(0x0F0F0F0F)
            # INT32 sums that start at the bits of 1.5 * 2**23 read as FP32 values
            # 1.5 * 2**23 + D. That is exact here and replaces an int conversion.
            bias = fx.as_ir_value(Vec.filled(16, 0x4B400000, fx.Int32))
            unbias = fx.Float32(-12582912.0)
            unbias2 = Vec.filled(2, -12582912.0, fx.Float32)
            no_perm = Attribute.parse("#rocdl.mfma_perm_b<none>")
            total_g = chunk if c.split else groups
            n64, n32 = total_g * 4, total_g * 8
            w_q = {i: load_w(i) for i in range_constexpr(min(c.la_w, n64))}
            a_q = {i: load_a(i) for i in range_constexpr(min(c.la_a, n32))}
            s_q = {0: (load_sums(0), load_scales(0))}
            acc = {}

            def lds_addr(a, b, quad, j):
                row = i32(a * 32 + quad * 8 + j) + h * i32(4)
                return lds_own + (row * i32(32 * ns) + i32(b * 32) + l32) * i32(4)

            def flush(first):
                """Add this chunk's sums to the wave's LDS tile."""
                for (a, b, q, j), v in acc.items():
                    p = f.lds(lds_addr(a, b, q, j), i32(0), T.f32)
                    if const_expr(not first):
                        v = fx.Float32(fx.ptr_load(p, result_type=T.f32)) + v
                    fx.ptr_store(v, p)

            for g in range_constexpr(total_g):
                if const_expr(g + 1 < total_g):
                    s_q[g + 1] = (load_sums(g + 1), load_scales(g + 1))
                dot = {}
                for s in range_constexpr(steps):
                    i = g * steps + s
                    if const_expr(s % 2 == 0 and i // 2 + c.la_w < n64):
                        w_q[i // 2 + c.la_w] = load_w(i // 2 + c.la_w)
                    if const_expr(i + c.la_a < n32):
                        a_q[i + c.la_a] = load_a(i + c.la_a)
                    a_now = a_q.pop(i)
                    for b in range_constexpr(ns):
                        word = w_q[i // 2][b]
                        codes = []
                        for j in range_constexpr(2):
                            v = i32(word[2 * (s % 2) + j])
                            codes += [v & mask, v.shrui(i32(4)) & mask]
                        codes = fx.as_ir_value(Vec.from_elements(codes, fx.Int32))
                        for a in range_constexpr(ms):
                            old = dot.get((a, b))
                            if const_expr(old is None):
                                old = bias
                            dot[a, b] = f.ops.mfma_i32_32x32x32_i8_(
                                T.vec(16, T.i32),
                                fx.as_ir_value(a_now[a]),
                                codes,
                                old,
                                0,
                                0,
                                no_perm,
                            )
                sums, scales = s_q.pop(g)
                fresh = g % chunk == 0
                for b in range_constexpr(ns):
                    w_scale, w_off = scales[b]
                    w_scale2, w_off2 = f.pair(w_scale, w_scale), f.pair(w_off, w_off)
                    for a in range_constexpr(ms):
                        d = Vec(dot[a, b])
                        for q in range_constexpr(quads):
                            row_sum = sums[a * quads + q]
                            for j in range_constexpr(0, max(per_quad, 2), 2):
                                live = [e for e in (j, j + 1) if e < per_quad]
                                dd = [
                                    i32(d[q * 4 + e]).bitcast(fx.Float32) for e in live
                                ]
                                ss = [row_sum[e] for e in live]
                                old = [
                                    fx.Float32(0.0) if fresh else acc[a, b, q, e]
                                    for e in live
                                ]
                                if const_expr(len(live) == 1):
                                    t = fx.math.fma(w_off, ss[0], dd[0] + unbias)
                                    new = [fx.math.fma(w_scale, t, old[0])]
                                else:
                                    dd = Vec(f.pair(*dd)) + unbias2
                                    t = f.fma2(w_off2, f.pair(*ss), dd)
                                    v = Vec(f.fma2(w_scale2, t, f.pair(*old)))
                                    new = [fx.Float32(v[0]), fx.Float32(v[1])]
                                for e, v in zip(live, new):
                                    acc[a, b, q, e] = v
                if const_expr((g + 1) % chunk == 0):
                    flush(g < chunk)
            fx.gpu.barrier()

            # Sum the chunks in order, apply the row scale, store pairs.
            pairs = 16 * ns
            reads = chunks if c.split else 1
            count = c.rows * pairs
            pool = threads if c.split else 64
            for it in range_constexpr(-(-count // pool)):
                idx = (tid if const_expr(c.split) else lane) + i32(it * pool)
                r = idx // i32(pairs)
                col = (idx % i32(pairs)) * i32(2)
                row = m_tile * i32(32) + r
                out_n = n_tile * i32(32) + col
                if (idx < i32(count)) & (row < m_rows) & (out_n < n_cols):
                    at = (r * i32(32 * ns) + col) * i32(4)
                    base = lds_all if const_expr(c.split) else lds_own
                    v = [None, None]
                    for part in range_constexpr(reads):
                        for e in range_constexpr(2):
                            p = f.lds(base + at, i32(part * tile_bytes + e * 4), T.f32)
                            part_sum = fx.Float32(fx.ptr_load(p, result_type=T.f32))
                            v[e] = (
                                part_sum if const_expr(part == 0) else v[e] + part_sum
                            )
                    scale = f.load(xs, row * i32(4), 1).bitcast(fx.Float32)
                    word = f.bf16_word([v[0] * scale, v[1] * scale])
                    f.buffer_store(word, y, (row * n_cols + out_n) // i32(2))

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        p_qw: fx.Int64,
        p_ws: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_xs=p_xs,
            p_sx=p_sx,
            p_qw=p_qw,
            p_ws=p_ws,
            p_y=p_y,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@functools.cache
def build_large_m(
    k: int,
    bn: int,
    swizzle: bool,
    bm: int,
    ms: int,
    dma: bool,
    mfma16: bool,
    preload: bool = False,
):
    """Ping-pong two 128-K panels of the existing packed format in LDS.

    Both dense CDNA INT8 instructions perform 16384 products per wave.
    A 16x16 tile reads a 64-K quadrant rather than a 32-K half tile.
    """
    f = _fly()
    fx, Vec, T = f.fx, f.Vec, f.T
    from flydsl._mlir.dialects import arith, llvm, scf
    from flydsl._mlir.ir import Attribute, IndexType, InsertionPoint
    from flydsl.expr import const_expr, range_constexpr

    groups, chunk = k // GROUP, _CHUNK[k]
    tile_size = 16 if mfma16 else 32
    outputs = 4 if mfma16 else 16
    ns = 64 // tile_size
    a_tiles, b_tiles = bm // 32, bn // 32
    waves_n = bn // (tile_size * ns)
    threads = (bm // (tile_size * ms)) * waves_n * 64
    a_loads = a_tiles * 256 // threads
    b_loads = b_tiles * 128 // threads
    a_tile_bytes, b_tile_bytes = 32 * 128, 32 * 64
    a_bytes = a_tiles * a_tile_bytes
    panel_bytes = a_bytes + b_tiles * b_tile_bytes

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, 2 * panel_bytes, 16]

    def counted(count, initial, body):
        index = IndexType.get()
        lower, upper, step = [arith.ConstantOp(index, x).result for x in (0, count, 1)]
        loop = scf.ForOp(lower, upper, step, [fx.as_ir_value(v) for v in initial])
        with InsertionPoint(loop.body):
            iv = arith.IndexCastOp(T.i32, loop.induction_variable).result
            result = body(fx.Int32(iv), list(loop.inner_iter_args))
            scf.YieldOp([fx.as_ir_value(v) for v in result])
        return list(loop.results)

    @f.flyc.kernel(
        name=f"glimmer_w4a8_large_k{k}_{bm}x{bn}_ms{ms}_sw{int(swizzle)}_dma{int(dma)}_i{tile_size}",
        known_block_size=[threads, 1, 1],
    )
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
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        p_qw: fx.Int64,
        p_ws: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
    ):
        i32, f32 = fx.Int32, fx.Float32
        tid, wg = fx.thread_idx.x, fx.block_idx.x
        lane = tid % i32(64)
        wave = f.uniform(tid // i32(64))
        if const_expr(swizzle):
            slot = wg // i32(_XCDS)
            m_block = slot % m_blocks
            n_block = (slot // m_blocks) * i32(_XCDS) + wg % i32(_XCDS)
        else:
            m_block, n_block = wg // n_blocks, wg % n_blocks
        if n_block < n_blocks:
            row0, col0 = m_block * i32(bm), n_block * i32(bn)
            am = (wave // i32(waves_n)) * i32(ms)
            bn_wave = (wave % i32(waves_n)) * i32(ns)
            lane_col, lane_half = lane % i32(tile_size), lane // i32(tile_size)
            raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem = i32(fx.ptrtoint(raw))
            vec4 = T.vec(4, T.i32)
            qx = f.rsrc(p_qx, m_rows * i32(k))
            xs = f.rsrc(p_xs, m_rows * i32(4))
            sx = f.rsrc(p_sx, m_rows * i32(groups * 4))
            qw = f.rsrc(p_qw, n_cols * i32(k // 2))
            ws = f.rsrc(p_ws, n_cols * i32(groups * 4))
            y_ptr = fx.inttoptr(
                fx.PointerType.get(T.i16, fx.AddressSpace.Global, 2), p_y
            )

            def tile_rows(row):
                left = m_rows - row
                return (left < i32(32)).select(
                    (left > i32(1)).select(left, i32(1)), i32(32)
                )

            def store_lds(value, base, offset):
                ptr = fx.to_llvm_ptr(f.lds(base, offset, T.i32, 16))
                llvm.StoreOp(fx.as_ir_value(value), ptr, alignment=16)

            def load_lds(base, offset):
                ptr = fx.to_llvm_ptr(f.lds(base, offset, T.i32, 16))
                return llvm.LoadOp(vec4, ptr, alignment=16).result

            def transfer(resource, source, target, offset):
                if const_expr(dma):
                    ptr = fx.to_llvm_ptr(f.lds(target, f.uniform(offset), T.i32, 16))
                    f.ops.raw_ptr_buffer_load_lds(
                        fx.as_ir_value(resource),
                        ptr,
                        fx.as_ir_value(i32(16)),
                        fx.as_ir_value(source),
                        fx.as_ir_value(i32(0)),
                        fx.as_ir_value(i32(0)),
                    )
                else:
                    store_lds(f.load(resource, source, 4), target, offset)

            def stage(panel, target):
                for turn in range_constexpr(a_loads):
                    idx = tid + i32(turn * threads)
                    ar = row0 + idx // i32(a_tile_bytes // 16) * i32(32)
                    al = idx % i32(a_tile_bytes // 16)
                    count = tile_rows(ar)
                    own = al % i32(32)
                    own = (own < count).select(own, count - i32(1))
                    ds = (panel * i32(8) + al // i32(32)) * count + own
                    transfer(qx, ar * i32(k) + ds * i32(16), target, idx * i32(16))
                for turn in range_constexpr(b_loads):
                    idx = tid + i32(turn * threads)
                    tile = n_block * i32(b_tiles) + idx // i32(b_tile_bytes // 16)
                    offset = (idx % i32(b_tile_bytes // 16)) * i32(16)
                    source = tile * i32(16 * k) + panel * i32(b_tile_bytes) + offset
                    transfer(qw, source, target, i32(a_bytes) + idx * i32(16))

            def stage_barrier():
                if const_expr(dma):
                    fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()

            bias = Vec.filled(outputs, 0x4B400000, fx.Int32)
            unbias = Vec.filled(2, -12582912.0, f32)
            zero = Vec.filled(outputs, 0.0, f32)
            mask = i32(0x0F0F0F0F)
            no_perm = Attribute.parse("#rocdl.mfma_perm_b<none>")

            def multiply(base, dots):
                if const_expr(mfma16):
                    outer = lane_half // i32(2)
                    inner = lane_half % i32(2)
                    for w_step in range_constexpr(2):
                        a_values = []
                        for a in range_constexpr(ms):
                            at = am + i32(a)
                            ar = (
                                at // i32(2) * i32(a_tile_bytes)
                                + (i32(w_step * 2) + outer) * i32(1024)
                                + (inner * i32(32) + at % i32(2) * i32(16) + lane_col)
                                * i32(16)
                            )
                            a_values.append(load_lds(base, ar))
                        for b in range_constexpr(ns):
                            bt = bn_wave + i32(b)
                            byte = (
                                i32(a_bytes + w_step * 1024)
                                + bt // i32(2) * i32(b_tile_bytes)
                                + (inner * i32(32) + bt % i32(2) * i32(16) + lane_col)
                                * i32(16)
                                + outer * i32(8)
                            )
                            ptr = fx.to_llvm_ptr(f.lds(base, byte, T.i32, 8))
                            packed = Vec(
                                llvm.LoadOp(T.vec(2, T.i32), ptr, alignment=8).result
                            )
                            codes = []
                            for j in range_constexpr(2):
                                word = i32(packed[j])
                                codes += [word & mask, word.shrui(i32(4)) & mask]
                            weight = Vec.from_elements(codes, i32)
                            for a in range_constexpr(ms):
                                idx = a * ns + b
                                dots[idx] = f.ops.mfma_i32_16x16x64_i8_(
                                    T.vec(4, T.i32),
                                    fx.as_ir_value(a_values[a]),
                                    fx.as_ir_value(weight),
                                    fx.as_ir_value(dots[idx]),
                                    0,
                                    0,
                                    no_perm,
                                )
                else:
                    for w_step in range_constexpr(2):
                        packed = [
                            Vec(
                                load_lds(
                                    base,
                                    i32(a_bytes + w_step * 1024)
                                    + (bn_wave + i32(b)) * i32(b_tile_bytes)
                                    + lane * i32(16),
                                )
                            )
                            for b in range_constexpr(ns)
                        ]
                        for s in range_constexpr(2):
                            a_step = w_step * 2 + s
                            a_values = [
                                load_lds(
                                    base,
                                    i32(a_step * 1024)
                                    + (am + i32(a)) * i32(a_tile_bytes)
                                    + lane * i32(16),
                                )
                                for a in range_constexpr(ms)
                            ]
                            for b in range_constexpr(ns):
                                codes = []
                                for j in range_constexpr(2):
                                    word = i32(packed[b][2 * s + j])
                                    codes += [word & mask, word.shrui(i32(4)) & mask]
                                weight = Vec.from_elements(codes, i32)
                                for a in range_constexpr(ms):
                                    idx = a * ns + b
                                    dots[idx] = f.ops.mfma_i32_32x32x32_i8_(
                                        T.vec(16, T.i32),
                                        fx.as_ir_value(a_values[a]),
                                        fx.as_ir_value(weight),
                                        fx.as_ir_value(dots[idx]),
                                        0,
                                        0,
                                        no_perm,
                                    )
                return dots

            def group_body(g, acc):
                panel = g * i32(2)
                second = smem + i32(panel_bytes)
                stage(panel + i32(1), second)
                dots = multiply(smem, [bias] * (ms * ns))
                stage_barrier()
                next_panel = panel + i32(2)
                next_panel = (next_panel < i32(groups * 2)).select(next_panel, panel)
                stage(next_panel, smem)
                dots = multiply(second, dots)
                stage_barrier()

                out = []
                for a in range_constexpr(ms):
                    at = (am + i32(a)) * i32(tile_size)
                    ar = row0 + at // i32(32) * i32(32)
                    intra = at % i32(32)
                    count = tile_rows(ar)
                    sums = [
                        f.load(
                            sx,
                            (
                                ar * i32(groups)
                                + g * count
                                + intra
                                + lane_half * i32(4)
                                + i32(8 * q)
                            )
                            * i32(4),
                            4,
                        )
                        for q in range_constexpr(outputs // 4)
                    ]
                    for b in range_constexpr(ns):
                        col = (bn_wave + i32(b)) * i32(tile_size) + lane_col
                        bt = n_block * i32(b_tiles) + col // i32(32)
                        pair = f.load(
                            ws,
                            ((bt * i32(groups) + g) * i32(32) + col % i32(32)) * i32(4),
                            1,
                        )
                        scale, off = f.half(pair, False), f.half(pair, True)
                        scale2, off2 = f.pair(scale, scale), f.pair(off, off)
                        old, dot = Vec(acc[a * ns + b]), Vec(dots[a * ns + b])
                        result = []
                        for j in range_constexpr(0, outputs, 2):
                            d0, d1 = [i32(dot[j + e]).bitcast(f32) for e in (0, 1)]
                            s0, s1 = [
                                i32(sums[j // 4][j % 4 + e]).bitcast(f32)
                                for e in (0, 1)
                            ]
                            d = Vec(f.pair(d0, d1)) + unbias
                            corrected = f.fma2(off2, f.pair(s0, s1), d)
                            cur = Vec(
                                f.fma2(scale2, corrected, f.pair(old[j], old[j + 1]))
                            )
                            result.extend([f32(cur[0]), f32(cur[1])])
                        out.append(Vec.from_elements(result, f32))
                return out

            def chunk_body(c, total):
                def body(i, acc):
                    return group_body(c * i32(chunk) + i, acc)

                part = counted(chunk, [zero] * (ms * ns), body)
                return [Vec(t) + Vec(p) for t, p in zip(total, part)]

            stage(i32(0), smem)
            stage_barrier()
            total = counted(groups // chunk, [zero] * (ms * ns), chunk_body)
            for a in range_constexpr(ms):
                ar = row0 + (am + i32(a)) * i32(tile_size)
                for j in range_constexpr(outputs):
                    row = ar + lane_half * i32(4) + i32(8 * (j // 4) + j % 4)
                    scale = f.load(xs, row * i32(4), 1).bitcast(f32)
                    for b in range_constexpr(ns):
                        col = col0 + (bn_wave + i32(b)) * i32(tile_size) + lane_col
                        if (row < m_rows) & (col < n_cols):
                            value = f32(Vec(total[a * ns + b])[j]) * scale
                            p = fx.add_offset(y_ptr, row * n_cols + col)
                            fx.ptr_store(fx.BFloat16(value).bitcast(fx.Int16), p)

    @f.flyc.jit
    def launch(
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        p_qw: fx.Int64,
        p_ws: fx.Int64,
        p_y: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_qx=p_qx,
            p_xs=p_xs,
            p_sx=p_sx,
            p_qw=p_qw,
            p_ws=p_ws,
            p_y=p_y,
            m_rows=m_rows,
            n_cols=n_cols,
            m_blocks=m_blocks,
            n_blocks=n_blocks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def pick_swiglu_config(m: int, n: int, k: int) -> GemmConfig:
    """Select the gfx950 tile for paired gate+up SwiGLU matmul (M <= 32)."""
    stream = envs.VLLM_ROCM_GLIMMER_STREAM_W4A8 and m <= 16
    policy = 2 if stream else 0
    rows = next(r for r in (1, 4, 8, 16, 32) if m <= r)
    # Each workgroup owns 1 gate+up pair (2 B-tiles = 32 gate + 32 up cols).
    return GemmConfig(k, rows, ns=1, la_w=5, la_a=4, weight_cache=policy)


@functools.cache
def build_gemm_swiglu(c: GemmConfig, preload: bool = False):
    """Fused W4A8 gate+up matmul + BF16 SwiGLU + tile row-peak reduction.

    Pairs gate tile `n_block` and up tile `half_tiles + n_block` in the same
    workgroup so `qx`, `sx`, and `xs` are read once for both projections.
    Preserves the exact `_CHUNK[k]` FP32 accumulation order and BOTH BF16
    roundings (`gate_bf16`, `up_bf16`) before `silu_bf16_table(gate_bf16) * up_bf16`.
    Writes `h_bf16 [M, N/2]` and `peaks [M, N/64]` (max abs per 32-col tile).
    """
    f = _fly()
    fx, Vec, T = f.fx, f.Vec, f.T
    from flydsl._mlir.ir import Attribute
    from flydsl.expr import const_expr, range_constexpr

    k = c.k
    groups, chunk = k // GROUP, _CHUNK[k]
    chunks = groups // chunk
    waves = chunks
    threads = waves * 64
    steps = GROUP // 32
    # Two B-tiles (32 gate + 32 up columns) per row in LDS.
    tile_bytes = max(c.rows, 8) * 64 * 4
    quads = -(-min(c.rows, 32) // 8)
    per_quad = min(c.rows, 4)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, waves * tile_bytes, 16]

    name = f"glimmer_w4a8_swiglu_k{k}_r{c.rows}_la{c.la_w}_{c.la_a}"
    if c.weight_cache:
        name += f"_cache{c.weight_cache}"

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
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
    ):
        i32, f32 = fx.Int32, fx.Float32
        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = f.uniform(tid // i32(64))
        wg = fx.block_idx.x
        slot = wg // i32(_XCDS)
        m_block = slot % m_blocks
        n_block = (slot // m_blocks) * i32(_XCDS) + wg % i32(_XCDS)
        if n_block < n_blocks:
            first_chunk = wave
            m_tile = m_block
            half_n = n_cols // i32(2)
            half_tiles = half_n // i32(32)
            l32 = lane % i32(32)
            h = lane // i32(32)
            raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            lds_all = i32(fx.ptrtoint(raw))
            lds_own = lds_all + wave * i32(tile_bytes)

            qx = f.rsrc(p_qx, m_rows * i32(k))
            xs = f.rsrc(p_xs, m_rows * i32(4))
            sx = f.rsrc(p_sx, m_rows * i32(groups * 4))
            qw = f.rsrc(p_qw, n_cols * i32(k // 2))
            ws = f.rsrc(p_ws, n_cols * i32(groups * 4))
            lut = f.rsrc(p_lut, i32(2 * 65536))
            h_buf = f.rsrc(p_h, m_rows * half_n * i32(2))
            peaks_buf = f.rsrc(p_peaks, m_rows * n_blocks * i32(4))

            r0 = m_tile * i32(32)
            left = m_rows - r0
            tile_rows = (left < i32(32)).select(left, i32(32))
            tile_rows = (tile_rows > i32(1)).select(tile_rows, i32(1))
            own = (l32 < tile_rows).select(l32, tile_rows - i32(1))
            a_voff = own * i32(16) + h * tile_rows * i32(16)

            def load_w(step64):
                off = first_chunk * i32(chunk * 4) + i32(step64)
                return [
                    f.load(
                        qw,
                        lane * i32(16),
                        4,
                        (n_block + i32(b) * half_tiles) * i32(16 * k)
                        + off * i32(1024),
                        cache_modifier=c.weight_cache,
                    )
                    for b in range_constexpr(2)
                ]

            def load_a(step32):
                off = first_chunk * i32(chunk * 8) + i32(step32)
                return f.load(
                    qx,
                    a_voff,
                    4,
                    r0 * i32(k) + off * tile_rows * i32(32),
                )

            def load_sums(g):
                g = first_chunk * i32(chunk) + i32(g)
                out = []
                for q in range_constexpr(quads):
                    base = r0 * i32(groups) + g * tile_rows + i32(q * 8)
                    v = f.load(sx, h * i32(16), 4, base * i32(4))
                    out.append(
                        [i32(v[j]).bitcast(f32) for j in range_constexpr(per_quad)]
                    )
                return out

            def load_scales(g):
                g = first_chunk * i32(chunk) + i32(g)
                out = []
                for b in range_constexpr(2):
                    base = (
                        (n_block + i32(b) * half_tiles) * i32(groups * 128)
                        + g * i32(128)
                    )
                    w = f.load(ws, l32 * i32(4), 1, base)
                    out.append((f.half(w, False), f.half(w, True)))
                return out

            mask = i32(0x0F0F0F0F)
            bias = fx.as_ir_value(Vec.filled(16, 0x4B400000, fx.Int32))
            unbias = f32(-12582912.0)
            unbias2 = Vec.filled(2, -12582912.0, f32)
            no_perm = Attribute.parse("#rocdl.mfma_perm_b<none>")
            total_g = chunk
            n64, n32 = total_g * 4, total_g * 8
            w_q = {i: load_w(i) for i in range_constexpr(min(c.la_w, n64))}
            a_q = {i: load_a(i) for i in range_constexpr(min(c.la_a, n32))}
            s_q = {0: (load_sums(0), load_scales(0))}
            acc = {}

            def lds_addr(b, quad, j):
                row = i32(quad * 8 + j) + h * i32(4)
                return lds_own + (row * i32(64) + i32(b * 32) + l32) * i32(4)

            for g in range_constexpr(total_g):
                if const_expr(g + 1 < total_g):
                    s_q[g + 1] = (load_sums(g + 1), load_scales(g + 1))
                dot = {}
                for s in range_constexpr(steps):
                    i = g * steps + s
                    if const_expr(s % 2 == 0 and i // 2 + c.la_w < n64):
                        w_q[i // 2 + c.la_w] = load_w(i // 2 + c.la_w)
                    if const_expr(i + c.la_a < n32):
                        a_q[i + c.la_a] = load_a(i + c.la_a)
                    a_now = a_q.pop(i)
                    for b in range_constexpr(2):
                        word = w_q[i // 2][b]
                        codes = []
                        for j in range_constexpr(2):
                            v = i32(word[2 * (s % 2) + j])
                            codes += [v & mask, v.shrui(i32(4)) & mask]
                        codes = fx.as_ir_value(Vec.from_elements(codes, fx.Int32))
                        old = dot.get(b)
                        if const_expr(old is None):
                            old = bias
                        dot[b] = f.ops.mfma_i32_32x32x32_i8_(
                            T.vec(16, T.i32),
                            fx.as_ir_value(a_now),
                            codes,
                            old,
                            0,
                            0,
                            no_perm,
                        )
                sums, scales = s_q.pop(g)
                fresh = g == 0
                for b in range_constexpr(2):
                    w_scale, w_off = scales[b]
                    w_scale2, w_off2 = f.pair(w_scale, w_scale), f.pair(w_off, w_off)
                    d = Vec(dot[b])
                    for q in range_constexpr(quads):
                        row_sum = sums[q]
                        for j in range_constexpr(0, max(per_quad, 2), 2):
                            live = [e for e in (j, j + 1) if e < per_quad]
                            dd = [i32(d[q * 4 + e]).bitcast(f32) for e in live]
                            ss = [row_sum[e] for e in live]
                            old = [f32(0.0) if fresh else acc[b, q, e] for e in live]
                            if const_expr(len(live) == 1):
                                t = fx.math.fma(w_off, ss[0], dd[0] + unbias)
                                new = [fx.math.fma(w_scale, t, old[0])]
                            else:
                                dd = Vec(f.pair(*dd)) + unbias2
                                t = f.fma2(w_off2, f.pair(*ss), dd)
                                v = Vec(f.fma2(w_scale2, t, f.pair(*old)))
                                new = [f32(v[0]), f32(v[1])]
                            for e, v in zip(live, new):
                                acc[b, q, e] = v

            for (b, q, j), v in acc.items():
                p = f.lds(lds_addr(b, q, j), i32(0), T.f32)
                fx.ptr_store(v, p)
            fx.gpu.barrier()

            # Epilogue: 16 consecutive lanes per row own all 32 output columns
            # (2 columns per lane), so row-peak reduction stays in-wave via 4
            # ds_bpermute steps with zero extra LDS or barriers.
            rows_per_iter = threads // 16
            c_idx = lane % i32(16)
            col = c_idx * i32(2)
            out_n = n_block * i32(32) + col
            for it in range_constexpr(-(-c.rows // rows_per_iter)):
                r = i32(it * rows_per_iter) + tid // i32(16)
                row = r0 + r
                if (r < i32(c.rows)) & (row < m_rows):
                    at_gate = (r * i32(64) + col) * i32(4)
                    at_up = (r * i32(64) + i32(32) + col) * i32(4)
                    vg = [None, None]
                    vu = [None, None]
                    for part in range_constexpr(chunks):
                        for e in range_constexpr(2):
                            pg = f.lds(
                                lds_all + at_gate,
                                i32(part * tile_bytes + e * 4),
                                T.f32,
                            )
                            pu = f.lds(
                                lds_all + at_up,
                                i32(part * tile_bytes + e * 4),
                                T.f32,
                            )
                            sg = f32(fx.ptr_load(pg, result_type=T.f32))
                            su = f32(fx.ptr_load(pu, result_type=T.f32))
                            vg[e] = sg if const_expr(part == 0) else vg[e] + sg
                            vu[e] = su if const_expr(part == 0) else vu[e] + su
                    scale = f.load(xs, row * i32(4), 1).bitcast(f32)
                    h_codes = []
                    h_abs = []
                    for e in range_constexpr(2):
                        g_code = (
                            fx.BFloat16(vg[e] * scale).bitcast(fx.Int16).to(i32)
                            & i32(0xFFFF)
                        )
                        u_code = (
                            fx.BFloat16(vu[e] * scale).bitcast(fx.Int16).to(i32)
                            & i32(0xFFFF)
                        )
                        lut_word = f.load(lut, (g_code & i32(-2)) * i32(2), 1)
                        silu_bits = ((g_code & i32(1)) == i32(0)).select(
                            lut_word << i32(16), lut_word & i32(-65536)
                        )
                        u_f32 = (u_code << i32(16)).bitcast(f32)
                        h_f32 = silu_bits.bitcast(f32) * u_f32
                        hc = (
                            fx.BFloat16(h_f32).bitcast(fx.Int16).to(i32) & i32(0xFFFF)
                        )
                        h_codes.append(hc)
                        h_abs.append(
                            f32(
                                f.call(
                                    T.f32,
                                    "llvm.fabs.f32",
                                    (hc << i32(16)).bitcast(f32),
                                )
                            )
                        )
                    out_word = h_codes[0] | (h_codes[1] << i32(16))
                    f.buffer_store(out_word, h_buf, (row * half_n + out_n) // i32(2))
                    peak = f32(f.call(T.f32, "llvm.maxnum.f32", h_abs[0], h_abs[1]))
                    for distance in (1, 2, 4, 8):
                        peer = (lane ^ i32(distance)) << i32(2)
                        other = f.call(
                            T.i32, "llvm.amdgcn.ds.bpermute", peer, peak.bitcast(i32)
                        )
                        peak = f32(
                            f.call(
                                T.f32,
                                "llvm.maxnum.f32",
                                peak,
                                i32(other).bitcast(f32),
                            )
                        )
                    if c_idx == i32(0):
                        f.buffer_store(peak, peaks_buf, row * n_blocks + n_block)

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
        p_lut: fx.Int64,
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        grid: fx.Int32,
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
            p_lut=p_lut,
            p_h=p_h,
            p_peaks=p_peaks,
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


@functools.cache
def build_act_quant_from_peaks(k: int, peak_tiles: int, preload: bool = False):
    """Single-wave 1-input INT8 quantization using precomputed tile row peaks.

    Zero LDS, zero barriers, zero atomics. Each 64-lane wavefront handles 512
    columns (2 groups of 256: lanes 0..31 = group 0, lanes 32..63 = group 1).
    Uses exact IEEE-754 FP32 division `v / scale` and `roundeven`.
    """
    f = _fly()
    fx, T = f.fx, f.T
    from flydsl.expr import const_expr, range_constexpr

    groups = k // GROUP
    n_qblocks = -(-k // 512)
    vec4_peaks = peak_tiles % 4 == 0
    peak_iters = (
        -(-(peak_tiles // 4) // 64) if vec4_peaks else -(-peak_tiles // 64)
    )

    @f.flyc.kernel(
        name=f"glimmer_w4a8_peak_quant_k{k}_t{peak_tiles}",
        known_block_size=[64, 1, 1],
    )
    def kernel(
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
    ):
        i32, f32 = fx.Int32, fx.Float32
        lane = fx.thread_idx.x
        row = fx.block_idx.x
        block = fx.block_idx.y

        def maximum(a, b):
            return f32(f.call(T.f32, "llvm.maxnum.f32", a, b))

        peaks_row = f.rsrc(
            p_peaks + fx.Int64(row) * fx.Int64(peak_tiles * 4),
            i32(peak_tiles * 4),
        )
        h_row = f.rsrc(p_h + fx.Int64(row) * fx.Int64(2 * k), i32(2 * k))
        qx = f.rsrc(p_qx, m_rows * i32(k))
        xs = f.rsrc(p_xs, m_rows * i32(4))
        sx = f.rsrc(p_sx, m_rows * i32(groups * 4))

        peak = f32(0.0)
        if const_expr(vec4_peaks):
            for it in range_constexpr(peak_iters):
                v = f.load(peaks_row, (i32(it * 64) + lane) * i32(16), 4)
                for j in range_constexpr(4):
                    peak = maximum(peak, i32(v[j]).bitcast(f32))
        else:
            for it in range_constexpr(peak_iters):
                w = f.load(peaks_row, (i32(it * 64) + lane) * i32(4), 1)
                peak = maximum(peak, w.bitcast(f32))

        for distance in (1, 2, 4, 8, 16, 32):
            peer = (lane ^ i32(distance)) << i32(2)
            other = f.call(
                T.i32, "llvm.amdgcn.ds.bpermute", peer, peak.bitcast(i32)
            )
            peak = maximum(peak, i32(other).bitcast(f32))

        scale = maximum(peak / f32(127.0), f32(2.0**-24))
        scale = f32(fx.Float16(scale))

        col = block * i32(512) + lane * i32(8)
        h_words = f.load(h_row, col * i32(2), 4)
        vals = []
        for j in range_constexpr(4):
            w = i32(h_words[j])
            vals.append((w << i32(16)).bitcast(f32))
            vals.append((w & i32(-65536)).bitcast(f32))

        words, total = [], i32(0)
        for d in range_constexpr(2):
            word = i32(0)
            for j in range_constexpr(4):
                v = vals[4 * d + j]
                q = f32(f.call(T.f32, "llvm.roundeven.f32", v / scale))
                q = f32(f.call(T.f32, "llvm.minnum.f32", q, f32(127.0)))
                q = i32(maximum(q, f32(-127.0)))
                total = total + q
                word = word | ((q & i32(255)) << i32(8 * j))
            words.append(word)

        tile = row // i32(32)
        left = m_rows - tile * i32(32)
        rows = (left < i32(32)).select(left, i32(32))
        r = row % i32(32)
        if col < i32(k):
            unit = col // i32(16)
            sub = (lane & i32(1)) * i32(8)
            at = tile * i32(32 * k) + (unit * rows + r) * i32(16) + sub
            f.buffer_store(
                fx.as_ir_value(f.Vec.from_elements(words, i32)),
                qx,
                at // i32(4),
            )

        for distance in (1, 2, 4, 8, 16):
            peer = (lane ^ i32(distance)) << i32(2)
            other = i32(f.call(T.i32, "llvm.amdgcn.ds.bpermute", peer, total))
            total = total + other

        group = block * i32(2) + (lane // i32(32))
        if ((lane & i32(31)) == i32(0)) & (group < i32(groups)):
            f.buffer_store(
                f32(total),
                sx,
                tile * i32(32 * groups) + group * rows + r,
            )
        if (block == i32(0)) & (lane == i32(0)):
            f.buffer_store(scale, xs, row)

    @f.flyc.jit
    def launch(
        p_h: fx.Int64,
        p_peaks: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            p_h=p_h,
            p_peaks=p_peaks,
            p_qx=p_qx,
            p_xs=p_xs,
            p_sx=p_sx,
            m_rows=m_rows,
        ).launch(grid=(m_rows, n_qblocks, 1), block=(64, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def _large_m_tile(m: int, n: int) -> int:
    return 256 if (m // 128) * (n // 256) >= 128 else 128


# Cold graph winners on MI355X. Values are (CTA M, CTA N, M tiles/wave, swizzle).
# The opt-in deliberately covers the measured row counts and shapes.
_LARGE_M_CONFIGS = {
    (512, 6656, 4096): (64, 128, 1, True),
    (512, 6656, 19968): (64, 128, 1, False),
    (1024, 39936, 6656): (128, 256, 2, False),
    (1024, 6656, 19968): (128, 256, 2, True),
    (1024, 202048, 6656): (128, 256, 2, True),
    (2048, 39936, 6656): (128, 256, 2, False),
    (2048, 6656, 19968): (128, 256, 2, False),
    (2048, 202048, 6656): (128, 256, 2, True),
}


def w4a8_large_m(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    y: torch.Tensor,
    *,
    bn: int | None = None,
    swizzle: bool | None = None,
    bm: int = 128,
    dma: bool = True,
    mfma16: bool = True,
    ms: int | None = None,
) -> None:
    m, k = qx.shape
    n = ws.shape[0]
    bn = bn or _large_m_tile(m, n)
    ms = ms if ms is not None else (4 if mfma16 else 2)
    swizzle = m >= 512 if swizzle is None else swizzle
    m_blocks, n_blocks = -(-m // bm), -(-n // bn)
    grid_n = -(-n_blocks // _XCDS) * _XCDS if swizzle else n_blocks
    _run(
        build_large_m(k, bn, swizzle, bm, ms, dma, mfma16, preload=preload_enabled()),
        qx.data_ptr(),
        xs.data_ptr(),
        sx.data_ptr(),
        qw.data_ptr(),
        ws.data_ptr(),
        y.data_ptr(),
        m,
        n,
        m_blocks,
        n_blocks,
        grid_n * m_blocks,
    )


@functools.cache
def build_act_quant(
    k: int, gated: bool = False, silu_stage: str = "", preload: bool = False
):
    """Per-token INT8 codes, scale and group sums. One workgroup per row."""
    f = _fly()
    fx, T = f.fx, f.T
    from flydsl.expr import const_expr, range_constexpr

    silu = bool(silu_stage)
    block = 1024 if silu else k
    groups, units, waves = block // GROUP, block // 16, 1 if silu else 4
    tiles = -(-k // block)
    full_groups = k // GROUP
    threads = waves * 64
    turns = -(-units // threads)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, (groups + waves) * 4, 16]

    name = f"glimmer_gate_quant_k{k}" if gated else f"glimmer_act_quant_k{k}"

    if silu:
        name = f"glimmer_silu_{silu_stage}_k{k}"

    @f.flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
        p_gate: fx.Int64,
        p_lut: fx.Int64,
        gate_stride: fx.Int32,
        p_peaks: fx.Int64,
    ):
        i32, f32 = fx.Int32, fx.Float32
        tid = fx.thread_idx.x
        lane, wave = tid % i32(64), tid // i32(64)
        row = fx.block_idx.x
        offset = fx.block_idx.y * i32(block)
        if const_expr(silu):
            row_base = p_x + fx.Int64(row) * fx.Int64(4 * k)
            x = f.rsrc(row_base + fx.Int64(2 * k), i32(2 * k))
            gate = f.rsrc(row_base, i32(2 * k))
        else:
            x = f.rsrc(p_x + fx.Int64(row) * fx.Int64(2 * k), i32(2 * k))
            if const_expr(gated):
                gate = f.rsrc(
                    p_gate + fx.Int64(row) * fx.Int64(gate_stride) * fx.Int64(2),
                    i32(2 * k),
                )
        if const_expr(gated or silu):
            lut = f.rsrc(p_lut, i32(2 * 65536))
        if const_expr(silu):
            tile_peaks = f.rsrc(
                p_peaks + fx.Int64(row * i32(tiles * 4)), i32(tiles * 4)
            )
        qx = f.rsrc(p_qx, m_rows * i32(k))
        xs = f.rsrc(p_xs, m_rows * i32(4))
        sx = f.rsrc(p_sx, m_rows * i32(full_groups * 4))
        raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        lds0 = i32(fx.ptrtoint(raw))
        sums, peaks = lds0, lds0 + i32(groups * 4)

        def maximum(a, b):
            return f32(f.call(T.f32, "llvm.maxnum.f32", a, b))

        # A unit is 16 columns. Units past K read zeros and store nothing.
        values, peak = [], f32(0.0)
        for turn in range_constexpr(turns):
            unit = tid + i32(turn * threads)
            row_values = []
            for part in range_constexpr(2):
                at = (offset + unit * i32(16)) * i32(2) + i32(part * 16)
                v = f.load(x, at, 4)
                if const_expr(gated or silu):
                    gates = f.load(gate, at, 4)

                def gate_product(value, code):
                    word = f.load(lut, (code & i32(-2)) * i32(2), 1)
                    bits = ((code & i32(1)) == i32(0)).select(
                        word << i32(16), word & i32(-65536)
                    )
                    return f32(fx.BFloat16(value * bits.bitcast(f32)))

                for j in range_constexpr(4):
                    w = i32(v[j])
                    lo = (w << i32(16)).bitcast(f32)
                    hi = (w & i32(-65536)).bitcast(f32)
                    if const_expr(gated or silu):
                        g = i32(gates[j])
                        lo = gate_product(lo, g & i32(65535))
                        hi = gate_product(hi, g.shrui(i32(16)))
                    row_values.extend([lo, hi])
            if const_expr(silu_stage != "emit"):
                for v in row_values:
                    peak = maximum(peak, f32(f.call(T.f32, "llvm.fabs.f32", v)))
            values.append(row_values)
        if const_expr(silu_stage != "emit"):
            for d in (1, 2, 4, 8, 16, 32):
                peer = (lane ^ i32(d)) << i32(2)
                other = f.call(
                    T.i32, "llvm.amdgcn.ds.bpermute", peer, peak.bitcast(fx.Int32)
                )
                peak = maximum(peak, i32(other).bitcast(f32))
        if const_expr(silu_stage == "peak"):
            if tid == i32(0):
                f.buffer_store(peak, tile_peaks, fx.block_idx.y)
        else:
            if const_expr(not silu):  # noqa: SIM102
                if lane == i32(0):
                    fx.ptr_store(peak, f.lds(peaks, wave * i32(4), T.f32))
            if tid < i32(groups):
                fx.ptr_store(i32(0), f.lds(sums, tid * i32(4), T.i32))
            fx.gpu.barrier()
            peak = f32(0.0)
            if const_expr(silu):
                for i in range_constexpr(tiles):
                    peak = maximum(peak, f.load(tile_peaks, i32(i * 4), 1).bitcast(f32))
            else:
                for w in range_constexpr(waves):
                    p = f.lds(peaks, i32(w * 4), T.f32)
                    peak = maximum(peak, f32(fx.ptr_load(p, result_type=T.f32)))
            scale = maximum(peak / f32(127.0), f32(2.0**-24))
            scale = f32(fx.Float16(scale))
            inverse = f32(1.0) / scale

            tile = row // i32(32)
            left = m_rows - tile * i32(32)
            rows = (left < i32(32)).select(left, i32(32))
            r = row % i32(32)
            for turn in range_constexpr(turns):
                unit = tid + i32(turn * threads)
                if (unit < i32(units)) & (offset + unit * i32(16) < i32(k)):
                    words, total = [], i32(0)
                    for d in range_constexpr(4):
                        word = i32(0)
                        for j in range_constexpr(4):
                            # For subnormal F16 scales x * (1 / s) can miss a tie.
                            # One residual step gives the correctly rounded x / s.
                            v = values[turn][4 * d + j]
                            q = v * inverse
                            q = fx.math.fma(fx.math.fma(-q, scale, v), inverse, q)
                            q = f32(f.call(T.f32, "llvm.roundeven.f32", q))
                            q = f32(f.call(T.f32, "llvm.minnum.f32", q, f32(127.0)))
                            q = i32(maximum(q, f32(-127.0)))
                            total = total + q
                            byte = q if j == 3 else q & i32(255)
                            word = word | (byte << i32(8 * j))
                        words.append(word)
                    at = tile * i32(32 * k) + (
                        (offset // i32(16) + unit) * rows + r
                    ) * i32(16)
                    f.buffer_store(
                        fx.as_ir_value(f.Vec.from_elements(words, fx.Int32)),
                        qx,
                        at // i32(4),
                    )
                    fx.atomic_add(
                        f.lds(sums, (unit // i32(16)) * i32(4), T.i32),
                        total,
                        syncscope=fx.rocdl.SyncScope.Workgroup,
                    )
            fx.gpu.barrier()
            if (tid < i32(groups)) & (offset // i32(GROUP) + tid < i32(full_groups)):
                v = i32(
                    fx.ptr_load(f.lds(sums, tid * i32(4), T.i32), result_type=T.i32)
                )
                f.buffer_store(
                    f32(v),
                    sx,
                    tile * i32(32 * full_groups)
                    + (offset // i32(GROUP) + tid) * rows
                    + r,
                )
            if (tid == i32(0)) & (fx.block_idx.y == i32(0)):
                f.buffer_store(scale, xs, row)

    @f.flyc.jit
    def launch(
        p_x: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        m_rows: fx.Int32,
        p_gate: fx.Int64,
        p_lut: fx.Int64,
        gate_stride: fx.Int32,
        p_peaks: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            p_x, p_qx, p_xs, p_sx, m_rows, p_gate, p_lut, gate_stride, p_peaks
        ).launch(grid=(m_rows, tiles, 1), block=(threads, 1, 1), stream=stream)

    return preload_kernargs(launch, force=preload)


def _run(launch, *args) -> None:
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    _run_compiled(launch, *args, torch.cuda.current_stream())


def act_quant(
    x: torch.Tensor, gate: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Codes INT8, scales FP32 and sums of BF16 x [M, K], in tiles of 32 rows."""
    m, k = x.shape
    if x.data_ptr() % 4:
        x = x.clone()
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.int32)
    if m:
        lut = None
        if gate is not None:
            from .int4_quant_fusion import sigmoid_bf16_table

            lut = sigmoid_bf16_table(x.device)
        _run(
            build_act_quant(k, gate is not None, preload=preload_enabled()),
            x.data_ptr(),
            qx.data_ptr(),
            xs.data_ptr(),
            sx.data_ptr(),
            m,
            gate.data_ptr() if gate is not None else 0,
            lut.data_ptr() if lut is not None else 0,
            gate.stride(0) if gate is not None else 0,
            0,
        )
    return qx, xs, sx


def silu_tiled_act_quant(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two FlyDSL passes keep the checkpoint's per-token INT8 scale."""
    from .int4_quant_fusion import silu_bf16_table

    m, cols = x.shape
    k = cols // 2
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.int32)
    peaks = x.new_empty((m, -(-k // 1024)), dtype=torch.float32)
    lut = silu_bf16_table(x.device)
    for stage in ("peak", "emit"):
        _run(
            build_act_quant(k, silu_stage=stage, preload=preload_enabled()),
            x.data_ptr(),
            qx.data_ptr(),
            xs.data_ptr(),
            sx.data_ptr(),
            m,
            0,
            lut.data_ptr(),
            0,
            peaks.data_ptr(),
        )
    return qx, xs, sx


def w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor | None = None,
    config: GemmConfig | None = None,
) -> torch.Tensor:
    """Codes and sums from `act_quant`, weights from `pack` -> BF16 [M, N]."""
    m, k = qx.shape
    n = ws.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    # Buffer offsets are 32 bits: keep each launch below 2 GiB of output.
    rows = max(32, (2**30 // n) // 32 * 32)
    for i in range(0, m, rows):
        part = min(rows, m - i)
        if config is None and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5:
            from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
                int4_midm_v5_w4a8,
                select_v5_gemm_tile,
            )

            v5_tile = select_v5_gemm_tile(part, n, k)
            if v5_tile is not None:
                int4_midm_v5_w4a8(
                    qx[i : i + part],
                    xs[i : i + part],
                    sx[i : i + part],
                    qw,
                    ws,
                    y=y[i : i + part],
                    tile_name=v5_tile,
                )
                continue
        if config is None and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4:
            from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
                int4_midm_v4_w4a8,
                select_v4_gemm_tile,
            )

            v4_tile = select_v4_gemm_tile(part, n, k)
            if v4_tile is not None:
                int4_midm_v4_w4a8(
                    qx[i : i + part],
                    xs[i : i + part],
                    sx[i : i + part],
                    qw,
                    ws,
                    y=y[i : i + part],
                    tile_name=v4_tile,
                )
                continue
        if config is None and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
            from vllm.models.muse_glimmer.amd.int4_mi355x_midm_i8_v3_flydsl import (
                int4_midm_i8_v3_w4a8,
                select_v3_gemm_tile,
            )

            v3_tile = select_v3_gemm_tile(part, n, k)
            if v3_tile is not None:
                int4_midm_i8_v3_w4a8(
                    qx[i : i + part],
                    xs[i : i + part],
                    sx[i : i + part],
                    qw,
                    ws,
                    y[i : i + part],
                    tile_name=v3_tile,
                )
                continue
        if config is None and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
            from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_gfx950_flydsl import (
                int4_highm_i8_v2_w4a8,
                select_v2_gemm_tile,
            )

            v2_tile = select_v2_gemm_tile(part, n, k)
            if v2_tile is not None:
                int4_highm_i8_v2_w4a8(
                    qx[i : i + part],
                    xs[i : i + part],
                    sx[i : i + part],
                    qw,
                    ws,
                    y[i : i + part],
                    tile_name=v2_tile,
                )
                continue
        if config is None and envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8:
            from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
                int4_highm_i8_w4a8,
                select_gemm_tile,
            )

            highm_tile = select_gemm_tile(part, n, k)
            if highm_tile is not None:
                int4_highm_i8_w4a8(
                    qx[i : i + part],
                    xs[i : i + part],
                    sx[i : i + part],
                    qw,
                    ws,
                    y[i : i + part],
                    tile_name=highm_tile,
                )
                continue
        if config is None and envs.VLLM_ROCM_GLIMMER_INT4_LARGEM:
            large = _LARGE_M_CONFIGS.get((part, n, k))
            if large is not None:
                bm, bn, ms, swizzle = large
                w4a8_large_m(
                    qx[i : i + part],
                    xs[i : i + part],
                    sx[i : i + part],
                    qw,
                    ws,
                    y[i : i + part],
                    bm=bm,
                    bn=bn,
                    ms=ms,
                    swizzle=swizzle,
                    mfma16=False,
                )
                continue
        c = config or pick_config(part, n, k)
        m_blocks = -(-part // (32 * c.ms * c.mw))
        n_blocks = -(-n // (32 * c.ns * c.nw))
        _run(
            build_gemm(c, preload=preload_enabled()),
            qx[i:].data_ptr(),
            xs[i:].data_ptr(),
            sx[i:].data_ptr(),
            qw.data_ptr(),
            ws.data_ptr(),
            y[i:].data_ptr(),
            part,
            n,
            m_blocks,
            n_blocks,
            -(-n_blocks // _XCDS) * _XCDS * m_blocks,
        )
    return y


def w4a8_swiglu(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor | None = None,
    config: GemmConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused W4A8 gate+up matmul + BF16 SwiGLU + tile row-peak reduction.

    Returns `(h_bf16 [M, N/2], peaks [M, N/64])` matching unfused
    `w4a8(gate_up) -> silu_and_mul` bit-for-bit.
    """
    from vllm.models.muse_glimmer.amd.int4_quant_fusion import silu_bf16_table

    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    n_blocks = half_n // 32
    h = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, n_blocks), dtype=torch.float32)
    if m == 0:
        return h, peaks
    lut = silu_bf16_table(qx.device)
    rows = max(32, (2**30 // half_n) // 32 * 32)
    for i in range(0, m, rows):
        part = min(rows, m - i)
        c = config or pick_swiglu_config(part, n, k)
        m_blocks = -(-part // 32)
        grid = -(-n_blocks // _XCDS) * _XCDS * m_blocks
        _run(
            build_gemm_swiglu(c, preload=preload_enabled()),
            qx[i:].data_ptr(),
            qw.data_ptr(),
            sx[i:].data_ptr(),
            ws.data_ptr(),
            part,
            n,
            m_blocks,
            n_blocks,
            xs[i:].data_ptr(),
            lut.data_ptr(),
            h[i:].data_ptr(),
            peaks[i:].data_ptr(),
            grid,
        )
    return h, peaks


def act_quant_from_peaks(
    h: torch.Tensor, peaks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16 `h [M, K]` to tiled INT8 `(qx, xs, sx)` using `peaks`."""
    m, k = h.shape
    if h.data_ptr() % 4:
        h = h.clone()
    if peaks.data_ptr() % 4 or not peaks.is_contiguous():
        peaks = peaks.contiguous()
    qx = h.new_empty((m, k), dtype=torch.int8)
    xs = h.new_empty((m,), dtype=torch.float32)
    sx = h.new_empty((m, k // GROUP), dtype=torch.int32)
    if m:
        _run(
            build_act_quant_from_peaks(
                k, peaks.shape[1], preload=preload_enabled()
            ),
            h.data_ptr(),
            peaks.data_ptr(),
            qx.data_ptr(),
            xs.data_ptr(),
            sx.data_ptr(),
            m,
        )
    return qx, xs, sx


def w4a8_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused W4A8 gate+up + SwiGLU + tiled INT8 act_quant for `down_proj`.

    Uses the 2-kernel fused path (`glimmer_w4a8_swiglu_*` +
    `glimmer_w4a8_peak_quant_*`) for `0 < M <= 32` and falls back to the
    unfused `w4a8` + `silu_and_mul_int4_act_quant` path for `M > 32`.
    """
    m = qx.shape[0]
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    if m <= 32 and envs.VLLM_ROCM_GLIMMER_FUSED_GATE_UP_SWIGLU:
        h, peaks = w4a8_swiglu(qx, xs, sx, qw, ws, off)
        return act_quant_from_peaks(h, peaks)
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
            int4_midm_v5_fused_swiglu_quant,
            select_v5_fused_swiglu_tile,
        )

        stname = select_v5_fused_swiglu_tile(m, half_n, qx.shape[1])
        if stname is not None:
            return int4_midm_v5_fused_swiglu_quant(
                qx, xs, sx, qw, ws, tile_name=stname
            )
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
            int4_midm_v4_fused_swiglu_quant,
            select_v4_fused_swiglu_tile,
        )

        stname = select_v4_fused_swiglu_tile(m, half_n, qx.shape[1])
        if stname is not None:
            return int4_midm_v4_fused_swiglu_quant(
                qx, xs, sx, qw, ws, tile_name=stname
            )
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_i8_v3_flydsl import (
            int4_midm_i8_v3_fused_swiglu_quant,
            select_v3_fused_swiglu_tile,
        )

        stname = select_v3_fused_swiglu_tile(m, half_n, qx.shape[1])
        if stname is not None:
            return int4_midm_i8_v3_fused_swiglu_quant(
                qx, xs, sx, qw, ws, tile_name=stname
            )
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_gfx950_flydsl import (
            int4_highm_i8_v2_fused_swiglu_quant,
            select_v2_fused_swiglu_tile,
        )

        stname = select_v2_fused_swiglu_tile(m, half_n, qx.shape[1])
        if stname is not None:
            return int4_highm_i8_v2_fused_swiglu_quant(
                qx, xs, sx, qw, ws, tile_name=stname
            )
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
            int4_highm_i8_fused_swiglu_quant,
            select_fused_swiglu_tile,
        )

        stname = select_fused_swiglu_tile(m, half_n, qx.shape[1])
        if stname is not None:
            return int4_highm_i8_fused_swiglu_quant(
                qx, xs, sx, qw, ws, tile_name=stname
            )
    from vllm.models.muse_glimmer.amd.int4_quant_fusion import (
        silu_and_mul_int4_act_quant as triton_silu_quant,
    )

    gate_up = w4a8(qx, xs, sx, qw, ws, off)
    return triton_silu_quant(gate_up, tiled=True)


def warm_up_swiglu(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile all `M <= 32` and High-M fused SwiGLU + peak-quant specializations."""
    if qw.dtype == torch.bfloat16:
        return
    n, k = qw.shape[0], 2 * qw.shape[1]
    if envs.VLLM_ROCM_GLIMMER_FUSED_GATE_UP_SWIGLU:
        configs = {pick_swiglu_config(m, n, k) for m in (1, 4, 8, 15, 16, 32)}
        for config in sorted(configs, key=lambda c: (c.rows, c.weight_cache, c.la_w)):
            x = torch.zeros((config.rows, k), dtype=torch.bfloat16, device=qw.device)
            qx, xs, sx = act_quant(x)
            h, peaks = w4a8_swiglu(qx, xs, sx, qw, ws, off, config=config)
            act_quant_from_peaks(h, peaks)
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
            warm_up_int4_midm_v5,
        )

        warm_up_int4_midm_v5(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
            warm_up_int4_midm_v4,
        )

        warm_up_int4_midm_v4(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_i8_v3_flydsl import (
            warm_up_int4_midm_i8_v3,
        )

        warm_up_int4_midm_i8_v3(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_gfx950_flydsl import (
            warm_up_int4_highm_i8_v2,
        )

        warm_up_int4_highm_i8_v2(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
            warm_up_int4_highm_i8,
        )

        warm_up_int4_highm_i8(qw.device, shapes=((n, k),))


def pack_w4a16(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, half = qw.shape
    k = 2 * half
    if mode in ("auto", "bf16_cache"):
        from .int4_gfx950_triton import dequant_bf16_cache

        cache = dequant_bf16_cache(qw, ws, off)
        if envs.VLLM_ROCM_GLIMMER_SKINNY_W4A16:
            return cache, qw, torch.cat((ws, off), dim=0)
        return cache, ws, off.new_empty(0)
    packed = (
        qw.view(n // 16, 16, k // 32, 4, 4)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view_as(qw)
    )
    pair = torch.stack((ws, off), -1).view(n // 16, 16, k // GROUP, 2)
    pair = pair.transpose(1, 2).contiguous().view(n, k // GROUP, 2)
    return packed, pair, off.new_empty(0)


@functools.cache
def _build_w4a16(k: int):
    f = _fly()
    fx, T, Vec = f.fx, f.T, f.Vec
    from flydsl._mlir.dialects import llvm
    from flydsl._mlir.ir import Attribute
    from flydsl.expr import range_constexpr

    chunk = _DRAFT_CHUNK[k]
    splits = k // (GROUP * chunk)
    groups = k // GROUP

    @f.flyc.kernel(name=f"glimmer_w4a16_k{k}", known_block_size=[64, 1, 1])
    def kernel(
        px: fx.Int64,
        pw: fx.Int64,
        ps: fx.Int64,
        py: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
    ):
        i = fx.Int32
        lane = fx.thread_idx.x
        col, part = lane % i(16), lane // i(16)
        tile, row0, split = fx.block_idx.x, fx.block_idx.y * i(16), fx.block_idx.z
        row = row0 + col
        x = f.rsrc(px, m * i(k * 2))
        w = f.rsrc(pw, n * i(k // 2))
        s = f.rsrc(ps, n * i(groups * 4))
        out = f.rsrc(py, i(splits) * m * n * i(4))
        acc = fx.make_rmem_tensor(4, fx.Float32)
        acc.fill(0.0)
        no_perm = Attribute.parse("#rocdl.mfma_perm_b<none>")
        for local_g in range(chunk):
            g = split * i(chunk) + local_g
            factor = f.load(s, (tile * i(groups * 16) + g * i(16) + col) * i(4), 1)
            scale, offset = f.half(factor, False), f.half(factor, True)
            for step in range_constexpr(8):
                block = g * i(8) + i(step)
                at = row * i(k * 2) + block * i(64) + part * i(16)
                a = llvm.bitcast(T.vec(8, T.bf16), fx.as_ir_value(f.load(x, at, 4)))
                word = f.load(
                    w,
                    tile * i(k * 8) + block * i(256) + (part * i(16) + col) * i(4),
                    1,
                )
                values = [
                    fx.BFloat16(
                        (fx.Float32(word.shrui(i(j * 4)) & i(15)) + offset) * scale
                    )
                    for j in range_constexpr(8)
                ]
                b = llvm.bitcast(
                    T.vec(8, T.bf16),
                    fx.as_ir_value(Vec.from_elements(values, fx.BFloat16)),
                )
                prev = fx.as_ir_value(
                    Vec.from_elements(
                        [fx.Float32(acc[j]) for j in range(4)], fx.Float32
                    )
                )
                result = Vec(
                    f.ops.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), a, b, prev, 0, 0, no_perm
                    ).result
                )
                for j in range_constexpr(4):
                    acc[j] = result[j]
        for j in range_constexpr(4):
            dst_row = row0 + part * i(4) + i(j)
            if dst_row < m:
                index = (split * m + dst_row) * n + tile * i(16) + col
                f.buffer_store(fx.Float32(acc[j]), out, index)

    @f.flyc.jit
    def launch(
        x: fx.Int64,
        w: fx.Int64,
        s: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, w, s, y, m, n).launch(
            grid=(grid_n, grid_m, splits), block=(64,), stream=stream
        )

    return launch


def w4a16_mode(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor, mode: str
) -> torch.Tensor:
    m, k = x.shape
    n = ws.shape[0]
    if mode in ("auto", "bf16_cache"):
        if ws.dtype == torch.uint8 and 0 < m <= 16:
            from vllm.models.muse_glimmer.amd.int4_skinny import packed_w4a16

            return packed_w4a16(x, ws, off)
        return F.linear(x, qw)
    if not m:
        return x.new_empty((m, n))
    x = x.contiguous()
    if x.data_ptr() % 4:
        x = x.clone()
    partial = x.new_empty((k // (GROUP * _DRAFT_CHUNK[k]), m, n), dtype=torch.float32)
    if mode == "triton":
        from vllm.models.muse_glimmer.amd.int4_gfx950_triton import w4a16_triton

        w4a16_triton(x, qw, ws, partial, _DRAFT_CHUNK[k])
    else:
        _run(
            _build_w4a16(k),
            x.data_ptr(),
            qw.data_ptr(),
            ws.data_ptr(),
            partial.data_ptr(),
            m,
            n,
            n // 16,
            (m + 15) // 16,
        )
    return partial.sum(dim=0, dtype=torch.float32).to(x.dtype)


def w4a16(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    return w4a16_mode(x, qw, ws, off, envs.VLLM_ROCM_GLIMMER_W4A16_MODE)


def supports(op: str, n: int, k: int) -> bool:
    return n > 0 and (
        (op == "w4a8" and k in _CHUNK and n % 32 == 0)
        or (op == "w4a16" and k in _DRAFT_CHUNK and n % 16 == 0)
    )


def warm_up(op: str, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Compile each tile before graph capture or the first request."""
    if op == "w4a16":
        k = qw.shape[1] if qw.dtype == torch.bfloat16 else ws.shape[1] * GROUP
        rows = (1, 4, 8, 16, 32, 64, 128, 256, 512)
        if qw.dtype == torch.bfloat16 and ws.dtype == torch.uint8:
            rows = (*range(1, 17), 32, 64, 128, 256, 512)
        for m in rows:
            w4a16(
                torch.zeros((m, k), dtype=torch.bfloat16, device=qw.device), qw, ws, off
            )
        return
    n, k = qw.shape[0], 2 * qw.shape[1]
    # M=64 already covers the 64-row medium tiles. Also sample the
    # generic (128, 256] region before the medium M=256 override can
    # hide the default K=4096 two-N-tile configuration.
    warmup_rows = (1, 4, 8, 15, 16, 32, 64, 128, 129, 256, 512, 1024, 2048)
    configs = {pick_config(m, n, k) for m in warmup_rows}
    for config in sorted(configs, key=lambda c: (c.rows, c.ns, c.split, c.la_w)):
        x = torch.zeros((config.rows, k), dtype=torch.bfloat16, device=qw.device)
        w4a8(*act_quant(x), qw, ws, off, config=config)
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V5:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v5_flydsl import (
            warm_up_int4_midm_v5,
        )

        warm_up_int4_midm_v5(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V4:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_v4_flydsl import (
            warm_up_int4_midm_v4,
        )

        warm_up_int4_midm_v4(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_MIDM_V3:
        from vllm.models.muse_glimmer.amd.int4_mi355x_midm_i8_v3_flydsl import (
            warm_up_int4_midm_i8_v3,
        )

        warm_up_int4_midm_i8_v3(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8_V2:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_v2_gfx950_flydsl import (
            warm_up_int4_highm_i8_v2,
        )

        warm_up_int4_highm_i8_v2(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_MI355X_INT4_HIGHM_I8:
        from vllm.models.muse_glimmer.amd.int4_highm_i8_gfx950_flydsl import (
            warm_up_int4_highm_i8,
        )

        warm_up_int4_highm_i8(qw.device, shapes=((n, k),))
    if envs.VLLM_ROCM_GLIMMER_INT4_LARGEM:
        for m in (512, 1024, 2048):
            if (m, n, k) in _LARGE_M_CONFIGS:
                x = torch.zeros((m, k), dtype=torch.bfloat16, device=qw.device)
                w4a8(*act_quant(x), qw, ws, off)
    if envs.VLLM_ROCM_GLIMMER_INT4_FUSE_QUANT and k == 6656 and n in (19968, 39936):
        from vllm.models.muse_glimmer.amd.int4_quant_fusion import (
            silu_and_mul_int4_act_quant,
        )

        # Warm the [33, 383] dead zone between tiled-SiLU (M<=32) and BF16 cache.
        silu_and_mul_int4_act_quant(
            torch.zeros((64, n), dtype=torch.bfloat16, device=qw.device),
            tiled=True,
        )


KERNELS = Int4Kernels(
    act_quant=act_quant,
    w4a8=w4a8,
    w4a16=w4a16,
    supports=supports,
    pack=pack,
    warm_up=warm_up,
    w4a8_swiglu_quant=w4a8_swiglu_quant,
    warm_up_swiglu=warm_up_swiglu,
)
