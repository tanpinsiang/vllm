# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1201 DFlash W4A16, 17..96 rows. Uses the existing RDNA4 packed layout.

DRAFTER_V4=1 selects shared weights. DRAFTER_V4_SPEC overrides individual
routes, e.g. "fc:32=reg,tp2_gu:m96=lds,o=off". Exact rows precede buckets
(m32, m64, m96), then op defaults. The two schedules use the same arithmetic.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from . import int4_rdna_drafter_w4a16_v3_flydsl as v3
from .int4_rdna_drafter_w4a16_v3_flydsl import (
    _at,
    _fma,
    _gep32,
    _i32,
    _lds_barrier,
    _perm,
    _raw,
    _ty,
    _vec,
)

SHAPES = {
    1: dict(
        fc=(6656, 33280),
        qkv=(6144, 6656),
        o=(6656, 4096),
        gu=(39936, 6656),
        down=(6656, 19968),
    ),
    2: dict(
        fc=(3328, 33280),
        qkv=(3072, 6656),
        o=(6656, 2048),
        gu=(19968, 6656),
        down=(6656, 9984),
    ),
}
_OPS = {shape: op for shapes in SHAPES.values() for op, shape in shapes.items()}


class Schedule(NamedTuple):
    design: str
    bucket: int
    mode: str
    parts: int
    fused: bool


@functools.cache
def _spec(value: str):
    if value in ("", "auto"):
        return {}
    entries = {}
    for field in value.split(","):
        key, choice = field.strip().split("=")
        op, _, rows = key.partition(":")
        op = op.removeprefix("tp1_").removeprefix("tp2_")
        if (
            op not in SHAPES[1]
            or choice not in ("lds", "reg", "off")
            or (
                rows
                and rows not in ("m32", "m64", "m96")
                and not (rows.isdigit() and 17 <= int(rows) <= 96)
            )
        ):
            raise ValueError(f"Invalid DRAFTER_V4_SPEC field {field!r}")
        entries[key] = choice
    return entries


def select(m: int, n: int, k: int, *, fused: bool) -> Schedule | None:
    if not 17 <= m <= 96:
        return None
    tp = 2 if envs.VLLM_ROCM_GLIMMER_INT4_TP else 1
    op = _OPS.get((n, k))
    if not op or SHAPES[tp][op] != (n, k) or fused != (op == "gu"):
        return None
    bucket = 32 if m <= 32 else 64 if m <= 64 else 96
    overrides = _spec(envs.VLLM_ROCM_GLIMMER_R9700_DRAFTER_V4_SPEC)
    design = next(
        (
            overrides[key]
            for suffix in (f":{m}", f":m{bucket}", "")
            for key in (f"tp{tp}_{op}{suffix}", f"{op}{suffix}")
            if key in overrides
        ),
        "lds",
    )
    if design == "off":
        return None

    # Match the selected incumbent's reduction tree and rounding boundaries.
    from . import int4_rdna4 as rdna

    if fused and envs.VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1 and m <= 64:
        from .int4_r9700_bw_midm_flydsl import pick_r9700_bw_midm_w4a16_swiglu

        cfg = pick_r9700_bw_midm_w4a16_swiglu(m, n, k)
        if cfg is not None:
            return Schedule(design, bucket, "bw", cfg.waves_k, True)
    if (
        # Above M32, stock TP2 GU can dispatch V3 + silu_and_mul.
        # At M32 the fused one-pass kernel takes priority over V3.
        (not fused or m > 32)
        and envs.VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3
        and (
            (m, n, k) in rdna._R9700_TP2_DRAFTER_V3_WINNERS
            if tp == 2
            else any(
                lo <= m <= hi
                for lo, hi, _ in rdna._DRAFTER_V3_TP1_RANGES.get((n, k), ())
            )
        )
    ):
        return Schedule(design, bucket, "tree", v3._seg_parts_for_n(n), fused)
    if m <= 32 and (fused or envs.VLLM_ROCM_GLIMMER_RDNA_FLYDSL_W4A16):
        from .int4_rdna_w4a16_flydsl import _pick_kw

        return Schedule(design, bucket, "pair", _pick_kw(n, k, swiglu=fused), fused)
    return Schedule(design, bucket, "native", 1, fused)


def _table(scale, offset):
    # A 16-entry byte-sliced lookup amortizes the native BF16 dequantization
    # over a whole group. Each tuple holds four low or four high bytes.
    lo, hi = [], []
    for i in range(4):
        words = []
        for j in range(2):
            pair = llvm.mlir_undef(_vec(2, "bf16"))
            for e in range(2):
                v = (fx.Float32(float(4 * i + 2 * j + e)) + offset) * scale
                pair = llvm.insertelement(
                    pair, llvm.fptrunc(_ty("bf16"), _raw(v)), _i32(e)
                )
            words.append(fx.Uint32(llvm.bitcast(_ty("i32"), pair)))
        lo.append(_perm(words[1], words[0], 0x06040200))
        hi.append(_perm(words[1], words[0], 0x07050301))
    return lo, hi


def _decode(word, table):
    if table is None:
        return v3._unpack_1word_v8i16(word, False)
    result = llvm.mlir_undef(_vec(4, "i32"))
    for i in range(2):
        codes = fx.Uint32(word) >> fx.Uint32(4 * i)
        index = codes & fx.Uint32(0x07070707)
        upper = (codes >> fx.Uint32(3)) & fx.Uint32(0x01010101)
        mask = (upper << fx.Uint32(8)) - upper
        values = []
        for data in table:
            a = _perm(data[1], data[0], index)
            b = _perm(data[3], data[2], index)
            values.append(a ^ ((a ^ b) & mask))
        for j, selector in enumerate((0x05010400, 0x07030602)):
            packed = _perm(values[1], values[0], selector)
            result = llvm.insertelement(result, _raw(packed), _i32(2 * i + j))
    return llvm.bitcast(_vec(8, "i16"), result)


@functools.cache
def _build(cfg: Schedule):
    design, bm, mode, parts, fused = cfg
    shared_w = design == "lds"
    native = mode == "native"
    tree = mode == "tree"
    tm = 1 if shared_w and bm == 32 else 2
    wm = bm // (tm * 16)
    # Four N waves let each lane contribute tm eight-element X vectors.
    threads = wm * 4 * 32
    x_bytes = bm * 128
    w_base = 2 * x_bytes
    f_base = w_base + (4096 if shared_w else 0)
    sx_base = f_base + (256 if shared_w else 0)
    size = sx_base + (bm * 8 if tree else 0)
    if fused:
        from .int4_strix_midm_iu8_v2_flydsl import _swiglu_bf16_from_bf16

        size = max(size, bm * 32 * 4)
    name = f"glimmer_dv4_{design}_{bm}x64_tm{tm}_{mode}_p{parts}_gu{int(fused)}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        k: fx.Int32,
    ):
        lds = fx.SharedAllocator()
        buf = lds.allocate(fx.Array[fx.Int32, size // 4, 16]).peek()
        base = fx.to_llvm_ptr(buf.ptr)
        xp, wp = v3._buf_rsrc(x), v3._buf_rsrc(qw)
        sp, zp, yp = v3._base(ws), v3._base(off), v3._base(y)
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & fx.Uint32(31)
        sub = lane & fx.Uint32(15)
        half = lane >> fx.Uint32(4)
        wave = v3._uniform_u32(tid >> fx.Uint32(5))
        wn = wave & fx.Uint32(3)
        row = (wave >> fx.Uint32(2)) * fx.Uint32(16 * tm) + sub
        mu, nu, ku = fx.Uint32(m), fx.Uint32(n), fx.Uint32(k)
        groups = ku >> fx.Uint32(8)
        block = fx.Uint32(fx.block_idx.x)
        if const_expr(fused):
            nu = nu >> fx.Uint32(1)
            col = block * fx.Uint32(32) + (wn & fx.Uint32(1)) * fx.Uint32(16)
            wc = col + (wn >> fx.Uint32(1)) * nu
        else:
            col = block * fx.Uint32(64) + wn * fx.Uint32(16)
            wc = col
        strip = wc >> fx.Uint32(5)
        side = wc & fx.Uint32(16)
        w_offset = (side + sub) * fx.Uint32(16) + half * fx.Uint32(512)
        w_strip = strip * ku * fx.Uint32(16)
        f_strip = (strip * groups * fx.Uint32(32) + side) * fx.Uint32(2)
        # Each of the first four waves supplies both K32 strips of one N16.
        # XOR of K32 with column bit 3 permutes successive eight-lane banks.
        w_lds = fx.Uint32(w_base) + wn * fx.Uint32(512) + sub * fx.Uint32(16)
        w_swap = (sub >> fx.Uint32(3)) * fx.Uint32(256)
        f_lds = fx.Uint32(f_base) + wn * fx.Uint32(64)
        f_xor = (wn & fx.Uint32(1)) * fx.Uint32(16)
        qlane = tid & fx.Uint32(7)
        qrow = tid >> fx.Uint32(3)
        x_write = qrow * fx.Uint32(128) + (qlane ^ (qrow & fx.Uint32(7))) * fx.Uint32(
            16
        )
        x_read = row * fx.Uint32(128)
        xf = [
            v3._min_u32(qrow + fx.Uint32(r * threads // 8), mu - fx.Uint32(1))
            * ku
            * fx.Uint32(2)
            + qlane * fx.Uint32(16)
            for r in range_constexpr(tm)
        ]

        def fetch_x(q):
            return [
                v3._buf_load_v4(xp, xf[r], q * fx.Uint32(128))
                for r in range_constexpr(tm)
            ]

        def stage_x(slot: int, vecs):
            for r in range_constexpr(tm):
                addr = x_write + fx.Uint32(slot * x_bytes + r * threads * 16)
                llvm.store(vecs[r], _gep32(base, addr), alignment=16)
                if const_expr(tree):
                    value = v3._sum8_bf16_v4(vecs[r])
                    for j in range_constexpr(3):
                        value = value + fx.gpu.shuffle_xor(value, 1 << j, 32)
                    if qlane == fx.Uint32(0):
                        loc = fx.Uint32(
                            sx_base + slot * bm * 4 + r * threads // 2
                        ) + qrow * fx.Uint32(4)
                        llvm.store(_raw(value), _gep32(base, loc), alignment=4)

        def read_x(slot: int, r: int, c):
            addr = (
                x_read
                + fx.Uint32(slot * x_bytes + r * 2048)
                + ((sub & fx.Uint32(7)) ^ c) * fx.Uint32(16)
            )
            return llvm.load(_vec(4, "i32"), _gep32(base, addr), alignment=16)

        fifo = fx.make_rmem_tensor(4, fx.Int32)
        fifo.fill(0)

        def fetch_w(q):
            if const_expr(shared_w):
                if wave < fx.Uint32(4):
                    vec = v3._buf_load_v4(
                        wp, w_offset, w_strip + q * fx.Uint32(1024), 1
                    )
                    v3._save_v4(fifo, 0, vec)
            else:
                vec = v3._buf_load_v4(wp, w_offset, w_strip + q * fx.Uint32(1024), 1)
                v3._save_v4(fifo, 0, vec)

        def weight_addr(slot: int, h):
            return (w_lds + fx.Uint32(slot * 2048)) ^ (h * fx.Uint32(320)) ^ w_swap

        def stage_w(slot: int):
            if const_expr(shared_w):  # noqa: SIM102
                if wave < fx.Uint32(4):
                    addr = weight_addr(slot, half)
                    llvm.store(v3._load_v4(fifo, 0), _gep32(base, addr), alignment=16)

        def factors(g):
            fp = f_strip + g * fx.Uint32(64)
            if const_expr(shared_w):  # noqa: SIM102
                if (wave < fx.Uint32(4)) & (lane < fx.Uint32(8)):
                    chunk = lane * fx.Uint32(4)
                    for i, ptr in enumerate((sp, zp)):
                        data = llvm.load(
                            _ty("i32"), _gep32(ptr, fp + chunk), alignment=4
                        )
                        addr = f_lds + fx.Uint32(i * 32) + (chunk ^ f_xor)
                        llvm.store(data, _gep32(base, addr), alignment=4)

        def read_factor(ptr, i: int, g, chunk):
            if const_expr(shared_w):
                addr = f_lds + fx.Uint32(i * 32) + (chunk ^ f_xor)
                return llvm.load(_vec(4, "i32"), _gep32(base, addr), alignment=16)
            addr = f_strip + g * fx.Uint32(64) + chunk
            return llvm.load(_vec(4, "i32"), _gep32(ptr, addr), alignment=4)

        def read_words(slot: int):
            words = []
            # Train14's TP1 M32 regsw pairs K8 chunks j and j+4 in each
            # WMMA. Transposing to consecutive K16 changes FP32 rounding.
            if const_expr(mode == "bw"):
                if const_expr(shared_w):
                    addr = weight_addr(slot, half)
                    vec = llvm.load(_vec(4, "i32"), _gep32(base, addr), alignment=16)
                else:
                    vec = v3._load_v4(fifo, 0)
                for j in range_constexpr(4):
                    words.append(_at(vec, j))
            elif const_expr(shared_w):
                for b in range_constexpr(2):
                    addr = weight_addr(slot, fx.Uint32(b))
                    vec = llvm.load(_vec(4, "i32"), _gep32(base, addr), alignment=16)
                    for j in range_constexpr(2):
                        words.append(
                            llvm.select(
                                _raw(half == fx.Uint32(0)),
                                _at(vec, 2 * j),
                                _at(vec, 2 * j + 1),
                            )
                        )
            else:
                # Transpose the 2x2 K microtile across the lane halves.
                vec = v3._load_v4(fifo, 0)
                other = []
                for j in range_constexpr(2):
                    h0 = _raw(half == fx.Uint32(0))
                    swap = fx.Int32(
                        llvm.select(h0, _at(vec, 2 * j + 1), _at(vec, 2 * j))
                    )
                    peer = _raw(fx.gpu.shuffle_xor(swap, 16, 32))
                    words.append(llvm.select(h0, _at(vec, 2 * j), peer))
                    other.append(llvm.select(h0, peer, _at(vec, 2 * j + 1)))
                words.extend(other)
            return words

        part = fx.make_rmem_tensor(tm * 8, fx.Float32)
        part.fill(0)
        total = fx.make_rmem_tensor(tm * 8, fx.Float32)
        total.fill(0)
        x0 = fetch_x(fx.Uint32(0))
        fetch_w(fx.Uint32(0))
        factors(fx.Uint32(0))
        stage_x(0, x0)
        stage_w(0)
        _lds_barrier()

        for step in range(fx.Int32(groups)):
            g = fx.Uint32(step)
            if const_expr(native):
                sc = read_factor(sp, 0, g, (sub >> fx.Uint32(3)) * fx.Uint32(16))
                of = read_factor(zp, 1, g, (sub >> fx.Uint32(3)) * fx.Uint32(16))
                idx = _raw(sub & fx.Uint32(7))
                scale = v3._f32_from_f16(
                    llvm.extractelement(llvm.bitcast(_vec(8, "f16"), sc), idx)
                )
                offset = v3._f32_from_f16(
                    llvm.extractelement(llvm.bitcast(_vec(8, "f16"), of), idx)
                )
                table = _table(scale, offset)
                dots = []
                for r in range_constexpr(tm):
                    d = llvm.mlir_undef(_vec(8, "f32"))
                    for e in range_constexpr(8):
                        d = llvm.insertelement(
                            d, _raw(fx.Float32(part[8 * r + e])), _i32(e)
                        )
                    dots.append(d)
            else:
                table = None
                dots = [v3._zeros_v8_f32() for _ in range_constexpr(tm)]
            sx = [fx.Float32(0.0) for _ in range_constexpr(tm)]
            quarters = []
            for q in range_constexpr(4):
                slot = q & 1
                next_q = g * fx.Uint32(4) + fx.Uint32(q + 1)
                if const_expr(q == 3):
                    next_q = v3._min_u32(
                        g + fx.Uint32(1), groups - fx.Uint32(1)
                    ) * fx.Uint32(4)
                if const_expr(q == 2 and not native):
                    sc = read_factor(sp, 0, g, half * fx.Uint32(16))
                    of = read_factor(zp, 1, g, half * fx.Uint32(16))
                xn = fetch_x(next_q)
                words = read_words(slot)
                fetch_w(next_q)
                fx.rocdl.sched_barrier(0)
                if const_expr(tree):
                    for r in range_constexpr(tm):
                        addr = fx.Uint32(
                            sx_base + slot * bm * 4 + r * 64
                        ) + row * fx.Uint32(4)
                        quarters.append(
                            fx.Float32(
                                llvm.load(_ty("f32"), _gep32(base, addr), alignment=4)
                            )
                        )
                for j in range_constexpr(4):
                    w = _decode(words[j], table)
                    for r in range_constexpr(tm):
                        # Use the same K8 for X, W and the lane's partial sum.
                        chunk = (
                            half * fx.Uint32(4) + fx.Uint32(j)
                            if const_expr(mode == "bw")
                            else half + fx.Uint32(2 * j)
                        )
                        xval = read_x(slot, r, chunk)
                        if const_expr(not tree and not native):
                            vals = llvm.bitcast(_vec(8, "bf16"), xval)
                            for e in range_constexpr(8):
                                sx[r] = sx[r] + v3._f32_from_bf16(_at(vals, e))
                        dots[r] = v3._wmma_bf16_wx(
                            w, llvm.bitcast(_vec(8, "i16"), xval), dots[r], True
                        )
                    if const_expr(j == 1 or (not tree and not native)):
                        fx.rocdl.sched_barrier(0)
                    if const_expr(j == 2):
                        if const_expr(q == 3):
                            factors(next_q >> fx.Uint32(2))
                        stage_x(1 - slot, xn)
                        stage_w(1 - slot)
                _lds_barrier()

            if const_expr(native):
                for r in range_constexpr(tm):
                    for e in range_constexpr(8):
                        part[8 * r + e] = fx.Float32(_at(dots[r], e))
            else:
                for r in range_constexpr(tm):
                    if const_expr(tree):
                        sx[r] = (quarters[r] + quarters[tm + r]) + (
                            quarters[2 * tm + r] + quarters[3 * tm + r]
                        )
                    else:
                        sx[r] = sx[r] + fx.gpu.shuffle_xor(sx[r], 16, 32)
                for p in range_constexpr(4):
                    scales = v3._unpack_f16_pair(_at(sc, p))
                    offsets = v3._unpack_f16_pair(_at(of, p))
                    for j in range_constexpr(2):
                        e = 2 * p + j
                        z = offsets[j] + fx.Float32(7.5)
                        for r in range_constexpr(tm):
                            dot = fx.Float32(_at(dots[r], e))
                            part[8 * r + e] = _fma(
                                scales[j],
                                _fma(z, sx[r], dot),
                                fx.Float32(part[8 * r + e]),
                            )
            if const_expr(parts > 1):
                # Consecutive, balanced K segments, longer ones first.
                short = groups // fx.Uint32(parts)
                extra = groups % fx.Uint32(parts)
                end = g + fx.Uint32(1) == groups
                for p in range_constexpr(1, parts):
                    boundary = short * fx.Uint32(p) + v3._min_u32(extra, fx.Uint32(p))
                    end = end | (g + fx.Uint32(1) == boundary)
                if end:
                    for i in range_constexpr(tm * 8):
                        total[i] = fx.Float32(total[i]) + fx.Float32(part[i])
                        part[i] = fx.Float32(0.0)

        def value(i: int):
            if const_expr(parts > 1):
                return fx.Float32(total[i])
            return fx.Float32(part[i])

        if const_expr(fused):
            # The upper two waves publish up to the matching gate wave.
            # Reuse the dead X panel. Retain FP32 only for already-fused routes.
            ep = (
                wave // fx.Uint32(4) * fx.Uint32(2) + (wn & fx.Uint32(1))
            ) * fx.Uint32(tm * 1024)
            ep = ep + lane * fx.Uint32(4)
            if wn >= fx.Uint32(2):
                for i in range_constexpr(tm * 8):
                    llvm.store(
                        _raw(value(i)),
                        _gep32(base, ep + fx.Uint32(i * 128)),
                        alignment=4,
                    )
            _lds_barrier()
        for r in range_constexpr(tm):
            out_row = row + fx.Uint32(r * 16)
            valid = out_row < mu
            if const_expr(fused):
                valid = valid & (wn < fx.Uint32(2))
            if valid:
                out = llvm.mlir_undef(_vec(8, "bf16"))
                for e in range_constexpr(8):
                    i = r * 8 + e
                    v = value(i)
                    if const_expr(fused):
                        u = llvm.load(
                            _ty("f32"),
                            _gep32(base, ep + fx.Uint32(i * 128)),
                            alignment=4,
                        )
                        if const_expr(native or tree):
                            # Both replace a BF16 projection + separate BF16 SiLU.
                            h, _ = _swiglu_bf16_from_bf16(
                                llvm.fptrunc(_ty("bf16"), _raw(v)),
                                llvm.fptrunc(_ty("bf16"), u),
                                False,
                            )
                        else:
                            act = v / (
                                fx.Float32(1.0) + fx.Float32(llvm.intr_exp(_raw(-v)))
                            )
                            h = llvm.fptrunc(_ty("bf16"), _raw(act * fx.Float32(u)))
                    else:
                        h = llvm.fptrunc(_ty("bf16"), _raw(v))
                    out = llvm.insertelement(out, h, _i32(e))
                index = out_row * nu + col + half * fx.Uint32(8)
                llvm.store(out, _gep32(yp, index * fx.Uint32(2)), alignment=16)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        k: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, qw, ws, off, y, m, n, k).launch(
            grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def project(x, qw, ws, off, cfg: Schedule):
    m, k = x.shape
    n = ws.shape[0]
    assert 0 < m <= cfg.bucket and n % 64 == 0 and k % 256 == 0
    out = x.new_empty((m, n // 2 if cfg.fused else n))
    args = [t.view(-1).view(torch.int32) for t in (qw, ws, off)]
    _run_compiled(
        _build(cfg),
        v3._prepare_bf16_x(x),
        *args,
        out.view(-1),
        m,
        n,
        k,
        n // 64,
        torch.cuda.current_stream(),
    )
    return out


def warm_up(qw, ws, off):
    n, k = ws.shape[0], qw.shape[1] * 2
    fused = _OPS.get((n, k)) == "gu"
    seen = set()
    for m in range(17, 97):
        cfg = select(m, n, k, fused=fused)
        if cfg is not None and cfg not in seen:
            seen.add(cfg)
            x = torch.zeros((m, k), device=qw.device, dtype=torch.bfloat16)
            project(x, qw, ws, off, cfg)
