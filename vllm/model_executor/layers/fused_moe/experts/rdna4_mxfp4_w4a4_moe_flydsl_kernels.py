# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FlyDSL kernels for checkpoint-packed E2M1 × E2M1 on RDNA4 FP8 WMMA.

A lane holds eight operand bytes at row lane % 16 and K starting at
8 * (lane // 16). Its eight accumulator values occupy column lane % 16
and rows starting at 8 * (lane // 16). Both operands use the same
even/odd K order when expanding adjacent E2M1 nibbles.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe_config import (
    FP8_WMMA_K,
    HALF_K_CHUNK,
    K_CHUNK,
    LDS_K16_FRAGMENT_HALF_ROWS,
    LDS_K16_FRAGMENT_WORDS,
    MX_BLOCK_K,
    WAVE_COLUMNS,
    WAVE_SIZE,
    PrefillConfig,
)
from vllm.v1.attention.ops.flydsl_kernels.mma_utils import mma


def _ld(ptr, off, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    fx.copy(fx.make_copy_atom(atom, dt), view, frag)
    return frag.load()


def _st(ptr, off, vec, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    frag.store(vec)
    fx.copy(fx.make_copy_atom(atom, dt), frag, view)


def _g_ld(it, off, n, dt):
    return _ld(it, off, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def _g_st(it, off, vec, n, dt, *, cache_modifier=0):
    _st(it, off, vec, n, dt, fx.rocdl.BufferCopy(n * dt.width, cache_modifier))


def _lds_ld(ptr, off, n, dt):
    return _ld(ptr, off, n, dt, fx.UniversalCopy(n * dt.width))


def _lds_st(ptr, off, vec, n, dt):
    _st(ptr, off, vec, n, dt, fx.UniversalCopy(n * dt.width))


def _store_reduced_values(output, row_offset, column, values, width, packed_panels):
    if packed_panels:
        wave_columns = packed_panels * 16
        wave_start = column // wave_columns * wave_columns
        for j in range_constexpr(width):
            packed = column % wave_columns + j
            lane = packed // packed_panels
            panel = packed % packed_panels
            _g_st(
                output,
                row_offset + wave_start + panel * 16 + lane,
                _vec([values[j].to(fx.BFloat16)], fx.BFloat16),
                1,
                fx.BFloat16,
            )
    else:
        _g_st(
            output,
            row_offset + column,
            _vec([a.to(fx.BFloat16) for a in values], fx.BFloat16),
            width,
            fx.BFloat16,
        )


def _vec(values, dt=fx.Float32):
    return fx.Vector.from_elements(list(values), dtype=dt)


def _lds_barrier():
    """Workgroup barrier that orders LDS only, so register prefetches of
    global memory stay in flight across it."""
    gpu.barrier(address_spaces=gpu.ir.ArrayAttr.get([gpu.lds_space()]))


def _pow2(biased):
    """fp32 2^(biased - 127) from an int32 biased exponent in [1, 254]."""
    return (biased << 23).bitcast(fx.Float32)


def _e4m3_pair(word):
    """Eight E2M1 codes (element 2j in the low nibble of byte j) as two words
    of E4M3 bytes worth each code's value times 2^-6: even elements, odd
    elements."""
    w = word.bitcast(fx.Uint32)
    even = ((w << 4) & 0x80808080) | ((w << 2) & 0x1C1C1C1C)
    odd = (w & 0x80808080) | ((w >> 2) & 0x1C1C1C1C)
    return even, odd


def _frag(word):
    """WMMA A/B operand (8 E4M3 values) from one word of codes."""
    even, odd = _e4m3_pair(word)
    return _vec([even, odd], fx.Uint32).bitcast(fx.Float8E4M3FN)


# E4M3 bytes of the E2M1 magnitudes 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6) times
# 2^-5, low and high words; adding 8 * d to the nonzero bytes multiplies them
# by 2^d, exact (and normal) for d in [0, 11].
def _magnitude_words(exponent_offset, *, bf8=False):
    if const_expr(bf8):
        # The E5M2 encodings of the exact E2M1 magnitudes times 2^-13.
        return (
            (exponent_offset + 0x0A080400) & -256,
            exponent_offset + 0x12100E0C,
        )
    return (exponent_offset + 0x14100800) & -256, exponent_offset + 0x24201C18


def _frag_wf(word, t_lo, t_hi, *, bf8=False):
    """WMMA operand from one word of codes, magnitudes mapped through the
    table words (t_lo, t_hi) with v_perm_b32; even elements, odd elements."""
    w = word.bitcast(fx.Uint32)
    lo = (w & 0x07070707).bitcast(fx.Int32)
    hi = ((w >> 4) & 0x07070707).bitcast(fx.Int32)
    even = fx.Int32(fx.rocdl.perm_b32(t_hi, t_lo, lo)).bitcast(fx.Uint32)
    odd = fx.Int32(fx.rocdl.perm_b32(t_hi, t_lo, hi)).bitcast(fx.Uint32)
    even = even | ((w << 4) & 0x80808080)
    odd = odd | (w & 0x80808080)
    dtype = fx.Float8E5M2 if bf8 else fx.Float8E4M3FN
    return _vec([even, odd], fx.Uint32).bitcast(dtype)


def _wmma(a, b, c, *, bf8=False, transpose=False):
    """16x16x16 FP8-input WMMA with FP32 accumulation."""
    if const_expr(bf8):
        dtype_a = fx.Float8E5M2 if transpose else fx.Float8E4M3FN
        dtype_b = fx.Float8E4M3FN if transpose else fx.Float8E5M2
        descriptor = fx.rocdl.WMMA(16, 16, 16, dtype_a, fx.Float32, elem_ty_b=dtype_b)
    else:
        descriptor = fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32)
    atom = fx.make_mma_atom(descriptor)
    return mma(atom, c, a, b)


@functools.cache
def compile_expand_gate_weights(K: int, *, bf8: bool = False):
    """Fold weight scales into FP8 and arrange each K32 strip in wave order."""
    K_BLOCKS = K // MX_BLOCK_K
    THREADS = 256

    @flyc.kernel
    def mxfp4_moe_expand_gate(
        weights: fx.Tensor,
        scales: fx.Tensor,
        references: fx.Tensor,
        expanded: fx.Tensor,
        fragments: fx.Int32,
    ):
        packet = fx.block_idx.x * THREADS + fx.thread_idx.x
        if packet < fragments:
            panel, lane = packet // (K_BLOCKS * 32), packet % 32
            block = (packet // 32) % K_BLOCKS
            column = panel * 16 + lane % 16
            group = column * K_BLOCKS + block
            codes, exponents, refs, destination = [
                fx.get_iter(fx.rocdl.make_buffer_tensor(t))
                for t in (weights, scales, references, expanded)
            ]
            packed = _g_ld(codes, group * 4 + (lane // 16) * 2, 2, fx.Int32)
            exponent = _g_ld(exponents, group, 1, fx.Uint8)[0].to(fx.Int32)
            reference = _g_ld(refs, column, 1, fx.Uint8)[0].to(fx.Int32)
            if const_expr(bf8):
                adjustment = (exponent - reference + 13) * 0x04040404
            else:
                adjustment = (exponent - reference + 5) * 0x08080808
            low, high = _magnitude_words(adjustment, bf8=bf8)
            left = _frag_wf(packed[0], low, high, bf8=bf8).bitcast(fx.Int32)
            right = _frag_wf(packed[1], low, high, bf8=bf8).bitcast(fx.Int32)
            _g_st(
                destination,
                packet * 4,
                _vec([left[0], left[1], right[0], right[1]], fx.Int32),
                4,
                fx.Int32,
            )

    @flyc.jit
    def launch(
        weights: fx.Tensor,
        scales: fx.Tensor,
        references: fx.Tensor,
        expanded: fx.Tensor,
        fragments: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_expand_gate(
            weights, scales, references, expanded, fragments,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


# ------------------------------------------------------------------ quantize


def _scale_exp(amax):
    """Quark "even" scale of a group with bf16 maximum `amax`: the maximum
    rounded to a power of two (up from a mantissa of 0.75), over 4, as an
    E8M0 exponent in [-127, 127]."""
    e = (((amax.bitcast(fx.Int32) >> 16) + 0x20) & 0x7F80) >> 7
    return (e == 0xFF).select(fx.Int32(127), fx.max(e - 129, fx.Int32(-127)))


def _code(v, inv):
    """E2M1 code of v * inv (inv = 2^-scale): |v| * inv rounded to a multiple
    of its E2M1 step (0.5 below 2, then 1, then 2) by adding and subtracting
    1.5 * 2^23 * step (fp32 addition rounds half to even), saturating at 6."""
    a = abs(v) * inv
    ea = fx.min(fx.max(a.bitcast(fx.Int32) >> 23, 127), 129)
    c = ((ea << 23) + ((22 << 23) | 0x400000)).bitcast(fx.Float32)
    rb = ((a + c) - c).minimumf(fx.Float32(6.0)).bitcast(fx.Int32)
    code = (rb == 0).select(fx.Int32(0), fx.max((rb >> 22) - 252, 1))
    return code | ((v.bitcast(fx.Int32) >> 28) & 8)


def _silu_bf16(gate):
    return (gate / (fx.Float32(1.0) + fx.math.exp(-gate))).to(fx.BFloat16)


def _silu_mul(gate, up, table=None):
    """bf16(bf16(silu(gate)) * up) of bf16 values held in fp32, as
    silu_and_mul rounds it."""
    if const_expr(table is None):
        silu = _silu_bf16(gate)
    else:
        index = gate.to(fx.BFloat16).bitcast(fx.Int16).to(fx.Int32) & 0xFFFF
        silu = _g_ld(table, index, 1, fx.BFloat16)[0]
    prod = silu.to(fx.Float32) * up
    return prod.to(fx.BFloat16).to(fx.Float32)


def _round_bf16(v):
    return v.to(fx.BFloat16).to(fx.Float32)


@functools.cache
def compile_silu_lookup():
    @flyc.kernel
    def mxfp4_moe_silu_lookup(table: fx.Tensor):
        index = fx.block_idx.x * 256 + fx.thread_idx.x
        gate = index.to(fx.Int16).bitcast(fx.BFloat16).to(fx.Float32)
        value = _silu_bf16(gate)
        out = fx.get_iter(fx.rocdl.make_buffer_tensor(table))
        _g_st(out, index, _vec([value], fx.BFloat16), 1, fx.BFloat16)

    @flyc.jit
    def launch(
        table: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_silu_lookup(table).launch(grid=(256,), block=(256,), stream=stream)

    return launch


def _quantize_fp4_group(bx, g):
    vals = []
    for j in range_constexpr(4):
        chunk = _g_ld(bx, g * MX_BLOCK_K + 8 * j, 8, fx.BFloat16)
        vals.extend(chunk[i].to(fx.Float32) for i in range(8))
    amax = fx.Float32(0.0)
    for i in range_constexpr(MX_BLOCK_K):
        amax = amax.maximumf(abs(vals[i]))
    sexp = _scale_exp(amax)
    inv = _pow2(127 - sexp)
    words = []
    for wi in range_constexpr(4):
        word = fx.Int32(0)
        for bi in range_constexpr(8):
            word = word | (_code(vals[wi * 8 + bi], inv) << (4 * bi))
        words.append(word)
    return words, sexp


@functools.cache
def compile_quant(threads: int, *, expand: bool = False, chain: bool = False):
    """Quantize a K32 block per thread and optionally stage its exact FP8 codes."""

    @flyc.kernel
    def mxfp4_moe_quant(x: fx.Tensor, q: fx.Tensor, s: fx.Tensor, groups: fx.Int32):
        g = fx.block_idx.x * threads + fx.thread_idx.x
        bx, bq, bs = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, q, s)]
        if g < groups:
            words, sexp = _quantize_fp4_group(bx, g)
            if const_expr(expand):
                eb = sexp + 127
                factor_exponent = eb + 6
                span = fx.Int32(0)
                encoded = []
                if const_expr(chain):
                    mx = fx.max(eb, eb.shuffle_xor(1, 32))
                    mx = fx.max(mx, mx.shuffle_xor(2, 32))
                    mn = fx.min(eb, eb.shuffle_xor(1, 32))
                    mn = fx.min(mn, mn.shuffle_xor(2, 32))
                    span = (mx >= 7).select(mx - mn, fx.Int32(99))
                    ok = span <= 9
                    factor_exponent = ok.select(mx - 6, factor_exponent)
                    low, high = _magnitude_words((11 - mx + eb) * 0x08080808)
                    low = ok.select(low, fx.Int32(0x0C080400))
                    high = ok.select(high, fx.Int32(0x1C181410))
                    for j in range_constexpr(4):
                        pair = _frag_wf(words[j], low, high).bitcast(fx.Int32)
                        encoded.extend([pair[0], pair[1]])
                else:
                    for j in range_constexpr(4):
                        pair = _frag(words[j]).bitcast(fx.Int32)
                        encoded.extend([pair[0], pair[1]])
                for half in range_constexpr(2):
                    _g_st(
                        bq,
                        g * 8 + half * 4,
                        _vec(encoded[half * 4 : half * 4 + 4], fx.Int32),
                        4,
                        fx.Int32,
                    )
                # The low nine bits hold the biased factor exponent.
                metadata = factor_exponent | (span << 9)
                _g_st(bs, g, _vec([metadata], fx.Int32), 1, fx.Int32)
            else:
                _g_st(bq, g * 4, _vec(words, fx.Int32), 4, fx.Int32)
                _g_st(bs, g, _vec([(sexp + 127).to(fx.Uint8)], fx.Uint8), 1, fx.Uint8)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        q: fx.Tensor,
        s: fx.Tensor,
        groups: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_quant(x, q, s, groups).launch(
            grid=(grid,), block=(threads,), stream=stream
        )

    return launch


def _fp4_squared_norm(word):
    """Sum eight squared integer E2M1 coefficients in one packed word."""
    lo, hi = fx.Int32(0x09040100), fx.Int32(0x90402410)
    even = fx.Int32(fx.rocdl.perm_b32(hi, lo, word & 0x07070707))
    odd = fx.Int32(fx.rocdl.perm_b32(hi, lo, (word >> 4) & 0x07070707))
    norm = fx.Int32(0)
    for i in range_constexpr(4):
        norm = norm + ((even >> (8 * i)) & 0xFF) + ((odd >> (8 * i)) & 0xFF)
    return norm


@functools.cache
def compile_guarded_gate_quant(hidden: int, *, normalized_bf8_blocks=False):
    """Prepare packed FP4 and exact row-normalized FP8 activations."""
    group_count = hidden // MX_BLOCK_K
    groups_per_lane = (group_count + WAVE_SIZE - 1) // WAVE_SIZE
    threads = 4 * WAVE_SIZE

    @flyc.kernel
    def mxfp4_moe_guarded_gate_quant(
        x: fx.Tensor,
        codes: fx.Tensor,
        scales: fx.Tensor,
        exact_codes: fx.Tensor,
        row_exponents: fx.Tensor,
        failed: fx.Tensor,
        rows: fx.Int32,
        norm_limit: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane = tid % WAVE_SIZE
        row = fx.block_idx.x * 4 + tid // WAVE_SIZE
        if row < rows:
            packed_codes, block_scales, output = [
                fx.get_iter(fx.rocdl.make_buffer_tensor(t))
                for t in (codes, scales, row_exponents)
            ]
            input_ptr, exact_ptr = [
                fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, exact_codes)
            ]
            packed_tiles = []
            low, high = fx.Int32(255), fx.Int32(0)
            groups, in_range, exponents = [], [], []
            for step in range_constexpr(groups_per_lane):
                group = lane + step * WAVE_SIZE
                valid = group < group_count
                index = row * group_count + fx.min(group, fx.Int32(group_count - 1))
                words, sexp = _quantize_fp4_group(input_ptr, index)
                packed_tiles.append(words)
                exponent = sexp + 127
                if valid:
                    _g_st(packed_codes, index * 4, _vec(words, fx.Int32), 4, fx.Int32)
                    _g_st(
                        block_scales, index, _vec([exponent.to(fx.Uint8)], fx.Uint8),
                        1, fx.Uint8,
                    )  # fmt: skip
                groups.append(index)
                exponents.append(exponent)
                in_range.append(valid)
                low = fx.min(low, valid.select(exponent, fx.Int32(255)))
                high = fx.max(high, valid.select(exponent, fx.Int32(0)))
            for off in (1, 2, 4, 8, 16):
                low = fx.min(low, low.shuffle_xor(off, WAVE_SIZE))
                high = fx.max(high, high.shuffle_xor(off, WAVE_SIZE))

            norm = fx.Int32(0)
            for step in range_constexpr(groups_per_lane):
                words = packed_tiles[step]
                if const_expr(not normalized_bf8_blocks):
                    squares = fx.Int32(0)
                    for i in range_constexpr(4):
                        squares = squares + _fp4_squared_norm(words[i])
                    shift = 2 * fx.min(exponents[step] - low, fx.Int32(9))
                    squares = in_range[step].select(squares << shift, fx.Int32(0))
                    norm = fx.min(norm + squares, norm_limit + 1)
                if in_range[step]:
                    delta = fx.max(11 - high + exponents[step], fx.Int32(0))
                    table_lo, table_hi = _magnitude_words(delta * 0x08080808)
                    for half in range_constexpr(2):
                        left = _frag_wf(words[half * 2], table_lo, table_hi)
                        right = _frag_wf(words[half * 2 + 1], table_lo, table_hi)
                        first = left.bitcast(fx.Int32)
                        second = right.bitcast(fx.Int32)
                        _g_st(
                            exact_ptr,
                            groups[step] * 8 + half * 4,
                            _vec([first[0], first[1], second[0], second[1]], fx.Int32),
                            4,
                            fx.Int32,
                        )
            if const_expr(not normalized_bf8_blocks):
                for off in (1, 2, 4, 8, 16):
                    norm = fx.min(
                        norm + norm.shuffle_xor(off, WAVE_SIZE), norm_limit + 1
                    )
            if lane == 0:
                if const_expr(normalized_bf8_blocks):
                    # Keep both accumulation units normal for the supported W exponents.
                    bad = (low < 22) | (high > 224) | (high - low > 11)
                else:
                    bad = (
                        (norm > norm_limit)
                        | (low < 8)
                        | (high > 224)
                        | (high - low > 9)
                    )
                encoded_exp = bad.select(fx.Int32(0), high)
                _g_st(
                    output, row, _vec([encoded_exp.to(fx.Uint8)], fx.Uint8), 1, fx.Uint8
                )
                if bad:
                    ptr = fx.inttoptr(
                        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                        fx.ptrtoint(fx.get_iter(failed)),
                    )
                    fx.atomic_add(
                        ptr,
                        fx.Int32(1),
                        syncscope=fx.rocdl.SyncScope.Agent,
                        ordering=fx.AtomicOrdering.AcqRel,
                    )

    @flyc.jit
    def launch(
        x: fx.Tensor,
        codes: fx.Tensor,
        scales: fx.Tensor,
        exact_codes: fx.Tensor,
        row_exponents: fx.Tensor,
        failed: fx.Tensor,
        rows: fx.Int32,
        norm_limit: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_guarded_gate_quant(
            x, codes, scales, exact_codes, row_exponents, failed, rows, norm_limit
        ).launch(grid=(grid,), block=(threads,), stream=stream)

    return launch


@functools.cache
def compile_guarded_gate_tiles(tile_rows: int, top_k: int):
    """Mark the gate tiles that contain a routed row outside the exact range."""
    WAVES = 4
    ROWS_PER_LANE = (tile_rows + WAVE_SIZE - 1) // WAVE_SIZE

    @flyc.kernel
    def mxfp4_moe_guarded_gate_tiles(
        sorted_slots: fx.Tensor,
        num_post: fx.Tensor,
        row_exponents: fx.Tensor,
        guard: fx.Tensor,
        tile_flags: fx.Tensor,
        routed_rows: fx.Int32,
        blocks: fx.Int32,
    ):
        guards = fx.get_iter(fx.rocdl.make_buffer_tensor(guard))
        if _g_ld(guards, 0, 1, fx.Int32)[0] != 0:
            slots, padded, exponents, flags = [
                fx.get_iter(fx.rocdl.make_buffer_tensor(t))
                for t in (sorted_slots, num_post, row_exponents, tile_flags)
            ]
            tid = fx.thread_idx.x
            block = fx.block_idx.x * WAVES + tid // WAVE_SIZE
            if block < blocks:
                failed = fx.Int32(0)
                lane = tid % WAVE_SIZE
                if block * tile_rows < _g_ld(padded, 0, 1, fx.Int32)[0]:
                    for step in range_constexpr(ROWS_PER_LANE):
                        offset = lane + step * WAVE_SIZE
                        valid_lane = offset < tile_rows
                        slot = _g_ld(
                            slots,
                            block * tile_rows + fx.min(offset, fx.Int32(tile_rows - 1)),
                            1,
                            fx.Int32,
                        )[0]
                        valid = valid_lane & (slot < routed_rows)
                        token = valid.select(slot // top_k, fx.Int32(0))
                        scale = _g_ld(exponents, token, 1, fx.Uint8)[0]
                        failed = failed | (valid & (scale == 0)).to(fx.Int32)
                failed_mask = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, failed != 0))
                if lane == 0:
                    _g_st(
                        flags, block,
                        _vec([(failed_mask != 0).to(fx.Int32)], fx.Int32),
                        1, fx.Int32,
                    )  # fmt: skip

    @flyc.jit
    def launch(
        sorted_slots: fx.Tensor,
        num_post: fx.Tensor,
        row_exponents: fx.Tensor,
        guard: fx.Tensor,
        tile_flags: fx.Tensor,
        routed_rows: fx.Int32,
        blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_guarded_gate_tiles(
            sorted_slots,
            num_post,
            row_exponents,
            guard,
            tile_flags,
            routed_rows,
            blocks,
        ).launch(grid=(grid,), block=(WAVES * WAVE_SIZE,), stream=stream)

    return launch


# ---------------------------------------------------------------------- gemm


def _act_quant_words(g0, g1, u0, u1, table=None):
    """MXFP4 codes of silu_and_mul over one row of a 32-column group spread
    over the 16 lanes of a half wave: lane j holds gate/up columns j (g0, u0)
    and 16 + j (g1, u1). Returns the scale exponent and, at lanes 0 and 8 of
    the half, code words (lane 8q holds words q and 2 + q of the group)."""
    h0, h1 = _silu_mul(g0, u0, table), _silu_mul(g1, u1, table)
    amax = abs(h0).maximumf(abs(h1))
    for off in (1, 2, 4, 8):
        amax = amax.maximumf(amax.shuffle_xor(off, 32))
    sexp = _scale_exp(amax)
    inv = _pow2(127 - sexp)
    words = []
    for hv in (h0, h1):
        c = _code(hv, inv)
        c = c | (c.shuffle_xor(1, 32) << 4)
        c = c | (c.shuffle_xor(2, 32) << 8)
        words.append(c | (c.shuffle_xor(4, 32) << 16))
    return sexp, words


def _act_quant_transposed(gate, up, table=None):
    """Quantize the two eight-column fragments each lane owns for one row."""
    activation = [
        _silu_mul(_round_bf16(g), _round_bf16(u), table) for g, u in zip(gate, up)
    ]
    amax = fx.Float32(0.0)
    for i in range_constexpr(16):
        amax = amax.maximumf(abs(activation[i]))
    amax = amax.maximumf(amax.shuffle_xor(16, 32))
    sexp = _scale_exp(amax)
    inv = _pow2(127 - sexp)
    words = []
    for panel in range_constexpr(2):
        word = fx.Int32(0)
        for i in range_constexpr(8):
            word = word | (_code(activation[8 * panel + i], inv) << (4 * i))
        words.append(word)
    return sexp, words


@functools.cache
def compile_down_scale_guard(
    intermediate: int, tile_rows: int, *, refine_norm: bool = False
):
    """Check the FP32 exactness bound once per routed down tile."""
    groups = intermediate // MX_BLOCK_K
    groups_per_thread = (groups + 3) // 4
    threads = tile_rows * 4
    waves = threads // WAVE_SIZE

    @fx.struct
    class Storage:
        wave_flags: fx.Array[fx.Int32, waves]

    @flyc.kernel
    def mxfp4_moe_down_scale_guard(
        sorted_slots: fx.Tensor,
        num_post: fx.Tensor,
        codes: fx.Tensor,
        scales: fx.Tensor,
        row_exponents: fx.Tensor,
        tile_flags: fx.Tensor,
        routed_rows: fx.Int32,
        norm_limit: fx.Int32,
    ):
        slots, padded, scales_ptr, exponents, flags = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (sorted_slots, num_post, scales, row_exponents, tile_flags)
        ]
        tile = fx.block_idx.x * tile_rows
        if tile < _g_ld(padded, 0, 1, fx.Int32)[0]:
            tid = fx.thread_idx.x
            slot = _g_ld(slots, tile + tid // 4, 1, fx.Int32)[0]
            valid_row = slot < routed_rows
            safe_slot = valid_row.select(slot, fx.Int32(0))
            group_lane = tid % 4
            samples = []
            low, high = fx.Int32(255), fx.Int32(0)
            for step in range_constexpr(groups_per_thread):
                group = step * 4 + group_lane
                valid_group = group < groups
                idx = safe_slot * groups + fx.min(group, fx.Int32(groups - 1))
                exponent = _g_ld(scales_ptr, idx, 1, fx.Uint8)[0].to(fx.Int32) & 0xFF
                samples.append((idx, exponent, valid_group))
                low = fx.min(low, valid_group.select(exponent, fx.Int32(255)))
                high = fx.max(high, valid_group.select(exponent, fx.Int32(0)))
            for distance in (1, 2):
                low = fx.min(low, low.shuffle_xor(distance, WAVE_SIZE))
                high = fx.max(high, high.shuffle_xor(distance, WAVE_SIZE))
            norm = fx.Int32(0)
            for _, exponent, valid_group in samples:
                delta = fx.min(fx.max(exponent - low, fx.Int32(0)), fx.Int32(9))
                square = fx.Int32(MX_BLOCK_K * 12**2) << (2 * delta)
                norm = fx.min(
                    norm + valid_group.select(square, fx.Int32(0)), norm_limit + 1
                )
            for distance in (1, 2):
                norm = fx.min(
                    norm + norm.shuffle_xor(distance, WAVE_SIZE), norm_limit + 1
                )
            exponent_ok = (low >= 8) & (high <= 224) & (high - low <= 9)
            if const_expr(refine_norm):
                # Recheck isolated rows without scanning all routed codes
                # when many rows in a wave already need scaled accumulation.
                inconclusive = valid_row & exponent_ok & (norm > norm_limit)
                candidates = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, inconclusive))
                if inconclusive & (fx.ctpop(candidates) <= 16):
                    code_words = fx.get_iter(fx.rocdl.make_buffer_tensor(codes))
                    refined = fx.Int32(0)
                    for code_index, code_exponent, code_valid in samples:
                        packet = _g_ld(code_words, code_index * 4, 4, fx.Int32)
                        terms = [
                            _fp4_squared_norm(packet[j]) for j in range_constexpr(4)
                        ]
                        code_delta = fx.min(
                            fx.max(code_exponent - low, fx.Int32(0)), fx.Int32(9)
                        )
                        code_square = sum(terms, fx.Int32(0)) << (2 * code_delta)
                        refined = fx.min(
                            refined + code_valid.select(code_square, fx.Int32(0)),
                            norm_limit + 1,
                        )
                    for distance in (1, 2):
                        refined = fx.min(
                            refined + refined.shuffle_xor(distance, WAVE_SIZE),
                            norm_limit + 1,
                        )
                    norm = refined
            bad = valid_row & ((exponent_ok == 0) | (norm > norm_limit))
            if valid_row & (group_lane == 0):
                _g_st(exponents, slot, _vec([high.to(fx.Uint8)], fx.Uint8), 1, fx.Uint8)
            mask = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, bad))
            storage = fx.SharedAllocator().allocate(Storage).peek()
            wave_flags = storage.wave_flags.ptr
            if tid % WAVE_SIZE == 0:
                _lds_st(
                    wave_flags,
                    tid // WAVE_SIZE,
                    _vec([(mask != 0).to(fx.Int32)], fx.Int32),
                    1,
                    fx.Int32,
                )
            _lds_barrier()
            if (tid == 0) & valid_row:
                checks = _lds_ld(wave_flags, fx.Int32(0), waves, fx.Int32)
                failed = checks[0]
                for wave_index in range_constexpr(1, waves):
                    failed = failed | checks[wave_index]
                # The first routed slot owns the flag for its whole down tile.
                _g_st(flags, slot, _vec([failed.to(fx.Uint8)], fx.Uint8), 1, fx.Uint8)

    @flyc.jit
    def launch(
        sorted_slots: fx.Tensor,
        num_post: fx.Tensor,
        codes: fx.Tensor,
        scales: fx.Tensor,
        row_exponents: fx.Tensor,
        tile_flags: fx.Tensor,
        routed_rows: fx.Int32,
        norm_limit: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_down_scale_guard(
            sorted_slots,
            num_post,
            codes,
            scales,
            row_exponents,
            tile_flags,
            routed_rows,
            norm_limit,
        ).launch(grid=(blocks,), block=(threads,), stream=stream)

    return launch


@functools.cache
def compile_gemm(
    *,
    N: int,
    K: int,
    top_k: int,
    gate_up: bool,
    fold_weights: bool,
    config: PrefillConfig,
    guarded_gate_fast: bool = False,
    guarded_down_fast: bool = False,
    down_tail_group: bool = False,
):
    """Compile one projection of the grouped expert GEMM.

    Each routed row refers to an input token and a top-k slot. Gate/up
    gathers the token and writes MXFP4 SiLU-and-mul values for that slot.
    Down reads those slot values, applies the router weight, and reduces
    the BF16 slot outputs in slot order.
    """
    SHORT_CHUNK = K % K_CHUNK != 0
    CHUNK_K = HALF_K_CHUNK if SHORT_CHUNK else K_CHUNK
    K_BLOCKS = CHUNK_K // MX_BLOCK_K
    CAN_CHAIN = gate_up and fold_weights and config.chain_gate_up
    CHAIN = CAN_CHAIN and (not SHORT_CHUNK or guarded_gate_fast)
    A_DIV = top_k if gate_up else 1
    FUSE_REDUCTION = not gate_up and config.fuse_down_reduce
    # Temporal stores with high L2 priority are read by the last-arrival reducer.
    SLOT_STORE_HINT = 2 if FUSE_REDUCTION and config.prioritize_down_slot_stores else 0
    WAVE_REDUCTION = FUSE_REDUCTION and config.wave_down_reduce
    PACKED_SLOTS = FUSE_REDUCTION and config.pack_down_slots
    GROUPED_SLOTS = FUSE_REDUCTION and (config.group_major_down_slots or PACKED_SLOTS)
    GATE_ACTIVATION_LUT = CHAIN and config.gate_activation_lut
    DOWN_GROUPS = 1 if gate_up else config.down_groups(N)
    ROTATION = config.gate_up_rotation if gate_up else 0
    pipeline = config.gate_up_pipeline if gate_up else config.down_pipeline
    GUARDED_GATE = pipeline.guarded_gate
    GUARDED_DOWN = pipeline.scale_only_exact_down
    EXACT_FAST = guarded_gate_fast or guarded_down_fast
    NORMALIZED_BF8_BLOCKS = guarded_gate_fast and pipeline.normalized_bf8_blocks
    EXPANDED_ACTIVATIONS = (
        gate_up and config.preexpand_gate_activations and not GUARDED_GATE
    )
    if (
        (pipeline.whole_k_chain and not CAN_CHAIN)
        or (guarded_gate_fast and not GUARDED_GATE)
        or (guarded_down_fast and not GUARDED_DOWN)
        or (GUARDED_DOWN and not fold_weights)
        or (NORMALIZED_BF8_BLOCKS and (SHORT_CHUNK or not fold_weights))
    ):
        raise ValueError("whole-K gate/up requires aligned K and folded weights")
    TRANSPOSE_OUTPUT = pipeline.transpose_output
    SILU_LOOKUP = gate_up and pipeline.silu_lookup
    BF8_WEIGHT_CHUNKS = pipeline.bf8_weight_chunks and not NORMALIZED_BF8_BLOCKS
    if BF8_WEIGHT_CHUNKS and (not gate_up or fold_weights or SHORT_CHUNK):
        raise ValueError("mixed BF8 trials require unchained gate/up and K128 stages")
    if TRANSPOSE_OUTPUT and PACKED_SLOTS:
        raise ValueError("transposed accumulators use the linear down slot layout")
    CHAIN_PANEL_GROUP = pipeline.chain_panel_group
    EXPAND_WEIGHT_TILES = pipeline.weight_path == "decoded_lds"
    EXPANDED_WEIGHT_REGISTERS = pipeline.weight_path == "expanded_registers"
    REGISTER_K32_GROUP = (
        pipeline.expanded_register_k32_group if guarded_gate_fast else 0
    )
    HYBRID_GATE = guarded_gate_fast and pipeline.gate_hybrid_prefetch is not None
    MERGED_HYBRID_GATE = HYBRID_GATE and pipeline.gate_hybrid_row_panels > 1
    ADAPTIVE_GATE_PANELS = (
        pipeline.gate_adaptive_row_panels if MERGED_HYBRID_GATE else 0
    )
    OPERAND_LOOKAHEAD = pipeline.gate_hybrid_prefetch or 0
    K16_STEPS = CHUNK_K // FP8_WMMA_K
    if EXPANDED_WEIGHT_REGISTERS and (
        not gate_up
        or not fold_weights
        or (SHORT_CHUNK and not REGISTER_K32_GROUP)
        or pipeline.chunk_major_scales
    ):
        raise ValueError("expanded registers need checkpoint-ordered folded weights")
    if REGISTER_K32_GROUP and (K // MX_BLOCK_K) % REGISTER_K32_GROUP:
        raise ValueError("register prefetch depth must divide the K32 blocks")
    WEIGHTS_IN_REGISTERS = pipeline.weight_path in (
        "registers",
        "paired_registers",
        "expanded_registers",
    )
    COOPERATIVE_SHORT_WEIGHTS = SHORT_CHUNK and pipeline.cooperative_short_gate_weights
    PAIR_K_BLOCKS = CHAIN and pipeline.weight_path == "paired_registers"
    CHAIN_K_GROUPS = K_BLOCKS // (2 if PAIR_K_BLOCKS else 1)
    CHAIN_WMMAS_PER_GROUP = 4 if PAIR_K_BLOCKS else 2

    TILE_M = config.tile_m if gate_up else config.down_tile_m
    if gate_up:
        TILE_N, WAVE_N = config.tile_n, WAVE_COLUMNS
    elif down_tail_group and config.down_tail_wave_columns is not None:
        TILE_N, WAVE_N = config.down_tail_tile_n, config.down_tail_wave_columns
    else:
        TILE_N, WAVE_N = config.down_tile_n, config.down_wave_columns
    TILES_PER_ROUTE_BLOCK = config.route_block_size // TILE_M
    PREFETCH = pipeline.prefetch_next_chunk
    UNROLL_K32 = pipeline.unroll_k32
    SKIP_TERMINAL_STAGE = pipeline.skip_terminal_stage
    MERGED_ROW_TILES = guarded_gate_fast and pipeline.merge_register_row_tiles
    if MERGED_ROW_TILES:
        # The column wave reuses its register weights across all row panels.
        THREADS, ROW_TILES = config.waves * WAVE_SIZE, 1
    elif MERGED_HYBRID_GATE:
        THREADS = config.threads // pipeline.gate_hybrid_row_panels
        ROW_TILES = config.gate_up_row_tiles // pipeline.gate_hybrid_row_panels
    else:
        THREADS = config.threads if gate_up else config.down_threads
        ROW_TILES = config.gate_up_row_tiles if gate_up else config.down_row_tiles
    COOPERATIVE_WEIGHT_COLUMNS = (
        8 if COOPERATIVE_SHORT_WEIGHTS else pipeline.cooperative_down_weight_columns
    )
    if down_tail_group and (TILE_N * K_BLOCKS) % THREADS:
        COOPERATIVE_WEIGHT_COLUMNS = 0
    WAVES = THREADS // WAVE_SIZE
    COLUMN_WAVES = WAVES // ROW_TILES
    ROWS_PER_WAVE_TILE = TILE_M // ROW_TILES
    M_PANELS = ROWS_PER_WAVE_TILE // 16
    N_PANELS = WAVE_N // 16
    SCALES_PER_ROW = K // MX_BLOCK_K
    WORDS_PER_ROW = K // 8
    COLUMN_TILES = N // TILE_N
    if gate_up:
        TILES_PER_GROUP = config.gate_up_tiles(N)
    elif down_tail_group:
        TILES_PER_GROUP = config.down_tail_tiles(N)
    else:
        TILES_PER_GROUP = config.down_group_tiles or COLUMN_TILES // DOWN_GROUPS
    COLUMN_GROUPS = COLUMN_TILES // TILES_PER_GROUP
    GROUP_COLUMNS = TILE_N * TILES_PER_GROUP
    MULTIROW_WAVE_REDUCTION = WAVE_REDUCTION and TILE_M > WAVE_SIZE
    TOKEN_WAVES = (TILE_M + WAVE_SIZE - 1) // WAVE_SIZE
    TOKEN_WAVE_PITCH = WAVE_SIZE + 1
    COMPLETED_TOKEN_WORDS = (
        TOKEN_WAVES * TOKEN_WAVE_PITCH
        if MULTIROW_WAVE_REDUCTION
        else TILE_M + int(WAVE_REDUCTION)
    )
    REDUCE_THREADS = WAVE_SIZE if WAVE_REDUCTION else THREADS
    if FUSE_REDUCTION and ROW_TILES > 1:
        # The largest power-of-two divisor keeps slot stripes integral even
        # when adding row waves grows the workgroup beyond the column slice.
        REDUCE_THREADS = min(REDUCE_THREADS, GROUP_COLUMNS & -GROUP_COLUMNS)
    REDUCE_WIDTH = next(
        (
            width
            for width in (8, 4, 2, 1)
            if GROUP_COLUMNS % (REDUCE_THREADS * width) == 0
        ),
        0,
    )
    REDUCE_STRIPES = (
        GROUP_COLUMNS // (REDUCE_THREADS * REDUCE_WIDTH) if REDUCE_WIDTH else 0
    )
    STRIPES_PER_BATCH = config.down_reduction_stripes
    PACKED_PANELS = N_PANELS if PACKED_SLOTS else 0
    K_CHUNKS = K // CHUNK_K
    WEIGHT_LOAD_K_BLOCKS = (
        K_BLOCKS if COOPERATIVE_WEIGHT_COLUMNS else K_CHUNK // MX_BLOCK_K
    )
    LOADS_PER_THREAD = TILE_N * WEIGHT_LOAD_K_BLOCKS // THREADS
    if ADAPTIVE_GATE_PANELS and TILES_PER_GROUP != 1:
        raise ValueError("adaptive gate panels use one column tile per group")
    INTERMEDIATE = N // 2
    LDS_BUFFERS = pipeline.lds_buffers
    REUSE_ACTIVATIONS = not gate_up and config.down_activations_resident(N, K)
    ACTIVATION_SLOTS = K_CHUNKS if REUSE_ACTIVATIONS else LDS_BUFFERS
    SWIZZLED_LDS = config.lds_layout == "swizzled"
    ACTIVATION_LDS_PITCH = config.activation_lds_pitch
    WEIGHT_LDS_PITCH = config.weight_stage_pitch(pipeline)
    WEIGHT_FRAGMENT_WORDS = 4 if EXPAND_WEIGHT_TILES else 2
    WEIGHT_SLOT_WORDS = (
        (TILE_N // 16) * K16_STEPS * LDS_K16_FRAGMENT_WORDS
        if HYBRID_GATE
        else TILE_N * WEIGHT_LDS_PITCH
    )
    ACTIVATION_SLOT_WORDS = TILE_M * ACTIVATION_LDS_PITCH
    FACTOR_LDS_PITCH = config.factor_lds_pitch(TILE_M)
    FACTOR_SLOT_WORDS = (K_CHUNK // MX_BLOCK_K) * FACTOR_LDS_PITCH
    assert K % CHUNK_K == 0
    assert (
        N % TILE_N == 0
        or not gate_up
        and not down_tail_group
        and config.down_tail_tiles(N) > 0
    )
    assert (
        THREADS == 4 * TILE_M
        or (MERGED_ROW_TILES and REGISTER_K32_GROUP)
        or MERGED_HYBRID_GATE
    )
    assert not FUSE_REDUCTION or REDUCE_WIDTH > 0

    @fx.struct
    class Storage:
        row_factors: fx.Array[
            fx.Float32, 1 if EXACT_FAST else ACTIVATION_SLOTS * FACTOR_SLOT_WORDS
        ]
        weight_tiles: fx.Array[fx.Int32, max(1, LDS_BUFFERS * WEIGHT_SLOT_WORDS)]
        expanded_activations: fx.Array[
            fx.Int32,
            1
            if REGISTER_K32_GROUP or HYBRID_GATE
            else ACTIVATION_SLOTS * ACTIVATION_SLOT_WORDS,
        ]
        completed_tokens: fx.Array[fx.Int32, COMPLETED_TOKEN_WORDS]
        row_spans: fx.Array[fx.Int32, 1 if EXACT_FAST else LDS_BUFFERS * WAVES]

    @flyc.kernel
    def mxfp4_moe_gemm(
        aq: fx.Tensor,
        ascale: fx.Tensor,
        wq: fx.Tensor,
        wscale: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_post: fx.Tensor,
        out: fx.Tensor,
        out_s: fx.Tensor,
        topk_w: fx.Tensor,
        fin: fx.Tensor,
        wref: fx.Tensor,
        row_exponents: fx.Tensor,
        whole_k_guard: fx.Tensor,
        whole_k_tile_flags: fx.Tensor,
        routed_rows: fx.Int32,
        blocks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane, wave = tid % WAVE_SIZE, tid // WAVE_SIZE
        lane_row, half_wave = lane % 16, lane // 16
        row_start, column_wave = fx.Int32(0), wave
        if const_expr(ROW_TILES > 1):
            row_start = wave // COLUMN_WAVES * ROWS_PER_WAVE_TILE
            column_wave = wave % COLUMN_WAVES
        if const_expr(down_tail_group):
            row_block = fx.block_idx.x
            column_group = fx.Int32(DOWN_GROUPS - 1)
            first_tile = fx.Int32(COLUMN_TILES - TILES_PER_GROUP)
        elif const_expr(not gate_up):
            row_block, column_group = fx.block_idx.x % blocks, fx.block_idx.x // blocks
            first_tile = column_group * TILES_PER_GROUP
        else:
            row_block = fx.block_idx.x // COLUMN_GROUPS
            first_tile = (fx.block_idx.x % COLUMN_GROUPS) * TILES_PER_GROUP
        (
            activation_codes,
            activation_scales,
            weight_codes,
            weight_scales,
            sorted_slots,
            block_experts,
            padded_count,
            projection_output,
            projection_scales,
            router_weights,
            final_output,
            fold_references,
        ) = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                aq,
                ascale,
                wq,
                wscale,
                sorted_ids,
                expert_ids,
                num_post,
                out,
                out_s,
                topk_w,
                fin,
                wref,
            )
        ]
        padded_rows = _g_ld(padded_count, 0, 1, fx.Int32)[0]
        active = row_block * TILE_M < padded_rows
        if const_expr(GUARDED_GATE):
            guard = fx.get_iter(fx.rocdl.make_buffer_tensor(whole_k_guard))
            flags = fx.get_iter(fx.rocdl.make_buffer_tensor(whole_k_tile_flags))
            guard_failed = _g_ld(guard, 0, 1, fx.Int32)[0]
            if guard_failed != 0:
                guard_failed = _g_ld(flags, row_block, 1, fx.Int32)[0]
            if const_expr(guarded_gate_fast):
                active = active & (guard_failed == 0)
            else:
                active = active & (guard_failed != 0)
        if const_expr(TILES_PER_ROUTE_BLOCK > 1):
            # An expert's final aligned block can contain an empty subtile.
            start = active.select(row_block * TILE_M, fx.Int32(0))
            active = active & (_g_ld(sorted_slots, start, 1, fx.Int32)[0] < routed_rows)
        if const_expr(GUARDED_DOWN):
            guard_slot_address = active.select(row_block * TILE_M, fx.Int32(0))
            guard_route = _g_ld(sorted_slots, guard_slot_address, 1, fx.Int32)[0]
            active = active & (guard_route < routed_rows)
            flag_slot = active.select(guard_route, fx.Int32(0))
            down_block_flags = fx.get_iter(
                fx.rocdl.make_buffer_tensor(whole_k_tile_flags)
            )
            failed = _g_ld(down_block_flags, flag_slot, 1, fx.Uint8)[0]
            if const_expr(guarded_down_fast):
                active = active & (failed == 0)
            else:
                active = active & (failed != 0)
        if active:
            gate_panels = fx.Int32(M_PANELS)
            if const_expr(ADAPTIVE_GATE_PANELS):
                block_start = row_block * TILE_M
                second_half = _g_ld(
                    sorted_slots, block_start + TILE_M // 2, 1, fx.Int32
                )[0]
                gate_panels = (second_half < routed_rows).select(
                    gate_panels, fx.Int32(2)
                )
                if const_expr(ADAPTIVE_GATE_PANELS == 1):
                    second_quarter = _g_ld(
                        sorted_slots, block_start + TILE_M // 4, 1, fx.Int32
                    )[0]
                    gate_panels = (second_quarter < routed_rows).select(
                        gate_panels, fx.Int32(1)
                    )
                row_start = (wave // COLUMN_WAVES) * gate_panels * 16
            expert = _g_ld(
                block_experts, row_block // TILES_PER_ROUTE_BLOCK, 1, fx.Int32
            )[0]
            silu_table = router_weights if SILU_LOOKUP else None
            slot_ids = [
                _g_ld(
                    sorted_slots,
                    row_block * TILE_M + row_start + m_panel * 16 + lane_row,
                    1,
                    fx.Int32,
                )[0]
                for m_panel in range(M_PANELS)
            ]
            if const_expr(not gate_up):
                # Router weight of row m_panel * 16 + lane_row (padding rows read 0).
                slot_weights = [
                    _g_ld(
                        router_weights,
                        (s_ < routed_rows).select(s_, fx.Int32(0)),
                        1,
                        fx.Float32,
                    )[0]
                    for s_ in slot_ids
                ]
            storage = fx.SharedAllocator().allocate(Storage).peek()

            if const_expr(GROUPED_SLOTS):
                group_column = first_tile * TILE_N
                group_slot_base = group_column * routed_rows

            def slot_offset(slot, column):
                if const_expr(GROUPED_SLOTS):
                    return (
                        group_slot_base + slot * GROUP_COLUMNS + column - group_column
                    )
                return slot * N + column

            def lds_slot(weight_slot, activation_slot):
                factors = storage.row_factors.ptr
                weights = storage.weight_tiles.ptr
                activations = storage.expanded_activations.ptr
                spans = storage.row_spans.ptr
                if const_expr(LDS_BUFFERS == 2):
                    weights = weights + weight_slot * WEIGHT_SLOT_WORDS
                    spans = spans + weight_slot * WAVES
                if const_expr(ACTIVATION_SLOTS > 1):
                    factors = factors + activation_slot * FACTOR_SLOT_WORDS
                    activations = activations + activation_slot * ACTIVATION_SLOT_WORDS
                return factors, weights, activations, spans

            def weight_offset(row, block, half):
                if const_expr(EXPAND_WEIGHT_TILES):
                    return activation_offset(row, block, half)
                if const_expr(SWIZZLED_LDS):
                    # Swizzle 64-bit pairs across each 16-row WMMA panel.
                    pair = (block * 2 + half) ^ ((row >> 1) & 7)
                    address = row * WEIGHT_LDS_PITCH + 2 * pair
                else:
                    address = row * WEIGHT_LDS_PITCH + block * 4 + 2 * half
                return address

            def activation_offset(row, block, half):
                if const_expr(SWIZZLED_LDS):
                    # Swizzle 128-bit quads across groups of eight rows.
                    quad = (block * 2 + half) ^ (row & 7)
                    address = row * ACTIVATION_LDS_PITCH + 4 * quad
                else:
                    address = row * ACTIVATION_LDS_PITCH + block * 8 + 4 * half
                return address

            def weight_k16_offset(row, step, half):
                # Each N16 panel has two padded half-wave fragments per K16.
                panel_step = (row // 16) * K16_STEPS + step
                return (
                    panel_step * LDS_K16_FRAGMENT_WORDS
                    + (row % 16 + half * LDS_K16_FRAGMENT_HALF_ROWS) * 2
                )

            # Four threads load a row, one 16-byte piece per K32 block.
            k_block, load_row = tid % 4, tid // 4
            if const_expr(SHORT_CHUNK):
                k_block = k_block % K_BLOCKS
            if const_expr(COOPERATIVE_WEIGHT_COLUMNS):
                # Group adjacent weight columns within each K32 block.
                group = COOPERATIVE_WEIGHT_COLUMNS
                weight_k_block = (tid // group) % K_BLOCKS
                weight_load_row = (tid // (group * K_BLOCKS)) * group + tid % group
            else:
                weight_k_block, weight_load_row = k_block, tid // WEIGHT_LOAD_K_BLOCKS
            load_slot = _g_ld(sorted_slots, row_block * TILE_M + load_row, 1, fx.Int32)[
                0
            ]
            input_row = (load_slot < routed_rows).select(
                load_slot // A_DIV, fx.Int32(0)
            )
            if const_expr(guarded_down_fast):
                down_exponents = fx.get_iter(fx.rocdl.make_buffer_tensor(row_exponents))
                down_row_max = (
                    _g_ld(down_exponents, input_row, 1, fx.Uint8)[0].to(fx.Int32) & 0xFF
                )
            # A gate/up tile splits its N panels across the two projections.
            TILE_STRIDE = TILE_N // 2 if gate_up else TILE_N
            if const_expr(gate_up):
                gate_start = column_wave * (WAVE_N // 2)
                wave_columns = [
                    gate_start,
                    gate_start + 16,
                    INTERMEDIATE + gate_start,
                    INTERMEDIATE + gate_start + 16,
                ]
            else:
                wave_columns = [
                    column_wave * WAVE_N + n_panel * 16 for n_panel in range(N_PANELS)
                ]
            # The loader's W rows (in the tile, and their column offsets).
            load_columns = []
            for i in range_constexpr(LOADS_PER_THREAD):
                r = i * (THREADS // WEIGHT_LOAD_K_BLOCKS) + weight_load_row
                col = r
                if const_expr(gate_up):
                    w_, nt_ = r // WAVE_N, (r % WAVE_N) // 16
                    col = (
                        w_ * (WAVE_N // 2)
                        + (nt_ % 2) * 16
                        + (nt_ // 2) * INTERMEDIATE
                        + r % 16
                    )
                load_columns.append((r, col))

            def prefetch_activations(chunk):
                if const_expr(EXPANDED_ACTIVATIONS or guarded_gate_fast):
                    group = input_row * SCALES_PER_ROW + chunk * K_BLOCKS + k_block
                    activation_words = []
                    for half in range_constexpr(2):
                        v = _g_ld(activation_codes, group * 8 + half * 4, 4, fx.Int32)
                        activation_words.extend(v[j] for j in range(4))
                    row_scale = fx.Int32(0)
                    if const_expr(EXPANDED_ACTIVATIONS):
                        row_scale = _g_ld(activation_scales, group, 1, fx.Int32)[0]
                    return activation_words, row_scale
                v = _g_ld(
                    activation_codes,
                    input_row * WORDS_PER_ROW + chunk * (CHUNK_K // 8) + k_block * 4,
                    4,
                    fx.Int32,
                )
                activation_words = [v[j] for j in range(4)]
                if const_expr(CHAIN):
                    sa = _g_ld(
                        activation_scales,
                        input_row * SCALES_PER_ROW + chunk * 4,
                        4,
                        fx.Uint8,
                    )
                    sa4 = fx.Int32(0)
                    for j in range_constexpr(4):
                        sa4 = sa4 | ((sa[j].to(fx.Int32) & 0xFF) << (8 * j))
                    row_scale = sa4
                else:
                    sa = _g_ld(
                        activation_scales,
                        input_row * SCALES_PER_ROW + chunk * K_BLOCKS + k_block,
                        1,
                        fx.Uint8,
                    )[0]
                    row_scale = sa.to(fx.Int32) & 0xFF
                return activation_words, row_scale

            def load_weight_scales(column, chunk):
                if const_expr(pipeline.chunk_major_scales):
                    offset = (expert * K_CHUNKS + chunk) * N + column
                else:
                    offset = (expert * N + column) * K_CHUNKS + chunk
                if const_expr(SHORT_CHUNK):
                    return (
                        _g_ld(weight_scales, offset, 1, fx.Int16)[0].to(fx.Int32)
                        & 0xFFFF
                    )
                return _g_ld(weight_scales, offset, 1, fx.Int32)[0]

            def prefetch_chunk(chunk, column_tile):
                """Load this thread's packed operands and scales."""
                weight_tile_base = expert * N + column_tile * TILE_STRIDE
                if const_expr(ROTATION):
                    chunk = (chunk + expert * ROTATION) % K_CHUNKS
                weight_words = []
                weight_offsets = []
                if const_expr(not WEIGHTS_IN_REGISTERS):
                    for i in range_constexpr(LOADS_PER_THREAD):
                        off = (
                            (weight_tile_base + load_columns[i][1]) * WORDS_PER_ROW
                            + chunk * (CHUNK_K // 8)
                            + weight_k_block * 4
                        )
                        v = _g_ld(weight_codes, off, 4, fx.Int32)
                        weight_words.extend(v[j] for j in range(4))
                        if const_expr(EXPAND_WEIGHT_TILES and fold_weights):
                            column = column_tile * TILE_STRIDE + load_columns[i][1]
                            scale = (
                                load_weight_scales(column, chunk)
                                >> (8 * weight_k_block)
                            ) & 0xFF
                            reference = (
                                _g_ld(
                                    fold_references, expert * N + column, 1, fx.Uint8
                                )[0].to(fx.Int32)
                                & 0xFF
                            )
                            if const_expr(NORMALIZED_BF8_BLOCKS):
                                adjustment = (scale - reference + 13) * 0x04040404
                            else:
                                adjustment = (scale - reference + 5) * 0x08080808
                            weight_offsets.append(adjustment)
                if const_expr(REUSE_ACTIVATIONS or HYBRID_GATE):
                    activation_words, row_scale = [], fx.Int32(0)
                else:
                    activation_words, row_scale = prefetch_activations(chunk)
                scale_words = []
                for n_panel in range_constexpr(N_PANELS):
                    if const_expr(SHORT_CHUNK):
                        column = (
                            column_tile * TILE_STRIDE + wave_columns[n_panel] + lane_row
                        )
                        if const_expr(pipeline.chunk_major_scales):
                            off = (expert * K_CHUNKS + chunk) * N + column
                        else:
                            off = (expert * N + column) * K_CHUNKS + chunk
                        weight_scale_words = (
                            _g_ld(weight_scales, off, 1, fx.Int16)[0].to(fx.Int32)
                            & 0xFFFF
                        )
                    elif const_expr(pipeline.chunk_major_scales):
                        column = (
                            column_tile * TILE_STRIDE + wave_columns[n_panel] + lane_row
                        )
                        scale_offset = (expert * K_CHUNKS + chunk) * N + column
                        weight_scale_words = _g_ld(
                            weight_scales, scale_offset, 1, fx.Int32
                        )[0]
                    else:
                        row = weight_tile_base + wave_columns[n_panel] + lane_row
                        weight_scale_words = _g_ld(
                            weight_scales,
                            row * (SCALES_PER_ROW // 4) + chunk,
                            1,
                            fx.Int32,
                        )[0]
                    scale_words.append(weight_scale_words)
                if const_expr(BF8_WEIGHT_CHUNKS):
                    scale_words.append(
                        _g_ld(
                            fold_references,
                            expert * K_CHUNKS + chunk,
                            1,
                            fx.Int32,
                        )[0]
                    )
                return (
                    weight_words,
                    activation_words,
                    row_scale,
                    scale_words,
                    weight_offsets,
                )

            def stage_activations(activation_words, row_scale, buffers):
                lds_factors, _, lds_activations, lds_spans = buffers
                if const_expr(guarded_gate_fast):
                    for half in range_constexpr(2):
                        _lds_st(
                            lds_activations,
                            activation_offset(load_row, k_block, half),
                            _vec(activation_words[4 * half : 4 * half + 4], fx.Int32),
                            4, fx.Int32,
                        )  # fmt: skip
                    return
                if const_expr(guarded_down_fast):
                    delta = fx.max(11 - down_row_max + fx.Int32(row_scale), fx.Int32(0))
                    low, high = _magnitude_words(delta * 0x08080808)
                    for half in range_constexpr(2):
                        first = _frag_wf(activation_words[2 * half], low, high).bitcast(
                            fx.Int32
                        )
                        second = _frag_wf(
                            activation_words[2 * half + 1], low, high
                        ).bitcast(fx.Int32)
                        _lds_st(
                            lds_activations,
                            activation_offset(load_row, k_block, half),
                            _vec([first[0], first[1], second[0], second[1]], fx.Int32),
                            4,
                            fx.Int32,
                        )
                    return
                enc = []
                if const_expr(EXPANDED_ACTIVATIONS):
                    enc = activation_words
                    fa_ = _pow2(row_scale & 0x1FF)
                    span = row_scale >> 9
                elif const_expr(CHAIN):
                    # A row whose block exponents span at
                    # most 9 (largest mx >= 7) is staged folded: code *
                    # 2^(6 - (mx - e_b)) in E4M3 (exact), factor 2^(mx - 133)
                    # for all four blocks.
                    sa4 = fx.Int32(row_scale)
                    bj = [(sa4 >> (8 * j)) & 0xFF for j in range(4)]
                    mx = fx.max(fx.max(bj[0], bj[1]), fx.max(bj[2], bj[3]))
                    mn = fx.min(fx.min(bj[0], bj[1]), fx.min(bj[2], bj[3]))
                    eb = (sa4 >> (k_block * 8)) & 0xFF
                    span = (mx >= 7).select(mx - mn, fx.Int32(99))
                    ok = span <= 9
                    if const_expr(GATE_ACTIVATION_LUT):
                        t_lo, t_hi = _magnitude_words((11 - mx + eb) * 0x08080808)
                        # E4M3 bytes for the unfolded E2M1 magnitudes times 2^-6.
                        t_lo = ok.select(t_lo, fx.Int32(0x0C080400))
                        t_hi = ok.select(t_hi, fx.Int32(0x1C181410))
                        for j in range_constexpr(4):
                            pair = _frag_wf(activation_words[j], t_lo, t_hi).bitcast(
                                fx.Int32
                            )
                            enc.extend([pair[0], pair[1]])
                    else:
                        d8 = ok.select(11 - mx + eb, fx.Int32(0)) * 0x08080808
                        t_lo, t_hi = _magnitude_words(d8)
                        for j in range_constexpr(4):
                            f = _frag_wf(activation_words[j], t_lo, t_hi).bitcast(
                                fx.Int32
                            )
                            v = _frag(activation_words[j]).bitcast(fx.Int32)
                            enc.extend([ok.select(f[0], v[0]), ok.select(f[1], v[1])])
                    fa_ = ok.select(_pow2(mx - 6), _pow2(eb + 6))
                else:
                    for j in range_constexpr(4):
                        v = _frag(activation_words[j]).bitcast(fx.Int32)
                        enc.extend([v[0], v[1]])
                    fa_ = _pow2(fx.Int32(row_scale) + 6)
                if const_expr(CHAIN):
                    # Reduce the spans of the eight rows loaded by this wave.
                    for off in (4, 8, 16):
                        span = fx.max(span, span.shuffle_xor(off, 32))
                    if lane == 0:
                        _lds_st(
                            lds_spans,
                            wave,
                            _vec([span], fx.Int32),
                            1,
                            fx.Int32,
                        )
                for q in range_constexpr(2):
                    quad = _vec(enc[4 * q : 4 * q + 4], fx.Int32)
                    _lds_st(
                        lds_activations,
                        activation_offset(load_row, k_block, q),
                        quad,
                        4,
                        fx.Int32,
                    )
                # The swizzled pitch shifts each eight-row store to distinct banks.
                _lds_st(
                    lds_factors,
                    k_block * FACTOR_LDS_PITCH + load_row,
                    _vec([fa_]),
                    1,
                    fx.Float32,
                )

            def stage_weights(lds_weights, weight_words, weight_offsets):
                if const_expr(not WEIGHTS_IN_REGISTERS):
                    for i in range_constexpr(LOADS_PER_THREAD):
                        if const_expr(EXPAND_WEIGHT_TILES and fold_weights):
                            low, high = _magnitude_words(
                                weight_offsets[i], bf8=NORMALIZED_BF8_BLOCKS
                            )
                        for q in range_constexpr(2):
                            pair = weight_words[i * 4 + 2 * q : i * 4 + 2 * q + 2]
                            if const_expr(EXPAND_WEIGHT_TILES):
                                decoded = []
                                for j in range_constexpr(2):
                                    if const_expr(fold_weights):
                                        fragment = _frag_wf(
                                            pair[j],
                                            low,
                                            high,
                                            bf8=NORMALIZED_BF8_BLOCKS,
                                        )
                                    else:
                                        fragment = _frag(pair[j])
                                    words = fragment.bitcast(fx.Int32)
                                    decoded.extend([words[0], words[1]])
                                pair = decoded
                            if const_expr(HYBRID_GATE):
                                for step in range_constexpr(2):
                                    _lds_st(
                                        lds_weights,
                                        weight_k16_offset(
                                            load_columns[i][0],
                                            2 * weight_k_block + step,
                                            q,
                                        ),
                                        _vec(pair[2 * step : 2 * step + 2], fx.Int32),
                                        2,
                                        fx.Int32,
                                    )
                            else:
                                _lds_st(
                                    lds_weights,
                                    weight_offset(
                                        load_columns[i][0], weight_k_block, q
                                    ),
                                    _vec(pair, fx.Int32),
                                    WEIGHT_FRAGMENT_WORDS,
                                    fx.Int32,
                                )

            def stage_chunk(
                weight_words, activation_words, row_scale, weight_offsets, slot
            ):
                """Publish the operands and their scale metadata in one slot."""
                buffers = lds_slot(slot, slot)
                stage_weights(buffers[1], weight_words, weight_offsets)
                if const_expr(not (REUSE_ACTIVATIONS or HYBRID_GATE)):
                    stage_activations(activation_words, row_scale, buffers)

            def publish_chunk(
                weight_words, activation_words, row_scale, weight_offsets, slot
            ):
                if const_expr(COOPERATIVE_WEIGHT_COLUMNS):
                    buffers = lds_slot(slot, slot)
                    stage_weights(buffers[1], weight_words, weight_offsets)
                    if const_expr(not REUSE_ACTIVATIONS):  # noqa: SIM102
                        if tid % 4 < K_BLOCKS:
                            stage_activations(activation_words, row_scale, buffers)
                elif const_expr(SHORT_CHUNK):
                    if tid % 4 < K_BLOCKS:
                        stage_chunk(
                            weight_words,
                            activation_words,
                            row_scale,
                            weight_offsets,
                            slot,
                        )
                else:
                    stage_chunk(
                        weight_words, activation_words, row_scale, weight_offsets, slot
                    )

            def compute_column_tile(column_tile, first_scales, panel_count=M_PANELS):
                """Consume one column tile and stage the next."""
                M_PANELS = panel_count
                ACC_VALUES = M_PANELS * N_PANELS * 8
                tile_columns = [column_tile * TILE_STRIDE + c for c in wave_columns]
                weight_rows = [expert * N + c + lane_row for c in tile_columns]
                weight_bases, weight_base_bytes = [], []
                if const_expr(fold_weights):
                    weight_bases = [
                        _g_ld(fold_references, r_, 1, fx.Uint8)[0].to(fx.Int32) & 0xFF
                        for r_ in weight_rows
                    ]
                    # R - 5 in every byte, to take from the W scale words.
                    bias = 13 if NORMALIZED_BF8_BLOCKS else 5
                    weight_base_bytes = [
                        (r_ - bias) * 0x01010101 for r_ in weight_bases
                    ]
                if const_expr(gate_up):
                    output_column = tile_columns[0]
                next_tile = fx.min(column_tile + 1, first_tile + (TILES_PER_GROUP - 1))
                if const_expr(LDS_BUFFERS == 2):
                    # Keep alternating across column tiles, including odd K depths.
                    first_slot = ((column_tile - first_tile) * K_CHUNKS) & 1

                def prefetch_next(chunk, last_chunk):
                    next_chunk = last_chunk.select(fx.Int32(0), chunk + 1)
                    next_column = last_chunk.select(next_tile, column_tile)
                    return prefetch_chunk(next_chunk, next_column)

                def weight_slot(chunk):
                    if const_expr(LDS_BUFFERS == 2):
                        return (first_slot + chunk) & 1
                    return fx.Int32(0)

                def publish_next(payload, read_slot):
                    if const_expr(LDS_BUFFERS == 2):
                        write_slot = read_slot ^ 1
                    else:
                        _lds_barrier()
                        write_slot = read_slot
                    weights, activations, row_scale, _, weight_offsets = payload
                    publish_chunk(
                        weights, activations, row_scale, weight_offsets, write_slot
                    )
                    _lds_barrier()

                def activation_fragments(lds_activations, m_panel, k_block, k_half):
                    row = row_start + m_panel * 16 + lane_row
                    offset = activation_offset(row, k_block, k_half)
                    words = _lds_ld(lds_activations, offset, 4, fx.Int32)
                    return [
                        _vec([words[2 * pair], words[2 * pair + 1]], fx.Int32).bitcast(
                            fx.Float8E4M3FN
                        )
                        for pair in range(2)
                    ]

                def activation_factors(lds_factors, m_panel, k_block):
                    if const_expr(TRANSPOSE_OUTPUT):
                        row = row_start + m_panel * 16 + lane_row
                        offset = k_block * FACTOR_LDS_PITCH + row
                        factor = _lds_ld(lds_factors, offset, 1, fx.Float32)[0]
                        return [factor] * 8
                    offset = (
                        k_block * FACTOR_LDS_PITCH
                        + row_start
                        + m_panel * 16
                        + 8 * half_wave
                    )
                    low = _lds_ld(lds_factors, offset, 4, fx.Float32)
                    high = _lds_ld(lds_factors, offset + 4, 4, fx.Float32)
                    return [low[i] for i in range(4)] + [high[i] for i in range(4)]

                def decode_weights(words, scales, k_block, size, *, bf8=False):
                    if const_expr(fold_weights or bf8):
                        # Replicate the block's exponent adjustment across bytes.
                        offset = fx.Int32(
                            fx.rocdl.perm_b32(
                                scales, scales, fx.Int32(k_block * 0x01010101)
                            )
                        )
                        low, high = _magnitude_words(offset, bf8=bf8)
                        return [
                            _frag_wf(words[i], low, high, bf8=bf8) for i in range(size)
                        ]
                    return [_frag(words[i]) for i in range(size)]

                def weight_fragments(
                    lds_weights, n_panel, k_block, scales, chunk, *, bf8=False
                ):
                    if const_expr(EXPANDED_WEIGHT_REGISTERS):
                        column = expert * N + tile_columns[n_panel] + lane_row
                        block = chunk * K_BLOCKS + k_block
                        panel_block = column // 16 * SCALES_PER_ROW + block
                        offset = (panel_block * WAVE_SIZE + lane) * 4
                        words = _g_ld(weight_codes, offset, 4, fx.Int32)
                    elif const_expr(WEIGHTS_IN_REGISTERS):
                        column = tile_columns[n_panel] + lane_row
                        offset = (
                            (expert * N + column) * WORDS_PER_ROW
                            + chunk * (CHUNK_K // 8)
                            + k_block * 4
                            + half_wave * 2
                        )
                        words = _g_ld(weight_codes, offset, 2, fx.Int32)
                    else:
                        column = column_wave * WAVE_N + n_panel * 16 + lane_row
                        offset = weight_offset(column, k_block, half_wave)
                        words = _lds_ld(
                            lds_weights, offset, WEIGHT_FRAGMENT_WORDS, fx.Int32
                        )
                    if const_expr(EXPAND_WEIGHT_TILES or EXPANDED_WEIGHT_REGISTERS):
                        dtype = fx.Float8E5M2 if bf8 else fx.Float8E4M3FN
                        return [
                            _vec([words[2 * j], words[2 * j + 1]], fx.Int32).bitcast(
                                dtype
                            )
                            for j in range(2)
                        ]
                    return decode_weights(words, scales, k_block, 2, bf8=bf8)

                def chained_activations(lds_activations, m_panel, k_group):
                    if const_expr(PAIR_K_BLOCKS):
                        k_block = 2 * k_group + half_wave
                        return activation_fragments(
                            lds_activations, m_panel, k_block, 0
                        ) + activation_fragments(lds_activations, m_panel, k_block, 1)
                    return activation_fragments(
                        lds_activations, m_panel, k_group, half_wave
                    )

                def chained_weights(lds_weights, n_panel, k_group, scales, chunk):
                    if const_expr(PAIR_K_BLOCKS):
                        # Each half of the wave loads a whole K32 block. The
                        # exponent guard makes the reordered K128 dot exact.
                        k_block = 2 * k_group + half_wave
                        column = tile_columns[n_panel] + lane_row
                        offset = (
                            (expert * N + column) * WORDS_PER_ROW
                            + chunk * (CHUNK_K // 8)
                            + k_block * 4
                        )
                        words = _g_ld(weight_codes, offset, 4, fx.Int32)
                        return decode_weights(words, scales, k_block, 4)
                    return weight_fragments(
                        lds_weights, n_panel, k_group, scales, chunk
                    )

                def dot_fragment(a, w, acc, *, bf8=False):
                    if const_expr(TRANSPOSE_OUTPUT):
                        return _wmma(w, a, acc, bf8=bf8, transpose=True)
                    return _wmma(a, w, acc, bf8=bf8)

                def accumulate_block(
                    accumulators, scale_words, k_block, buffers, chunk, *, bf8=False
                ):
                    """Apply K32 scales to one block's two-WMMA dot products."""
                    lds_factors, lds_weights, lds_activations, _ = buffers
                    zero = fx.Vector.filled(8, 0.0, fx.Float32)
                    a_fragments = [
                        activation_fragments(lds_activations, m, k_block, half_wave)
                        for m in range(M_PANELS)
                    ]
                    w_fragments, w_factors = [], []
                    for n in range_constexpr(N_PANELS):
                        w_fragments.append(
                            weight_fragments(
                                lds_weights, n, k_block, scale_words[n], chunk, bf8=bf8
                            )
                        )
                        if const_expr(not fold_weights and not bf8):
                            exponent = (scale_words[n] >> (8 * k_block)) & 0xFF
                            w_factors.append(_pow2(exponent + 6))

                    updated = []
                    for m in range_constexpr(M_PANELS):
                        if const_expr(not NORMALIZED_BF8_BLOCKS):
                            a_factors = activation_factors(lds_factors, m, k_block)
                        for n in range_constexpr(N_PANELS):
                            dot = dot_fragment(
                                a_fragments[m][0], w_fragments[n][0], zero, bf8=bf8
                            )
                            dot = dot_fragment(
                                a_fragments[m][1], w_fragments[n][1], dot, bf8=bf8
                            )
                            first = (m * N_PANELS + n) * 8
                            if const_expr(NORMALIZED_BF8_BLOCKS):
                                # Preserve K32 order in the shared scale.
                                updated.extend(
                                    dot[i] + accumulators[first + i] for i in range(8)
                                )
                            elif const_expr(fold_weights or bf8):
                                updated.extend(
                                    fx.fma(
                                        dot[i], a_factors[i], accumulators[first + i]
                                    )
                                    for i in range(8)
                                )
                            elif const_expr(TRANSPOSE_OUTPUT):
                                for i in range_constexpr(8):
                                    factor = fx.Float32(
                                        gpu.shuffle_idx(
                                            w_factors[n], 8 * half_wave + i, 32
                                        )
                                    )
                                    updated.append(
                                        fx.fma(
                                            dot[i],
                                            a_factors[i] * factor,
                                            accumulators[first + i],
                                        )
                                    )
                            else:
                                updated.extend(
                                    fx.fma(
                                        dot[i],
                                        a_factors[i] * w_factors[n],
                                        accumulators[first + i],
                                    )
                                    for i in range(8)
                                )
                    return _vec(updated)

                def accumulate_chunk(accumulators, scale_words, buffers, chunk):
                    """Chain a complete K chunk with a common activation scale."""
                    lds_factors, lds_weights, lds_activations, _ = buffers
                    zero = fx.Vector.filled(8, 0.0, fx.Float32)
                    a_fragments = []
                    for k_group in range_constexpr(CHAIN_K_GROUPS):
                        a_fragments.append(
                            [
                                chained_activations(lds_activations, m, k_group)
                                for m in range(M_PANELS)
                            ]
                        )
                    # The row factors are identical across the four K32 blocks.
                    if const_expr(not EXACT_FAST):
                        factors = [
                            activation_factors(lds_factors, m, 0)
                            for m in range(M_PANELS)
                        ]

                    def dot_start(offset):
                        if const_expr(EXACT_FAST):
                            return _vec([accumulators[offset + i] for i in range(8)])
                        return zero

                    def scaled_dot(dot, m, offset, i):
                        if const_expr(EXACT_FAST):
                            return dot[i]
                        return fx.fma(dot[i], factors[m][i], accumulators[offset + i])

                    updated = [None] * ACC_VALUES
                    if const_expr(CHAIN_PANEL_GROUP):
                        # Issue independent dot products between dependent WMMAs.
                        for first in range_constexpr(0, N_PANELS, CHAIN_PANEL_GROUP):
                            dots = [
                                dot_start((m * N_PANELS + first + n) * 8)
                                for n in range(CHAIN_PANEL_GROUP)
                                for m in range(M_PANELS)
                            ]
                            for k_group in range_constexpr(CHAIN_K_GROUPS):
                                weights = [
                                    chained_weights(
                                        lds_weights,
                                        first + n,
                                        k_group,
                                        scale_words[first + n],
                                        chunk,
                                    )
                                    for n in range(CHAIN_PANEL_GROUP)
                                ]
                                for fragment in range_constexpr(CHAIN_WMMAS_PER_GROUP):
                                    for n in range_constexpr(CHAIN_PANEL_GROUP):
                                        for m in range_constexpr(M_PANELS):
                                            index = n * M_PANELS + m
                                            dots[index] = dot_fragment(
                                                a_fragments[k_group][m][fragment],
                                                weights[n][fragment],
                                                dots[index],
                                            )
                            for n in range_constexpr(CHAIN_PANEL_GROUP):
                                for m in range_constexpr(M_PANELS):
                                    dot = dots[n * M_PANELS + m]
                                    offset = (m * N_PANELS + first + n) * 8
                                    for i in range_constexpr(8):
                                        updated[offset + i] = scaled_dot(
                                            dot, m, offset, i
                                        )
                        return _vec(updated)
                    for n in range_constexpr(N_PANELS):
                        w_fragments = []
                        for k_group in range_constexpr(CHAIN_K_GROUPS):
                            w_fragments.append(
                                chained_weights(
                                    lds_weights, n, k_group, scale_words[n], chunk
                                )
                            )
                        for m in range_constexpr(M_PANELS):
                            first = (m * N_PANELS + n) * 8
                            dot = dot_start(first)
                            for k_group in range_constexpr(CHAIN_K_GROUPS):
                                a, w = a_fragments[k_group][m], w_fragments[k_group]
                                for fragment in range_constexpr(CHAIN_WMMAS_PER_GROUP):
                                    dot = dot_fragment(a[fragment], w[fragment], dot)
                            for i in range_constexpr(8):
                                updated[first + i] = scaled_dot(dot, m, first, i)
                    return _vec(updated)

                def accumulate_blocks(
                    accumulators, scale_words, buffers, chunk, *, bf8=False
                ):
                    if const_expr(UNROLL_K32):
                        for block in range_constexpr(K_BLOCKS):
                            accumulators = accumulate_block(
                                accumulators,
                                scale_words,
                                block,
                                buffers,
                                chunk,
                                bf8=bf8,
                            )
                    else:
                        for block, state in range(
                            0, K_BLOCKS, 1, init=[accumulators], unroll=1
                        ):  # ty: ignore[no-matching-overload, not-iterable]
                            updated = accumulate_block(
                                fx.Vector(state[0]),
                                scale_words,
                                fx.Int32(block),
                                buffers,
                                chunk,
                                bf8=bf8,
                            )
                            result = yield [updated]
                        accumulators = fx.Vector(result)
                    return accumulators

                def accumulate_hybrid(accumulators, lds_weights, chunk):
                    """Read exact A from global memory and reuse decoded B in LDS."""
                    if const_expr(ROTATION):
                        chunk = (chunk + expert * ROTATION) % K_CHUNKS
                    a_bases = []
                    for m in range_constexpr(M_PANELS):
                        slot = slot_ids[m]
                        token = (slot < routed_rows).select(slot // A_DIV, fx.Int32(0))
                        a_bases.append(
                            token * (K // 4) + chunk * (CHUNK_K // 4) + 4 * half_wave
                        )
                    b_rows = [
                        column_wave * WAVE_N + 16 * n + lane_row
                        for n in range(N_PANELS)
                    ]

                    def load_operands(step):
                        offset = (step // 2) * 8 + (step % 2) * 2
                        activations = [
                            _g_ld(activation_codes, base + offset, 2, fx.Int32).bitcast(
                                fx.Float8E4M3FN
                            )
                            for base in a_bases
                        ]
                        weights = [
                            _lds_ld(
                                lds_weights,
                                weight_k16_offset(row, step, half_wave),
                                2,
                                fx.Int32,
                            ).bitcast(fx.Float8E4M3FN)
                            for row in b_rows
                        ]
                        return activations, weights

                    dots = [
                        _vec([accumulators[8 * panel + i] for i in range(8)])
                        for panel in range(M_PANELS * N_PANELS)
                    ]
                    operands = []
                    for step in range_constexpr(OPERAND_LOOKAHEAD):
                        operands.append(load_operands(step))
                    for step in range_constexpr(K16_STEPS):
                        if const_expr(step + OPERAND_LOOKAHEAD < K16_STEPS):
                            operands.append(load_operands(step + OPERAND_LOOKAHEAD))
                        activations, weights = operands[step]
                        for m in range_constexpr(M_PANELS):
                            for n in range_constexpr(N_PANELS):
                                panel = m * N_PANELS + n
                                dots[panel] = dot_fragment(
                                    activations[m], weights[n], dots[panel]
                                )
                    return _vec([dot[i] for dot in dots for i in range(8)])

                def consume_chunk(accumulators, weight_scale_words, chunk):
                    read_slot = weight_slot(chunk)
                    weight_chunk = chunk
                    if const_expr(WEIGHTS_IN_REGISTERS and ROTATION):
                        weight_chunk = (chunk + expert * ROTATION) % K_CHUNKS
                    if const_expr(REUSE_ACTIVATIONS):
                        buffers = lds_slot(read_slot, chunk)
                    else:
                        buffers = lds_slot(read_slot, read_slot)
                    if const_expr(HYBRID_GATE):
                        return accumulate_hybrid(accumulators, buffers[1], chunk)
                    if const_expr(CHAIN and not guarded_gate_fast):
                        # Chain the chunk when its rows (staged span) plus
                        # this wave's columns span at most 9 exponents.
                        weight_span = fx.Int32(0)
                        for w_ in weight_scale_words:
                            bw_ = [(w_ >> (8 * j)) & 0xFF for j in range(4)]
                            hi_ = fx.max(fx.max(bw_[0], bw_[1]), fx.max(bw_[2], bw_[3]))
                            lo_ = fx.min(fx.min(bw_[0], bw_[1]), fx.min(bw_[2], bw_[3]))
                            weight_span = fx.max(weight_span, hi_ - lo_)
                        for off in (1, 2, 4, 8):
                            weight_span = fx.max(
                                weight_span, weight_span.shuffle_xor(off, 32)
                            )
                        # The exponent check covers each routed-row tile independently.
                        span_start = fx.Int32(0)
                        if const_expr(ROW_TILES > 1):
                            span_start = wave // COLUMN_WAVES * COLUMN_WAVES
                        row_spans = _lds_ld(
                            buffers[3], span_start, COLUMN_WAVES, fx.Int32
                        )
                        activation_span = fx.max(row_spans[0], row_spans[1])
                        if const_expr(COLUMN_WAVES == 4):
                            activation_span = fx.max(
                                activation_span, fx.max(row_spans[2], row_spans[3])
                            )
                    if const_expr(
                        fold_weights
                        and not EXPAND_WEIGHT_TILES
                        and not EXPANDED_WEIGHT_REGISTERS
                    ):
                        shift = 2 if NORMALIZED_BF8_BLOCKS else 3
                        weight_scale_words = [
                            (w_ - r_) << shift
                            for w_, r_ in zip(weight_scale_words, weight_base_bytes)
                        ]
                    if const_expr(NORMALIZED_BF8_BLOCKS):
                        return accumulate_blocks(
                            accumulators,
                            weight_scale_words,
                            buffers,
                            weight_chunk,
                            bf8=True,
                        )
                    if const_expr(EXACT_FAST):
                        return accumulate_chunk(
                            accumulators, weight_scale_words, buffers, weight_chunk
                        )
                    if const_expr(CHAIN):
                        if activation_span + weight_span <= 9:
                            accumulators = accumulate_chunk(
                                accumulators, weight_scale_words, buffers, weight_chunk
                            )
                        else:
                            accumulators = accumulate_blocks(
                                accumulators, weight_scale_words, buffers, weight_chunk
                            )
                    elif const_expr(BF8_WEIGHT_CHUNKS):
                        if weight_scale_words[-1] != 0:
                            offsets = [
                                (scales - 0x72727272) << 2
                                for scales in weight_scale_words[:N_PANELS]
                            ]
                            accumulators = accumulate_blocks(
                                accumulators, offsets, buffers, weight_chunk, bf8=True
                            )
                        else:
                            accumulators = accumulate_blocks(
                                accumulators, weight_scale_words, buffers, weight_chunk
                            )
                    else:
                        accumulators = accumulate_blocks(
                            accumulators, weight_scale_words, buffers, weight_chunk
                        )
                    return accumulators

                def accumulate_register_pipeline():
                    """Look ahead with both exact operands in registers."""
                    input_bases = []
                    for slot in slot_ids:
                        input_row = (slot < routed_rows).select(
                            slot // A_DIV, fx.Int32(0)
                        )
                        input_bases.append(input_row * (K // 4) + half_wave * 4)
                    panel_bases = [
                        (row // 16 * SCALES_PER_ROW * WAVE_SIZE + lane) * 4
                        for row in weight_rows
                    ]

                    def load_group(block):
                        fragments = []
                        for offset in range_constexpr(REGISTER_K32_GROUP):
                            k32 = block + offset
                            fragments.extend(
                                _g_ld(activation_codes, base + k32 * 8, 4, fx.Int32)
                                for base in input_bases
                            )
                            fragments.extend(
                                _g_ld(
                                    weight_codes,
                                    base + k32 * (WAVE_SIZE * 4),
                                    4,
                                    fx.Int32,
                                )
                                for base in panel_bases
                            )
                        return fragments

                    def consume_group(acc, fragments):
                        dots = [
                            _vec([acc[panel * 8 + i] for i in range(8)])
                            for panel in range(M_PANELS * N_PANELS)
                        ]
                        for step in range_constexpr(REGISTER_K32_GROUP):
                            panel_offset = step * (M_PANELS + N_PANELS)
                            operands = fragments[
                                panel_offset : panel_offset + M_PANELS + N_PANELS
                            ]
                            for half in range_constexpr(2):
                                items = [
                                    _vec(
                                        [words[2 * half], words[2 * half + 1]],
                                        fx.Int32,
                                    ).bitcast(fx.Float8E4M3FN)
                                    for words in operands
                                ]
                                for m in range_constexpr(M_PANELS):
                                    for n in range_constexpr(N_PANELS):
                                        panel = m * N_PANELS + n
                                        dots[panel] = dot_fragment(
                                            items[m], items[M_PANELS + n], dots[panel]
                                        )
                        return _vec([v[i] for v in dots for i in range(8)])

                    block = fx.Int32(0)
                    if const_expr(ROTATION):
                        block = (expert * ROTATION % K_CHUNKS) * K_BLOCKS
                    zero = fx.Vector.filled(ACC_VALUES, 0.0, fx.Float32)
                    initial = load_group(block)
                    iterations = SCALES_PER_ROW // REGISTER_K32_GROUP - 1
                    if const_expr(iterations == 0):
                        return consume_group(zero, initial)
                    for _, state in range(
                        0, iterations, 1, init=[zero, block, *initial]
                    ):  # ty: ignore[no-matching-overload, not-iterable]
                        acc, current = fx.Vector(state[0]), fx.Int32(state[1])
                        operands = [fx.Vector(v) for v in state[2:]]
                        next_block = current + REGISTER_K32_GROUP
                        next_block = (next_block == SCALES_PER_ROW).select(
                            fx.Int32(0), next_block
                        )
                        if const_expr(PREFETCH):
                            upcoming = load_group(next_block)
                        updated = consume_group(acc, operands)
                        if const_expr(not PREFETCH):
                            upcoming = load_group(next_block)
                        result = yield [updated, next_block, *upcoming]
                    return consume_group(
                        fx.Vector(result[0]), [fx.Vector(v) for v in result[2:]]
                    )

                if const_expr(REGISTER_K32_GROUP):
                    accumulators = accumulate_register_pipeline()
                    final_scales = []
                else:
                    accumulators = fx.Vector.filled(ACC_VALUES, 0.0, fx.Float32)
                    if const_expr(SKIP_TERMINAL_STAGE and TILES_PER_GROUP == 1):
                        steps = fx.Int32(K_CHUNKS - 1)
                    elif const_expr(SKIP_TERMINAL_STAGE):
                        steps = (column_tile == next_tile).select(
                            fx.Int32(K_CHUNKS - 1), fx.Int32(K_CHUNKS)
                        )
                    else:
                        steps = fx.Int32(K_CHUNKS)
                    for chunk, state in range(
                        0, steps, 1, init=[accumulators, *first_scales]
                    ):  # ty: ignore[no-matching-overload, not-iterable]
                        chunk = fx.Int32(chunk)
                        last = chunk == K_CHUNKS - 1
                        if const_expr(PREFETCH):
                            next_stage = prefetch_next(chunk, last)
                        accumulators = consume_chunk(
                            fx.Vector(state[0]), [fx.Int32(v) for v in state[1:]], chunk
                        )
                        if const_expr(not PREFETCH):
                            # Load after the WMMAs to shorten operand live ranges.
                            next_stage = prefetch_next(chunk, last)
                        publish_next(next_stage, weight_slot(chunk))
                        result = yield [accumulators, *next_stage[3]]
                    accumulators = fx.Vector(result[0])
                    final_scales = [fx.Int32(v) for v in result[1:]]
                    if const_expr(SKIP_TERMINAL_STAGE):
                        # The final chunk has no successor and leaves LDS untouched.
                        if const_expr(TILES_PER_GROUP == 1):
                            accumulators = consume_chunk(
                                accumulators, final_scales, fx.Int32(K_CHUNKS - 1)
                            )
                        else:
                            if column_tile == next_tile:
                                accumulators = consume_chunk(
                                    accumulators, final_scales, fx.Int32(K_CHUNKS - 1)
                                )
                if const_expr(EXACT_FAST):
                    scales = fx.get_iter(fx.rocdl.make_buffer_tensor(row_exponents))
                    row_factors = []
                    for slot in slot_ids:
                        token = (slot < routed_rows).select(slot // A_DIV, fx.Int32(0))
                        exponent = _g_ld(scales, token, 1, fx.Uint8)[0]
                        row_factors.append(_pow2((exponent.to(fx.Int32) & 0xFF) - 6))
                    accumulators = _vec(
                        [
                            accumulators[i] * row_factors[i // (8 * N_PANELS)]
                            for i in range(ACC_VALUES)
                        ]
                    )
                if const_expr(fold_weights):
                    # Restore the weight column's common power of two.
                    if const_expr(TRANSPOSE_OUTPUT):
                        refs = [
                            _g_ld(
                                fold_references,
                                expert * N + c + 8 * half_wave,
                                8,
                                fx.Uint8,
                            )
                            for c in tile_columns
                        ]
                        accumulators = _vec(
                            [
                                accumulators[t * 8 + i]
                                * _pow2(refs[t % N_PANELS][i].to(fx.Int32) & 0xFF)
                                for t in range(M_PANELS * N_PANELS)
                                for i in range(8)
                            ]
                        )
                    else:
                        pr = [_pow2(r_) for r_ in weight_bases]
                        accumulators = _vec(
                            [
                                accumulators[t * 8 + i] * pr[t % N_PANELS]
                                for t in range(M_PANELS * N_PANELS)
                                for i in range(8)
                            ]
                        )

                if const_expr(TRANSPOSE_OUTPUT and gate_up):
                    for m in range_constexpr(M_PANELS):
                        gate = [accumulators[m * N_PANELS * 8 + i] for i in range(16)]
                        up = [
                            accumulators[m * N_PANELS * 8 + 16 + i] for i in range(16)
                        ]
                        slot = slot_ids[m]
                        if slot < routed_rows:
                            sexp, words = _act_quant_transposed(gate, up, silu_table)
                            offset = (
                                slot * (INTERMEDIATE // 8)
                                + output_column // 8
                                + half_wave
                            )
                            for panel in range_constexpr(2):
                                _g_st(
                                    projection_output,
                                    offset + 2 * panel,
                                    _vec([words[panel]], fx.Int32),
                                    1,
                                    fx.Int32,
                                )
                            if half_wave == 0:
                                _g_st(
                                    projection_scales,
                                    slot * (INTERMEDIATE // MX_BLOCK_K)
                                    + output_column // MX_BLOCK_K,
                                    _vec([(sexp + 127).to(fx.Uint8)], fx.Uint8),
                                    1,
                                    fx.Uint8,
                                )
                elif const_expr(TRANSPOSE_OUTPUT):
                    # A lane owns one routed row and eight contiguous columns.
                    for m in range_constexpr(M_PANELS):
                        slot = slot_ids[m]
                        if slot < routed_rows:
                            for n in range_constexpr(N_PANELS):
                                first = (m * N_PANELS + n) * 8
                                vals = _vec(
                                    [
                                        (accumulators[first + i] * slot_weights[m]).to(
                                            fx.BFloat16
                                        )
                                        for i in range(8)
                                    ],
                                    fx.BFloat16,
                                )
                                _g_st(
                                    projection_output,
                                    slot_offset(slot, tile_columns[n] + 8 * half_wave),
                                    vals,
                                    8,
                                    fx.BFloat16,
                                    cache_modifier=SLOT_STORE_HINT,
                                )
                else:
                    for m_panel in range_constexpr(M_PANELS):
                        for i in range_constexpr(8):
                            s = fx.Int32(
                                gpu.shuffle_idx(
                                    slot_ids[m_panel], 8 * half_wave + i, 32
                                )
                            )
                            vals = [
                                accumulators[(m_panel * N_PANELS + n_panel) * 8 + i]
                                for n_panel in range(N_PANELS)
                            ]
                            if const_expr(gate_up):
                                g0, g1, u0, u1 = [_round_bf16(v) for v in vals]
                                sexp, words = _act_quant_words(
                                    g0, g1, u0, u1, silu_table
                                )
                                if (s < routed_rows) & (lane_row % 8 == 0):
                                    base = (
                                        s * (INTERMEDIATE // 8)
                                        + output_column // 8
                                        + lane_row // 8
                                    )
                                    _g_st(
                                        projection_output,
                                        base,
                                        _vec([words[0]], fx.Int32),
                                        1,
                                        fx.Int32,
                                    )
                                    _g_st(
                                        projection_output,
                                        base + 2,
                                        _vec([words[1]], fx.Int32),
                                        1,
                                        fx.Int32,
                                    )
                                    if lane_row == 0:
                                        _g_st(
                                            projection_scales,
                                            s * (INTERMEDIATE // MX_BLOCK_K)
                                            + output_column // MX_BLOCK_K,
                                            _vec([(sexp + 127).to(fx.Uint8)], fx.Uint8),
                                            1,
                                            fx.Uint8,
                                        )
                            else:
                                w = fx.Float32(
                                    gpu.shuffle_idx(
                                        slot_weights[m_panel], 8 * half_wave + i, 32
                                    )
                                )
                                if s < routed_rows:
                                    if const_expr(PACKED_SLOTS):
                                        # In each wave tile, the N panels of a lane
                                        # are adjacent in the intermediate slot.
                                        packed_column = (
                                            tile_columns[0] + lane_row * N_PANELS
                                        )
                                        _g_st(
                                            projection_output,
                                            slot_offset(s, packed_column),
                                            _vec(
                                                [(v * w).to(fx.BFloat16) for v in vals],
                                                fx.BFloat16,
                                            ),
                                            N_PANELS,
                                            fx.BFloat16,
                                            cache_modifier=SLOT_STORE_HINT,
                                        )
                                    else:
                                        for n_panel in range_constexpr(N_PANELS):
                                            v = vals[n_panel] * w
                                            _g_st(
                                                projection_output,
                                                slot_offset(
                                                    s, tile_columns[n_panel] + lane_row
                                                ),
                                                _vec([v.to(fx.BFloat16)], fx.BFloat16),
                                                1,
                                                fx.BFloat16,
                                                cache_modifier=SLOT_STORE_HINT,
                                            )
                return final_scales

            if const_expr(REGISTER_K32_GROUP):
                for column_tile in range(0, TILES_PER_GROUP):
                    compute_column_tile(first_tile + fx.Int32(column_tile), [])
            else:
                (
                    initial_weights,
                    initial_activations,
                    initial_row_scale,
                    first_scales,
                    weight_offsets,
                ) = prefetch_chunk(fx.Int32(0), first_tile)
                publish_chunk(
                    initial_weights,
                    initial_activations,
                    initial_row_scale,
                    weight_offsets,
                    fx.Int32(0),
                )
                if const_expr(REUSE_ACTIVATIONS):
                    for chunk in range_constexpr(K_CHUNKS):
                        packed, scale = prefetch_activations(fx.Int32(chunk))
                        stage_activations(
                            packed, scale, lds_slot(fx.Int32(0), fx.Int32(chunk))
                        )
                _lds_barrier()
                if const_expr(TILES_PER_GROUP == 1):
                    if const_expr(ADAPTIVE_GATE_PANELS):
                        if gate_panels == M_PANELS:
                            compute_column_tile(first_tile, first_scales, M_PANELS)
                        else:
                            if const_expr(ADAPTIVE_GATE_PANELS == 1):
                                if gate_panels == 2:
                                    compute_column_tile(first_tile, first_scales, 2)
                                else:
                                    compute_column_tile(first_tile, first_scales, 1)
                            else:
                                compute_column_tile(first_tile, first_scales, 2)
                    else:
                        compute_column_tile(first_tile, first_scales)
                else:
                    for ntl, tstate in range(0, TILES_PER_GROUP, 1, init=first_scales):  # ty: ignore[no-matching-overload, not-iterable]
                        sw_next = compute_column_tile(
                            first_tile + fx.Int32(ntl), [fx.Int32(v) for v in tstate]
                        )
                        tres = yield sw_next  # noqa: F841

            if const_expr(FUSE_REDUCTION):
                # Publish each BF16 slot before incrementing its token's counter.
                # The last arrival in this column group reduces all slots.
                agent = fx.rocdl.SyncScope.Agent
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
                gpu.barrier()
                lds_completed_tokens = storage.completed_tokens.ptr
                if tid < TILE_M:
                    if const_expr(WAVE_REDUCTION and ROW_TILES == 1):
                        srow = slot_ids[0]
                        if const_expr(M_PANELS == 2):
                            srow = (half_wave == 0).select(srow, slot_ids[1])
                    else:
                        # Counting lanes cover every routed row, including those
                        # computed by other row waves.
                        srow = _g_ld(
                            sorted_slots, row_block * TILE_M + tid, 1, fx.Int32
                        )[0]
                    tok = fx.Int32(-1)
                    if srow < routed_rows:
                        t = srow // top_k
                        ctr = column_group * (routed_rows // top_k) + t
                        ptr = fx.inttoptr(
                            fx.PointerType.get(
                                fx.Int32.ir_type, fx.AddressSpace.Global, 4
                            ),
                            fx.ptrtoint(fx.get_iter(out_s)) + fx.Int64(ctr) * 4,
                        )
                        old = fx.atomic_add(
                            ptr,
                            fx.Int32(1),
                            syncscope=agent,
                            ordering=fx.AtomicOrdering.AcqRel,
                        )
                        if old == top_k - 1:
                            tok = t
                    if const_expr(WAVE_REDUCTION):
                        # Store one completion list per wave that counted routes.
                        list_start = (
                            wave * TOKEN_WAVE_PITCH
                            if const_expr(MULTIROW_WAVE_REDUCTION)
                            else fx.Int32(0)
                        )
                        mask = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, tok >= 0)).to(
                            fx.Uint32
                        )
                        lower_lanes = (fx.Uint32(1) << lane.to(fx.Uint32)) - 1
                        if tok >= 0:
                            rank = fx.Int32(fx.ctpop(mask & lower_lanes))
                            _lds_st(
                                lds_completed_tokens,
                                list_start + rank + 1,
                                _vec([tok], fx.Int32),
                                1,
                                fx.Int32,
                            )
                        if lane == 0:
                            count = fx.Int32(fx.ctpop(mask))
                            _lds_st(
                                lds_completed_tokens,
                                list_start,
                                _vec([count], fx.Int32),
                                1,
                                fx.Int32,
                            )
                    else:
                        _lds_st(
                            lds_completed_tokens,
                            tid,
                            _vec([tok], fx.Int32),
                            1,
                            fx.Int32,
                        )
                gpu.barrier()
                # Every thread acquires: a workgroup can span two L0 caches.
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)

                def reduce_token(tok, reducer_lane):
                    for first in range_constexpr(0, REDUCE_STRIPES, STRIPES_PER_BATCH):
                        end = min(first + STRIPES_PER_BATCH, REDUCE_STRIPES)
                        columns = [
                            first_tile * TILE_N
                            + (c * REDUCE_THREADS + reducer_lane) * REDUCE_WIDTH
                            for c in range_constexpr(first, end)
                        ]
                        sums = [[fx.Float32(0.0)] * REDUCE_WIDTH for _ in columns]
                        for slot_index in range_constexpr(top_k):
                            # Interleave the stripe loads while keeping slot order.
                            slot = tok * top_k + slot_index
                            values = [
                                _g_ld(
                                    projection_output,
                                    slot_offset(slot, column),
                                    REDUCE_WIDTH,
                                    fx.BFloat16,
                                )
                                for column in columns
                            ]
                            sums = [
                                [
                                    acc[j] + value[j].to(fx.Float32)
                                    for j in range(REDUCE_WIDTH)
                                ]
                                for acc, value in zip(sums, values)
                            ]
                        for column, acc in zip(columns, sums):
                            _store_reduced_values(
                                final_output,
                                tok * N,
                                column,
                                acc,
                                REDUCE_WIDTH,
                                PACKED_PANELS,
                            )

                if const_expr(MULTIROW_WAVE_REDUCTION):
                    prefix = fx.Int32(0)
                    for owner in range_constexpr(TOKEN_WAVES):
                        completed = lds_completed_tokens + owner * TOKEN_WAVE_PITCH
                        owner_count = _lds_ld(completed, fx.Int32(0), 1, fx.Int32)[0]
                        first = (wave + WAVES - prefix % WAVES) % WAVES
                        for local_rank in range(first, owner_count, WAVES):
                            row_token = _lds_ld(
                                completed, fx.Int32(local_rank) + 1, 1, fx.Int32
                            )[0]
                            reduce_token(row_token, lane)
                        prefix += owner_count
                elif const_expr(WAVE_REDUCTION):
                    count = _lds_ld(lds_completed_tokens, fx.Int32(0), 1, fx.Int32)[0]
                    for r in range(wave, count, WAVES):
                        tok = _lds_ld(
                            lds_completed_tokens, fx.Int32(r) + 1, 1, fx.Int32
                        )[0]
                        reduce_token(tok, lane)
                else:
                    for r in range(0, TILE_M):
                        tok = _lds_ld(lds_completed_tokens, fx.Int32(r), 1, fx.Int32)[0]
                        if const_expr(REDUCE_THREADS < THREADS):
                            if (tok >= 0) & (tid < REDUCE_THREADS):
                                reduce_token(tok, tid)
                        else:
                            if tok >= 0:
                                reduce_token(tok, tid)

    @flyc.jit
    def launch(
        aq: fx.Tensor,
        ascale: fx.Tensor,
        wq: fx.Tensor,
        wscale: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_post: fx.Tensor,
        out: fx.Tensor,
        out_s: fx.Tensor,
        topk_w: fx.Tensor,
        fin: fx.Tensor,
        wref: fx.Tensor,
        row_exponents: fx.Tensor,
        whole_k_guard: fx.Tensor,
        whole_k_tile_flags: fx.Tensor,
        routed_rows: fx.Int32,
        blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_gemm(
            aq, ascale, wq, wscale, sorted_ids, expert_ids, num_post, out, out_s,
            topk_w, fin, wref, row_exponents, whole_k_guard, whole_k_tile_flags,
            routed_rows, blocks,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch
