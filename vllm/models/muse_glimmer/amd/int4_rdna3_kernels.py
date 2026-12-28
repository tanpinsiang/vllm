# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL kernels behind int4_rdna3.py. Import only when flydsl is present."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from vllm import envs

GROUP = 256
# (N, K, M) -> the fastest bit-exact reservation in the Strix cold-ring sweep.
_STRIX_LDS_CAPS_KB = {
    (39936, 6656, 1): 32,
    (39936, 6656, 16): 48,
    (39936, 6656, 32): 16,
    (8704, 6656, 16): 48,
    (6656, 19968, 16): 16,
}
_compiled: dict[tuple, Callable[..., None]] = {}


def _ty(name):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n, name):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _constant_space(ptr):
    # Kernel inputs never change while the kernel runs, so uniform loads can
    # use the scalar cache (SMEM).
    return llvm.addrspacecast(llvm.PointerType.get(address_space=4), ptr)


def _gep(ptr, offset):
    """Advance by bytes: a Python int or an unsigned 32-bit value."""
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(offset, int):
        return llvm.getelementptr(ptr.type, ptr, [], [offset], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(offset))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _load(ptr, kind, align):
    return llvm.load(kind, ptr, alignment=align)


def _at(vector, index):
    return llvm.extractelement(vector, _raw(fx.Int32(index)))


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min(a, b):
    return fx.Uint32(fx.arith.minui(_raw(a), _raw(b)))


def _uniform(value):
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _f32(half):
    return fx.Float32(llvm.fpext(_ty("f32"), half))


def _dot4(weight, act, acc):
    """Acc + sum of four u8 weight codes times four i8 activations."""
    return fx.rocdl.sudot4_(
        _ty("i32"), weight, act, acc, sign_a=False, sign_b=True, clamp=False
    )


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


@flyc.kernel
def _act_quant(
    x, qx, xs, sx, gate, sigmoid, k: fx.Constexpr, gate_stride: fx.Constexpr
):
    """One 256-lane workgroup per row: absmax, INT8 codes, group sums."""
    groups = k // GROUP
    rounds = fx.ceildiv(groups, 8).value
    row = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    lane = thread % 32
    wave = thread // 32
    x_row = _gep(_base(x), row * (2 * k) + lane * 16 + wave * (2 * GROUP))
    q_row = _gep(_base(qx), row * k + lane * 8 + wave * GROUP)
    s_row = _gep(_base(sx), (row * groups + wave) * 4)

    peak = fx.make_rmem_tensor(1, fx.Float32)
    peak[0] = fx.Float32(0)

    def values(step):
        chunk = _load(_gep(x_row, step * 2048 * 2), _vec(8, "bf16"), 2)
        if fx.const_expr(gate_stride != 0):
            offset = row * gate_stride + lane * 8 + wave * GROUP + step * 2048
            gates = _load(_gep(_base(gate), offset * 2), _vec(8, "bf16"), 2)
            def gated(i):
                bits = llvm.bitcast(ir.IntegerType.get_signless(16), _at(gates, i))
                index = fx.Uint32(llvm.zext(_ty("i32"), bits))
                weight = _f32(_load(_gep(_base(sigmoid), index * 2), _ty("bf16"), 2))
                product = _f32(_at(chunk, i)) * weight
                # Triton's unfused BF16 multiply on gfx1100 truncates the product.
                bits = fx.Uint32(llvm.bitcast(_ty("i32"), _raw(product)))
                rounded = _raw(bits & fx.Uint32(0xFFFF0000))
                return fx.Float32(llvm.bitcast(_ty("f32"), rounded))

            return [gated(i) for i in range(8)]
        else:
            return [_f32(_at(chunk, i)) for i in range(8)]

    def absmax(step):
        top = peak[0]
        for value in values(step):
            top = fx.Float32(llvm.intr_maxnum(_raw(top), llvm.intr_fabs(_raw(value))))
        peak[0] = top

    for step in fx.range_constexpr(rounds):
        if fx.const_expr(step * 8 + 8 <= groups):
            absmax(step)
        else:
            if step * 8 + wave < groups:
                absmax(step)

    top = peak[0]
    for shift in fx.range_constexpr(5):
        other = fx.gpu.shuffle_xor(top, 1 << shift, 32)
        top = fx.Float32(llvm.intr_maxnum(_raw(top), _raw(other)))
    shared = fx.SharedAllocator()
    slots = (
        shared.allocate(fx.Array[fx.Float32, 8, 16]).peek().view(fx.make_layout(8, 1))
    )
    if lane == 0:
        slots[fx.Int32(wave)] = top
    _lds_barrier()
    top = slots[0]
    for i in fx.range_constexpr(1, 8):
        top = fx.Float32(llvm.intr_maxnum(_raw(top), _raw(slots[i])))
    scale = fx.Float32(
        llvm.intr_maxnum(_raw(top / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24)))
    )
    scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
    if thread == 0:
        llvm.store(_raw(scale), _gep(_base(xs), row * 4), alignment=4)

    def quantize(step):
        words = []
        total = fx.Int32(0)
        for i, value in enumerate(values(step)):
            code = llvm.intr_rint(_raw(value / scale))
            code = llvm.intr_minnum(code, _raw(fx.Float32(127.0)))
            code = llvm.intr_maxnum(code, _raw(fx.Float32(-127.0)))
            code = fx.Int32(llvm.fptosi(_ty("i32"), code))
            total = total + code
            byte = (fx.Uint32(_raw(code)) & 255) << (8 * (i % 4))
            if i % 4:
                words[-1] = words[-1] | byte
            else:
                words.append(byte)
        pair = llvm.mlir_undef(_vec(2, "i32"))
        for i, word in enumerate(words):
            pair = llvm.insertelement(pair, _raw(word), _raw(fx.Int32(i)))
        llvm.store(pair, _gep(q_row, step * 2048), alignment=4)
        for shift in range(5):
            total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
        return total

    for step in fx.range_constexpr(rounds):
        if step * 8 + wave < groups:
            total = quantize(step)
            if lane == 0:
                llvm.store(_raw(total), _gep(s_row, step * 32), alignment=4)


@flyc.kernel
def _group_sums(x, sx, k: fx.Constexpr):
    """FP32 sums of BF16 activations over each 256-column group."""
    groups = k // GROUP
    row = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    lane = thread % 32
    wave = thread // 32
    x_row = _gep(_base(x), row * (2 * k) + thread * 16)
    s_row = _gep(_base(sx), (row * groups + wave) * 4)
    for step in fx.range_constexpr(fx.ceildiv(groups, 8).value):
        if step * 8 + wave < groups:
            chunk = _load(_gep(x_row, step * 4096), _vec(8, "bf16"), 2)
            total = fx.Float32(0)
            for i in fx.range_constexpr(8):
                total = total + _f32(_at(chunk, i))
            for shift in fx.range_constexpr(5):
                total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
            if lane == 0:
                llvm.store(_raw(total), _gep(s_row, step * 32), alignment=4)


@flyc.jit
def _launch_group_sums(x, sx, m: fx.Int32, k: fx.Constexpr, stream: fx.Stream):
    _group_sums(x, sx, k).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)


@flyc.jit
def _launch_act_quant(
    x, qx, xs, sx, gate, sigmoid, m: fx.Int32, k: fx.Constexpr,
    gate_stride: fx.Constexpr, stream: fx.Stream,
):
    _act_quant(x, qx, xs, sx, gate, sigmoid, k, gate_stride).launch(
        grid=(m, 1, 1), block=(256, 1, 1), stream=stream
    )


def _share(groups, part, parts):
    """(first group, count) of one of `parts` waves."""
    if parts == 1:
        return fx.Uint32(0), fx.Uint32(groups)
    short, extra = divmod(groups, parts)
    first = part * short + _min(part, fx.Uint32(extra))
    more = llvm.zext(_ty("i32"), _raw(part < extra))
    return first, fx.Uint32(short) + fx.Uint32(more)


def _group_dots(code_ptr, act_ptrs):
    """Exact INT32 dot products of one 256-column group for every row."""
    words = [
        _load(_gep(code_ptr, chunk * 512), _vec(4, "i32"), 16) for chunk in range(8)
    ]
    dots = [_raw(fx.Int32(0)) for _ in act_ptrs]
    mask = fx.Uint32(0x0F0F0F0F)
    for half in range(16):
        rows = [
            _load(_gep(act_ptr, half * 16), _vec(4, "i32"), 4) for act_ptr in act_ptrs
        ]
        for word in range(2):
            packed = fx.Uint32(_at(words[half // 2], half % 2 * 2 + word))
            low, high = _raw(packed & mask), _raw((packed >> 4) & mask)
            for row, act in enumerate(rows):
                dots[row] = _dot4(low, _at(act, 2 * word), dots[row])
                dots[row] = _dot4(high, _at(act, 2 * word + 1), dots[row])
    return dots


def _shared_parts(elements, cap_kb):
    shared = fx.SharedAllocator()
    size = max(elements, cap_kb * 256)
    return shared.allocate(fx.Array[fx.Float32, size, 16]).peek()


def _pin_lds(allocation, size):
    # A volatile store pins the last dword, retaining the entire reservation.
    llvm.store(
        _raw(fx.Float32(0.0)),
        _gep(fx.to_llvm_ptr(allocation.ptr), (size - 1) * 4),
        alignment=4,
        volatile_=True,
    )


@flyc.kernel
def _w4a8_dot(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    y,
    m,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    ROWS: fx.Constexpr,
    SPLIT: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    """Stream one 32-output tile per workgroup for up to ROWS activation rows.

    SPLIT waves share the tile and each takes a contiguous run of groups. The
    activations are the same for all lanes, so they are scalar loads.
    """
    groups = k // GROUP
    m = fx.Uint32(_raw(m))
    tile = fx.Uint32(fx.block_idx.x)
    lane = fx.Uint32(fx.thread_idx.x) % 32
    wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
    codes = _gep(_gep(_base(qw), tile * (16 * k)), lane * 16)
    scale = _gep(_gep(_base(ws), tile * (groups * 64)), lane * 2)
    shift = _gep(_gep(_base(off), tile * (groups * 64)), lane * 2)
    # Rows past m repeat the last row and are not stored.
    rows = [_min(fx.Uint32(row), m - 1) for row in range(ROWS)]
    acts = [_gep(_constant_space(_base(qx)), row * k) for row in rows]
    sums = [_gep(_constant_space(_base(sx)), row * (groups * 4)) for row in rows]
    total = fx.make_rmem_tensor(ROWS, fx.Float32)
    total.fill(0)

    first, count = _share(groups, wave, SPLIT)
    for step in range(fx.Int32(_raw(count))):
        group = fx.Uint32(_raw(step)) + first
        dots = _group_dots(
            _gep(codes, group * 4096), [_gep(p, group * GROUP) for p in acts]
        )
        w = _f32(_load(_gep(scale, group * 64), _ty("f16"), 2))
        z = _f32(_load(_gep(shift, group * 64), _ty("f16"), 2))
        for row in fx.range_constexpr(ROWS):
            sum_x = _load(_gep(sums[row], group * 4), _ty("i32"), 4)
            value = _fma(
                z,
                fx.Float32(llvm.sitofp(_ty("f32"), sum_x)),
                fx.Float32(llvm.sitofp(_ty("f32"), dots[row])),
            )
            total[row] = _fma(w, value, total[row])

    xs_ptr = _constant_space(_base(xs))
    y_ptr = _gep(_base(y), (tile * 32 + lane) * 2)

    def publish(row, value):
        value = value * fx.Float32(_load(_gep(xs_ptr, rows[row] * 4), _ty("f32"), 4))
        if row < m:
            llvm.store(
                llvm.fptrunc(_ty("bf16"), _raw(value)),
                _gep(y_ptr, rows[row] * (n * 2)),
                alignment=2,
            )

    if fx.const_expr(SPLIT == 1):
        if fx.const_expr(LDS_CAP_KB > 0):
            padding = _shared_parts(0, LDS_CAP_KB)
            if fx.thread_idx.x == 0:
                _pin_lds(padding, LDS_CAP_KB * 256)
        for row in fx.range_constexpr(ROWS):
            publish(row, total[row])
    else:
        scratch_elements = SPLIT * ROWS * 32
        parts = _shared_parts(scratch_elements, LDS_CAP_KB)
        if fx.const_expr(scratch_elements < LDS_CAP_KB * 256):  # noqa: SIM102
            if fx.thread_idx.x == 0:
                _pin_lds(parts, LDS_CAP_KB * 256)
        parts = parts.view(fx.make_layout((SPLIT, ROWS, 32), (ROWS * 32, 32, 1)))
        for row in fx.range_constexpr(ROWS):
            parts[fx.Int32(_raw(wave)), row, fx.Int32(_raw(lane))] = total[row]
        _lds_barrier()
        if wave == 0:
            for row in fx.range_constexpr(ROWS):
                value = total[row]
                for part in fx.range_constexpr(1, SPLIT):
                    value = value + parts[part, row, fx.Int32(_raw(lane))]
                publish(row, value)


@flyc.jit
def _launch_w4a8_dot(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    y,
    m: fx.Int32,
    extra_smem: fx.Int32,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    ROWS: fx.Constexpr,
    SPLIT: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    _w4a8_dot(
        qx, xs, sx, qw, ws, off, y, m, n, k,
        ROWS=ROWS, SPLIT=SPLIT, LDS_CAP_KB=LDS_CAP_KB,
    ).launch(
        grid=(n // 32, 1, 1), block=(32 * SPLIT, 1, 1), smem=extra_smem, stream=stream
    )


def _wmma(a, b, acc):
    """GFX11 iu8 WMMA, 16x16x16: signed A rows, unsigned B columns.

    Lanes 16-31 repeat the A and B values of lanes 0-15. Lane l keeps column
    l % 16 and, in slot v, row 2 * v + l // 16.
    """
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), a, b, acc, sign_a=True, sign_b=False, clamp=False
    )


def _zeros(n, name):
    return llvm.bitcast(_vec(n, name), llvm.mlir_zero(_vec(n, name)))


def _unpack_codes(chunk, half):
    """16 uint4 codes in two words -> 16 bytes, K ascending."""
    mask = fx.Uint32(0x0F0F0F0F)
    out = llvm.mlir_undef(_vec(4, "i32"))
    for i in range(2):
        word = fx.Uint32(_at(chunk, 2 * half + i))
        out = llvm.insertelement(out, _raw(word & mask), _raw(fx.Int32(2 * i)))
        high = _raw((word >> 4) & mask)
        out = llvm.insertelement(out, high, _raw(fx.Int32(2 * i + 1)))
    return out


def _perm(high, low, select):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _unpack_bf16(chunk, half):
    """16 centred codes in two words -> code - 7.5 in BF16, which is exact.

    Bit 3 of a stored nibble is the sign and bits 0-2 index 0.5, 1.5, ... 7.5.
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(2):
        word = fx.Uint32(_at(chunk, 2 * half + i))
        for j, nibbles in enumerate((word, word >> 4)):
            index = nibbles & fx.Uint32(0x07070707)
            low = _perm(0xF0D0B090, 0x6020C000, index)
            high = _perm(0x40404040, 0x40403F3F, index)
            high = high ^ ((nibbles << 4) & fx.Uint32(0x80808080))
            for pair, select in enumerate((0x05010400, 0x07030602)):
                slot = _raw(fx.Int32(4 * i + 2 * j + pair))
                out = llvm.insertelement(out, _raw(_perm(high, low, select)), slot)
    return llvm.bitcast(ir.VectorType.get([16], _short()), out)


def _short():
    return ir.IntegerType.get_signless(16)


def _group_wmma(code_ptrs, act_ptrs, stage_k, a16):
    """Products of one group, one 16x16 tile per (row, column) pair.

    INT8 activations give exact INT32 sums. BF16 activations accumulate in FP32.
    """
    kind = "f32" if a16 else "i32"
    acc = [[_zeros(8, kind) for _ in code_ptrs] for _ in act_ptrs]
    steps = stage_k // 16

    def load_act(ptr, step):
        if not a16:
            return _load(_gep(ptr, step * 16), _vec(4, "i32"), 4)
        return _load(_gep(ptr, step * 32), ir.VectorType.get([16], _short()), 2)

    def load_stage(stage):
        first = stage * steps
        a = [[load_act(p, first + i) for i in range(steps)] for p in act_ptrs]
        b = [
            [
                _load(_gep(p, (first // 2 + i) * 512), _vec(4, "i32"), 16)
                for i in range(stage_k // 32)
            ]
            for p in code_ptrs
        ]
        return a, b

    ready = load_stage(0)
    for stage in range(GROUP // stage_k):
        a, b = ready
        if (stage + 1) * stage_k < GROUP:
            ready = load_stage(stage + 1)
        for step in range(steps):
            for col in range(len(code_ptrs)):
                unpack = _unpack_bf16 if a16 else _unpack_codes
                weight = unpack(b[col][step // 2], step % 2)
                for row in range(len(act_ptrs)):
                    old = acc[row][col]
                    if a16:
                        new = fx.rocdl.wmma_f32_16x16x16_bf16_(
                            _vec(8, "f32"), a[row][step], weight, old
                        )
                    else:
                        new = _wmma(a[row][step], weight, old)
                    acc[row][col] = new
    return acc


def _number(ptr, offset, is_float):
    """A group sum of the activations as FP32."""
    value = _load(_gep(ptr, offset), _ty("f32" if is_float else "i32"), 4)
    return value if is_float else llvm.sitofp(_ty("f32"), value)


@flyc.kernel
def _w4_wmma(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    y,
    m,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    TILES_M: fx.Constexpr,
    SPLIT: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    A16: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    """Each wave computes 16 * TILES_M rows by 32 columns with INT8 WMMA.

    A workgroup covers WAVES_N column tiles that share the same activation
    rows, so those loads hit in the L0 cache. SPLIT waves share a tile and
    each takes a contiguous run of groups.
    """
    groups = k // GROUP
    m = fx.Uint32(_raw(m))
    blocks_m = (m + (16 * TILES_M - 1)) // (16 * TILES_M)
    block = fx.Uint32(fx.block_idx.x)
    lane = fx.Uint32(fx.thread_idx.x) % 32
    wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
    split, wave_n = wave % SPLIT, wave // SPLIT
    tile = (block // blocks_m) * WAVES_N + wave_n
    tile_ok = tile < n // 32
    tile = _min(tile, fx.Uint32(n // 32 - 1))
    first_row = (block % blocks_m) * (16 * TILES_M)
    line, half = lane % 16, lane // 16
    WIDTH = 2 if A16 else 1
    codes, scales, shifts, acts, sums = [], [], [], [], []
    scale_first = tile * (groups * 64)
    for col in fx.range_constexpr(2):
        codes.append(
            _gep(
                _gep(_base(qw), tile * (16 * k)),
                line * 16 + col * 256,
            )
        )
        scales.append(_gep(_gep(_base(ws), scale_first), line * 2 + col * 32))
        shifts.append(_gep(_gep(_base(off), scale_first), line * 2 + col * 32))
    sums_base = _constant_space(_base(sx))
    last_row = m - 1
    for row in fx.range_constexpr(TILES_M):
        # Rows past M repeat the last row and are not stored.
        source = _min(first_row + row * 16 + line, last_row)
        acts.append(_gep(_base(qx), source * (k * WIDTH)))
    for row in fx.range_constexpr(TILES_M * 16):
        sums.append(_gep(sums_base, _min(first_row + row, last_row) * (groups * 4)))
    total = fx.make_rmem_tensor(TILES_M * 16, fx.Float32)
    total.fill(0)
    odd = _raw(half == 1)

    first, count = _share(groups, split, SPLIT)
    for step in range(fx.Int32(_raw(count))):
        group = fx.Uint32(_raw(step)) + first
        dots = _group_wmma(
            [_gep(p, group * 4096) for p in codes],
            [_gep(p, group * (GROUP * WIDTH)) for p in acts],
            STAGE_K,
            A16,
        )
        w = [_f32(_load(_gep(p, group * 64), _ty("f16"), 2)) for p in scales]
        z = [_f32(_load(_gep(p, group * 64), _ty("f16"), 2)) for p in shifts]
        if fx.const_expr(A16):
            z = [value + fx.Float32(7.5) for value in z]
        for row in fx.range_constexpr(TILES_M):
            for v in fx.range_constexpr(8):
                pair = [
                    _number(sums[row * 16 + 2 * v + i], group * 4, A16)
                    for i in range(2)
                ]
                sum_x = fx.Float32(llvm.select(odd, pair[1], pair[0]))
                for col in fx.range_constexpr(2):
                    dot = _at(dots[row][col], v)
                    if fx.const_expr(not A16):
                        dot = llvm.sitofp(_ty("f32"), dot)
                    value = _fma(z[col], sum_x, fx.Float32(dot))
                    slot = (row * 2 + col) * 8 + v
                    total[slot] = _fma(w[col], value, total[slot])

    xs_ptr = _constant_space(_base(xs))
    y_ptr = _gep(_base(y), (tile * 32 + line) * 2)

    def publish(slot, value):
        row = first_row + slot // 16 * 16 + slot % 8 * 2
        pair = [
            _load(_gep(xs_ptr, _min(row + i, last_row) * 4), _ty("f32"), 4)
            for i in range(2)
        ]
        if fx.const_expr(not A16):
            value = value * fx.Float32(llvm.select(odd, pair[1], pair[0]))
        row = row + half
        if (row < m) & tile_ok:
            llvm.store(
                llvm.fptrunc(_ty("bf16"), _raw(value)),
                _gep(_gep(y_ptr, slot % 16 // 8 * 32), row * (n * 2)),
                alignment=2,
            )

    if fx.const_expr(SPLIT == 1):
        if fx.const_expr(LDS_CAP_KB > 0):
            padding = _shared_parts(0, LDS_CAP_KB)
            if fx.thread_idx.x == 0:
                _pin_lds(padding, LDS_CAP_KB * 256)
        for slot in fx.range_constexpr(TILES_M * 16):
            publish(slot, total[slot])
    else:
        slots = TILES_M * 16
        shape = (WAVES_N, SPLIT, slots, 32)
        scratch_elements = WAVES_N * SPLIT * slots * 32
        parts = _shared_parts(scratch_elements, LDS_CAP_KB)
        if fx.const_expr(scratch_elements < LDS_CAP_KB * 256):  # noqa: SIM102
            if fx.thread_idx.x == 0:
                _pin_lds(parts, LDS_CAP_KB * 256)
        parts = parts.view(
            fx.make_layout(shape, (SPLIT * slots * 32, slots * 32, 32, 1))
        )
        wn, sp, ln = fx.Int32(_raw(wave_n)), fx.Int32(_raw(split)), fx.Int32(_raw(lane))
        for slot in fx.range_constexpr(slots):
            parts[wn, sp, slot, ln] = total[slot]
        _lds_barrier()
        if split == 0:
            for slot in fx.range_constexpr(slots):
                value = total[slot]
                for part in fx.range_constexpr(1, SPLIT):
                    value = value + parts[wn, part, slot, ln]
                publish(slot, value)


@flyc.jit
def _launch_wmma(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    y,
    m: fx.Int32,
    extra_smem: fx.Int32,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    TILES_M: fx.Constexpr,
    SPLIT: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    A16: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    blocks = (m + (16 * TILES_M - 1)) // (16 * TILES_M)
    blocks = blocks * fx.ceildiv(n, 32 * WAVES_N).value
    _w4_wmma(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        y,
        m,
        n,
        k,
        TILES_M=TILES_M,
        SPLIT=SPLIT,
        WAVES_N=WAVES_N,
        STAGE_K=STAGE_K,
        A16=A16,
        LDS_CAP_KB=LDS_CAP_KB,
    ).launch(
        grid=(blocks, 1, 1),
        block=(32 * SPLIT * WAVES_N, 1, 1),
        smem=extra_smem,
        stream=stream,
    )


def _group_dots_pair(gate_ptr, up_ptr, act_base, rows, k, group):
    """Exact INT32 dot products of one 256-column group for gate and up.

    Uses a single scalar base pointer + compact per-chunk loop so SGPR usage
    stays well below gfx1100's 106-SGPR ceiling (0/0 spills).
    """
    n_rows = len(rows)
    g_dots = fx.make_rmem_tensor(n_rows, fx.Int32)
    u_dots = fx.make_rmem_tensor(n_rows, fx.Int32)
    g_dots.fill(0)
    u_dots.fill(0)
    mask = fx.Uint32(0x0F0F0F0F)
    g_base = _gep(gate_ptr, group * 4096)
    u_base = _gep(up_ptr, group * 4096)
    grp_off = group * GROUP
    for chunk_i in range(fx.Int32(8)):
        chunk = fx.Uint32(_raw(chunk_i))
        gw = _load(_gep(g_base, chunk * 512), _vec(4, "i32"), 16)
        uw = _load(_gep(u_base, chunk * 512), _vec(4, "i32"), 16)
        for sub in fx.range_constexpr(2):
            half_off = grp_off + (chunk * 2 + sub) * 16
            g_words = []
            u_words = []
            for word in fx.range_constexpr(2):
                g_packed = fx.Uint32(_at(gw, sub * 2 + word))
                u_packed = fx.Uint32(_at(uw, sub * 2 + word))
                g_words.append((_raw(g_packed & mask), _raw((g_packed >> 4) & mask)))
                u_words.append((_raw(u_packed & mask), _raw((u_packed >> 4) & mask)))
            for row_i in fx.range_constexpr(n_rows):
                act = _load(
                    _gep(act_base, rows[row_i] * k + half_off), _vec(4, "i32"), 4
                )
                for word in fx.range_constexpr(2):
                    g_lo, g_hi = g_words[word]
                    u_lo, u_hi = u_words[word]
                    a0, a1 = _at(act, 2 * word), _at(act, 2 * word + 1)
                    gd = _dot4(g_lo, a0, _raw(g_dots[row_i]))
                    g_dots[row_i] = fx.Int32(_dot4(g_hi, a1, gd))
                    ud = _dot4(u_lo, a0, _raw(u_dots[row_i]))
                    u_dots[row_i] = fx.Int32(_dot4(u_hi, a1, ud))
                fx.rocdl.sched_barrier(0)
    return [g_dots[i] for i in range(n_rows)], [u_dots[i] for i in range(n_rows)]


@flyc.kernel
def _w4a8_dot_swiglu(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    h_out,
    peaks,
    m,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    ROWS: fx.Constexpr,
    SPLIT: fx.Constexpr,
    SINGLE_ROUND: fx.Constexpr,
):
    """Fused W4A8 dot4 gate+up matmul + exact BF16 SwiGLU + 32-col row peak."""
    groups = k // GROUP
    half_n = n // 2
    half_tiles = half_n // 32
    m = fx.Uint32(_raw(m))
    tile = fx.Uint32(fx.block_idx.x)
    lane = fx.Uint32(fx.thread_idx.x) % 32
    wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
    up_tile = tile + half_tiles
    g_codes = _gep(_gep(_base(qw), tile * (16 * k)), lane * 16)
    u_codes = _gep(_gep(_base(qw), up_tile * (16 * k)), lane * 16)
    g_scale = _gep(_gep(_base(ws), tile * (groups * 64)), lane * 2)
    u_scale = _gep(_gep(_base(ws), up_tile * (groups * 64)), lane * 2)
    g_shift = _gep(_gep(_base(off), tile * (groups * 64)), lane * 2)
    u_shift = _gep(_gep(_base(off), up_tile * (groups * 64)), lane * 2)
    rows = [_min(fx.Uint32(row), m - 1) for row in range(ROWS)]
    act_base = _constant_space(_base(qx)) if fx.const_expr(SPLIT == 1) else _base(qx)
    sums_base = _constant_space(_base(sx))
    g_total = fx.make_rmem_tensor(ROWS, fx.Float32)
    u_total = fx.make_rmem_tensor(ROWS, fx.Float32)
    g_total.fill(0)
    u_total.fill(0)

    first, count = _share(groups, wave, SPLIT)
    for step in range(fx.Int32(_raw(count))):
        group = fx.Uint32(_raw(step)) + first
        g_dots, u_dots = _group_dots_pair(g_codes, u_codes, act_base, rows, k, group)
        gw = _f32(_load(_gep(g_scale, group * 64), _ty("f16"), 2))
        gz = _f32(_load(_gep(g_shift, group * 64), _ty("f16"), 2))
        uw = _f32(_load(_gep(u_scale, group * 64), _ty("f16"), 2))
        uz = _f32(_load(_gep(u_shift, group * 64), _ty("f16"), 2))
        for row in fx.range_constexpr(ROWS):
            sum_x = fx.Float32(
                llvm.sitofp(
                    _ty("f32"),
                    _load(
                        _gep(sums_base, (rows[row] * groups + group) * 4),
                        _ty("i32"),
                        4,
                    ),
                )
            )
            gv = _fma(gz, sum_x, fx.Float32(llvm.sitofp(_ty("f32"), _raw(g_dots[row]))))
            uv = _fma(uz, sum_x, fx.Float32(llvm.sitofp(_ty("f32"), _raw(u_dots[row]))))
            g_total[row] = _fma(gw, gv, g_total[row])
            u_total[row] = _fma(uw, uv, u_total[row])

    xs_ptr = _constant_space(_base(xs))
    h_ptr = _gep(_base(h_out), (tile * 32 + lane) * 2)

    def publish(row, g_acc, u_acc):
        xs_r = fx.Float32(_load(_gep(xs_ptr, rows[row] * 4), _ty("f32"), 4))
        g_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(g_acc * xs_r)))
        u_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(u_acc * xs_r)))
        exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf16)))
        act = g_bf16 / (fx.Float32(1.0) + exp_v)
        if fx.const_expr(not SINGLE_ROUND):
            act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
        h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf16))
        h_val = _f32(h_raw)
        if row < m:
            llvm.store(h_raw, _gep(h_ptr, rows[row] * (half_n * 2)), alignment=2)
        peak = fx.Float32(llvm.intr_fabs(_raw(h_val)))
        for shift in fx.range_constexpr(5):
            peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(peer)))
        if (lane == 0) & (row < m):
            llvm.store(
                _raw(peak),
                _gep(_base(peaks), (rows[row] * half_tiles + tile) * 4),
                alignment=4,
            )

    if fx.const_expr(SPLIT == 1):
        for row in fx.range_constexpr(ROWS):
            publish(row, g_total[row], u_total[row])
    else:
        shared = fx.SharedAllocator()
        parts = shared.allocate(
            fx.Array[fx.Float32, 2 * SPLIT * ROWS * 32, 16]
        ).peek()
        parts = parts.view(
            fx.make_layout(
                (2, SPLIT, ROWS, 32), (SPLIT * ROWS * 32, ROWS * 32, 32, 1)
            )
        )
        wv, ln = fx.Int32(_raw(wave)), fx.Int32(_raw(lane))
        for row in fx.range_constexpr(ROWS):
            parts[0, wv, row, ln] = g_total[row]
            parts[1, wv, row, ln] = u_total[row]
        _lds_barrier()
        if wave == 0:
            for row in fx.range_constexpr(ROWS):
                gv, uv = g_total[row], u_total[row]
                for part in fx.range_constexpr(1, SPLIT):
                    gv = gv + parts[0, part, row, ln]
                    uv = uv + parts[1, part, row, ln]
                publish(row, gv, uv)


@flyc.jit
def _launch_w4a8_dot_swiglu(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    h_out,
    peaks,
    m: fx.Int32,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    ROWS: fx.Constexpr,
    SPLIT: fx.Constexpr,
    SINGLE_ROUND: fx.Constexpr,
):
    _w4a8_dot_swiglu(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        h_out,
        peaks,
        m,
        n,
        k,
        ROWS=ROWS,
        SPLIT=SPLIT,
        SINGLE_ROUND=SINGLE_ROUND,
    ).launch(grid=(n // 64, 1, 1), block=(32 * SPLIT, 1, 1), stream=stream)


@flyc.kernel
def _w4a8_wmma_swiglu(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    h_out,
    peaks,
    m,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    TILES_M: fx.Constexpr,
    SPLIT: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    SINGLE_ROUND: fx.Constexpr,
):
    """Fused W4A8 WMMA gate+up matmul + exact BF16 SwiGLU + tile row-peak.

    Pairs gate 16-col sub-tile (gate_tile32, sub) with up sub-tile
    (half_tiles32 + gate_tile32, sub) inside the same wave so each lane holds
    both gate and up for the exact same output with zero extra K-loop VGPRs
    and zero weight repacking.
    """
    groups = k // GROUP
    half_n = n // 2
    half_tiles16 = half_n // 16
    half_tiles32 = half_n // 32
    blocks_n = fx.ceildiv(half_tiles16, WAVES_N).value
    m = fx.Uint32(_raw(m))
    blocks_m = (m + (16 * TILES_M - 1)) // (16 * TILES_M)
    block = fx.Uint32(fx.block_idx.x)
    block_n = block // blocks_m
    first_row = (block % blocks_m) * (16 * TILES_M)
    lane = fx.Uint32(fx.thread_idx.x) % 32
    wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
    split, wave_n = wave % SPLIT, wave // SPLIT
    out_tile16 = block_n * WAVES_N + wave_n
    tile_ok = out_tile16 < half_tiles16
    out_tile16_safe = _min(out_tile16, fx.Uint32(half_tiles16 - 1))
    gate_tile32 = out_tile16_safe // 2
    sub = out_tile16_safe % 2
    up_tile32 = gate_tile32 + half_tiles32
    line, half = lane % 16, lane // 16

    codes = [
        _gep(_gep(_base(qw), gate_tile32 * (16 * k)), line * 16 + sub * 256),
        _gep(_gep(_base(qw), up_tile32 * (16 * k)), line * 16 + sub * 256),
    ]
    scales = [
        _gep(_gep(_base(ws), gate_tile32 * (groups * 64)), line * 2 + sub * 32),
        _gep(_gep(_base(ws), up_tile32 * (groups * 64)), line * 2 + sub * 32),
    ]
    shifts = [
        _gep(_gep(_base(off), gate_tile32 * (groups * 64)), line * 2 + sub * 32),
        _gep(_gep(_base(off), up_tile32 * (groups * 64)), line * 2 + sub * 32),
    ]

    sums_base = _constant_space(_base(sx))
    last_row = m - 1
    acts = []
    for row in fx.range_constexpr(TILES_M):
        source = _min(first_row + row * 16 + line, last_row)
        acts.append(_gep(_base(qx), source * k))

    total = fx.make_rmem_tensor(TILES_M * 16, fx.Float32)
    total.fill(0)
    odd = _raw(half == 1)

    first, count = _share(groups, split, SPLIT)
    for step in range(fx.Int32(_raw(count))):
        group = fx.Uint32(_raw(step)) + first
        dots = _group_wmma(
            [_gep(p, group * 4096) for p in codes],
            [_gep(p, group * GROUP) for p in acts],
            STAGE_K,
            False,
        )
        w = [_f32(_load(_gep(p, group * 64), _ty("f16"), 2)) for p in scales]
        z = [_f32(_load(_gep(p, group * 64), _ty("f16"), 2)) for p in shifts]
        for row in fx.range_constexpr(TILES_M):
            for v in fx.range_constexpr(8):
                r_even = first_row + row * 16 + 2 * v
                pair = [
                    _number(
                        sums_base,
                        (_min(r_even + i, last_row) * groups + group) * 4,
                        False,
                    )
                    for i in range(2)
                ]
                sum_x = fx.Float32(llvm.select(odd, pair[1], pair[0]))
                for col in fx.range_constexpr(2):
                    dot = llvm.sitofp(_ty("f32"), _at(dots[row][col], v))
                    value = _fma(z[col], sum_x, fx.Float32(dot))
                    slot = (row * 2 + col) * 8 + v
                    total[slot] = _fma(w[col], value, total[slot])

    shared = fx.SharedAllocator()
    if fx.const_expr(SPLIT > 1):
        slots = TILES_M * 16
        shape = (WAVES_N, SPLIT, slots, 32)
        parts = shared.allocate(
            fx.Array[fx.Float32, WAVES_N * SPLIT * slots * 32, 16]
        ).peek()
        parts = parts.view(
            fx.make_layout(shape, (SPLIT * slots * 32, slots * 32, 32, 1))
        )
        wn_i, sp_i, ln_i = (
            fx.Int32(_raw(wave_n)),
            fx.Int32(_raw(split)),
            fx.Int32(_raw(lane)),
        )
        for slot in fx.range_constexpr(slots):
            parts[wn_i, sp_i, slot, ln_i] = total[slot]
        _lds_barrier()
        if split == 0:
            for slot in fx.range_constexpr(slots):
                val = total[slot]
                for part in fx.range_constexpr(1, SPLIT):
                    val = val + parts[wn_i, part, slot, ln_i]
                total[slot] = val

    if fx.const_expr(WAVES_N > 1):
        peak_rows = TILES_M * 16
        peak_arr = shared.allocate(
            fx.Array[fx.Float32, WAVES_N * peak_rows, 16]
        ).peek()
        peak_ptr = peak_arr.ptr
        peak_lds = peak_arr.view(fx.make_layout((WAVES_N, peak_rows), (peak_rows, 1)))
    else:
        peak_ptr = None

    xs_ptr = _constant_space(_base(xs))
    h_ptr = _gep(_base(h_out), (out_tile16_safe * 16 + line) * 2)

    def emit_swiglu(p_ptr):
        for row_tile in fx.range_constexpr(TILES_M):
            for v in fx.range_constexpr(8):
                r_even = first_row + row_tile * 16 + v * 2
                pair = [
                    _load(_gep(xs_ptr, _min(r_even + i, last_row) * 4), _ty("f32"), 4)
                    for i in range(2)
                ]
                xs_r = fx.Float32(llvm.select(odd, pair[1], pair[0]))
                g_acc = total[(row_tile * 2 + 0) * 8 + v]
                u_acc = total[(row_tile * 2 + 1) * 8 + v]
                g_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(g_acc * xs_r)))
                u_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(u_acc * xs_r)))
                exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf16)))
                act = g_bf16 / (fx.Float32(1.0) + exp_v)
                if fx.const_expr(not SINGLE_ROUND):
                    act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
                h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf16))
                h_val = _f32(h_raw)
                row = r_even + half
                if (row < m) & tile_ok:
                    llvm.store(h_raw, _gep(h_ptr, row * (half_n * 2)), alignment=2)
                p = fx.Float32(llvm.intr_fabs(_raw(h_val)))
                p = fx.Float32(
                    llvm.select(_raw(tile_ok), _raw(p), _raw(fx.Float32(0.0)))
                )
                # Reduce across 16 columns (line = 0..15) within each half-wave.
                for shift in fx.range_constexpr(4):
                    peer = fx.gpu.shuffle_xor(p, 1 << shift, 32)
                    p = fx.Float32(llvm.intr_maxnum(_raw(p), _raw(peer)))
                if fx.const_expr(WAVES_N == 1):
                    if (line == 0) & (row < m):
                        llvm.store(
                            _raw(p),
                            _gep(_base(peaks), (row * blocks_n + block_n) * 4),
                            alignment=4,
                        )
                else:
                    if line == 0:
                        local_r = fx.Int32(
                            _raw(fx.Uint32(row_tile * 16 + v * 2) + half)
                        )
                        fx.ptr_store(
                            p,
                            p_ptr + fx.Int32(_raw(wave_n)) * (TILES_M * 16) + local_r,
                        )

    if fx.const_expr(SPLIT == 1):
        emit_swiglu(peak_ptr)
    else:
        if split == 0:
            emit_swiglu(peak_ptr)

    if fx.const_expr(WAVES_N > 1):
        _lds_barrier()
        if wave == 0:
            peak_rows = TILES_M * 16
            for r_pass in fx.range_constexpr(fx.ceildiv(peak_rows, 32).value):
                local_r = fx.Uint32(r_pass * 32) + lane
                if local_r < peak_rows:
                    row = first_row + local_r
                    lr_i = fx.Int32(_raw(local_r))
                    p = peak_lds[0, lr_i]
                    for wn_j in fx.range_constexpr(1, WAVES_N):
                        p = fx.Float32(
                            llvm.intr_maxnum(_raw(p), _raw(peak_lds[wn_j, lr_i]))
                        )
                    if row < m:
                        llvm.store(
                            _raw(p),
                            _gep(_base(peaks), (row * blocks_n + block_n) * 4),
                            alignment=4,
                        )


@flyc.jit
def _launch_wmma_swiglu(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    h_out,
    peaks,
    m: fx.Int32,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    TILES_M: fx.Constexpr,
    SPLIT: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    SINGLE_ROUND: fx.Constexpr,
):
    blocks = (m + (16 * TILES_M - 1)) // (16 * TILES_M)
    blocks = blocks * fx.ceildiv(n // 32, WAVES_N).value
    _w4a8_wmma_swiglu(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        h_out,
        peaks,
        m,
        n,
        k,
        TILES_M=TILES_M,
        SPLIT=SPLIT,
        WAVES_N=WAVES_N,
        STAGE_K=STAGE_K,
        SINGLE_ROUND=SINGLE_ROUND,
    ).launch(grid=(blocks, 1, 1), block=(32 * SPLIT * WAVES_N, 1, 1), stream=stream)


@flyc.kernel
def _reduce_row_peaks(
    tile_peaks,
    row_peaks,
    peak_tiles: fx.Constexpr,
):
    """Single-wave32 per-row tile-peak reducer (`[M, T] -> [M, 1]` FP32).

    Zero LDS, zero barriers, zero atomics. Feeds TP2 global shared peak gather.
    """
    row = fx.Uint32(fx.block_idx.x)
    lane = fx.Uint32(fx.thread_idx.x)
    vec4 = peak_tiles % 4 == 0
    peaks_row = _gep(_base(tile_peaks), row * (peak_tiles * 4))
    p_loads = []
    if fx.const_expr(vec4):
        n_v4 = peak_tiles // 4
        p_iters = fx.ceildiv(n_v4, 32).value
        for it in fx.range_constexpr(p_iters):
            idx = fx.Uint32(it * 32) + lane
            if fx.const_expr((it + 1) * 32 <= n_v4):
                p_loads.append(
                    (True, _load(_gep(peaks_row, idx * 16), _vec(4, "f32"), 4))
                )
            else:
                idx_safe = _min(idx, fx.Uint32(n_v4 - 1))
                p_loads.append(
                    (
                        idx < n_v4,
                        _load(_gep(peaks_row, idx_safe * 16), _vec(4, "f32"), 4),
                    )
                )
    else:
        p_iters = fx.ceildiv(peak_tiles, 32).value
        for it in fx.range_constexpr(p_iters):
            idx = fx.Uint32(it * 32) + lane
            if fx.const_expr((it + 1) * 32 <= peak_tiles):
                p_loads.append((True, _load(_gep(peaks_row, idx * 4), _ty("f32"), 4)))
            else:
                idx_safe = _min(idx, fx.Uint32(peak_tiles - 1))
                p_loads.append(
                    (
                        idx < peak_tiles,
                        _load(_gep(peaks_row, idx_safe * 4), _ty("f32"), 4),
                    )
                )

    peak = fx.Float32(0.0)
    if fx.const_expr(vec4):
        for cond, v4 in p_loads:
            local_p = fx.Float32(0.0)
            for e in fx.range_constexpr(4):
                local_p = fx.Float32(llvm.intr_maxnum(_raw(local_p), _at(v4, e)))
            if not isinstance(cond, bool):
                local_p = fx.Float32(
                    llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                )
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))
    else:
        for cond, val in p_loads:
            local_p = fx.Float32(val)
            if not isinstance(cond, bool):
                local_p = fx.Float32(
                    llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                )
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))

    for shift in fx.range_constexpr(5):
        peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
        peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(peer)))

    if lane == 0:
        llvm.store(_raw(peak), _gep(_base(row_peaks), row * 4), alignment=4)


@flyc.jit
def _launch_reduce_row_peaks(
    tile_peaks,
    row_peaks,
    m: fx.Int32,
    peak_tiles: fx.Constexpr,
    stream: fx.Stream,
):
    _reduce_row_peaks(tile_peaks, row_peaks, peak_tiles).launch(
        grid=(m, 1, 1), block=(32, 1, 1), stream=stream
    )


@flyc.kernel
def _peak_act_quant(
    h,
    peaks,
    qx,
    xs,
    sx,
    k: fx.Constexpr,
    peak_tiles: fx.Constexpr,
    GROUPS_PER_WG: fx.Constexpr,
):
    """Single-wave32 multi-WG INT8 quantizer using precomputed row/tile peaks.

    Supports both TP1 tile peaks (`peak_tiles == T`) and TP2 global gathered
    rank peaks (`peak_tiles == 2`, scalar 0-shuffle fast path). Zero LDS, zero
    barriers, zero atomics. Uses exact IEEE-754 FP32 division (`v / scale`) and
    `rint` matching `fuse_mlp_flydsl`.
    """
    groups = k // GROUP
    wg_g = fx.Uint32(fx.block_idx.x)
    row = fx.Uint32(fx.block_idx.y)
    lane = fx.Uint32(fx.thread_idx.x)

    h_chunks = []
    for j in fx.range_constexpr(GROUPS_PER_WG):
        g = wg_g * GROUPS_PER_WG + j
        if fx.const_expr(groups % GROUPS_PER_WG == 0):
            g_safe = g
        else:
            g_safe = _min(g, fx.Uint32(groups - 1))
        h_chunks.append(
            _load(
                _gep(_base(h), (row * k + g_safe * GROUP + lane * 8) * 2),
                _vec(8, "bf16"),
                2,
            )
        )

    if fx.const_expr(peak_tiles == 2):
        peaks_c = _constant_space(_base(peaks))
        p0 = _load(_gep(peaks_c, row * 8), _ty("f32"), 4)
        p1 = _load(_gep(peaks_c, row * 8 + 4), _ty("f32"), 4)
        peak = fx.Float32(llvm.intr_maxnum(p0, p1))
    else:
        vec4 = peak_tiles % 4 == 0
        peaks_row = _gep(_base(peaks), row * (peak_tiles * 4))
        p_loads = []
        if fx.const_expr(vec4):
            n_v4 = peak_tiles // 4
            p_iters = fx.ceildiv(n_v4, 32).value
            for it in fx.range_constexpr(p_iters):
                idx = fx.Uint32(it * 32) + lane
                if fx.const_expr((it + 1) * 32 <= n_v4):
                    p_loads.append(
                        (True, _load(_gep(peaks_row, idx * 16), _vec(4, "f32"), 4))
                    )
                else:
                    idx_safe = _min(idx, fx.Uint32(n_v4 - 1))
                    p_loads.append(
                        (
                            idx < n_v4,
                            _load(_gep(peaks_row, idx_safe * 16), _vec(4, "f32"), 4),
                        )
                    )
        else:
            p_iters = fx.ceildiv(peak_tiles, 32).value
            for it in fx.range_constexpr(p_iters):
                idx = fx.Uint32(it * 32) + lane
                if fx.const_expr((it + 1) * 32 <= peak_tiles):
                    p_loads.append(
                        (True, _load(_gep(peaks_row, idx * 4), _ty("f32"), 4))
                    )
                else:
                    idx_safe = _min(idx, fx.Uint32(peak_tiles - 1))
                    p_loads.append(
                        (
                            idx < peak_tiles,
                            _load(_gep(peaks_row, idx_safe * 4), _ty("f32"), 4),
                        )
                    )

        peak = fx.Float32(0.0)
        if fx.const_expr(vec4):
            for cond, v4 in p_loads:
                local_p = fx.Float32(0.0)
                for e in fx.range_constexpr(4):
                    local_p = fx.Float32(llvm.intr_maxnum(_raw(local_p), _at(v4, e)))
                if not isinstance(cond, bool):
                    local_p = fx.Float32(
                        llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                    )
                peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))
        else:
            for cond, val in p_loads:
                local_p = fx.Float32(val)
                if not isinstance(cond, bool):
                    local_p = fx.Float32(
                        llvm.select(_raw(cond), _raw(local_p), _raw(fx.Float32(0.0)))
                    )
                peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(local_p)))

        for shift in fx.range_constexpr(5):
            peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(peer)))

    scale = fx.Float32(
        llvm.intr_maxnum(_raw(peak / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24)))
    )
    scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
    if (wg_g == 0) & (lane == 0):
        llvm.store(_raw(scale), _gep(_base(xs), row * 4), alignment=4)

    for j in fx.range_constexpr(GROUPS_PER_WG):
        g = wg_g * GROUPS_PER_WG + j

        def _quant_group(hv, grp):
            total = fx.Int32(0)
            words = []
            for e in fx.range_constexpr(8):
                v = _f32(_at(hv, e))
                code = llvm.intr_rint(_raw(v / scale))
                code = llvm.intr_minnum(code, _raw(fx.Float32(127.0)))
                code = llvm.intr_maxnum(code, _raw(fx.Float32(-127.0)))
                qi = llvm.fptosi(_ty("i32"), code)
                total = total + fx.Int32(qi)
                byte = (fx.Uint32(qi) & 255) << (8 * (e % 4))
                if e % 4:
                    words[-1] = words[-1] | byte
                else:
                    words.append(byte)
            packed = llvm.mlir_undef(_vec(2, "i32"))
            for e, word in enumerate(words):
                packed = llvm.insertelement(packed, _raw(word), _raw(fx.Int32(e)))
            llvm.store(
                packed, _gep(_base(qx), row * k + grp * GROUP + lane * 8), alignment=4
            )
            for shift in fx.range_constexpr(5):
                total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
            if lane == 0:
                llvm.store(
                    _raw(total), _gep(_base(sx), (row * groups + grp) * 4), alignment=4
                )

        if fx.const_expr(groups % GROUPS_PER_WG == 0):
            _quant_group(h_chunks[j], g)
        else:
            if g < groups:
                _quant_group(h_chunks[j], g)


@flyc.jit
def _launch_peak_act_quant(
    h,
    peaks,
    qx,
    xs,
    sx,
    m: fx.Int32,
    k: fx.Constexpr,
    peak_tiles: fx.Constexpr,
    GROUPS_PER_WG: fx.Constexpr,
    stream: fx.Stream,
):
    n_blocks = fx.ceildiv(k // GROUP, GROUPS_PER_WG).value
    _peak_act_quant(h, peaks, qx, xs, sx, k, peak_tiles, GROUPS_PER_WG).launch(
        grid=(n_blocks, m, 1), block=(32, 1, 1), stream=stream
    )


def _run(name, launch, tensors, dynamic, args, options, runtime=1):
    """Launch, compiling once per (device, constants). `dynamic` tensors have M rows."""
    key = (name, tensors[0].device, args[runtime:-1], tuple(options.items()))
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *args, **options)
    if compiled is not None:
        _compiled[key] = compiled


def _stream(tensor):
    return fx.Stream(torch.cuda.current_stream(tensor.device))


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    """Dynamic LDS padding to raise total group_segment_size to lds_cap_kb KiB.

    Used for Strix Halo (gfx1151) CU residency capping (0/16/32/64 KiB) without
    recompiling or altering any arithmetic.
    """
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(lds_cap_kb, 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def act_quant(x, gate=None, sigmoid=None):
    m, k = x.shape
    qx = torch.empty((m, k), dtype=torch.int8, device=x.device)
    xs = torch.empty(m, dtype=torch.float32, device=x.device)
    sx = torch.empty((m, k // GROUP), dtype=torch.int32, device=x.device)
    args = (m, k, 0 if gate is None else gate.stride(0), _stream(x))
    # K is the row stride: PyTorch leaves it arbitrary for a single row.
    x = x.as_strided((m, k), (k, 1))
    tensors = (
        x, qx, xs, sx, x if gate is None else gate, x if sigmoid is None else sigmoid
    )
    _run("act_quant", _launch_act_quant, tensors, range(5), args, {})
    return qx, xs, sx


def group_sums(x):
    m, k = x.shape
    sx = torch.empty((m, k // GROUP), dtype=torch.float32, device=x.device)
    args = (m, k, _stream(x))
    _run("group_sums", _launch_group_sums, (x, sx), range(2), args, {})
    return sx


def _gemm(
    name, launch, qx, xs, sx, qw, ws, off, options, extra_smem=0, static_policy=True
):
    (m, k), n = qx.shape, ws.shape[0]
    if (
        static_policy
        and qx.dtype == torch.int8
        and envs.VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB > 0
    ):
        from .int4_rdna3 import on_gfx1151

        if on_gfx1151():
            options = dict(options, LDS_CAP_KB=_STRIX_LDS_CAPS_KB.get((n, k, m), 0))
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    tensors = (qx, xs, sx, qw, ws, off, y)
    _run(
        name,
        launch,
        tensors,
        (0, 1, 2, 6),
        (m, extra_smem, n, k, _stream(qx)),
        options,
        runtime=2,
    )
    return y


def dot(qx, xs, sx, qw, ws, off, rows, split, lds_cap_kb=None):
    options = {"ROWS": rows, "SPLIT": split}
    static_lds = 0 if split == 1 else split * rows * 32 * 4
    extra = _strix_extra_smem(static_lds, lds_cap_kb or 0)
    return _gemm(
        "dot",
        _launch_w4a8_dot,
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        options,
        extra,
        static_policy=lds_cap_kb is None,
    )


def wmma(x, xs, sx, qw, ws, off, tiles_m, split, waves_n, stage_k=64, lds_cap_kb=None):
    options = {
        "TILES_M": tiles_m,
        "SPLIT": split,
        "WAVES_N": waves_n,
        "STAGE_K": stage_k,
        "A16": x.dtype == torch.bfloat16,
    }
    static_lds = 0 if split == 1 else waves_n * split * (tiles_m * 16) * 32 * 4
    extra = _strix_extra_smem(static_lds, lds_cap_kb or 0)
    return _gemm(
        "wmma",
        _launch_wmma,
        x,
        xs,
        sx,
        qw,
        ws,
        off,
        options,
        extra,
        static_policy=lds_cap_kb is None,
    )


def dot_swiglu(qx, xs, sx, qw, ws, off, rows, split, single_round=False):
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    peaks = torch.empty((m, half_n // 32), dtype=torch.float32, device=qx.device)
    tensors = (qx, xs, sx, qw, ws, off, h_out, peaks)
    options = {"ROWS": rows, "SPLIT": split, "SINGLE_ROUND": bool(single_round)}
    _run(
        "dot_swiglu",
        _launch_w4a8_dot_swiglu,
        tensors,
        (0, 1, 2, 6, 7),
        (m, n, k, _stream(qx)),
        options,
    )
    return h_out, peaks


def wmma_swiglu(
    qx, xs, sx, qw, ws, off, tiles_m, split, waves_n, stage_k=64, single_round=False
):
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    blocks_n = -(-(half_n // 16) // waves_n)
    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    peaks = torch.empty((m, blocks_n), dtype=torch.float32, device=qx.device)
    tensors = (qx, xs, sx, qw, ws, off, h_out, peaks)
    options = {
        "TILES_M": tiles_m,
        "SPLIT": split,
        "WAVES_N": waves_n,
        "STAGE_K": stage_k,
        "SINGLE_ROUND": bool(single_round),
    }
    _run(
        "wmma_swiglu",
        _launch_wmma_swiglu,
        tensors,
        (0, 1, 2, 6, 7),
        (m, n, k, _stream(qx)),
        options,
    )
    return h_out, peaks


def reduce_row_peaks(tile_peaks):
    m, peak_tiles = tile_peaks.shape
    row_peaks = torch.empty((m, 1), dtype=torch.float32, device=tile_peaks.device)
    tensors = (tile_peaks, row_peaks)
    _run(
        "reduce_row_peaks",
        _launch_reduce_row_peaks,
        tensors,
        (0, 1),
        (m, peak_tiles, _stream(tile_peaks)),
        {},
    )
    return row_peaks


def peak_act_quant(h, peaks, groups_per_wg=None):
    m, k = h.shape
    peak_tiles = peaks.shape[1]
    groups = k // GROUP
    if groups_per_wg is None:
        groups_per_wg = 2 if (groups >= 64 and groups % 2 == 0) else 1
    qx = torch.empty((m, k), dtype=torch.int8, device=h.device)
    xs = torch.empty((m,), dtype=torch.float32, device=h.device)
    sx = torch.empty((m, groups), dtype=torch.int32, device=h.device)
    h = h.as_strided((m, k), (k, 1))
    tensors = (h, peaks, qx, xs, sx)
    _run(
        "peak_act_quant",
        _launch_peak_act_quant,
        tensors,
        (0, 1, 2, 3, 4),
        (m, k, peak_tiles, groups_per_wg, _stream(h)),
        {},
    )
    return qx, xs, sx


# ---------------------------------------------------------------------------
# Strix Halo (gfx1151) software-pipelined multi-group prefetch W4A8 kernels
# ---------------------------------------------------------------------------
# Uses the exact int4_rdna3.pack() layout (zero weight repacking) and preserves
# the exact GROUP=256 INT32 dot + segmented FP32 group reduction order of
# _w4_wmma / _w4a8_dot so output is bit-for-bit identical (diff_elems == 0)
# across M in {1..32}.

_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)
_strix_builders: dict[tuple, Callable] = {}


def _strix_segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    """Exact group end indices matching `_share(groups, part, seg_parts)`."""
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


def _buf_load_v4(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_i32(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _permlanex16_i32(val):
    """Exchange 32-bit value between lane l and lane (l ^ 16) in 1-2 VALU cycles."""
    return fx.rocdl.permlanex16(
        _ty("i32"),
        val,
        val,
        _raw(fx.Int32(_PERMLANE_LO)),
        _raw(fx.Int32(_PERMLANE_HI)),
        True,
        False,
    )


def _wmma_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 iu8 WMMA (16x16x16): unsigned A=W cols, signed B=X rows.

    Lane l (sub = l % 16, half = l // 16) holds activation row `sub` and, in
    slot v (0..7), output column `2 * v + half`.
    """
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _unpack_2words(w0, w1):
    """Two packed u4 words -> v4i32 of 16 u8 codes (K ascending)."""
    mask = fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> 4) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> 4) & mask), _raw(fx.Int32(3)))
    return out


def _zeros_v8_i32():
    """Zero vector<8xi32> via explicit DenseElementsAttr constant."""
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _select_f16_pair(v8_i32, idx, odd):
    """Extract f16 element (2*idx + odd) from v8i32 SMEM load and widen to f32."""
    pair = llvm.bitcast(_vec(2, "f16"), _at(v8_i32, idx))
    lo = _at(pair, 0)
    hi = _at(pair, 1)
    return _f32(llvm.select(odd, hi, lo))


def _save_v4_list(rmem, offset, vecs):
    for i, vec in enumerate(vecs):
        for j in fx.range_constexpr(4):
            rmem[offset + i * 4 + j] = fx.Int32(_at(vec, j))


def _load_v4_list(rmem, offset, count):
    vecs = []
    for i in fx.range_constexpr(count):
        vec = llvm.mlir_undef(_vec(4, "i32"))
        for j in fx.range_constexpr(4):
            w = fx.Int32(rmem[offset + i * 4 + j])
            vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
        vecs.append(vec)
    return vecs


def _save_v8(rmem, offset, vec8):
    for j in fx.range_constexpr(8):
        rmem[offset + j] = fx.Int32(_at(vec8, j))


def _load_v8(rmem, offset):
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for j in fx.range_constexpr(8):
        w = fx.Int32(rmem[offset + j])
        vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
    return vec


def _get_strix_lds_x_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    lead: int,
    seg_parts: int,
    w_hint: int,
):
    key = ("lds_x", k, tiles_m, waves_n, lead, seg_parts, w_hint)
    if key in _strix_builders:
        return _strix_builders[key]

    groups = k // GROUP
    ends = _strix_segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    N_X_CHUNKS = R * 16  # 16 uint4s per row per K=256 group
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    # LDS: double-buffered s_x [2][R][16] uint4 = 2*R*16*4 dwords, union with
    # epilogue bf16 staging [waves_n][R][16] bf16 = waves_n*R*8 dwords.
    SX_BUF_BYTES = R * 256
    LDS_BYTES = max(2 * SX_BUF_BYTES, waves_n * R * 32)
    LDS_DW = LDS_BYTES // 4
    kname = (
        f"strix_k2_ldsx_k{k}_m{R}_bn{16 * waves_n}"
        f"_w{waves_n}_l{lead}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        y_rsrc = _buf_rsrc(y)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave_n = _uniform(tid >> 5)

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        # Weight base (uniform SGPR) + static voffset (512B coalesced wave32).
        w_soff_base = strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16
        # Uniform SMEM pointers for ws & off (32 bytes = 16 fp16 per group).
        f_byte_base = strip32 * (groups * 64) + sub16 * 32
        ws_ptr = _gep(ws_base_c, f_byte_base)
        off_ptr = _gep(off_base_c, f_byte_base)

        # Cooperative qx load offsets (static voffsets + uniform group*256).
        x_voffs = []
        x_lds_offs = []
        x_guards = []
        for it in fx.range_constexpr(X_ITERS):
            idx = tid + it * THREADS
            if fx.const_expr(X_ITERS * THREADS == N_X_CHUNKS):
                valid = None
                c_idx = idx
            else:
                valid = idx < N_X_CHUNKS
                c_idx = _min(idx, fx.Uint32(N_X_CHUNKS - 1))
            xr = c_idx >> 4
            xk = c_idx & 15
            src_r = _min(row0 + xr, last_row)
            x_voffs.append(src_r * k + xk * 16)
            swiz_k = xk ^ (xr & 7)
            x_lds_offs.append((xr * 16 + swiz_k) * 16)
            x_guards.append(valid)

        # Per-lane sx static byte offsets (one per row tile, L0 cached).
        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_x(g):
            soff = g * GROUP
            return [_buf_load_v4(qx_rsrc, vo, soff, 0) for vo in x_voffs]

        def commit_x(base_b, x_vecs):
            for it in fx.range_constexpr(X_ITERS):
                if fx.const_expr(x_guards[it] is None):
                    llvm.store(
                        x_vecs[it], _gep(lds_ptr, x_lds_offs[it] + base_b), alignment=16
                    )
                else:
                    if x_guards[it]:
                        llvm.store(
                            x_vecs[it],
                            _gep(lds_ptr, x_lds_offs[it] + base_b),
                            alignment=16,
                        )

        def fetch_w(g):
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f(g):
            off_b = g * 64
            ws_v = _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32)
            of_v = _load(_gep(off_ptr, off_b), _vec(8, "i32"), 32)
            return ws_v, of_v

        def fetch_sx(g):
            soff = g * 4
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        # Accumulators: part (current FP32 segment) + total (sum across segments).
        CELLS = tiles_m * 8
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0)
        total.fill(0)

        # Software-pipelined rmem queues (compile-time indexed -> SROA to VGPR/SGPR).
        g_last = fx.Uint32(groups - 1)
        w_q = fx.make_rmem_tensor(lead * 16, fx.Int32)
        ws_q = fx.make_rmem_tensor(lead * 8, fx.Int32)
        of_q = fx.make_rmem_tensor(lead * 8, fx.Int32)
        x_q = fx.make_rmem_tensor(X_ITERS * 4, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        # Prologue: load group 0 (+ group 1 for lead=2), stage x(0) -> LDS[0],
        # prefetch x(1) before barrier.
        x0 = fetch_x(fx.Uint32(0))
        for s in fx.range_constexpr(lead):
            gs = _min(fx.Uint32(s), g_last)
            _save_v4_list(w_q, s * 16, fetch_w(gs))
            ws0, of0 = fetch_f(gs)
            _save_v8(ws_q, s * 8, ws0)
            _save_v8(of_q, s * 8, of0)
        sx0 = fetch_sx(fx.Uint32(0))
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])
        commit_x(fx.Uint32(0), x0)
        _save_v4_list(x_q, 0, fetch_x(_min(fx.Uint32(1), g_last)))
        _lds_barrier()

        sub_swiz = sub & 7
        # Single-step K-loop (one WMMA chain per tile_m -> immune to LLVM 2-chain
        # zero-coalescer bug, 2x smaller I-cache footprint, works for any groups).
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * SX_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * SX_BUF_BYTES

            # 1. Pop current group's weights/factors/sx and pending x(g+1).
            w_cur = _load_v4_list(w_q, 0, 4)
            ws_cur = _load_v8(ws_q, 0)
            of_cur = _load_v8(of_q, 0)
            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]
            x_pending = _load_v4_list(x_q, 0, X_ITERS)

            # 2. Shift queue and issue NEXT (g + lead) weights + factors + sx(g + 1)
            #    UNCONDITIONALLY (clamped) BEFORE current group's WMMAs!
            if fx.const_expr(lead == 2):
                for idx_w in fx.range_constexpr(16):
                    w_q[idx_w] = w_q[16 + idx_w]
                for idx_f in fx.range_constexpr(8):
                    ws_q[idx_f] = ws_q[8 + idx_f]
                    of_q[idx_f] = of_q[8 + idx_f]
            g_w_nxt = _min(g_u + lead, g_last)
            _save_v4_list(w_q, (lead - 1) * 16, fetch_w(g_w_nxt))
            ws_n, of_n = fetch_f(g_w_nxt)
            _save_v8(ws_q, (lead - 1) * 8, ws_n)
            _save_v8(of_q, (lead - 1) * 8, of_n)
            g_sx_nxt = _min(g_u + 1, g_last)
            sx_n = fetch_sx(g_sx_nxt)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])

            # 3. Lock prefetched loads ABOVE current group's WMMAs!
            fx.rocdl.sched_barrier(0)

            # 4. Compute all 16 WMMAs + dequant for group g_u from LDS[buf_b].
            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                w_pair = w_cur[p]
                for h in fx.range_constexpr(2):
                    m0 = _at(w_pair, 2 * h)
                    m1 = _at(w_pair, 2 * h + 1)
                    o0 = _permlanex16_i32(m0)
                    o1 = _permlanex16_i32(m1)
                    w_even = _unpack_2words(
                        llvm.select(is_half0, m0, o0),
                        llvm.select(is_half0, m1, o1),
                    )
                    k_even = 4 * p + h
                    sw_e = (fx.Uint32(k_even & 7) ^ sub_swiz) * 16
                    hi_e = 128 if (k_even & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_e + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_e), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_wx(w_even, xb, dots[rm])
                    w_odd = _unpack_2words(
                        llvm.select(is_half0, o0, m0),
                        llvm.select(is_half0, o1, m1),
                    )
                    k_odd = 4 * p + 2 + h
                    sw_o = (fx.Uint32(k_odd & 7) ^ sub_swiz) * 16
                    hi_o = 128 if (k_odd & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_o + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_o), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_wx(w_odd, xb, dots[rm])

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_pair(ws_cur, v, odd)
                z_of = _select_f16_pair(of_cur, v, odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    val = _fma(z_of, sx_f[rm], dot_f)
                    cell = rm * 8 + v
                    part[cell] = _fma(w_sc, val, fx.Float32(part[cell]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(CELLS):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(CELLS):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0)

            # 5. Commit x(g + 1) -> LDS[nxt_b] (ahead of w_nxt in VMEM FIFO!),
            #    issue x(g + 2) prefetch, then synchronize once.
            commit_x(nxt_b, x_pending)
            _save_v4_list(x_q, 0, fetch_x(_min(g_u + 2, g_last)))
            _lds_barrier()

        # Coalesced 16-byte BF16 epilogue reusing LDS (already barrier-synced!).
        result = total if len(ends) > 1 else part
        wave_lds_base = wave_n * (R * 32)
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + sub
            xs_v = fx.Float32(
                _load(
                    _gep(xs_base_c, _min(row0 + r_in_wg, last_row) * 4), _ty("f32"), 4
                )
            )
            row_lds = wave_lds_base + r_in_wg * 32
            for v in fx.range_constexpr(8):
                val = fx.Float32(result[rm * 8 + v]) * xs_v
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                )
        _lds_barrier()

        # Each lane reads 8 contiguous BF16s (16 B) and emits coalesced store_b128.
        ep_row_in_tile = lane >> 1  # 0..15
        ep_half_col = lane & 1  # 0 or 1 (cols 0..7 or 8..15)
        col_byte_base = (tile16 * 16 + ep_half_col * 8) * 2
        row_stride_b = n_u * 2
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + ep_row_in_tile
            out_row = row0 + r_in_wg
            v4_bf16 = _load(
                _gep(lds_ptr, wave_lds_base + r_in_wg * 32 + ep_half_col * 16),
                _vec(4, "i32"),
                16,
            )
            if (out_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, out_row * row_stride_b + col_byte_base, fx.Int32(0)
                )

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _strix_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _get_strix_reg_split_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    split: int,
    seg_parts: int,
    w_hint: int,
):
    """Barrier-free K-loop register-direct prefetch kernel with SPLIT in {1, 2, 4}."""
    key = ("reg_split", k, tiles_m, waves_n, split, seg_parts, w_hint)
    if key in _strix_builders:
        return _strix_builders[key]

    assert split in (1, 2, 4)
    assert seg_parts in (1, 4)
    assert not (split > 1 and seg_parts == 1 and split not in (1, 2, 4))
    groups = k // GROUP
    ends = _strix_segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n * split
    CELLS = tiles_m * 8
    # LDS only used when split > 1 (or for coalesced epilogue when split > 1).
    # For split == 4: 4 parts per wave_n -> waves_n * 4 * CELLS * 32 floats.
    # For split == 2 with seg_parts == 4:
    # sp=0 writes s01 (1 slot), sp=1 writes p2 & p3 (2 slots) -> 3 slots!
    REDUCE_SLOTS = 3 if (split == 2 and seg_parts == 4) else split
    LDS_BYTES = (
        max(waves_n * REDUCE_SLOTS * CELLS * 32 * 4, waves_n * R * 32)
        if split > 1
        else 0
    )
    LDS_DW = LDS_BYTES // 4
    kname = (
        f"strix_k2_reg_k{k}_m{R}_bn{16 * waves_n}"
        f"_wn{waves_n}_sp{split}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))
        y_base = _base(y)

        if fx.const_expr(split > 1):
            shared = fx.SharedAllocator()
            lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
            lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave = _uniform(tid >> 5)
        sp = wave % split
        wave_n = wave // split

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16
        f_byte_base = strip32 * (groups * 64) + sub16 * 32
        ws_ptr = _gep(ws_base_c, f_byte_base)
        off_ptr = _gep(off_base_c, f_byte_base)

        # Direct qx loads: half=0 loads even K16, half=1 loads odd K16 -> permlanex16!
        qx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * k + half * 16
            for rm in fx.range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_w(g):
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f(g):
            off_b = g * 64
            ws_v = _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32)
            of_v = _load(_gep(off_ptr, off_b), _vec(8, "i32"), 32)
            return ws_v, of_v

        def fetch_sx(g):
            soff = g * 4
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        def fetch_qx_all(g):
            soff = g * GROUP
            # 8 pairs of K16 (= 16 K16s = 256 bytes) per row tile via half=0/1.
            return [
                [
                    _buf_load_v4(qx_rsrc, qx_voffs[rm] + c * 32, soff, 0)
                    for c in fx.range_constexpr(8)
                ]
                for rm in fx.range_constexpr(tiles_m)
            ]

        # Determine [first, count) for this split wave matching segment boundaries.
        if fx.const_expr(split == 1):
            first = fx.Uint32(0)
            count = fx.Uint32(groups)
        elif fx.const_expr(split == 4):
            first, count = _share(groups, sp, 4)
        else:
            # split == 2: sp=0 takes [0 .. ends[1]], sp=1 takes [ends[1]+1 .. groups-1]
            # (or halves if seg_parts == 1).
            mid = (ends[1] + 1) if seg_parts == 4 else (groups // 2)
            first = fx.Uint32(
                llvm.select(_raw(sp == 0), _raw(fx.Uint32(0)), _raw(fx.Uint32(mid)))
            )
            count = fx.Uint32(
                llvm.select(
                    _raw(sp == 0), _raw(fx.Uint32(mid)), _raw(fx.Uint32(groups - mid))
                )
            )

        g_end = first + count - 1
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(16, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        # Prologue: issue first group's weights + factors + sx.
        _save_v4_list(w_q, 0, fetch_w(first))
        ws0, of0 = fetch_f(first)
        _save_v8(ws_q, 0, ws0)
        _save_v8(of_q, 0, of0)
        sx0 = fetch_sx(first)
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])

        # Barrier-free K-loop with unconditional clamped next-group prefetch!
        for step in range(fx.Int32(_raw(count))):
            g_u = first + fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_end)

            w_cur = _load_v4_list(w_q, 0, 4)
            ws_cur = _load_v8(ws_q, 0)
            of_cur = _load_v8(of_q, 0)
            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]

            # Issue current group's qx (from L0/L1/L2) FIRST, lock FIFO order,
            # THEN issue next group's weights + factors + sx at the FIFO tail!
            # Keep w_n/ws_n/of_n/sx_n in SSA until AFTER WMMAs so LLVM never
            # copies w_n -> w_q mid-WMMA (preserves vmcnt >= 5 across WMMAs!).
            qx_cur = fetch_qx_all(g_u)
            fx.rocdl.sched_barrier(0)
            w_n = fetch_w(g_nxt)
            ws_n, of_n = fetch_f(g_nxt)
            sx_n = fetch_sx(g_nxt)

            fx.rocdl.sched_barrier(0)

            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                w_pair = w_cur[p]
                # Even K32 chunk (k16 = 4*p, 4*p+1) paired with qx_cur[rm][2*p]
                m0, m1 = _at(w_pair, 0), _at(w_pair, 1)
                m2, m3 = _at(w_pair, 2), _at(w_pair, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)
                w_k0 = _unpack_2words(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                w_k1 = _unpack_2words(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                for rm in fx.range_constexpr(tiles_m):
                    qa = qx_cur[rm][2 * p]
                    xb0 = llvm.mlir_undef(_vec(4, "i32"))
                    xb1 = llvm.mlir_undef(_vec(4, "i32"))
                    for i in fx.range_constexpr(4):
                        xm = _at(qa, i)
                        xo = _permlanex16_i32(xm)
                        xb0 = llvm.insertelement(
                            xb0, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                        )
                        xb1 = llvm.insertelement(
                            xb1, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                        )
                    dots[rm] = _wmma_wx(w_k0, xb0, dots[rm])
                    dots[rm] = _wmma_wx(w_k1, xb1, dots[rm])

                # Odd K32 chunk (k16 = 4*p+2, 4*p+3) paired with qx_cur[rm][2*p+1]
                w_k2 = _unpack_2words(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                w_k3 = _unpack_2words(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                for rm in fx.range_constexpr(tiles_m):
                    qb = qx_cur[rm][2 * p + 1]
                    xb2 = llvm.mlir_undef(_vec(4, "i32"))
                    xb3 = llvm.mlir_undef(_vec(4, "i32"))
                    for i in fx.range_constexpr(4):
                        xm = _at(qb, i)
                        xo = _permlanex16_i32(xm)
                        xb2 = llvm.insertelement(
                            xb2, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                        )
                        xb3 = llvm.insertelement(
                            xb3, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                        )
                    dots[rm] = _wmma_wx(w_k2, xb2, dots[rm])
                    dots[rm] = _wmma_wx(w_k3, xb3, dots[rm])

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_pair(ws_cur, v, odd)
                z_of = _select_f16_pair(of_cur, v, odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    val = _fma(z_of, sx_f[rm], dot_f)
                    cell = rm * 8 + v
                    part[cell] = _fma(w_sc, val, fx.Float32(part[cell]))

            fx.rocdl.sched_barrier(0)
            _save_v4_list(w_q, 0, w_n)
            _save_v8(ws_q, 0, ws_n)
            _save_v8(of_q, 0, of_n)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])

            if fx.const_expr(split == 1 and len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(CELLS):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(CELLS):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0)
            elif fx.const_expr(split == 2 and seg_parts == 4):  # noqa: SIM102
                # sp=0 handles ends[0] & ends[1]; sp=1 handles ends[2] & ends[3].
                if (g_u == ends[0]) | (g_u == ends[2]):
                    for cell in fx.range_constexpr(CELLS):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)

        def publish_direct(res_rmem):
            col0 = tile16 * 16 + half
            for rm in fx.range_constexpr(tiles_m):
                out_row = row0 + rm * 16 + sub
                xs_v = fx.Float32(
                    _load(_gep(xs_base_c, _min(out_row, last_row) * 4), _ty("f32"), 4)
                )
                if (out_row < m_u) & tile_ok:
                    row_ptr = _gep(y_base, (out_row * n_u + col0) * 2)
                    for v in fx.range_constexpr(8):
                        val = fx.Float32(res_rmem[rm * 8 + v]) * xs_v
                        llvm.store(
                            llvm.fptrunc(_ty("bf16"), _raw(val)),
                            _gep(row_ptr, v * 4),
                            alignment=2,
                        )

        if fx.const_expr(split == 1):
            publish_direct(total if len(ends) > 1 else part)
        elif fx.const_expr(split == 4):
            # Exact left-to-right sum: ((part0 + part1) + part2) + part3
            stride_sp = CELLS * 32 * 4
            stride_wn = 4 * stride_sp
            my_base = wave_n * stride_wn + sp * stride_sp + lane * 4
            for cell in fx.range_constexpr(CELLS):
                llvm.store(
                    _raw(fx.Float32(part[cell])),
                    _gep(lds_ptr, my_base + cell * 128),
                    alignment=4,
                )
            _lds_barrier()
            if sp == 0:
                wn_base = wave_n * stride_wn + lane * 4
                for cell in fx.range_constexpr(CELLS):
                    val = fx.Float32(part[cell])
                    for p_i in fx.range_constexpr(1, 4):
                        other = fx.Float32(
                            _load(
                                _gep(lds_ptr, wn_base + p_i * stride_sp + cell * 128),
                                _ty("f32"),
                                4,
                            )
                        )
                        val = val + other
                    total[cell] = val
                publish_direct(total)
        else:
            # split == 2
            stride_sl = CELLS * 32 * 4
            stride_wn = REDUCE_SLOTS * stride_sl
            wn_base = wave_n * stride_wn + lane * 4
            if fx.const_expr(seg_parts == 4):
                # sp=0 has p0 in total, p1 in part -> s01 = p0 + p1
                # sp=1 has p2 in total, p3 in part -> store both separately!
                if sp == 1:
                    for cell in fx.range_constexpr(CELLS):
                        llvm.store(
                            _raw(fx.Float32(total[cell])),
                            _gep(lds_ptr, wn_base + stride_sl + cell * 128),
                            alignment=4,
                        )
                        llvm.store(
                            _raw(fx.Float32(part[cell])),
                            _gep(lds_ptr, wn_base + 2 * stride_sl + cell * 128),
                            alignment=4,
                        )
                _lds_barrier()
                if sp == 0:
                    for cell in fx.range_constexpr(CELLS):
                        s01 = fx.Float32(total[cell]) + fx.Float32(part[cell])
                        p2 = fx.Float32(
                            _load(
                                _gep(lds_ptr, wn_base + stride_sl + cell * 128),
                                _ty("f32"),
                                4,
                            )
                        )
                        p3 = fx.Float32(
                            _load(
                                _gep(lds_ptr, wn_base + 2 * stride_sl + cell * 128),
                                _ty("f32"),
                                4,
                            )
                        )
                        total[cell] = (s01 + p2) + p3
                    publish_direct(total)
            else:
                if sp == 1:
                    for cell in fx.range_constexpr(CELLS):
                        llvm.store(
                            _raw(fx.Float32(part[cell])),
                            _gep(lds_ptr, wn_base + stride_sl + cell * 128),
                            alignment=4,
                        )
                _lds_barrier()
                if sp == 0:
                    for cell in fx.range_constexpr(CELLS):
                        p1 = fx.Float32(
                            _load(
                                _gep(lds_ptr, wn_base + stride_sl + cell * 128),
                                _ty("f32"),
                                4,
                            )
                        )
                        total[cell] = fx.Float32(part[cell]) + p1
                    publish_direct(total)

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _strix_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _get_strix_lds_w_launcher(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
):
    """Double-buffered weight-only LDS kernel for M <= 32 (WAVES_M = 2).

    Two M-waves share each 16-column weight tile via double-buffered LDS (each
    wave issues only 2 buffer_load_b128 per K=256 group -> <= 96 VGPRs,
    16 w/SIMD occupancy).
    """
    key = ("lds_w", k, waves_n, seg_parts, w_hint)
    if key in _strix_builders:
        return _strix_builders[key]

    groups = k // GROUP
    ends = _strix_segment_ends(seg_parts, groups)
    WAVES_M = 2
    R = 32
    THREADS = 32 * WAVES_M * waves_n
    # Double-buffered weights: [2][waves_n][4 pairs][32 lanes] of v4i32
    # = 2 * waves_n * 2048 B.
    W_BUF_BYTES = waves_n * 2048
    LDS_BYTES = max(2 * W_BUF_BYTES, WAVES_M * waves_n * 512)
    LDS_DW = LDS_BYTES // 4
    kname = (
        f"strix_k2_ldsw_k{k}_m32_bn{16 * waves_n}"
        f"_w{WAVES_M * waves_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        y_rsrc = _buf_rsrc(y)
        ws_base_c = _constant_space(_base(ws))
        off_base_c = _constant_space(_base(off))
        xs_base_c = _constant_space(_base(xs))

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave = _uniform(tid >> 5)
        wave_m = wave & 1
        wave_n = wave >> 1

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R + wave_m * 16

        # Each wave_m loads 2 of the 4 K64 weight pairs (0,1 vs 2,3).
        w_soff_base = strip32 * (16 * k) + sub16 * 256 + wave_m * 2048
        w_voff = half * 512 + sub * 16
        f_byte_base = strip32 * (groups * 64) + sub16 * 32
        ws_ptr = _gep(ws_base_c, f_byte_base)
        off_ptr = _gep(off_base_c, f_byte_base)

        qx_voff = _min(row0 + sub, last_row) * k + half * 16
        sx_voff = _min(row0 + sub, last_row) * (groups * 4)

        w_store_base = wave_n * 2048 + wave_m * 1024 + lane * 16
        w_read_base = wave_n * 2048 + lane * 16

        def fetch_w_half(g):
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff, soff, w_hint),
                _buf_load_v4(qw_rsrc, w_voff + 1024, soff, w_hint),
            ]

        def commit_w_half(buf_b, w_vecs):
            base_b = buf_b + w_store_base
            llvm.store(w_vecs[0], _gep(lds_ptr, base_b), alignment=16)
            llvm.store(w_vecs[1], _gep(lds_ptr, base_b + 512), alignment=16)

        def fetch_f(g):
            off_b = g * 64
            return (
                _load(_gep(ws_ptr, off_b), _vec(8, "i32"), 32),
                _load(_gep(off_ptr, off_b), _vec(8, "i32"), 32),
            )

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8, fx.Float32)
        part.fill(0)
        total.fill(0)

        g_last = fx.Uint32(groups - 1)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)

        # Prologue: load group 0 weights -> LDS[0], load group 0 factors.
        commit_w_half(fx.Uint32(0), fetch_w_half(fx.Uint32(0)))
        ws0, of0 = fetch_f(fx.Uint32(0))
        _save_v8(ws_q, 0, ws0)
        _save_v8(of_q, 0, of0)
        _lds_barrier()

        # Single-step K-loop (one WMMA chain -> immune to LLVM 2-chain WMMA bug).
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * W_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * W_BUF_BYTES
            g_nxt = _min(g_u + 1, g_last)
            ws_cur = _load_v8(ws_q, 0)
            of_cur = _load_v8(of_q, 0)

            # Issue current group's qx & sx FIRST (L0/L1/L2), lock FIFO order,
            # THEN next group's weights (LPDDR5X) at the tail of the VMEM FIFO!
            soff_x = g_u * GROUP
            qx_cur = [
                _buf_load_v4(qx_rsrc, qx_voff + c * 32, soff_x, 0)
                for c in fx.range_constexpr(8)
            ]
            sx_cur = _buf_load_i32(sx_rsrc, sx_voff, g_u * 4, 0)
            fx.rocdl.sched_barrier(0)
            w_nxt = fetch_w_half(g_nxt)
            ws_n, of_n = fetch_f(g_nxt)
            _save_v8(ws_q, 0, ws_n)
            _save_v8(of_q, 0, of_n)

            fx.rocdl.sched_barrier(0)

            dots = _zeros_v8_i32()
            rbase = buf_b + w_read_base
            for p in fx.range_constexpr(4):
                w_pair = _load(_gep(lds_ptr, rbase + p * 512), _vec(4, "i32"), 16)
                m0, m1 = _at(w_pair, 0), _at(w_pair, 1)
                m2, m3 = _at(w_pair, 2), _at(w_pair, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)
                w_k0 = _unpack_2words(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                w_k1 = _unpack_2words(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                qa = qx_cur[2 * p]
                xb0 = llvm.mlir_undef(_vec(4, "i32"))
                xb1 = llvm.mlir_undef(_vec(4, "i32"))
                for i in fx.range_constexpr(4):
                    xm = _at(qa, i)
                    xo = _permlanex16_i32(xm)
                    xb0 = llvm.insertelement(
                        xb0, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                    )
                    xb1 = llvm.insertelement(
                        xb1, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                    )
                dots = _wmma_wx(w_k0, xb0, dots)
                dots = _wmma_wx(w_k1, xb1, dots)

                w_k2 = _unpack_2words(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                w_k3 = _unpack_2words(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                qb = qx_cur[2 * p + 1]
                xb2 = llvm.mlir_undef(_vec(4, "i32"))
                xb3 = llvm.mlir_undef(_vec(4, "i32"))
                for i in fx.range_constexpr(4):
                    xm = _at(qb, i)
                    xo = _permlanex16_i32(xm)
                    xb2 = llvm.insertelement(
                        xb2, llvm.select(is_half0, xm, xo), _raw(fx.Int32(i))
                    )
                    xb3 = llvm.insertelement(
                        xb3, llvm.select(is_half0, xo, xm), _raw(fx.Int32(i))
                    )
                dots = _wmma_wx(w_k2, xb2, dots)
                dots = _wmma_wx(w_k3, xb3, dots)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_cur))
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_pair(ws_cur, v, odd)
                z_of = _select_f16_pair(of_cur, v, odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                val = _fma(z_of, sx_f, dot_f)
                part[v] = _fma(w_sc, val, fx.Float32(part[v]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(8):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(8):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0)

            commit_w_half(nxt_b, w_nxt)
            _lds_barrier()

        # Coalesced 16-byte BF16 epilogue reusing LDS (already barrier-synced!).
        result = total if len(ends) > 1 else part
        wave_lds_base = wave * 512
        xs_v = fx.Float32(
            _load(_gep(xs_base_c, _min(row0 + sub, last_row) * 4), _ty("f32"), 4)
        )
        row_lds = wave_lds_base + sub * 32
        for v in fx.range_constexpr(8):
            val = fx.Float32(result[v]) * xs_v
            bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
            col_in_tile = fx.Uint32(2 * v) + half
            llvm.store(bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2)
        _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        out_row = row0 + ep_row
        v4_bf16 = _load(
            _gep(lds_ptr, wave_lds_base + ep_row * 32 + ep_hc * 16), _vec(4, "i32"), 16
        )
        if (out_row < m_u) & tile_ok:
            _buf_store_v4(
                v4_bf16,
                y_rsrc,
                out_row * (n_u * 2) + (tile16 * 16 + ep_hc * 8) * 2,
                fx.Int32(0),
            )

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _strix_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _run_strix(key, launch, tensors, runtime_args):
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    # Dynamic dim 0 for qx, xs, sx, y (M varies) AND qw, ws, off (N varies!).
    for index in range(len(tensors)):
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


def strix_prefetch(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    *,
    mode: str,
    tiles_m: int,
    waves_n: int,
    split: int = 1,
    lead: int = 1,
    w_hint: int = 0,
    lds_cap_kb: int = 0,
):
    """Launch a Strix Halo (gfx1151) software-pipelined W4A8 prefetch kernel."""
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    seg_parts = 1 if n > 16384 else 4
    bn = 16 * waves_n
    bm = 32 if mode == "lds_w" else 16 * tiles_m
    grid_n = (n + bn - 1) // bn
    grid_m = (m + bm - 1) // bm

    if mode == "lds_x":
        launch, static_lds = _get_strix_lds_x_launcher(
            k, tiles_m, waves_n, lead, seg_parts, w_hint
        )
        ckey = ("strix_lds_x", qx.device, k, tiles_m, waves_n, lead, seg_parts, w_hint)
    elif mode == "reg_split":
        launch, static_lds = _get_strix_reg_split_launcher(
            k, tiles_m, waves_n, split, seg_parts, w_hint
        )
        ckey = (
            "strix_reg_split",
            qx.device,
            k,
            tiles_m,
            waves_n,
            split,
            seg_parts,
            w_hint,
        )
    elif mode == "lds_w":
        launch, static_lds = _get_strix_lds_w_launcher(k, waves_n, seg_parts, w_hint)
        ckey = ("strix_lds_w", qx.device, k, waves_n, seg_parts, w_hint)
    else:
        raise ValueError(f"Unknown Strix prefetch mode: {mode!r}")

    extra_smem = _strix_extra_smem(static_lds, lds_cap_kb)
    tensors = (
        qx.view(-1).view(torch.int32),
        xs.view(-1),
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        y.view(-1),
    )
    _run_strix(ckey, launch, tensors, (m, n, grid_n, grid_m, extra_smem, _stream(qx)))
    return y
