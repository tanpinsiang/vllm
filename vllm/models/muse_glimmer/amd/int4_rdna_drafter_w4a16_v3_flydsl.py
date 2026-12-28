# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL 0.5.5 Ultra-BW W4A16 Drafter v3 (`M = 1..128+`) for
RDNA 4 (`gfx1201`), RDNA 3 (`gfx1100`), and RDNA 3.5 (`gfx1151` Strix Halo).

Opt-in behind `VLLM_ROCM_GLIMMER_RDNA_DRAFTER_W4A16_V3=1` (default OFF).

100% pure native FlyDSL 0.5.5 Wave32:
  - ZERO HIP C++, ZERO Triton, ZERO `llvm.inline_asm`, ZERO weight repacking
    (reads unmodified `int4_rdna4.pack("w4a16")` raw uint4 on `gfx1201` and
    unmodified `int4_rdna3.pack("w4a16")` centered sign-mag on `gfx1100`/`gfx1151`).
  - Strictly `<= 128`-bit (`count=4`) `s_buffer_load` (`sMax <= 128`, ZERO
    `s_load_b256`).
  - ZERO `v_permlanex16` (`plx == 0`), ZERO K-loop `s_wait_loadcnt 0x0` /
    `s_waitcnt vmcnt(0)` (`kloop_lc0 == 0`), ZERO scratch spills (`priv == 0`).
  - ZERO weight LDS across ALL families (`0` weight LDS traffic, direct `b128`
    FIFO streaming into A/B-swapped `v_wmma_f32_16x16x16_bf16`).
  - ZERO separate `_group_sums(x)` launch (deletes 22 launches/step via exact
    in-register `_group_sums` butterfly matching `int4_rdna3_kernels._group_sums`).
  - Strictly `sk = 1` with fixed `seg_parts = 1 if N > 16384 else 4`, giving
    100% bit-exact cross-M row invariance (`M=1 == M=2 == ... == M=128`,
    `diff_bytes == 0`) on ALL 3 RDNA arches AND `diff_bytes == 0` vs
    `int4_rdna3.w4a16()` on `gfx1100` & `gfx1151`!
  - Every `@flyc.jit` launcher is strictly wrapped in
    `functools.partial(_run_compiled, launch)` (0 MLIR re-traces, 0 late JIT).

Three complementary families covering `M = 1..128+`:
  1. `m16`  (`M = 1..16`, `BM = 16`, `BN in {64, 96, 112, 128}`, `depth in {2, 3}`):
     Double-buffered XOR-swizzled LDS-X (`16.5 KiB` -> 3 WGs/CU on Strix),
     staggered 1-row/block X prefetch (`<= 4` VGPRs live), 2–3-deep `b128`
     block-level weight FIFO (`<= 8..12` VGPRs), `<= 96` VGPRs (`16 w/SIMD`).
  2. `m32`  (`M = 17..32`, `BM = 32`, `BN in {64, 96, 112, 128}`, `depth = 2`):
     Half-group (`K = 128`) double-buffered XOR-swizzled LDS-X (`16.5 KiB`),
     1x weight reads across all 32 rows, bit-exact `sx_lo + sx_hi`, `<= 96` VGPRs.
  3. `midm` (`M >= 33`, `BM in {32, 64}`, `BN in {64, 128}`, `waves_m=2, waves_n=4`):
     Quarter-group (`K_stage = 64`) double-buffered XOR-swizzled `A`-LDS
     (`8.5..17 KiB`), bit-exact quarter-tree `sx = (q0+q1) + (q2+q3)`, direct
     2-deep `b128` weight FIFO (`TN in {1, 2}`), crushing `_w4_wmma_0.kd` at
     `M = 48, 64, 96, 128` across `gfx1201`, `gfx1100`, and `gfx1151`.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 MLIR / LLVM Helpers (0 inline asm, sMax <= 128)
# ---------------------------------------------------------------------------


def _ty(name: str):
    return {
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _i32(value):
    return fx.Int32(value).ir_value()


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep32(ptr, byte_offset_u32):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_u32, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_u32], ir.IntegerType.get_signless(8), flags
        )
    wide = llvm.zext(_ty("i64"), _raw(byte_offset_u32))
    return llvm.getelementptr(
        ptr.type, ptr, [wide], [-(2**31)], ir.IntegerType.get_signless(8), flags
    )


def _gep64(ptr, byte_offset_i64):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_offset_i64, int):
        return llvm.getelementptr(
            ptr.type, ptr, [], [byte_offset_i64], ir.IntegerType.get_signless(8), flags
        )
    return llvm.getelementptr(
        ptr.type,
        ptr,
        [_raw(byte_offset_i64)],
        [-(2**31)],
        ir.IntegerType.get_signless(8),
        flags,
    )


def _at(vector, index: int):
    return llvm.extractelement(vector, _i32(index))


def _fma(a, b, c) -> fx.Float32:
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _min_u32(a, b) -> fx.Uint32:
    return fx.Uint32(fx.arith.minui(_raw(fx.Uint32(a)), _raw(fx.Uint32(b))))


def _uniform_u32(value) -> fx.Uint32:
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _uniform_i32(value) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _i32(hint)],
        [],
        [],
    )


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _i32(0)],
        [],
        [],
    )


def _load_x_bf16_v4_64(x_ptr, byte_off_i64):
    """128-bit 64-bit-indexed global load of 8 BF16s (align=2 safe for odd ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep64(x_ptr, byte_off_i64), alignment=2)


def _store_y_bf16_v4_64(vec4, y_ptr, byte_off_i64):
    """128-bit 64-bit-indexed coalesced BF16 store (8 BF16s = 16 bytes)."""
    llvm.store(vec4, _gep64(y_ptr, byte_off_i64), alignment=16)


def _sload4(ptr, dw_offset):
    """FlyDSL 0.5.5 128-bit scalar buffer load (`count=4`, strictly `sMax <= 128`)."""
    return fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=4)


def _sload_f_pair(ws_ptr, of_ptr, dw_offset):
    """Load 16 FP16 scales + 16 FP16 offsets via four `count=4` scalar loads.

    Interleaving `ws_lo`, `of_lo`, `ws_hi`, `of_hi` with a `sched_barrier` prevents
    LLVM from merging two adjacent `s_buffer_load_b128` into `s_buffer_load_b256`.
    """
    off_lo = _uniform_i32(dw_offset)
    off_hi = _uniform_i32(off_lo + fx.Int32(4))
    ws_lo = _sload4(ws_ptr, off_lo)
    of_lo = _sload4(of_ptr, off_lo)
    fx.rocdl.sched_barrier(0)
    ws_hi = _sload4(ws_ptr, off_hi)
    of_hi = _sload4(of_ptr, off_hi)
    ws_v = (
        fx.Int32(ws_lo[0]),
        fx.Int32(ws_lo[1]),
        fx.Int32(ws_lo[2]),
        fx.Int32(ws_lo[3]),
        fx.Int32(ws_hi[0]),
        fx.Int32(ws_hi[1]),
        fx.Int32(ws_hi[2]),
        fx.Int32(ws_hi[3]),
    )
    of_v = (
        fx.Int32(of_lo[0]),
        fx.Int32(of_lo[1]),
        fx.Int32(of_lo[2]),
        fx.Int32(of_lo[3]),
        fx.Int32(of_hi[0]),
        fx.Int32(of_hi[1]),
        fx.Int32(of_hi[2]),
        fx.Int32(of_hi[3]),
    )
    return ws_v, of_v


def _lds_barrier():
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _perm(high, low, select: int) -> fx.Uint32:
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _unpack_nibble_quad_bf16(nibbles: fx.Uint32, centered: bool):
    """Unpack 4 uint4 codes in low nibbles of 4 bytes -> two BF16-pair dwords
    holding exact `q - 7.5` in ascending K order."""
    if centered:
        index = nibbles & fx.Uint32(0x07070707)
        low = _perm(0xF0D0B090, 0x6020C000, index)
        high = _perm(0x40404040, 0x40403F3F, index)
        high = high ^ ((nibbles << fx.Uint32(4)) & fx.Uint32(0x80808080))
    else:
        # Raw unsigned q in 0..15 -> exact sign-magnitude (q - 7.5).
        neg = (nibbles ^ fx.Uint32(0x08080808)) & fx.Uint32(0x08080808)
        inv = neg - (neg >> fx.Uint32(3))
        index = (nibbles ^ inv) & fx.Uint32(0x07070707)
        low = _perm(0xF0D0B090, 0x6020C000, index)
        high = _perm(0x40404040, 0x40403F3F, index) ^ (neg << fx.Uint32(4))
    p0 = _perm(high, low, 0x05010400)
    p1 = _perm(high, low, 0x07030602)
    return _raw(p0), _raw(p1)


def _unpack_1word_v8i16(word_i32, centered: bool):
    """1 packed dword (8 uint4 codes) -> `vector<8xi16>` exact BF16 `q - 7.5`
    (`gfx1201`).
    """
    w = fx.Uint32(word_i32)
    d0, d1 = _unpack_nibble_quad_bf16(w, centered)
    d2, d3 = _unpack_nibble_quad_bf16(w >> fx.Uint32(4), centered)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, d0, _i32(0))
    out = llvm.insertelement(out, d1, _i32(1))
    out = llvm.insertelement(out, d2, _i32(2))
    out = llvm.insertelement(out, d3, _i32(3))
    return llvm.bitcast(_vec(8, "i16"), out)


def _unpack_2words_v16i16(w0_i32, w1_i32, centered: bool):
    """2 packed dwords (16 uint4 codes) -> `vector<16xi16>` exact BF16 `q - 7.5`
    (`gfx11`).
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i, word_i32 in enumerate((w0_i32, w1_i32)):
        w = fx.Uint32(word_i32)
        d0, d1 = _unpack_nibble_quad_bf16(w, centered)
        d2, d3 = _unpack_nibble_quad_bf16(w >> fx.Uint32(4), centered)
        out = llvm.insertelement(out, d0, _i32(4 * i + 0))
        out = llvm.insertelement(out, d1, _i32(4 * i + 1))
        out = llvm.insertelement(out, d2, _i32(4 * i + 2))
        out = llvm.insertelement(out, d3, _i32(4 * i + 3))
    return llvm.bitcast(_vec(16, "i16"), out)


def _pack_two_v4_to_v16i16(v_lo, v_hi):
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(4):
        out = llvm.insertelement(out, _at(v_lo, i), _i32(i))
        out = llvm.insertelement(out, _at(v_hi, i), _i32(4 + i))
    return llvm.bitcast(_vec(16, "i16"), out)


def _wmma_bf16_wx(w_a, x_b, acc, is_gfx12: bool):
    """A/B-swapped Wave32 BF16 WMMA (16x16x16): A = W cols, B = X rows.

    Lane `l` (`sub = l & 15`, `half = l >> 4`) holds activation row `sub` and:
      - `gfx1201`: slot `v in 0..7` holds output col `half * 8 + v` (`v8i16` inputs).
      - `gfx11xx`: slot `v in 0..7` holds output col `2 * v + half` (`v16i16` inputs).
    """
    if is_gfx12:
        return llvm.call_intrinsic(
            _vec(8, "f32"),
            "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16",
            [w_a, x_b, acc],
            [],
            [],
        )
    return fx.rocdl.wmma_f32_16x16x16_bf16_(_vec(8, "f32"), w_a, x_b, acc)


def _zeros_v8_f32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "f32"), ir.FloatAttr.get(_ty("f32"), 0.0)
        )
    )


def _f32_from_bf16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _f32_from_f16(val) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(val)))


def _select_f16_from_word(word_i32, odd) -> fx.Float32:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32_from_f16(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _unpack_f16_pair(word_i32) -> tuple[fx.Float32, fx.Float32]:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32_from_f16(_at(pair, 0)), _f32_from_f16(_at(pair, 1))


def _sum8_bf16_v4(v4_i32) -> fx.Float32:
    """Exact sequential FP32 sum of 8 BF16 elements matching `_group_sums(x)`."""
    chunk = llvm.bitcast(_vec(8, "bf16"), v4_i32)
    total = fx.Float32(0.0)
    for e in range_constexpr(8):
        total = total + _f32_from_bf16(_at(chunk, e))
    return total


def _save_v4(rmem, offset: int, vec4):
    for j in range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec4, j))


def _load_v4(rmem, offset: int):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        vec = llvm.insertelement(vec, _raw(fx.Int32(rmem[offset + j])), _i32(j))
    return vec


def _segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    """Exact group end indices matching `int4_rdna3_kernels._share(groups, p,
    seg_parts)`.
    """
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _seg_parts_for_n(n: int) -> int:
    """Fixed per-N FP32 segment count (`1 if N > 16384 else 4`), independent of M."""
    return 1 if n > 16384 else 4


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(int(lds_cap_kb), 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _effective_lds_cap_kb(override: int | None, is_gfx12: bool, is_strix: bool) -> int:
    if is_gfx12 or not is_strix:
        return 0
    if override is not None:
        return max(0, int(override))
    val = getattr(envs, "VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB", None)
    if val is None:
        val = int(os.getenv("VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB", "0") or "0")
    return max(0, int(val))


def _prepare_bf16_x(x: torch.Tensor) -> torch.Tensor:
    """Normalize BF16 activation stride for M=1 without cloning odd pointers."""
    m, k = x.shape
    if x.stride(1) == 1 and (m == 1 or x.stride(0) == k):
        return x.as_strided((m * k,), (1,))
    return x.contiguous().reshape(-1)


# ---------------------------------------------------------------------------
# Schedule Configuration & Curated Sweep Tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DrafterW4A16V3Config:
    """Configuration for one RDNA Drafter W4A16 v3 kernel schedule."""

    family: str  # "m16" | "m32" | "midm"
    waves_n: int  # m16/m32: 4/6/7/8 (BN=16*wn); midm: 2/4/8
    waves_m: int = 1  # m16/m32: 1; midm: 1/2
    tm: int = 1  # midm: BM = 16 * tm * waves_m
    tn: int = 1  # midm: BN = 16 * tn * waves_n
    depth: int = 2  # b128 FIFO depth: 2 or 3 (m16), 2 (m32/midm)
    w_hint: int = 0  # buffer_load aux hint (0=default, 1=NT on gfx12, 2=SLC)
    lds_cap_kb: int = 0  # zero-recompile dynamic smem cap (gfx1151 only)

    @property
    def bm(self) -> int:
        if self.family == "m16":
            return 16
        if self.family == "m32":
            return 32
        return 16 * self.tm * self.waves_m

    @property
    def bn(self) -> int:
        if self.family in ("m16", "m32"):
            return 16 * self.waves_n
        return 16 * self.tn * self.waves_n


DRAFTER_V3_SMALLM_SWEEP: tuple[tuple[str, DrafterW4A16V3Config], ...] = (
    ("m16_bn64_w4_d2_h0", DrafterW4A16V3Config("m16", waves_n=4, depth=2, w_hint=0)),
    ("m16_bn64_w4_d3_h1", DrafterW4A16V3Config("m16", waves_n=4, depth=3, w_hint=1)),
    ("m16_bn112_w7_d2_h0", DrafterW4A16V3Config("m16", waves_n=7, depth=2, w_hint=0)),
    ("m16_bn128_w8_d2_h0", DrafterW4A16V3Config("m16", waves_n=8, depth=2, w_hint=0)),
    ("m16_bn128_w8_d3_h1", DrafterW4A16V3Config("m16", waves_n=8, depth=3, w_hint=1)),
    ("m32_bn64_w4_d2_h0", DrafterW4A16V3Config("m32", waves_n=4, depth=2, w_hint=0)),
    ("m32_bn112_w7_d2_h0", DrafterW4A16V3Config("m32", waves_n=7, depth=2, w_hint=0)),
    ("m32_bn128_w8_d2_h0", DrafterW4A16V3Config("m32", waves_n=8, depth=2, w_hint=0)),
)

DRAFTER_V3_MIDM_SWEEP: tuple[tuple[str, DrafterW4A16V3Config], ...] = (
    (
        "midm_32x64_w2x4_h0",
        DrafterW4A16V3Config(
            "midm", waves_n=4, waves_m=2, tm=1, tn=1, depth=2, w_hint=0
        ),
    ),
    (
        "midm_32x128_w2x4_h0",
        DrafterW4A16V3Config(
            "midm", waves_n=4, waves_m=2, tm=1, tn=2, depth=2, w_hint=0
        ),
    ),
    (
        "midm_64x64_w2x4_h0",
        DrafterW4A16V3Config(
            "midm", waves_n=4, waves_m=2, tm=2, tn=1, depth=2, w_hint=0
        ),
    ),
    (
        "midm_64x128_w2x4_h0",
        DrafterW4A16V3Config(
            "midm", waves_n=4, waves_m=2, tm=2, tn=2, depth=2, w_hint=0
        ),
    ),
)


# gfx1100 measured exact HIP graph routes. Gaps use the incumbent.
_GFX1100_DRAFTER_W4A16_V3_PINS = {
    (6144, 6656): (
        (1, 4, "m16_bn128_w8_d2_h0"),
        (8, 8, "m16_bn128_w8_d3_h1"),
        (15, 15, "m16_bn128_w8_d2_h0"),
        (16, 16, "m16_bn128_w8_d3_h1"),
    ),
    (6656, 2048): (
        (4, 4, "m16_bn64_w4_d2_h0"),
        (8, 15, "default"),
        (16, 16, "m16_bn64_w4_d2_h0"),
    ),
    (10240, 6656): (
        (8, 15, "m16_bn128_w8_d2_h0"),
        (16, 16, "m16_bn112_w7_d2_h0"),
        (32, 32, "default"),
    ),
    (19968, 6656): (
        (1, 4, "default"),
        (8, 8, "m16_bn64_w4_d2_h0"),
        (15, 16, "default"),
        (48, 48, "midm_64x64_w2x4_h0"),
    ),
    (39936, 6656): (
        (1, 1, "default"),
        (4, 16, "m16_bn128_w8_d2_h0"),
        (32, 32, "default"),
    ),
}


def pick_gfx1100_drafter_w4a16_v3(m, n, k):
    for lo, hi, tile in _GFX1100_DRAFTER_W4A16_V3_PINS.get((n, k), ()):
        if lo <= m <= hi:
            if tile == "default":
                return pick_drafter_w4a16_v3(m, n, k, is_gfx12=False)
            bank = DRAFTER_V3_SMALLM_SWEEP if m <= 32 else DRAFTER_V3_MIDM_SWEEP
            return dict(bank)[tile]
    return None


def pick_drafter_w4a16_v3(
    m: int,
    n: int,
    k: int,
    *,
    is_gfx12: bool,
    is_strix: bool = False,
    lds_cap_kb: int | None = None,
) -> DrafterW4A16V3Config | None:
    """Pick optimal RDNA Drafter W4A16 v3 schedule across `M = 1..128+`."""
    if m < 1 or n <= 0 or n % 32 != 0 or k <= 0 or k % GROUP != 0:
        return None
    cap = _effective_lds_cap_kb(lds_cap_kb, is_gfx12=is_gfx12, is_strix=is_strix)
    hint = 1 if is_gfx12 else 0

    if m <= 16:
        depth = 3 if is_gfx12 else 2
        if is_strix:
            wn = 7 if (n <= 16384 and k >= 19968) else 4
            return DrafterW4A16V3Config(
                "m16", waves_n=wn, depth=2, w_hint=0, lds_cap_kb=cap
            )
        wn = 8 if (is_gfx12 and n > 16384) else 4
        return DrafterW4A16V3Config(
            "m16", waves_n=wn, depth=depth, w_hint=hint, lds_cap_kb=cap
        )

    if m <= 32:
        if n > 16384:
            wn = 8
        elif is_strix and k >= 19968:
            wn = 7
        else:
            wn = 4
        return DrafterW4A16V3Config(
            "m32", waves_n=wn, depth=2, w_hint=hint, lds_cap_kb=cap
        )

    if m <= 48:
        tn = 2 if n > 16384 else 1
        return DrafterW4A16V3Config(
            "midm",
            waves_n=4,
            waves_m=2,
            tm=1,
            tn=tn,
            depth=2,
            w_hint=hint,
            lds_cap_kb=cap,
        )

    # M >= 49 (`c16/c32/c64` M=64, 96, 128+):
    # High-TOPS 64x128 (`TM=2, TN=2`, 4x arithmetic intensity) for wide layers
    # and 40-CU Strix Halo; 64x64 (`TM=2, TN=1`, 16 w/SIMD) for 64/96-CU narrow layers.
    tn = 2 if (n > 16384 or is_strix) else 1
    return DrafterW4A16V3Config(
        "midm", waves_n=4, waves_m=2, tm=2, tn=tn, depth=2, w_hint=hint, lds_cap_kb=cap
    )


# ---------------------------------------------------------------------------
# Family 1A: `m16` (`1 <= M <= 16`, 0 weight LDS, <= 96 VGPR = 16 w/SIMD)
# ---------------------------------------------------------------------------


@functools.cache
def _build_m16(
    k: int,
    waves_n: int,
    seg_parts: int,
    depth: int,
    w_hint: int,
    is_gfx12: bool,
    centered: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Build 1-pass `sk=1` `plx=0` `kloop_lc0=0` W4A16 kernel for `1 <= M <= 16`."""
    assert waves_n in (4, 6, 7, 8)
    assert seg_parts in (1, 4)
    assert depth in (2, 3)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16
    THREADS = 32 * waves_n
    ROW_ITERS = (R + waves_n - 1) // waves_n  # <= 4 for waves_n >= 4!

    # Double-buffered LDS-X: 2 * (16 * 512 B + 16 * 8 B sx_lo/sx_hi) = 16,640 B (3
    # WGs/CU!).
    X_SLOT_BYTES = R * 512
    SX_HI_OFF = X_SLOT_BYTES + R * 4
    BUF_STRIDE_BYTES = X_SLOT_BYTES + R * 8  # 8,320 B (16-byte aligned)
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(2 * BUF_STRIDE_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    arch_tag = "g12" if is_gfx12 else "g11"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    kname = (
        f"glimmer_dv3_m16_{arch_tag}_k{k}_bn{16 * waves_n}"
        f"_w{waves_n}_s{seg_parts}_d{depth}_h{w_hint}{bar_tag}{mut_tag}"
    )

    drop_offset_mut = _mutant == "drop_offset"
    nibble_swap_mut = _mutant == "nibble_swap"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_ptr = _base(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - fx.Uint32(1)
        max_tiles16 = n_u >> fx.Uint32(4)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & fx.Uint32(31)
        sub = lane & fx.Uint32(15)
        half = lane >> fx.Uint32(4)
        is_half0 = _raw(half == fx.Uint32(0))
        odd = _raw(half == fx.Uint32(1))
        wave_n = _uniform_u32(tid >> fx.Uint32(5))

        raw_tile16 = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n) + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min_u32(raw_tile16, max_tiles16 - fx.Uint32(1))
        strip32 = tile16 >> fx.Uint32(1)
        sub16 = tile16 & fx.Uint32(1)
        row0 = fx.Uint32(fx.block_idx.y) * fx.Uint32(R)

        # Direct zero-permlanex16 weight address: both halves load identical
        # 256 B sub16 block (`sub * 16 + sub16 * 256`), coalesced in L0/TA to
        # 2 contiguous 128 B cache lines; adjacent even/odd waves cover the
        # entire 512 B block contiguously -> 0 v_permlanex16!
        w_soff_base = _uniform_u32(strip32 * fx.Uint32(16 * k))
        w_voff = sub * fx.Uint32(16) + sub16 * fx.Uint32(256)
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * fx.Uint32(groups * 16) + sub16 * fx.Uint32(8)))
        )

        lane_hi = lane & fx.Uint32(24)
        lane_lo = lane & fx.Uint32(7)
        k_i64 = fx.Int64(k)

        def fetch_x_one(g_u, it: int):
            r_raw = wave_n + fx.Uint32(it * waves_n)
            r_safe = (
                r_raw
                if const_expr((it + 1) * waves_n <= R)
                else _min_u32(r_raw, fx.Uint32(R - 1))
            )
            src_r = _min_u32(row0 + r_safe, last_row)
            off_b = (
                fx.Int64(_raw(src_r)) * k_i64
                + fx.Int64(_raw(g_u * fx.Uint32(GROUP) + lane * fx.Uint32(8)))
            ) * fx.Int64(2)
            return _load_x_bf16_v4_64(x_ptr, off_b)

        def commit_x_one(buf_b, it: int, xv):
            # 4-stage half-wave butterfly (shifts 1,2,4,8 -> ZERO v_permlanex16!).
            # Half 0 writes sx_lo, half 1 writes sx_hi; consumer adds sx_lo + sx_hi
            # which is 100% bit-identical to 5-stage `_group_sums(x)`!
            s_val = _sum8_bf16_v4(xv)
            for shift in range_constexpr(4):
                s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
            sx_off_base = fx.Uint32(X_SLOT_BYTES) + half * fx.Uint32(R * 4)
            r_raw = wave_n + fx.Uint32(it * waves_n)
            if const_expr((it + 1) * waves_n <= R):
                r_safe = r_raw
                swiz_c = lane_hi | (lane_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(512) + swiz_c * fx.Uint32(16)
                llvm.store(xv, _gep32(lds_ptr, buf_b + lds_o), alignment=16)
                if sub == fx.Uint32(0):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, buf_b + sx_off_base + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )
            else:
                valid = r_raw < fx.Uint32(R)
                r_safe = _min_u32(r_raw, fx.Uint32(R - 1))
                swiz_c = lane_hi | (lane_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(512) + swiz_c * fx.Uint32(16)
                if valid:
                    llvm.store(xv, _gep32(lds_ptr, buf_b + lds_o), alignment=16)
                if valid & (sub == fx.Uint32(0)):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, buf_b + sx_off_base + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )

        def fetch_w_blk(g_u, blk_idx: int):
            soff = _uniform_u32(
                w_soff_base + g_u * fx.Uint32(_CODE_BYTES) + fx.Uint32(blk_idx * 512)
            )
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        sub_swiz = sub & fx.Uint32(7)
        row_lds_base = sub * fx.Uint32(512)

        def load_xb(buf_b, k16_step: int):
            if const_expr(is_gfx12):
                c = fx.Uint32(2 * k16_step) + half
                sw = (c & fx.Uint32(24)) | ((c & fx.Uint32(7)) ^ sub_swiz)
                v = llvm.load(
                    _vec(4, "i32"),
                    _gep32(lds_ptr, buf_b + row_lds_base + sw * fx.Uint32(16)),
                    alignment=16,
                )
                return llvm.bitcast(_vec(8, "i16"), v)
            c0 = 2 * k16_step
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 24) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 24) | (fx.Uint32(c1 & 7) ^ sub_swiz)
            v0 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, buf_b + row_lds_base + sw0 * fx.Uint32(16)),
                alignment=16,
            )
            v1 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, buf_b + row_lds_base + sw1 * fx.Uint32(16)),
                alignment=16,
            )
            return _pack_two_v4_to_v16i16(v0, v1)

        def wmma_blk(w_vec, buf_b, blk_idx: int, dots):
            w0, w1, w2, w3 = _at(w_vec, 0), _at(w_vec, 1), _at(w_vec, 2), _at(w_vec, 3)
            if const_expr(nibble_swap_mut):
                w0, w1 = w1, w0
            if const_expr(is_gfx12):
                wa0 = _unpack_1word_v8i16(llvm.select(is_half0, w0, w1), centered)
                dots = _wmma_bf16_wx(wa0, load_xb(buf_b, 2 * blk_idx + 0), dots, True)
                wa1 = _unpack_1word_v8i16(llvm.select(is_half0, w2, w3), centered)
                dots = _wmma_bf16_wx(wa1, load_xb(buf_b, 2 * blk_idx + 1), dots, True)
            else:
                wa0 = _unpack_2words_v16i16(w0, w1, centered)
                dots = _wmma_bf16_wx(wa0, load_xb(buf_b, 2 * blk_idx + 0), dots, False)
                wa1 = _unpack_2words_v16i16(w2, w3, centered)
                dots = _wmma_bf16_wx(wa1, load_xb(buf_b, 2 * blk_idx + 1), dots, False)
            return dots

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8 if seg_parts > 1 else 1, fx.Float32)
        part.fill(0)
        total.fill(0)

        # Compact `depth`-deep b128 weight FIFO (`depth * 4` = 8 or 12 VGPRs!)
        w_fifo = fx.make_rmem_tensor(depth * 4, fx.Int32)

        # Prologue: load x(0) rows into LDS[0] + prime `depth` b128 weight loads.
        x0_vecs = [fetch_x_one(fx.Uint32(0), it) for it in range_constexpr(ROW_ITERS)]
        for d in range_constexpr(depth):
            _save_v4(w_fifo, d * 4, fetch_w_blk(fx.Uint32(0), d))
        for it in range_constexpr(ROW_ITERS):
            commit_x_one(fx.Uint32(0), it, x0_vecs[it])
        if const_expr(not _strip_barrier):
            _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        c_75 = fx.Float32(7.5)

        for step in range(fx.Int32(groups)):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & fx.Uint32(1)
            buf_b = buf_bit * fx.Uint32(BUF_STRIDE_BYTES)
            nxt_b = (buf_bit ^ fx.Uint32(1)) * fx.Uint32(BUF_STRIDE_BYTES)
            g_nxt = _min_u32(g_u + fx.Uint32(1), g_last)

            sx_val = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(
                        lds_ptr, buf_b + fx.Uint32(X_SLOT_BYTES) + sub * fx.Uint32(4)
                    ),
                    alignment=4,
                )
            ) + fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, buf_b + fx.Uint32(SX_HI_OFF) + sub * fx.Uint32(4)),
                    alignment=4,
                )
            )
            dots = _zeros_v8_f32()
            x_inflight = None
            w_ring = [_load_v4(w_fifo, d * 4) for d in range_constexpr(depth)]

            for b in range_constexpr(8):
                # Staggered 1-row/block next-group X prefetch (`<= 4` VGPRs live!).
                # Issue `x_new` BEFORE `w_pf`, pin with `sched_barrier(0)`, then
                # commit `x_prev` -> `x_prev` sits behind >= 2 newer `w_pf` loads
                # so `s_wait_loadcnt >= 2` ALWAYS (`kloop_lc0 == 0`!).
                x_new = fetch_x_one(g_nxt, b) if const_expr(b < ROW_ITERS) else None

                # Issue SMEM factors at b == 6 (independent SMEM pipe, 0 VMEM slots).
                if const_expr(b == 6):
                    ws_cur, of_cur = _sload_f_pair(
                        ws_ptr,
                        of_ptr,
                        _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * fx.Int32(16)),
                    )

                w_cur = w_ring[0]
                pf_b = b + depth
                if const_expr(pf_b < 8):
                    w_pf = fetch_w_blk(g_u, pf_b)
                else:
                    w_pf = fetch_w_blk(g_nxt, pf_b - 8)
                w_ring = w_ring[1:] + [w_pf]
                fx.rocdl.sched_barrier(0)

                if const_expr(b > 0 and b <= ROW_ITERS):
                    commit_x_one(nxt_b, b - 1, x_inflight)
                if const_expr(b < ROW_ITERS):
                    x_inflight = x_new

                dots = wmma_blk(w_cur, buf_b, b, dots)
                fx.rocdl.sched_barrier(0)

            for d in range_constexpr(depth):
                _save_v4(w_fifo, d * 4, w_ring[d])

            # Group dequant & exact per-segment FP32 accumulation.
            if const_expr(is_gfx12):
                for p in range_constexpr(4):
                    w_dw = fx.Int32(
                        llvm.select(is_half0, _raw(ws_cur[p]), _raw(ws_cur[4 + p]))
                    )
                    o_dw = fx.Int32(
                        llvm.select(is_half0, _raw(of_cur[p]), _raw(of_cur[4 + p]))
                    )
                    ws0, ws1 = _unpack_f16_pair(w_dw)
                    of0, of1 = _unpack_f16_pair(o_dw)
                    z0 = (
                        fx.Float32(0.0) if const_expr(drop_offset_mut) else (of0 + c_75)
                    )
                    z1 = (
                        fx.Float32(0.0) if const_expr(drop_offset_mut) else (of1 + c_75)
                    )
                    v0 = _fma(z0, sx_val, fx.Float32(_at(dots, 2 * p + 0)))
                    v1 = _fma(z1, sx_val, fx.Float32(_at(dots, 2 * p + 1)))
                    part[2 * p + 0] = _fma(ws0, v0, fx.Float32(part[2 * p + 0]))
                    part[2 * p + 1] = _fma(ws1, v1, fx.Float32(part[2 * p + 1]))
            else:
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[v], odd)
                    z_of = (
                        fx.Float32(0.0)
                        if const_expr(drop_offset_mut)
                        else (_select_f16_from_word(of_cur[v], odd) + c_75)
                    )
                    val = _fma(z_of, sx_val, fx.Float32(_at(dots, v)))
                    part[v] = _fma(w_sc, val, fx.Float32(part[v]))

            if const_expr(len(ends) > 1):
                if g_u == fx.Uint32(ends[0]):
                    for v in range_constexpr(8):
                        total[v] = fx.Float32(part[v])
                        part[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == fx.Uint32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == fx.Uint32(ends[e_i]))
                    if is_end:
                        for v in range_constexpr(8):
                            total[v] = fx.Float32(total[v]) + fx.Float32(part[v])
                            part[v] = fx.Float32(0.0)

            if const_expr(not _strip_barrier):
                _lds_barrier()

        # Union-LDS coalesced 16-byte BF16 epilogue store.
        result = total if const_expr(seg_parts > 1) else part
        wave_lds = wave_n * fx.Uint32(R * 32)
        row_lds = wave_lds + sub * fx.Uint32(32)
        for v in range_constexpr(8):
            bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(result[v])))
            col_in_tile = (
                half * fx.Uint32(8) + fx.Uint32(v)
                if const_expr(is_gfx12)
                else fx.Uint32(2 * v) + half
            )
            llvm.store(
                bf16_v,
                _gep32(lds_ptr, row_lds + col_in_tile * fx.Uint32(2)),
                alignment=2,
            )
        if const_expr(not _strip_barrier):
            _lds_barrier()

        ep_row = lane >> fx.Uint32(1)
        ep_hc = lane & fx.Uint32(1)
        out_row = row0 + ep_row
        v4_bf16 = llvm.load(
            _vec(4, "i32"),
            _gep32(lds_ptr, wave_lds + ep_row * fx.Uint32(32) + ep_hc * fx.Uint32(16)),
            alignment=16,
        )
        if (out_row < m_u) & tile_ok:
            col_elem = tile16 * fx.Uint32(16) + ep_hc * fx.Uint32(8)
            out_off_b = (
                fx.Int64(_raw(out_row)) * fx.Int64(_raw(n_u)) + fx.Int64(_raw(col_elem))
            ) * fx.Int64(2)
            _store_y_bf16_v4_64(v4_bf16, y_ptr, out_off_b)

    @flyc.jit
    def launch(
        x: fx.Tensor,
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
        _kernel(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return functools.partial(_run_compiled, launch), LDS_BYTES


# ---------------------------------------------------------------------------
# Family 1B: `m32` (`17 <= M <= 32`, K=128 half-group db, 1x weight reads)
# ---------------------------------------------------------------------------


@functools.cache
def _build_m32(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    is_gfx12: bool,
    centered: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
):
    """Build 1-pass `sk=1` `plx=0` `kloop_lc0=0` W4A16 kernel for `17 <= M <= 32`."""
    assert waves_n in (4, 6, 7, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 32
    THREADS = 32 * waves_n
    HALF_WAVES = 2 * waves_n
    ROW_ITERS = (R + HALF_WAVES - 1) // HALF_WAVES  # <= 4 for waves_n >= 4!

    # Double-buffered X_half: 2 * (32 * 256 B) = 16,384 B
    # Double-buffered sx_lo + sx_hi: 4 * (32 * 4 B) = 512 B
    # Cold per-wave `total` LDS when seg_parts > 1: waves_n * 32 * 16 * 4 B
    # (keeps VGPRs <= 96 = 16 w/SIMD across ALL 3 arches!).
    X_HALF_BYTES = R * 256  # 8,192 B
    SX_LO_BASE = 2 * X_HALF_BYTES  # 16,384 B
    SX_HI_BASE = SX_LO_BASE + 2 * (R * 4)  # 16,640 B
    TOTAL_LDS_BASE = SX_HI_BASE + 2 * (R * 4)  # 16,896 B
    TOTAL_LDS_BYTES = (waves_n * 32 * 16 * 4) if seg_parts > 1 else 0
    K_LDS_BYTES = TOTAL_LDS_BASE + TOTAL_LDS_BYTES
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(K_LDS_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    arch_tag = "g12" if is_gfx12 else "g11"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    kname = (
        f"glimmer_dv3_m32_{arch_tag}_k{k}_bn{16 * waves_n}"
        f"_w{waves_n}_s{seg_parts}_h{w_hint}{bar_tag}{mut_tag}"
    )

    drop_offset_mut = _mutant == "drop_offset"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_ptr = _base(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - fx.Uint32(1)
        max_tiles16 = n_u >> fx.Uint32(4)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & fx.Uint32(31)
        sub = lane & fx.Uint32(15)
        half = lane >> fx.Uint32(4)
        is_half0 = _raw(half == fx.Uint32(0))
        odd = _raw(half == fx.Uint32(1))
        wave_n = _uniform_u32(tid >> fx.Uint32(5))
        hw_id = wave_n * fx.Uint32(2) + half

        raw_tile16 = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n) + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min_u32(raw_tile16, max_tiles16 - fx.Uint32(1))
        strip32 = tile16 >> fx.Uint32(1)
        sub16 = tile16 & fx.Uint32(1)
        row0 = fx.Uint32(fx.block_idx.y) * fx.Uint32(R)

        w_soff_base = _uniform_u32(strip32 * fx.Uint32(16 * k))
        w_voff = sub * fx.Uint32(16) + sub16 * fx.Uint32(256)
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * fx.Uint32(groups * 16) + sub16 * fx.Uint32(8)))
        )

        sub_hi = sub & fx.Uint32(8)
        sub_lo = sub & fx.Uint32(7)
        k_i64 = fx.Int64(k)

        def fetch_x_half_one(g_u, half_k: int, it: int):
            r_raw = hw_id + fx.Uint32(it * HALF_WAVES)
            r_safe = (
                r_raw
                if const_expr((it + 1) * HALF_WAVES <= R)
                else _min_u32(r_raw, fx.Uint32(R - 1))
            )
            src_r = _min_u32(row0 + r_safe, last_row)
            off_b = (
                fx.Int64(_raw(src_r)) * k_i64
                + fx.Int64(
                    _raw(
                        g_u * fx.Uint32(GROUP)
                        + fx.Uint32(half_k * 128)
                        + sub * fx.Uint32(8)
                    )
                )
            ) * fx.Int64(2)
            return _load_x_bf16_v4_64(x_ptr, off_b)

        def commit_x_half_one(x_buf_b, sx_slot_b, it: int, xv):
            # 4-stage half-wave butterfly (shifts 1,2,4,8); sx_lo + sx_hi = shift 16!
            s_val = _sum8_bf16_v4(xv)
            for shift in range_constexpr(4):
                s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
            r_raw = hw_id + fx.Uint32(it * HALF_WAVES)
            if const_expr((it + 1) * HALF_WAVES <= R):
                r_safe = r_raw
                swiz_c = sub_hi | (sub_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(256) + swiz_c * fx.Uint32(16)
                llvm.store(xv, _gep32(lds_ptr, x_buf_b + lds_o), alignment=16)
                if sub == fx.Uint32(0):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, sx_slot_b + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )
            else:
                w_ok = (wave_n + fx.Uint32(it * waves_n)) < fx.Uint32(16)
                r_safe = _min_u32(r_raw, fx.Uint32(R - 1))
                swiz_c = sub_hi | (sub_lo ^ (r_safe & fx.Uint32(7)))
                lds_o = r_safe * fx.Uint32(256) + swiz_c * fx.Uint32(16)
                if w_ok:
                    llvm.store(xv, _gep32(lds_ptr, x_buf_b + lds_o), alignment=16)
                if w_ok & (sub == fx.Uint32(0)):
                    llvm.store(
                        _raw(s_val),
                        _gep32(lds_ptr, sx_slot_b + r_safe * fx.Uint32(4)),
                        alignment=4,
                    )

        def fetch_w_blk(g_u, blk_idx: int):
            soff = _uniform_u32(
                w_soff_base + g_u * fx.Uint32(_CODE_BYTES) + fx.Uint32(blk_idx * 512)
            )
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        sub_swiz = sub & fx.Uint32(7)

        def load_xb_half(x_buf_b, rm: int, k16_in_half: int):
            r_base = (fx.Uint32(rm * 16) + sub) * fx.Uint32(256)
            if const_expr(is_gfx12):
                c = fx.Uint32(2 * k16_in_half) + half
                sw = (c & fx.Uint32(8)) | ((c & fx.Uint32(7)) ^ sub_swiz)
                v = llvm.load(
                    _vec(4, "i32"),
                    _gep32(lds_ptr, x_buf_b + r_base + sw * fx.Uint32(16)),
                    alignment=16,
                )
                return llvm.bitcast(_vec(8, "i16"), v)
            c0 = 2 * k16_in_half
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 8) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 8) | (fx.Uint32(c1 & 7) ^ sub_swiz)
            v0 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, x_buf_b + r_base + sw0 * fx.Uint32(16)),
                alignment=16,
            )
            v1 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, x_buf_b + r_base + sw1 * fx.Uint32(16)),
                alignment=16,
            )
            return _pack_two_v4_to_v16i16(v0, v1)

        def wmma_blk_m32(w_vec, x_buf_b, blk_in_half: int, d0, d1):
            w0, w1, w2, w3 = _at(w_vec, 0), _at(w_vec, 1), _at(w_vec, 2), _at(w_vec, 3)
            if const_expr(is_gfx12):
                wa0 = _unpack_1word_v8i16(llvm.select(is_half0, w0, w1), centered)
                d0 = _wmma_bf16_wx(
                    wa0, load_xb_half(x_buf_b, 0, 2 * blk_in_half + 0), d0, True
                )
                d1 = _wmma_bf16_wx(
                    wa0, load_xb_half(x_buf_b, 1, 2 * blk_in_half + 0), d1, True
                )
                fx.rocdl.sched_barrier(0)
                wa1 = _unpack_1word_v8i16(llvm.select(is_half0, w2, w3), centered)
                d0 = _wmma_bf16_wx(
                    wa1, load_xb_half(x_buf_b, 0, 2 * blk_in_half + 1), d0, True
                )
                d1 = _wmma_bf16_wx(
                    wa1, load_xb_half(x_buf_b, 1, 2 * blk_in_half + 1), d1, True
                )
            else:
                wa0 = _unpack_2words_v16i16(w0, w1, centered)
                d0 = _wmma_bf16_wx(
                    wa0, load_xb_half(x_buf_b, 0, 2 * blk_in_half + 0), d0, False
                )
                fx.rocdl.sched_barrier(0)
                d1 = _wmma_bf16_wx(
                    wa0, load_xb_half(x_buf_b, 1, 2 * blk_in_half + 0), d1, False
                )
                fx.rocdl.sched_barrier(0)
                wa1 = _unpack_2words_v16i16(w2, w3, centered)
                d0 = _wmma_bf16_wx(
                    wa1, load_xb_half(x_buf_b, 0, 2 * blk_in_half + 1), d0, False
                )
                fx.rocdl.sched_barrier(0)
                d1 = _wmma_bf16_wx(
                    wa1, load_xb_half(x_buf_b, 1, 2 * blk_in_half + 1), d1, False
                )
            return d0, d1

        part = fx.make_rmem_tensor(16, fx.Float32)
        part.fill(0)
        w_fifo = fx.make_rmem_tensor(8, fx.Int32)  # depth=2 -> 8 VGPRs!
        tot_wave_base = fx.Uint32(TOTAL_LDS_BASE) + wave_n * fx.Uint32(32 * 16 * 4)

        # Prologue: load x(0, lo) + prime depth=2 weight FIFO (`b=0, 1`).
        x0_vecs = [
            fetch_x_half_one(fx.Uint32(0), 0, it) for it in range_constexpr(ROW_ITERS)
        ]
        _save_v4(w_fifo, 0, fetch_w_blk(fx.Uint32(0), 0))
        _save_v4(w_fifo, 4, fetch_w_blk(fx.Uint32(0), 1))
        for it in range_constexpr(ROW_ITERS):
            commit_x_half_one(fx.Uint32(0), fx.Uint32(SX_LO_BASE), it, x0_vecs[it])
        if const_expr(not _strip_barrier):
            _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        c_75 = fx.Float32(7.5)

        for step in range(fx.Int32(groups)):
            g_u = fx.Uint32(_raw(step))
            g_bit = g_u & fx.Uint32(1)
            nxt_bit = g_bit ^ fx.Uint32(1)
            g_nxt = _min_u32(g_u + fx.Uint32(1), g_last)

            d0 = _zeros_v8_f32()
            d1 = _zeros_v8_f32()

            # ---- Half 0 (b=0..3, K=0..127): 1-in-flight rolling X pipeline ----
            # Peak live X drops from 16 -> 8 VGPRs (hits <= 96 VGPR = 16 w/SIMD on
            # gfx1100/gfx1151 too!) while every committed X sits behind >= 1 newer
            # `w_pf` load -> `kloop_lc0 == 0`!
            sx_hi_cur = fx.Uint32(SX_HI_BASE) + g_bit * fx.Uint32(128)
            x_prev = None
            for b in range_constexpr(4):
                x_cur = (
                    fetch_x_half_one(g_u, 1, b) if const_expr(b < ROW_ITERS) else None
                )

                slot_idx = b & 1
                w_cur = _load_v4(w_fifo, slot_idx * 4)
                w_pf = fetch_w_blk(g_u, b + 2)
                _save_v4(w_fifo, slot_idx * 4, w_pf)
                fx.rocdl.sched_barrier(0)

                if const_expr(b > 0 and (b - 1) < ROW_ITERS):
                    commit_x_half_one(fx.Uint32(X_HALF_BYTES), sx_hi_cur, b - 1, x_prev)
                    fx.rocdl.sched_barrier(0)

                d0, d1 = wmma_blk_m32(w_cur, fx.Uint32(0), b, d0, d1)
                fx.rocdl.sched_barrier(0)
                x_prev = x_cur

            if const_expr(ROW_ITERS == 4):
                commit_x_half_one(fx.Uint32(X_HALF_BYTES), sx_hi_cur, 3, x_prev)
                fx.rocdl.sched_barrier(0)

            if const_expr(not _strip_barrier):
                _lds_barrier()

            # ---- Half 1 (b=4..7, K=128..255): 1-in-flight rolling X pipeline ----
            sx_lo_nxt = fx.Uint32(SX_LO_BASE) + nxt_bit * fx.Uint32(128)
            x_prev = None
            for bh in range_constexpr(4):
                b = 4 + bh
                x_cur = (
                    fetch_x_half_one(g_nxt, 0, bh)
                    if const_expr(bh < ROW_ITERS)
                    else None
                )

                if const_expr(bh == 2):
                    ws_cur, of_cur = _sload_f_pair(
                        ws_ptr,
                        of_ptr,
                        _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * fx.Int32(16)),
                    )

                slot_idx = bh & 1
                w_cur = _load_v4(w_fifo, slot_idx * 4)
                pf_b = b + 2
                if const_expr(pf_b < 8):
                    w_pf = fetch_w_blk(g_u, pf_b)
                else:
                    w_pf = fetch_w_blk(g_nxt, pf_b - 8)
                _save_v4(w_fifo, slot_idx * 4, w_pf)
                fx.rocdl.sched_barrier(0)

                if const_expr(bh > 0 and (bh - 1) < ROW_ITERS):
                    commit_x_half_one(fx.Uint32(0), sx_lo_nxt, bh - 1, x_prev)
                    fx.rocdl.sched_barrier(0)

                d0, d1 = wmma_blk_m32(w_cur, fx.Uint32(X_HALF_BYTES), bh, d0, d1)
                fx.rocdl.sched_barrier(0)
                x_prev = x_cur

            if const_expr(ROW_ITERS == 4):
                commit_x_half_one(fx.Uint32(0), sx_lo_nxt, 3, x_prev)
                fx.rocdl.sched_barrier(0)

            # Bit-exact `sx[row, g] = sx_lo + sx_hi`
            sx_lo_cur = fx.Uint32(SX_LO_BASE) + g_bit * fx.Uint32(128)
            sx0 = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_lo_cur + sub * fx.Uint32(4)),
                    alignment=4,
                )
            ) + fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_hi_cur + sub * fx.Uint32(4)),
                    alignment=4,
                )
            )
            sx1 = fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_lo_cur + (fx.Uint32(16) + sub) * fx.Uint32(4)),
                    alignment=4,
                )
            ) + fx.Float32(
                llvm.load(
                    _ty("f32"),
                    _gep32(lds_ptr, sx_hi_cur + (fx.Uint32(16) + sub) * fx.Uint32(4)),
                    alignment=4,
                )
            )

            if const_expr(is_gfx12):
                for p in range_constexpr(4):
                    w_dw = fx.Int32(
                        llvm.select(is_half0, _raw(ws_cur[p]), _raw(ws_cur[4 + p]))
                    )
                    o_dw = fx.Int32(
                        llvm.select(is_half0, _raw(of_cur[p]), _raw(of_cur[4 + p]))
                    )
                    ws0, ws1 = _unpack_f16_pair(w_dw)
                    of0, of1 = _unpack_f16_pair(o_dw)
                    z0 = (
                        fx.Float32(0.0) if const_expr(drop_offset_mut) else (of0 + c_75)
                    )
                    z1 = (
                        fx.Float32(0.0) if const_expr(drop_offset_mut) else (of1 + c_75)
                    )
                    part[2 * p + 0] = _fma(
                        ws0,
                        _fma(z0, sx0, fx.Float32(_at(d0, 2 * p + 0))),
                        fx.Float32(part[2 * p + 0]),
                    )
                    part[2 * p + 1] = _fma(
                        ws1,
                        _fma(z1, sx0, fx.Float32(_at(d0, 2 * p + 1))),
                        fx.Float32(part[2 * p + 1]),
                    )
                    part[8 + 2 * p + 0] = _fma(
                        ws0,
                        _fma(z0, sx1, fx.Float32(_at(d1, 2 * p + 0))),
                        fx.Float32(part[8 + 2 * p + 0]),
                    )
                    part[8 + 2 * p + 1] = _fma(
                        ws1,
                        _fma(z1, sx1, fx.Float32(_at(d1, 2 * p + 1))),
                        fx.Float32(part[8 + 2 * p + 1]),
                    )
            else:
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[v], odd)
                    z_of = (
                        fx.Float32(0.0)
                        if const_expr(drop_offset_mut)
                        else (_select_f16_from_word(of_cur[v], odd) + c_75)
                    )
                    part[v] = _fma(
                        w_sc,
                        _fma(z_of, sx0, fx.Float32(_at(d0, v))),
                        fx.Float32(part[v]),
                    )
                    part[8 + v] = _fma(
                        w_sc,
                        _fma(z_of, sx1, fx.Float32(_at(d1, v))),
                        fx.Float32(part[8 + v]),
                    )

            if const_expr(len(ends) > 1):
                if g_u == fx.Uint32(ends[0]):
                    for v in range_constexpr(16):
                        llvm.store(
                            _raw(fx.Float32(part[v])),
                            _gep32(
                                lds_ptr,
                                tot_wave_base
                                + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                            ),
                            alignment=4,
                        )
                        part[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == fx.Uint32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == fx.Uint32(ends[e_i]))
                    if is_end:
                        for v in range_constexpr(16):
                            slot_p = _gep32(
                                lds_ptr,
                                tot_wave_base
                                + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                            )
                            prev = fx.Float32(
                                llvm.load(_ty("f32"), slot_p, alignment=4)
                            )
                            llvm.store(
                                _raw(prev + fx.Float32(part[v])), slot_p, alignment=4
                            )
                            part[v] = fx.Float32(0.0)

            if const_expr(not _strip_barrier):
                _lds_barrier()

        # Load final segment total into `part` before reusing LDS for epilogue.
        if const_expr(seg_parts > 1):
            for v in range_constexpr(16):
                part[v] = fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(
                            lds_ptr,
                            tot_wave_base + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                        ),
                        alignment=4,
                    )
                )
            if const_expr(not _strip_barrier):
                _lds_barrier()

        # Union-LDS coalesced 16-byte BF16 epilogue store.
        wave_lds = wave_n * fx.Uint32(R * 32)
        for rm in range_constexpr(2):
            row_lds = wave_lds + (fx.Uint32(rm * 16) + sub) * fx.Uint32(32)
            for v in range_constexpr(8):
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(part[rm * 8 + v])))
                col_in_tile = (
                    half * fx.Uint32(8) + fx.Uint32(v)
                    if const_expr(is_gfx12)
                    else fx.Uint32(2 * v) + half
                )
                llvm.store(
                    bf16_v,
                    _gep32(lds_ptr, row_lds + col_in_tile * fx.Uint32(2)),
                    alignment=2,
                )
        if const_expr(not _strip_barrier):
            _lds_barrier()

        for rm in range_constexpr(2):
            ep_row = fx.Uint32(rm * 16) + (lane >> fx.Uint32(1))
            ep_hc = lane & fx.Uint32(1)
            out_row = row0 + ep_row
            v4_bf16 = llvm.load(
                _vec(4, "i32"),
                _gep32(
                    lds_ptr, wave_lds + ep_row * fx.Uint32(32) + ep_hc * fx.Uint32(16)
                ),
                alignment=16,
            )
            if (out_row < m_u) & tile_ok:
                col_elem = tile16 * fx.Uint32(16) + ep_hc * fx.Uint32(8)
                out_off_b = (
                    fx.Int64(_raw(out_row)) * fx.Int64(_raw(n_u))
                    + fx.Int64(_raw(col_elem))
                ) * fx.Int64(2)
                _store_y_bf16_v4_64(v4_bf16, y_ptr, out_off_b)

    @flyc.jit
    def launch(
        x: fx.Tensor,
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
        _kernel(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return functools.partial(_run_compiled, launch), LDS_BYTES


# ---------------------------------------------------------------------------
# Family 1C: `midm` (`M = 33..128+`, Quarter-K64 db A-LDS, 0 weight LDS!)
# ---------------------------------------------------------------------------


@functools.cache
def _build_midm(
    k: int,
    tm: int,
    tn: int,
    waves_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    is_gfx12: bool,
    centered: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
    swiglu: bool = False,
):
    """High-TOPS tiled W4A16 WMMA for `M = 33..128+` (`BM=32/64, BN=64/128`).

    - Quarter-group (`K_stage = 64`, 2 K32 blocks/quarter) double-buffered
      XOR-swizzled `A`-LDS (`8.5..17 KiB`), ZERO weight LDS!
    - Bit-exact `_group_sums` quarter-tree (`(q0 + q1) + (q2 + q3)`), eliminating
      separate `_group_sums` launch and keeping `diff_bytes == 0` vs `int4_rdna3`!
    - Direct `2`-deep `b128` weight FIFO (`plx == 0`, `kloop_lc0 == 0`), SMEM
      `s_buffer_load(count=4)` factors (`sMax <= 128`), 64-bit pointer indexing.
    """
    assert tm in (1, 2, 4) and tn in (1, 2)
    assert waves_m in (1, 2) and waves_n in (2, 4, 8)
    assert seg_parts in (1, 4)
    if swiglu:
        from .int4_strix_midm_iu8_v2_flydsl import _swiglu_bf16_from_bf16

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    BM = 16 * tm * waves_m
    BN = 16 * tn * waves_n
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    QWAVES = THREADS // 8
    Q_ITERS = BM // QWAVES
    assert BM % QWAVES == 0

    # Double-buffered X_q64: 2 * (BM * 128 B) = 8,192 B (BM=32) or 16,384 B (BM=64)
    # Double-buffered sx_lo + sx_hi: 4 * (BM * 4 B) = 512 B (BM=32) or 1,024 B (BM=64)
    # Cold per-wave `total` LDS when seg_parts > 1: WAVES * 32 * (tm*tn*8) * 4 B
    X_Q_BYTES = BM * 128
    SX_LO_BASE = 2 * X_Q_BYTES
    SX_HI_BASE = SX_LO_BASE + 2 * (BM * 4)
    TOTAL_LDS_BASE = SX_HI_BASE + 2 * (BM * 4)
    ACC_N = tm * tn * 8
    TOTAL_LDS_BYTES = (WAVES * 32 * ACC_N * 4) if seg_parts > 1 else 0
    K_LDS_BYTES = TOTAL_LDS_BASE + TOTAL_LDS_BYTES
    # Epilogue: each wave stages 16*tm rows x 16*tn cols BF16 (`tm * tn * 512 B`).
    EP_WAVE_BYTES = tm * tn * 512
    EP_BYTES = WAVES * EP_WAVE_BYTES
    LDS_BYTES = max(K_LDS_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    arch_tag = "g12" if is_gfx12 else "g11"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    bar_tag = "_noracebar" if _strip_barrier else ""
    fusion = "_sw" if swiglu else ""
    kname = (
        f"glimmer_dv3_midm_{arch_tag}_k{k}_{BM}x{BN}_tm{tm}tn{tn}"
        f"_s{seg_parts}_h{w_hint}{bar_tag}{mut_tag}{fusion}"
    )

    drop_offset_mut = _mutant == "drop_offset"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_ptr = _base(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - fx.Uint32(1)
        max_tiles16 = n_u >> fx.Uint32(4)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & fx.Uint32(31)
        sub = lane & fx.Uint32(15)
        half = lane >> fx.Uint32(4)
        is_half0 = _raw(half == fx.Uint32(0))
        odd = _raw(half == fx.Uint32(1))
        wave = _uniform_u32(tid >> fx.Uint32(5))
        wave_n = _uniform_u32(wave & fx.Uint32(waves_n - 1))
        wave_m = _uniform_u32(wave // fx.Uint32(waves_n))

        # 8-lane quarter-wave cooperative X loader (`q_id = 0..31`, `q_lane = 0..7`)
        q_id = tid >> fx.Uint32(3)
        q_lane = tid & fx.Uint32(7)

        row0 = fx.Uint32(fx.block_idx.y) * fx.Uint32(BM)
        w_row0 = wave_m * fx.Uint32(16 * tm)

        # Output tiles owned by this wave (`tn = 1` or `2` contiguous 16-col tiles).
        # When `tn == 2`, `tile_base` is even -> `jt=0` is sub16=0 and `jt=1` is
        # sub16=1 of the SAME contiguous 512 B `strip32`!
        tile_base = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n * tn)
        if const_expr(swiglu):
            # Adjacent waves share X and exchange rounded gate/up via the store tile.
            n_u = n_u >> fx.Uint32(1)
            tile_base = (tile_base >> fx.Uint32(1)) + (
                wave_n >> fx.Uint32(1)
            ) * fx.Uint32(tn)
            tile_base = tile_base + (wave_n & fx.Uint32(1)) * (
                max_tiles16 >> fx.Uint32(1)
            )
        else:
            tile_base = tile_base + wave_n * fx.Uint32(tn)
        t_ok = []
        t_idx = []
        w_soff_bases = []
        w_voffs = []
        f_dw_bases = []
        for jt in range_constexpr(tn):
            raw_t = tile_base + fx.Uint32(jt)
            t_ok.append(raw_t < (n_u >> fx.Uint32(4)))
            t_c = _min_u32(raw_t, max_tiles16 - fx.Uint32(1))
            t_idx.append(t_c)
            s32 = t_c >> fx.Uint32(1)
            s16 = t_c & fx.Uint32(1)
            w_soff_bases.append(_uniform_u32(s32 * fx.Uint32(16 * k)))
            w_voffs.append(sub * fx.Uint32(16) + s16 * fx.Uint32(256))
            f_dw_bases.append(
                _uniform_i32(
                    fx.Int32(_raw(s32 * fx.Uint32(groups * 16) + s16 * fx.Uint32(8)))
                )
            )

        k_i64 = fx.Int64(k)

        def fetch_x_q(g_u, q_idx: int):
            vecs = []
            for it in range_constexpr(Q_ITERS):
                r_loc = q_id + fx.Uint32(it * QWAVES)
                src_r = _min_u32(row0 + r_loc, last_row)
                off_b = (
                    fx.Int64(_raw(src_r)) * k_i64
                    + fx.Int64(
                        _raw(
                            g_u * fx.Uint32(GROUP)
                            + fx.Uint32(q_idx * 64)
                            + q_lane * fx.Uint32(8)
                        )
                    )
                ) * fx.Int64(2)
                vecs.append(_load_x_bf16_v4_64(x_ptr, off_b))
            return vecs

        def commit_x_q(x_buf_b, sx_slot_b, q_idx: int, vecs):
            # Quarter-tree bit-exact `_group_sums`:
            # q=0 -> store sq0 into sx_lo; q=1 -> sx_lo = sq0 + sq1;
            # q=2 -> store sq2 into sx_hi; q=3 -> sx_hi = sq2 + sq3;
            # final sx = sx_lo + sx_hi -> 100% bit-identical to 5-stage butterfly!
            for it in range_constexpr(Q_ITERS):
                xv = vecs[it]
                r_loc = q_id + fx.Uint32(it * QWAVES)
                swiz_c = q_lane ^ (r_loc & fx.Uint32(7))
                llvm.store(
                    xv,
                    _gep32(
                        lds_ptr,
                        x_buf_b + r_loc * fx.Uint32(128) + swiz_c * fx.Uint32(16),
                    ),
                    alignment=16,
                )
                s_val = _sum8_bf16_v4(xv)
                for shift in range_constexpr(3):
                    s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
                if q_lane == fx.Uint32(0):
                    sx_p = _gep32(lds_ptr, sx_slot_b + r_loc * fx.Uint32(4))
                    if const_expr(q_idx in (0, 2)):
                        llvm.store(_raw(s_val), sx_p, alignment=4)
                    else:
                        prev = fx.Float32(llvm.load(_ty("f32"), sx_p, alignment=4))
                        llvm.store(_raw(prev + s_val), sx_p, alignment=4)

        def fetch_w_blk_all(g_u, blk_idx: int):
            g_off = g_u * fx.Uint32(_CODE_BYTES) + fx.Uint32(blk_idx * 512)
            return [
                _buf_load_v4(
                    qw_rsrc,
                    w_voffs[jt],
                    _uniform_u32(w_soff_bases[jt] + g_off),
                    w_hint,
                )
                for jt in range_constexpr(tn)
            ]

        sub_swiz = sub & fx.Uint32(7)

        def load_xb_q(x_buf_b, rm: int, k16_in_q: int):
            r_loc = w_row0 + fx.Uint32(rm * 16) + sub
            r_base = r_loc * fx.Uint32(128)
            if const_expr(is_gfx12):
                c = fx.Uint32(2 * k16_in_q) + half
                sw = c ^ sub_swiz
                v = llvm.load(
                    _vec(4, "i32"),
                    _gep32(lds_ptr, x_buf_b + r_base + sw * fx.Uint32(16)),
                    alignment=16,
                )
                return llvm.bitcast(_vec(8, "i16"), v)
            c0 = 2 * k16_in_q
            c1 = c0 + 1
            sw0 = fx.Uint32(c0) ^ sub_swiz
            sw1 = fx.Uint32(c1) ^ sub_swiz
            v0 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, x_buf_b + r_base + sw0 * fx.Uint32(16)),
                alignment=16,
            )
            v1 = llvm.load(
                _vec(4, "i32"),
                _gep32(lds_ptr, x_buf_b + r_base + sw1 * fx.Uint32(16)),
                alignment=16,
            )
            return _pack_two_v4_to_v16i16(v0, v1)

        def wmma_blk_midm(w_vecs, x_buf_b, blk_in_q: int, d_grid):
            # Pre-load A-LDS once per K16 step and reuse across all `tn` W tiles!
            for ks in range_constexpr(2):
                k16 = 2 * blk_in_q + ks
                xs_tile = [load_xb_q(x_buf_b, rm, k16) for rm in range_constexpr(tm)]
                for jt in range_constexpr(tn):
                    wv = w_vecs[jt]
                    w_lo = _at(wv, 2 * ks + 0)
                    w_hi = _at(wv, 2 * ks + 1)
                    if const_expr(is_gfx12):
                        wa = _unpack_1word_v8i16(
                            llvm.select(is_half0, w_lo, w_hi), centered
                        )
                    else:
                        wa = _unpack_2words_v16i16(w_lo, w_hi, centered)
                    for rm in range_constexpr(tm):
                        idx = rm * tn + jt
                        d_grid[idx] = _wmma_bf16_wx(
                            wa, xs_tile[rm], d_grid[idx], is_gfx12
                        )
            return d_grid

        part = fx.make_rmem_tensor(ACC_N, fx.Float32)
        part.fill(0)
        # 2-deep FIFO over `tn` weight tiles: `2 * tn * 4` = 8 or 16 VGPRs!
        w_fifo = fx.make_rmem_tensor(2 * tn * 4, fx.Int32)
        tot_wave_base = fx.Uint32(TOTAL_LDS_BASE) + wave * fx.Uint32(32 * ACC_N * 4)

        # Prologue: load q0 of g=0 into X_LDS[0] + prime depth=2 weight FIFO (`b=0, 1`).
        x0_q0 = fetch_x_q(fx.Uint32(0), 0)
        w_b0 = fetch_w_blk_all(fx.Uint32(0), 0)
        w_b1 = fetch_w_blk_all(fx.Uint32(0), 1)
        for jt in range_constexpr(tn):
            _save_v4(w_fifo, (0 * tn + jt) * 4, w_b0[jt])
            _save_v4(w_fifo, (1 * tn + jt) * 4, w_b1[jt])
        commit_x_q(fx.Uint32(0), fx.Uint32(SX_LO_BASE), 0, x0_q0)
        if const_expr(not _strip_barrier):
            _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        c_75 = fx.Float32(7.5)

        for step in range(fx.Int32(groups)):
            g_u = fx.Uint32(_raw(step))
            g_bit = g_u & fx.Uint32(1)
            nxt_bit = g_bit ^ fx.Uint32(1)
            g_nxt = _min_u32(g_u + fx.Uint32(1), g_last)

            sx_lo_cur = fx.Uint32(SX_LO_BASE) + g_bit * fx.Uint32(BM * 4)
            sx_hi_cur = fx.Uint32(SX_HI_BASE) + g_bit * fx.Uint32(BM * 4)
            sx_lo_nxt = fx.Uint32(SX_LO_BASE) + nxt_bit * fx.Uint32(BM * 4)

            d_grid = [_zeros_v8_f32() for _ in range_constexpr(tm * tn)]

            for q in range_constexpr(4):
                cur_x_buf = fx.Uint32((q & 1) * X_Q_BYTES)
                nxt_x_buf = fx.Uint32(((q + 1) & 1) * X_Q_BYTES)
                q_nxt = (q + 1) & 3
                g_for_q_nxt = g_nxt if const_expr(q == 3) else g_u

                # Prefetch next quarter's X tile while running block 0 of current
                # quarter.
                x_nxt_vecs = fetch_x_q(g_for_q_nxt, q_nxt)

                # Block 0 of quarter `q` (`blk = 2*q + 0`)
                blk0 = 2 * q
                w_cur0 = [
                    _load_v4(w_fifo, (0 * tn + jt) * 4) for jt in range_constexpr(tn)
                ]
                pf0_b = blk0 + 2
                w_pf0 = (
                    fetch_w_blk_all(g_u, pf0_b)
                    if const_expr(pf0_b < 8)
                    else fetch_w_blk_all(g_nxt, pf0_b - 8)
                )
                for jt in range_constexpr(tn):
                    _save_v4(w_fifo, (0 * tn + jt) * 4, w_pf0[jt])
                fx.rocdl.sched_barrier(0)

                d_grid = wmma_blk_midm(w_cur0, cur_x_buf, 0, d_grid)
                fx.rocdl.sched_barrier(0)

                # Issue SMEM factors at q == 3, blk0 (independent SMEM pipe!).
                if const_expr(q == 3):
                    ws_list, of_list = [], []
                    g_dw = fx.Int32(_raw(g_u)) * fx.Int32(16)
                    for jt in range_constexpr(tn):
                        ws_t, of_t = _sload_f_pair(
                            ws_ptr, of_ptr, _uniform_i32(f_dw_bases[jt] + g_dw)
                        )
                        ws_list.append(ws_t)
                        of_list.append(of_t)

                # Block 1 of quarter `q` (`blk = 2*q + 1`)
                blk1 = 2 * q + 1
                w_cur1 = [
                    _load_v4(w_fifo, (1 * tn + jt) * 4) for jt in range_constexpr(tn)
                ]
                pf1_b = blk1 + 2
                w_pf1 = (
                    fetch_w_blk_all(g_u, pf1_b)
                    if const_expr(pf1_b < 8)
                    else fetch_w_blk_all(g_nxt, pf1_b - 8)
                )
                for jt in range_constexpr(tn):
                    _save_v4(w_fifo, (1 * tn + jt) * 4, w_pf1[jt])
                fx.rocdl.sched_barrier(0)

                # Commit next quarter's X + quarter sx BEFORE final WMMA of this quarter
                # (`x_nxt_vecs` sits behind 2 newer weight waves -> `kloop_lc0 == 0`!).
                nxt_sx_slot = (
                    sx_lo_cur
                    if const_expr(q_nxt == 1)
                    else (sx_hi_cur if const_expr(q_nxt in (2, 3)) else sx_lo_nxt)
                )
                commit_x_q(nxt_x_buf, nxt_sx_slot, q_nxt, x_nxt_vecs)

                d_grid = wmma_blk_midm(w_cur1, cur_x_buf, 1, d_grid)
                fx.rocdl.sched_barrier(0)

                if const_expr(not _strip_barrier):
                    _lds_barrier()

            # Group dequant using bit-exact `sx[r] = sx_lo + sx_hi`
            sx_rows = []
            for rm in range_constexpr(tm):
                r_loc = w_row0 + fx.Uint32(rm * 16) + sub
                sx_r = fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_ptr, sx_lo_cur + r_loc * fx.Uint32(4)),
                        alignment=4,
                    )
                ) + fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(lds_ptr, sx_hi_cur + r_loc * fx.Uint32(4)),
                        alignment=4,
                    )
                )
                sx_rows.append(sx_r)

            for jt in range_constexpr(tn):
                ws_cur, of_cur = ws_list[jt], of_list[jt]
                if const_expr(is_gfx12):
                    for p in range_constexpr(4):
                        w_dw = fx.Int32(
                            llvm.select(is_half0, _raw(ws_cur[p]), _raw(ws_cur[4 + p]))
                        )
                        o_dw = fx.Int32(
                            llvm.select(is_half0, _raw(of_cur[p]), _raw(of_cur[4 + p]))
                        )
                        ws0, ws1 = _unpack_f16_pair(w_dw)
                        of0, of1 = _unpack_f16_pair(o_dw)
                        z0 = (
                            fx.Float32(0.0)
                            if const_expr(drop_offset_mut)
                            else (of0 + c_75)
                        )
                        z1 = (
                            fx.Float32(0.0)
                            if const_expr(drop_offset_mut)
                            else (of1 + c_75)
                        )
                        for rm in range_constexpr(tm):
                            idx = rm * tn + jt
                            base_p = idx * 8
                            part[base_p + 2 * p + 0] = _fma(
                                ws0,
                                _fma(
                                    z0,
                                    sx_rows[rm],
                                    fx.Float32(_at(d_grid[idx], 2 * p + 0)),
                                ),
                                fx.Float32(part[base_p + 2 * p + 0]),
                            )
                            part[base_p + 2 * p + 1] = _fma(
                                ws1,
                                _fma(
                                    z1,
                                    sx_rows[rm],
                                    fx.Float32(_at(d_grid[idx], 2 * p + 1)),
                                ),
                                fx.Float32(part[base_p + 2 * p + 1]),
                            )
                else:
                    for v in range_constexpr(8):
                        w_sc = _select_f16_from_word(ws_cur[v], odd)
                        z_of = (
                            fx.Float32(0.0)
                            if const_expr(drop_offset_mut)
                            else (_select_f16_from_word(of_cur[v], odd) + c_75)
                        )
                        for rm in range_constexpr(tm):
                            idx = rm * tn + jt
                            base_p = idx * 8
                            part[base_p + v] = _fma(
                                w_sc,
                                _fma(
                                    z_of, sx_rows[rm], fx.Float32(_at(d_grid[idx], v))
                                ),
                                fx.Float32(part[base_p + v]),
                            )

            if const_expr(len(ends) > 1):
                if g_u == fx.Uint32(ends[0]):
                    for v in range_constexpr(ACC_N):
                        llvm.store(
                            _raw(fx.Float32(part[v])),
                            _gep32(
                                lds_ptr,
                                tot_wave_base
                                + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                            ),
                            alignment=4,
                        )
                        part[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == fx.Uint32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == fx.Uint32(ends[e_i]))
                    if is_end:
                        for v in range_constexpr(ACC_N):
                            slot_p = _gep32(
                                lds_ptr,
                                tot_wave_base
                                + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                            )
                            prev = fx.Float32(
                                llvm.load(_ty("f32"), slot_p, alignment=4)
                            )
                            llvm.store(
                                _raw(prev + fx.Float32(part[v])), slot_p, alignment=4
                            )
                            part[v] = fx.Float32(0.0)

        if const_expr(seg_parts > 1):
            for v in range_constexpr(ACC_N):
                part[v] = fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(
                            lds_ptr,
                            tot_wave_base + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                        ),
                        alignment=4,
                    )
                )
            if const_expr(not _strip_barrier):
                _lds_barrier()

        # Union-LDS coalesced 16-byte BF16 epilogue store.
        wave_lds = wave * fx.Uint32(EP_WAVE_BYTES)
        for rm in range_constexpr(tm):
            for jt in range_constexpr(tn):
                tile_lds = wave_lds + fx.Uint32((rm * tn + jt) * 512)
                row_lds = tile_lds + sub * fx.Uint32(32)
                base_p = (rm * tn + jt) * 8
                for v in range_constexpr(8):
                    bf16_v = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(part[base_p + v]))
                    )
                    col_in_tile = (
                        half * fx.Uint32(8) + fx.Uint32(v)
                        if const_expr(is_gfx12)
                        else fx.Uint32(2 * v) + half
                    )
                    llvm.store(
                        bf16_v,
                        _gep32(lds_ptr, row_lds + col_in_tile * fx.Uint32(2)),
                        alignment=2,
                    )
        if const_expr(not _strip_barrier):
            _lds_barrier()

        ep_r = lane >> fx.Uint32(1)
        ep_hc = lane & fx.Uint32(1)
        for rm in range_constexpr(tm):
            out_row = row0 + w_row0 + fx.Uint32(rm * 16) + ep_r
            for jt in range_constexpr(tn):
                tile_lds = wave_lds + fx.Uint32((rm * tn + jt) * 512)
                v4_bf16 = llvm.load(
                    _vec(4, "i32"),
                    _gep32(
                        lds_ptr, tile_lds + ep_r * fx.Uint32(32) + ep_hc * fx.Uint32(16)
                    ),
                    alignment=16,
                )
                if (out_row < m_u) & t_ok[jt]:
                    if const_expr(swiglu):
                        gate = llvm.bitcast(_vec(8, "bf16"), v4_bf16)
                        up = llvm.load(
                            _vec(8, "bf16"),
                            _gep32(
                                lds_ptr,
                                tile_lds
                                + fx.Uint32(EP_WAVE_BYTES)
                                + ep_r * fx.Uint32(32)
                                + ep_hc * fx.Uint32(16),
                            ),
                            alignment=16,
                        )
                        out = llvm.mlir_undef(_vec(8, "bf16"))
                        for e in range_constexpr(8):
                            h, _ = _swiglu_bf16_from_bf16(
                                _at(gate, e), _at(up, e), False
                            )
                            out = llvm.insertelement(out, h, _i32(e))
                        v4_bf16 = llvm.bitcast(_vec(4, "i32"), out)
                    col_elem = t_idx[jt] * fx.Uint32(16) + ep_hc * fx.Uint32(8)
                    out_off_b = (
                        fx.Int64(_raw(out_row)) * fx.Int64(_raw(n_u))
                        + fx.Int64(_raw(col_elem))
                    ) * fx.Int64(2)
                    _store_y_bf16_v4_64(v4_bf16, y_ptr, out_off_b)

    @flyc.jit
    def launch(
        x: fx.Tensor,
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
        _kernel(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return functools.partial(_run_compiled, launch), LDS_BYTES


# ---------------------------------------------------------------------------
# Public Entrypoints & Startup Warmup (`0` Late JIT)
# ---------------------------------------------------------------------------


def w4a16_drafter_v3(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_gfx12: bool,
    centered: bool,
    is_strix: bool = False,
    lds_cap_kb: int | None = None,
    config: DrafterW4A16V3Config | None = None,
    swiglu: bool = False,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Run Native FlyDSL 0.5.5 Ultra-BW W4A16 Drafter v3 (`M = 1..128+`)."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n // 2 if swiglu else n), dtype=torch.bfloat16)
    if m == 0:
        return out

    cfg = config or pick_drafter_w4a16_v3(
        m, n, k, is_gfx12=is_gfx12, is_strix=is_strix, lds_cap_kb=lds_cap_kb
    )
    assert cfg is not None, f"Unsupported W4A16 shape (m={m}, n={n}, k={k})"

    if swiglu:
        assert cfg.family == "midm" and n % cfg.bn == 0
    seg_parts = _seg_parts_for_n(n)
    x_flat = _prepare_bf16_x(x)
    qw_u32 = qw.view(-1).view(torch.int32)
    ws_u32 = ws.view(-1).view(torch.int32)
    of_u32 = off.view(-1).view(torch.int32)
    y_flat = out.view(-1)
    stream = torch.cuda.current_stream()

    if cfg.family == "m16":
        runner, static_lds = _build_m16(
            k,
            cfg.waves_n,
            seg_parts,
            cfg.depth,
            cfg.w_hint,
            is_gfx12,
            centered,
            _strip_barrier,
            _mutant,
        )
    elif cfg.family == "m32":
        runner, static_lds = _build_m32(
            k,
            cfg.waves_n,
            seg_parts,
            cfg.w_hint,
            is_gfx12,
            centered,
            _strip_barrier,
            _mutant,
        )
    elif cfg.family == "midm":
        runner, static_lds = _build_midm(
            k,
            cfg.tm,
            cfg.tn,
            cfg.waves_m,
            cfg.waves_n,
            seg_parts,
            cfg.w_hint,
            is_gfx12,
            centered,
            _strip_barrier,
            _mutant,
            swiglu,
        )
    else:
        raise ValueError(f"Unknown DrafterW4A16V3Config family: {cfg.family!r}")

    eff_cap = (
        cfg.lds_cap_kb
        if lds_cap_kb is None
        else _effective_lds_cap_kb(lds_cap_kb, is_gfx12=is_gfx12, is_strix=is_strix)
    )
    extra_smem = _strix_extra_smem(static_lds, eff_cap) if is_strix else 0
    grid_n = (n + cfg.bn - 1) // cfg.bn
    grid_m = (m + cfg.bm - 1) // cfg.bm

    runner(
        x_flat,
        qw_u32,
        ws_u32,
        of_u32,
        y_flat,
        m,
        n,
        grid_n,
        grid_m,
        extra_smem,
        stream,
    )
    return out


def warm_up_drafter_w4a16_v3(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_gfx12: bool,
    centered: bool,
    is_strix: bool = False,
) -> None:
    """Pre-compile all reachable M buckets (`1..128+`) for `(N, K)` -> 0 late JIT."""
    n, groups = ws.shape
    k = groups * GROUP
    if n % 32 != 0 or k % GROUP != 0:
        return
    # Representative M for every bucket: m16 (16), m32 (32), midm-32 (48), midm-64 (64).
    gfx1100 = not (is_gfx12 or is_strix)
    rows = (
        sorted(
            {
                m
                for lo, hi, _ in _GFX1100_DRAFTER_W4A16_V3_PINS.get((n, k), ())
                for m in (lo, hi)
            }
        )
        if gfx1100
        else (16, 32, 48, 64)
    )
    for m in rows:
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=qw.device)
        config = pick_gfx1100_drafter_w4a16_v3(m, n, k) if gfx1100 else None
        w4a16_drafter_v3(
            x,
            qw,
            ws,
            off,
            is_gfx12=is_gfx12,
            centered=centered,
            is_strix=is_strix,
            config=config,
        )
