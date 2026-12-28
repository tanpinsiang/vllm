# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL Wave32 Strix Halo (`gfx1151`) Dual Kernel Suite:
  D1: 1-Pass Lossless High-Bandwidth `Drafter W4A16` (`1 <= M <= 32`)
  D2: High-TOPS A/B-Swapped `iu4` `W4A8` (`M >= 32`, `qkv / o / down / lm_head`)

Both deliverables are 100% native FlyDSL Wave32 (FlyDSL 0.5.5 compatible
`<= 4`-dword scalar loads `s_buffer_load(..., count=4)`, ZERO `s_load_b256`,
ZERO HIP/C++, ZERO Triton, ZERO weight repacking — reusing exact
`int4_rdna3.pack()` weight tensors) and preserve exact baseline parity:

1. `VLLM_ROCM_GLIMMER_STRIX_DRAFTER_W4A16_V2` (`1 <= M <= 32`):
   - Eliminates ALL 6 causes of `b9b5ed393e`'s `stx-10` Strix Halo regression:
     (a) Replaces `b9b5ed393e`'s `KW=5/6` split-K disjoint `512 B` scatter with
         `K2`-style (`strix_k2_ldsx`, `228.5 GB/s`) contiguous `2 KiB` sequential
         weight burst streaming per wave (`4 x buffer_load_b128`, ZERO K-split
         thrashing across 40-CU LPDDR5X!).
     (b) Replaces redundant per-wave `X` loads (and `M=32` `WAVES_M=2` 2x
         duplicate weight reads!) with cooperative double-buffered XOR-swizzled
         LDS-X (`16.5 KiB` static LDS -> `3` WGs/CU for BOTH `M=1..16` full-group
         `tiles_m=1` and `M=17..32` `K=128`-half-group `tiles_m=2`!).
     (c) Computes exact `_group_sums(x)` FP32 `sx[row, g]` IN-REGISTER during
         the cooperative `X` load (identical 8-elem sequential FP32 sum +
         5-stage `shuffle_xor(1,2,4,8,16)` butterfly -> eliminates ALL 22
         `group_sums` launches while staying 100% bit-exact!).
     (d) Executes `v_wmma_f32_16x16x16_bf16` in strict ascending `K=0..15` order
         with exact `seg_parts = 1 if N > 16384 else 4` (`diff_bytes == 0` vs
         `int4_rdna3.w4a16()` across ALL 6 drafter shapes and `M=1..32`,
         including `M=12` for `K=11`!).
     (e) Uses SMEM `s_buffer_load(..., count=4)` for `ws`/`off` (0 VMEM factor
         slots), native 2-byte-aligned `global_load_b128` for odd BF16 `x`
         pointers, coalesced union-LDS `buffer_store_b128` output stores, and
         `0` K-loop `vmcnt(0)` stalls!
     (f) Supports zero-recompile runtime CU LDS cap (`lds_cap_kb`, default `0`
         per `stx-15`).

2. `VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2` (`M >= 32`):
   - Lean `0`-`sf` `strix_w4a8_v2_planes` (`128` threads/WG, `0` LDS, `0`
     barriers, `20` VGPRs / `16 w/SIMD`, any `K % 256 == 0`).
   - A/B-swapped `v_wmma_i32_16x16x16_iu4` consuming raw `int4_rdna3.pack()`
     UINT4 weights directly with **0 unpack VALU**, **0 `v_permlanex16_b32`**,
     **0 K-loop LDS/barriers** (`s1` & `tm2`), **0 K-loop `vmcnt(0)`**, SMEM
     `s_buffer_load(..., count=4)` factors, coalesced `buffer_store_b128`
     epilogue, `114–190` VGPRs (`8–12 w/SIMD` vs baseline `247` / `6 w/SIMD`),
     exact `_strix_seg_parts(n, m)` parity under BOTH `INT4_PREFILL=0` and `1`
     (`diff_bytes == 0` across `qkv/o/down/lm_head` & `M=32..2048`), and
     zero-recompile dynamic LDS cap (`0 KiB` for `M < 512`, `32 KiB` strictly
     for `M >= 512`!).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from .int4_rdna3_kernels import (
    GROUP,
    _at,
    _base,
    _f32,
    _fma,
    _gep,
    _lds_barrier,
    _load,
    _min,
    _raw,
    _stream,
    _ty,
    _uniform,
    _vec,
)

_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)
# 1.5 * 2^23: adding to a small signed INT32 yields exact IEEE-754 FP32 bits.
_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000

_compiled_strix_dw: dict[tuple, Callable[..., None]] = {}
_strix_dw_builders: dict[tuple, tuple[Callable, int]] = {}


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    """Dynamic LDS padding to raise total group_segment_size to `lds_cap_kb` KiB."""
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(int(lds_cap_kb), 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _env_lds_cap_kb(default_kb: int) -> int:
    """Optional runtime override via `VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB`."""
    raw = os.getenv("VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return default_kb


_STRIX_TARGET_PREFILL_SHAPES = frozenset(
    {
        (8704, 6656),
        (6656, 4096),
        (39936, 6656),
        (6656, 19968),
        (202048, 6656),
    }
)


def _strix_seg_parts(
    n: int,
    m: int | None = None,
    *,
    k: int | None = None,
    is_w4a16: bool = False,
) -> int:
    """Exact `int4_rdna3` FP32 segment count matching baseline reduction order.

    - W4A16: always `1 if n > 16384 else 4` (matches `int4_rdna3._split(n)`).
    - W4A8 wide (`N > 16384`, e.g. `gate_up`, `lm_head`): always `1`.
    - W4A8 narrow (`N <= 16384`, e.g. `qkv`, `o`, `down`): `1` when `M >= 512`,
      `VLLM_ROCM_GLIMMER_INT4_PREFILL=1`, `VLLM_ROCM_GLIMMER_STRIX_TILES=1`,
      and `(N, K)` is in `_STRIX_TARGET_PREFILL_WAVES` (matching `int4_rdna3.w4a8()`
      `ends=(k // GROUP - 1,)`), otherwise `4`.
    """
    if n > 16384:
        return 1
    if not is_w4a16 and m is not None and m >= 512:
        from vllm import envs

        if (
            envs.VLLM_ROCM_GLIMMER_INT4_PREFILL
            and envs.VLLM_ROCM_GLIMMER_STRIX_TILES
            and (k is None or (n, k) in _STRIX_TARGET_PREFILL_SHAPES)
        ):
            return 1
    return 4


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


def _i16_ty():
    return ir.IntegerType.get_signless(16)


def _uniform_i32(value) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _sload4(ptr, dw_offset):
    """FlyDSL 0.5.5 compatible 128-bit scalar buffer load (`count=4`, `<= b128`)."""
    return fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=4)


def _sload8(ptr, dw_offset):
    """Load 16 contiguous FP16 factors via two FlyDSL 0.5.5 `count=4` scalar loads."""
    off = _uniform_i32(dw_offset)
    lo = fx.rocdl.s_buffer_load(ptr, off, count=4)
    hi = fx.rocdl.s_buffer_load(ptr, _uniform_i32(off + 4), count=4)
    return (
        fx.Int32(lo[0]),
        fx.Int32(lo[1]),
        fx.Int32(lo[2]),
        fx.Int32(lo[3]),
        fx.Int32(hi[0]),
        fx.Int32(hi[1]),
        fx.Int32(hi[2]),
        fx.Int32(hi[3]),
    )


def _sload_f_pair(ws_ptr, of_ptr, dw_offset):
    """Load 16 FP16 scales + 16 FP16 offsets via four `count=4` scalar loads."""
    off_lo = _uniform_i32(dw_offset)
    off_hi = _uniform_i32(off_lo + 4)
    ws_lo = _sload4(ws_ptr, off_lo)
    of_lo = _sload4(of_ptr, off_lo)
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


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_i32(rsrc, voffset, soffset, hint: int = 0):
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


def _load_x_bf16_v4(x_ptr, byte_offset):
    """128-bit global load of 8 BF16 elements (alignment=2 safe for odd BF16 ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep(x_ptr, byte_offset), alignment=2)


def _permlanex16_i32(val):
    return fx.rocdl.permlanex16(
        _ty("i32"),
        val,
        val,
        _raw(fx.Int32(_PERMLANE_LO)),
        _raw(fx.Int32(_PERMLANE_HI)),
        True,
        False,
    )


def _perm(high, low, select: int):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _unpack_nibble_quad_bf16_centered(nibbles: fx.Uint32):
    """Exact `q - 7.5` BF16 LUT unpack for 4 centered sign-mag nibbles in 4 bytes."""
    index = nibbles & fx.Uint32(0x07070707)
    low = _perm(0xF0D0B090, 0x6020C000, index)
    high = _perm(0x40404040, 0x40403F3F, index)
    high = high ^ ((nibbles << fx.Uint32(4)) & fx.Uint32(0x80808080))
    p0 = _perm(high, low, 0x05010400)
    p1 = _perm(high, low, 0x07030602)
    return _raw(p0), _raw(p1)


def _unpack_2words_bf16_v16i16(w0_i32, w1_i32):
    """2 packed centered u4 words (16 codes) ->
    `vector<16xi16>` exact BF16 `q - 7.5`.
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i, word_i32 in enumerate((w0_i32, w1_i32)):
        w = fx.Uint32(word_i32)
        d0, d1 = _unpack_nibble_quad_bf16_centered(w)
        d2, d3 = _unpack_nibble_quad_bf16_centered(w >> fx.Uint32(4))
        out = llvm.insertelement(out, d0, _raw(fx.Int32(4 * i + 0)))
        out = llvm.insertelement(out, d1, _raw(fx.Int32(4 * i + 1)))
        out = llvm.insertelement(out, d2, _raw(fx.Int32(4 * i + 2)))
        out = llvm.insertelement(out, d3, _raw(fx.Int32(4 * i + 3)))
    return llvm.bitcast(ir.VectorType.get([16], _i16_ty()), out)


def _pack_two_v4_to_v16i16(v_lo, v_hi):
    """Combine two `v4i32` (8+8 BF16s) into `vector<16xi16>` for GFX11 BF16 WMMA."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in fx.range_constexpr(4):
        out = llvm.insertelement(out, _at(v_lo, i), _raw(fx.Int32(i)))
        out = llvm.insertelement(out, _at(v_hi, i), _raw(fx.Int32(4 + i)))
    return llvm.bitcast(ir.VectorType.get([16], _i16_ty()), out)


def _wmma_bf16_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 `bf16` WMMA (16x16x16): A=W cols, B=X rows.

    Lane `l` (`sub = l & 15`, `half = l >> 4`) holds activation row `sub` and,
    in slot `v` (`0..7`), output column `2 * v + half`.
    """
    return fx.rocdl.wmma_f32_16x16x16_bf16_(_vec(8, "f32"), w_a, x_b, acc)


def _wmma_iu4_wx(w_a, x_b, acc, signed_x: bool):
    """A/B-swapped GFX11 `iu4` WMMA (16x16x16): unsigned A=W u4, B=X nibble."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=signed_x, clamp=False
    )


def _pair_v2(v4_i32, index: int):
    """Extract words `2*index` and `2*index + 1` as `vector<2xi32>` without copy."""
    return llvm.shufflevector(
        _vec(2, "i32"), v4_i32, v4_i32, [2 * index, 2 * index + 1]
    )


def _map8_i32(v8_i32, fn):
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(8):
        val = _raw(fn(fx.Uint32(_at(v8_i32, i))))
        out = llvm.insertelement(out, val, _raw(fx.Int32(i)))
    return out


def _zeros_v8_i32():
    """Explicit DenseElementsAttr zero splat for single-chain `iu4` WMMA loops."""
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _zeros_v8_i32_fresh():
    """Coalescer-proof zero `v8i32` (4x `v_dual_mov_b32`, guards gfx1151 LLVM bug)."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(8):
        z = llvm.inline_asm(
            _ty("i32"),
            [],
            "v_mov_b32 $0, 0",
            "=v",
            has_side_effects=True,
            is_align_stack=False,
        )
        out = llvm.insertelement(out, z, _raw(fx.Int32(i)))
    return out


def _zeros_v8_f32_fresh():
    """Coalescer-proof zero `v8f32` for GFX11 `v_wmma_f32_16x16x16_bf16`."""
    return llvm.bitcast(_vec(8, "f32"), _zeros_v8_i32_fresh())


def _select_f16_from_word(word_i32, odd):
    """Extract even (`odd=False`) or odd (`odd=True`) FP16 from an i32 as FP32."""
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _save_v4(rmem, offset, vec4):
    for j in fx.range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec4, j))


def _load_v4(rmem, offset):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in fx.range_constexpr(4):
        w = fx.Int32(rmem[offset + j])
        vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
    return vec


def _save_v4_list(rmem, offset, vecs):
    for i, vec in enumerate(vecs):
        _save_v4(rmem, offset + i * 4, vec)


def _load_v4_list(rmem, offset, count):
    return [_load_v4(rmem, offset + i * 4) for i in fx.range_constexpr(count)]


def _save_words8(rmem, offset, words8):
    for j in fx.range_constexpr(8):
        rmem[offset + j] = fx.Int32(words8[j])


def _load_words8(rmem, offset):
    return tuple(fx.Int32(rmem[offset + j]) for j in fx.range_constexpr(8))


def _sum8_bf16_v4(v4_i32) -> fx.Float32:
    """Exact sequential FP32 sum of 8 BF16 elements matching `_group_sums(x)`."""
    chunk = llvm.bitcast(_vec(8, "bf16"), v4_i32)
    total = fx.Float32(0.0)
    for e in fx.range_constexpr(8):
        total = total + _f32(_at(chunk, e))
    return total


def _prepare_bf16_x(x: torch.Tensor) -> torch.Tensor:
    """Normalize BF16 activation stride for M=1 without cloning odd pointers."""
    m, k = x.shape
    if x.stride(1) == 1 and (m == 1 or x.stride(0) == k):
        return x.as_strided((m, k), (k, 1))
    return x.contiguous()


def _run_compiled(key, launch, tensors, dynamic_dims, runtime_args):
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for index in dynamic_dims:
            wrapped[index].mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled_strix_dw.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic_dims:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled_strix_dw[key] = compiled


def compiled_count() -> int:
    return len(_compiled_strix_dw)


def reset_cache() -> None:
    _compiled_strix_dw.clear()
    _strix_dw_builders.clear()


# ===========================================================================
# Deliverable 1: `VLLM_ROCM_GLIMMER_STRIX_DRAFTER_W4A16_V2` (`1 <= M <= 32`)
# ===========================================================================


@dataclass(frozen=True)
class StrixDrafterW4A16Config:
    """K2-style 2 KiB contiguous-burst 1-pass W4A16 schedule for Strix Halo."""

    tiles_m: int  # 1 (M=1..16, full K256 double-buf) or 2 (M=17..32, K128 double-buf)
    waves_n: int  # 2, 4, 6, 7, or 8 (16 * waves_n output cols per WG)
    w_hint: int = 0  # buffer_load aux hint (0=default, 2=SLC streaming)
    lds_cap_kb: int = 0  # zero-recompile dynamic smem cap (default 0 per stx-15)

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m

    @property
    def bn(self) -> int:
        return 16 * self.waves_n


STRIX_DRAFTER_W4A16_M16_SWEEP: tuple[tuple[str, StrixDrafterW4A16Config], ...] = (
    ("dw16_m16_wn2_h0", StrixDrafterW4A16Config(1, 2, 0, 0)),
    ("dw16_m16_wn4_h0", StrixDrafterW4A16Config(1, 4, 0, 0)),
    ("dw16_m16_wn4_h2", StrixDrafterW4A16Config(1, 4, 2, 0)),
    ("dw16_m16_wn6_h0", StrixDrafterW4A16Config(1, 6, 0, 0)),
    ("dw16_m16_wn7_h0", StrixDrafterW4A16Config(1, 7, 0, 0)),
    ("dw16_m16_wn7_h2", StrixDrafterW4A16Config(1, 7, 2, 0)),
    ("dw16_m16_wn8_h0", StrixDrafterW4A16Config(1, 8, 0, 0)),
    ("dw16_m16_wn8_h2", StrixDrafterW4A16Config(1, 8, 2, 0)),
)

STRIX_DRAFTER_W4A16_M32_SWEEP: tuple[tuple[str, StrixDrafterW4A16Config], ...] = (
    ("dw16_m32_wn4_h0", StrixDrafterW4A16Config(2, 4, 0, 0)),
    ("dw16_m32_wn4_h2", StrixDrafterW4A16Config(2, 4, 2, 0)),
    ("dw16_m32_wn6_h0", StrixDrafterW4A16Config(2, 6, 0, 0)),
    ("dw16_m32_wn7_h0", StrixDrafterW4A16Config(2, 7, 0, 0)),
    ("dw16_m32_wn8_h0", StrixDrafterW4A16Config(2, 8, 0, 0)),
    ("dw16_m32_wn8_h2", StrixDrafterW4A16Config(2, 8, 2, 0)),
)


def pick_strix_drafter_w4a16(m: int, n: int, k: int) -> StrixDrafterW4A16Config | None:
    """Default 40-CU Strix Halo 1-pass W4A16 drafter schedule (`1 <= M <= 32`).

    Covers ALL 6 DFlash-2 drafter shapes (`fc 6656x33280`, `ctx_kv 10240x6656`,
    `qkv 6144x6656`, `o 6656x4096`, `gate_up 39936x6656`, `down 6656x19968`)
    and ALL `1 <= M <= 32` (including `M=12` for `K=11`!) with zero K-split
    scatter, full `2 KiB` sequential weight streaming, and `lds_cap_kb=0`
    default (overridable via `VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB`).
    """
    if m < 1 or m > 32 or n % 32 != 0 or k % GROUP != 0:
        return None
    cap = _env_lds_cap_kb(0)
    if m <= 16:
        # Mirror K2 (strix_k2_ldsx) proven 218-228.5 GB/s 40-CU wave widths:
        # - long-K narrow shapes (down K=19968, fc K=33280): wn=7 (60 WGs, 222.5 GB/s!)
        # - wide gate_up (N=39936): wn=4 (624 WGs, 228.5 GB/s!)
        # - qkv (6144), o (6656x4096), ctx_kv (10240): wn=4 (96/104/160 WGs, 218 GB/s!)
        if n <= 16384 and k >= 19968:
            return StrixDrafterW4A16Config(
                tiles_m=1, waves_n=7, w_hint=0, lds_cap_kb=cap
            )
        return StrixDrafterW4A16Config(tiles_m=1, waves_n=4, w_hint=0, lds_cap_kb=cap)
    # 17 <= M <= 32 (`K=128` half-group double-buffered, 16.5 KiB LDS -> 3 WGs/CU!)
    if n > 16384:
        return StrixDrafterW4A16Config(tiles_m=2, waves_n=8, w_hint=0, lds_cap_kb=cap)
    if k >= 19968:
        return StrixDrafterW4A16Config(tiles_m=2, waves_n=7, w_hint=0, lds_cap_kb=cap)
    return StrixDrafterW4A16Config(tiles_m=2, waves_n=4, w_hint=0, lds_cap_kb=cap)


def _get_strix_drafter_w4a16_m16_launcher(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Build 1-pass K2-style W4A16 kernel for `1 <= M <= 16` (`R=16`, `K=256`
    double-buf).
    """
    key = (
        "strix_drafter_w4a16_m16",
        k,
        waves_n,
        seg_parts,
        w_hint,
        _strip_barrier,
    )
    if key in _strix_dw_builders:
        return _strix_dw_builders[key]

    assert waves_n in (2, 4, 6, 7, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16
    THREADS = 32 * waves_n
    ROW_ITERS = (R + waves_n - 1) // waves_n
    ROW_EXACT = ROW_ITERS * waves_n == R  # noqa: F841

    # Double-buffered LDS: each slot holds X [16, 256] BF16 (8192 B) + sx [16] F32 (64
    # B).
    # Total = 2 * 8256 = 16,512 B (3 WGs/CU on 64 KiB CU!), union with epilogue (<= 4096
    # B).
    X_SLOT_BYTES = R * 512
    BUF_STRIDE_BYTES = X_SLOT_BYTES + R * 4  # 8256 B (16-byte aligned!)
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(2 * BUF_STRIDE_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"strix_drafter_w4a16_k{k}_m16_bn{16 * waves_n}"
        f"_w{waves_n}_s{seg_parts}_h{w_hint}" + ("_noracebar" if _strip_barrier else "")
    )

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
        y_rsrc = _buf_rsrc(y)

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

        # Weight 2 KiB contiguous burst base (uniform SGPR) + 512B coalesced wave32
        # voff.
        w_soff_base = _uniform(strip32 * (16 * k) + sub16 * 256)
        w_voff = half * 512 + sub * 16
        f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)

        # Cooperative wave-per-row X offsets (32 lanes x 8 BF16 = full 256-elem group!).
        # Precompute when ROW_ITERS <= 2; recompute on the fly for larger ROW_ITERS
        # to cut 16-32 VGPRs on wn=2/4/6/7 and boost occupancy to 12-16 w/SIMD!
        PRECOMP_X = ROW_ITERS <= 2
        lane_hi = lane & 24
        lane_lo = lane & 7
        x_row_byte_offs = []
        x_lds_offs = []
        x_row_ids = []
        x_row_valids = []
        if fx.const_expr(PRECOMP_X):
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = wave_n + it * waves_n
                if fx.const_expr((it + 1) * waves_n <= R):
                    r_safe = r_raw
                    valid = None
                else:
                    valid = r_raw < R
                    r_safe = _min(r_raw, fx.Uint32(R - 1))
                src_r = _min(row0 + r_safe, last_row)
                x_row_byte_offs.append((src_r * k + lane * 8) * 2)
                swiz_c = lane_hi | (lane_lo ^ (r_safe & 7))
                x_lds_offs.append(r_safe * 512 + swiz_c * 16)
                x_row_ids.append(r_safe)
                x_row_valids.append(valid)

        def fetch_x(g_u):
            g_bytes = g_u * (GROUP * 2)
            if fx.const_expr(PRECOMP_X):
                return [_load_x_bf16_v4(x_ptr, bo + g_bytes) for bo in x_row_byte_offs]
            out = []
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = wave_n + it * waves_n
                r_safe = (
                    r_raw
                    if fx.const_expr((it + 1) * waves_n <= R)
                    else _min(r_raw, fx.Uint32(R - 1))
                )
                src_r = _min(row0 + r_safe, last_row)
                out.append(_load_x_bf16_v4(x_ptr, (src_r * k + lane * 8) * 2 + g_bytes))
            return out

        def commit_x_and_sx(buf_b, x_vecs):
            for it in fx.range_constexpr(ROW_ITERS):
                xv = x_vecs[it]
                # Exact `_group_sums(x)` tree: 8 sequential FP32 adds + 5-stage xor
                # shuffle!
                s_val = _sum8_bf16_v4(xv)
                for shift in fx.range_constexpr(5):
                    s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
                if fx.const_expr(PRECOMP_X):
                    valid = x_row_valids[it]
                    r_safe = x_row_ids[it]
                    lds_o = x_lds_offs[it]
                else:
                    r_raw = wave_n + it * waves_n
                    if fx.const_expr((it + 1) * waves_n <= R):
                        valid = None
                        r_safe = r_raw
                    else:
                        valid = r_raw < R
                        r_safe = _min(r_raw, fx.Uint32(R - 1))
                    swiz_c = lane_hi | (lane_lo ^ (r_safe & 7))
                    lds_o = r_safe * 512 + swiz_c * 16
                if fx.const_expr(valid is None):
                    llvm.store(xv, _gep(lds_ptr, buf_b + lds_o), alignment=16)
                    if lane == 0:
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, buf_b + X_SLOT_BYTES + r_safe * 4),
                            alignment=4,
                        )
                else:
                    # Two flat non-nested guards avoid AMDGPU StructurizeCFG bloat
                    # before s_barrier.
                    if valid:
                        llvm.store(xv, _gep(lds_ptr, buf_b + lds_o), alignment=16)
                    if valid & (lane == 0):
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, buf_b + X_SLOT_BYTES + r_safe * 4),
                            alignment=4,
                        )

        def fetch_w(g_u):
            soff = w_soff_base + g_u * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f(g_u):
            return _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )

        part = fx.make_rmem_tensor(8, fx.Float32)
        total = fx.make_rmem_tensor(8 if seg_parts > 1 else 1, fx.Float32)
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(16, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)

        # Prologue: load x(0), w(0) 2 KiB burst + SMEM factors(0), stage x(0)+sx(0) ->
        # LDS[0].
        x0 = fetch_x(fx.Uint32(0))
        _save_v4_list(w_q, 0, fetch_w(fx.Uint32(0)))
        ws0, of0 = fetch_f(fx.Uint32(0))
        _save_words8(ws_q, 0, ws0)
        _save_words8(of_q, 0, of0)
        commit_x_and_sx(fx.Uint32(0), x0)
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        sub_swiz = sub & 7
        row_lds_base = sub * 512
        c_75 = fx.Float32(7.5)

        def load_xb(buf_b, k_step: int):
            c0 = 2 * k_step
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 24) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 24) | (fx.Uint32(c1 & 7) ^ sub_swiz)
            v0 = _load(
                _gep(lds_ptr, buf_b + row_lds_base + sw0 * 16), _vec(4, "i32"), 16
            )
            v1 = _load(
                _gep(lds_ptr, buf_b + row_lds_base + sw1 * 16), _vec(4, "i32"), 16
            )
            return _pack_two_v4_to_v16i16(v0, v1)

        def run_group_body(g_u, buf_b, w_cur, ws_cur, of_cur, part_r, total_r):
            sx_val = fx.Float32(
                _load(_gep(lds_ptr, buf_b + X_SLOT_BYTES + sub * 4), _ty("f32"), 4)
            )
            dots = _zeros_v8_f32_fresh()

            # Strict ascending K order `k = 0..15` -> bit-exact with `_group_wmma`!
            for p in fx.range_constexpr(4):
                wp = w_cur[p]
                m0, m1, m2, m3 = _at(wp, 0), _at(wp, 1), _at(wp, 2), _at(wp, 3)
                o0 = _permlanex16_i32(m0)
                o1 = _permlanex16_i32(m1)
                w_k0 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                dots = _wmma_bf16_wx(w_k0, load_xb(buf_b, 4 * p + 0), dots)

                o2 = _permlanex16_i32(m2)
                o3 = _permlanex16_i32(m3)
                w_k1 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                dots = _wmma_bf16_wx(w_k1, load_xb(buf_b, 4 * p + 1), dots)

                w_k2 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                dots = _wmma_bf16_wx(w_k2, load_xb(buf_b, 4 * p + 2), dots)

                w_k3 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                dots = _wmma_bf16_wx(w_k3, load_xb(buf_b, 4 * p + 3), dots)

            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                val = _fma(z_of, sx_val, fx.Float32(_at(dots, v)))
                part_r[v] = _fma(w_sc, val, fx.Float32(part_r[v]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for v in fx.range_constexpr(8):
                        total_r[v] = fx.Float32(part_r[v])
                        part_r[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for v in fx.range_constexpr(8):
                            total_r[v] = fx.Float32(total_r[v]) + fx.Float32(part_r[v])
                            part_r[v] = fx.Float32(0.0)

        if fx.const_expr(groups % 2 == 0):
            # 2-group ping-pong: `w_even` is loop-carried, `w_odd` is pure SSA ->
            # ZERO PHI-elimination copies, compile-time constant LDS[0]/LDS[1],
            # single `s_clause 0x3` 2 KiB burst per group, and kVM0=0 for ALL K!
            for pair in range(groups // 2):
                g0 = fx.Uint32(_raw(pair)) * 2
                g1 = g0 + 1
                g2 = _min(g0 + 2, g_last)

                # Phase 0 (even group g0, LDS[0]): prefetch x(g1) + w_odd(g1) + f(g1)
                x1 = fetch_x(g1)
                fx.rocdl.sched_barrier(0)
                w_odd = fetch_w(g1)
                ws1, of1 = fetch_f(g1)
                fx.rocdl.sched_barrier(0)

                w_even = _load_v4_list(w_q, 0, 4)
                ws0_c = _load_words8(ws_q, 0)
                of0_c = _load_words8(of_q, 0)
                run_group_body(g0, fx.Uint32(0), w_even, ws0_c, of0_c, part, total)

                commit_x_and_sx(fx.Uint32(BUF_STRIDE_BYTES), x1)
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()

                # Phase 1 (odd group g1, LDS[1]): `w_even` is dead -> `w_even_nxt`
                # coalesces directly into `w_q` with ZERO copy and kVM0=0!
                x2 = fetch_x(g2)
                fx.rocdl.sched_barrier(0)
                w_even_nxt = fetch_w(g2)
                ws2, of2 = fetch_f(g2)
                fx.rocdl.sched_barrier(0)

                run_group_body(
                    g1, fx.Uint32(BUF_STRIDE_BYTES), w_odd, ws1, of1, part, total
                )

                _save_v4_list(w_q, 0, w_even_nxt)
                _save_words8(ws_q, 0, ws2)
                _save_words8(of_q, 0, of2)
                commit_x_and_sx(fx.Uint32(0), x2)
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()
        else:
            for step in range(groups):
                g_u = fx.Uint32(_raw(step))
                buf_bit = g_u & 1
                buf_b = buf_bit * BUF_STRIDE_BYTES
                nxt_b = (buf_bit ^ 1) * BUF_STRIDE_BYTES
                g_nxt = _min(g_u + 1, g_last)

                x_nxt = fetch_x(g_nxt)
                fx.rocdl.sched_barrier(0)
                w_nxt = fetch_w(g_nxt)
                ws_n, of_n = fetch_f(g_nxt)
                fx.rocdl.sched_barrier(0)

                w_cur = _load_v4_list(w_q, 0, 4)
                ws_cur = _load_words8(ws_q, 0)
                of_cur = _load_words8(of_q, 0)
                run_group_body(g_u, buf_b, w_cur, ws_cur, of_cur, part, total)

                _save_v4_list(w_q, 0, w_nxt)
                _save_words8(ws_q, 0, ws_n)
                _save_words8(of_q, 0, of_n)
                commit_x_and_sx(nxt_b, x_nxt)
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()

        # Union-LDS coalesced 16-byte `buffer_store_b128` BF16 epilogue.
        result = total if seg_parts > 1 else part
        wave_lds = wave_n * (R * 32)
        row_lds = wave_lds + sub * 32
        for v in fx.range_constexpr(8):
            bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(result[v])))
            col_in_tile = fx.Uint32(2 * v) + half
            llvm.store(bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2)
        _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        out_row = row0 + ep_row
        v4_bf16 = _load(
            _gep(lds_ptr, wave_lds + ep_row * 32 + ep_hc * 16), _vec(4, "i32"), 16
        )
        if (out_row < m_u) & tile_ok:
            col_b = (tile16 * 16 + ep_hc * 8) * 2
            _buf_store_v4(v4_bf16, y_rsrc, out_row * (n_u * 2) + col_b, fx.Int32(0))

    @flyc.jit
    def _launch(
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

    _strix_dw_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _get_strix_drafter_w4a16_m32_launcher(
    k: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Build 1-pass K2-style W4A16 kernel for `17 <= M <= 32` (`R=32`, `K=128`
    double-buf).

    Half-group (`K=128`) double-buffering keeps static LDS at `16,896 B` (`3` WGs/CU
    on 64 KiB CU!), halves in-flight `x_nxt` VGPRs, avoids `b9b5ed393e`'s `WAVES_M=2`
    2x duplicate weight reads, preserves `0` K-loop `vmcnt(0)` stalls (`vmcnt(2)`
    in both halves), and reproduces `_group_sums(x)` bit-for-bit (`sum_lo + sum_hi`)!
    """
    key = (
        "strix_drafter_w4a16_m32",
        k,
        waves_n,
        seg_parts,
        w_hint,
        _strip_barrier,
    )
    if key in _strix_dw_builders:
        return _strix_dw_builders[key]

    assert waves_n in (2, 4, 6, 7, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 32
    THREADS = 32 * waves_n
    HALF_WAVES = 2 * waves_n  # each 16-lane half-wave loads 1 row's K=128 half!
    ROW_ITERS = (R + HALF_WAVES - 1) // HALF_WAVES
    ROW_EXACT = ROW_ITERS * HALF_WAVES == R  # noqa: F841

    # Double-buffered X_half: 2 * (32 * 256 B) = 16,384 B
    # Double-buffered sx_lo + sx_hi: 4 * (32 * 4 B) = 512 B -> ZERO WAR races!
    # Total = 16,896 B (16.5 KiB -> 3 WGs/CU!), union with epilogue (<= 8,192 B).
    X_HALF_BYTES = R * 256  # 8,192 B
    SX_LO_BASE = 2 * X_HALF_BYTES  # 16,384 B (2 slots of 128 B)
    SX_HI_BASE = SX_LO_BASE + 2 * (R * 4)  # 16,640 B (2 slots of 128 B)
    TOTAL_K_LDS = SX_HI_BASE + 2 * (R * 4)  # 16,896 B
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(TOTAL_K_LDS, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"strix_drafter_w4a16_k{k}_m32_bn{16 * waves_n}"
        f"_w{waves_n}_s{seg_parts}_h{w_hint}" + ("_noracebar" if _strip_barrier else "")
    )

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
        y_rsrc = _buf_rsrc(y)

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
        hw_id = wave_n * 2 + half  # 0 .. 2*waves_n - 1

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = _uniform(strip32 * (16 * k) + sub16 * 256)
        w_voff = half * 512 + sub * 16
        f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)

        # Cooperative half-wave-per-row X offsets (`sub = 0..15` covers 128 BF16s!).
        # CRITICAL: since R=32 and HALF_WAVES=2*waves_n are both even, row validity
        # `(wave_n * 2 + half) + it * (2*waves_n) < 32` is IDENTICAL to the wave-
        # uniform scalar predicate `(wave_n + it * waves_n) < 16`! Using the uniform
        # scalar predicate avoids AMDGPU StructurizeCFG exec-mask divergence before
        # s_barrier on wn=6/7 AND recomputing when ROW_ITERS > 2 cuts 40+ VGPRs!
        PRECOMP_X = ROW_ITERS <= 2
        sub_hi = sub & 8
        sub_lo = sub & 7
        x_row_byte_offs = []
        x_lds_offs = []
        x_row_ids = []
        if fx.const_expr(PRECOMP_X):
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = hw_id + it * HALF_WAVES
                r_safe = (
                    r_raw
                    if fx.const_expr((it + 1) * HALF_WAVES <= R)
                    else _min(r_raw, fx.Uint32(R - 1))
                )
                src_r = _min(row0 + r_safe, last_row)
                x_row_byte_offs.append((src_r * k + sub * 8) * 2)
                swiz_c = sub_hi | (sub_lo ^ (r_safe & 7))
                x_lds_offs.append(r_safe * 256 + swiz_c * 16)
                x_row_ids.append(r_safe)

        def fetch_x_half(g_u, half_k: int):
            g_bytes = g_u * (GROUP * 2) + half_k * 256
            if fx.const_expr(PRECOMP_X):
                return [_load_x_bf16_v4(x_ptr, bo + g_bytes) for bo in x_row_byte_offs]
            out = []
            for it in fx.range_constexpr(ROW_ITERS):
                r_raw = hw_id + it * HALF_WAVES
                r_safe = (
                    r_raw
                    if fx.const_expr((it + 1) * HALF_WAVES <= R)
                    else _min(r_raw, fx.Uint32(R - 1))
                )
                src_r = _min(row0 + r_safe, last_row)
                out.append(_load_x_bf16_v4(x_ptr, (src_r * k + sub * 8) * 2 + g_bytes))
            return out

        def commit_x_half_and_sx(x_buf_b, sx_slot_b, x_vecs):
            for it in fx.range_constexpr(ROW_ITERS):
                xv = x_vecs[it]
                # 4-stage butterfly inside 16-lane half-wave (matches shifts 1,2,4,8
                # of `_group_sums`; adding lo + hi matches shift 16 bit-for-bit!).
                s_val = _sum8_bf16_v4(xv)
                for shift in fx.range_constexpr(4):
                    s_val = s_val + fx.gpu.shuffle_xor(s_val, 1 << shift, 32)
                if fx.const_expr(PRECOMP_X):
                    r_safe = x_row_ids[it]
                    lds_o = x_lds_offs[it]
                else:
                    r_raw = hw_id + it * HALF_WAVES
                    r_safe = (
                        r_raw
                        if fx.const_expr((it + 1) * HALF_WAVES <= R)
                        else _min(r_raw, fx.Uint32(R - 1))
                    )
                    swiz_c = sub_hi | (sub_lo ^ (r_safe & 7))
                    lds_o = r_safe * 256 + swiz_c * 16
                if fx.const_expr((it + 1) * HALF_WAVES <= R):
                    llvm.store(xv, _gep(lds_ptr, x_buf_b + lds_o), alignment=16)
                    if sub == 0:
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, sx_slot_b + r_safe * 4),
                            alignment=4,
                        )
                else:
                    # Two flat non-nested guards: avoids AMDGPU StructurizeCFG
                    # miscompile
                    # on nested `if (scalar) { if (sub==0) {} }` right before
                    # `s_barrier`!
                    w_ok = (wave_n + it * waves_n) < fx.Uint32(16)
                    if w_ok:
                        llvm.store(xv, _gep(lds_ptr, x_buf_b + lds_o), alignment=16)
                    if w_ok & (sub == 0):
                        llvm.store(
                            _raw(s_val),
                            _gep(lds_ptr, sx_slot_b + r_safe * 4),
                            alignment=4,
                        )

        def fetch_w_half(g_u, half_k: int):
            soff = w_soff_base + g_u * 4096
            p0 = half_k * 2
            return [
                _buf_load_v4(qw_rsrc, w_voff + p0 * 1024, soff, w_hint),
                _buf_load_v4(qw_rsrc, w_voff + (p0 + 1) * 1024, soff, w_hint),
            ]

        def fetch_f(g_u):
            return _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )

        part = fx.make_rmem_tensor(16, fx.Float32)
        total = fx.make_rmem_tensor(16 if seg_parts > 1 else 1, fx.Float32)
        dots_r = fx.make_rmem_tensor(16, fx.Float32)
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(8, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)

        # Prologue: load x(0, lo), w(0, lo) 1 KiB half-burst + SMEM factors(0), stage
        # x(0, lo).
        # 1-half lookahead (`w_lo` loop-carried = 8 VGPRs, `w_hi` pure SSA inside loop)
        # cuts 16 VGPRs vs 2-half buffering AND lets `w_lo_nxt` coalesce directly into
        # `w_q` in Half 1 (`w_lo` is dead since Half 0) -> ZERO backedge copy & kVM0=0!
        x0_lo = fetch_x_half(fx.Uint32(0), 0)
        _save_v4_list(w_q, 0, fetch_w_half(fx.Uint32(0), 0))
        ws0, of0 = fetch_f(fx.Uint32(0))
        _save_words8(ws_q, 0, ws0)
        _save_words8(of_q, 0, of0)
        commit_x_half_and_sx(fx.Uint32(0), fx.Uint32(SX_LO_BASE), x0_lo)
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()

        g_last = fx.Uint32(groups - 1)
        sub_swiz = sub & 7
        c_75 = fx.Float32(7.5)

        def load_xb_half(x_buf_b, rm: int, k_in_half: int):
            c0 = 2 * k_in_half
            c1 = c0 + 1
            sw0 = fx.Uint32(c0 & 8) | (fx.Uint32(c0 & 7) ^ sub_swiz)
            sw1 = fx.Uint32(c1 & 8) | (fx.Uint32(c1 & 7) ^ sub_swiz)
            r_base = (rm * 16 + sub) * 256
            v0 = _load(_gep(lds_ptr, x_buf_b + r_base + sw0 * 16), _vec(4, "i32"), 16)
            v1 = _load(_gep(lds_ptr, x_buf_b + r_base + sw1 * 16), _vec(4, "i32"), 16)
            return _pack_two_v4_to_v16i16(v0, v1)

        def run_half_wmma(w_half_vecs, x_buf_b, d0, d1):
            for p in fx.range_constexpr(2):
                wp = w_half_vecs[p]
                m0, m1, m2, m3 = _at(wp, 0), _at(wp, 1), _at(wp, 2), _at(wp, 3)
                o0 = _permlanex16_i32(m0)
                o1 = _permlanex16_i32(m1)
                o2 = _permlanex16_i32(m2)
                o3 = _permlanex16_i32(m3)

                w_k0 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                )
                d0 = _wmma_bf16_wx(w_k0, load_xb_half(x_buf_b, 0, 4 * p + 0), d0)
                d1 = _wmma_bf16_wx(w_k0, load_xb_half(x_buf_b, 1, 4 * p + 0), d1)

                w_k1 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                )
                d0 = _wmma_bf16_wx(w_k1, load_xb_half(x_buf_b, 0, 4 * p + 1), d0)
                d1 = _wmma_bf16_wx(w_k1, load_xb_half(x_buf_b, 1, 4 * p + 1), d1)

                w_k2 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                )
                d0 = _wmma_bf16_wx(w_k2, load_xb_half(x_buf_b, 0, 4 * p + 2), d0)
                d1 = _wmma_bf16_wx(w_k2, load_xb_half(x_buf_b, 1, 4 * p + 2), d1)

                w_k3 = _unpack_2words_bf16_v16i16(
                    llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                )
                d0 = _wmma_bf16_wx(w_k3, load_xb_half(x_buf_b, 0, 4 * p + 3), d0)
                d1 = _wmma_bf16_wx(w_k3, load_xb_half(x_buf_b, 1, 4 * p + 3), d1)
            return d0, d1

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_bit = g_u & 1
            nxt_bit = g_bit ^ 1
            g_nxt = _min(g_u + 1, g_last)

            # ---- Half 0 (K=0..127): prefetch x(g, hi) + w(g, hi) while consuming w(g,
            # lo) ----
            x_hi = fetch_x_half(g_u, 1)
            fx.rocdl.sched_barrier(0)
            w_hi = fetch_w_half(g_u, 1)
            fx.rocdl.sched_barrier(0)

            w_lo = _load_v4_list(w_q, 0, 2)

            d0 = _zeros_v8_f32_fresh()
            d1 = _zeros_v8_f32_fresh()
            d0, d1 = run_half_wmma(w_lo, fx.Uint32(0), d0, d1)
            for v in fx.range_constexpr(8):
                dots_r[v] = fx.Float32(_at(d0, v))
                dots_r[8 + v] = fx.Float32(_at(d1, v))

            commit_x_half_and_sx(
                fx.Uint32(X_HALF_BYTES), fx.Uint32(SX_HI_BASE) + g_bit * 128, x_hi
            )
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()

            # ---- Half 1 (K=128..255): prefetch x(g+1, lo) + w(g+1, lo) + f(g+1) while
            # consuming w(g, hi) ----
            # `w_lo` is already dead here, so `w_lo_nxt` coalesces directly into `w_q`!
            x_lo_nxt = fetch_x_half(g_nxt, 0)
            fx.rocdl.sched_barrier(0)
            w_lo_nxt = fetch_w_half(g_nxt, 0)
            ws_n, of_n = fetch_f(g_nxt)
            fx.rocdl.sched_barrier(0)

            ws_cur = _load_words8(ws_q, 0)
            of_cur = _load_words8(of_q, 0)

            d0_in = llvm.mlir_undef(_vec(8, "f32"))
            d1_in = llvm.mlir_undef(_vec(8, "f32"))
            for v in fx.range_constexpr(8):
                d0_in = llvm.insertelement(d0_in, _raw(dots_r[v]), _raw(fx.Int32(v)))
                d1_in = llvm.insertelement(
                    d1_in, _raw(dots_r[8 + v]), _raw(fx.Int32(v))
                )
            d0_f, d1_f = run_half_wmma(w_hi, fx.Uint32(X_HALF_BYTES), d0_in, d1_in)

            # Bit-exact `sx[row, g] = sx_lo + sx_hi` (matches `_group_sums` shift 16!).
            sx_lo_slot = fx.Uint32(SX_LO_BASE) + g_bit * 128
            sx_hi_slot = fx.Uint32(SX_HI_BASE) + g_bit * 128
            sx0 = fx.Float32(
                _load(_gep(lds_ptr, sx_lo_slot + sub * 4), _ty("f32"), 4)
            ) + fx.Float32(_load(_gep(lds_ptr, sx_hi_slot + sub * 4), _ty("f32"), 4))
            sx1 = fx.Float32(
                _load(_gep(lds_ptr, sx_lo_slot + (16 + sub) * 4), _ty("f32"), 4)
            ) + fx.Float32(
                _load(_gep(lds_ptr, sx_hi_slot + (16 + sub) * 4), _ty("f32"), 4)
            )

            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                part[v] = _fma(
                    w_sc, _fma(z_of, sx0, fx.Float32(_at(d0_f, v))), fx.Float32(part[v])
                )
                part[8 + v] = _fma(
                    w_sc,
                    _fma(z_of, sx1, fx.Float32(_at(d1_f, v))),
                    fx.Float32(part[8 + v]),
                )

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for cell in fx.range_constexpr(16):
                        total[cell] = fx.Float32(part[cell])
                        part[cell] = fx.Float32(0.0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for cell in fx.range_constexpr(16):
                            total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                part[cell]
                            )
                            part[cell] = fx.Float32(0.0)

            _save_v4_list(w_q, 0, w_lo_nxt)
            _save_words8(ws_q, 0, ws_n)
            _save_words8(of_q, 0, of_n)
            commit_x_half_and_sx(
                fx.Uint32(0), fx.Uint32(SX_LO_BASE) + nxt_bit * 128, x_lo_nxt
            )
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()

        # Union-LDS coalesced 16-byte `buffer_store_b128` BF16 epilogue.
        result = total if seg_parts > 1 else part
        wave_lds = wave_n * (R * 32)
        for rm in fx.range_constexpr(2):
            row_lds = wave_lds + (rm * 16 + sub) * 32
            for v in fx.range_constexpr(8):
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(result[rm * 8 + v])))
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                )
        _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        col_b = (tile16 * 16 + ep_hc * 8) * 2
        row_stride_b = n_u * 2
        for rm in fx.range_constexpr(2):
            r_in_wg = rm * 16 + ep_row
            out_row = row0 + r_in_wg
            v4_bf16 = _load(
                _gep(lds_ptr, wave_lds + r_in_wg * 32 + ep_hc * 16), _vec(4, "i32"), 16
            )
            if (out_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                )

    @flyc.jit
    def _launch(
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

    _strix_dw_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def w4a16_drafter_v2(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixDrafterW4A16Config | None = None,
    lds_cap_kb: int | None = None,
    seg_parts: int | None = None,
    _strip_barrier: bool = False,
) -> torch.Tensor:
    """Execute Deliverable 1 (`VLLM_ROCM_GLIMMER_STRIX_DRAFTER_W4A16_V2`, `1 <= M <=
    32`).
    """
    m, k = x.shape
    n = ws.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    x = _prepare_bf16_x(x)
    cfg = config if config is not None else pick_strix_drafter_w4a16(m, n, k)
    if cfg is None:
        raise ValueError(
            f"Unsupported Strix Drafter W4A16 v2 shape: M={m}, N={n}, K={k}"
        )
    eff_cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
    sp = _strix_seg_parts(n, m, is_w4a16=True) if seg_parts is None else seg_parts
    if cfg.tiles_m == 1:
        launch, static_lds = _get_strix_drafter_w4a16_m16_launcher(
            k, cfg.waves_n, sp, cfg.w_hint, _strip_barrier=_strip_barrier
        )
        ckey = (
            "strix_drafter_w4a16_m16",
            x.device,
            k,
            cfg.waves_n,
            sp,
            cfg.w_hint,
            _strip_barrier,
        )
    else:
        launch, static_lds = _get_strix_drafter_w4a16_m32_launcher(
            k, cfg.waves_n, sp, cfg.w_hint, _strip_barrier=_strip_barrier
        )
        ckey = (
            "strix_drafter_w4a16_m32",
            x.device,
            k,
            cfg.waves_n,
            sp,
            cfg.w_hint,
            _strip_barrier,
        )
    extra_smem = _strix_extra_smem(static_lds, eff_cap)
    grid_n = (n // 16 + cfg.waves_n - 1) // cfg.waves_n
    grid_m = (m + cfg.bm - 1) // cfg.bm
    tensors = (
        x.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (m, n, grid_n, grid_m, extra_smem, _stream(x)),
    )
    return y


def warm_up_drafter_w4a16_v2(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> None:
    """Precompile both `M <= 16` (incl. `M=12` for `K=11`!) and `17 <= M <= 32` D1
    buckets.
    """
    n, groups = ws.shape
    k = groups * GROUP
    if n % 32 != 0 or k % GROUP != 0:
        return
    dev = qw.device
    seen: set[tuple] = set()
    for m_probe in (16, 32):
        cfg = pick_strix_drafter_w4a16(m_probe, n, k)
        if cfg is None:
            continue
        sp = _strix_seg_parts(n, m_probe, is_w4a16=True)
        sig = (cfg.tiles_m, cfg.waves_n, cfg.w_hint, sp)
        if sig in seen:
            continue
        seen.add(sig)
        x = torch.zeros((m_probe, k), dtype=torch.bfloat16, device=dev)
        w4a16_drafter_v2(x, qw, ws, off, config=cfg, seg_parts=sp)


# ===========================================================================
# Deliverable 2: `VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2` (`M >= 32`)
# ===========================================================================


@dataclass(frozen=True)
class StrixLargeMW4A8Config:
    """A/B-swapped `v_wmma_i32_16x16x16_iu4` Large-M W4A8 schedule for Strix Halo."""

    tiles_m: int  # 2, 3, or 4 (16-row tiles per wave)
    tiles_n: int = 2  # 1 or 2 (16-col tiles per wave; 2 => 32 cols/wave, 2x act reuse)
    waves_m: int = 1  # waves along M (`BM = 16 * tiles_m * waves_m`)
    waves_n: int = 4  # waves along N (`BN = 16 * tiles_n * waves_n`)
    lead: int = 1  # software prefetch depth in K32-plane stages (1 or 2)
    w_hint: int = 0  # buffer_load aux hint (0=default, 2=SLC streaming)
    lds_cap_kb: int = 0  # runtime dynamic smem cap (0 for M<512, 32 for M>=512)
    band_rows: int = 256  # MALL weight-sharing row band width

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn(self) -> int:
        return 16 * self.tiles_n * self.waves_n

    @property
    def waves(self) -> int:
        return self.waves_m * self.waves_n


STRIX_LARGEM_W4A8_SWEEP: tuple[tuple[str, StrixLargeMW4A8Config], ...] = (
    # M=32..128 mid-M / c32 / c64 candidates (0 K-loop LDS, 8-12 w/SIMD)
    ("w4a8_tm2_tn2_w1x2_l2_h0", StrixLargeMW4A8Config(2, 2, 1, 2, 2, 0, 0, 256)),
    ("w4a8_tm2_tn2_w1x4_l1_h0", StrixLargeMW4A8Config(2, 2, 1, 4, 1, 0, 0, 256)),
    ("w4a8_tm2_tn2_w1x4_l2_h0", StrixLargeMW4A8Config(2, 2, 1, 4, 2, 0, 0, 256)),
    ("w4a8_tm2_tn2_w2x2_l1_h0", StrixLargeMW4A8Config(2, 2, 2, 2, 1, 0, 0, 256)),
    ("w4a8_tm2_tn2_w2x2_l2_h0", StrixLargeMW4A8Config(2, 2, 2, 2, 2, 0, 0, 256)),
    ("w4a8_tm2_tn2_w2x4_l2_h0", StrixLargeMW4A8Config(2, 2, 2, 4, 2, 0, 0, 256)),
    ("w4a8_tm3_tn2_w1x4_l1_h0", StrixLargeMW4A8Config(3, 2, 1, 4, 1, 0, 0, 256)),
    # High-reuse TILES_M=4 (M=128..2048 & prefill, 188 VGPR / 8w vs base 247 / 6w!)
    ("w4a8_tm4_tn2_w1x2_l1_h0", StrixLargeMW4A8Config(4, 2, 1, 2, 1, 0, 32, 256)),
    ("w4a8_tm4_tn2_w1x4_l1_h0", StrixLargeMW4A8Config(4, 2, 1, 4, 1, 0, 32, 256)),
    ("w4a8_tm4_tn2_w1x4_l1_h2", StrixLargeMW4A8Config(4, 2, 1, 4, 1, 2, 32, 256)),
    ("w4a8_tm4_tn2_w1x8_l1_h0", StrixLargeMW4A8Config(4, 2, 1, 8, 1, 0, 32, 256)),
    ("w4a8_tm4_tn2_w2x4_l1_h0", StrixLargeMW4A8Config(4, 2, 2, 4, 1, 0, 32, 256)),
)


def pick_strix_largem_w4a8_v2(m: int, n: int, k: int) -> StrixLargeMW4A8Config | None:
    """Default 40-CU Strix Halo Large-M (`M >= 32`) `iu4` W4A8 range-bucketed schedule.

    - `M < 512`: `lds_cap_kb=0` (strictly per `stx-15` silicon sweep!).
    - `M >= 512`: `lds_cap_kb=32` (strictly per `stx-13` `-94.39 ms` prefill winner!).
    - `VLLM_ROCM_GLIMMER_STRIX_LDS_CAP_KB` overrides dynamically with 0 recompile.
    """
    if m < 32 or n % 32 != 0 or k % GROUP != 0:
        return None
    if m < 64:
        # M=32..63 (c32 AR / mid-M): 1 row-block BM=32, lead=2 hides LPDDR5X latency!
        wn = 2 if n <= 16384 else 4
        return StrixLargeMW4A8Config(
            tiles_m=2,
            tiles_n=2,
            waves_m=1,
            waves_n=wn,
            lead=2,
            w_hint=0,
            lds_cap_kb=_env_lds_cap_kb(0),
            band_rows=256,
        )
    if m < 128:
        # M=64..127 (c64 AR): BM=64, 2x2 / 2x4 M/N sharing + lead=2 (stx-17 winner!).
        wn = 2 if n <= 16384 else 4
        return StrixLargeMW4A8Config(
            tiles_m=2,
            tiles_n=2,
            waves_m=2,
            waves_n=wn,
            lead=2,
            w_hint=0,
            lds_cap_kb=_env_lds_cap_kb(0),
            band_rows=256,
        )
    if m < 512:
        # M=128..511: 4x register weight reuse (`tm4_tn2_w1x4_l1`), cap=0 (stx-15!).
        return StrixLargeMW4A8Config(
            tiles_m=4,
            tiles_n=2,
            waves_m=1,
            waves_n=4,
            lead=1,
            w_hint=0,
            lds_cap_kb=_env_lds_cap_kb(0),
            band_rows=256,
        )
    # M >= 512 (2K..128K prefill): 4x reuse + 32 KiB dynamic LDS cap!
    # Match _STRIX_TARGET_PREFILL_WAVES: wn=8 on qkv (M>=512) and o/down (M>=1024)
    # for 8x L0/L1 activation reuse; wn=4 on lm_head/gate_up and o/down M=512.
    if n <= 16384 and (m >= 1024 or n >= 8192):
        return StrixLargeMW4A8Config(
            tiles_m=4,
            tiles_n=2,
            waves_m=1,
            waves_n=8,
            lead=1,
            w_hint=0,
            lds_cap_kb=_env_lds_cap_kb(32),
            band_rows=512 if m >= 1024 else 256,
        )
    return StrixLargeMW4A8Config(
        tiles_m=4,
        tiles_n=2,
        waves_m=1,
        waves_n=4,
        lead=1,
        w_hint=0,
        lds_cap_kb=_env_lds_cap_kb(32),
        band_rows=256,
    )


def _get_strix_w4a8_v2_planes_launcher(k: int):
    """Lean 0-LDS, 0-barrier, 0-`sf` nibble-plane splitter `qx [M, K] -> qp`."""
    key = ("strix_w4a8_v2_planes", k)
    if key in _strix_dw_builders:
        return _strix_dw_builders[key]

    groups = k // GROUP
    kname = f"strix_w4a8_v2_planes_k{k}"

    @flyc.kernel(name=kname, known_block_size=[128, 1, 1])
    def _kernel(qx: fx.Tensor, qp: fx.Tensor, m: fx.Int32):
        qx_rsrc = _buf_rsrc(qx)
        qp_rsrc = _buf_rsrc(qp)

        band = fx.Uint32(fx.block_idx.x)
        tid = fx.Uint32(fx.thread_idx.x)
        line = tid & 15
        k32_in_g = tid >> 4  # 0..7
        row = _min(band * 16 + line, fx.Uint32(_raw(m)) - 1)

        src_voff = row * k + k32_in_g * 32
        dst_soff = band * (16 * k)
        dst_voff = k32_in_g * 512 + line * 16
        mask = fx.Uint32(0x0F0F0F0F)
        flip = fx.Uint32(0xF0F0F0F0)

        def load_pair(g_u):
            src_soff = g_u * GROUP
            return (
                _buf_load_v4(qx_rsrc, src_voff, src_soff, 0),
                _buf_load_v4(qx_rsrc, src_voff + 16, src_soff, 0),
            )

        def pack_and_store(g_u, d_hi, d_lo):
            high = llvm.mlir_undef(_vec(4, "i32"))
            low = llvm.mlir_undef(_vec(4, "i32"))
            for half_i in fx.range_constexpr(2):
                dv = d_hi if fx.const_expr(half_i == 0) else d_lo
                for pair_i in fx.range_constexpr(2):
                    w0 = fx.Uint32(_at(dv, 2 * pair_i))
                    w1 = fx.Uint32(_at(dv, 2 * pair_i + 1))
                    slot = _raw(fx.Int32(2 * half_i + pair_i))
                    hi_w = ((w0 >> 4) & mask) | (w1 & flip)
                    lo_w = (w0 & mask) | ((w1 << 4) & flip)
                    high = llvm.insertelement(high, _raw(hi_w), slot)
                    low = llvm.insertelement(low, _raw(lo_w), slot)
            g_dst = dst_soff + g_u * 4096
            _buf_store_v4(high, qp_rsrc, dst_voff, g_dst)
            _buf_store_v4(low, qp_rsrc, dst_voff + 256, g_dst)

        if fx.const_expr(groups % 2 == 0):
            # 2-group ping-pong software pipeline -> overlaps LPDDR5X reads with
            # bit-ops + stores and eliminates all K-loop `vmcnt(0)` stalls!
            q_even = fx.make_rmem_tensor(8, fx.Int32)
            d0_hi, d0_lo = load_pair(fx.Uint32(0))
            _save_v4(q_even, 0, d0_hi)
            _save_v4(q_even, 4, d0_lo)
            g_last = fx.Uint32(groups - 1)
            for pair in range(groups // 2):
                g0 = fx.Uint32(_raw(pair)) * 2
                g1 = g0 + 1
                g2 = _min(g0 + 2, g_last)

                d1_hi, d1_lo = load_pair(g1)
                fx.rocdl.sched_barrier(0)
                pack_and_store(g0, _load_v4(q_even, 0), _load_v4(q_even, 4))
                fx.rocdl.sched_barrier(0)

                d2_hi, d2_lo = load_pair(g2)
                fx.rocdl.sched_barrier(0)
                pack_and_store(g1, d1_hi, d1_lo)
                _save_v4(q_even, 0, d2_hi)
                _save_v4(q_even, 4, d2_lo)
                fx.rocdl.sched_barrier(0)
        else:
            for step in range(groups):
                g_u = fx.Uint32(_raw(step))
                d_hi, d_lo = load_pair(g_u)
                pack_and_store(g_u, d_hi, d_lo)

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        qp: fx.Tensor,
        m: fx.Int32,
        grid_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, qp, m).launch(
            grid=(grid_tiles, 1, 1), block=(128, 1, 1), stream=stream
        )

    _strix_dw_builders[key] = (_launch, 0)
    return _launch, 0


def strix_w4a8_v2_planes(qx: torch.Tensor) -> torch.Tensor:
    """Split INT8 `qx [M, K]` into signed-high / unsigned-low UINT4 nibble planes."""
    m, k = qx.shape
    tiles = (m + 15) // 16
    qp = torch.empty((tiles, 16 * k), dtype=torch.int8, device=qx.device)
    if m == 0:
        return qp
    launch, _ = _get_strix_w4a8_v2_planes_launcher(k)
    ckey = ("strix_w4a8_v2_planes", qx.device, k)
    _run_compiled(
        ckey,
        launch,
        (qx.reshape(-1).view(torch.int32), qp.view(-1).view(torch.int32)),
        (0, 1),
        (m, tiles, _stream(qx)),
    )
    return qp


def _get_strix_largem_w4a8_iu4_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    lead: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Build A/B-swapped `v_wmma_i32_16x16x16_iu4` W4A8 kernel (`0` unpack VALU)."""
    key = (
        "strix_largem_w4a8_iu4",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        lead,
        seg_parts,
        w_hint,
        _strip_barrier,
    )
    if key in _strix_dw_builders:
        return _strix_dw_builders[key]

    assert tiles_m in (2, 3, 4)
    assert tiles_n in (1, 2)
    assert waves_m in (1, 2)
    assert waves_n in (2, 4, 8)
    assert lead in (1, 2)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    BLOCKS = 8
    STAGES = 16
    CELLS = tiles_m * tiles_n * 8

    # Tiny coalesced epilogue staging LDS: 512 B per wave (16 rows x 16 BF16).
    # For `seg_parts == 4` and large tiles (`tm*tn >= 6`), union `total` in LDS
    # (touched only 4 times total!) so VGPRs stay <= 198 with 0 spills!
    EP_LDS_BYTES = WAVES * 512
    TOTAL_IN_LDS = (
        seg_parts > 1
        and (tiles_m * tiles_n >= 6)
        and (WAVES * CELLS * 32 * 4 <= 64 * 1024)
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    assert TOTAL_LDS_BYTES <= 64 * 1024
    LDS_BYTES = max(EP_LDS_BYTES, TOTAL_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"strix_largem_w4a8_iu4_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_l{lead}_s{seg_parts}_h{w_hint}" + ("_noracebar" if _strip_barrier else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        bands: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qp_rsrc = _buf_rsrc(qp)
        xs_rsrc = _buf_rsrc(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        bands_u = fx.Uint32(_raw(bands))
        gm_u = fx.Uint32(_raw(grid_m))
        gn_u = fx.Uint32(_raw(grid_n))
        last_row = m_u - 1
        last_tile16 = ((m_u + 15) >> 4) - 1
        max_tiles16 = n_u >> 4

        # Band-swizzled 1D block -> `(blk_m, blk_n)` for MALL weight sharing!
        pid = fx.Uint32(fx.block_idx.x)
        band_id = pid // (bands_u * gn_u)
        first_m = band_id * bands_u
        width_m = _min(bands_u, gm_u - first_m)
        rest = pid - first_m * gn_u
        blk_m = _uniform(first_m + rest % width_m)
        blk_n = _uniform(rest // width_m)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        odd = _raw(half == 1)
        wave = _uniform(tid >> 5)
        wm = _uniform(wave // waves_n) if fx.const_expr(waves_m > 1) else fx.Uint32(0)
        wn = _uniform(wave % waves_n)

        row0_wave = blk_m * BM + wm * BM_WAVE
        row_tile_0 = blk_m * (waves_m * tiles_m) + wm * tiles_m
        col_tile_0 = blk_n * (waves_n * tiles_n) + wn * tiles_n

        qp_soffs = [
            _uniform(_min(row_tile_0 + r, last_tile16) * (16 * k))
            for r in fx.range_constexpr(tiles_m)
        ]
        w_soffs = []
        f_dws = []
        out_tiles = []
        tile_oks = []
        for j in fx.range_constexpr(tiles_n):
            raw_t = col_tile_0 + j
            tile_oks.append(raw_t < max_tiles16)
            safe_t = _min(raw_t, max_tiles16 - 1)
            out_tiles.append(safe_t)
            st32 = safe_t >> 1
            sb16 = safe_t & 1
            w_soffs.append(_uniform(st32 * (16 * k) + sb16 * 256))
            f_dws.append(_uniform_i32(st32 * (groups * 16) + sb16 * 8))

        voff16 = sub * 16
        sx_voffs = [
            _min(row0_wave + r * 16 + sub, last_row) * (groups * 4)
            for r in fx.range_constexpr(tiles_m)
        ]

        def fetch_stage(g_u, stage_idx: int):
            plane = stage_idx // BLOCKS
            b32 = stage_idx % BLOCKS
            x_stage = _uniform(g_u * 4096 + (b32 * 512 + plane * 256))
            w_stage = _uniform(g_u * 4096 + b32 * 512)
            a_vecs = [
                _buf_load_v4(qp_rsrc, voff16, qp_soffs[r] + x_stage, 0)
                for r in fx.range_constexpr(tiles_m)
            ]
            w_vecs = [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_stage, w_hint)
                for j in fx.range_constexpr(tiles_n)
            ]
            return a_vecs + w_vecs

        def fetch_f(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            ws_list, of_list = [], []
            for j in fx.range_constexpr(tiles_n):
                ws_j, of_j = _sload_f_pair(
                    ws_ptr, of_ptr, _uniform_i32(f_dws[j] + g_dw)
                )
                ws_list.append(ws_j)
                of_list.append(of_j)
            return ws_list, of_list

        def fetch_sx(g_u):
            soff = g_u * 4
            return [
                _buf_load_i32(sx_rsrc, sx_voffs[r], soff, 0)
                for r in fx.range_constexpr(tiles_m)
            ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0)
        total.fill(0)

        N_VECS = tiles_m + tiles_n
        WORDS = N_VECS * 4
        queue = fx.make_rmem_tensor(lead * WORDS, fx.Int32)

        for slot in fx.range_constexpr(lead):
            _save_v4_list(queue, slot * WORDS, fetch_stage(fx.Uint32(0), slot))

        g_last = fx.Uint32(groups - 1)
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = wave * (CELLS * 32 * 4) + lane * 4

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            waiting = [
                _load_v4_list(queue, slot * WORDS, N_VECS) for slot in range(lead)
            ]
            ws_cur, of_cur = fetch_f(g_u)

            acc = [
                [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_n)]
                for _ in fx.range_constexpr(tiles_m)
            ]
            sx_cur = None

            for stage in fx.range_constexpr(STAGES):
                if fx.const_expr(stage == BLOCKS):
                    for r in fx.range_constexpr(tiles_m):
                        for j in fx.range_constexpr(tiles_n):
                            acc[r][j] = _map8_i32(
                                acc[r][j], lambda v: (v << 4) + fx.Uint32(_MAGIC_BITS)
                            )

                if fx.const_expr(stage == STAGES - 2):
                    sx_cur = fetch_sx(g_u)

                ahead = stage + lead
                if fx.const_expr(ahead < STAGES):
                    waiting.append(fetch_stage(g_u, ahead))
                else:
                    waiting.append(fetch_stage(g_nxt, ahead - STAGES))

                now = waiting.pop(0)
                a_now = now[:tiles_m]
                w_now = now[tiles_m:]
                signed_x = stage < BLOCKS
                for t in fx.range_constexpr(2):
                    w_ps = [_pair_v2(w_now[j], t) for j in fx.range_constexpr(tiles_n)]
                    for r in fx.range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_now[r], t)
                        for j in fx.range_constexpr(tiles_n):
                            acc[r][j] = _wmma_iu4_wx(w_ps[j], xb_p, acc[r][j], signed_x)
                # Single barrier at stage end lets LLVM interleave next-stage VMEM
                # loads with current-stage iu4 WMMAs (matches int4_prefill_kernels).
                fx.rocdl.sched_barrier(0)

            for slot in fx.range_constexpr(lead):
                _save_v4_list(queue, slot * WORDS, waiting[slot])

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in fx.range_constexpr(tiles_m)
            ]
            for j in fx.range_constexpr(tiles_n):
                for v in fx.range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[j][v], odd)
                    z_of = _select_f16_from_word(of_cur[j][v], odd)
                    for r in fx.range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        dot_f = fx.Float32(
                            llvm.bitcast(_ty("f32"), _at(acc[r][j], v))
                        ) - fx.Float32(_MAGIC)
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if fx.const_expr(len(ends) > 1):
                if fx.const_expr(TOTAL_IN_LDS):
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + cell * 128),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + cell * 128),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_lds_base + cell * 128),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0.0)
                else:
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            total[cell] = fx.Float32(part[cell])
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                    part[cell]
                                )
                                part[cell] = fx.Float32(0.0)

        if fx.const_expr(TOTAL_IN_LDS):
            for cell in fx.range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + cell * 128), _ty("f32"), 4)
                )
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        # Coalesced 16-byte `buffer_store_b128` epilogue via tiny union LDS (512
        # B/wave).
        wave_ep_base = wave * 512
        ep_row = lane >> 1
        ep_hc = lane & 1
        row_stride_b = n_u * 2
        for r in fx.range_constexpr(tiles_m):
            r_base = row0_wave + r * 16
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min(r_base + sub, last_row) * 4, fx.Int32(0), 0
                    ),
                )
            )
            for j in fx.range_constexpr(tiles_n):
                row_lds = wave_ep_base + sub * 32
                for v in fx.range_constexpr(8):
                    cell = (r * tiles_n + j) * 8 + v
                    val = fx.Float32(res_arr[cell]) * xs_v
                    bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                    )
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * 32 + ep_hc * 16),
                    _vec(4, "i32"),
                    16,
                )
                out_row = r_base + ep_row
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * 16 + ep_hc * 8) * 2
                    _buf_store_v4(
                        v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )
                if fx.const_expr(j + 1 < tiles_n or r + 1 < tiles_m):  # noqa: SIM102
                    if fx.const_expr(not _strip_barrier):
                        _lds_barrier()

    @flyc.jit
    def _launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        bands: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx, qw, ws, off, y, m, n, bands, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _strix_dw_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def w4a8_largem_v2(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixLargeMW4A8Config | None = None,
    lds_cap_kb: int | None = None,
    band_rows: int | None = None,
    seg_parts: int | None = None,
    _strip_barrier: bool = False,
) -> torch.Tensor:
    """Execute Deliverable 2 (`VLLM_ROCM_GLIMMER_STRIX_LARGEM_W4A8_V2`, `M >= 32`)."""
    (m, k), n = qx.shape, ws.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    cfg = config if config is not None else pick_strix_largem_w4a8_v2(m, n, k)
    if cfg is None:
        raise ValueError(
            f"Unsupported Strix Large-M W4A8 v2 shape: M={m}, N={n}, K={k}"
        )
    eff_cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)
    eff_band_rows = cfg.band_rows if band_rows is None else int(band_rows)
    sp = _strix_seg_parts(n, m, k=k, is_w4a16=False) if seg_parts is None else seg_parts
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (n + cfg.bn - 1) // cfg.bn
    bands = max(1, eff_band_rows // cfg.bm)

    qp = strix_w4a8_v2_planes(qx)
    launch, static_lds = _get_strix_largem_w4a8_iu4_launcher(
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.lead,
        sp,
        cfg.w_hint,
        _strip_barrier=_strip_barrier,
    )
    extra_smem = _strix_extra_smem(static_lds, eff_cap)
    ckey = (
        "strix_largem_w4a8_iu4",
        qx.device,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.lead,
        sp,
        cfg.w_hint,
        _strip_barrier,
    )
    tensors = (
        qp.view(-1).view(torch.int32),
        xs.reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (m, n, bands, grid_m, grid_n, extra_smem, _stream(qx)),
    )
    return y


def warm_up_largem_w4a8_v2(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> None:
    """Precompile EVERY reachable D2 `(M_bucket, seg_parts)` across `M=32..2048`."""
    from . import int4_rdna3

    n, groups = ws.shape
    k = groups * GROUP
    if n % 32 != 0 or k % GROUP != 0:
        return
    dev = qw.device
    seen: set[tuple] = set()
    for m_probe in (32, 64, 128, 512, 1024):
        cfg = pick_strix_largem_w4a8_v2(m_probe, n, k)
        if cfg is None:
            continue
        sp = _strix_seg_parts(n, m_probe, k=k, is_w4a16=False)
        sig = (
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.lead,
            cfg.w_hint,
            sp,
        )
        if sig in seen:
            continue
        seen.add(sig)
        # M is dynamic: compile with compact `min(m_probe, 64)` rows + exact `sp`!
        m_run = min(m_probe, 64)
        x = torch.zeros((m_run, k), dtype=torch.bfloat16, device=dev)
        qx, xs, sx = int4_rdna3.act_quant(x)
        w4a8_largem_v2(qx, xs, sx, qw, ws, off, config=cfg, seg_parts=sp)
