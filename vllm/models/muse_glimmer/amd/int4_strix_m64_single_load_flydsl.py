# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-Load Paired-Plane Target W4A8 FlyDSL Kernels for Strix Halo (`gfx1151`).

Eliminates the 2x duplicate weight-load bottleneck in `strix_largem_iu4_swiglu`
and `strix_largem_w4a8_iu4` (which reload every `16x256` weight tile on BOTH
`plane=0` and `plane=1`), the 2x DRAM read on `down` (`BM=32` at `M=64`), the
171-VGPR (`6 w/SIMD`) occupancy collapse on `QKV`/`O`, and (in Design 2) the
entire separate `planes` kernel round-trip (`0.95 ms/round`) across all 5
target W4A8 projections (`gate+up`, `down`, `QKV`, `O`, `lm_head`) for
`M in {32, 48, 64, 96, 128, 256, 512, 1024, 2048}`.

Implements TWO genuinely different structural FlyDSL architectures (100% pure
native FlyDSL: ZERO Triton, ZERO HIP C++, ZERO inline asm, ZERO `s_buffer_load_b256`,
ZERO `permlanex16`, ZERO spills, literal `diff_bytes == 0` vs shipped `rc1-train6`
Strix Halo incumbents):

1. **Design 1 (`reg_paired` — Zero-Inner-Barrier Single-Load Direct-Register):**
   - Loops `b32 in 0..7` (NOT `stage in 0..15`), loading each `16x32` weight
     tile ONCE per K32 block (`16` weight `b128`s/group vs incumbent `32` =
     `2.0x` fewer weight VMEM loads!) and reusing the EXACT SAME in-register
     weight across BOTH `plane=0` (signed high nibble -> `acc_hi`) and
     `plane=1` (unsigned low nibble -> `acc_lo`) with interleaved `a_hi`/`a_lo`
     + next-`b32` weight prefetch.
   - `0` inner-loop barriers, `0` inner-loop LDS loads, `TOTAL_IN_LDS` for
     `seg_parts=4` (dropping `QKV`/`O`/`down` from `171` VGPRs `6 w/SIMD` to
     `<= 124` VGPRs `12 w/SIMD`, and `tn=1` variants to `<= 96` VGPRs
     `16 w/SIMD`!), and `BM=64`/`BM=128` (`1x` DRAM weight reads on `down`
     at `M=64` and `gate+up`/`down` at `M=128`!).
   - Supports both W4A8 GEMM (`down`, `QKV`, `O`, `lm_head`) and Fused
     `gate+up + SwiGLU + peaks + INT8 quant` (split-wave OR paired-wave).

2. **Design 2 (`alds_paired` — Zero-`planes` Cooperative On-The-Fly A-LDS +
   Single-Load Direct-Register Weights):**
   - Eliminates `strix_largem_planes` / `gfx11_v3_planes` / `strix_w4a8_v2_planes`
     COMPLETELY (`-0.95 ms/round`!) by reading raw INT8 `qx [M, K]` directly!
   - Cooperative double-buffered `A`-ONLY LDS (`K_STAGE=64` -> only `4` barriers
     per 256-K group, `16 KiB` LDS for `BM=64` or `32 KiB` for `BM=128`),
     splitting `qx -> (hi_s4, lo_u4)` on-the-fly in registers (`1` `bload128` +
     `6` VALU/thread/stage for `BM=64`) with 0-bank-conflict `ds_store_b64` ->
     broadcast `ds_load_b128` (`dsL/WMMA = 0.25`, 2x lower LDS traffic than
     `v4_ab`'s `0.50`!).
   - Weights are NEVER staged through LDS: every wave loads its `16x32` weight
     tile ONCE directly into registers (shared in L0/L1 across `wm=0..waves_m-1`)
     and executes `TM * 2` (`4` to `8`) `iu4` WMMAs per weight load!
   - For `gate+up + SwiGLU`: **Split-Wave Gate/Up** (`2M x 4N` = `8` waves/WG,
     `wn=0,1` Gate `32` cols each + `wn=2,3` Up `32` cols each -> pure single-
     matrix contiguous weight stream per wave, `<= 124` VGPRs `12 w/SIMD`,
     union-LDS SwiGLU+peaks epilogue with `0` extra LDS!).
   - Uses ROCm/plasm PR #144 N-panel MALL swizzle (`group_n`) and tunable
     `lds_cap_kb` (`0/16/32/48`).

Default-OFF switch: `VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD=0` with per-op /
per-shape override `VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC="auto"`.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr

from vllm import envs

from .int4_rdna3_kernels import (
    GROUP,
    _at,
    _base,
    _f32,
    _fma,
    _gep,
    _load,
    _raw,
    _stream,
    _ty,
    _vec,
)

_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000

_STRIX_TARGET_PREFILL_SHAPES = frozenset(
    {
        (39936, 6656),
        (6656, 19968),
        (8704, 6656),
        (6656, 4096),
        (202048, 6656),
    }
)

_builders: dict[tuple, tuple[Callable, int]] = {}
_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter: list[int] = [0]
_spec_cache: tuple[str, dict[str, str]] | None = None


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


def reset_cache() -> None:
    global _spec_cache
    _compiled.clear()
    _builders.clear()
    _compile_counter[0] = 0
    _spec_cache = None


# ---------------------------------------------------------------------------
# Pure Native FlyDSL Primitives (0 asm, 0 b256, 0 permlanex16)
# ---------------------------------------------------------------------------


def _min_u32(a, b) -> fx.Uint32:
    return fx.Uint32(arith.minui(_raw(fx.Uint32(a)), _raw(fx.Uint32(b))))


def _uniform_u32(v) -> fx.Uint32:
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(fx.Uint32(v))))


def _uniform_i32(v) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(fx.Int32(v))))


def _lds_barrier() -> None:
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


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


def _buf_store_v4(vec4, rsrc, voffset, soffset) -> None:
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _sload_f_pair(ws_ptr, of_ptr, dw_off):
    """Load 16 FP16 `ws` + 16 FP16 `off` via 4x `s_buffer_load_b128` (0 b256).

    Interleaving `w_lo`, `o_lo`, `sched_barrier(0)`, `w_hi`, `o_hi` keeps
    every IR op `count=4` and prevents LLVM LoadStoreVectorizer from merging
    into `s_buffer_load_b256` while keeping all 16 factor dwords in SGPRs.
    """
    off0 = _uniform_i32(dw_off)
    off4 = _uniform_i32(off0 + fx.Int32(4))
    w_lo = fx.rocdl.s_buffer_load(ws_ptr, off0, count=4)
    o_lo = fx.rocdl.s_buffer_load(of_ptr, off0, count=4)
    fx.rocdl.sched_barrier(0)
    w_hi = fx.rocdl.s_buffer_load(ws_ptr, off4, count=4)
    o_hi = fx.rocdl.s_buffer_load(of_ptr, off4, count=4)
    ws_v = (
        fx.Int32(w_lo[0]),
        fx.Int32(w_lo[1]),
        fx.Int32(w_lo[2]),
        fx.Int32(w_lo[3]),
        fx.Int32(w_hi[0]),
        fx.Int32(w_hi[1]),
        fx.Int32(w_hi[2]),
        fx.Int32(w_hi[3]),
    )
    of_v = (
        fx.Int32(o_lo[0]),
        fx.Int32(o_lo[1]),
        fx.Int32(o_lo[2]),
        fx.Int32(o_lo[3]),
        fx.Int32(o_hi[0]),
        fx.Int32(o_hi[1]),
        fx.Int32(o_hi[2]),
        fx.Int32(o_hi[3]),
    )
    return ws_v, of_v


def _wmma_iu4_wx(w_a, x_b, acc, signed_x: bool):
    """A/B-swapped GFX11 `iu4` WMMA (16x16x16): unsigned A=W u4, B=X nibble.

    Lane `l` (`sub = l & 15`, `half = l >> 4`) holds activation row `sub` and,
    in slot `v` (`0..7`), output column `2 * v + half`. ZERO unpack VALU!
    """
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=signed_x, clamp=False
    )


def _pair_v2(v4_i32, index: int):
    return llvm.shufflevector(
        _vec(2, "i32"), v4_i32, v4_i32, [2 * index, 2 * index + 1]
    )


def _zeros_v8_i32():
    """Runtime-opaque zero `<8 x i32>` accumulator for `v_wmma_i32_16x16x16_iu4`.

    Prevents upstream ROCm/LLVM 24 AMDGPU `V_WMMA_twoaddr` `zeroinitializer`
    coalescer miscompile AND reduces peak live VGPRs across unrolled K-loops
    (guaranteed 0 for all grids < 2^30).
    """
    z = _uniform_i32(fx.Int32(_raw(fx.Uint32(fx.block_idx.x) >> fx.Uint32(30))))
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(8):
        vec = llvm.insertelement(vec, _raw(z), _raw(fx.Int32(i)))
    return vec


def _split_qx_v4_to_nibble_v2(qx_v4):
    """Split 16 contiguous INT8 bytes (`v4i32`) into `(hi_s4, lo_u4)` `v2i32`.

    Exact `int4_rdna3.pack()` nibble order: low nibbles = K0..3, high = K4..7.
    """
    u32 = fx.Uint32
    mask = u32(0x0F0F0F0F)
    flip = u32(0xF0F0F0F0)
    d0 = u32(_at(qx_v4, 0))
    d1 = u32(_at(qx_v4, 1))
    d2 = u32(_at(qx_v4, 2))
    d3 = u32(_at(qx_v4, 3))
    hi0 = ((d0 >> u32(4)) & mask) | (d1 & flip)
    hi1 = ((d2 >> u32(4)) & mask) | (d3 & flip)
    lo0 = (d0 & mask) | ((d1 << u32(4)) & flip)
    lo1 = (d2 & mask) | ((d3 << u32(4)) & flip)
    v_hi = llvm.mlir_undef(_vec(2, "i32"))
    v_hi = llvm.insertelement(v_hi, _raw(hi0), _raw(fx.Int32(0)))
    v_hi = llvm.insertelement(v_hi, _raw(hi1), _raw(fx.Int32(1)))
    v_lo = llvm.mlir_undef(_vec(2, "i32"))
    v_lo = llvm.insertelement(v_lo, _raw(lo0), _raw(fx.Int32(0)))
    v_lo = llvm.insertelement(v_lo, _raw(lo1), _raw(fx.Int32(1)))
    return v_hi, v_lo


def _select_f16_from_word(word_i32, odd) -> fx.Float32:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _swiglu_bf16(g_acc, u_acc, xs_v, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna3.w4a8()` + `strix_largem_iu4_swiglu`."""
    g_bf = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(g_acc) * xs_v)))
    u_bf = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(u_acc) * xs_v)))
    exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf)))
    act = g_bf / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
    h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf))
    return h_raw, _f32(h_raw)


def _save_v4(rmem, offset: int, vec) -> None:
    for j in range_constexpr(4):
        rmem[offset + j] = fx.Int32(_at(vec, j))


def _load_v4(rmem, offset: int):
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        vec = llvm.insertelement(
            vec, _raw(fx.Int32(rmem[offset + j])), _raw(fx.Int32(j))
        )
    return vec


def _save_v4_list(rmem, offset: int, vecs) -> None:
    for i, vec in enumerate(vecs):
        _save_v4(rmem, offset + i * 4, vec)


def _load_v4_list(rmem, offset: int, count: int):
    return [_load_v4(rmem, offset + i * 4) for i in range_constexpr(count)]


def _extra_smem_bytes(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(int(lds_cap_kb), 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _strix_seg_parts(n: int, k: int, m: int | None = None) -> int:
    """Exact `rc1-train6` Strix Halo FP32 segment count for `diff_bytes == 0`."""
    if n > 16384:
        return 1
    if m is not None and m >= 512:
        if (
            envs.VLLM_ROCM_GLIMMER_INT4_PREFILL
            and envs.VLLM_ROCM_GLIMMER_STRIX_TILES
            and (n, k) in _STRIX_TARGET_PREFILL_SHAPES
        ):
            return 1
    return 4


def _segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _run_compiled(
    key, launch, tensors, dynamic_dims, runtime_args, *, waves_per_eu: int | None = None
) -> None:
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for idx in dynamic_dims:
        wrapped[idx].mark_shape_dynamic(0)
    if waves_per_eu is not None:
        with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
            compiled = flyc.compile(launch, *wrapped, *runtime_args)
    else:
        compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled


# ---------------------------------------------------------------------------
# Configuration Dataclasses & Named Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrixM64GemmConfig:
    """Schedule for Strix Halo (`gfx1151`) single-load paired-plane W4A8."""

    family: str  # "reg_paired" | "alds_paired"
    tiles_m: int  # 1, 2, or 4 (16*tiles_m rows/wave)
    tiles_n: int  # 1 or 2 (16*tiles_n cols/wave)
    waves_m: int  # 1, 2, or 4
    waves_n: int  # 2 or 4
    group_n: int = 4  # N-panel MALL swizzle width
    w_hint: int = 0  # 0 (default) or 2 (SLC)
    lds_cap_kb: int = 0  # 0, 16, 32, or 48 KiB residency cap
    waves_per_eu: int = 0  # 0 (LLVM default) or explicit hint (12/16)

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn(self) -> int:
        return 16 * self.tiles_n * self.waves_n

    @property
    def waves(self) -> int:
        return self.waves_m * self.waves_n


@dataclass(frozen=True)
class StrixM64SwiGluConfig:
    """Schedule for Strix Halo (`gfx1151`) single-load fused `gate+up+SwiGLU`."""

    family: str  # "reg_paired_sw" | "alds_paired_sw"
    tiles_m: int  # 1, 2, or 4
    tiles_n: int  # 1 or 2 (16*tiles_n output cols per Gate wave)
    waves_m: int  # 1, 2, or 4
    waves_n_out: int  # Gate waves along N (alds_paired_sw uses 2*waves_n_out total!)
    group_n: int = 4
    w_hint: int = 0
    lds_cap_kb: int = 0
    waves_per_eu: int = 0

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn_out(self) -> int:
        return 16 * self.tiles_n * self.waves_n_out


GEMM_CONFIGS: dict[str, StrixM64GemmConfig] = {
    # --- Design 1: `reg_paired` (0 barriers, 0 ds_load, 1x weight loads!) ---
    # 16 w/SIMD (<= 96 VGPR, 0 spills!) high-occupancy schedules:
    "reg_64x64_2x4_tn1_h0": StrixM64GemmConfig("reg_paired", 2, 1, 2, 4, 4, 0, 0, 16),
    "reg_64x64_2x4_tn1_h2": StrixM64GemmConfig("reg_paired", 2, 1, 2, 4, 4, 2, 0, 16),
    "reg_64x64_2x4_tn1_c32": StrixM64GemmConfig("reg_paired", 2, 1, 2, 4, 4, 0, 32, 16),
    "reg_64x32_2x2_tn1_h0": StrixM64GemmConfig("reg_paired", 2, 1, 2, 2, 4, 0, 0, 16),
    "reg_64x64_4x2_tm1_h0": StrixM64GemmConfig("reg_paired", 1, 2, 4, 2, 4, 0, 0, 16),
    "reg_64x64_4x2_tm1_h2": StrixM64GemmConfig("reg_paired", 1, 2, 4, 2, 4, 2, 0, 16),
    "reg_64x128_4x4_tm1_h0": StrixM64GemmConfig("reg_paired", 1, 2, 4, 4, 4, 0, 0, 16),
    "reg_64x128_4x4_tm1_h2": StrixM64GemmConfig("reg_paired", 1, 2, 4, 4, 4, 2, 0, 16),
    # 9-10 w/SIMD (0 spills!) 2x2 tile-reuse schedules (min W-loads/WMMA):
    "reg_64x64_2x2_tn2_h0": StrixM64GemmConfig("reg_paired", 2, 2, 2, 2, 4, 0, 0, 0),
    "reg_64x64_2x2_tn2_h2": StrixM64GemmConfig("reg_paired", 2, 2, 2, 2, 4, 2, 0, 0),
    "reg_64x64_2x2_tn2_c32": StrixM64GemmConfig("reg_paired", 2, 2, 2, 2, 4, 0, 32, 0),
    "reg_64x128_2x4_tn2_h0": StrixM64GemmConfig("reg_paired", 2, 2, 2, 4, 4, 0, 0, 0),
    "reg_64x128_2x4_tn2_h2": StrixM64GemmConfig("reg_paired", 2, 2, 2, 4, 4, 2, 0, 0),
    "reg_64x128_2x4_tn2_c32": StrixM64GemmConfig("reg_paired", 2, 2, 2, 4, 4, 0, 32, 0),
    # BM=128 (1x DRAM weight reads at M=128..2048!)
    "reg_128x64_2x4_tm4_h0": StrixM64GemmConfig("reg_paired", 4, 1, 2, 4, 4, 0, 0, 0),
    "reg_128x64_2x4_tm4_h2": StrixM64GemmConfig("reg_paired", 4, 1, 2, 4, 4, 2, 0, 0),
    "reg_128x64_2x4_tm4_c32": StrixM64GemmConfig("reg_paired", 4, 1, 2, 4, 4, 0, 32, 0),
    # --- Design 2: `alds_paired` (0 planes kernel, A-LDS + 1x reg weights!) ---
    # 16 w/SIMD (<= 96 VGPR, 0 spills!) schedules:
    "alds_64x64_2x4_tn1_h0": StrixM64GemmConfig("alds_paired", 2, 1, 2, 4, 4, 0, 0, 16),
    "alds_64x64_2x4_tn1_h2": StrixM64GemmConfig("alds_paired", 2, 1, 2, 4, 4, 2, 0, 16),
    "alds_64x64_2x4_tn1_c32": StrixM64GemmConfig("alds_paired", 2, 1, 2, 4, 4, 0, 32, 16),
    # 16 w/SIMD + dsL/WMMA=0.25 (`tm=1, tn=2`, only 8 KiB A-LDS!):
    "alds_64x64_4x2_tm1_h0": StrixM64GemmConfig("alds_paired", 1, 2, 4, 2, 4, 0, 0, 16),
    "alds_64x64_4x2_tm1_h2": StrixM64GemmConfig("alds_paired", 1, 2, 4, 2, 4, 2, 0, 16),
    "alds_64x64_4x2_tm1_c32": StrixM64GemmConfig("alds_paired", 1, 2, 4, 2, 4, 0, 32, 16),
    "alds_64x128_4x4_tm1_h0": StrixM64GemmConfig("alds_paired", 1, 2, 4, 4, 4, 0, 0, 16),
    "alds_64x128_4x4_tm1_h2": StrixM64GemmConfig("alds_paired", 1, 2, 4, 4, 4, 2, 0, 16),
    "alds_64x128_4x4_tm1_c32": StrixM64GemmConfig("alds_paired", 1, 2, 4, 4, 4, 0, 32, 16),
    # 9-10 w/SIMD (0 spills!) BM=64 x BN=128 (4x A-LDS reuse + 4 WMMAs/W!):
    "alds_64x128_2x4_tn2_h0": StrixM64GemmConfig("alds_paired", 2, 2, 2, 4, 4, 0, 0, 0),
    "alds_64x128_2x4_tn2_h2": StrixM64GemmConfig("alds_paired", 2, 2, 2, 4, 4, 2, 0, 0),
    "alds_64x128_2x4_tn2_c32": StrixM64GemmConfig("alds_paired", 2, 2, 2, 4, 4, 0, 32, 0),
    "alds_64x64_2x2_tn2_h0": StrixM64GemmConfig("alds_paired", 2, 2, 2, 2, 4, 0, 0, 0),
    "alds_64x64_2x2_tn2_h2": StrixM64GemmConfig("alds_paired", 2, 2, 2, 2, 4, 2, 0, 0),
    # BM=128 (1x DRAM at M=128..2048!):
    "alds_128x64_2x4_tm4_h0": StrixM64GemmConfig("alds_paired", 4, 1, 2, 4, 4, 0, 0, 0),
    "alds_128x64_2x4_tm4_h2": StrixM64GemmConfig("alds_paired", 4, 1, 2, 4, 4, 2, 0, 0),
    "alds_128x64_4x4_tm2_tn1_h0": StrixM64GemmConfig("alds_paired", 2, 1, 4, 4, 4, 0, 0, 16),
    "alds_128x128_4x4_tm2_h0": StrixM64GemmConfig("alds_paired", 2, 2, 4, 4, 4, 0, 0, 0),
    # BM=32 x BN=128 for M=32..48
    "alds_32x128_2x4_tm1_h0": StrixM64GemmConfig("alds_paired", 1, 2, 2, 4, 4, 0, 0, 16),
}

SWIGLU_CONFIGS: dict[str, StrixM64SwiGluConfig] = {
    # --- Design 1: `reg_paired_sw` (0 inner barriers, 0 ds_load, 1x W!) ---
    # Split-Wave Gate+Up (2*waves_n_out waves along N -> pure single-matrix stream):
    "reg_sw_64x64_2x4_tn2_h0": StrixM64SwiGluConfig("reg_paired_sw", 2, 2, 2, 2, 4, 0, 0, 0),
    "reg_sw_64x64_2x4_tn2_h2": StrixM64SwiGluConfig("reg_paired_sw", 2, 2, 2, 2, 4, 2, 0, 0),
    "reg_sw_64x64_2x4_tn2_c32": StrixM64SwiGluConfig("reg_paired_sw", 2, 2, 2, 2, 4, 0, 32, 0),
    "reg_sw_64x64_2x4_tn2_c48": StrixM64SwiGluConfig("reg_paired_sw", 2, 2, 2, 2, 4, 0, 48, 0),
    "reg_sw_64x64_4x4_tm1_h0": StrixM64SwiGluConfig("reg_paired_sw", 1, 2, 4, 2, 4, 0, 0, 16),
    "reg_sw_64x64_4x4_tm1_c32": StrixM64SwiGluConfig("reg_paired_sw", 1, 2, 4, 2, 4, 0, 32, 16),
    "reg_sw_64x32_2x4_tn1_h0": StrixM64SwiGluConfig("reg_paired_sw", 2, 1, 2, 2, 4, 0, 0, 16),
    "reg_sw_64x32_2x4_tn1_c32": StrixM64SwiGluConfig("reg_paired_sw", 2, 1, 2, 2, 4, 0, 32, 16),
    "reg_sw_128x32_2x4_tm4_h0": StrixM64SwiGluConfig("reg_paired_sw", 4, 1, 2, 2, 4, 0, 0, 0),
    "reg_sw_128x32_2x4_tm4_c32": StrixM64SwiGluConfig("reg_paired_sw", 4, 1, 2, 2, 4, 0, 32, 0),
    # --- Design 2: `alds_paired_sw` (0 planes, A-LDS + 1x reg W + Split-Wave!) ---
    # 16 w/SIMD + dsL/WMMA=0.25 (`tm=1, tn=2`, only 8 KiB A-LDS!):
    "alds_sw_64x64_4x4_tm1_h0": StrixM64SwiGluConfig("alds_paired_sw", 1, 2, 4, 2, 4, 0, 0, 16),
    "alds_sw_64x64_4x4_tm1_h2": StrixM64SwiGluConfig("alds_paired_sw", 1, 2, 4, 2, 4, 2, 0, 16),
    "alds_sw_64x64_4x4_tm1_c32": StrixM64SwiGluConfig("alds_paired_sw", 1, 2, 4, 2, 4, 0, 32, 16),
    "alds_sw_64x64_4x4_tm1_c48": StrixM64SwiGluConfig("alds_paired_sw", 1, 2, 4, 2, 4, 0, 48, 16),
    # 9-10 w/SIMD (0 spills!) `tm=2, tn=2` (4 WMMAs per W load!):
    "alds_sw_64x64_2x4_tn2_h0": StrixM64SwiGluConfig("alds_paired_sw", 2, 2, 2, 2, 4, 0, 0, 0),
    "alds_sw_64x64_2x4_tn2_h2": StrixM64SwiGluConfig("alds_paired_sw", 2, 2, 2, 2, 4, 2, 0, 0),
    "alds_sw_64x64_2x4_tn2_c32": StrixM64SwiGluConfig("alds_paired_sw", 2, 2, 2, 2, 4, 0, 32, 0),
    "alds_sw_64x64_2x4_tn2_c48": StrixM64SwiGluConfig("alds_paired_sw", 2, 2, 2, 2, 4, 0, 48, 0),
    "alds_sw_64x32_2x4_tn1_h0": StrixM64SwiGluConfig("alds_paired_sw", 2, 1, 2, 2, 4, 0, 0, 16),
    "alds_sw_64x32_2x4_tn1_h2": StrixM64SwiGluConfig("alds_paired_sw", 2, 1, 2, 2, 4, 2, 0, 16),
    "alds_sw_64x32_2x4_tn1_c32": StrixM64SwiGluConfig("alds_paired_sw", 2, 1, 2, 2, 4, 0, 32, 16),
    # BM=128 (1x DRAM weight reads at M=128..2048!):
    "alds_sw_128x32_2x4_tm4_h0": StrixM64SwiGluConfig("alds_paired_sw", 4, 1, 2, 2, 4, 0, 0, 0),
    "alds_sw_128x32_2x4_tm4_h2": StrixM64SwiGluConfig("alds_paired_sw", 4, 1, 2, 2, 4, 2, 0, 0),
    "alds_sw_128x32_4x4_tm2_tn1_h0": StrixM64SwiGluConfig("alds_paired_sw", 2, 1, 4, 2, 4, 0, 0, 16),
    "alds_sw_128x64_4x4_tm2_h0": StrixM64SwiGluConfig("alds_paired_sw", 2, 2, 4, 2, 4, 0, 0, 0),
    "alds_sw_32x64_2x4_tm1_h0": StrixM64SwiGluConfig("alds_paired_sw", 1, 2, 2, 2, 4, 0, 0, 16),
}


# ===========================================================================
# Design 1A: `reg_paired` W4A8 GEMM (0 Inner Barriers, 1x Weight Loads!)
# ===========================================================================


def _get_reg_paired_w4a8_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-inner-barrier single-load paired-plane `v_wmma_iu4` W4A8 kernel.

    Loads each `16x32` weight tile ONCE per `b32 in 0..7` and reuses it in
    registers for BOTH `plane=0` (`acc_hi`) and `plane=1` (`acc_lo`) with
    interleaved `a_lo` / next-`b32` weight+`a_hi` prefetch.
    """
    key = (
        "strix_m64_reg_paired_w4a8",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        group_n,
        seg_parts,
        w_hint,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (1, 2, 4) and tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    # Park `total` in LDS whenever `seg_parts > 1` so `s=4` has 0 VGPR spills!
    EP_LDS_BYTES = WAVES * 512
    TOTAL_IN_LDS = seg_parts > 1 and (WAVES * CELLS * 32 * 4 <= 64 * 1024)
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(EP_LDS_BYTES, TOTAL_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_m64_reg_w4a8_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_s{seg_parts}_h{w_hint}{mut_tag}"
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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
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

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_row = m_u - u32(1)
        last_tile16 = ((m_u + u32(15)) >> u32(4)) - u32(1)
        max_tiles16 = n_u >> u32(4)

        # ROCm/plasm PR #144 N-panel MALL swizzle
        pid = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = pid // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = pid - first_n * bm_cnt
        blk_n = _uniform_u32(first_n + rem % width_n)
        blk_m = _uniform_u32(rem // width_n)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        wm = _uniform_u32(wave // u32(waves_n)) if const_expr(waves_m > 1) else u32(0)
        wn = _uniform_u32(wave % u32(waves_n))

        row0_wave = blk_m * u32(BM) + wm * u32(BM_WAVE)
        row_tile_0 = blk_m * u32(waves_m * tiles_m) + wm * u32(tiles_m)
        col_tile_0 = blk_n * u32(waves_n * tiles_n) + wn * u32(tiles_n)

        qp_soffs = [
            _uniform_u32(_min_u32(row_tile_0 + u32(r), last_tile16) * u32(16 * k))
            for r in range_constexpr(tiles_m)
        ]
        w_soffs, f_dws, out_tiles, tile_oks = [], [], [], []
        for j in range_constexpr(tiles_n):
            raw_t = col_tile_0 + u32(j)
            tile_oks.append(raw_t < max_tiles16)
            safe_t = _min_u32(raw_t, max_tiles16 - u32(1))
            out_tiles.append(safe_t)
            st32 = safe_t >> u32(1)
            sb16 = safe_t & u32(1)
            w_soffs.append(_uniform_u32(st32 * u32(16 * k) + sb16 * u32(256)))
            f_dws.append(
                _uniform_i32(fx.Int32(_raw(st32 * u32(groups * 16) + sb16 * u32(8))))
            )

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        def fetch_a_plane(g_u, b32: int, plane: int):
            x_off = _uniform_u32(g_u * u32(4096) + u32(b32 * 512 + plane * 256))
            return [
                _buf_load_v4(qp_rsrc, voff16, qp_soffs[r] + x_off, 0)
                for r in range_constexpr(tiles_m)
            ]

        def fetch_w(g_u, b32: int):
            w_off = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_off, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_f(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            ws_list, of_list = [], []
            for j in range_constexpr(tiles_n):
                ws_j, of_j = _sload_f_pair(
                    ws_ptr, of_ptr, _uniform_i32(f_dws[j] + g_dw)
                )
                ws_list.append(ws_j)
                of_list.append(of_j)
            return ws_list, of_list

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0.0)
        total.fill(0.0)

        a_buf = fx.make_rmem_tensor(tiles_m * 4, fx.Int32)
        w_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)
        tot_lds_base = wave * u32(CELLS * 32 * 4) + lane * u32(4)

        # Prologue: prefetch b32=0 weight ONCE + plane-0 activation!
        _save_v4_list(a_buf, 0, fetch_a_plane(u32(0), 0, 0))
        _save_v4_list(w_buf, 0, fetch_w(u32(0), 0))
        fx.rocdl.sched_barrier(0)

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            ws_cur, of_cur = fetch_f(g_u)

            acc_hi = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            acc_lo = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            sx_cur = None

            a_hi_cur = _load_v4_list(a_buf, 0, tiles_m)
            w_cur = _load_v4_list(w_buf, 0, tiles_n)

            # 8 paired K32 blocks: EACH weight tile loaded ONCE, used for hi + lo!
            for b32 in range_constexpr(8):
                # Prefetch matching plane-1 activations BEFORE running hi WMMAs!
                a_lo_cur = fetch_a_plane(g_u, b32, 1)
                if const_expr(b32 == 7):
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0)
                        for r in range_constexpr(tiles_m)
                    ]
                fx.rocdl.sched_barrier(0)

                # Phase A: high nibble (signed) on `w_cur`
                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_hi_cur[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_hi[r][j] = _wmma_iu4_wx(w_ps[j], xb_p, acc_hi[r][j], True)

                # Prefetch next b32's weight + plane-0 activations BEFORE running lo WMMAs!
                if const_expr(b32 < 7):
                    a_hi_nxt = fetch_a_plane(g_u, b32 + 1, 0)
                    w_nxt = fetch_w(g_u, b32 + 1)
                else:
                    a_hi_nxt = fetch_a_plane(g_nxt, 0, 0)
                    w_nxt = fetch_w(g_nxt, 0)
                fx.rocdl.sched_barrier(0)

                # Phase B: low nibble (unsigned) reusing the EXACT SAME `w_cur`!
                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_lo_cur[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_lo[r][j] = _wmma_iu4_wx(w_ps[j], xb_p, acc_lo[r][j], False)

                a_hi_cur = a_hi_nxt
                w_cur = w_nxt
                fx.rocdl.sched_barrier(0)

            _save_v4_list(a_buf, 0, a_hi_cur)
            _save_v4_list(w_buf, 0, w_cur)

            # Exact dequant: ((acc_hi << 4) + _MAGIC_BITS) + acc_lo -> f32 - _MAGIC!
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            for j in range_constexpr(tiles_n):
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[j][v], odd)
                    z_of = _select_f16_from_word(of_cur[j][v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        hi_u = u32(_at(acc_hi[r][j], v))
                        lo_u = u32(_at(acc_lo[r][j], v))
                        comb = (hi_u << u32(4)) + u32(_MAGIC_BITS) + lo_u
                        dot_f = fx.Float32(llvm.bitcast(_ty("f32"), _raw(comb))) - fx.Float32(_MAGIC)
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if const_expr(len(ends) > 1):
                if const_expr(TOTAL_IN_LDS):
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0.0)
                else:
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            total[cell] = fx.Float32(part[cell])
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                    part[cell]
                                )
                                part[cell] = fx.Float32(0.0)

        if const_expr(TOTAL_IN_LDS):
            for cell in range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + u32(cell * 128)), _ty("f32"), 4)
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        # Coalesced 16-byte `buffer_store_b128` epilogue via union LDS (512 B/wave).
        wave_ep_base = wave * u32(512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        row_stride_b = n_u * u32(2)
        for r in range_constexpr(tiles_m):
            r_base = row0_wave + u32(r * 16)
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min_u32(r_base + sub, last_row) * u32(4), fx.Int32(0), 0
                    ),
                )
            )
            for j in range_constexpr(tiles_n):
                row_lds = wave_ep_base + sub * u32(32)
                for v in range_constexpr(8):
                    cell = (r * tiles_n + j) * 8 + v
                    bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(res_arr[cell]) * xs_v))
                    col_in_tile = u32(2 * v) + half
                    llvm.store(
                        bf16_v, _gep(lds_ptr, row_lds + col_in_tile * u32(2)), alignment=2
                    )
                if const_expr(not no_bar_mut):
                    _lds_barrier()
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * u32(32) + ep_hc * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                out_row = r_base + ep_row
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                    _buf_store_v4(
                        v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )
                if const_expr(j + 1 < tiles_n or r + 1 < tiles_m):
                    if const_expr(not no_bar_mut):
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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx, qw, ws, off, y, m, n, blocks_m, blocks_n).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ===========================================================================
# Design 1B: `reg_paired_sw` — Zero-Inner-Barrier Split-Wave Fused SwiGLU!
# ===========================================================================


def _get_reg_paired_swiglu_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n_out: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-inner-barrier split-wave single-load paired-plane Fused `gate+up+SwiGLU`.

    Uses `waves_m * (2 * waves_n_out)` waves per WG:
      - `is_up == 0` (`wn in 0..waves_n_out-1`): Gate waves (pure contiguous stream!)
      - `is_up == 1` (`wn in 0..waves_n_out-1`): Up waves (pure contiguous stream!)
    Single-load paired-plane K-loop (`bar == 0`, `dsL == 0`), followed by a
    compact slice-by-slice union-LDS SwiGLU + row-peak epilogue (`diff_bytes == 0`).
    """
    key = (
        "strix_m64_reg_paired_sw",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n_out,
        group_n,
        seg_parts,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (1, 2, 4) and tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n_out in (1, 2)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES_N_TOT = 2 * waves_n_out
    WAVES = waves_m * WAVES_N_TOT
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    # Union-LDS epilogue (processes 1 M-slice `rm` at a time!):
    #   [0 .. EP_U_BYTES): Up waves FP32 for 1 M-slice (waves_m * waves_n_out * tiles_n * 1024 B)
    #   [EP_U_BYTES .. +EP_H_BYTES): Gate waves BF16 for 1 M-slice (waves_m * waves_n_out * tiles_n * 512 B)
    #   [EP_PK_OFF .. +EP_PK_BYTES): Gate waves (2*waves_n_out half-wave peaks) -> 0 permlanex16!
    EP_U_BYTES = waves_m * waves_n_out * tiles_n * 1024
    EP_H_OFF = EP_U_BYTES
    EP_H_BYTES = waves_m * waves_n_out * tiles_n * 512
    EP_PK_OFF = EP_H_OFF + EP_H_BYTES
    EP_PK_COLS = 2 * waves_n_out
    EP_PK_BYTES = waves_m * BM_WAVE * EP_PK_COLS * 4
    EP_LDS_BYTES = ((EP_PK_OFF + EP_PK_BYTES) + 255) & ~255

    TOTAL_IN_LDS = seg_parts > 1 and (WAVES * CELLS * 32 * 4 <= 64 * 1024)
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(EP_LDS_BYTES, TOTAL_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_m64_reg_sw_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{WAVES_N_TOT}"
        f"_gn{group_n}_s{seg_parts}_h{w_hint}_sr{int(single_round)}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qp_rsrc = _buf_rsrc(qp)
        xs_rsrc = _buf_rsrc(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        h_rsrc = _buf_rsrc(h_out)
        pk_base = _base(tile_peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        half_n = n_u >> u32(1)
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_row = m_u - u32(1)
        last_tile16 = ((m_u + u32(15)) >> u32(4)) - u32(1)
        half_tiles16 = n_u >> u32(5)

        pid = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = pid // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = pid - first_n * bm_cnt
        blk_n = _uniform_u32(first_n + rem % width_n)
        blk_m = _uniform_u32(rem // width_n)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        wm = _uniform_u32(wave // u32(WAVES_N_TOT)) if const_expr(waves_m > 1) else u32(0)
        w_n_raw = _uniform_u32(wave % u32(WAVES_N_TOT))
        is_up = _uniform_u32(w_n_raw // u32(waves_n_out))
        wn = _uniform_u32(w_n_raw % u32(waves_n_out))

        row0_wave = blk_m * u32(BM) + wm * u32(BM_WAVE)
        row_tile_0 = blk_m * u32(waves_m * tiles_m) + wm * u32(tiles_m)
        col_tile_0 = blk_n * u32(waves_n_out * tiles_n) + wn * u32(tiles_n)

        qp_soffs = [
            _uniform_u32(_min_u32(row_tile_0 + u32(r), last_tile16) * u32(16 * k))
            for r in range_constexpr(tiles_m)
        ]
        w_soffs, f_dws, out_tiles, tile_oks = [], [], [], []
        for j in range_constexpr(tiles_n):
            raw_gt = col_tile_0 + u32(j)
            tile_oks.append(raw_gt < half_tiles16)
            safe_gt = _min_u32(raw_gt, half_tiles16 - u32(1))
            out_tiles.append(safe_gt)
            my_t16 = safe_gt + is_up * half_tiles16
            st32 = my_t16 >> u32(1)
            sb16 = my_t16 & u32(1)
            w_soffs.append(_uniform_u32(st32 * u32(16 * k) + sb16 * u32(256)))
            f_dws.append(
                _uniform_i32(fx.Int32(_raw(st32 * u32(groups * 16) + sb16 * u32(8))))
            )

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        def fetch_a_plane(g_u, b32: int, plane: int):
            x_off = _uniform_u32(g_u * u32(4096) + u32(b32 * 512 + plane * 256))
            return [
                _buf_load_v4(qp_rsrc, voff16, qp_soffs[r] + x_off, 0)
                for r in range_constexpr(tiles_m)
            ]

        def fetch_w(g_u, b32: int):
            w_off = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_off, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_f(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            ws_list, of_list = [], []
            for j in range_constexpr(tiles_n):
                ws_j, of_j = _sload_f_pair(
                    ws_ptr, of_ptr, _uniform_i32(f_dws[j] + g_dw)
                )
                ws_list.append(ws_j)
                of_list.append(of_j)
            return ws_list, of_list

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0.0)
        total.fill(0.0)

        a_buf = fx.make_rmem_tensor(tiles_m * 4, fx.Int32)
        w_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)
        tot_lds_base = wave * u32(CELLS * 32 * 4) + lane * u32(4)

        _save_v4_list(a_buf, 0, fetch_a_plane(u32(0), 0, 0))
        _save_v4_list(w_buf, 0, fetch_w(u32(0), 0))
        fx.rocdl.sched_barrier(0)

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            ws_cur, of_cur = fetch_f(g_u)

            acc_hi = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            acc_lo = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            sx_cur = None

            a_hi_cur = _load_v4_list(a_buf, 0, tiles_m)
            w_cur = _load_v4_list(w_buf, 0, tiles_n)

            for b32 in range_constexpr(8):
                a_lo_cur = fetch_a_plane(g_u, b32, 1)
                if const_expr(b32 == 7):
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0)
                        for r in range_constexpr(tiles_m)
                    ]
                fx.rocdl.sched_barrier(0)

                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_hi_cur[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_hi[r][j] = _wmma_iu4_wx(w_ps[j], xb_p, acc_hi[r][j], True)

                if const_expr(b32 < 7):
                    a_hi_nxt = fetch_a_plane(g_u, b32 + 1, 0)
                    w_nxt = fetch_w(g_u, b32 + 1)
                else:
                    a_hi_nxt = fetch_a_plane(g_nxt, 0, 0)
                    w_nxt = fetch_w(g_nxt, 0)
                fx.rocdl.sched_barrier(0)

                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_lo_cur[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_lo[r][j] = _wmma_iu4_wx(w_ps[j], xb_p, acc_lo[r][j], False)

                a_hi_cur = a_hi_nxt
                w_cur = w_nxt
                fx.rocdl.sched_barrier(0)

            _save_v4_list(a_buf, 0, a_hi_cur)
            _save_v4_list(w_buf, 0, w_cur)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            for j in range_constexpr(tiles_n):
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[j][v], odd)
                    z_of = _select_f16_from_word(of_cur[j][v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        hi_u = u32(_at(acc_hi[r][j], v))
                        lo_u = u32(_at(acc_lo[r][j], v))
                        comb = (hi_u << u32(4)) + u32(_MAGIC_BITS) + lo_u
                        dot_f = fx.Float32(llvm.bitcast(_ty("f32"), _raw(comb))) - fx.Float32(_MAGIC)
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if const_expr(len(ends) > 1):
                if const_expr(TOTAL_IN_LDS):
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0.0)
                else:
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            total[cell] = fx.Float32(part[cell])
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                    part[cell]
                                )
                                part[cell] = fx.Float32(0.0)

        if const_expr(TOTAL_IN_LDS):
            for cell in range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + u32(cell * 128)), _ty("f32"), 4)
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        # Union-LDS Slice-by-Slice Split-Wave SwiGLU + Row-Peak Epilogue!
        row_stride_b = half_n * u32(2)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        wm_u_base = wm * u32(waves_n_out * tiles_n * 1024) + wn * u32(tiles_n * 1024)
        wm_h_base = u32(EP_H_OFF) + wm * u32(waves_n_out * tiles_n * 512) + wn * u32(tiles_n * 512)
        wm_pk_base = u32(EP_PK_OFF) + wm * u32(BM_WAVE * EP_PK_COLS * 4)

        for rm in range_constexpr(tiles_m):
            if is_up == u32(1):
                for j in range_constexpr(tiles_n):
                    u_dst = wm_u_base + u32(j * 1024) + lane * u32(4)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        llvm.store(
                            _raw(fx.Float32(res_arr[cell])),
                            _gep(lds_ptr, u_dst + u32(v * 128)),
                            alignment=4,
                        )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            if is_up == u32(0):
                r_in_wave = u32(rm * 16) + sub
                xs_v = fx.Float32(
                    llvm.bitcast(
                        _ty("f32"),
                        _buf_load_i32(
                            xs_rsrc,
                            _min_u32(row0_wave + r_in_wave, last_row) * u32(4),
                            fx.Int32(0),
                            0,
                        ),
                    )
                )
                row_pk = fx.Float32(0.0)
                for j in range_constexpr(tiles_n):
                    u_src = wm_u_base + u32(j * 1024) + lane * u32(4)
                    h_row_lds = wm_h_base + u32(j * 512) + sub * u32(32)
                    tile_pk = fx.Float32(0.0)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        u_val = fx.Float32(
                            _load(_gep(lds_ptr, u_src + u32(v * 128)), _ty("f32"), 4)
                        )
                        h_raw, h_f32 = _swiglu_bf16(
                            res_arr[cell], u_val, xs_v, single_round
                        )
                        col_t = u32(2 * v) + half
                        llvm.store(
                            h_raw, _gep(lds_ptr, h_row_lds + col_t * u32(2)), alignment=2
                        )
                        tile_pk = fx.Float32(
                            llvm.intr_maxnum(_raw(tile_pk), llvm.intr_fabs(_raw(h_f32)))
                        )
                    tile_pk = fx.Float32(
                        llvm.select(_raw(tile_oks[j]), _raw(tile_pk), _raw(fx.Float32(0.0)))
                    )
                    row_pk = fx.Float32(llvm.intr_maxnum(_raw(row_pk), _raw(tile_pk)))
                llvm.store(
                    _raw(row_pk),
                    _gep(
                        lds_ptr,
                        wm_pk_base
                        + (r_in_wave * u32(EP_PK_COLS) + wn * u32(2) + half) * u32(4),
                    ),
                    alignment=4,
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            if is_up == u32(0):
                out_row = row0_wave + u32(rm * 16) + ep_row
                for j in range_constexpr(tiles_n):
                    v4_bf = _load(
                        _gep(
                            lds_ptr,
                            wm_h_base + u32(j * 512) + ep_row * u32(32) + ep_hc * u32(16),
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    if (out_row < m_u) & tile_oks[j]:
                        col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                        _buf_store_v4(
                            v4_bf, h_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                        )
            if const_expr(rm + 1 < tiles_m):
                if const_expr(not no_bar_mut):
                    _lds_barrier()

        # Reduce row peaks across `2 * waves_n_out` Gate half-waves -> `tile_peaks[row, blk_n]`!
        if (is_up == u32(0)) & (wn == u32(0)):
            for r_pass in range_constexpr((BM_WAVE + 31) // 32):
                lr = lane + u32(r_pass * 32)
                if lr < u32(BM_WAVE):
                    out_row = row0_wave + lr
                    p_val = fx.Float32(
                        _load(
                            _gep(lds_ptr, wm_pk_base + (lr * u32(EP_PK_COLS)) * u32(4)),
                            _ty("f32"),
                            4,
                        )
                    )
                    for w_i in range_constexpr(1, EP_PK_COLS):
                        p_o = fx.Float32(
                            _load(
                                _gep(
                                    lds_ptr,
                                    wm_pk_base
                                    + (lr * u32(EP_PK_COLS) + u32(w_i)) * u32(4),
                                ),
                                _ty("f32"),
                                4,
                            )
                        )
                        p_val = fx.Float32(llvm.intr_maxnum(_raw(p_val), _raw(p_o)))
                    if out_row < m_u:
                        llvm.store(
                            _raw(p_val),
                            _gep(pk_base, (out_row * bn_cnt + blk_n) * u32(4)),
                            alignment=4,
                        )

    @flyc.jit
    def _launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qp, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, blocks_m, blocks_n
        ).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ===========================================================================
# Design 2A: `alds_paired` W4A8 GEMM — ZERO `planes`! On-The-Fly A-LDS + 1x Reg W
# ===========================================================================


def _get_alds_paired_w4a8_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-`planes` cooperative double-buffered A-LDS + single-load reg W (`iu4`).

    - Reads raw INT8 `qx [M, K]` directly (`0` separate `planes` launch!).
    - `K_STAGE = 64` (2 K32 blocks = 4 K16 chunks -> ONLY 4 barriers / 256-K group!).
    - Cooperative threads split `qx -> (hi_s4, lo_u4)` on the fly and store via
      0-bank-conflict `ds_store_b64`, read back as broadcast `ds_load_b128`
      (`dsL/WMMA = 0.25`, half the LDS reads of A+B LDS!).
    - Weights are loaded ONCE per K32 directly into registers (`0` B-LDS!),
      reused across `tiles_m * 2` (`2..8`) `iu4` WMMAs per weight `buffer_load_b128`!
    """
    key = (
        "strix_m64_alds_paired_w4a8",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        group_n,
        seg_parts,
        w_hint,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (1, 2, 4) and tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    N_A_TILES = BM // 16
    CELLS = tiles_m * tiles_n * 8

    # K_STAGE = 64 -> 4 K16 chunks per 16-row tile = `N_A_TILES * 16 * 4 = BM * 4`
    # raw `qx` `v4i32` (16 B) chunks per stage!
    A_CHUNKS = N_A_TILES * 64
    A_ITERS = (A_CHUNKS + THREADS - 1) // THREADS
    # Each plane stores `N_A_TILES * 2 (b_loc) * 16 (line) * 16 B` = `BM * 32 B`
    A_PLANE_BYTES = BM * 32
    STAGE_BYTES = 2 * A_PLANE_BYTES  # hi + lo planes (`8 KiB` for BM=64, `16 KiB` for BM=128)
    A_LDS_TOTAL = 2 * STAGE_BYTES  # double-buffered (`16 KiB` for BM=64, `32 KiB` for BM=128)

    # Park `total` in LDS whenever `seg_parts > 1` so `s=4` has 0 VGPR spills!
    TOTAL_IN_LDS = (
        seg_parts > 1
        and (A_LDS_TOTAL + WAVES * CELLS * 32 * 4 <= 64 * 1024)
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_OFF = A_LDS_TOTAL
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    EP_LDS_BYTES = WAVES * 512
    LDS_BYTES = max(A_LDS_TOTAL + TOTAL_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 64 * 1024, f"LDS overflow: {LDS_BYTES}"
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_m64_alds_w4a8_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_s{seg_parts}_h{w_hint}{mut_tag}"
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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_rsrc = _buf_rsrc(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        y_rsrc = _buf_rsrc(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)

        pid = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = pid // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = pid - first_n * bm_cnt
        blk_n = _uniform_u32(first_n + rem % width_n)
        blk_m = _uniform_u32(rem // width_n)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        wm = _uniform_u32(wave // u32(waves_n)) if const_expr(waves_m > 1) else u32(0)
        wn = _uniform_u32(wave % u32(waves_n))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)
        col_tile_0 = blk_n * u32(waves_n * tiles_n) + wn * u32(tiles_n)

        # Cooperative raw `qx` loader + on-the-fly `(hi_s4, lo_u4)` LDS storer!
        # Chunk `c in 0..A_CHUNKS-1`:
        #   line = c & 15 (0..15)
        #   k16  = (c >> 4) & 3 (0..3 -> b_loc = k16 >> 1, t_k16 = k16 & 1)
        #   rt   = c >> 6 (0..N_A_TILES-1)
        a_voffs = []
        a_lds_hi_offs = []
        a_guards = []
        for it in range_constexpr(A_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(A_ITERS * THREADS == A_CHUNKS):
                valid = None
                c = idx
            else:
                valid = idx < u32(A_CHUNKS)
                c = _min_u32(idx, u32(A_CHUNKS - 1))
            ln = c & u32(15)
            k16 = (c >> u32(4)) & u32(3)
            rt = c >> u32(6)
            b_loc = k16 >> u32(1)
            t_k16 = k16 & u32(1)
            g_row = _min_u32(row0_wg + rt * u32(16) + ln, last_row)
            a_voffs.append(g_row * u32(k) + k16 * u32(16))
            # Layout per plane: [rt][b_loc(0..1)][line(0..15)][t_k16(0..1)] * 8 B
            # -> contiguous 16 B per (rt, b_loc, line) for 0-conflict `ds_load_b128`!
            a_lds_hi_offs.append(
                ((rt * u32(2) + b_loc) * u32(16) + ln) * u32(16) + t_k16 * u32(8)
            )
            a_guards.append(valid)

        # Per-wave A-LDS read bases (`sub = lane & 15`, broadcast across `half=0/1`!)
        a_rd_bases = [
            ((wm * u32(tiles_m) + u32(r)) * u32(2) * u32(16) + sub) * u32(16)
            for r in range_constexpr(tiles_m)
        ]

        # Per-wave direct-register weight bases (`0` B-LDS!)
        w_soffs, f_dws, out_tiles, tile_oks = [], [], [], []
        for j in range_constexpr(tiles_n):
            raw_t = col_tile_0 + u32(j)
            tile_oks.append(raw_t < max_tiles16)
            safe_t = _min_u32(raw_t, max_tiles16 - u32(1))
            out_tiles.append(safe_t)
            st32 = safe_t >> u32(1)
            sb16 = safe_t & u32(1)
            w_soffs.append(_uniform_u32(st32 * u32(16 * k) + sb16 * u32(256)))
            f_dws.append(
                _uniform_i32(fx.Int32(_raw(st32 * u32(groups * 16) + sb16 * u32(8))))
            )

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        def fetch_a_stage(g_u, ks_const: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(ks_const * 64))
            return [
                _buf_load_v4(qx_rsrc, a_voffs[it], soff, 0)
                for it in range_constexpr(A_ITERS)
            ]

        def commit_a_stage(slot_const: int, av):
            sb = u32(slot_const * STAGE_BYTES)
            for it in range_constexpr(A_ITERS):
                hi_v2, lo_v2 = _split_qx_v4_to_nibble_v2(av[it])
                off_hi = sb + a_lds_hi_offs[it]
                off_lo = off_hi + u32(A_PLANE_BYTES)
                if a_guards[it] is None:
                    llvm.store(hi_v2, _gep(lds_ptr, off_hi), alignment=8)
                    llvm.store(lo_v2, _gep(lds_ptr, off_lo), alignment=8)
                else:
                    if a_guards[it]:
                        llvm.store(hi_v2, _gep(lds_ptr, off_hi), alignment=8)
                        llvm.store(lo_v2, _gep(lds_ptr, off_lo), alignment=8)

        def fetch_w_b32(g_u, b32_const: int):
            w_off = _uniform_u32(g_u * u32(4096) + u32(b32_const * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_off, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_f(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            ws_list, of_list = [], []
            for j in range_constexpr(tiles_n):
                ws_j, of_j = _sload_f_pair(
                    ws_ptr, of_ptr, _uniform_i32(f_dws[j] + g_dw)
                )
                ws_list.append(ws_j)
                of_list.append(of_j)
            return ws_list, of_list

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0.0)
        total.fill(0.0)

        w_pend_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)
        tot_lds_base = u32(TOTAL_LDS_OFF) + wave * u32(CELLS * 32 * 4) + lane * u32(4)

        # Prologue: load A stage 0 -> commit to LDS[0], prefetch W(g=0, b32=0)!
        av0 = fetch_a_stage(u32(0), 0)
        w0 = fetch_w_b32(u32(0), 0)
        fx.rocdl.sched_barrier(0)
        commit_a_stage(0, av0)
        _save_v4_list(w_pend_buf, 0, w0)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            ws_cur, of_cur = fetch_f(g_u)

            acc_hi = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            acc_lo = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            sx_cur = None

            w_cur = _load_v4_list(w_pend_buf, 0, tiles_n)

            # 4 K_STAGE=64 stages per 256-K group (ONLY 4 barriers/group!)
            for ks in range_constexpr(4):
                cur_slot = ks & 1
                nxt_slot = cur_slot ^ 1
                sb = u32(cur_slot * STAGE_BYTES)

                # Prefetch next A stage (1 bload128/thread) + 2nd K32 weight of THIS stage!
                if const_expr(ks < 3):
                    av_nxt = fetch_a_stage(g_u, ks + 1)
                else:
                    av_nxt = fetch_a_stage(g_nxt, 0)
                w_b1 = fetch_w_b32(g_u, 2 * ks + 1)
                if const_expr(ks == 3):
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0)
                        for r in range_constexpr(tiles_m)
                    ]
                fx.rocdl.sched_barrier(0)

                # --- Sub-block b_loc = 0: consume `w_cur` ONCE across hi + lo! ---
                a_h0 = [
                    _load(_gep(lds_ptr, sb + a_rd_bases[r]), _vec(4, "i32"), 16)
                    for r in range_constexpr(tiles_m)
                ]
                a_l0 = [
                    _load(
                        _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_rd_bases[r]),
                        _vec(4, "i32"),
                        16,
                    )
                    for r in range_constexpr(tiles_m)
                ]
                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xh = _pair_v2(a_h0[r], t)
                        xl = _pair_v2(a_l0[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_hi[r][j] = _wmma_iu4_wx(w_ps[j], xh, acc_hi[r][j], True)
                            acc_lo[r][j] = _wmma_iu4_wx(w_ps[j], xl, acc_lo[r][j], False)

                # Prefetch 1st K32 weight of NEXT stage while running b_loc = 1!
                if const_expr(ks < 3):
                    w_next_st = fetch_w_b32(g_u, 2 * ks + 2)
                else:
                    w_next_st = fetch_w_b32(g_nxt, 0)
                fx.rocdl.sched_barrier(0)

                # --- Sub-block b_loc = 1: consume `w_b1` ONCE across hi + lo! ---
                a_h1 = [
                    _load(
                        _gep(lds_ptr, sb + a_rd_bases[r] + u32(256)),
                        _vec(4, "i32"),
                        16,
                    )
                    for r in range_constexpr(tiles_m)
                ]
                a_l1 = [
                    _load(
                        _gep(
                            lds_ptr,
                            sb + u32(A_PLANE_BYTES) + a_rd_bases[r] + u32(256),
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    for r in range_constexpr(tiles_m)
                ]
                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_b1[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xh = _pair_v2(a_h1[r], t)
                        xl = _pair_v2(a_l1[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_hi[r][j] = _wmma_iu4_wx(w_ps[j], xh, acc_hi[r][j], True)
                            acc_lo[r][j] = _wmma_iu4_wx(w_ps[j], xl, acc_lo[r][j], False)

                fx.rocdl.sched_barrier(0)
                commit_a_stage(nxt_slot, av_nxt)
                w_cur = w_next_st
                if const_expr(not no_bar_mut):
                    _lds_barrier()

            _save_v4_list(w_pend_buf, 0, w_cur)

            # Exact dequant: ((acc_hi << 4) + _MAGIC_BITS) + acc_lo -> f32 - _MAGIC!
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            for j in range_constexpr(tiles_n):
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[j][v], odd)
                    z_of = _select_f16_from_word(of_cur[j][v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        hi_u = u32(_at(acc_hi[r][j], v))
                        lo_u = u32(_at(acc_lo[r][j], v))
                        comb = (hi_u << u32(4)) + u32(_MAGIC_BITS) + lo_u
                        dot_f = fx.Float32(llvm.bitcast(_ty("f32"), _raw(comb))) - fx.Float32(_MAGIC)
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if const_expr(len(ends) > 1):
                if const_expr(TOTAL_IN_LDS):
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0.0)
                else:
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            total[cell] = fx.Float32(part[cell])
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                    part[cell]
                                )
                                part[cell] = fx.Float32(0.0)

        if const_expr(TOTAL_IN_LDS):
            for cell in range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + u32(cell * 128)), _ty("f32"), 4)
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        # Coalesced 16-byte `buffer_store_b128` epilogue via union LDS!
        wave_ep_base = wave * u32(512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        row_stride_b = n_u * u32(2)
        for r in range_constexpr(tiles_m):
            r_base = row0_wave + u32(r * 16)
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min_u32(r_base + sub, last_row) * u32(4), fx.Int32(0), 0
                    ),
                )
            )
            for j in range_constexpr(tiles_n):
                row_lds = wave_ep_base + sub * u32(32)
                for v in range_constexpr(8):
                    cell = (r * tiles_n + j) * 8 + v
                    bf16_v = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(res_arr[cell]) * xs_v))
                    col_in_tile = u32(2 * v) + half
                    llvm.store(
                        bf16_v, _gep(lds_ptr, row_lds + col_in_tile * u32(2)), alignment=2
                    )
                if const_expr(not no_bar_mut):
                    _lds_barrier()
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * u32(32) + ep_hc * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                out_row = r_base + ep_row
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                    _buf_store_v4(
                        v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )
                if const_expr(j + 1 < tiles_n or r + 1 < tiles_m):
                    if const_expr(not no_bar_mut):
                        _lds_barrier()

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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n, blocks_m, blocks_n).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ===========================================================================
# Design 2B: `alds_paired_sw` — Zero-`planes` A-LDS + 1x Reg W + Split-Wave SwiGLU!
# ===========================================================================


def _get_alds_paired_swiglu_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n_out: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-`planes` cooperative A-LDS + single-load reg W + Split-Wave Fused SwiGLU.

    - All `waves_m * (2 * waves_n_out)` waves cooperatively load & split raw `qx`
      ONCE into `16 KiB` (`BM=64`) or `32 KiB` (`BM=128`) double-buffered LDS
      (`4` barriers / 256-K group, `0` separate `planes` launch!).
    - Split-Wave Gate/Up: `wn=0..waves_n_out-1` (`is_up=0`) stream pure contiguous
      Gate weights ONCE into registers; `is_up=1` stream pure contiguous Up weights
      ONCE into registers!
    - Union-LDS epilogue reuses the exact same `16-32 KiB` A-LDS (`0` extra LDS!).
    """
    key = (
        "strix_m64_alds_paired_sw",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n_out,
        group_n,
        seg_parts,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (1, 2, 4) and tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n_out in (1, 2)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES_N_TOT = 2 * waves_n_out
    WAVES = waves_m * WAVES_N_TOT
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    N_A_TILES = BM // 16
    CELLS = tiles_m * tiles_n * 8

    A_CHUNKS = N_A_TILES * 64
    A_ITERS = (A_CHUNKS + THREADS - 1) // THREADS
    A_PLANE_BYTES = BM * 32
    STAGE_BYTES = 2 * A_PLANE_BYTES
    A_LDS_TOTAL = 2 * STAGE_BYTES

    EP_U_BYTES = waves_m * waves_n_out * tiles_n * 1024
    EP_H_OFF = EP_U_BYTES
    EP_H_BYTES = waves_m * waves_n_out * tiles_n * 512
    EP_PK_OFF = EP_H_OFF + EP_H_BYTES
    EP_PK_COLS = 2 * waves_n_out
    EP_PK_BYTES = waves_m * BM_WAVE * EP_PK_COLS * 4
    EP_LDS_BYTES = ((EP_PK_OFF + EP_PK_BYTES) + 255) & ~255

    TOTAL_IN_LDS = (
        seg_parts > 1
        and (A_LDS_TOTAL + WAVES * CELLS * 32 * 4 <= 64 * 1024)
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_OFF = A_LDS_TOTAL
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(A_LDS_TOTAL + TOTAL_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 64 * 1024, f"LDS overflow: {LDS_BYTES}"
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_m64_alds_sw_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{WAVES_N_TOT}"
        f"_gn{group_n}_s{seg_parts}_h{w_hint}_sr{int(single_round)}{mut_tag}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_rsrc = _buf_rsrc(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        h_rsrc = _buf_rsrc(h_out)
        pk_base = _base(tile_peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        half_n = n_u >> u32(1)
        bm_cnt = u32(_raw(blocks_m))
        bn_cnt = u32(_raw(blocks_n))
        last_row = m_u - u32(1)
        half_tiles16 = n_u >> u32(5)

        pid = u32(fx.block_idx.x)
        gn_u = u32(group_n)
        panel_id = pid // (bm_cnt * gn_u)
        first_n = panel_id * gn_u
        width_n = _min_u32(gn_u, bn_cnt - first_n)
        rem = pid - first_n * bm_cnt
        blk_n = _uniform_u32(first_n + rem % width_n)
        blk_m = _uniform_u32(rem // width_n)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        wm = _uniform_u32(wave // u32(WAVES_N_TOT)) if const_expr(waves_m > 1) else u32(0)
        w_n_raw = _uniform_u32(wave % u32(WAVES_N_TOT))
        is_up = _uniform_u32(w_n_raw // u32(waves_n_out))
        wn = _uniform_u32(w_n_raw % u32(waves_n_out))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)
        col_tile_0 = blk_n * u32(waves_n_out * tiles_n) + wn * u32(tiles_n)

        a_voffs = []
        a_lds_hi_offs = []
        a_guards = []
        for it in range_constexpr(A_ITERS):
            idx = tid + u32(it * THREADS)
            if const_expr(A_ITERS * THREADS == A_CHUNKS):
                valid = None
                c = idx
            else:
                valid = idx < u32(A_CHUNKS)
                c = _min_u32(idx, u32(A_CHUNKS - 1))
            ln = c & u32(15)
            k16 = (c >> u32(4)) & u32(3)
            rt = c >> u32(6)
            b_loc = k16 >> u32(1)
            t_k16 = k16 & u32(1)
            g_row = _min_u32(row0_wg + rt * u32(16) + ln, last_row)
            a_voffs.append(g_row * u32(k) + k16 * u32(16))
            a_lds_hi_offs.append(
                ((rt * u32(2) + b_loc) * u32(16) + ln) * u32(16) + t_k16 * u32(8)
            )
            a_guards.append(valid)

        a_rd_bases = [
            ((wm * u32(tiles_m) + u32(r)) * u32(2) * u32(16) + sub) * u32(16)
            for r in range_constexpr(tiles_m)
        ]

        w_soffs, f_dws, out_tiles, tile_oks = [], [], [], []
        for j in range_constexpr(tiles_n):
            raw_gt = col_tile_0 + u32(j)
            tile_oks.append(raw_gt < half_tiles16)
            safe_gt = _min_u32(raw_gt, half_tiles16 - u32(1))
            out_tiles.append(safe_gt)
            my_t16 = safe_gt + is_up * half_tiles16
            st32 = my_t16 >> u32(1)
            sb16 = my_t16 & u32(1)
            w_soffs.append(_uniform_u32(st32 * u32(16 * k) + sb16 * u32(256)))
            f_dws.append(
                _uniform_i32(fx.Int32(_raw(st32 * u32(groups * 16) + sb16 * u32(8))))
            )

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        def fetch_a_stage(g_u, ks_const: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(ks_const * 64))
            return [
                _buf_load_v4(qx_rsrc, a_voffs[it], soff, 0)
                for it in range_constexpr(A_ITERS)
            ]

        def commit_a_stage(slot_const: int, av):
            sb = u32(slot_const * STAGE_BYTES)
            for it in range_constexpr(A_ITERS):
                hi_v2, lo_v2 = _split_qx_v4_to_nibble_v2(av[it])
                off_hi = sb + a_lds_hi_offs[it]
                off_lo = off_hi + u32(A_PLANE_BYTES)
                if a_guards[it] is None:
                    llvm.store(hi_v2, _gep(lds_ptr, off_hi), alignment=8)
                    llvm.store(lo_v2, _gep(lds_ptr, off_lo), alignment=8)
                else:
                    if a_guards[it]:
                        llvm.store(hi_v2, _gep(lds_ptr, off_hi), alignment=8)
                        llvm.store(lo_v2, _gep(lds_ptr, off_lo), alignment=8)

        def fetch_w_b32(g_u, b32_const: int):
            w_off = _uniform_u32(g_u * u32(4096) + u32(b32_const * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_off, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_f(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            ws_list, of_list = [], []
            for j in range_constexpr(tiles_n):
                ws_j, of_j = _sload_f_pair(
                    ws_ptr, of_ptr, _uniform_i32(f_dws[j] + g_dw)
                )
                ws_list.append(ws_j)
                of_list.append(of_j)
            return ws_list, of_list

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0.0)
        total.fill(0.0)

        w_pend_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)
        tot_lds_base = u32(TOTAL_LDS_OFF) + wave * u32(CELLS * 32 * 4) + lane * u32(4)

        av0 = fetch_a_stage(u32(0), 0)
        w0 = fetch_w_b32(u32(0), 0)
        fx.rocdl.sched_barrier(0)
        commit_a_stage(0, av0)
        _save_v4_list(w_pend_buf, 0, w0)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            ws_cur, of_cur = fetch_f(g_u)

            acc_hi = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            acc_lo = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]
            sx_cur = None

            w_cur = _load_v4_list(w_pend_buf, 0, tiles_n)

            for ks in range_constexpr(4):
                cur_slot = ks & 1
                nxt_slot = cur_slot ^ 1
                sb = u32(cur_slot * STAGE_BYTES)

                if const_expr(ks < 3):
                    av_nxt = fetch_a_stage(g_u, ks + 1)
                else:
                    av_nxt = fetch_a_stage(g_nxt, 0)
                w_b1 = fetch_w_b32(g_u, 2 * ks + 1)
                if const_expr(ks == 3):
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0)
                        for r in range_constexpr(tiles_m)
                    ]
                fx.rocdl.sched_barrier(0)

                a_h0 = [
                    _load(_gep(lds_ptr, sb + a_rd_bases[r]), _vec(4, "i32"), 16)
                    for r in range_constexpr(tiles_m)
                ]
                a_l0 = [
                    _load(
                        _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_rd_bases[r]),
                        _vec(4, "i32"),
                        16,
                    )
                    for r in range_constexpr(tiles_m)
                ]
                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_cur[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xh = _pair_v2(a_h0[r], t)
                        xl = _pair_v2(a_l0[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_hi[r][j] = _wmma_iu4_wx(w_ps[j], xh, acc_hi[r][j], True)
                            acc_lo[r][j] = _wmma_iu4_wx(w_ps[j], xl, acc_lo[r][j], False)

                if const_expr(ks < 3):
                    w_next_st = fetch_w_b32(g_u, 2 * ks + 2)
                else:
                    w_next_st = fetch_w_b32(g_nxt, 0)
                fx.rocdl.sched_barrier(0)

                a_h1 = [
                    _load(
                        _gep(lds_ptr, sb + a_rd_bases[r] + u32(256)),
                        _vec(4, "i32"),
                        16,
                    )
                    for r in range_constexpr(tiles_m)
                ]
                a_l1 = [
                    _load(
                        _gep(
                            lds_ptr,
                            sb + u32(A_PLANE_BYTES) + a_rd_bases[r] + u32(256),
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    for r in range_constexpr(tiles_m)
                ]
                for t in range_constexpr(2):
                    w_ps = [_pair_v2(w_b1[j], t) for j in range_constexpr(tiles_n)]
                    for r in range_constexpr(tiles_m):
                        xh = _pair_v2(a_h1[r], t)
                        xl = _pair_v2(a_l1[r], t)
                        for j in range_constexpr(tiles_n):
                            acc_hi[r][j] = _wmma_iu4_wx(w_ps[j], xh, acc_hi[r][j], True)
                            acc_lo[r][j] = _wmma_iu4_wx(w_ps[j], xl, acc_lo[r][j], False)

                fx.rocdl.sched_barrier(0)
                commit_a_stage(nxt_slot, av_nxt)
                w_cur = w_next_st
                if const_expr(not no_bar_mut):
                    _lds_barrier()

            _save_v4_list(w_pend_buf, 0, w_cur)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            for j in range_constexpr(tiles_n):
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[j][v], odd)
                    z_of = _select_f16_from_word(of_cur[j][v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        hi_u = u32(_at(acc_hi[r][j], v))
                        lo_u = u32(_at(acc_lo[r][j], v))
                        comb = (hi_u << u32(4)) + u32(_MAGIC_BITS) + lo_u
                        dot_f = fx.Float32(llvm.bitcast(_ty("f32"), _raw(comb))) - fx.Float32(_MAGIC)
                        part[cell] = _fma(
                            w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                        )

            if const_expr(len(ends) > 1):
                if const_expr(TOTAL_IN_LDS):
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                prev = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(prev + fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_lds_base + u32(cell * 128)),
                                    alignment=4,
                                )
                                part[cell] = fx.Float32(0.0)
                else:
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            total[cell] = fx.Float32(part[cell])
                            part[cell] = fx.Float32(0.0)
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                total[cell] = fx.Float32(total[cell]) + fx.Float32(
                                    part[cell]
                                )
                                part[cell] = fx.Float32(0.0)

        if const_expr(TOTAL_IN_LDS):
            for cell in range_constexpr(CELLS):
                part[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + u32(cell * 128)), _ty("f32"), 4)
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        # Union-LDS Slice-by-Slice Split-Wave SwiGLU + Row-Peak Epilogue!
        row_stride_b = half_n * u32(2)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        wm_u_base = wm * u32(waves_n_out * tiles_n * 1024) + wn * u32(tiles_n * 1024)
        wm_h_base = u32(EP_H_OFF) + wm * u32(waves_n_out * tiles_n * 512) + wn * u32(tiles_n * 512)
        wm_pk_base = u32(EP_PK_OFF) + wm * u32(BM_WAVE * EP_PK_COLS * 4)

        for rm in range_constexpr(tiles_m):
            if is_up == u32(1):
                for j in range_constexpr(tiles_n):
                    u_dst = wm_u_base + u32(j * 1024) + lane * u32(4)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        llvm.store(
                            _raw(fx.Float32(res_arr[cell])),
                            _gep(lds_ptr, u_dst + u32(v * 128)),
                            alignment=4,
                        )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            if is_up == u32(0):
                r_in_wave = u32(rm * 16) + sub
                xs_v = fx.Float32(
                    llvm.bitcast(
                        _ty("f32"),
                        _buf_load_i32(
                            xs_rsrc,
                            _min_u32(row0_wave + r_in_wave, last_row) * u32(4),
                            fx.Int32(0),
                            0,
                        ),
                    )
                )
                row_pk = fx.Float32(0.0)
                for j in range_constexpr(tiles_n):
                    u_src = wm_u_base + u32(j * 1024) + lane * u32(4)
                    h_row_lds = wm_h_base + u32(j * 512) + sub * u32(32)
                    tile_pk = fx.Float32(0.0)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        u_val = fx.Float32(
                            _load(_gep(lds_ptr, u_src + u32(v * 128)), _ty("f32"), 4)
                        )
                        h_raw, h_f32 = _swiglu_bf16(
                            res_arr[cell], u_val, xs_v, single_round
                        )
                        col_t = u32(2 * v) + half
                        llvm.store(
                            h_raw, _gep(lds_ptr, h_row_lds + col_t * u32(2)), alignment=2
                        )
                        tile_pk = fx.Float32(
                            llvm.intr_maxnum(_raw(tile_pk), llvm.intr_fabs(_raw(h_f32)))
                        )
                    tile_pk = fx.Float32(
                        llvm.select(_raw(tile_oks[j]), _raw(tile_pk), _raw(fx.Float32(0.0)))
                    )
                    row_pk = fx.Float32(llvm.intr_maxnum(_raw(row_pk), _raw(tile_pk)))
                llvm.store(
                    _raw(row_pk),
                    _gep(
                        lds_ptr,
                        wm_pk_base
                        + (r_in_wave * u32(EP_PK_COLS) + wn * u32(2) + half) * u32(4),
                    ),
                    alignment=4,
                )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            if is_up == u32(0):
                out_row = row0_wave + u32(rm * 16) + ep_row
                for j in range_constexpr(tiles_n):
                    v4_bf = _load(
                        _gep(
                            lds_ptr,
                            wm_h_base + u32(j * 512) + ep_row * u32(32) + ep_hc * u32(16),
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    if (out_row < m_u) & tile_oks[j]:
                        col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                        _buf_store_v4(
                            v4_bf, h_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                        )
            if const_expr(rm + 1 < tiles_m):
                if const_expr(not no_bar_mut):
                    _lds_barrier()

        if (is_up == u32(0)) & (wn == u32(0)):
            for r_pass in range_constexpr((BM_WAVE + 31) // 32):
                lr = lane + u32(r_pass * 32)
                if lr < u32(BM_WAVE):
                    out_row = row0_wave + lr
                    p_val = fx.Float32(
                        _load(
                            _gep(lds_ptr, wm_pk_base + (lr * u32(EP_PK_COLS)) * u32(4)),
                            _ty("f32"),
                            4,
                        )
                    )
                    for w_i in range_constexpr(1, EP_PK_COLS):
                        p_o = fx.Float32(
                            _load(
                                _gep(
                                    lds_ptr,
                                    wm_pk_base
                                    + (lr * u32(EP_PK_COLS) + u32(w_i)) * u32(4),
                                ),
                                _ty("f32"),
                                4,
                            )
                        )
                        p_val = fx.Float32(llvm.intr_maxnum(_raw(p_val), _raw(p_o)))
                    if out_row < m_u:
                        llvm.store(
                            _raw(p_val),
                            _gep(pk_base, (out_row * bn_cnt + blk_n) * u32(4)),
                            alignment=4,
                        )

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        tile_peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, blocks_m, blocks_n
        ).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Routing & Per-Op Spec Parsing (`VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC`)
# ---------------------------------------------------------------------------


def _op_tag(n: int, k: int) -> str | None:
    if (n, k) == (39936, 6656):
        return "gu"
    if (n, k) == (6656, 19968):
        return "down"
    if (n, k) == (8704, 6656):
        return "qkv"
    if (n, k) == (6656, 4096):
        return "o"
    if (n, k) == (202048, 6656):
        return "head"
    return None


def _parse_spec() -> dict[str, str]:
    global _spec_cache
    raw = (envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC or "").strip()
    if _spec_cache is not None and _spec_cache[0] == raw:
        return _spec_cache[1]
    out: dict[str, str] = {}
    if raw and raw.lower() != "auto":
        for item in raw.split(","):
            item = item.strip()
            if "=" in item:
                k_s, v_s = item.split("=", 1)
                out[k_s.strip().lower()] = v_s.strip()
    _spec_cache = (raw, out)
    return out


def pick_strix_m64_w4a8(m: int, n: int, k: int) -> StrixM64GemmConfig | None:
    """Return selected Strix single-load W4A8 config for `(m, n, k)` (`m >= 32`)."""
    if m < 32 or n % 32 != 0 or k % GROUP != 0:
        return None
    op = _op_tag(n, k)
    if op is None or op == "gu":
        return None
    spec = _parse_spec()
    for key in (f"{op}:{m}", f"{n}x{k}:{m}", f"{n}x{k}", op):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = GEMM_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC gemm: {name!r}"
                )
            return cfg
    # Default Version 1 heuristic (before silicon sweep pins per-M winners):
    if m <= 48:
        return GEMM_CONFIGS["alds_32x128_2x4_tm1_h0"]
    if m <= 96:
        if op in ("qkv", "o"):
            return GEMM_CONFIGS["alds_64x64_4x2_tm1_h0"]
        return GEMM_CONFIGS["alds_64x128_4x4_tm1_h0"]
    # M >= 128 (c64 K=1 & prefill 2K..128K): BM=128 1x DRAM weight reads!
    return GEMM_CONFIGS["alds_128x128_4x4_tm2_h0"]


def pick_strix_m64_swiglu(m: int, n: int, k: int) -> StrixM64SwiGluConfig | None:
    """Return selected Strix single-load Fused SwiGLU config (`m >= 32`)."""
    if m < 32 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if (n, k) != (39936, 6656):
        return None
    spec = _parse_spec()
    for key in (f"gu:{m}", f"swiglu:{m}", f"{n}x{k}:{m}", f"{n}x{k}", "gu", "swiglu"):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = SWIGLU_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD_SPEC swiglu: {name!r}"
                )
            return cfg
    if m <= 48:
        return SWIGLU_CONFIGS["alds_sw_32x64_2x4_tm1_h0"]
    if m <= 96:
        return SWIGLU_CONFIGS["alds_sw_64x64_4x4_tm1_h0"]
    return SWIGLU_CONFIGS["alds_sw_128x64_4x4_tm2_h0"]


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def strix_m64_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixM64GemmConfig | None = None,
    seg_parts: int | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> torch.Tensor:
    """Execute Strix Halo (`gfx1151`) single-load paired-plane W4A8 GEMM."""
    (m, k), n = qx.shape, ws.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    cfg = config or pick_strix_m64_w4a8(m, n, k)
    if cfg is None:
        raise ValueError(f"No Strix M64 single-load W4A8 config for ({m}, {n}, {k})")
    sp = _strix_seg_parts(n, k, m) if seg_parts is None else int(seg_parts)
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)

    if cfg.family == "reg_paired":
        from .int4_strix_drafter_w4a8_v2_flydsl import strix_w4a8_v2_planes

        qp = strix_w4a8_v2_planes(qx)
        launch, static_lds = _get_reg_paired_w4a8_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _mutant=_mutant,
        )
        act_t = qp.view(-1).view(torch.int32)
    elif cfg.family == "alds_paired":
        launch, static_lds = _get_alds_paired_w4a8_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _mutant=_mutant,
        )
        act_t = qx.reshape(-1).view(torch.int32)
    else:
        raise ValueError(f"Unknown Strix M64 gemm family: {cfg.family!r}")

    extra_smem = _extra_smem_bytes(static_lds, cap)
    ckey = (
        f"strix_m64_{cfg.family}_w4a8",
        qx.device,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.group_n,
        sp,
        cfg.w_hint,
        _mutant,
    )
    tensors = (
        act_t,
        xs.reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    wpe = cfg.waves_per_eu if (cfg.waves_per_eu > 0 and sp == 1) else None
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (
            int(m),
            int(n),
            int(blocks_m),
            int(blocks_n),
            int(blocks_m * blocks_n),
            int(extra_smem),
            _stream(qx),
        ),
        waves_per_eu=wpe,
    )
    return y


def strix_m64_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixM64SwiGluConfig | None = None,
    seg_parts: int | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of Strix single-load Fused SwiGLU -> `(h_out [M, N/2], tile_peaks)`."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config or pick_strix_m64_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(f"No Strix M64 single-load SwiGLU config for ({m}, {n}, {k})")
    sp = _strix_seg_parts(n, k, m) if seg_parts is None else int(seg_parts)
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)

    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    tile_peaks = torch.empty((m, blocks_n), dtype=torch.float32, device=qx.device)
    if m == 0:
        return h_out, tile_peaks

    if cfg.family == "reg_paired_sw":
        from .int4_strix_drafter_w4a8_v2_flydsl import strix_w4a8_v2_planes

        qp = strix_w4a8_v2_planes(qx)
        launch, static_lds = _get_reg_paired_swiglu_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n_out,
            cfg.group_n,
            sp,
            cfg.w_hint,
            single_round=single_round,
            _mutant=_mutant,
        )
        act_t = qp.view(-1).view(torch.int32)
    elif cfg.family == "alds_paired_sw":
        launch, static_lds = _get_alds_paired_swiglu_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n_out,
            cfg.group_n,
            sp,
            cfg.w_hint,
            single_round=single_round,
            _mutant=_mutant,
        )
        act_t = qx.reshape(-1).view(torch.int32)
    else:
        raise ValueError(f"Unknown Strix M64 swiglu family: {cfg.family!r}")

    extra_smem = _extra_smem_bytes(static_lds, cap)
    ckey = (
        f"strix_m64_{cfg.family}",
        qx.device,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n_out,
        cfg.group_n,
        sp,
        cfg.w_hint,
        bool(single_round),
        _mutant,
    )
    tensors = (
        act_t,
        xs.reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        h_out.reshape(-1).view(torch.int32),
        tile_peaks.reshape(-1),
    )
    wpe = cfg.waves_per_eu if (cfg.waves_per_eu > 0 and sp == 1) else None
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (
            int(m),
            int(n),
            int(blocks_m),
            int(blocks_n),
            int(blocks_m * blocks_n),
            int(extra_smem),
            _stream(qx),
        ),
        waves_per_eu=wpe,
    )
    return h_out, tile_peaks


def strix_m64_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixM64SwiGluConfig | None = None,
    seg_parts: int | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Strix Halo single-load Fused `gate+up + SwiGLU + INT8 quant`."""
    from .int4_strix_swiglu_v2_flydsl import (
        strix_v2_peak_act_quant,
        strix_v2_reduce_row_peaks,
    )

    (m, _), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = strix_m64_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        seg_parts=seg_parts,
        lds_cap_kb=lds_cap_kb,
        _mutant=_mutant,
    )
    if tile_peaks.shape[1] > 1:
        row_peaks = strix_v2_reduce_row_peaks(tile_peaks)
        return strix_v2_peak_act_quant(h_out, row_peaks, large_m=True)
    return strix_v2_peak_act_quant(h_out, tile_peaks, large_m=True)


def warm_up_strix_m64_w4a8(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile every reachable Strix M>=32 single-load W4A8 kernel (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    dev = qw.device
    seen: set[tuple] = set()
    for m_probe in (32, 48, 64, 96, 128, 256, 512, 1024, 2048):
        cfg = pick_strix_m64_w4a8(m_probe, n, k)
        if cfg is None:
            continue
        sp = _strix_seg_parts(n, k, m_probe)
        sig = (
            cfg.family,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.group_n,
            cfg.w_hint,
            sp,
        )
        if sig in seen:
            continue
        seen.add(sig)
        m_run = min(m_probe, 64)
        qx = torch.zeros((m_run, k), dtype=torch.int8, device=dev)
        xs = torch.ones((m_run,), dtype=torch.float32, device=dev)
        sx = torch.zeros((m_run, groups), dtype=torch.int32, device=dev)
        strix_m64_w4a8(qx, xs, sx, qw, ws, off, config=cfg, seg_parts=sp)


def warm_up_strix_m64_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    warm_single_round: bool = True,
) -> None:
    """Precompile every reachable Strix M>=32 single-load SwiGLU kernel (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    dev = qw.device
    sr_modes = (False, True) if warm_single_round else (False,)
    seen: set[tuple] = set()
    for m_probe in (32, 48, 64, 96, 128, 256, 512, 1024, 2048):
        cfg = pick_strix_m64_swiglu(m_probe, n, k)
        if cfg is None:
            continue
        sp = _strix_seg_parts(n, k, m_probe)
        sig = (
            cfg.family,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n_out,
            cfg.group_n,
            cfg.w_hint,
            sp,
        )
        if sig in seen:
            continue
        seen.add(sig)
        m_run = min(m_probe, 64)
        qx = torch.zeros((m_run, k), dtype=torch.int8, device=dev)
        xs = torch.ones((m_run,), dtype=torch.float32, device=dev)
        sx = torch.zeros((m_run, groups), dtype=torch.int32, device=dev)
        for sr in sr_modes:
            strix_m64_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=sr, config=cfg, seg_parts=sp
            )
