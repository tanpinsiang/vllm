# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ultra-bandwidth 100% native FlyDSL R9700 (`gfx1201`) `M=17..64` W4A8 & Fused
Gate+Up SwiGLU suite (`grid_m == 1`, `100% buffer_load_b128` weights, `0` W-LDS).

Opt-in behind `VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1=0` (default OFF) and
`VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC="auto"`.

Roofline & structural motivation (`One R9700`, 64 CUs, 64 MiB MALL, 640 GB/s):
  At `M = 32` (`c4 K=7`) and `M = 48` (`c4 K=11`), ALL 5 target projections
  (`gate+up`, `down`, `qkv`, `o`, `lm_head`) are 100% memory-bandwidth bound
  (arithmetic intensity `32..48 << 298` ops/B ridge). Yet live `r9700_tp1`
  runs at only `434..556 GB/s` (vs `609..633 GB/s` achieved by `m16_v4` at
  `M=16`), leaving `+4.3..6.5 ms/rd` on the table:
  1. Legacy `r9700_midm_v1` puts all `BM//16` M-tiles inside a single wave
     (`waves_m=1`), blowing VGPRs to `233` (`8w/CU`) at `BM=48`, forcing
     `BM=32` (`grid_m=2` at `M=48`, reading `132.9 MB` `gu` and `66.5 MB`
     `down` TWICE across a 64 MiB MALL!), and uses `8x buffer_load_b64`
     instead of `4x buffer_load_b128`.
  2. `lm_head` (`202048x6656`) at `M=28, 32` falls through to legacy
     `_build_staged (4,)` (`V=255, LDS=49 KiB -> 1 WG/CU = 4w/CU, vm0=48`).

Two genuinely orthogonal ultra-BW `grid_m == 1` designs (0 weight repacking,
0 W-LDS, 0 inline asm, 0 `s_load_b256`, 0 `v_permlanex16`, 0 `kloop_vm0`,
0 spills, pointer-only FlyDSL ABI with 0 `mark_shape_dynamic`, exact `SEG`
FP32 accumulation -> literal `diff_bytes == 0`):
- **Design 1 (`ldsx` / `ldsx_sw` — 2D Wave-Grid `(waves_m, waves_n)` Shared
  Per-Slice A-LDS + Direct `b128` Weight Streaming):**
  - `waves_m = BM // 16` (`2` for `BM=32`, `3` for `BM=48`, `4` for `BM=64`)
    keeps **1 M-tile (`16` rows) per wave** so VGPRs stay `~72..96`
    (`24..32 waves/CU`!) while guaranteeing **strict `grid_m == 1`** (each
    weight byte read ONCE from GDDR6 and shared in the CU's 32 KiB L0$
    across all `waves_m` lockstep waves!).
  - Each `my` slice cooperatively loads raw `qx` (`b128`) into its own `8 KiB`
    double-buffered A-LDS (`0` `split_planes` launch, `1` barrier/group),
    streams weights via `4x buffer_load_b128` + 128-bit SMEM factors, and
    for `ldsx_sw` uses the exact single-accumulator `_C_INIT_I32` pipeline
    to stay `<= 96` VGPRs for fused `gate+up+SwiGLU+peaks`.
- **Design 2 (`reg` / `reg_sw` — Zero-K-Loop-LDS, Zero-K-Loop-Barrier 2D
  Wave-Grid Direct-Register `b128` Streaming):**
  - Eliminates K-loop LDS and K-loop barriers completely (`0 B` LDS for
    linear, `<= 1 KiB` epilogue-only peak LDS for SwiGLU -> `0` LDS
    occupancy cap, `24..32 waves/CU` at `BM=32` and `BM=48`!), loading `qx`
    directly from L1$/MALL and sharing `_nibbles(qx)` across `WT=2` linear
    panels (full 512B strip) or `(gate, up)` panels in registers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

if TYPE_CHECKING:
    from .int4_r9700_splitwave_gu_flydsl import R9700SplitWaveGuConfig
    from .int4_r9700_splitwave_gu_v2_flydsl import R9700SplitWaveGuV2Config

GROUP = 256
_CODE_BYTES = 4096
_FACTOR_BYTES = 64
_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)
# Exact 1-cycle RDNA4 inline FP32 constant 0.15915494 (0x3E22F983); << 4 = 0xE22F9830.
# bitcast_f32(0xE22F9830) - bitcast_f32(0xE22F9830 + dot) == dot * 2^46 (EXACT
# in IEEE-754 FP32 for all |dot| <= 487,680 over K=256!).
_C_INIT_I32 = 0x3E22F983
_C0_I32_SIGNED = 0xE22F9830 - (1 << 32)
_POW2_46 = float(2**46)
_POW2_M46 = float(2**-46)

_builders: dict[tuple, tuple[Callable, int]] = {}
_compiled: dict[tuple, object] = {}
_compile_counter = [0]
_spec_cache: tuple[str, dict[str, str]] | None = None


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


def reset_cache() -> None:
    global _spec_cache
    _spec_cache = None


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


# ---------------------------------------------------------------------------
# Pure Native FlyDSL Primitives (0 inline asm, 0 b256, 0 permlanex16)
# ---------------------------------------------------------------------------


def _i32(v):
    return fx.Int32(v).ir_value()


def _uniform(v):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(v)], [], [])
    )


def _lane_id():
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
    )


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device).cuda_stream)


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [
        fx.rocdl.get_buffer_rsrc(ptr),
        _i32(offset),
        _i32(soffset),
        _i32(hint),
    ]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _sload4(ptr, offset):
    """FlyDSL 0.5.5 native 128-bit scalar load (`count=4` ONLY -> `sMax <= 128`)."""
    vec = fx.rocdl.s_buffer_load(ptr, _uniform(offset), count=4)
    return (fx.Int32(vec[0]), fx.Int32(vec[1]), fx.Int32(vec[2]), fx.Int32(vec[3]))


def _lds(shared, count: int, dtype):
    arr = shared.allocate(fx.Array[dtype, count, 16]).peek()
    return arr.ptr


def _lds_barrier(_strip: bool = False) -> None:
    if const_expr(not _strip):
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _sched_barrier(mask: int = 0) -> None:
    fx.rocdl.sched_barrier(mask)


def _code_offset(tile, k: int, block, pos):
    """Byte offset of 16 bytes (32 packed 4-bit codes) in `int4_rdna4.pack()`."""
    return (tile >> 1) * (k * 16) + block * 512 + (((tile & 1) << 4) + pos) * 16


def _nibbles(words):
    """16 INT8 values (4 dwords) -> `(hi[2], lo[2])` nibble planes."""
    d0 = fx.Int32(words[0])
    d1 = fx.Int32(words[1])
    d2 = fx.Int32(words[2])
    d3 = fx.Int32(words[3])
    hi0 = ((d0 >> 4) & _LOW) | (d1 & _HIGH)
    hi1 = ((d2 >> 4) & _LOW) | (d3 & _HIGH)
    lo0 = (d0 & _LOW) | ((d1 << 4) & _HIGH)
    lo1 = (d2 & _LOW) | ((d3 << 4) & _HIGH)
    return [hi0, hi1], [lo0, lo1]


def _wmma_iu4_ab(w2, x2, acc, signed_x: bool):
    """A/B-swapped `v_wmma_i32_16x16x32_iu4`: A_hw=W (uint4), B_hw=X (int4/uint4)."""
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v = fx.Vector.from_elements(w2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(x2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=False, sign_b=signed_x, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _wmma_iu4_ab_init(w2, x2):
    """Start A/B-swapped `v_wmma_i32_16x16x32_iu4` from exact inline `_C_INIT_I32`."""
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    init = llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            v8, ir.IntegerAttr.get(ir.IntegerType.get_signless(32), _C_INIT_I32)
        )
    )
    a_v = fx.Vector.from_elements(w2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(x2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, init, sign_a=False, sign_b=True, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _unpack_f16_pair(word):
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    f0 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(0))))
    f1 = fx.Float32(llvm.fpext(fx.Float32.ir_type, llvm.extractelement(pair, _i32(1))))
    return f0, f1


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            fx.Float32(c).ir_value(),
        )
    )


def _maxnum(a, b):
    return fx.Float32(
        llvm.intr_maxnum(fx.Float32(a).ir_value(), fx.Float32(b).ir_value())
    )


def _fabs(a):
    return fx.Float32(llvm.intr_fabs(fx.Float32(a).ir_value()))


def _bf16_pair(v0, v1):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v0).to(fx.BFloat16).ir_value()))
    b1 = llvm.zext(i32, llvm.bitcast(i16, fx.Float32(v1).to(fx.BFloat16).ir_value()))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _bf16_pair_raw(h0_raw, h1_raw):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, h0_raw))
    b1 = llvm.zext(i32, llvm.bitcast(i16, h1_raw))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _perm_u32(high, low, select):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _unpack_nibble_quad_bf16_u4(nibbles: fx.Uint32):
    """Unpack four unsigned INT4 codes into two BF16 pairs (q - 7.5)."""
    neg = (nibbles ^ fx.Uint32(0x08080808)) & fx.Uint32(0x08080808)
    inv = neg - (neg >> fx.Uint32(3))
    index = (nibbles ^ inv) & fx.Uint32(0x07070707)
    low = _perm_u32(0xF0D0B090, 0x6020C000, index)
    high = _perm_u32(0x40404040, 0x40403F3F, index) ^ (neg << fx.Uint32(4))
    p0 = _perm_u32(high, low, 0x05010400)
    p1 = _perm_u32(high, low, 0x07030602)
    return p0.ir_value(), p1.ir_value()


def _unpack_1word_v8i16_u4(word_i32):
    """1 packed dword (8 unsigned uint4 codes) -> `v8i16` BF16 `q - 7.5`."""
    i32_ty = ir.IntegerType.get_signless(32)
    v4_i32 = ir.VectorType.get([4], i32_ty)
    v8_i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    w = fx.Uint32(fx.Int32(word_i32).ir_value())
    d0, d1 = _unpack_nibble_quad_bf16_u4(w)
    d2, d3 = _unpack_nibble_quad_bf16_u4(w >> fx.Uint32(4))
    out = llvm.mlir_undef(v4_i32)
    out = llvm.insertelement(out, d0, _i32(0))
    out = llvm.insertelement(out, d1, _i32(1))
    out = llvm.insertelement(out, d2, _i32(2))
    out = llvm.insertelement(out, d3, _i32(3))
    return llvm.bitcast(v8_i16, out)


def _wmma_bf16_g12(a_v8i16, b_v8i16, acc_v8f32):
    v8_f32 = ir.VectorType.get([8], ir.F32Type.get())
    return llvm.call_intrinsic(
        v8_f32,
        "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16",
        [a_v8i16, b_v8i16, acc_v8f32],
        [],
        [],
    )


def _accum_sx_bf16_v4(a_vec, sx_half: fx.Float32) -> fx.Float32:
    """Exact FP32 sum of 8 BF16 activations packed in `v4i32`."""
    f32_ty = ir.F32Type.get()
    mask_hi = fx.Uint32(0xFFFF0000)
    sh16 = fx.Uint32(16)
    for i in range_constexpr(4):
        u = fx.Uint32(fx.Int32(a_vec[i]).ir_value())
        lo = fx.Float32(llvm.bitcast(f32_ty, (u << sh16).ir_value()))
        hi = fx.Float32(llvm.bitcast(f32_ty, (u & mask_hi).ir_value()))
        sx_half = sx_half + lo
        sx_half = sx_half + hi
    return sx_half


def _swiglu_bf16(g_acc, u_acc, scale, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna4.w4a8()` + `fuse_mlp_flydsl`."""
    bf16_ty = ir.BF16Type.get()
    f32_ty = ir.F32Type.get()
    g_bf = fx.Float32(
        llvm.fpext(
            f32_ty, llvm.fptrunc(bf16_ty, (fx.Float32(g_acc) * scale).ir_value())
        )
    )
    u_bf = fx.Float32(
        llvm.fpext(
            f32_ty, llvm.fptrunc(bf16_ty, (fx.Float32(u_acc) * scale).ir_value())
        )
    )
    exp_v = fx.Float32(llvm.intr_exp((-g_bf).ir_value()))
    act = g_bf / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = fx.Float32(llvm.fpext(f32_ty, llvm.fptrunc(bf16_ty, act.ir_value())))
    h_raw = llvm.fptrunc(bf16_ty, (act * u_bf).ir_value())
    h_f32 = fx.Float32(llvm.fpext(f32_ty, h_raw))
    return h_raw, h_f32


def _run_compiled(
    key: tuple,
    launch: Callable,
    tensors: tuple[torch.Tensor, ...],
    runtime_args: tuple,
) -> None:
    """Pointer-only FlyDSL ABI (`dynamic_layout=False`, 0 `mark_shape_dynamic`)."""
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled
        compiled(*tensors, *runtime_args)


# ---------------------------------------------------------------------------
# Schedule Descriptors (Design 1: `ldsx`/`ldsx_sw`, Design 2: `reg`/`reg_sw`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class R9700BwMidmGemmConfig:
    """Schedule for 64-CU `gfx1201` ultra-BW `M=17..64` W4A8 linear GEMM."""

    family: str  # "ldsx" | "reg"
    waves_m: int  # 2 (BM=32), 3 (BM=48), 4 (BM=64)
    waves_n: int  # 1, 2, 4, or 8
    wt: int = 1  # 1 (ldsx / reg_wt1) or 2 (reg_wt2 full 512B strip)
    waves_k: int = 1  # 1 or 2 (intra-WG exact segment split, 0 inter-WG sk)
    depth: int = 2  # b128 weight prefetch depth (2 for ldsx / reg_wt1, 1 for reg_wt2)
    w_hint: int = 1  # 0 (RT) or 1 (NT streaming)

    @property
    def bm(self) -> int:
        return 16 * self.waves_m

    @property
    def bn(self) -> int:
        return 16 * self.waves_n * self.wt


@dataclass(frozen=True)
class R9700BwMidmSwiGluConfig:
    """Schedule for 64-CU `gfx1201` ultra-BW `M=17..64` fused `gate+up+SwiGLU`."""

    family: str  # "ldsx_sw" | "reg_sw"
    waves_m: int  # 2 (BM=32), 3 (BM=48), 4 (BM=64)
    waves_n: int  # 2 (BN_out=32), 4 (BN_out=64), 8 (BN_out=128)
    w_hint: int = 1  # 0 (RT) or 1 (NT streaming)

    @property
    def bm(self) -> int:
        return 16 * self.waves_m

    @property
    def bn_out(self) -> int:
        return 16 * self.waves_n


def _build_gemm_catalog() -> dict[str, R9700BwMidmGemmConfig]:
    out: dict[str, R9700BwMidmGemmConfig] = {}
    # Design 1 (`ldsx`): 2D (waves_m, waves_n) shared per-slice A-LDS + b128 W
    for wm in (2, 3, 4):
        bm = 16 * wm
        for wn in (2, 4, 8):
            if wm * wn > 16:
                continue
            bn = 16 * wn
            for depth in (2, 3):
                for h in (0, 1):
                    name = f"ldsx_{bm}x{bn}_m{wm}n{wn}_d{depth}_h{h}"
                    out[name] = R9700BwMidmGemmConfig("ldsx", wm, wn, 1, 1, depth, h)
            # wk=2/3 intra-WG exact segment K-split (SEGS==2: o/qkv/lmhead; SEGS==3:
            # tp2_down)
            if wm * wn * 2 <= 16 and wm in (2, 3) and wn in (2, 4):
                if wm == 3 and wn == 4:
                    continue  # 24 waves > 16
                for h in (0, 1):
                    name = f"ldsx_{bm}x{bn}_m{wm}n{wn}_wk2_d2_h{h}"
                    out[name] = R9700BwMidmGemmConfig("ldsx", wm, wn, 1, 2, 2, h)
            if wm == 2 and wn == 2:
                for h in (0, 1):
                    name = f"ldsx_{bm}x{bn}_m{wm}n{wn}_wk3_d2_h{h}"
                    out[name] = R9700BwMidmGemmConfig("ldsx", wm, wn, 1, 3, 2, h)
    # Design 2 (`reg`): 0 K-loop LDS, 0 K-loop barriers, direct-register b128 W
    for wm in (2, 3, 4):
        bm = 16 * wm
        # wt=2: full 512B strip (32 cols) per wave, sharing qx across 2 tiles
        for wn in (1, 2, 4):
            if wm * wn > 16:
                continue
            bn = 32 * wn
            for h in (0, 1):
                name = f"reg_{bm}x{bn}_m{wm}n{wn}_wt2_h{h}"
                out[name] = R9700BwMidmGemmConfig("reg", wm, wn, 2, 1, 1, h)
            if wm * wn * 2 <= 16 and wn in (1, 2) and wm in (2, 3):
                for h in (0, 1):
                    name = f"reg_{bm}x{bn}_m{wm}n{wn}_wt2_wk2_h{h}"
                    out[name] = R9700BwMidmGemmConfig("reg", wm, wn, 2, 2, 1, h)
            if wm * wn * 3 <= 16 and wn in (1, 2) and wm in (2, 3):
                for h in (0, 1):
                    name = f"reg_{bm}x{bn}_m{wm}n{wn}_wt2_wk3_h{h}"
                    out[name] = R9700BwMidmGemmConfig("reg", wm, wn, 2, 3, 1, h)
        # wt=1: 16 cols/wave ultra-low VGPR (~64V = 32w/CU, 0 B LDS!)
        for wn in (2, 4):
            if wm * wn > 16:
                continue
            bn = 16 * wn
            for h in (0, 1):
                name = f"reg_{bm}x{bn}_m{wm}n{wn}_wt1_h{h}"
                out[name] = R9700BwMidmGemmConfig("reg", wm, wn, 1, 1, 2, h)
    return out


def _build_swiglu_catalog() -> dict[str, R9700BwMidmSwiGluConfig]:
    out: dict[str, R9700BwMidmSwiGluConfig] = {}
    for wm in (2, 3, 4):
        bm = 16 * wm
        for wn in (2, 4, 8):
            if wm * wn > 16:
                continue
            bn_out = 16 * wn
            for h in (0, 1):
                out[f"ldsx_sw_{bm}x{bn_out}_m{wm}n{wn}_h{h}"] = R9700BwMidmSwiGluConfig(
                    "ldsx_sw", wm, wn, h
                )
        for wn in (2, 4):
            if wm * wn > 16:
                continue
            bn_out = 16 * wn
            for h in (0, 1):
                out[f"reg_sw_{bm}x{bn_out}_m{wm}n{wn}_h{h}"] = R9700BwMidmSwiGluConfig(
                    "reg_sw", wm, wn, h
                )
    return out


@dataclass(frozen=True)
class R9700BwMidmW4A16SwiGluConfig:
    """Schedule for 64-CU `gfx1201` ultra-BW `M=17..64` W4A16 fused `draft_gu`."""

    family: str  # "w4a16_ldsx_sw" | "w4a16_reg_sw"
    waves_m: int  # 2 (BM=32), 3 (BM=48), 4 (BM=64)
    waves_n: int  # 2 (BN_out=32) or 4 (BN_out=64)
    waves_k: int = 1  # 1 or 2 (w4a16_reg_sw only; G % wk == 0)
    w_hint: int = 1  # 0 (RT) or 1 (NT streaming)

    @property
    def bm(self) -> int:
        return 16 * self.waves_m

    @property
    def bn_out(self) -> int:
        return 16 * self.waves_n


def _build_w4a16_swiglu_catalog() -> dict[str, R9700BwMidmW4A16SwiGluConfig]:
    out: dict[str, R9700BwMidmW4A16SwiGluConfig] = {}
    for wm in (2, 3, 4):
        bm = 16 * wm
        for wn in (2, 4):
            if wm * wn > 16:
                continue
            bn_out = 16 * wn
            for h in (0, 1):
                out[f"w4a16_ldsx_sw_{bm}x{bn_out}_m{wm}n{wn}_h{h}"] = (
                    R9700BwMidmW4A16SwiGluConfig("w4a16_ldsx_sw", wm, wn, 1, h)
                )
                out[f"w4a16_reg_sw_{bm}x{bn_out}_m{wm}n{wn}_h{h}"] = (
                    R9700BwMidmW4A16SwiGluConfig("w4a16_reg_sw", wm, wn, 1, h)
                )
            if wm * wn * 2 <= 16 and wm in (2, 3):
                for h in (0, 1):
                    out[f"w4a16_reg_sw_{bm}x{bn_out}_m{wm}n{wn}_wk2_h{h}"] = (
                        R9700BwMidmW4A16SwiGluConfig("w4a16_reg_sw", wm, wn, 2, h)
                    )
    return out


GEMM_CONFIGS: dict[str, R9700BwMidmGemmConfig] = _build_gemm_catalog()
SWIGLU_CONFIGS: dict[str, R9700BwMidmSwiGluConfig] = _build_swiglu_catalog()
W4A16_SWIGLU_CONFIGS: dict[str, R9700BwMidmW4A16SwiGluConfig] = (
    _build_w4a16_swiglu_catalog()
)


# ---------------------------------------------------------------------------
# Design 1A: `ldsx` — 2D Wave-Grid Shared Per-Slice A-LDS + Direct `b128` W
# ---------------------------------------------------------------------------


def _get_ldsx_gemm_launcher(
    K: int,
    cfg: R9700BwMidmGemmConfig,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    key = ("r97bw_ldsx_gemm", K, cfg, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "ldsx" and cfg.wt == 1
    assert cfg.waves_m in (2, 3, 4) and cfg.waves_n in (2, 4, 8)
    assert cfg.depth in (2, 3)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    waves_m = cfg.waves_m
    waves_n = cfg.waves_n
    waves_k = cfg.waves_k
    depth = cfg.depth
    hint = cfg.w_hint
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    if waves_k > 1:
        assert WAVE_SEGS == 1, "ldsx wk>1 reuses A-LDS and requires WAVE_SEGS==1"
    WAVE_G = WAVE_SEGS * SEG

    BM = cfg.bm
    BN = cfg.bn
    WAVES = waves_m * waves_n * waves_k
    THREADS = 32 * WAVES
    assert THREADS <= 512 and 8 % waves_n == 0
    A_CHUNKS_PER_WAVE = 8 // waves_n
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)

    # Double-buffered 4 KiB (1024 dwords) A-LDS per `(wk, my)` slice
    X_BUF_DW = 1024
    X_SLICE_DW = 2 * X_BUF_DW
    X_TOTAL_DW = waves_k * waves_m * X_SLICE_DW
    RED_DW = SEGS * BM * BN if waves_k > 1 else 0
    LDS_DW = max(X_TOTAL_DW, RED_DW)
    LDS_BYTES = LDS_DW * 4
    assert LDS_BYTES <= 65536

    kname = (
        f"glimmer_r97bw_ldsx_{BM}x{BN}_m{waves_m}n{waves_n}wk{waves_k}"
        f"_d{depth}_h{hint}_k{K}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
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
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        lds_i32 = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % waves_n)
        w_rem = _uniform(wave // waves_n)
        my = _uniform(w_rem % waves_m)
        wk = _uniform(w_rem // waves_m) if const_expr(waves_k > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * BM + my * 16)
        tile0 = _uniform(n_block * waves_n)
        n_tiles = _uniform(n >> 4)
        tile_idx = _uniform(tile0 + wn)
        tile_ok = tile_idx < n_tiles
        tile_safe = _uniform(tile_ok.select(tile_idx, fx.Int32(0)))

        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)

        X_BUF_Q = X_BUF_DW // 4
        X_SLICE_Q = X_SLICE_DW // 4
        slice_id = _uniform(wk * waves_m + my) if const_expr(waves_k > 1) else my
        slice_lds_q = _uniform(slice_id * X_SLICE_Q)

        row_cur = row0 + pos
        row_safe = (row_cur < m).select(row_cur, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff = _code_offset(tile_safe, K, half, pos)
        f_dw_base = _uniform((tile_safe >> 1) * (G * 16) + ((tile_safe & 1) << 3))

        a_chunk_soffs = []
        a_lds_chunk_q = []
        for ci in range_constexpr(A_CHUNKS_PER_WAVE):
            c_idx = _uniform(wn * A_CHUNKS_PER_WAVE + ci)
            a_chunk_soffs.append(_uniform((c_idx >> 1) * 64 + (c_idx & 1) * 16))
            a_lds_chunk_q.append(_uniform(c_idx * 32))

        a_hold = fx.make_rmem_tensor(A_CHUNKS_PER_WAVE * 4, fx.Int32)
        w_ring = fx.make_rmem_tensor(depth * 4, fx.Int32)

        def fetch_a(g_val):
            g_soff = _uniform(g_val * GROUP)
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                v = _load(
                    xp, x_voff, width=4, soffset=_uniform(g_soff + a_chunk_soffs[ci])
                )
                for e in range_constexpr(4):
                    a_hold[ci * 4 + e] = v[e]

        def store_a(buf_q):
            l_id = _lane_id()
            for ci in range_constexpr(A_CHUNKS_PER_WAVE):
                words = [fx.Int32(a_hold[ci * 4 + e]) for e in range_constexpr(4)]
                hi2, lo2 = _nibbles(words)
                off_dw = (_uniform(buf_q + a_lds_chunk_q[ci]) + l_id) << 2
                fx.ptr_store(
                    fx.Vector.from_elements(hi2 + lo2, fx.Int32),
                    lds_i32 + off_dw,
                )

        def fetch_w(slot: int, g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            v = _load(wp, w_voff, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_ring[slot * 4 + e] = v[e]

        def pop_and_fetch_w(g_val, sub_val: int):
            w_cur = [fx.Int32(w_ring[e]) for e in range_constexpr(4)]
            for d in range_constexpr(depth - 1):
                for e in range_constexpr(4):
                    w_ring[d * 4 + e] = w_ring[(d + 1) * 4 + e]
            fetch_w(depth - 1, g_val, sub_val)
            return w_cur

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)

        part = fx.make_rmem_tensor(8, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(8, fx.Float32)
            total.fill(0)

        # Prologue: load & store g_start A into buf 0, prefetch `depth` W sub-steps
        fetch_a(g_start)
        store_a(slice_lds_q)
        for d in range_constexpr(depth):
            fetch_w(d, g_start, d)
        _lds_barrier(_strip_barrier)

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))
                rel_g = _uniform(g_val - g_start)
                parity = _uniform(rel_g & 1)
                cur_buf_q = _uniform(
                    slice_lds_q + (parity == 0).select(fx.Int32(0), fx.Int32(X_BUF_Q))
                )
                nxt_buf_q = _uniform(
                    slice_lds_q + (parity == 0).select(fx.Int32(X_BUF_Q), fx.Int32(0))
                )

                acc_hi = zero_v8
                acc_lo = zero_v8
                sx_raw = None
                ws_lo = ws_hi = off_lo = off_hi = None

                for sub_i in range_constexpr(4):
                    if const_expr(sub_i == 0):
                        fetch_a(g_nxt)
                    if const_expr(sub_i == 2):
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        f_dw = _uniform(f_dw_base + g_val * 16)
                        ws_lo = _sload4(fp, f_dw)
                        off_lo = _sload4(zp, f_dw)
                        _sched_barrier(0)
                        ws_hi = _sload4(fp, _uniform(f_dw + 4))
                        off_hi = _sload4(zp, _uniform(f_dw + 4))

                    pf_sub = sub_i + depth
                    if const_expr(pf_sub < 4):
                        w_cur = pop_and_fetch_w(g_val, pf_sub)
                    else:
                        w_cur = pop_and_fetch_w(g_nxt, pf_sub - 4)
                    _sched_barrier(0)

                    a0 = fx.ptr_load(
                        lds_i32
                        + ((_uniform(cur_buf_q + (sub_i * 2) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    a1 = fx.ptr_load(
                        lds_i32
                        + ((_uniform(cur_buf_q + (sub_i * 2 + 1) * 32) + lane) << 2),
                        result_type=v4i32,
                    )
                    if const_expr(sub_i == 3):
                        store_a(nxt_buf_q)
                    _sched_barrier(0)

                    if const_expr(_mutant == "nibble_swap"):
                        acc_hi = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[2]), fx.Int32(a0[3])],
                            acc_hi,
                            True,
                        )
                        acc_lo = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[0]), fx.Int32(a0[1])],
                            acc_lo,
                            False,
                        )
                    else:
                        acc_hi = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[0]), fx.Int32(a0[1])],
                            acc_hi,
                            True,
                        )
                        acc_lo = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]],
                            [fx.Int32(a0[2]), fx.Int32(a0[3])],
                            acc_lo,
                            False,
                        )
                    acc_hi = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[0]), fx.Int32(a1[1])],
                        acc_hi,
                        True,
                    )
                    acc_lo = _wmma_iu4_ab(
                        [w_cur[2], w_cur[3]],
                        [fx.Int32(a1[2]), fx.Int32(a1[3])],
                        acc_lo,
                        False,
                    )
                    _sched_barrier(0)

                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for e in range_constexpr(4):
                    ww = is_h0.select(ws_lo[e], ws_hi[e])
                    ow = is_h0.select(off_lo[e], off_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    d0 = ((fx.Int32(acc_hi[i0]) << 4) + fx.Int32(acc_lo[i0])).to(
                        fx.Float32
                    )
                    d1 = ((fx.Int32(acc_hi[i1]) << 4) + fx.Int32(acc_lo[i1])).to(
                        fx.Float32
                    )
                    if const_expr(_mutant == "drop_offset"):
                        v0_f, v1_f = d0, d1
                    else:
                        v0_f = _fma(o0, sx_f, d0)
                        v1_f = _fma(o1, sx_f, d1)
                    part[i0] = _fma(w0, v0_f, part[i0])
                    part[i1] = _fma(w1, v1_f, part[i1])

                _lds_barrier(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for e in range_constexpr(8):
                    total[e] = fx.Float32(total[e]) + fx.Float32(part[e])

        # Epilogue: coalesced 16-byte `global_store_b128` BF16 (8 cols/lane)
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        ep_row = row0 + ep_pos
        n_dw = fx.Int64(n >> 1)

        if const_expr(waves_k > 1):
            lrow = my * 16 + ep_pos
            base_lds = wave_seg0 * (BM * BN) + lrow * BN + wn * 16 + ep_half * 8
            v0 = fx.Vector.from_elements(
                [fx.Float32(part[e]).bitcast(fx.Int32) for e in range_constexpr(4)],
                fx.Int32,
            )
            v1 = fx.Vector.from_elements(
                [fx.Float32(part[4 + e]).bitcast(fx.Int32) for e in range_constexpr(4)],
                fx.Int32,
            )
            fx.ptr_store(v0, lds_i32 + base_lds)
            fx.ptr_store(v1, lds_i32 + (base_lds + 4))
            _lds_barrier(_strip_barrier)
            if wk == 0:  # noqa: SIM102
                if (ep_row < m) & tile_ok:
                    scale = fx.Float32(xs[ep_row])
                    col0 = tile_idx * 16 + ep_half * 8
                    base_c = lrow * BN + wn * 16 + ep_half * 8
                    acc_f = [fx.Float32(0.0)] * 8
                    for s_i in range_constexpr(SEGS):
                        s_off = s_i * (BM * BN) + base_c
                        rv0 = fx.ptr_load(lds_i32 + s_off, result_type=v4i32)
                        rv1 = fx.ptr_load(lds_i32 + (s_off + 4), result_type=v4i32)
                        for e in range_constexpr(4):
                            acc_f[e] = acc_f[e] + fx.Int32(rv0[e]).bitcast(fx.Float32)
                            acc_f[4 + e] = acc_f[4 + e] + fx.Int32(rv1[e]).bitcast(
                                fx.Float32
                            )
                    words = [
                        _bf16_pair(acc_f[2 * e] * scale, acc_f[2 * e + 1] * scale)
                        for e in range_constexpr(4)
                    ]
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (fx.Int64(ep_row) * n_dw + fx.Int64(col0 >> 1)),
                    )
        else:
            src = total if const_expr(HAS_TOTAL) else part
            if (ep_row < m) & tile_ok:
                scale = fx.Float32(xs[ep_row])
                col0 = tile_idx * 16 + ep_half * 8
                words = []
                for e in range_constexpr(4):
                    v0_f = fx.Float32(src[2 * e])
                    v1_f = fx.Float32(src[2 * e + 1])
                    if const_expr(not HAS_TOTAL):
                        v0_f = fx.Float32(0.0) + v0_f
                        v1_f = fx.Float32(0.0) + v1_f
                    words.append(_bf16_pair(v0_f * scale, v1_f * scale))
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    op + (fx.Int64(ep_row) * n_dw + fx.Int64(col0 >> 1)),
                )

    @flyc.jit
    def _launch(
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
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, out, m, n, grid_m).launch(
            grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 1B: `ldsx_sw` — 2D Wave-Grid Shared A-LDS + Single-Acc `_C_INIT_I32`
#            + `4x b128` Fused Gate+Up+SwiGLU+Peaks (`<= 96` VGPRs!)
# ---------------------------------------------------------------------------


def _get_ldsx_swiglu_launcher(
    K: int,
    cfg: R9700BwMidmSwiGluConfig,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    key = ("r97bw_ldsx_sw", K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "ldsx_sw"
    assert cfg.waves_m in (2, 3, 4) and cfg.waves_n in (2, 4, 8)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    waves_m = cfg.waves_m
    waves_n = cfg.waves_n
    hint = cfg.w_hint
    BM = cfg.bm
    BN_OUT = cfg.bn_out
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert THREADS <= 512

    # Per-`my` double-buffered A-LDS: `4 KiB` per buffer (`hi`: 4x32 v4i32 = 2 KiB,
    # `lo`: 4x32 v4i32 = 2 KiB) -> `8 KiB` per `my` slice.
    X_BUF_DW = 1024
    X_SLICE_DW = 2 * X_BUF_DW
    LDS_DW = waves_m * X_SLICE_DW
    LDS_BYTES = LDS_DW * 4
    assert BM * waves_n <= LDS_DW

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"glimmer_r97bw_ldsxsw_{BM}x{BN_OUT}_m{waves_m}n{waves_n}"
        f"_h{hint}_k{K}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pkp = fx.get_iter(tile_peaks)
        shared = fx.SharedAllocator()
        lds_i32 = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % waves_n)
        my = _uniform(wave // waves_n)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * BM + my * 16)
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)

        p_idx = _uniform(n_block * waves_n + wn)
        p_ok = p_idx < half_panels
        p_safe = _uniform(p_ok.select(p_idx, fx.Int32(0)))
        tile_g = p_safe
        tile_u = _uniform(p_safe + half_panels)

        X_BUF_Q = X_BUF_DW // 4
        X_SLICE_Q = X_SLICE_DW // 4
        slice_lds_q = _uniform(my * X_SLICE_Q)

        row_cur = row0 + pos
        row_safe = (row_cur < m).select(row_cur, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff_g = _code_offset(tile_g, K, half, pos)
        # half_panels is always even (half_n % 32 == 0), so (tile_u & 1) == (tile_g & 1)
        # and w_voff_u - w_voff_g is a uniform scalar offset -> 0 extra VGPRs!
        w_up_delta = _uniform((half_panels >> 1) * (K * 16))
        f_dw_base_g = _uniform((tile_g >> 1) * (G * 16) + ((tile_g & 1) << 3))
        f_dw_base_u = _uniform((tile_u >> 1) * (G * 16) + ((tile_u & 1) << 3))

        # Cooperative A-load across `waves_n` waves in `my` slice into split
        # `hi` (4x32 v4i32) and `lo` (4x32 v4i32) planes!
        # Keep `a_hold` strictly 4 VGPRs (`wn in {4, 8}`) or 8 VGPRs (`wn=2`)
        # by splitting the 2 k32 halves across `gate` and `up` -> <= 96 VGPRs!
        if const_expr(waves_n <= 4):
            SUBS_PER_W = 4 // waves_n  # 2 (wn=2) or 1 (wn=4)
            a_hold = fx.make_rmem_tensor(SUBS_PER_W * 4, fx.Int32)

            def fetch_a_part(g_val, part_k32: int):
                g_soff = _uniform(g_val * GROUP + part_k32 * 16)
                for si in range_constexpr(SUBS_PER_W):
                    s_idx = _uniform(wn * SUBS_PER_W + si)
                    v = _load(
                        xp, x_voff, width=4, soffset=_uniform(g_soff + s_idx * 64)
                    )
                    for e in range_constexpr(4):
                        a_hold[si * 4 + e] = v[e]

            def store_a_part(buf_q, part_k32: int):
                l_id = _lane_id()
                for si in range_constexpr(SUBS_PER_W):
                    s_idx = _uniform(wn * SUBS_PER_W + si)
                    words = [fx.Int32(a_hold[si * 4 + e]) for e in range_constexpr(4)]
                    hi2, lo2 = _nibbles(words)
                    dw_hi = ((_uniform(buf_q + s_idx * 32) + l_id) << 2) + (
                        part_k32 << 1
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(hi2, fx.Int32), lds_i32 + dw_hi
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(lo2, fx.Int32), lds_i32 + (dw_hi + 512)
                    )
        else:
            # waves_n == 8: 1 chunk (16 bytes/lane) per wave -> ds_store_b64
            a_hold = fx.make_rmem_tensor(4, fx.Int32)
            c_sub = _uniform(wn >> 1)
            c_k32 = _uniform(wn & 1)
            a_c_off = _uniform(c_sub * 64 + c_k32 * 16)

            def fetch_a_part(g_val, part_k32: int):
                if const_expr(part_k32 == 0):
                    v = _load(
                        xp, x_voff, width=4, soffset=_uniform(g_val * GROUP + a_c_off)
                    )
                    for e in range_constexpr(4):
                        a_hold[e] = v[e]

            def store_a_part(buf_q, part_k32: int):
                if const_expr(part_k32 == 0):
                    l_id = _lane_id()
                    words = [fx.Int32(a_hold[e]) for e in range_constexpr(4)]
                    hi2, lo2 = _nibbles(words)
                    dw_hi = ((_uniform(buf_q + c_sub * 32) + l_id) << 2) + (c_k32 << 1)
                    fx.ptr_store(
                        fx.Vector.from_elements(hi2, fx.Int32), lds_i32 + dw_hi
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(lo2, fx.Int32), lds_i32 + (dw_hi + 512)
                    )

        # Single 16-VGPR weight buffer shared in-place across gate -> up -> nxt_gate!
        w_buf = fx.make_rmem_tensor(16, fx.Int32)

        def fetch_w_sub(is_up: bool, g_val, sub_i: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_i * 1024)
            if const_expr(is_up):
                w_soff = _uniform(w_soff + w_up_delta)
            v = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[sub_i * 4 + e] = v[e]

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        v8_ty = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        p2_46 = fx.Float32(_POW2_46)
        p2_m46 = fx.Float32(_POW2_M46)

        part_g = fx.make_rmem_tensor(8, fx.Float32)
        part_u = fx.make_rmem_tensor(8, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(8, fx.Float32)
            total_u = fx.make_rmem_tensor(8, fx.Float32)
            total_g.fill(0)
            total_u.fill(0)

        def run_panel(cur_buf_q, nxt_buf_q, is_up: bool, g_val, g_nxt):
            """Execute 16 WMMAs on single `acc` (`_C_INIT_I32`) + stream next panel."""
            # High-plane: 4x ds_load_b128 -> 8 WMMAs
            a_cur = fx.ptr_load(lds_i32 + ((cur_buf_q + lane) << 2), result_type=v4i32)
            a_nxt = fx.ptr_load(
                lds_i32 + ((_uniform(cur_buf_q + 32) + lane) << 2), result_type=v4i32
            )
            if const_expr(not is_up):
                fetch_a_part(g_nxt, 0)
            else:
                store_a_part(nxt_buf_q, 0)
                fetch_a_part(g_nxt, 1)
            _sched_barrier(0)

            w0 = [fx.Int32(w_buf[e]) for e in range_constexpr(4)]
            acc = _wmma_iu4_ab_init(
                [w0[0], w0[1]], [fx.Int32(a_cur[0]), fx.Int32(a_cur[1])]
            )
            acc = _wmma_iu4_ab(
                [w0[2], w0[3]], [fx.Int32(a_cur[2]), fx.Int32(a_cur[3])], acc, True
            )

            a_cur = fx.ptr_load(
                lds_i32 + ((_uniform(cur_buf_q + 64) + lane) << 2), result_type=v4i32
            )
            w1 = [fx.Int32(w_buf[4 + e]) for e in range_constexpr(4)]
            acc = _wmma_iu4_ab(
                [w1[0], w1[1]], [fx.Int32(a_nxt[0]), fx.Int32(a_nxt[1])], acc, True
            )
            acc = _wmma_iu4_ab(
                [w1[2], w1[3]], [fx.Int32(a_nxt[2]), fx.Int32(a_nxt[3])], acc, True
            )

            a_nxt = fx.ptr_load(
                lds_i32 + ((_uniform(cur_buf_q + 96) + lane) << 2), result_type=v4i32
            )
            w2 = [fx.Int32(w_buf[8 + e]) for e in range_constexpr(4)]
            acc = _wmma_iu4_ab(
                [w2[0], w2[1]], [fx.Int32(a_cur[0]), fx.Int32(a_cur[1])], acc, True
            )
            acc = _wmma_iu4_ab(
                [w2[2], w2[3]], [fx.Int32(a_cur[2]), fx.Int32(a_cur[3])], acc, True
            )

            # Preload lo[0] and issue sx_nxt (when up) so w_buf[3] never hits
            # loadcnt(0)!
            sx_nxt_v = None
            if const_expr(is_up):
                sx_nxt_v = _load(sp, sx_voff, width=1, soffset=_uniform(g_nxt * 4))
            a_cur = fx.ptr_load(
                lds_i32 + ((_uniform(cur_buf_q + 128) + lane) << 2), result_type=v4i32
            )
            w3 = [fx.Int32(w_buf[12 + e]) for e in range_constexpr(4)]
            acc = _wmma_iu4_ab(
                [w3[0], w3[1]], [fx.Int32(a_nxt[0]), fx.Int32(a_nxt[1])], acc, True
            )
            acc = _wmma_iu4_ab(
                [w3[2], w3[3]], [fx.Int32(a_nxt[2]), fx.Int32(a_nxt[3])], acc, True
            )
            _sched_barrier(0)

            # Shift single accumulator left by 4 (`acc = acc_hi << 4`)
            sh = llvm.mlir_undef(v8_ty)
            for i in range_constexpr(8):
                sh = llvm.insertelement(sh, (fx.Int32(acc[i]) << 4).ir_value(), _i32(i))
            acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
            _sched_barrier(0)

            # Low-plane: 4x ds_load_b128 -> 8 WMMAs, immediately overwriting each
            # dead w_buf[sub_i] with next panel's b128 load!
            nxt_up = not is_up
            nxt_g = g_nxt if is_up else g_val

            a_nxt = fx.ptr_load(
                lds_i32 + ((_uniform(cur_buf_q + 160) + lane) << 2), result_type=v4i32
            )
            if const_expr(_mutant == "nibble_swap"):
                # Intentional mutant: feed `a_nxt` instead of `a_cur`
                acc = _wmma_iu4_ab(
                    [w0[0], w0[1]], [fx.Int32(a_nxt[0]), fx.Int32(a_nxt[1])], acc, False
                )
            else:
                acc = _wmma_iu4_ab(
                    [w0[0], w0[1]], [fx.Int32(a_cur[0]), fx.Int32(a_cur[1])], acc, False
                )
            acc = _wmma_iu4_ab(
                [w0[2], w0[3]], [fx.Int32(a_cur[2]), fx.Int32(a_cur[3])], acc, False
            )
            _sched_barrier(0)
            fetch_w_sub(nxt_up, nxt_g, 0)

            a_cur = fx.ptr_load(
                lds_i32 + ((_uniform(cur_buf_q + 192) + lane) << 2), result_type=v4i32
            )
            acc = _wmma_iu4_ab(
                [w1[0], w1[1]], [fx.Int32(a_nxt[0]), fx.Int32(a_nxt[1])], acc, False
            )
            acc = _wmma_iu4_ab(
                [w1[2], w1[3]], [fx.Int32(a_nxt[2]), fx.Int32(a_nxt[3])], acc, False
            )
            _sched_barrier(0)
            fetch_w_sub(nxt_up, nxt_g, 1)

            a_nxt = fx.ptr_load(
                lds_i32 + ((_uniform(cur_buf_q + 224) + lane) << 2), result_type=v4i32
            )
            acc = _wmma_iu4_ab(
                [w2[0], w2[1]], [fx.Int32(a_cur[0]), fx.Int32(a_cur[1])], acc, False
            )
            acc = _wmma_iu4_ab(
                [w2[2], w2[3]], [fx.Int32(a_cur[2]), fx.Int32(a_cur[3])], acc, False
            )
            _sched_barrier(0)
            fetch_w_sub(nxt_up, nxt_g, 2)

            acc = _wmma_iu4_ab(
                [w3[0], w3[1]], [fx.Int32(a_nxt[0]), fx.Int32(a_nxt[1])], acc, False
            )
            acc = _wmma_iu4_ab(
                [w3[2], w3[3]], [fx.Int32(a_nxt[2]), fx.Int32(a_nxt[3])], acc, False
            )
            if const_expr(is_up):
                store_a_part(nxt_buf_q, 1)
            _sched_barrier(0)
            fetch_w_sub(nxt_up, nxt_g, 3)

            dots = [
                c0_f32 - fx.Int32(acc[i]).bitcast(fx.Float32)
                for i in range_constexpr(8)
            ]
            return dots, sx_nxt_v

        # Prologue: load & store g=0 A into buf 0, prefetch g=0 gate W + sx[0]
        fetch_a_part(fx.Int32(0), 0)
        store_a_part(slice_lds_q, 0)
        fetch_a_part(fx.Int32(0), 1)
        store_a_part(slice_lds_q, 1)
        sx_cur = _load(sp, sx_voff, width=1, soffset=fx.Int32(0))
        for si in range_constexpr(4):
            fetch_w_sub(False, fx.Int32(0), si)
        _lds_barrier(_strip_barrier)

        for seg_i in range(SEGS):
            part_g.fill(0)
            part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                parity = _uniform(g_val & 1)
                cur_buf_q = _uniform(
                    slice_lds_q + (parity == 0).select(fx.Int32(0), fx.Int32(X_BUF_Q))
                )
                nxt_buf_q = _uniform(
                    slice_lds_q + (parity == 0).select(fx.Int32(X_BUF_Q), fx.Int32(0))
                )

                # Load gate factors on independent SMEM pipe
                fg_dw = _uniform(f_dw_base_g + g_val * 16)
                wsg_lo = _sload4(fp, fg_dw)
                ofg_lo = _sload4(zp, fg_dw)
                _sched_barrier(0)
                wsg_hi = _sload4(fp, _uniform(fg_dw + 4))
                ofg_hi = _sload4(zp, _uniform(fg_dw + 4))

                dots_g, _ = run_panel(cur_buf_q, nxt_buf_q, False, g_val, g_nxt)

                # Gate exact FP32 dequant + load up factors on SMEM pipe
                fu_dw = _uniform(f_dw_base_u + g_val * 16)
                wsu_lo = _sload4(fp, fu_dw)
                ofu_lo = _sload4(zp, fu_dw)
                _sched_barrier(0)
                wsu_hi = _sload4(fp, _uniform(fu_dw + 4))
                ofu_hi = _sload4(zp, _uniform(fu_dw + 4))

                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_cur).to(fx.Float32)
                for e in range_constexpr(4):
                    ww = is_h0.select(wsg_lo[e], wsg_hi[e])
                    ow = is_h0.select(ofg_lo[e], ofg_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    if const_expr(_mutant == "drop_offset"):
                        pv0, pv1 = dots_g[i0], dots_g[i1]
                    else:
                        pv0 = _fma(sx_f, o0 * p2_46, dots_g[i0])
                        pv1 = _fma(sx_f, o1 * p2_46, dots_g[i1])
                    part_g[i0] = _fma(w0 * p2_m46, pv0, part_g[i0])
                    part_g[i1] = _fma(w1 * p2_m46, pv1, part_g[i1])

                dots_u, sx_nxt = run_panel(cur_buf_q, nxt_buf_q, True, g_val, g_nxt)

                for e in range_constexpr(4):
                    ww = is_h0.select(wsu_lo[e], wsu_hi[e])
                    ow = is_h0.select(ofu_lo[e], ofu_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    if const_expr(_mutant == "drop_offset"):
                        pv0, pv1 = dots_u[i0], dots_u[i1]
                    else:
                        pv0 = _fma(sx_f, o0 * p2_46, dots_u[i0])
                        pv1 = _fma(sx_f, o1 * p2_46, dots_u[i1])
                    part_u[i0] = _fma(w0 * p2_m46, pv0, part_u[i0])
                    part_u[i1] = _fma(w1 * p2_m46, pv1, part_u[i1])

                sx_cur = sx_nxt
                _lds_barrier(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for e in range_constexpr(8):
                    total_g[e] = fx.Float32(total_g[e]) + fx.Float32(part_g[e])
                    total_u[e] = fx.Float32(total_u[e]) + fx.Float32(part_u[e])

        # Epilogue: coalesced 16-byte BF16 `h_out` store + per-row `tile_peaks`
        res_g = total_g if const_expr(HAS_TOTAL) else part_g
        res_u = total_u if const_expr(HAS_TOTAL) else part_u
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        ep_row = row0 + ep_pos
        row_valid = ep_row < m
        row_safe_ep = row_valid.select(ep_row, fx.Int32(0))
        scale = fx.Float32(xs[row_safe_ep])
        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((p_safe * 16 + ep_half * 8) >> 1)

        words = []
        w_pk = fx.Float32(0.0)
        for e in range_constexpr(4):
            g0 = fx.Float32(res_g[2 * e])
            u0 = fx.Float32(res_u[2 * e])
            g1 = fx.Float32(res_g[2 * e + 1])
            u1 = fx.Float32(res_u[2 * e + 1])
            if const_expr(not HAS_TOTAL):
                g0 = fx.Float32(0.0) + g0
                u0 = fx.Float32(0.0) + u0
                g1 = fx.Float32(0.0) + g1
                u1 = fx.Float32(0.0) + u1
            h0_raw, h0_f = _swiglu_bf16(g0, u0, scale, single_round)
            h1_raw, h1_f = _swiglu_bf16(g1, u1, scale, single_round)
            words.append(_bf16_pair_raw(h0_raw, h1_raw))
            w_pk = _maxnum(w_pk, _maxnum(_fabs(h0_f), _fabs(h1_f)))

        if row_valid & p_ok:
            fx.ptr_store(
                fx.Vector.from_elements(words, fx.Int32),
                hp + (fx.Int64(ep_row) * half_n_dw + col0_dw),
            )
        w_pk = p_ok.select(w_pk, fx.Float32(0.0))
        peer_pk = fx.Float32(w_pk.shuffle_xor(16, 32))
        w_pk = _maxnum(w_pk, peer_pk)
        lrow = my * 16 + ep_pos
        if ep_half == 0:
            fx.ptr_store(w_pk.bitcast(fx.Int32), lds_i32 + (lrow * waves_n + wn))

        _lds_barrier(_strip_barrier)
        if wn == 0:  # noqa: SIM102
            if ep_half == 0:
                pk_acc = fx.Float32(0.0)
                for w_i in range_constexpr(waves_n):
                    v_i32 = fx.Int32(fx.ptr_load(lds_i32 + (lrow * waves_n + w_i)))
                    pk_acc = _maxnum(pk_acc, v_i32.bitcast(fx.Float32))
                if row_valid:
                    fx.ptr_store(pk_acc, pkp + (ep_row * grid_n + n_block))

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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 2A: `reg` — ZERO K-Loop LDS, ZERO K-Loop Barriers Direct-Reg `b128`
# ---------------------------------------------------------------------------


def _get_reg_gemm_launcher(
    K: int,
    cfg: R9700BwMidmGemmConfig,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    key = ("r97bw_reg_gemm", K, cfg, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "reg" and cfg.wt in (1, 2)
    assert cfg.waves_m in (2, 3, 4) and cfg.waves_n in (1, 2, 4)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    waves_m = cfg.waves_m
    waves_n = cfg.waves_n
    wt = cfg.wt
    waves_k = cfg.waves_k
    hint = cfg.w_hint
    assert SEGS % waves_k == 0
    WAVE_SEGS = SEGS // waves_k
    WAVE_G = WAVE_SEGS * SEG

    BM = cfg.bm
    BN = cfg.bn
    WAVES = waves_m * waves_n * waves_k
    THREADS = 32 * WAVES
    assert THREADS <= 512
    HAS_TOTAL = (waves_k == 1) and (SEGS > 1)
    RED_DW = SEGS * BM * BN if waves_k > 1 else 0
    LDS_BYTES = RED_DW * 4
    assert LDS_BYTES <= 65536

    kname = (
        f"glimmer_r97bw_reg_{BM}x{BN}_m{waves_m}n{waves_n}_wt{wt}_wk{waves_k}"
        f"_h{hint}_k{K}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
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
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        if const_expr(RED_DW > 0):
            lds_r = _lds(shared, RED_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % waves_n) if const_expr(waves_n > 1) else fx.Int32(0)
        w_rem = _uniform(wave // waves_n) if const_expr(waves_n > 1) else wave
        my = _uniform(w_rem % waves_m)
        wk = _uniform(w_rem // waves_m) if const_expr(waves_k > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * BM + my * 16)
        wave_seg0 = _uniform(wk * WAVE_SEGS)
        g_start = _uniform(wave_seg0 * SEG)
        g_end = _uniform(g_start + WAVE_G)

        row_cur = row0 + pos
        row_safe = (row_cur < m).select(row_cur, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        if const_expr(wt == 2):
            strip0 = _uniform(n_block * waves_n)
            n_strips = _uniform(n >> 5)
            strip_idx = _uniform(strip0 + wn)
            out_ok = strip_idx < n_strips
            strip_safe = _uniform(out_ok.select(strip_idx, fx.Int32(0)))
            # Tile 1 is strictly +256 bytes from tile 0 -> fold into soffset (-1 VGPR!)
            w_voff0 = _code_offset(strip_safe << 1, K, half, pos)
            f_dw_base0 = _uniform(strip_safe * (G * 16))
            f_dw_base1 = _uniform(f_dw_base0 + 8)

            w_buf = fx.make_rmem_tensor(8, fx.Int32)

            def fetch_w0(g_val, sub_val: int):
                w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
                v0 = _load(wp, w_voff0, width=4, hint=hint, soffset=w_soff)
                for e in range_constexpr(4):
                    w_buf[e] = v0[e]

            def fetch_w1(g_val, sub_val: int):
                w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024 + 256)
                v1 = _load(wp, w_voff0, width=4, hint=hint, soffset=w_soff)
                for e in range_constexpr(4):
                    w_buf[4 + e] = v1[e]
        else:
            tile0 = _uniform(n_block * waves_n)
            n_tiles = _uniform(n >> 4)
            tile_idx = _uniform(tile0 + wn)
            out_ok = tile_idx < n_tiles
            tile_safe = _uniform(out_ok.select(tile_idx, fx.Int32(0)))
            w_voff0 = _code_offset(tile_safe, K, half, pos)
            f_dw_base0 = _uniform((tile_safe >> 1) * (G * 16) + ((tile_safe & 1) << 3))

            w_buf = fx.make_rmem_tensor(8, fx.Int32)  # depth=2 rolling FIFO

            def fetch_w_slot(slot: int, g_val, sub_val: int):
                w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
                v = _load(wp, w_voff0, width=4, hint=hint, soffset=w_soff)
                for e in range_constexpr(4):
                    w_buf[slot * 4 + e] = v[e]

            def pop_and_fetch_w1(g_val, sub_val: int):
                wc = [fx.Int32(w_buf[e]) for e in range_constexpr(4)]
                for e in range_constexpr(4):
                    w_buf[e] = w_buf[4 + e]
                fetch_w_slot(1, g_val, sub_val)
                return wc

        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part = fx.make_rmem_tensor(8 * wt, fx.Float32)
        if const_expr(HAS_TOTAL):
            total = fx.make_rmem_tensor(8 * wt, fx.Float32)
            total.fill(0)

        if const_expr(wt == 2):
            fetch_w0(g_start, 0)
            fetch_w1(g_start, 0)
        else:
            fetch_w_slot(0, g_start, 0)
            fetch_w_slot(1, g_start, 1)
        _sched_barrier(0)

        for seg_i in range(WAVE_SEGS):
            seg_abs = _uniform(wave_seg0 + seg_i)
            part.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_abs * SEG + step)
                g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))

                if const_expr(wt == 2):
                    acc_hi0 = zero_v8
                    acc_lo0 = zero_v8
                    acc_hi1 = zero_v8
                    acc_lo1 = zero_v8
                    sx_raw = None
                    f0 = f1 = None

                    for sub_i in range_constexpr(4):
                        w0_cur = [fx.Int32(w_buf[e]) for e in range_constexpr(4)]
                        w1_cur = [fx.Int32(w_buf[4 + e]) for e in range_constexpr(4)]
                        x_soff = _uniform(g_val * GROUP + sub_i * 64)
                        xv0 = _load(xp, x_voff, width=4, soffset=x_soff)
                        xv1 = _load(xp, x_voff, width=4, soffset=_uniform(x_soff + 16))
                        nxt_g = g_nxt if const_expr(sub_i == 3) else g_val
                        nxt_s = 0 if const_expr(sub_i == 3) else (sub_i + 1)
                        _sched_barrier(0)
                        fetch_w0(nxt_g, nxt_s)
                        _sched_barrier(0)

                        hi0, lo0 = _nibbles(
                            [fx.Int32(xv0[e]) for e in range_constexpr(4)]
                        )
                        if const_expr(_mutant == "nibble_swap"):
                            hi0, lo0 = lo0, hi0
                        acc_hi0 = _wmma_iu4_ab(
                            [w0_cur[0], w0_cur[1]], hi0, acc_hi0, True
                        )
                        acc_lo0 = _wmma_iu4_ab(
                            [w0_cur[0], w0_cur[1]], lo0, acc_lo0, False
                        )
                        acc_hi1 = _wmma_iu4_ab(
                            [w1_cur[0], w1_cur[1]], hi0, acc_hi1, True
                        )
                        acc_lo1 = _wmma_iu4_ab(
                            [w1_cur[0], w1_cur[1]], lo0, acc_lo1, False
                        )
                        _sched_barrier(0)

                        hi1, lo1 = _nibbles(
                            [fx.Int32(xv1[e]) for e in range_constexpr(4)]
                        )
                        acc_hi0 = _wmma_iu4_ab(
                            [w0_cur[2], w0_cur[3]], hi1, acc_hi0, True
                        )
                        acc_lo0 = _wmma_iu4_ab(
                            [w0_cur[2], w0_cur[3]], lo1, acc_lo0, False
                        )
                        if const_expr(sub_i == 3):
                            sx_raw = _load(
                                sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                            )
                            g_fdw = _uniform(g_val * 16)
                            fdw0 = _uniform(f_dw_base0 + g_fdw)
                            fdw1 = _uniform(f_dw_base1 + g_fdw)
                            w0l = _sload4(fp, fdw0)
                            o0l = _sload4(zp, fdw0)
                            w1l = _sload4(fp, fdw1)
                            o1l = _sload4(zp, fdw1)
                            _sched_barrier(0)
                            w0h = _sload4(fp, _uniform(fdw0 + 4))
                            o0h = _sload4(zp, _uniform(fdw0 + 4))
                            w1h = _sload4(fp, _uniform(fdw1 + 4))
                            o1h = _sload4(zp, _uniform(fdw1 + 4))
                            f0 = (w0l, w0h, o0l, o0h)
                            f1 = (w1l, w1h, o1l, o1h)
                        _sched_barrier(0)
                        fetch_w1(nxt_g, nxt_s)
                        _sched_barrier(0)
                        acc_hi1 = _wmma_iu4_ab(
                            [w1_cur[2], w1_cur[3]], hi1, acc_hi1, True
                        )
                        acc_lo1 = _wmma_iu4_ab(
                            [w1_cur[2], w1_cur[3]], lo1, acc_lo1, False
                        )
                        _sched_barrier(0)

                    is_h0 = (_lane_id() >> 4) == 0
                    sx_f = fx.Int32(sx_raw).to(fx.Float32)
                    for jt, (ah, al, f_tup) in enumerate(
                        ((acc_hi0, acc_lo0, f0), (acc_hi1, acc_lo1, f1))
                    ):
                        ws_lo, ws_hi, off_lo, off_hi = f_tup
                        for e in range_constexpr(4):
                            ww = is_h0.select(ws_lo[e], ws_hi[e])
                            ow = is_h0.select(off_lo[e], off_hi[e])
                            w0, w1 = _unpack_f16_pair(ww)
                            o0, o1 = _unpack_f16_pair(ow)
                            i0, i1 = 2 * e, 2 * e + 1
                            d0 = ((fx.Int32(ah[i0]) << 4) + fx.Int32(al[i0])).to(
                                fx.Float32
                            )
                            d1 = ((fx.Int32(ah[i1]) << 4) + fx.Int32(al[i1])).to(
                                fx.Float32
                            )
                            if const_expr(_mutant == "drop_offset"):
                                v0_f, v1_f = d0, d1
                            else:
                                v0_f = _fma(o0, sx_f, d0)
                                v1_f = _fma(o1, sx_f, d1)
                            part[jt * 8 + i0] = _fma(w0, v0_f, part[jt * 8 + i0])
                            part[jt * 8 + i1] = _fma(w1, v1_f, part[jt * 8 + i1])
                else:
                    acc_hi0 = zero_v8
                    acc_lo0 = zero_v8
                    sx_raw = None
                    ws_lo = ws_hi = off_lo = off_hi = None

                    for sub_i in range_constexpr(4):
                        x_soff = _uniform(g_val * GROUP + sub_i * 64)
                        xv0 = _load(xp, x_voff, width=4, soffset=x_soff)
                        xv1 = _load(xp, x_voff, width=4, soffset=_uniform(x_soff + 16))
                        if const_expr(sub_i == 2):
                            sx_raw = _load(
                                sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                            )
                            fdw0 = _uniform(f_dw_base0 + g_val * 16)
                            ws_lo = _sload4(fp, fdw0)
                            off_lo = _sload4(zp, fdw0)
                            _sched_barrier(0)
                            ws_hi = _sload4(fp, _uniform(fdw0 + 4))
                            off_hi = _sload4(zp, _uniform(fdw0 + 4))
                        pf_sub = sub_i + 2
                        if const_expr(pf_sub < 4):
                            w_cur = pop_and_fetch_w1(g_val, pf_sub)
                        else:
                            w_cur = pop_and_fetch_w1(g_nxt, pf_sub - 4)
                        _sched_barrier(0)

                        hi0, lo0 = _nibbles(
                            [fx.Int32(xv0[e]) for e in range_constexpr(4)]
                        )
                        if const_expr(_mutant == "nibble_swap"):
                            hi0, lo0 = lo0, hi0
                        acc_hi0 = _wmma_iu4_ab([w_cur[0], w_cur[1]], hi0, acc_hi0, True)
                        acc_lo0 = _wmma_iu4_ab(
                            [w_cur[0], w_cur[1]], lo0, acc_lo0, False
                        )
                        _sched_barrier(0)

                        hi1, lo1 = _nibbles(
                            [fx.Int32(xv1[e]) for e in range_constexpr(4)]
                        )
                        acc_hi0 = _wmma_iu4_ab([w_cur[2], w_cur[3]], hi1, acc_hi0, True)
                        acc_lo0 = _wmma_iu4_ab(
                            [w_cur[2], w_cur[3]], lo1, acc_lo0, False
                        )
                        _sched_barrier(0)

                    is_h0 = (_lane_id() >> 4) == 0
                    sx_f = fx.Int32(sx_raw).to(fx.Float32)
                    for e in range_constexpr(4):
                        ww = is_h0.select(ws_lo[e], ws_hi[e])
                        ow = is_h0.select(off_lo[e], off_hi[e])
                        w0, w1 = _unpack_f16_pair(ww)
                        o0, o1 = _unpack_f16_pair(ow)
                        i0, i1 = 2 * e, 2 * e + 1
                        d0 = ((fx.Int32(acc_hi0[i0]) << 4) + fx.Int32(acc_lo0[i0])).to(
                            fx.Float32
                        )
                        d1 = ((fx.Int32(acc_hi0[i1]) << 4) + fx.Int32(acc_lo0[i1])).to(
                            fx.Float32
                        )
                        if const_expr(_mutant == "drop_offset"):
                            v0_f, v1_f = d0, d1
                        else:
                            v0_f = _fma(o0, sx_f, d0)
                            v1_f = _fma(o1, sx_f, d1)
                        part[i0] = _fma(w0, v0_f, part[i0])
                        part[i1] = _fma(w1, v1_f, part[i1])

            if const_expr(waves_k > 1):
                ep_l = _lane_id()
                ep_p, ep_h = ep_l & 15, ep_l >> 4
                lrow = my * 16 + ep_p
                for jt in range_constexpr(wt):
                    base_r = (
                        seg_abs * (BM * BN) + lrow * BN + (wn * wt + jt) * 16 + ep_h * 8
                    )
                    v0 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[jt * 8 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    v1 = fx.Vector.from_elements(
                        [
                            fx.Float32(part[jt * 8 + 4 + e]).bitcast(fx.Int32)
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    fx.ptr_store(v0, lds_r + base_r)
                    fx.ptr_store(v1, lds_r + (base_r + 4))
            elif const_expr(HAS_TOTAL):
                for e in range_constexpr(8 * wt):
                    total[e] = fx.Float32(total[e]) + fx.Float32(part[e])

        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        ep_row = row0 + ep_pos
        n_dw = fx.Int64(n >> 1)
        v4i32 = fx.Vector.make_type(4, fx.Int32)

        if const_expr(waves_k > 1):
            _lds_barrier(_strip_barrier)
            if wk == 0:  # noqa: SIM102
                if (ep_row < m) & out_ok:
                    scale = fx.Float32(xs[ep_row])
                    row_dw = fx.Int64(ep_row) * n_dw
                    lrow = my * 16 + ep_pos
                    for jt in range_constexpr(wt):
                        col0 = (
                            ((strip_idx << 1) + jt) * 16 + ep_half * 8
                            if const_expr(wt == 2)
                            else tile_idx * 16 + ep_half * 8
                        )
                        base_c = lrow * BN + (wn * wt + jt) * 16 + ep_half * 8
                        acc_f = [fx.Float32(0.0)] * 8
                        for s_i in range_constexpr(SEGS):
                            s_off = s_i * (BM * BN) + base_c
                            rv0 = fx.ptr_load(lds_r + s_off, result_type=v4i32)
                            rv1 = fx.ptr_load(lds_r + (s_off + 4), result_type=v4i32)
                            for e in range_constexpr(4):
                                acc_f[e] = acc_f[e] + fx.Int32(rv0[e]).bitcast(
                                    fx.Float32
                                )
                                acc_f[4 + e] = acc_f[4 + e] + fx.Int32(rv1[e]).bitcast(
                                    fx.Float32
                                )
                        words = [
                            _bf16_pair(acc_f[2 * e] * scale, acc_f[2 * e + 1] * scale)
                            for e in range_constexpr(4)
                        ]
                        fx.ptr_store(
                            fx.Vector.from_elements(words, fx.Int32),
                            op + (row_dw + fx.Int64(col0 >> 1)),
                        )
        else:
            src = total if const_expr(HAS_TOTAL) else part
            if (ep_row < m) & out_ok:
                scale = fx.Float32(xs[ep_row])
                row_dw = fx.Int64(ep_row) * n_dw
                for jt in range_constexpr(wt):
                    col0 = (
                        ((strip_idx << 1) + jt) * 16 + ep_half * 8
                        if const_expr(wt == 2)
                        else tile_idx * 16 + ep_half * 8
                    )
                    words = []
                    for e in range_constexpr(4):
                        v0_f = fx.Float32(src[jt * 8 + 2 * e])
                        v1_f = fx.Float32(src[jt * 8 + 2 * e + 1])
                        if const_expr(not HAS_TOTAL):
                            v0_f = fx.Float32(0.0) + v0_f
                            v1_f = fx.Float32(0.0) + v1_f
                        words.append(_bf16_pair(v0_f * scale, v1_f * scale))
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (row_dw + fx.Int64(col0 >> 1)),
                    )

    @flyc.jit
    def _launch(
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
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, out, m, n, grid_m).launch(
            grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 2B: `reg_sw` — ZERO K-Loop LDS, ZERO K-Loop Barriers Direct-Reg
#            `b128` Fused Gate+Up+SwiGLU+Peaks (`<= 1 KiB` Epilogue LDS!)
# ---------------------------------------------------------------------------


def _get_reg_swiglu_launcher(
    K: int,
    cfg: R9700BwMidmSwiGluConfig,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    key = ("r97bw_reg_sw", K, cfg, single_round, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "reg_sw"
    assert cfg.waves_m in (2, 3, 4) and cfg.waves_n in (2, 4)

    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    waves_m = cfg.waves_m
    waves_n = cfg.waves_n
    hint = cfg.w_hint
    BM = cfg.bm
    BN_OUT = cfg.bn_out
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert THREADS <= 512

    # Tiny epilogue-only peak LDS (`<= 1 KiB`!): ZERO K-loop LDS, ZERO K-loop bar!
    PEAK_LDS_DW = BM * waves_n
    LDS_BYTES = PEAK_LDS_DW * 4

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"glimmer_r97bw_regsw_{BM}x{BN_OUT}_m{waves_m}n{waves_n}"
        f"_h{hint}_k{K}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        pkp = fx.get_iter(tile_peaks)
        shared = fx.SharedAllocator()
        lds_pk = _lds(shared, PEAK_LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % waves_n)
        my = _uniform(wave // waves_n)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * BM + my * 16)
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)

        p_idx = _uniform(n_block * waves_n + wn)
        p_ok = p_idx < half_panels
        p_safe = _uniform(p_ok.select(p_idx, fx.Int32(0)))
        tile_g = p_safe
        tile_u = _uniform(p_safe + half_panels)

        row_cur = row0 + pos
        row_safe = (row_cur < m).select(row_cur, fx.Int32(0))
        x_voff = row_safe * K + (half << 5)
        sx_voff = row_safe * (G * 4)

        w_voff_g = _code_offset(tile_g, K, half, pos)
        w_up_delta = _uniform((half_panels >> 1) * (K * 16))
        f_dw_base_g = _uniform((tile_g >> 1) * (G * 16) + ((tile_g & 1) << 3))
        f_dw_base_u = _uniform((tile_u >> 1) * (G * 16) + ((tile_u & 1) << 3))

        # Rolling 1-step-ahead b128 buffer: gate(4) + up(4) = 8 VGPRs!
        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        def fetch_wg(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            vg = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[e] = vg[e]

        def fetch_wu(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024 + w_up_delta)
            vu = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[4 + e] = vu[e]

        zero_v8 = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part_g = fx.make_rmem_tensor(8, fx.Float32)
        part_u = fx.make_rmem_tensor(8, fx.Float32)
        if const_expr(HAS_TOTAL):
            total_g = fx.make_rmem_tensor(8, fx.Float32)
            total_u = fx.make_rmem_tensor(8, fx.Float32)
            total_g.fill(0)
            total_u.fill(0)

        fetch_wg(fx.Int32(0), 0)
        fetch_wu(fx.Int32(0), 0)
        _sched_barrier(0)

        for seg_i in range(SEGS):
            part_g.fill(0)
            part_u.fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))

                acc_hig = zero_v8
                acc_log = zero_v8
                acc_hiu = zero_v8
                acc_lou = zero_v8
                sx_raw = None
                fg = fu = None

                for sub_i in range_constexpr(4):
                    wg_cur = [fx.Int32(w_buf[e]) for e in range_constexpr(4)]
                    wu_cur = [fx.Int32(w_buf[4 + e]) for e in range_constexpr(4)]
                    x_soff = _uniform(g_val * GROUP + sub_i * 64)
                    xv0 = _load(xp, x_voff, width=4, soffset=x_soff)
                    xv1 = _load(xp, x_voff, width=4, soffset=_uniform(x_soff + 16))
                    nxt_g = g_nxt if const_expr(sub_i == 3) else g_val
                    nxt_s = 0 if const_expr(sub_i == 3) else (sub_i + 1)
                    _sched_barrier(0)
                    fetch_wg(nxt_g, nxt_s)
                    _sched_barrier(0)

                    hi0, lo0 = _nibbles([fx.Int32(xv0[e]) for e in range_constexpr(4)])
                    if const_expr(_mutant == "nibble_swap"):
                        hi0, lo0 = lo0, hi0
                    acc_hig = _wmma_iu4_ab([wg_cur[0], wg_cur[1]], hi0, acc_hig, True)
                    acc_log = _wmma_iu4_ab([wg_cur[0], wg_cur[1]], lo0, acc_log, False)
                    acc_hiu = _wmma_iu4_ab([wu_cur[0], wu_cur[1]], hi0, acc_hiu, True)
                    acc_lou = _wmma_iu4_ab([wu_cur[0], wu_cur[1]], lo0, acc_lou, False)
                    _sched_barrier(0)

                    hi1, lo1 = _nibbles([fx.Int32(xv1[e]) for e in range_constexpr(4)])
                    acc_hig = _wmma_iu4_ab([wg_cur[2], wg_cur[3]], hi1, acc_hig, True)
                    acc_log = _wmma_iu4_ab([wg_cur[2], wg_cur[3]], lo1, acc_log, False)
                    if const_expr(sub_i == 3):
                        sx_raw = _load(
                            sp, sx_voff, width=1, soffset=_uniform(g_val * 4)
                        )
                        g_fdw = _uniform(g_val * 16)
                        fdwg = _uniform(f_dw_base_g + g_fdw)
                        fdwu = _uniform(f_dw_base_u + g_fdw)
                        wgl = _sload4(fp, fdwg)
                        ogl = _sload4(zp, fdwg)
                        wul = _sload4(fp, fdwu)
                        oul = _sload4(zp, fdwu)
                        _sched_barrier(0)
                        wgh = _sload4(fp, _uniform(fdwg + 4))
                        ogh = _sload4(zp, _uniform(fdwg + 4))
                        wuh = _sload4(fp, _uniform(fdwu + 4))
                        ouh = _sload4(zp, _uniform(fdwu + 4))
                        fg = (wgl, wgh, ogl, ogh)
                        fu = (wul, wuh, oul, ouh)
                    _sched_barrier(0)
                    fetch_wu(nxt_g, nxt_s)
                    _sched_barrier(0)
                    acc_hiu = _wmma_iu4_ab([wu_cur[2], wu_cur[3]], hi1, acc_hiu, True)
                    acc_lou = _wmma_iu4_ab([wu_cur[2], wu_cur[3]], lo1, acc_lou, False)
                    _sched_barrier(0)

                is_h0 = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for p_arr, ah, al, f_tup in (
                    (part_g, acc_hig, acc_log, fg),
                    (part_u, acc_hiu, acc_lou, fu),
                ):
                    ws_lo, ws_hi, off_lo, off_hi = f_tup
                    for e in range_constexpr(4):
                        ww = is_h0.select(ws_lo[e], ws_hi[e])
                        ow = is_h0.select(off_lo[e], off_hi[e])
                        w0, w1 = _unpack_f16_pair(ww)
                        o0, o1 = _unpack_f16_pair(ow)
                        i0, i1 = 2 * e, 2 * e + 1
                        d0 = ((fx.Int32(ah[i0]) << 4) + fx.Int32(al[i0])).to(fx.Float32)
                        d1 = ((fx.Int32(ah[i1]) << 4) + fx.Int32(al[i1])).to(fx.Float32)
                        if const_expr(_mutant == "drop_offset"):
                            v0_f, v1_f = d0, d1
                        else:
                            v0_f = _fma(o0, sx_f, d0)
                            v1_f = _fma(o1, sx_f, d1)
                        p_arr[i0] = _fma(w0, v0_f, p_arr[i0])
                        p_arr[i1] = _fma(w1, v1_f, p_arr[i1])

            if const_expr(HAS_TOTAL):
                for e in range_constexpr(8):
                    total_g[e] = fx.Float32(total_g[e]) + fx.Float32(part_g[e])
                    total_u[e] = fx.Float32(total_u[e]) + fx.Float32(part_u[e])

        # Epilogue: coalesced 16-byte BF16 `h_out` store + tiny peak LDS reduce
        res_g = total_g if const_expr(HAS_TOTAL) else part_g
        res_u = total_u if const_expr(HAS_TOTAL) else part_u
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        ep_row = row0 + ep_pos
        row_valid = ep_row < m
        row_safe_ep = row_valid.select(ep_row, fx.Int32(0))
        scale = fx.Float32(xs[row_safe_ep])
        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((p_safe * 16 + ep_half * 8) >> 1)

        words = []
        w_pk = fx.Float32(0.0)
        for e in range_constexpr(4):
            g0 = fx.Float32(res_g[2 * e])
            u0 = fx.Float32(res_u[2 * e])
            g1 = fx.Float32(res_g[2 * e + 1])
            u1 = fx.Float32(res_u[2 * e + 1])
            if const_expr(not HAS_TOTAL):
                g0 = fx.Float32(0.0) + g0
                u0 = fx.Float32(0.0) + u0
                g1 = fx.Float32(0.0) + g1
                u1 = fx.Float32(0.0) + u1
            h0_raw, h0_f = _swiglu_bf16(g0, u0, scale, single_round)
            h1_raw, h1_f = _swiglu_bf16(g1, u1, scale, single_round)
            words.append(_bf16_pair_raw(h0_raw, h1_raw))
            w_pk = _maxnum(w_pk, _maxnum(_fabs(h0_f), _fabs(h1_f)))

        if row_valid & p_ok:
            fx.ptr_store(
                fx.Vector.from_elements(words, fx.Int32),
                hp + (fx.Int64(ep_row) * half_n_dw + col0_dw),
            )
        w_pk = p_ok.select(w_pk, fx.Float32(0.0))
        peer_pk = fx.Float32(w_pk.shuffle_xor(16, 32))
        w_pk = _maxnum(w_pk, peer_pk)
        lrow = my * 16 + ep_pos
        if ep_half == 0:
            fx.ptr_store(w_pk.bitcast(fx.Int32), lds_pk + (lrow * waves_n + wn))

        _lds_barrier(_strip_barrier)
        if wn == 0:  # noqa: SIM102
            if ep_half == 0:
                pk_acc = fx.Float32(0.0)
                for w_i in range_constexpr(waves_n):
                    v_i32 = fx.Int32(fx.ptr_load(lds_pk + (lrow * waves_n + w_i)))
                    pk_acc = _maxnum(pk_acc, v_i32.bitcast(fx.Float32))
                if row_valid:
                    fx.ptr_store(pk_acc, pkp + (ep_row * grid_n + n_block))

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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, grid_m, grid_n
        ).launch(grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 1C & 2C: Ultra-BW `grid_m == 1` W4A16 Fused `draft_gu` (`M=17..64`)
#                 (`0` `v_permlanex16`, `100% b128` W, `100% global_store_b128`)
# ---------------------------------------------------------------------------


def _get_w4a16_reg_swiglu_launcher(
    K: int,
    cfg: R9700BwMidmW4A16SwiGluConfig,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    """Design 2C (`w4a16_reg_sw`): 0 K-loop LDS, 0 K-loop barriers, direct-reg
    `b128` W4A16 fused `gate+up+SwiGLU` (`A_hw=W, B_hw=X` -> 0 `permlanex16`,
    128b SMEM factors, coalesced 16B `global_store_b128`, `<= 88` VGPRs!).
    """
    key = ("r97bw_w4a16_reg_sw", K, cfg, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "w4a16_reg_sw"
    assert cfg.waves_m in (2, 3, 4) and cfg.waves_n in (2, 4) and cfg.waves_k in (1, 2)

    G = K // GROUP
    waves_m = cfg.waves_m
    waves_n = cfg.waves_n
    waves_k = cfg.waves_k
    hint = cfg.w_hint
    assert G % waves_k == 0
    WAVE_G = G // waves_k

    BM = cfg.bm
    BN_OUT = cfg.bn_out
    WAVES = waves_m * waves_n * waves_k
    THREADS = 32 * WAVES
    assert THREADS <= 512
    # Only wk==1 stores gate(8)+up(8) into epilogue LDS when waves_k == 2
    RED_DW = BM * BN_OUT * 2 if waves_k > 1 else 0
    LDS_BYTES = RED_DW * 4
    assert LDS_BYTES <= 65536

    kname = (
        f"glimmer_r97bw_w4a16regsw_{BM}x{BN_OUT}_m{waves_m}n{waves_n}wk{waves_k}"
        f"_h{hint}_k{K}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        x_in: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
    ):
        xp, wp, fp, zp = _buffers(x_in, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        if const_expr(RED_DW > 0):
            lds_r = _lds(shared, RED_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % waves_n)
        w_rem = _uniform(wave // waves_n)
        my = _uniform(w_rem % waves_m)
        wk = _uniform(w_rem // waves_m) if const_expr(waves_k > 1) else fx.Int32(0)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * BM + my * 16)
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)

        p_idx = _uniform(n_block * waves_n + wn)
        p_ok = p_idx < half_panels
        p_safe = _uniform(p_ok.select(p_idx, fx.Int32(0)))
        tile_g = p_safe
        tile_u = _uniform(p_safe + half_panels)

        g_start = _uniform(wk * WAVE_G)
        g_end = _uniform(g_start + WAVE_G)

        row_cur = row0 + pos
        row_safe = (row_cur < m).select(row_cur, fx.Int32(0))
        # BF16 activations (2 B/elem): half=0 -> +0 B, half=1 -> +64 B (+32 elems)
        x_voff = row_safe * (K * 2) + (half << 6)

        w_voff_g = _code_offset(tile_g, K, half, pos)
        w_up_delta = _uniform((half_panels >> 1) * (K * 16))
        f_dw_base_g = _uniform((tile_g >> 1) * (G * 16) + ((tile_g & 1) << 3))
        f_dw_base_u = _uniform((tile_u >> 1) * (G * 16) + ((tile_u & 1) << 3))

        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        def fetch_wg(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            vg = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[e] = vg[e]

        def fetch_wu(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024 + w_up_delta)
            vu = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[4 + e] = vu[e]

        v8_f32 = ir.VectorType.get([8], ir.F32Type.get())
        v8_i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        zero_v8f = llvm.mlir_constant(
            ir.DenseElementsAttr.get_splat(
                v8_f32, ir.FloatAttr.get(ir.F32Type.get(), 0.0)
            )
        )
        c_75 = fx.Float32(7.5)

        tot_g = fx.make_rmem_tensor(8, fx.Float32)
        tot_u = fx.make_rmem_tensor(8, fx.Float32)
        tot_g.fill(0)
        tot_u.fill(0)

        fetch_wg(g_start, 0)
        fetch_wu(g_start, 0)
        _sched_barrier(0)

        for step in range(WAVE_G):
            g_val = _uniform(g_start + step)
            g_nxt = _uniform((g_val + 1 < g_end).select(g_val + 1, g_start))

            dot_g = zero_v8f
            dot_u = zero_v8f
            sx_half = fx.Float32(0.0)
            fg = fu = None

            for sub_i in range_constexpr(4):
                wg_cur = [fx.Int32(w_buf[e]) for e in range_constexpr(4)]
                wu_cur = [fx.Int32(w_buf[4 + e]) for e in range_constexpr(4)]
                nxt_g = g_nxt if const_expr(sub_i == 3) else g_val
                nxt_s = 0 if const_expr(sub_i == 3) else (sub_i + 1)
                x_base = _uniform(g_val * 512 + sub_i * 128)

                # Load all 4 BF16 x chunks in pairs; prefetch next wg/wu ahead!
                xv0 = _load(xp, x_voff, width=4, soffset=x_base)
                xv1 = _load(xp, x_voff, width=4, soffset=_uniform(x_base + 16))
                _sched_barrier(0)
                fetch_wg(nxt_g, nxt_s)
                _sched_barrier(0)

                for _si, (xv, wg_w, wu_w) in enumerate(
                    ((xv0, wg_cur[0], wu_cur[0]), (xv1, wg_cur[1], wu_cur[1]))
                ):
                    sx_half = _accum_sx_bf16_v4(xv, sx_half)
                    a_op = llvm.bitcast(v8_i16, xv.ir_value())
                    bg = _unpack_1word_v8i16_u4(
                        wu_w if const_expr(_mutant == "swap_gu") else wg_w
                    )
                    bu = _unpack_1word_v8i16_u4(
                        wg_w if const_expr(_mutant == "swap_gu") else wu_w
                    )
                    dot_g = _wmma_bf16_g12(bg, a_op, dot_g)
                    dot_u = _wmma_bf16_g12(bu, a_op, dot_u)
                _sched_barrier(0)

                xv2 = _load(xp, x_voff, width=4, soffset=_uniform(x_base + 32))
                xv3 = _load(xp, x_voff, width=4, soffset=_uniform(x_base + 48))
                if const_expr(sub_i == 3):
                    g_fdw = _uniform(g_val * 16)
                    fdwg = _uniform(f_dw_base_g + g_fdw)
                    fdwu = _uniform(f_dw_base_u + g_fdw)
                    wgl = _sload4(fp, fdwg)
                    ogl = _sload4(zp, fdwg)
                    wul = _sload4(fp, fdwu)
                    oul = _sload4(zp, fdwu)
                    _sched_barrier(0)
                    wgh = _sload4(fp, _uniform(fdwg + 4))
                    ogh = _sload4(zp, _uniform(fdwg + 4))
                    wuh = _sload4(fp, _uniform(fdwu + 4))
                    ouh = _sload4(zp, _uniform(fdwu + 4))
                    fg = (wgl, wgh, ogl, ogh)
                    fu = (wul, wuh, oul, ouh)
                _sched_barrier(0)
                fetch_wu(nxt_g, nxt_s)
                _sched_barrier(0)

                for xv, wg_w, wu_w in (
                    (xv2, wg_cur[2], wu_cur[2]),
                    (xv3, wg_cur[3], wu_cur[3]),
                ):
                    sx_half = _accum_sx_bf16_v4(xv, sx_half)
                    a_op = llvm.bitcast(v8_i16, xv.ir_value())
                    bg = _unpack_1word_v8i16_u4(wg_w)
                    bu = _unpack_1word_v8i16_u4(wu_w)
                    dot_g = _wmma_bf16_g12(bg, a_op, dot_g)
                    dot_u = _wmma_bf16_g12(bu, a_op, dot_u)
                _sched_barrier(0)

            sx_row = sx_half + fx.Float32(sx_half.shuffle_xor(16, 32))
            is_h0 = (_lane_id() >> 4) == 0
            for tot_arr, dot_v, f_tup in ((tot_g, dot_g, fg), (tot_u, dot_u, fu)):
                ws_lo, ws_hi, off_lo, off_hi = f_tup
                for e in range_constexpr(4):
                    ww = is_h0.select(ws_lo[e], ws_hi[e])
                    ow = is_h0.select(off_lo[e], off_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    d0 = fx.Float32(llvm.extractelement(dot_v, _i32(i0)))
                    d1 = fx.Float32(llvm.extractelement(dot_v, _i32(i1)))
                    if const_expr(_mutant == "drop_offset"):
                        v0_f, v1_f = d0, d1
                    else:
                        v0_f = _fma(o0 + c_75, sx_row, d0)
                        v1_f = _fma(o1 + c_75, sx_row, d1)
                    tot_arr[i0] = _fma(w0, v0_f, tot_arr[i0])
                    tot_arr[i1] = _fma(w1, v1_f, tot_arr[i1])

        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        ep_row = row0 + ep_pos
        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((p_safe * 16 + ep_half * 8) >> 1)

        if const_expr(waves_k > 1):
            lrow = my * 16 + ep_pos
            base_g = lrow * BN_OUT + wn * 16 + ep_half * 8
            base_u = BM * BN_OUT + base_g
            v4i32 = fx.Vector.make_type(4, fx.Int32)
            if wk == 1:
                vg0 = fx.Vector.from_elements(
                    [
                        fx.Float32(tot_g[e]).bitcast(fx.Int32)
                        for e in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                vg1 = fx.Vector.from_elements(
                    [
                        fx.Float32(tot_g[4 + e]).bitcast(fx.Int32)
                        for e in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                vu0 = fx.Vector.from_elements(
                    [
                        fx.Float32(tot_u[e]).bitcast(fx.Int32)
                        for e in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                vu1 = fx.Vector.from_elements(
                    [
                        fx.Float32(tot_u[4 + e]).bitcast(fx.Int32)
                        for e in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                fx.ptr_store(vg0, lds_r + base_g)
                fx.ptr_store(vg1, lds_r + (base_g + 4))
                fx.ptr_store(vu0, lds_r + base_u)
                fx.ptr_store(vu1, lds_r + (base_u + 4))
            _lds_barrier(_strip_barrier)
            if wk == 0:  # noqa: SIM102
                if (ep_row < m) & p_ok:
                    rg0 = fx.ptr_load(lds_r + base_g, result_type=v4i32)
                    rg1 = fx.ptr_load(lds_r + (base_g + 4), result_type=v4i32)
                    ru0 = fx.ptr_load(lds_r + base_u, result_type=v4i32)
                    ru1 = fx.ptr_load(lds_r + (base_u + 4), result_type=v4i32)
                    g_vals = [
                        fx.Float32(tot_g[e]) + fx.Int32(rg0[e]).bitcast(fx.Float32)
                        for e in range_constexpr(4)
                    ] + [
                        fx.Float32(tot_g[4 + e]) + fx.Int32(rg1[e]).bitcast(fx.Float32)
                        for e in range_constexpr(4)
                    ]
                    u_vals = [
                        fx.Float32(tot_u[e]) + fx.Int32(ru0[e]).bitcast(fx.Float32)
                        for e in range_constexpr(4)
                    ] + [
                        fx.Float32(tot_u[4 + e]) + fx.Int32(ru1[e]).bitcast(fx.Float32)
                        for e in range_constexpr(4)
                    ]
                    words = []
                    for e in range_constexpr(4):
                        g0, u0 = g_vals[2 * e], u_vals[2 * e]
                        g1, u1 = g_vals[2 * e + 1], u_vals[2 * e + 1]
                        h0 = (
                            g0
                            / (
                                fx.Float32(1.0)
                                + fx.Float32(llvm.intr_exp((-g0).ir_value()))
                            )
                        ) * u0
                        h1 = (
                            g1
                            / (
                                fx.Float32(1.0)
                                + fx.Float32(llvm.intr_exp((-g1).ir_value()))
                            )
                        ) * u1
                        words.append(_bf16_pair(h0, h1))
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (fx.Int64(ep_row) * half_n_dw + col0_dw),
                    )
        else:
            if (ep_row < m) & p_ok:
                words = []
                for e in range_constexpr(4):
                    g0 = fx.Float32(tot_g[2 * e])
                    u0 = fx.Float32(tot_u[2 * e])
                    g1 = fx.Float32(tot_g[2 * e + 1])
                    u1 = fx.Float32(tot_u[2 * e + 1])
                    h0 = (
                        g0
                        / (
                            fx.Float32(1.0)
                            + fx.Float32(llvm.intr_exp((-g0).ir_value()))
                        )
                    ) * u0
                    h1 = (
                        g1
                        / (
                            fx.Float32(1.0)
                            + fx.Float32(llvm.intr_exp((-g1).ir_value()))
                        )
                    ) * u1
                    words.append(_bf16_pair(h0, h1))
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    op + (fx.Int64(ep_row) * half_n_dw + col0_dw),
                )

    @flyc.jit
    def _launch(
        x_in: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(x_in, qw, ws, off, out, m, n, grid_m).launch(
            grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def _get_w4a16_ldsx_swiglu_launcher(
    K: int,
    cfg: R9700BwMidmW4A16SwiGluConfig,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[Callable, int]:
    """Design 1C (`w4a16_ldsx_sw`): 2D `(waves_m, waves_n)` shared `k_stage=128`
    double-buffered BF16 A-LDS (`8 KiB/my`) + direct `b128` W4A16 fused SwiGLU.
    """
    key = ("r97bw_w4a16_ldsx_sw", K, cfg, _strip_barrier, _mutant)
    if key in _builders:
        return _builders[key]

    assert cfg.family == "w4a16_ldsx_sw"
    assert cfg.waves_m in (2, 3, 4) and cfg.waves_n in (2, 4) and cfg.waves_k == 1

    G = K // GROUP
    waves_m = cfg.waves_m
    waves_n = cfg.waves_n
    hint = cfg.w_hint
    BM = cfg.bm
    BN_OUT = cfg.bn_out
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    assert THREADS <= 512 and 8 % waves_n == 0
    CHUNKS_PER_WAVE = 8 // waves_n  # 4 (wn=2) or 2 (wn=4) per k_stage=128

    # Double-buffered 4 KiB (`k_stage=128`: 2 sub_i x 4 s x 32 lanes x 4 dw = 1024 dw)
    X_BUF_DW = 1024
    X_SLICE_DW = 2 * X_BUF_DW
    LDS_DW = waves_m * X_SLICE_DW
    LDS_BYTES = LDS_DW * 4
    assert LDS_BYTES <= 65536

    kname = (
        f"glimmer_r97bw_w4a16ldsxsw_{BM}x{BN_OUT}_m{waves_m}n{waves_n}"
        f"_h{hint}_k{K}"
        + ("_noracebar" if _strip_barrier else "")
        + (f"_mut_{_mutant}" if _mutant else "")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        x_in: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
    ):
        xp, wp, fp, zp = _buffers(x_in, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        lds_i32 = _lds(shared, LDS_DW, fx.Int32)

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        wn = _uniform(wave % waves_n)
        my = _uniform(wave // waves_n)

        pid = _uniform(fx.block_idx.x)
        m_block = _uniform(pid % grid_m)
        n_block = _uniform(pid // grid_m)

        row0 = _uniform(m_block * BM + my * 16)
        half_n = _uniform(n >> 1)
        half_panels = _uniform(half_n >> 4)

        p_idx = _uniform(n_block * waves_n + wn)
        p_ok = p_idx < half_panels
        p_safe = _uniform(p_ok.select(p_idx, fx.Int32(0)))
        tile_g = p_safe
        tile_u = _uniform(p_safe + half_panels)

        X_BUF_Q = X_BUF_DW // 4
        X_SLICE_Q = X_SLICE_DW // 4
        slice_lds_q = _uniform(my * X_SLICE_Q)

        row_cur = row0 + pos
        row_safe = (row_cur < m).select(row_cur, fx.Int32(0))
        x_voff = row_safe * (K * 2) + (half << 6)

        w_voff_g = _code_offset(tile_g, K, half, pos)
        w_up_delta = _uniform((half_panels >> 1) * (K * 16))
        f_dw_base_g = _uniform((tile_g >> 1) * (G * 16) + ((tile_g & 1) << 3))
        f_dw_base_u = _uniform((tile_u >> 1) * (G * 16) + ((tile_u & 1) << 3))

        # 8 chunks in a k_stage=128 half-group: `c = (sub_local * 4 + s)` (0..7)
        a_chunk_soffs = []
        a_lds_chunk_q = []
        for ci in range_constexpr(CHUNKS_PER_WAVE):
            c_idx = _uniform(wn * CHUNKS_PER_WAVE + ci)
            a_chunk_soffs.append(_uniform((c_idx >> 2) * 128 + (c_idx & 3) * 16))
            a_lds_chunk_q.append(_uniform(c_idx * 32))

        a_hold = fx.make_rmem_tensor(CHUNKS_PER_WAVE * 4, fx.Int32)
        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        def fetch_a_half(g_val, half_g: int):
            base_s = _uniform(g_val * 512 + half_g * 256)
            for ci in range_constexpr(CHUNKS_PER_WAVE):
                v = _load(
                    xp, x_voff, width=4, soffset=_uniform(base_s + a_chunk_soffs[ci])
                )
                for e in range_constexpr(4):
                    a_hold[ci * 4 + e] = v[e]

        def store_a_half(buf_q):
            l_id = _lane_id()
            for ci in range_constexpr(CHUNKS_PER_WAVE):
                vec = fx.Vector.from_elements(
                    [fx.Int32(a_hold[ci * 4 + e]) for e in range_constexpr(4)],
                    fx.Int32,
                )
                fx.ptr_store(
                    vec, lds_i32 + ((_uniform(buf_q + a_lds_chunk_q[ci]) + l_id) << 2)
                )

        def fetch_wg(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024)
            vg = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[e] = vg[e]

        def fetch_wu(g_val, sub_val: int):
            w_soff = _uniform(g_val * _CODE_BYTES + sub_val * 1024 + w_up_delta)
            vu = _load(wp, w_voff_g, width=4, hint=hint, soffset=w_soff)
            for e in range_constexpr(4):
                w_buf[4 + e] = vu[e]

        v4i32 = fx.Vector.make_type(4, fx.Int32)
        v8_f32 = ir.VectorType.get([8], ir.F32Type.get())
        v8_i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        zero_v8f = llvm.mlir_constant(
            ir.DenseElementsAttr.get_splat(
                v8_f32, ir.FloatAttr.get(ir.F32Type.get(), 0.0)
            )
        )
        c_75 = fx.Float32(7.5)

        tot_g = fx.make_rmem_tensor(8, fx.Float32)
        tot_u = fx.make_rmem_tensor(8, fx.Float32)
        tot_g.fill(0)
        tot_u.fill(0)

        # Prologue: load & store g=0 half 0 into buf 0, prefetch sub_i=0 weights
        fetch_a_half(fx.Int32(0), 0)
        store_a_half(slice_lds_q)
        fetch_wg(fx.Int32(0), 0)
        fetch_wu(fx.Int32(0), 0)
        _lds_barrier(_strip_barrier)

        buf0_q = slice_lds_q
        buf1_q = _uniform(slice_lds_q + X_BUF_Q)

        for step in range(G):
            g_val = _uniform(step)
            g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))

            dot_g = zero_v8f
            dot_u = zero_v8f
            sx_half = fx.Float32(0.0)
            fg = fu = None

            for half_g in range_constexpr(2):
                cur_q = buf0_q if const_expr(half_g == 0) else buf1_q
                nxt_q = buf1_q if const_expr(half_g == 0) else buf0_q

                for sub_loc in range_constexpr(2):
                    sub_i = half_g * 2 + sub_loc
                    wg_cur = [fx.Int32(w_buf[e]) for e in range_constexpr(4)]
                    wu_cur = [fx.Int32(w_buf[4 + e]) for e in range_constexpr(4)]
                    nxt_g = g_nxt if const_expr(sub_i == 3) else g_val
                    nxt_s = 0 if const_expr(sub_i == 3) else (sub_i + 1)

                    if const_expr(sub_loc == 0):
                        if const_expr(half_g == 0):
                            fetch_a_half(g_val, 1)
                        else:
                            fetch_a_half(g_nxt, 0)
                    _sched_barrier(0)
                    fetch_wg(nxt_g, nxt_s)
                    _sched_barrier(0)

                    for s in range_constexpr(2):
                        c_q = _uniform(cur_q + (sub_loc * 4 + s) * 32)
                        av = fx.ptr_load(
                            lds_i32 + ((c_q + lane) << 2), result_type=v4i32
                        )
                        sx_half = _accum_sx_bf16_v4(av, sx_half)
                        a_op = llvm.bitcast(v8_i16, av.ir_value())
                        wg_w = wg_cur[s]
                        wu_w = wu_cur[s]
                        bg = _unpack_1word_v8i16_u4(
                            wu_w if const_expr(_mutant == "swap_gu") else wg_w
                        )
                        bu = _unpack_1word_v8i16_u4(
                            wg_w if const_expr(_mutant == "swap_gu") else wu_w
                        )
                        dot_g = _wmma_bf16_g12(bg, a_op, dot_g)
                        dot_u = _wmma_bf16_g12(bu, a_op, dot_u)

                    if const_expr(sub_i == 3):
                        g_fdw = _uniform(g_val * 16)
                        fdwg = _uniform(f_dw_base_g + g_fdw)
                        fdwu = _uniform(f_dw_base_u + g_fdw)
                        wgl = _sload4(fp, fdwg)
                        ogl = _sload4(zp, fdwg)
                        wul = _sload4(fp, fdwu)
                        oul = _sload4(zp, fdwu)
                        _sched_barrier(0)
                        wgh = _sload4(fp, _uniform(fdwg + 4))
                        ogh = _sload4(zp, _uniform(fdwg + 4))
                        wuh = _sload4(fp, _uniform(fdwu + 4))
                        ouh = _sload4(zp, _uniform(fdwu + 4))
                        fg = (wgl, wgh, ogl, ogh)
                        fu = (wul, wuh, oul, ouh)
                    _sched_barrier(0)
                    fetch_wu(nxt_g, nxt_s)
                    if const_expr(sub_loc == 1):
                        store_a_half(nxt_q)
                    _sched_barrier(0)

                    for s in range_constexpr(2):
                        c_q = _uniform(cur_q + (sub_loc * 4 + 2 + s) * 32)
                        av = fx.ptr_load(
                            lds_i32 + ((c_q + lane) << 2), result_type=v4i32
                        )
                        sx_half = _accum_sx_bf16_v4(av, sx_half)
                        a_op = llvm.bitcast(v8_i16, av.ir_value())
                        bg = _unpack_1word_v8i16_u4(wg_cur[2 + s])
                        bu = _unpack_1word_v8i16_u4(wu_cur[2 + s])
                        dot_g = _wmma_bf16_g12(bg, a_op, dot_g)
                        dot_u = _wmma_bf16_g12(bu, a_op, dot_u)
                    _sched_barrier(0)

                _lds_barrier(_strip_barrier)

            sx_row = sx_half + fx.Float32(sx_half.shuffle_xor(16, 32))
            is_h0 = (_lane_id() >> 4) == 0
            for tot_arr, dot_v, f_tup in ((tot_g, dot_g, fg), (tot_u, dot_u, fu)):
                ws_lo, ws_hi, off_lo, off_hi = f_tup
                for e in range_constexpr(4):
                    ww = is_h0.select(ws_lo[e], ws_hi[e])
                    ow = is_h0.select(off_lo[e], off_hi[e])
                    w0, w1 = _unpack_f16_pair(ww)
                    o0, o1 = _unpack_f16_pair(ow)
                    i0, i1 = 2 * e, 2 * e + 1
                    d0 = fx.Float32(llvm.extractelement(dot_v, _i32(i0)))
                    d1 = fx.Float32(llvm.extractelement(dot_v, _i32(i1)))
                    if const_expr(_mutant == "drop_offset"):
                        v0_f, v1_f = d0, d1
                    else:
                        v0_f = _fma(o0 + c_75, sx_row, d0)
                        v1_f = _fma(o1 + c_75, sx_row, d1)
                    tot_arr[i0] = _fma(w0, v0_f, tot_arr[i0])
                    tot_arr[i1] = _fma(w1, v1_f, tot_arr[i1])

        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        ep_row = row0 + ep_pos
        half_n_dw = fx.Int64(half_n >> 1)
        col0_dw = fx.Int64((p_safe * 16 + ep_half * 8) >> 1)
        if (ep_row < m) & p_ok:
            words = []
            for e in range_constexpr(4):
                g0 = fx.Float32(tot_g[2 * e])
                u0 = fx.Float32(tot_u[2 * e])
                g1 = fx.Float32(tot_g[2 * e + 1])
                u1 = fx.Float32(tot_u[2 * e + 1])
                h0 = (
                    g0 / (fx.Float32(1.0) + fx.Float32(llvm.intr_exp((-g0).ir_value())))
                ) * u0
                h1 = (
                    g1 / (fx.Float32(1.0) + fx.Float32(llvm.intr_exp((-g1).ir_value())))
                ) * u1
                words.append(_bf16_pair(h0, h1))
            fx.ptr_store(
                fx.Vector.from_elements(words, fx.Int32),
                op + (fx.Int64(ep_row) * half_n_dw + col0_dw),
            )

    @flyc.jit
    def _launch(
        x_in: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(x_in, qw, ws, off, out, m, n, grid_m).launch(
            grid=(grid_total, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Routing & Per-Op Spec Parsing (`VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC`)
# ---------------------------------------------------------------------------


def _op_tag(n: int, k: int) -> tuple[str, str] | None:
    if (n, k) == (39936, 6656):
        return ("tp1", "gu")
    if (n, k) == (6656, 19968):
        return ("tp1", "down")
    if (n, k) == (8704, 6656):
        return ("tp1", "qkv")
    if (n, k) == (6656, 4096):
        return ("tp1", "o")
    if (n, k) == (202048, 6656):
        return ("tp1", "lmhead")
    if (n, k) == (19968, 6656):
        return ("tp2", "gu")
    if (n, k) == (6656, 9984):
        return ("tp2", "down")
    if (n, k) == (4352, 6656):
        return ("tp2", "qkv")
    if (n, k) == (6656, 2048):
        return ("tp2", "o")
    if (n, k) == (101024, 6656):
        return ("tp2", "lmhead")
    return None


def _m_bucket(m: int) -> int:
    if m <= 32:
        return 32
    if m <= 48:
        return 48
    return 64


def _parse_spec() -> dict[str, str]:
    global _spec_cache
    raw = (
        getattr(envs, "VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC", "auto") or "auto"
    ).strip()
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


def pick_r9700_bw_midm_w4a8(m: int, n: int, k: int) -> R9700BwMidmGemmConfig | None:
    """Select ultra-BW `grid_m == 1` `gfx1201` W4A8 linear config (`17 <= M <= 64`)."""
    if m < 17 or m > 64 or n % 32 != 0 or k % GROUP != 0:
        return None
    tag = _op_tag(n, k)
    if tag is None:
        return None
    tp_s, op = tag
    if op == "gu":
        return None
    bkt = _m_bucket(m)
    spec = _parse_spec()
    for key in (
        f"{tp_s}_{op}:{m}",
        f"{n}x{k}:{m}",
        f"{op}:{m}",
        f"{tp_s}_{op}:m{bkt}",
        f"{op}:m{bkt}",
        f"{tp_s}_{op}",
        f"{n}x{k}",
        op,
    ):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = GEMM_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC gemm: {name!r}"
                )
            return cfg

    # Clean initial auto policy (strict `grid_m == 1`, `<= 96` VGPRs, `>= 24w/CU`)
    if bkt == 32:
        if op == "lmhead":
            return GEMM_CONFIGS["ldsx_32x128_m2n8_d2_h1"]
        if op == "o":
            return GEMM_CONFIGS["reg_32x32_m2n1_wt2_h1"]
        if tp_s == "tp2" and op == "qkv":
            return GEMM_CONFIGS["reg_32x32_m2n1_wt2_wk2_h1"]
        if tp_s == "tp2" and op == "down":
            return GEMM_CONFIGS["reg_32x32_m2n1_wt2_wk3_h1"]
        return GEMM_CONFIGS["ldsx_32x64_m2n4_d2_h1"]
    if bkt == 48:
        if op == "o" or (tp_s == "tp2" and op == "qkv"):
            return GEMM_CONFIGS["reg_48x32_m3n1_wt2_h1"]
        return GEMM_CONFIGS["ldsx_48x64_m3n4_d2_h1"]
    # bkt == 64
    if op == "o" or (tp_s == "tp2" and op == "qkv"):
        return GEMM_CONFIGS["reg_64x32_m4n1_wt2_h1"]
    return GEMM_CONFIGS["ldsx_64x64_m4n4_d2_h1"]


def pick_r9700_bw_midm_swiglu(
    m: int, n: int, k: int
) -> R9700BwMidmSwiGluConfig | R9700SplitWaveGuConfig | R9700SplitWaveGuV2Config | None:
    """Select ultra-BW `grid_m == 1` `gfx1201` fused SwiGLU config (`17 <= M <= 64`)."""
    if m < 17 or m > 64 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    tag = _op_tag(n, k)
    if tag is None or tag[1] != "gu":
        return None
    if envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU_V2:
        from .int4_r9700_splitwave_gu_v2_flydsl import pick_r9700_splitwave_gu_v2

        sw2_cfg = pick_r9700_splitwave_gu_v2(m, n, k)
        if sw2_cfg is not None:
            return sw2_cfg
    if envs.VLLM_ROCM_GLIMMER_R9700_SPLITWAVE_GU:
        from .int4_r9700_splitwave_gu_flydsl import pick_r9700_splitwave_gu

        sw_cfg = pick_r9700_splitwave_gu(m, n, k)
        if sw_cfg is not None:
            return sw_cfg
    tp_s, op = tag
    bkt = _m_bucket(m)
    spec = _parse_spec()
    for key in (
        f"{tp_s}_{op}:{m}",
        f"{n}x{k}:{m}",
        f"{op}:{m}",
        f"swiglu:{m}",
        f"{tp_s}_{op}:m{bkt}",
        f"{op}:m{bkt}",
        f"swiglu:m{bkt}",
        f"{tp_s}_{op}",
        f"{n}x{k}",
        op,
        "swiglu",
    ):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = SWIGLU_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC swiglu: {name!r}"
                )
            return cfg

    if bkt == 32:
        return SWIGLU_CONFIGS["ldsx_sw_32x64_m2n4_h1"]
    if bkt == 48:
        return SWIGLU_CONFIGS["ldsx_sw_48x64_m3n4_h1"]
    return SWIGLU_CONFIGS["ldsx_sw_64x64_m4n4_h1"]


def pick_r9700_bw_midm_w4a16_swiglu(
    m: int, n: int, k: int
) -> R9700BwMidmW4A16SwiGluConfig | None:
    """Select the gfx1201 W4A16 draft gate/up tile for 17 to 64 rows."""
    if m < 17 or m > 64 or n % 64 != 0 or k % GROUP != 0:
        return None
    tag = _op_tag(n, k)
    if tag is None or tag[1] != "gu":
        return None
    tp_s, _ = tag
    bkt = _m_bucket(m)
    spec = _parse_spec()
    for key in (
        f"{tp_s}_draft_gu:{m}",
        f"draft_gu:{m}",
        f"{tp_s}_draft_gu:m{bkt}",
        f"draft_gu:m{bkt}",
        f"{tp_s}_draft_gu",
        "draft_gu",
    ):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = W4A16_SWIGLU_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    "Unknown VLLM_ROCM_GLIMMER_R9700_BW_MIDM_V1_SPEC "
                        f"draft_gu: {name!r}"
                )
            return cfg

    if bkt == 32:
        return W4A16_SWIGLU_CONFIGS["w4a16_reg_sw_32x64_m2n4_h1"]
    if bkt == 48:
        return W4A16_SWIGLU_CONFIGS["w4a16_reg_sw_48x64_m3n4_h1"]
    return W4A16_SWIGLU_CONFIGS["w4a16_reg_sw_64x64_m4n4_h1"]


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def r9700_bw_midm_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: R9700BwMidmGemmConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Execute ultra-BW `grid_m == 1` `gfx1201` W4A8 linear GEMM (`17 <= M <= 64`)."""
    (m, k), n = qx.shape, ws.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    cfg = config or pick_r9700_bw_midm_w4a8(m, n, k)
    if cfg is None:
        raise ValueError(f"No R9700 BW mid-M W4A8 config for ({m}, {n}, {k})")
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (n + cfg.bn - 1) // cfg.bn
    grid_total = grid_m * grid_n

    logger.info_once("Glimmer R9700 BW mid-M v1 (%s) is active.", cfg.family)

    if cfg.family == "ldsx":
        launch, _ = _get_ldsx_gemm_launcher(
            k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    elif cfg.family == "reg":
        launch, _ = _get_reg_gemm_launcher(
            k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    else:
        raise ValueError(f"Unknown R9700BwMidmGemmConfig family: {cfg.family!r}")

    ckey = ("r97bw_gemm", qx.device, k, cfg, _strip_barrier, _mutant)
    _run_compiled(
        ckey,
        launch,
        (
            qx.contiguous().reshape(-1).view(torch.int32),
            xs.contiguous().reshape(-1),
            sx.contiguous().reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1),
            off.reshape(-1),
            y.reshape(-1).view(torch.int32),
        ),
        (int(m), int(n), int(grid_m), int(grid_total), _stream(qx)),
    )
    return y


def r9700_bw_midm_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: (
        R9700BwMidmSwiGluConfig
        | R9700SplitWaveGuConfig
        | R9700SplitWaveGuV2Config
        | None
    ) = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of ultra-BW `grid_m == 1` fused SwiGLU -> `(h_out, tile_peaks)`."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config or pick_r9700_bw_midm_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(f"No R9700 BW mid-M SwiGLU config for ({m}, {n}, {k})")
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    grid_total = grid_m * grid_n

    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    tile_peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, tile_peaks

    logger.info_once("Glimmer R9700 BW mid-M v1 (%s) is active.", cfg.family)

    if cfg.family == "ldsx_sw":
        launch, _ = _get_ldsx_swiglu_launcher(
            k, cfg, single_round, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    elif cfg.family == "reg_sw":
        launch, _ = _get_reg_swiglu_launcher(
            k, cfg, single_round, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    elif cfg.family == "swg":
        from .int4_r9700_splitwave_gu_flydsl import get_splitwave_gu_launcher

        launch, _ = get_splitwave_gu_launcher(
            k, cfg, single_round, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    elif cfg.family in ("swg2", "pwg2"):
        from .int4_r9700_splitwave_gu_v2_flydsl import get_splitwave_gu_v2_launcher

        launch, _ = get_splitwave_gu_v2_launcher(
            k, cfg, single_round, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    else:
        raise ValueError(f"Unknown R9700BwMidmSwiGluConfig family: {cfg.family!r}")

    ckey = ("r97bw_sw", qx.device, k, cfg, single_round, _strip_barrier, _mutant)
    _run_compiled(
        ckey,
        launch,
        (
            qx.contiguous().reshape(-1).view(torch.int32),
            xs.contiguous().reshape(-1),
            sx.contiguous().reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1),
            off.reshape(-1),
            h_out.reshape(-1).view(torch.int32),
            tile_peaks.reshape(-1),
        ),
        (int(m), int(n), int(grid_m), int(grid_n), int(grid_total), _stream(qx)),
    )
    return h_out, tile_peaks


def r9700_bw_midm_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    peak_gather=None,
    config: (
        R9700BwMidmSwiGluConfig
        | R9700SplitWaveGuConfig
        | R9700SplitWaveGuV2Config
        | None
    ) = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full fused W4A8 `gate+up` + BF16 SwiGLU + exact TP1/TP2 INT8 quant."""
    from . import int4_rdna4

    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = r9700_bw_midm_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    if parallel:
        if (
            peak_gather is None
            and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR
            and m <= 128
        ):
            from .rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_reduce_peak_quant,
            )

            fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
            if fused_res is not None:
                return fused_res
        local_peaks = int4_rdna4.reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"R9700 BW mid-M TP2 SwiGLU requires global peaks {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return int4_rdna4.peak_act_quant(h_out, global_peaks)
    return int4_rdna4.peak_act_quant(h_out, tile_peaks)


def warm_up_r9700_bw_midm_w4a8(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile every reachable `gfx1201` BW mid-M W4A8 kernel (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    seen: set[R9700BwMidmGemmConfig] = set()
    for m in range(17, 65):
        cfg = pick_r9700_bw_midm_w4a8(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        r9700_bw_midm_w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_r9700_bw_midm_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_rounds: tuple[bool, ...] = (False, True),
) -> None:
    """Precompile every reachable `gfx1201` BW mid-M SwiGLU kernel (`0` late JIT)."""
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    seen: set[R9700BwMidmSwiGluConfig] = set()
    for m in range(17, 65):
        cfg = pick_r9700_bw_midm_swiglu(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        for sr in single_rounds:
            h_out, tile_peaks = r9700_bw_midm_swiglu_peaks(
                qx, xs, sx, qw, ws, off, single_round=sr, config=cfg
            )
            int4_rdna4.peak_act_quant(h_out, tile_peaks)
            if parallel:
                int4_rdna4.reduce_row_peaks(tile_peaks)
                dummy_global = torch.zeros((m, 2), dtype=torch.float32, device=device)
                int4_rdna4.peak_act_quant(h_out, dummy_global)


def r9700_bw_midm_w4a16_swiglu(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: R9700BwMidmW4A16SwiGluConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str = "",
) -> torch.Tensor:
    """Execute ultra-BW `grid_m == 1` `gfx1201` W4A16 fused `draft_gu` (`17 <= M <=
    64`).
    """
    (m, k), n = x.shape, ws.shape[0]
    half_n = n // 2
    out = x.new_empty((m, half_n), dtype=torch.bfloat16)
    if m == 0:
        return out
    cfg = config or pick_r9700_bw_midm_w4a16_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(f"No R9700 BW mid-M W4A16 SwiGLU config for ({m}, {n}, {k})")
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    grid_total = grid_m * grid_n

    logger.info_once("Glimmer R9700 BW mid-M W4A16 SwiGLU (%s) is active.", cfg.family)

    if cfg.family == "w4a16_reg_sw":
        launch, _ = _get_w4a16_reg_swiglu_launcher(
            k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    elif cfg.family == "w4a16_ldsx_sw":
        launch, _ = _get_w4a16_ldsx_swiglu_launcher(
            k, cfg, _strip_barrier=_strip_barrier, _mutant=_mutant
        )
    else:
        raise ValueError(f"Unknown R9700BwMidmW4A16SwiGluConfig family: {cfg.family!r}")

    ckey = ("r97bw_w4a16_sw", x.device, k, cfg, _strip_barrier, _mutant)
    _run_compiled(
        ckey,
        launch,
        (
            x.contiguous().reshape(-1).view(torch.int32),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1),
            off.reshape(-1),
            out.reshape(-1).view(torch.int32),
        ),
        (int(m), int(n), int(grid_m), int(grid_total), _stream(x)),
    )
    return out


def warm_up_r9700_bw_midm_w4a16_swiglu(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile every reachable `gfx1201` BW mid-M W4A16 `draft_gu` (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    seen: set[R9700BwMidmW4A16SwiGluConfig] = set()
    for m in range(17, 65):
        cfg = pick_r9700_bw_midm_w4a16_swiglu(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        r9700_bw_midm_w4a16_swiglu(x, qw, ws, off, config=cfg)
