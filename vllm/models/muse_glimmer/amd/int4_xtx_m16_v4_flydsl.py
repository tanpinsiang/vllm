# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-BW Pure Native FlyDSL M<=16 W4A8 Kernels for 96-CU `gfx1100` (RX 7900 XTX).

Targets `1x XTX (TP1)` and `2x XTX (TP2)` `1 <= M <= 16` decode/tree-verify
projections (`O`, `QKVG`, fused `gate_up + SwiGLU + peaks`, and optional `down`)
using our exact `int4_rdna3.pack()` layout with ZERO weight repacking, ZERO HIP
C++, ZERO Triton, ZERO inline asm, ZERO `s_buffer_load_b256`, ZERO register
spills, `<= 96` VGPRs (`16 waves/SIMD` full Wave32 occupancy), and `diff_bytes == 0`
exact FP32/BF16 parity vs the shipped `rc1-train6` incumbents (`int4_xtx_v2_flydsl`
and `int4_gfx11_v3_flydsl`).

Implements TWO genuinely distinct structural FlyDSL architectures per op:

1. **`O` (`6656x4096` TP1, `6656x2048` TP2) & `QKVG` (`8704x6656` TP1,
   `4352x6656` TP2) & `down` (`6656x19968` TP1, `6656x9984` TP2):**
   - **Design 1A (`o_burst`):** Proven `20b0b0e85f` straight-line 4 KB/wave
     paired-group burst (`sp4_bn32_exact_h2`: `-0.851 ms/round` on TP1 `O`,
     extended to zero-loop 1-burst TP2 `O` `K=2048` for both `BN=32` and `BN=16`).
   - **Design 1B (`roll_reg`):** Zero-inner-barrier continuous `2 KB` or `4 KB`
     rolling weight-FIFO ring (`w_voff = half * 512 + sub * 16`, exact `1.0x`
     DRAM weight reads, ZERO cold GDDR6 drains, ZERO `has_g1` loop branches,
     ZERO duplicate odd-tail reads on `K=6656` `G=26`), solving every flaw that
     caused `20b0b0e85f` to regress on `QKVG`.
   - **Design 2 (`ldsx_roll`):** Cooperative double-buffered XOR-swizzled
     `qx`-LDS (`8-16 KiB` LDS, cutting redundant `qx` VMEM requests `2x-8x` so
     VMEM queues stay dedicated to streaming weights) + continuous `2 KB / 4 KB`
     rolling weight ring + exact `seg_parts=4` (`split in {1, 2}`) with uniform
     barrier cadence (`0` deadlocks on unequal `14 vs 12` `G=26` splits).

2. **Fused `gate_up + SwiGLU + peaks` (`39936x6656` TP1, `19968x6656` TP2):**
   - **Design 1 (`split_gu_ldsx`):** Split-wave Gate/Up (`waves_n` Gate waves +
     `waves_n` Up waves per WG, non-persistent `624`/`312` WGs -> ZERO 37.5%
     persistent-grid CU tail!), cutting VGPRs from incumbent `143` (`10 w/SIMD`)
     down to `<= 96` (`16 w/SIMD`), pure single-matrix contiguous weight streams
     per wave, cooperative double-buffered `8 KiB` XOR-swizzled `qx`-LDS (`1-2`
     `qx` `b128` loads/thread), continuous `2 KB / 4 KB` rolling weight ring,
     and single-pass union-LDS SwiGLU + row-peak epilogue (`2` epilogue barriers).
   - **Design 2 (`split_gu_reg`):** **ZERO-inner-barrier** split-wave Gate/Up
     (only `2` barriers in the entire kernel vs `28` in `v3_npanel_swiglu`!),
     non-persistent `624`/`312` WGs, L0/L1-resident register-direct `qx` (`106 KB`
     total activation footprint), continuous `2 KB / 4 KB` rolling weight ring,
     `<= 96` VGPRs (`16 w/SIMD`), and identical union-LDS SwiGLU epilogue.

Default-OFF switch: `VLLM_ROCM_GLIMMER_XTX_M16_V4=0`, with per-op selector
`VLLM_ROCM_GLIMMER_XTX_M16_V4_SPEC` (e.g. `o=o_burst_sp4_bn32_h2,qkvg=roll4k_sp4_bn32_h0,gu=gu_ldsx_bn32_r2_h2`).
"""

from __future__ import annotations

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
    _min,
    _raw,
    _share,
    _stream,
    _ty,
    _uniform,
    _vec,
)

_PERMLANE_LO = 0x76543210
_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

# Target full 16 waves/SIMD on gfx1100 Wave32 (<= 96 VGPRs, 0/0 spills).
_COMPILE_HINTS = {"waves_per_eu": 16}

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
# Pure Native FlyDSL Primitives (0 inline asm, 0 s_buffer_load_b256)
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


def _permlanex16_i32(val):
    """Exchange 32-bit value between lane l and lane (l ^ 16)."""
    return fx.rocdl.permlanex16(
        _ty("i32"),
        val,
        val,
        _raw(fx.Int32(_PERMLANE_LO)),
        _raw(fx.Int32(_PERMLANE_HI)),
        True,
        False,
    )


def _wmma_iu8_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 `iu8` WMMA (16x16x16): unsigned A=W cols, signed B=X rows."""
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _unpack_2words(w0, w1):
    """Two packed u4 words -> `v4i32` of 16 u8 codes (K ascending)."""
    mask = fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> 4) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> 4) & mask), _raw(fx.Int32(3)))
    return out


def _zeros_v8_i32():
    """Runtime-opaque zero `<8 x i32>` accumulator for `v_wmma_i32_16x16x16_iu8`.

    Workaround for a real upstream ROCm/LLVM 24 AMDGPU `gfx1100` backend bug:
    passing compile-time `<8 x i32> zeroinitializer` twice inside an unrolled
    K-loop can cause LLVM's `V_WMMA_I32_16X16X16_IU8_twoaddr_w32` lowering to
    drop the zero-init copy on the 2nd WMMA chain (`v_wmma v[9:16], ..., v[9:16]`
    reading clobbered `v9..v10`). Using `block_idx.x >> 30` (guaranteed 0 for
    all grids < 2^30) prevents LLVM from constant-folding `src2` into
    `zeroinitializer`, guarantees clean loop-header zeroing, AND reduces peak
    VGPRs (0 runtime overhead).
    """
    z = _uniform_i32(fx.Int32(_raw(fx.Uint32(fx.block_idx.x) >> fx.Uint32(30))))
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(8):
        vec = llvm.insertelement(vec, _raw(z), _raw(fx.Int32(i)))
    return vec


def _select_f16_from_word(word_i32, odd) -> fx.Float32:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _save_v4(rmem, slot: int, vec) -> None:
    base = slot * 4
    for j in range_constexpr(4):
        rmem[base + j] = fx.Int32(_at(vec, j))


def _load_v4(rmem, slot: int):
    base = slot * 4
    vec = llvm.mlir_undef(_vec(4, "i32"))
    for j in range_constexpr(4):
        w = fx.Int32(rmem[base + j])
        vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
    return vec


def _save_v4_list(rmem, offset: int, vecs) -> None:
    for i, vec in enumerate(vecs):
        for j in range_constexpr(4):
            rmem[offset + i * 4 + j] = fx.Int32(_at(vec, j))


def _load_v4_list(rmem, offset: int, count: int):
    vecs = []
    for i in range_constexpr(count):
        vec = llvm.mlir_undef(_vec(4, "i32"))
        for j in range_constexpr(4):
            w = fx.Int32(rmem[offset + i * 4 + j])
            vec = llvm.insertelement(vec, _raw(w), _raw(fx.Int32(j)))
        vecs.append(vec)
    return vecs


def _seg_parts_for_n(n: int) -> int:
    """Exact baseline `int4_rdna3._split(n)` FP32 reduction partition count."""
    return 1 if n > 16384 else 4


def _segment_ends(seg_parts: int, groups: int) -> tuple[int, ...]:
    """Exact group end indices matching `_share(groups, part, seg_parts)`."""
    if seg_parts <= 1:
        return (groups - 1,)
    short, extra = divmod(groups, seg_parts)
    ends, last = [], -1
    for part in range(seg_parts):
        last += short + (part < extra)
        ends.append(last)
    return tuple(ends)


def _swiglu_bf16(g_acc, u_acc, xs_v, single_round: bool):
    """Exact incumbent BF16 SwiGLU (`silu(bf16(g)) * bf16(u)` -> `bf16`)."""
    g_bf = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(g_acc) * xs_v)))
    u_bf = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(u_acc) * xs_v)))
    exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf)))
    act = g_bf / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
    h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf))
    return h_raw, _f32(h_raw)


def _run_compiled(
    key, launch, tensors, dynamic_dims, runtime_args, *, waves_per_eu: int = 16
) -> None:
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for idx in dynamic_dims:
        wrapped[idx].mark_shape_dynamic(0)
    with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
        compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled


# ---------------------------------------------------------------------------
# Configuration Dataclasses & Named Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class XtxM16V4GemmConfig:
    """Schedule for 96-CU `gfx1100` `M<=16` W4A8 (`O`, `QKVG`, `down`)."""

    family: str  # "o_burst" | "roll_reg" | "ldsx_roll"
    split: int  # 1, 2, or 4
    waves_n: int  # 1, 2, or 4 (BN = 16 * waves_n)
    ring_depth: int = 2  # 1 (2 KB rolling) or 2 (4 KB rolling); ignored by o_burst
    w_hint: int = 0  # 0 (default) or 2 (SLC streaming)

    @property
    def bn(self) -> int:
        return 16 * self.waves_n

    @property
    def waves(self) -> int:
        return self.split * self.waves_n


@dataclass(frozen=True)
class XtxM16V4SwiGluConfig:
    """Schedule for 96-CU `gfx1100` `M<=16` Split-Wave Fused `gate_up+SwiGLU`."""

    family: str  # "split_gu_ldsx" | "split_gu_reg"
    waves_n: int  # 2 (BN_OUT=32, 4w/WG) or 4 (BN_OUT=64, 8w/WG)
    ring_depth: int = 2  # 1 (2 KB rolling) or 2 (4 KB rolling)
    w_hint: int = 0  # 0 (default) or 2 (SLC streaming)

    @property
    def bn_out(self) -> int:
        return 16 * self.waves_n

    @property
    def waves(self) -> int:
        return 2 * self.waves_n


GEMM_CONFIGS: dict[str, XtxM16V4GemmConfig] = {
    # Design 1A: Proven 20b0b0e85f straight-line 4 KB burst (O TP1 K=4096 & TP2 K=2048)
    "o_burst_sp4_bn32_h2": XtxM16V4GemmConfig("o_burst", 4, 2, 2, 2),
    "o_burst_sp4_bn32_h0": XtxM16V4GemmConfig("o_burst", 4, 2, 2, 0),
    "o_burst_sp4_bn16_h2": XtxM16V4GemmConfig("o_burst", 4, 1, 2, 2),
    "o_burst_sp4_bn16_h0": XtxM16V4GemmConfig("o_burst", 4, 1, 2, 0),
    # Design 1B: Zero-inner-barrier continuous 2 KB / 4 KB rolling weight ring
    "roll4k_sp4_bn32_h0": XtxM16V4GemmConfig("roll_reg", 4, 2, 2, 0),
    "roll4k_sp4_bn32_h2": XtxM16V4GemmConfig("roll_reg", 4, 2, 2, 2),
    "roll4k_sp4_bn16_h0": XtxM16V4GemmConfig("roll_reg", 4, 1, 2, 0),
    "roll4k_sp4_bn16_h2": XtxM16V4GemmConfig("roll_reg", 4, 1, 2, 2),
    "roll2k_sp4_bn32_h0": XtxM16V4GemmConfig("roll_reg", 4, 2, 1, 0),
    "roll2k_sp4_bn32_h2": XtxM16V4GemmConfig("roll_reg", 4, 2, 1, 2),
    "roll2k_sp4_bn16_h0": XtxM16V4GemmConfig("roll_reg", 4, 1, 1, 0),
    "roll2k_sp4_bn16_h2": XtxM16V4GemmConfig("roll_reg", 4, 1, 1, 2),
    "roll4k_sp2_bn32_h0": XtxM16V4GemmConfig("roll_reg", 2, 2, 2, 0),
    "roll4k_sp2_bn16_h0": XtxM16V4GemmConfig("roll_reg", 2, 1, 2, 0),
    # Design 2: Cooperative double-buffered XOR-swizzled qx-LDS + rolling weight ring
    "ldsx_bn32_sp1_r2_h0": XtxM16V4GemmConfig("ldsx_roll", 1, 2, 2, 0),
    "ldsx_bn32_sp1_r2_h2": XtxM16V4GemmConfig("ldsx_roll", 1, 2, 2, 2),
    "ldsx_bn32_sp1_r1_h0": XtxM16V4GemmConfig("ldsx_roll", 1, 2, 1, 0),
    "ldsx_bn64_sp1_r2_h0": XtxM16V4GemmConfig("ldsx_roll", 1, 4, 2, 0),
    "ldsx_bn64_sp1_r2_h2": XtxM16V4GemmConfig("ldsx_roll", 1, 4, 2, 2),
    "ldsx_bn64_sp1_r1_h0": XtxM16V4GemmConfig("ldsx_roll", 1, 4, 1, 0),
    "ldsx_bn64_sp1_r1_h2": XtxM16V4GemmConfig("ldsx_roll", 1, 4, 1, 2),
    "ldsx_bn32_sp2_r2_h0": XtxM16V4GemmConfig("ldsx_roll", 2, 2, 2, 0),
    "ldsx_bn32_sp2_r2_h2": XtxM16V4GemmConfig("ldsx_roll", 2, 2, 2, 2),
    "ldsx_bn32_sp2_r1_h0": XtxM16V4GemmConfig("ldsx_roll", 2, 2, 1, 0),
    "ldsx_bn16_sp2_r2_h0": XtxM16V4GemmConfig("ldsx_roll", 2, 1, 2, 0),
    "ldsx_bn16_sp2_r1_h0": XtxM16V4GemmConfig("ldsx_roll", 2, 1, 1, 0),
}

SWIGLU_CONFIGS: dict[str, XtxM16V4SwiGluConfig] = {
    # Design 1: Split-wave Gate/Up + double-buffered 8 KiB qx-LDS + rolling ring
    "gu_ldsx_bn32_r2_h0": XtxM16V4SwiGluConfig("split_gu_ldsx", 2, 2, 0),
    "gu_ldsx_bn32_r2_h2": XtxM16V4SwiGluConfig("split_gu_ldsx", 2, 2, 2),
    "gu_ldsx_bn32_r1_h0": XtxM16V4SwiGluConfig("split_gu_ldsx", 2, 1, 0),
    "gu_ldsx_bn32_r1_h2": XtxM16V4SwiGluConfig("split_gu_ldsx", 2, 1, 2),
    "gu_ldsx_bn64_r2_h0": XtxM16V4SwiGluConfig("split_gu_ldsx", 4, 2, 0),
    "gu_ldsx_bn64_r2_h2": XtxM16V4SwiGluConfig("split_gu_ldsx", 4, 2, 2),
    "gu_ldsx_bn64_r1_h0": XtxM16V4SwiGluConfig("split_gu_ldsx", 4, 1, 0),
    "gu_ldsx_bn64_r1_h2": XtxM16V4SwiGluConfig("split_gu_ldsx", 4, 1, 2),
    # Design 2: ZERO-inner-barrier split-wave Gate/Up + L0/L1 qx + rolling ring
    "gu_reg_bn32_r2_h0": XtxM16V4SwiGluConfig("split_gu_reg", 2, 2, 0),
    "gu_reg_bn32_r2_h2": XtxM16V4SwiGluConfig("split_gu_reg", 2, 2, 2),
    "gu_reg_bn32_r1_h0": XtxM16V4SwiGluConfig("split_gu_reg", 2, 1, 0),
    "gu_reg_bn32_r1_h2": XtxM16V4SwiGluConfig("split_gu_reg", 2, 1, 2),
    "gu_reg_bn64_r2_h0": XtxM16V4SwiGluConfig("split_gu_reg", 4, 2, 0),
    "gu_reg_bn64_r2_h2": XtxM16V4SwiGluConfig("split_gu_reg", 4, 2, 2),
    "gu_reg_bn64_r1_h0": XtxM16V4SwiGluConfig("split_gu_reg", 4, 1, 0),
    "gu_reg_bn64_r1_h2": XtxM16V4SwiGluConfig("split_gu_reg", 4, 1, 2),
}


# ===========================================================================
# Family 1A: `o_burst` — Proven 20b0b0e85f Straight-Line 4 KB/Wave Burst (`O`)
# ===========================================================================


def _get_o_burst_launcher(
    k: int,
    split: int,
    waves_n: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """8-wave or 4-wave straight-line 4 KB/wave burst for `G % (2*split) == 0`."""
    key = ("xtx_v4_o_burst", k, split, waves_n, w_hint, _mutant)
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    groups = k // GROUP
    assert split == 4 and waves_n in (1, 2)
    assert groups % (2 * split) == 0, (
        f"o_burst requires groups ({groups}) divisible by 2*split ({2 * split})"
    )

    pairs_per_wave = groups // (2 * split)  # 2 for K=4096, 1 for K=2048
    THREADS = 32 * split * waves_n
    # Each wave_n uses `split * 1024 B`; sp==0's 1024 B slot hosts its 512 B BF16 epilogue.
    LDS_BYTES = waves_n * split * 8 * 32 * 4
    LDS_DW = LDS_BYTES // 4

    k_is_pow2 = (k & (k - 1)) == 0
    k_pow2_shift = k.bit_length() - 1

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"xtx_v4_oburst_k{k}_bn{16 * waves_n}_sp{split}_h{w_hint}{mut_tag}"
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
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        if const_expr(waves_n == 1):
            sp = wave
            wave_n = u32(0)
        else:
            sp = _uniform_u32(wave & u32(3))
            wave_n = _uniform_u32(wave >> u32(2))

        raw_tile16 = u32(fx.block_idx.x) * u32(waves_n) + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min_u32(raw_tile16, max_tiles16 - u32(1))
        strip32 = tile16 >> u32(1)
        sub16 = tile16 & u32(1)

        w_soff_base = _uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256))
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * u32(groups * 16) + sub16 * u32(8)))
        )

        act_row = _min_u32(sub, last_row)
        qx_voff = act_row * u32(k)
        half_full_voff = half * u32(4096) + sub * u32(16)

        first_g, count_g = _share(groups, sp, split)
        g_limit = _uniform_u32(first_g + count_g)
        count_pairs = _uniform_u32((count_g + u32(1)) >> u32(1))

        def fetch_qx_k16(g_u, k16_const: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(k16_const * 16))
            return _buf_load_v4(qx_rsrc, qx_voff, soff, 0)

        def wmma_half_block(w_b, ks_const: int, qx_vec, dots, is_h1: bool):
            m0 = _at(w_b, 2 * ks_const)
            m1 = _at(w_b, 2 * ks_const + 1)
            o0 = _permlanex16_i32(m0)
            o1 = _permlanex16_i32(m1)
            if const_expr(not is_h1):
                u0 = llvm.select(is_half0, m0, o0)
                u1 = llvm.select(is_half0, m1, o1)
            else:
                u0 = llvm.select(is_half0, o0, m0)
                u1 = llvm.select(is_half0, o1, m1)
            return _wmma_iu8_wx(_unpack_2words(u0, u1), qx_vec, dots)

        def run_ssa_group(
            w_vecs, g_u, qx_init, *, is_h1: bool, next_qx_g, first_group: bool, part_arr
        ):
            ws_v, of_v = _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )
            qx_cur = qx_init
            dots = _zeros_v8_i32()
            sx_i32 = None
            qx_out = qx_init
            for b in range_constexpr(8):
                qx_nxt = fetch_qx_k16(g_u, 2 * b + 1)
                if const_expr(b == 6):
                    sx_i32 = _buf_load_i32(
                        sx_rsrc, qx_voff >> u32(6), _uniform_u32(g_u * u32(4)), 0
                    )
                fx.rocdl.sched_barrier(0)
                dots = wmma_half_block(w_vecs[b], 0, qx_cur, dots, is_h1=is_h1)
                fx.rocdl.sched_barrier(0)
                if const_expr(b < 7):
                    qx_cur = fetch_qx_k16(g_u, 2 * b + 2)
                elif const_expr(next_qx_g is not None):
                    qx_out = fetch_qx_k16(next_qx_g, 0)
                fx.rocdl.sched_barrier(0)
                dots = wmma_half_block(w_vecs[b], 1, qx_nxt, dots, is_h1=is_h1)
                fx.rocdl.sched_barrier(0)
            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_i32))
            for v in range_constexpr(8):
                w_sc = _select_f16_from_word(ws_v[v], odd)
                z_of = _select_f16_from_word(of_v[v], odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                inner = _fma(z_of, sx_f, dot_f)
                if const_expr(first_group):
                    part_arr[v] = w_sc * inner
                else:
                    part_arr[v] = _fma(w_sc, inner, fx.Float32(part_arr[v]))
            return qx_out

        def run_one_pair(g0_u, *, in_loop: bool, first_group: bool, part_arr, drop_g1: bool = False):
            g1_u = _uniform_u32(g0_u + u32(1))
            has_g1 = g1_u < g_limit
            w_vecs = [None] * 8
            if const_expr(in_loop):
                soff0 = _uniform_u32(w_soff_base + g0_u * u32(4096))
                w_vecs[0] = _buf_load_v4(qw_rsrc, half_full_voff, soff0, w_hint)
                qx0 = fetch_qx_k16(g0_u, 0)
                for b in range_constexpr(1, 8):
                    soff_b = _uniform_u32(w_soff_base + g0_u * u32(4096) + u32(b * 512))
                    w_vecs[b] = _buf_load_v4(qw_rsrc, half_full_voff, soff_b, w_hint)
            else:
                soff = _uniform_u32(w_soff_base + g0_u * u32(4096))
                w_vecs[0] = _buf_load_v4(qw_rsrc, half_full_voff, soff, w_hint)
                qx0 = fetch_qx_k16(g0_u, 0)
                for b in range_constexpr(1, 8):
                    w_vecs[b] = _buf_load_v4(
                        qw_rsrc, half_full_voff + u32(b * 512), soff, w_hint
                    )
            fx.rocdl.sched_barrier(0)
            if const_expr(not in_loop):
                run_ssa_group(
                    w_vecs, g0_u, qx0, is_h1=False, next_qx_g=None, first_group=first_group, part_arr=part_arr
                )
                if const_expr(not drop_g1):
                    def _run_g1_straight():
                        qx1_s = fetch_qx_k16(g1_u, 0)
                        fx.rocdl.sched_barrier(0)
                        run_ssa_group(
                            w_vecs, g1_u, qx1_s, is_h1=True, next_qx_g=None, first_group=False, part_arr=part_arr
                        )

                    if has_g1:
                        _run_g1_straight()
            else:
                run_ssa_group(
                    w_vecs, g0_u, qx0, is_h1=False, next_qx_g=None, first_group=first_group, part_arr=part_arr
                )
                if const_expr(not drop_g1):
                    def _run_g1_guarded():
                        qx1_g = fetch_qx_k16(g1_u, 0)
                        fx.rocdl.sched_barrier(0)
                        run_ssa_group(
                            w_vecs, g1_u, qx1_g, is_h1=True, next_qx_g=None, first_group=False, part_arr=part_arr
                        )

                    # Uniform scalar `if has_g1:` cleanly separates g0/g1 live ranges
                    # -> 83 VGPRs, 0/0 spills (identical to proven 20b0b0e85f)!
                    if has_g1:
                        _run_g1_guarded()

        part = fx.make_rmem_tensor(8, fx.Float32)
        part.fill(0.0)
        # Single-loop 4 KB/wave burst (exact 20b0b0e85f pattern for TP1 O K=4096
        # & TP2 O K=2048 -> 84 VGPRs, 0/0 spills, 16 waves/SIMD)!
        for step in range(fx.Int32(_raw(count_pairs))):
            g0_u = _uniform_u32(first_g + u32(_raw(step)) * u32(2))
            run_one_pair(
                g0_u,
                in_loop=True,
                first_group=False,
                part_arr=part,
                drop_g1=drop_k_mut,
            )

        # Post-loop LDS split-K reduction (((s0 + s1) + s2) + s3) + coalesced BF16 store
        # Recompute lane/sub/half post-loop so they don't stay live across 32-64 WMMAs!
        ep_lane = tid & u32(31)
        ep_sub = ep_lane & u32(15)
        ep_half = ep_lane >> u32(4)
        stride_sp = 8 * 32 * 4  # 1024 B
        stride_wn = split * stride_sp
        wn_base = wave_n * u32(stride_wn)

        if sp != u32(0):
            my_base = wn_base + sp * u32(stride_sp) + ep_lane * u32(4)
            for v in range_constexpr(8):
                llvm.store(
                    _raw(fx.Float32(part[v])),
                    _gep(lds_ptr, my_base + u32(v * 128)),
                    alignment=4,
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if sp == u32(0):
            if const_expr(k_is_pow2):
                xs_byte_off = qx_voff >> u32(k_pow2_shift - 2)
            else:
                xs_byte_off = _min_u32(ep_sub, last_row) * u32(4)
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"), _buf_load_i32(xs_rsrc, xs_byte_off, fx.Int32(0), 0)
                )
            )
            red_lane_base = wn_base + ep_lane * u32(4)
            row_lds = wn_base + ep_sub * u32(32)
            for v in range_constexpr(8):
                val = fx.Float32(part[v])
                for p_i in range_constexpr(1, split):
                    other = fx.Float32(
                        _load(
                            _gep(lds_ptr, red_lane_base + u32(p_i * stride_sp + v * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                    val = val + other
                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val * xs_v))
                col_in_tile = u32(2 * v) + ep_half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * u32(2)), alignment=2
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if sp == u32(0):
            ep_row = ep_lane >> u32(1)
            ep_hc = ep_lane & u32(1)
            col_byte_base = (tile16 * u32(16) + ep_hc * u32(8)) * u32(2)
            v4_bf16 = _load(
                _gep(lds_ptr, wn_base + ep_row * u32(32) + ep_hc * u32(16)),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, ep_row * (n_u * u32(2)) + col_byte_base, fx.Int32(0)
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
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ===========================================================================
# Family 1B: `roll_reg` — Zero-Inner-Barrier Continuous 2 KB / 4 KB Rolling Ring
# ===========================================================================


def _get_roll_reg_launcher(
    k: int,
    split: int,
    waves_n: int,
    ring_depth: int,
    seg_parts: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-inner-barrier continuous `2 KB`/`4 KB` rolling weight ring W4A8.

    Fixes every K=6656 flaw of `20b0b0e85f`:
      - Exact `1.0x` DRAM weight reads (`w_voff = half * 512 + sub * 16`, 4x b128
        per 256-K group, ZERO duplicate reads even on odd group 7!).
      - Continuous rolling weight ring (`ring_depth=1`: 2 KB in flight, ~68 VGPRs;
        `ring_depth=2`: 4 KB in flight unrolled-by-2, ~84-94 VGPRs): ZERO cold
        GDDR6 drains between groups, ZERO `if has_g1` branches inside the loop!
      - Continuous cross-group `qx` ping-pong prefetch (ZERO cold `qx` stalls!).
      - Exact `seg_parts` FP32 accumulation order (`diff_bytes == 0`) for
        `split in (1, 2, 4)`!
    """
    key = ("xtx_v4_roll_reg", k, split, waves_n, ring_depth, seg_parts, w_hint, _mutant)
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert split in (1, 2, 4) and waves_n in (1, 2, 4)
    assert ring_depth in (1, 2)
    assert seg_parts in (1, 4)
    if split == 4:
        assert seg_parts == 4

    groups = k // GROUP
    THREADS = 32 * split * waves_n
    # For split==2 with seg_parts==4: sp=1 stores BOTH s2 and s3 (2 * 1024 B) per wave_n.
    SLOTS_PER_WN = 3 if (split == 2 and seg_parts == 4) else max(split, 1)
    LDS_BYTES = max(waves_n * SLOTS_PER_WN * 8 * 32 * 4, waves_n * 512)
    LDS_DW = LDS_BYTES // 4

    # Precompute exact segment boundaries for split==2, seg_parts==4 (`(((s0+s1)+s2)+s3)`).
    ends4 = _segment_ends(4, groups)  # (e0, e1, e2, e3)
    sp2_c0 = ends4[0] + 1
    sp2_c1 = ends4[1] - ends4[0]
    sp2_c2 = ends4[2] - ends4[1]
    sp2_c3 = ends4[3] - ends4[2]
    sp2_g0 = 0
    sp2_g2 = ends4[1] + 1
    sp2_cnt0 = sp2_c0 + sp2_c1
    sp2_cnt1 = sp2_c2 + sp2_c3

    k_is_pow2 = (k & (k - 1)) == 0
    k_pow2_shift = k.bit_length() - 1

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"xtx_v4_roll{2 * ring_depth}k_k{k}_bn{16 * waves_n}_sp{split}"
        f"_s{seg_parts}_h{w_hint}{mut_tag}"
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
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        if const_expr(split == 1):
            sp = u32(0)
            wave_n = wave
        elif const_expr(waves_n == 1):
            sp = wave
            wave_n = u32(0)
        else:
            sp = _uniform_u32(wave & u32(split - 1))
            wave_n = _uniform_u32(wave >> u32(split.bit_length() - 1))

        raw_tile16 = u32(fx.block_idx.x) * u32(waves_n) + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min_u32(raw_tile16, max_tiles16 - u32(1))
        strip32 = tile16 >> u32(1)
        sub16 = tile16 & u32(1)

        w_soff_base = _uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256))
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * u32(groups * 16) + sub16 * u32(8)))
        )

        act_row = _min_u32(sub, last_row)
        qx_voff = act_row * u32(k)
        w_voff = half * u32(512) + sub * u32(16)

        if const_expr(split == 4):
            first_g, cnt_g = _share(groups, sp, 4)
        elif const_expr(split == 2 and seg_parts == 4):
            first_g = _uniform_u32(
                (sp == u32(0)).select(u32(sp2_g0), u32(sp2_g2))
            )
            cnt_g = _uniform_u32(
                (sp == u32(0)).select(u32(sp2_cnt0), u32(sp2_cnt1))
            )
        elif const_expr(split == 2):
            first_g, cnt_g = _share(groups, sp, 2)
        else:
            first_g = u32(0)
            cnt_g = u32(groups)

        if const_expr(drop_k_mut):
            cnt_eff = _uniform_u32((cnt_g > u32(1)).select(cnt_g - u32(1), cnt_g))
        else:
            cnt_eff = cnt_g
        g_end = _uniform_u32(first_g + cnt_eff - u32(1))

        def fetch_w_p(g_u, p_const: int):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096) + u32(p_const * 1024))
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        def fetch_w_all4(g_u):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096))
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(p * 1024), soff, w_hint)
                for p in range_constexpr(4)
            ]

        def fetch_qx_k16(g_u, k16_const: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(k16_const * 16))
            return _buf_load_v4(qx_rsrc, qx_voff, soff, 0)

        part = fx.make_rmem_tensor(8, fx.Float32)
        part.fill(0.0)
        need_save = (split == 2 and seg_parts == 4) or (split == 1 and seg_parts > 1)
        saved = fx.make_rmem_tensor(8 if need_save else 1, fx.Float32)
        saved.fill(0.0)

        w_a = fx.make_rmem_tensor(16, fx.Int32)
        w_b = fx.make_rmem_tensor(16 if ring_depth == 2 else 1, fx.Int32)
        qx_q = fx.make_rmem_tensor(4, fx.Int32)

        def run_group_roll(
            w_ring, g_u, g_w_pref, g_x_pref, part_arr, saved_arr, qx_arr, *, do_w_pref: bool
        ):
            """Execute 1 full 256-K group while refilling `w_ring` continuously."""
            ws_v, of_v = _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )
            qx_cur = _load_v4(qx_arr, 0)
            dots = _zeros_v8_i32()
            sx_i32 = None

            for p in range_constexpr(4):
                wp = _load_v4(w_ring, p)
                if const_expr(do_w_pref and ring_depth == 1):
                    wn = fetch_w_p(g_w_pref, p)
                qx_k1 = fetch_qx_k16(g_u, 4 * p + 1)
                if const_expr(p == 3):
                    sx_i32 = _buf_load_i32(
                        sx_rsrc, qx_voff >> u32(6), _uniform_u32(g_u * u32(4)), 0
                    )
                fx.rocdl.sched_barrier(0)

                m0, m1 = _at(wp, 0), _at(wp, 1)
                m2, m3 = _at(wp, 2), _at(wp, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)

                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    ),
                    qx_cur,
                    dots,
                )
                qx_k2 = fetch_qx_k16(g_u, 4 * p + 2)
                fx.rocdl.sched_barrier(0)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                    ),
                    qx_k1,
                    dots,
                )
                qx_k3 = fetch_qx_k16(g_u, 4 * p + 3)
                fx.rocdl.sched_barrier(0)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    ),
                    qx_k2,
                    dots,
                )
                if const_expr(p < 3):
                    qx_cur = fetch_qx_k16(g_u, 4 * p + 4)
                else:
                    qx_nxt_g = fetch_qx_k16(g_x_pref, 0)
                fx.rocdl.sched_barrier(0)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                    ),
                    qx_k3,
                    dots,
                )
                fx.rocdl.sched_barrier(0)
                if const_expr(do_w_pref and ring_depth == 2):
                    wn = fetch_w_p(g_w_pref, p)
                if const_expr(do_w_pref):
                    _save_v4(w_ring, p, wn)
                if const_expr(p == 3):
                    _save_v4(qx_arr, 0, qx_nxt_g)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_i32))
            for v in range_constexpr(8):
                w_sc = _select_f16_from_word(ws_v[v], odd)
                z_of = _select_f16_from_word(of_v[v], odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                part_arr[v] = _fma(w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part_arr[v]))

            if const_expr(split == 2 and seg_parts == 4):
                # Save end of seg0 (for sp==0) or end of seg2 (for sp==1) and reset!
                mid_end = _uniform_u32(
                    (sp == u32(0)).select(u32(ends4[0]), u32(ends4[2]))
                )
                if g_u == mid_end:
                    for v in range_constexpr(8):
                        saved_arr[v] = fx.Float32(part_arr[v])
                        part_arr[v] = fx.Float32(0.0)
            elif const_expr(split == 1 and seg_parts > 1):
                if g_u == u32(ends4[0]):
                    for v in range_constexpr(8):
                        saved_arr[v] = fx.Float32(part_arr[v])
                        part_arr[v] = fx.Float32(0.0)
                else:
                    is_end = (g_u == u32(ends4[1])) | (g_u == u32(ends4[2])) | (
                        g_u == u32(ends4[3])
                    )
                    if is_end:
                        for v in range_constexpr(8):
                            saved_arr[v] = fx.Float32(saved_arr[v]) + fx.Float32(part_arr[v])
                            part_arr[v] = fx.Float32(0.0)

        # Prologue: fill ring immediately (`2 KB` for depth=1, `4 KB` for depth=2).
        _save_v4_list(w_a, 0, fetch_w_all4(first_g))
        _save_v4(qx_q, 0, fetch_qx_k16(first_g, 0))
        if const_expr(ring_depth == 2):
            _save_v4_list(w_b, 0, fetch_w_all4(_min_u32(first_g + u32(1), g_end)))
        fx.rocdl.sched_barrier(0)

        if const_expr(ring_depth == 1):
            for step in range(fx.Int32(_raw(cnt_eff))):
                g_u = _uniform_u32(first_g + u32(_raw(step)))
                g_nxt = _min_u32(g_u + u32(1), g_end)
                run_group_roll(w_a, g_u, g_nxt, g_nxt, part, saved, qx_q, do_w_pref=True)
        else:
            # Unrolled-by-2 continuous 4 KB rolling ring: ZERO `has_g1` branches!
            # When `groups == 2 * split` (e.g. TP2 O K=2048, sp=4 -> 2 groups/wave),
            # `w_a` and `w_b` ALREADY hold the entire slice -> zero redundant prefetch!
            need_pref = groups > 2 * split
            pairs = _uniform_u32(cnt_eff >> u32(1))
            for ps in range(fx.Int32(_raw(pairs))):
                g0_u = _uniform_u32(first_g + u32(_raw(ps)) * u32(2))
                g1_u = _uniform_u32(g0_u + u32(1))
                run_group_roll(
                    w_a,
                    g0_u,
                    _min_u32(g0_u + u32(2), g_end),
                    g1_u,
                    part,
                    saved,
                    qx_q,
                    do_w_pref=need_pref,
                )
                run_group_roll(
                    w_b,
                    g1_u,
                    _min_u32(g1_u + u32(2), g_end),
                    _min_u32(g1_u + u32(1), g_end),
                    part,
                    saved,
                    qx_q,
                    do_w_pref=need_pref,
                )
            # Odd final group (e.g. group 6 on K=6656 sp=0,1): ALREADY in `w_a`!
            if (cnt_eff & u32(1)) != u32(0):
                run_group_roll(w_a, g_end, g_end, g_end, part, saved, qx_q, do_w_pref=False)

        # Post-loop LDS split-K reduction + coalesced BF16 store
        stride_sp = 8 * 32 * 4  # 1024 B
        wn_base = wave_n * u32(SLOTS_PER_WN * stride_sp)

        if const_expr(split == 4):
            if sp != u32(0):
                my_base = wn_base + sp * u32(stride_sp) + lane * u32(4)
                for v in range_constexpr(8):
                    llvm.store(
                        _raw(fx.Float32(part[v])),
                        _gep(lds_ptr, my_base + u32(v * 128)),
                        alignment=4,
                    )
            if const_expr(not no_bar_mut):
                _lds_barrier()
        elif const_expr(split == 2 and seg_parts == 4):
            # sp=0 holds (s0 in saved, s1 in part); sp=1 stores s2 (slot 1) & s3 (slot 2)
            if sp == u32(1):
                s2_base = wn_base + u32(stride_sp) + lane * u32(4)
                s3_base = wn_base + u32(2 * stride_sp) + lane * u32(4)
                for v in range_constexpr(8):
                    llvm.store(
                        _raw(fx.Float32(saved[v])),
                        _gep(lds_ptr, s2_base + u32(v * 128)),
                        alignment=4,
                    )
                    llvm.store(
                        _raw(fx.Float32(part[v])),
                        _gep(lds_ptr, s3_base + u32(v * 128)),
                        alignment=4,
                    )
            if const_expr(not no_bar_mut):
                _lds_barrier()
        elif const_expr(split == 2):
            if sp == u32(1):
                s1_base = wn_base + u32(stride_sp) + lane * u32(4)
                for v in range_constexpr(8):
                    llvm.store(
                        _raw(fx.Float32(part[v])),
                        _gep(lds_ptr, s1_base + u32(v * 128)),
                        alignment=4,
                    )
            if const_expr(not no_bar_mut):
                _lds_barrier()

        if sp == u32(0):
            if const_expr(k_is_pow2):
                xs_byte_off = qx_voff >> u32(k_pow2_shift - 2)
            else:
                xs_byte_off = _min_u32(sub, last_row) * u32(4)
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"), _buf_load_i32(xs_rsrc, xs_byte_off, fx.Int32(0), 0)
                )
            )
            red_lane_base = wn_base + lane * u32(4)
            row_lds = wn_base + sub * u32(32)
            for v in range_constexpr(8):
                if const_expr(split == 4):
                    val = fx.Float32(part[v])
                    for p_i in range_constexpr(1, 4):
                        other = fx.Float32(
                            _load(
                                _gep(
                                    lds_ptr,
                                    red_lane_base + u32(p_i * stride_sp + v * 128),
                                ),
                                _ty("f32"),
                                4,
                            )
                        )
                        val = val + other
                elif const_expr(split == 2 and seg_parts == 4):
                    # Exact left-to-right (((s0 + s1) + s2) + s3)
                    s01 = fx.Float32(saved[v]) + fx.Float32(part[v])
                    s2 = fx.Float32(
                        _load(
                            _gep(lds_ptr, red_lane_base + u32(stride_sp + v * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                    s3 = fx.Float32(
                        _load(
                            _gep(lds_ptr, red_lane_base + u32(2 * stride_sp + v * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                    val = (s01 + s2) + s3
                elif const_expr(split == 2):
                    other = fx.Float32(
                        _load(
                            _gep(lds_ptr, red_lane_base + u32(stride_sp + v * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                    val = fx.Float32(part[v]) + other
                elif const_expr(seg_parts > 1):
                    val = fx.Float32(saved[v])
                else:
                    val = fx.Float32(part[v])

                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val * xs_v))
                col_in_tile = u32(2 * v) + half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * u32(2)), alignment=2
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if sp == u32(0):
            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            col_byte_base = (tile16 * u32(16) + ep_hc * u32(8)) * u32(2)
            v4_bf16 = _load(
                _gep(lds_ptr, wn_base + ep_row * u32(32) + ep_hc * u32(16)),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, ep_row * (n_u * u32(2)) + col_byte_base, fx.Int32(0)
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
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ===========================================================================
# Family 2: `ldsx_roll` — Cooperative Double-Buffered `qx`-LDS + Rolling Ring
# ===========================================================================


def _get_ldsx_roll_launcher(
    k: int,
    waves_n: int,
    split: int,
    ring_depth: int,
    seg_parts: int,
    w_hint: int,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Cooperative double-buffered XOR-swizzled `qx`-LDS + continuous rolling ring.

    Eliminates `2x-8x` redundant `qx` VMEM traffic (`waves_n` waves per split
    cooperatively load `16x256` `qx` ONCE into double-buffered XOR-swizzled LDS),
    freeing VMEM FIFO queues for streaming weights (`2 KB` or `4 KB` rolling ring).
    Supports `split in (1, 2)` with uniform barrier cadence and exact `seg_parts=4`
    (`diff_bytes == 0`)!
    """
    key = ("xtx_v4_ldsx_roll", k, waves_n, split, ring_depth, seg_parts, w_hint, _mutant)
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert waves_n in (1, 2, 4) and split in (1, 2)
    assert ring_depth in (1, 2)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    THREADS = 32 * waves_n * split
    THREADS_PER_SP = 32 * waves_n
    X_CHUNKS = 16 * 16  # 256 int4 chunks = 4096 B per 16x256 group
    assert X_CHUNKS % THREADS_PER_SP == 0
    X_ITERS = X_CHUNKS // THREADS_PER_SP
    X_BUF_BYTES = 4096
    # Each split owns its own 8 KiB double-buffered qx-LDS -> 8 KiB (sp=1) or 16 KiB (sp=2).
    X_LDS_TOTAL = split * 2 * X_BUF_BYTES
    SLOTS_PER_WN = 3 if (split == 2 and seg_parts == 4) else max(split, 1)
    EP_LDS_BYTES = max(waves_n * SLOTS_PER_WN * 1024, waves_n * 512)
    LDS_BYTES = max(X_LDS_TOTAL, EP_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    ends4 = _segment_ends(4, groups)
    sp2_c0 = ends4[0] + 1
    sp2_c1 = ends4[1] - ends4[0]
    sp2_c2 = ends4[2] - ends4[1]
    sp2_c3 = ends4[3] - ends4[2]
    sp2_g0 = 0
    sp2_g2 = ends4[1] + 1
    sp2_cnt0 = sp2_c0 + sp2_c1
    sp2_cnt1 = sp2_c2 + sp2_c3
    if split == 1:
        max_steps = groups
    elif seg_parts == 4:
        max_steps = max(sp2_cnt0, sp2_cnt1)
    else:
        max_steps = (groups + 1) // 2

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"xtx_v4_ldsx_r{ring_depth}_k{k}_bn{16 * waves_n}_sp{split}"
        f"_s{seg_parts}_h{w_hint}{mut_tag}"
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
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        if const_expr(split == 1):
            sp = u32(0)
            wave_n = wave
            ltid = tid
        else:
            sp = _uniform_u32(wave >> u32(waves_n.bit_length() - 1))
            wave_n = _uniform_u32(wave & u32(waves_n - 1))
            ltid = tid - sp * u32(THREADS_PER_SP)

        raw_tile16 = u32(fx.block_idx.x) * u32(waves_n) + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min_u32(raw_tile16, max_tiles16 - u32(1))
        strip32 = tile16 >> u32(1)
        sub16 = tile16 & u32(1)

        w_soff_base = _uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256))
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * u32(groups * 16) + sub16 * u32(8)))
        )

        # Cooperative XOR-swizzled qx-LDS helpers (on-the-fly addr = 0 live VGPRs!)
        sp_lds_base = sp * u32(2 * X_BUF_BYTES)
        sx_voff = _min_u32(sub, last_row) * u32(groups * 4)
        w_voff = half * u32(512) + sub * u32(16)

        if const_expr(split == 1):
            first_g = u32(0)
            cnt_g = u32(groups)
        elif const_expr(seg_parts == 4):
            first_g = _uniform_u32(
                (sp == u32(0)).select(u32(sp2_g0), u32(sp2_g2))
            )
            cnt_g = _uniform_u32(
                (sp == u32(0)).select(u32(sp2_cnt0), u32(sp2_cnt1))
            )
        else:
            first_g, cnt_g = _share(groups, sp, 2)

        g_end = _uniform_u32(first_g + cnt_g - u32(1))
        steps_eff = max_steps - 1 if (drop_k_mut and max_steps > 1) else max_steps

        def fetch_x_one(g_u, it_const: int):
            soff = _uniform_u32(g_u * u32(GROUP))
            cid = ltid + u32(it_const * THREADS_PER_SP)
            xr = cid >> u32(4)
            xc = cid & u32(15)
            voff = _min_u32(xr, last_row) * u32(k) + xc * u32(16)
            return _buf_load_v4(qx_rsrc, voff, soff, 0)

        def commit_x_one(buf_slot: int, it_const: int, vec):
            base_off = sp_lds_base + u32(buf_slot * X_BUF_BYTES)
            cid = ltid + u32(it_const * THREADS_PER_SP)
            xr = cid >> u32(4)
            xc = cid & u32(15)
            swiz_c = xc ^ xr
            lds_off = (xr * u32(16) + swiz_c) * u32(16)
            llvm.store(vec, _gep(lds_ptr, base_off + lds_off), alignment=16)

        def fetch_x(g_u):
            return [fetch_x_one(g_u, it) for it in range_constexpr(X_ITERS)]

        def commit_x(buf_slot: int, vecs):
            for it in range_constexpr(X_ITERS):
                commit_x_one(buf_slot, it, vecs[it])

        def fetch_w_p(g_u, p_const: int):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096) + u32(p_const * 1024))
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        def fetch_w_all4(g_u):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096))
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(p * 1024), soff, w_hint)
                for p in range_constexpr(4)
            ]

        part = fx.make_rmem_tensor(8, fx.Float32)
        part.fill(0.0)
        need_save = seg_parts > 1
        saved = fx.make_rmem_tensor(8 if need_save else 1, fx.Float32)
        saved.fill(0.0)

        w_a = fx.make_rmem_tensor(16, fx.Int32)
        w_b = fx.make_rmem_tensor(16 if ring_depth == 2 else 1, fx.Int32)

        def run_ldsx_group(
            w_ring,
            step_u,
            g_u,
            g_w_pref,
            g_x_nxt,
            lds_slot: int,
            part_arr,
            saved_arr,
            *,
            do_w_pref: bool,
        ):
            ws_v, of_v = _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )
            sx_i32 = _buf_load_i32(sx_rsrc, sx_voff, _uniform_u32(g_u * u32(4)), 0)
            row_lds_base = sp_lds_base + u32(lds_slot * X_BUF_BYTES) + sub * u32(256)
            dots = _zeros_v8_i32()
            x_pend = None

            for p in range_constexpr(4):
                wp = _load_v4(w_ring, p)
                if const_expr(do_w_pref and ring_depth == 1):
                    wn = fetch_w_p(g_w_pref, p)
                fx.rocdl.sched_barrier(0)

                # Exact int32 order (0, 2) then (1, 3): cuts unpack & x-load VGPRs in half!
                m0, m1 = _at(wp, 0), _at(wp, 1)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                x0 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 0) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    ),
                    x0,
                    dots,
                )
                x2 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 2) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    ),
                    x2,
                    dots,
                )

                m2, m3 = _at(wp, 2), _at(wp, 3)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)
                x1 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 1) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                    ),
                    x1,
                    dots,
                )
                x3 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 3) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                    ),
                    x3,
                    dots,
                )
                fx.rocdl.sched_barrier(0)
                if const_expr(do_w_pref and ring_depth == 2):
                    # wp is dead now: refilling after p's 4 WMMAs still keeps 7 b128s
                    # (3.5 KB!) in flight while saving 4 peak VGPRs!
                    wn = fetch_w_p(g_w_pref, p)
                if const_expr(do_w_pref):
                    _save_v4(w_ring, p, wn)

            # Issue only the first chunk of next group's qx before fold_group (4 VGPRs
            # instead of 4*X_ITERS!), then fetch+commit remaining chunks AFTER `dots` dies!
            x_pend0 = fetch_x_one(g_x_nxt, 0)
            fx.rocdl.sched_barrier(0)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_i32))
            if const_expr(split == 1):
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_v[v], odd)
                    z_of = _select_f16_from_word(of_v[v], odd)
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                    part_arr[v] = _fma(
                        w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part_arr[v])
                    )
                if const_expr(seg_parts > 1):
                    if g_u == u32(ends4[0]):
                        for v in range_constexpr(8):
                            saved_arr[v] = fx.Float32(part_arr[v])
                            part_arr[v] = fx.Float32(0.0)
                    else:
                        is_end = (g_u == u32(ends4[1])) | (g_u == u32(ends4[2])) | (
                            g_u == u32(ends4[3])
                        )
                        if is_end:
                            for v in range_constexpr(8):
                                saved_arr[v] = fx.Float32(saved_arr[v]) + fx.Float32(
                                    part_arr[v]
                                )
                                part_arr[v] = fx.Float32(0.0)
            else:
                if step_u < cnt_g:
                    for v in range_constexpr(8):
                        w_sc = _select_f16_from_word(ws_v[v], odd)
                        z_of = _select_f16_from_word(of_v[v], odd)
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                        part_arr[v] = _fma(
                            w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part_arr[v])
                        )
                    if const_expr(seg_parts == 4):
                        mid_end = _uniform_u32(
                            (sp == u32(0)).select(u32(ends4[0]), u32(ends4[2]))
                        )
                        if g_u == mid_end:
                            for v in range_constexpr(8):
                                saved_arr[v] = fx.Float32(part_arr[v])
                                part_arr[v] = fx.Float32(0.0)

            fx.rocdl.sched_barrier(0)
            if const_expr(X_ITERS > 1):
                x_rest = [fetch_x_one(g_x_nxt, it) for it in range_constexpr(1, X_ITERS)]
                fx.rocdl.sched_barrier(0)
                commit_x_one(lds_slot ^ 1, 0, x_pend0)
                for idx in range_constexpr(X_ITERS - 1):
                    commit_x_one(lds_slot ^ 1, idx + 1, x_rest[idx])
            else:
                commit_x_one(lds_slot ^ 1, 0, x_pend0)
            if const_expr(not no_bar_mut):
                _lds_barrier()

        # Prologue: load x0, w0 (and w1 if depth=2) -> commit x0 -> barrier!
        x0 = fetch_x(first_g)
        _save_v4_list(w_a, 0, fetch_w_all4(first_g))
        g_next1 = _min_u32(first_g + u32(1), g_end)
        if const_expr(ring_depth == 2):
            _save_v4_list(w_b, 0, fetch_w_all4(g_next1))
        fx.rocdl.sched_barrier(0)
        commit_x(0, x0)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        # Unrolled-by-2 K-loop so `lds_slot` (0/1) AND `w_a`/`w_b` ping-pong statically!
        pairs = steps_eff // 2
        for ps in range(pairs):
            s0 = u32(_raw(ps)) * u32(2)
            s1 = s0 + u32(1)
            g0 = _min_u32(first_g + s0, g_end)
            g1 = _min_u32(first_g + s1, g_end)
            g2 = _min_u32(first_g + s0 + u32(2), g_end)
            g3 = _min_u32(first_g + s0 + u32(3), g_end)
            run_ldsx_group(
                w_a,
                s0,
                g0,
                g2 if ring_depth == 2 else g1,
                g1,
                0,
                part,
                saved,
                do_w_pref=True,
            )
            run_ldsx_group(
                w_b if ring_depth == 2 else w_a,
                s1,
                g1,
                g3 if ring_depth == 2 else g2,
                g2,
                1,
                part,
                saved,
                do_w_pref=True,
            )
        if const_expr((steps_eff & 1) != 0):
            s_last = u32(steps_eff - 1)
            g_last = _min_u32(first_g + s_last, g_end)
            run_ldsx_group(
                w_a, s_last, g_last, g_end, g_end, 0, part, saved, do_w_pref=False
            )

        # Post-loop LDS split-K reduction + coalesced BF16 store (reusing qx-LDS!)
        stride_sp = 8 * 32 * 4  # 1024 B
        wn_base = wave_n * u32(SLOTS_PER_WN * stride_sp)

        if const_expr(split == 2 and seg_parts == 4):
            if sp == u32(1):
                s2_base = wn_base + u32(stride_sp) + lane * u32(4)
                s3_base = wn_base + u32(2 * stride_sp) + lane * u32(4)
                for v in range_constexpr(8):
                    llvm.store(
                        _raw(fx.Float32(saved[v])),
                        _gep(lds_ptr, s2_base + u32(v * 128)),
                        alignment=4,
                    )
                    llvm.store(
                        _raw(fx.Float32(part[v])),
                        _gep(lds_ptr, s3_base + u32(v * 128)),
                        alignment=4,
                    )
            if const_expr(not no_bar_mut):
                _lds_barrier()
        elif const_expr(split == 2):
            if sp == u32(1):
                s1_base = wn_base + u32(stride_sp) + lane * u32(4)
                for v in range_constexpr(8):
                    llvm.store(
                        _raw(fx.Float32(part[v])),
                        _gep(lds_ptr, s1_base + u32(v * 128)),
                        alignment=4,
                    )
            if const_expr(not no_bar_mut):
                _lds_barrier()

        if sp == u32(0):
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(xs_rsrc, _min_u32(sub, last_row) * u32(4), fx.Int32(0), 0),
                )
            )
            red_lane_base = wn_base + lane * u32(4)
            row_lds = wn_base + sub * u32(32)
            for v in range_constexpr(8):
                if const_expr(split == 2 and seg_parts == 4):
                    s01 = fx.Float32(saved[v]) + fx.Float32(part[v])
                    s2 = fx.Float32(
                        _load(
                            _gep(lds_ptr, red_lane_base + u32(stride_sp + v * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                    s3 = fx.Float32(
                        _load(
                            _gep(lds_ptr, red_lane_base + u32(2 * stride_sp + v * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                    val = (s01 + s2) + s3
                elif const_expr(split == 2):
                    other = fx.Float32(
                        _load(
                            _gep(lds_ptr, red_lane_base + u32(stride_sp + v * 128)),
                            _ty("f32"),
                            4,
                        )
                    )
                    val = fx.Float32(part[v]) + other
                elif const_expr(seg_parts > 1):
                    val = fx.Float32(saved[v])
                else:
                    val = fx.Float32(part[v])

                bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val * xs_v))
                col_in_tile = u32(2 * v) + half
                llvm.store(
                    bf16_v, _gep(lds_ptr, row_lds + col_in_tile * u32(2)), alignment=2
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if sp == u32(0):
            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            col_byte_base = (tile16 * u32(16) + ep_hc * u32(8)) * u32(2)
            v4_bf16 = _load(
                _gep(lds_ptr, wn_base + ep_row * u32(32) + ep_hc * u32(16)),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, y_rsrc, ep_row * (n_u * u32(2)) + col_byte_base, fx.Int32(0)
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
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ===========================================================================
# Family 3A: `split_gu_ldsx` — Split-Wave Gate/Up + `qx`-LDS + Rolling Ring
# ===========================================================================


def _get_split_gu_ldsx_launcher(
    k: int,
    waves_n: int,
    ring_depth: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Split-wave Gate/Up + double-buffered `8 KiB` `qx`-LDS + rolling weight ring.

    Non-persistent `half_n / (16 * waves_n)` grid (`624`/`312` WGs -> ZERO
    37.5% persistent-grid CU tail!), `2 * waves_n` waves/WG (`waves_n` Gate +
    `waves_n` Up waves), `<= 96` VGPRs (`16 w/SIMD` vs incumbent `143` VGPRs /
    `10 w/SIMD`), pure single-matrix weight streams per wave, continuous
    `2 KB` or `4 KB` rolling weight ring, and union-LDS SwiGLU+peaks epilogue
    (`diff_bytes == 0` vs incumbent `gfx11_v3_npanel_swiglu`).
    """
    key = (
        "xtx_v4_split_gu_ldsx",
        k,
        waves_n,
        ring_depth,
        seg_parts,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert waves_n in (2, 4) and ring_depth in (1, 2)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    THREADS = 32 * 2 * waves_n  # 128 (BN_OUT=32) or 256 (BN_OUT=64)
    X_CHUNKS = 16 * 16  # 256 int4 chunks = 4096 B
    assert X_CHUNKS % THREADS == 0
    X_ITERS = X_CHUNKS // THREADS  # 2 (BN_OUT=32) or 1 (BN_OUT=64)!
    X_BUF_BYTES = 4096
    # Union-LDS epilogue fits inside the exact same 8 KiB qx-LDS buffer!
    # [0 .. waves_n*1024): Up wave FP32 outputs (2048 B or 4096 B)
    # [4096 .. 4096 + waves_n*512): Gate wave BF16 h_out staging (1024 B or 2048 B)
    # [6144 .. 6144 + waves_n*64): Gate wave row peaks (128 B or 256 B)
    EP_H_OFF = 4096
    EP_PK_OFF = 6144
    LDS_BYTES = 2 * X_BUF_BYTES  # 8192 B total!
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"xtx_v4_gu_ldsx_r{ring_depth}_k{k}_bn{16 * waves_n}"
        f"_s{seg_parts}_h{w_hint}_sr{int(single_round)}{mut_tag}"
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
        num_wgs: fx.Int32,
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
        nw_u = u32(_raw(num_wgs))
        last_row = m_u - u32(1)
        max_out_t16 = half_n >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        is_up = _uniform_u32(wave >> u32(waves_n.bit_length() - 1))
        wave_n = _uniform_u32(wave & u32(waves_n - 1))

        wg_id = u32(fx.block_idx.x)
        raw_gt16 = wg_id * u32(waves_n) + wave_n
        tile_ok = raw_gt16 < max_out_t16
        g_t16 = _min_u32(raw_gt16, max_out_t16 - u32(1))
        my_t16 = g_t16 + is_up * max_out_t16
        strip32 = my_t16 >> u32(1)
        sub16 = my_t16 & u32(1)

        w_soff_base = _uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256))
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * u32(groups * 16) + sub16 * u32(8)))
        )

        # Cooperative XOR-swizzled qx-LDS helpers (on-the-fly addr = 0 live VGPRs!)
        sx_voff = _min_u32(sub, last_row) * u32(groups * 4)
        w_voff = half * u32(512) + sub * u32(16)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        def fetch_x_one(g_u, it_const: int):
            soff = _uniform_u32(g_u * u32(GROUP))
            cid = tid + u32(it_const * THREADS)
            xr = cid >> u32(4)
            xc = cid & u32(15)
            voff = _min_u32(xr, last_row) * u32(k) + xc * u32(16)
            return _buf_load_v4(qx_rsrc, voff, soff, 0)

        def commit_x_one(buf_slot: int, it_const: int, vec):
            base_off = u32(buf_slot * X_BUF_BYTES)
            cid = tid + u32(it_const * THREADS)
            xr = cid >> u32(4)
            xc = cid & u32(15)
            swiz_c = xc ^ xr
            lds_off = (xr * u32(16) + swiz_c) * u32(16)
            llvm.store(vec, _gep(lds_ptr, base_off + lds_off), alignment=16)

        def fetch_x(g_u):
            return [fetch_x_one(g_u, it) for it in range_constexpr(X_ITERS)]

        def commit_x(buf_slot: int, vecs):
            for it in range_constexpr(X_ITERS):
                commit_x_one(buf_slot, it, vecs[it])

        def fetch_w_p(g_u, p_const: int):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096) + u32(p_const * 1024))
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        def fetch_w_all4(g_u):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096))
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(p * 1024), soff, w_hint)
                for p in range_constexpr(4)
            ]

        part = fx.make_rmem_tensor(8, fx.Float32)
        part.fill(0.0)
        total = fx.make_rmem_tensor(8 if len(ends) > 1 else 1, fx.Float32)
        total.fill(0.0)
        w_a = fx.make_rmem_tensor(16, fx.Int32)
        w_b = fx.make_rmem_tensor(16 if ring_depth == 2 else 1, fx.Int32)

        def run_gu_group(
            w_ring,
            g_u,
            g_w_pref,
            g_x_nxt,
            lds_slot: int,
            part_arr,
            tot_arr,
            *,
            do_w_pref: bool,
        ):
            ws_v, of_v = _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )
            sx_i32 = _buf_load_i32(sx_rsrc, sx_voff, _uniform_u32(g_u * u32(4)), 0)
            row_lds_base = u32(lds_slot * X_BUF_BYTES) + sub * u32(256)
            dots = _zeros_v8_i32()
            x_pend = None

            for p in range_constexpr(4):
                wp = _load_v4(w_ring, p)
                if const_expr(do_w_pref and ring_depth == 1):
                    wn = fetch_w_p(g_w_pref, p)
                fx.rocdl.sched_barrier(0)

                # Exact int32 order (0, 2) then (1, 3): cuts unpack & x-load VGPRs in half!
                m0, m1 = _at(wp, 0), _at(wp, 1)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                x0 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 0) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    ),
                    x0,
                    dots,
                )
                x2 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 2) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    ),
                    x2,
                    dots,
                )

                m2, m3 = _at(wp, 2), _at(wp, 3)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)
                x1 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 1) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                    ),
                    x1,
                    dots,
                )
                x3 = _load(
                    _gep(lds_ptr, row_lds_base + (u32(4 * p + 3) ^ sub) * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                    ),
                    x3,
                    dots,
                )
                fx.rocdl.sched_barrier(0)
                if const_expr(do_w_pref and ring_depth == 2):
                    # wp is dead now: refilling after p's 4 WMMAs still keeps 7 b128s
                    # (3.5 KB!) in flight while saving 4 peak VGPRs!
                    wn = fetch_w_p(g_w_pref, p)
                if const_expr(do_w_pref):
                    _save_v4(w_ring, p, wn)

            # Issue chunk 0 before fold_group (only 4 VGPRs live with `dots`!), then
            # fetch+commit remaining chunks after `dots` dies -> 0 spills on BN_OUT=32 r2!
            x_pend0 = fetch_x_one(g_x_nxt, 0)
            fx.rocdl.sched_barrier(0)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_i32))
            for v in range_constexpr(8):
                w_sc = _select_f16_from_word(ws_v[v], odd)
                z_of = _select_f16_from_word(of_v[v], odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                part_arr[v] = _fma(w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part_arr[v]))

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for v in range_constexpr(8):
                        tot_arr[v] = fx.Float32(part_arr[v])
                        part_arr[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for v in range_constexpr(8):
                            tot_arr[v] = fx.Float32(tot_arr[v]) + fx.Float32(part_arr[v])
                            part_arr[v] = fx.Float32(0.0)

            fx.rocdl.sched_barrier(0)
            if const_expr(X_ITERS > 1):
                x_rest = [fetch_x_one(g_x_nxt, it) for it in range_constexpr(1, X_ITERS)]
                fx.rocdl.sched_barrier(0)
                commit_x_one(lds_slot ^ 1, 0, x_pend0)
                for idx in range_constexpr(X_ITERS - 1):
                    commit_x_one(lds_slot ^ 1, idx + 1, x_rest[idx])
            else:
                commit_x_one(lds_slot ^ 1, 0, x_pend0)
            if const_expr(not no_bar_mut):
                _lds_barrier()

        # Prologue
        x0 = fetch_x(u32(0))
        _save_v4_list(w_a, 0, fetch_w_all4(u32(0)))
        g1 = _min_u32(u32(1), g_last)
        if const_expr(ring_depth == 2):
            _save_v4_list(w_b, 0, fetch_w_all4(g1))
        fx.rocdl.sched_barrier(0)
        commit_x(0, x0)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        pairs = g_eff // 2
        for ps in range(pairs):
            g0 = u32(_raw(ps)) * u32(2)
            g1_u = g0 + u32(1)
            g2_u = _min_u32(g0 + u32(2), g_last)
            g3_u = _min_u32(g0 + u32(3), g_last)
            run_gu_group(
                w_a,
                g0,
                g2_u if ring_depth == 2 else g1_u,
                g1_u,
                0,
                part,
                total,
                do_w_pref=True,
            )
            run_gu_group(
                w_b if ring_depth == 2 else w_a,
                g1_u,
                g3_u if ring_depth == 2 else g2_u,
                g2_u,
                1,
                part,
                total,
                do_w_pref=True,
            )
        if const_expr((g_eff & 1) != 0):
            run_gu_group(
                w_a, g_last, g_last, g_last, 0, part, total, do_w_pref=False
            )

        # Single-pass Union-LDS SwiGLU + Row-Peak Epilogue (reuses 8 KiB qx-LDS!)
        res = total if len(ends) > 1 else part
        if is_up == u32(1):
            u_base = wave_n * u32(1024) + lane * u32(4)
            for v in range_constexpr(8):
                llvm.store(
                    _raw(fx.Float32(res[v])),
                    _gep(lds_ptr, u_base + u32(v * 128)),
                    alignment=4,
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if is_up == u32(0):
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(xs_rsrc, _min_u32(sub, last_row) * u32(4), fx.Int32(0), 0),
                )
            )
            u_base = wave_n * u32(1024) + lane * u32(4)
            row_h_lds = u32(EP_H_OFF) + wave_n * u32(512) + sub * u32(32)
            row_pk = fx.Float32(0.0)
            for v in range_constexpr(8):
                u_val = fx.Float32(
                    _load(_gep(lds_ptr, u_base + u32(v * 128)), _ty("f32"), 4)
                )
                h_raw, h_f32 = _swiglu_bf16(res[v], u_val, xs_v, single_round)
                col_t = u32(2 * v) + half
                llvm.store(
                    h_raw, _gep(lds_ptr, row_h_lds + col_t * u32(2)), alignment=2
                )
                row_pk = fx.Float32(
                    llvm.intr_maxnum(_raw(row_pk), llvm.intr_fabs(_raw(h_f32)))
                )
            peer_pk = fx.gpu.shuffle_xor(row_pk, 16, 32)
            row_pk = fx.Float32(llvm.intr_maxnum(_raw(row_pk), _raw(peer_pk)))
            row_pk = fx.Float32(
                llvm.select(_raw(tile_ok), _raw(row_pk), _raw(fx.Float32(0.0)))
            )
            if half == u32(0):
                llvm.store(
                    _raw(row_pk),
                    _gep(lds_ptr, u32(EP_PK_OFF) + (wave_n * u32(16) + sub) * u32(4)),
                    alignment=4,
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if is_up == u32(0):
            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            v4_bf = _load(
                _gep(
                    lds_ptr,
                    u32(EP_H_OFF) + wave_n * u32(512) + ep_row * u32(32) + ep_hc * u32(16),
                ),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf,
                    h_rsrc,
                    ep_row * (half_n * u32(2))
                    + (g_t16 * u32(16) + ep_hc * u32(8)) * u32(2),
                    fx.Int32(0),
                )
            if (wave_n == u32(0)) & (half == u32(0)):
                p_acc = fx.Float32(
                    _load(_gep(lds_ptr, u32(EP_PK_OFF) + sub * u32(4)), _ty("f32"), 4)
                )
                for wn_j in range_constexpr(1, waves_n):
                    p_o = fx.Float32(
                        _load(
                            _gep(
                                lds_ptr,
                                u32(EP_PK_OFF) + (u32(wn_j * 16) + sub) * u32(4),
                            ),
                            _ty("f32"),
                            4,
                        )
                    )
                    p_acc = fx.Float32(llvm.intr_maxnum(_raw(p_acc), _raw(p_o)))
                if sub < m_u:
                    llvm.store(
                        _raw(p_acc),
                        _gep(pk_base, (sub * nw_u + wg_id) * u32(4)),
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
        num_wgs: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, num_wgs).launch(
            grid=(num_wgs, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ===========================================================================
# Family 3B: `split_gu_reg` — ZERO-Inner-Barrier Split-Wave Gate/Up!
# ===========================================================================


def _get_split_gu_reg_launcher(
    k: int,
    waves_n: int,
    ring_depth: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """ZERO-inner-barrier split-wave Gate/Up + L0/L1 `qx` + rolling weight ring.

    Only 2 barriers total in the entire kernel (epilogue only!) vs 28 in
    `gfx11_v3_npanel_swiglu`: every Gate and Up wave streams its pure contiguous
    weight matrix asynchronously from GDDR6 with a continuous `2 KB` or `4 KB`
    rolling ring while reading `106 KB` `qx` straight from L0/L1/MALL!
    """
    key = (
        "xtx_v4_split_gu_reg",
        k,
        waves_n,
        ring_depth,
        seg_parts,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert waves_n in (2, 4) and ring_depth in (1, 2)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    THREADS = 32 * 2 * waves_n
    # Epilogue-only LDS:
    # [0 .. waves_n*1024): Up wave FP32
    # [waves_n*1024 .. waves_n*1536): Gate wave BF16 h_out
    # [waves_n*1536 .. waves_n*1600): Gate wave row peaks
    EP_H_OFF = waves_n * 1024
    EP_PK_OFF = EP_H_OFF + waves_n * 512
    LDS_BYTES = ((EP_PK_OFF + waves_n * 64) + 255) & ~255  # 3328 B or 6400 B
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"xtx_v4_gu_reg_r{ring_depth}_k{k}_bn{16 * waves_n}"
        f"_s{seg_parts}_h{w_hint}_sr{int(single_round)}{mut_tag}"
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
        num_wgs: fx.Int32,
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
        nw_u = u32(_raw(num_wgs))
        last_row = m_u - u32(1)
        max_out_t16 = half_n >> u32(4)

        tid = u32(fx.thread_idx.x)
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        is_half0 = _raw(half == u32(0))
        odd = _raw(half == u32(1))
        wave = _uniform_u32(tid >> u32(5))
        is_up = _uniform_u32(wave >> u32(waves_n.bit_length() - 1))
        wave_n = _uniform_u32(wave & u32(waves_n - 1))

        wg_id = u32(fx.block_idx.x)
        raw_gt16 = wg_id * u32(waves_n) + wave_n
        tile_ok = raw_gt16 < max_out_t16
        g_t16 = _min_u32(raw_gt16, max_out_t16 - u32(1))
        my_t16 = g_t16 + is_up * max_out_t16
        strip32 = my_t16 >> u32(1)
        sub16 = my_t16 & u32(1)

        w_soff_base = _uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256))
        f_dw_base = _uniform_i32(
            fx.Int32(_raw(strip32 * u32(groups * 16) + sub16 * u32(8)))
        )

        act_row = _min_u32(sub, last_row)
        qx_voff = act_row * u32(k)
        w_voff = half * u32(512) + sub * u32(16)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        def fetch_w_p(g_u, p_const: int):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096) + u32(p_const * 1024))
            return _buf_load_v4(qw_rsrc, w_voff, soff, w_hint)

        def fetch_w_all4(g_u):
            soff = _uniform_u32(w_soff_base + g_u * u32(4096))
            return [
                _buf_load_v4(qw_rsrc, w_voff + u32(p * 1024), soff, w_hint)
                for p in range_constexpr(4)
            ]

        def fetch_qx_k16(g_u, k16_const: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(k16_const * 16))
            return _buf_load_v4(qx_rsrc, qx_voff, soff, 0)

        part = fx.make_rmem_tensor(8, fx.Float32)
        part.fill(0.0)
        total = fx.make_rmem_tensor(8 if len(ends) > 1 else 1, fx.Float32)
        total.fill(0.0)
        w_a = fx.make_rmem_tensor(16, fx.Int32)
        w_b = fx.make_rmem_tensor(16 if ring_depth == 2 else 1, fx.Int32)
        qx_q = fx.make_rmem_tensor(4, fx.Int32)

        def run_gu_reg_group(
            w_ring, g_u, g_w_pref, g_x_pref, part_arr, tot_arr, qx_arr, *, do_w_pref: bool
        ):
            ws_v, of_v = _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )
            qx_cur = _load_v4(qx_arr, 0)
            dots = _zeros_v8_i32()
            sx_i32 = None

            for p in range_constexpr(4):
                wp = _load_v4(w_ring, p)
                if const_expr(do_w_pref and ring_depth == 1):
                    wn = fetch_w_p(g_w_pref, p)
                qx_k1 = fetch_qx_k16(g_u, 4 * p + 1)
                if const_expr(p == 3):
                    sx_i32 = _buf_load_i32(
                        sx_rsrc, qx_voff >> u32(6), _uniform_u32(g_u * u32(4)), 0
                    )
                fx.rocdl.sched_barrier(0)

                m0, m1 = _at(wp, 0), _at(wp, 1)
                m2, m3 = _at(wp, 2), _at(wp, 3)
                o0, o1 = _permlanex16_i32(m0), _permlanex16_i32(m1)
                o2, o3 = _permlanex16_i32(m2), _permlanex16_i32(m3)

                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    ),
                    qx_cur,
                    dots,
                )
                qx_k2 = fetch_qx_k16(g_u, 4 * p + 2)
                fx.rocdl.sched_barrier(0)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, m2, o2), llvm.select(is_half0, m3, o3)
                    ),
                    qx_k1,
                    dots,
                )
                qx_k3 = fetch_qx_k16(g_u, 4 * p + 3)
                fx.rocdl.sched_barrier(0)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    ),
                    qx_k2,
                    dots,
                )
                if const_expr(p < 3):
                    qx_cur = fetch_qx_k16(g_u, 4 * p + 4)
                else:
                    qx_nxt_g = fetch_qx_k16(g_x_pref, 0)
                fx.rocdl.sched_barrier(0)
                dots = _wmma_iu8_wx(
                    _unpack_2words(
                        llvm.select(is_half0, o2, m2), llvm.select(is_half0, o3, m3)
                    ),
                    qx_k3,
                    dots,
                )
                fx.rocdl.sched_barrier(0)
                if const_expr(do_w_pref and ring_depth == 2):
                    wn = fetch_w_p(g_w_pref, p)
                if const_expr(do_w_pref):
                    _save_v4(w_ring, p, wn)
                if const_expr(p == 3):
                    _save_v4(qx_arr, 0, qx_nxt_g)

            sx_f = fx.Float32(llvm.sitofp(_ty("f32"), sx_i32))
            for v in range_constexpr(8):
                w_sc = _select_f16_from_word(ws_v[v], odd)
                z_of = _select_f16_from_word(of_v[v], odd)
                dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots, v)))
                part_arr[v] = _fma(w_sc, _fma(z_of, sx_f, dot_f), fx.Float32(part_arr[v]))

            if const_expr(len(ends) > 1):
                if g_u == u32(ends[0]):
                    for v in range_constexpr(8):
                        tot_arr[v] = fx.Float32(part_arr[v])
                        part_arr[v] = fx.Float32(0.0)
                else:
                    is_end = g_u == u32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == u32(ends[e_i]))
                    if is_end:
                        for v in range_constexpr(8):
                            tot_arr[v] = fx.Float32(tot_arr[v]) + fx.Float32(part_arr[v])
                            part_arr[v] = fx.Float32(0.0)

        # Prologue: ZERO barriers in the entire K-loop!
        _save_v4_list(w_a, 0, fetch_w_all4(u32(0)))
        _save_v4(qx_q, 0, fetch_qx_k16(u32(0), 0))
        if const_expr(ring_depth == 2):
            _save_v4_list(w_b, 0, fetch_w_all4(_min_u32(u32(1), g_last)))
        fx.rocdl.sched_barrier(0)

        if const_expr(ring_depth == 1):
            for step in range(g_eff):
                g_u = u32(_raw(step))
                g_nxt = _min_u32(g_u + u32(1), g_last)
                run_gu_reg_group(w_a, g_u, g_nxt, g_nxt, part, total, qx_q, do_w_pref=True)
        else:
            pairs = g_eff // 2
            for ps in range(pairs):
                g0 = u32(_raw(ps)) * u32(2)
                g1_u = g0 + u32(1)
                run_gu_reg_group(
                    w_a,
                    g0,
                    _min_u32(g0 + u32(2), g_last),
                    g1_u,
                    part,
                    total,
                    qx_q,
                    do_w_pref=True,
                )
                run_gu_reg_group(
                    w_b,
                    g1_u,
                    _min_u32(g1_u + u32(2), g_last),
                    _min_u32(g1_u + u32(1), g_last),
                    part,
                    total,
                    qx_q,
                    do_w_pref=True,
                )
            if const_expr((g_eff & 1) != 0):
                run_gu_reg_group(
                    w_a, g_last, g_last, g_last, part, total, qx_q, do_w_pref=False
                )

        # Post-loop Union-LDS SwiGLU + Row-Peak Epilogue (ONLY 2 barriers in kernel!)
        res = total if len(ends) > 1 else part
        if is_up == u32(1):
            u_base = wave_n * u32(1024) + lane * u32(4)
            for v in range_constexpr(8):
                llvm.store(
                    _raw(fx.Float32(res[v])),
                    _gep(lds_ptr, u_base + u32(v * 128)),
                    alignment=4,
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if is_up == u32(0):
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(xs_rsrc, _min_u32(sub, last_row) * u32(4), fx.Int32(0), 0),
                )
            )
            u_base = wave_n * u32(1024) + lane * u32(4)
            row_h_lds = u32(EP_H_OFF) + wave_n * u32(512) + sub * u32(32)
            row_pk = fx.Float32(0.0)
            for v in range_constexpr(8):
                u_val = fx.Float32(
                    _load(_gep(lds_ptr, u_base + u32(v * 128)), _ty("f32"), 4)
                )
                h_raw, h_f32 = _swiglu_bf16(res[v], u_val, xs_v, single_round)
                col_t = u32(2 * v) + half
                llvm.store(
                    h_raw, _gep(lds_ptr, row_h_lds + col_t * u32(2)), alignment=2
                )
                row_pk = fx.Float32(
                    llvm.intr_maxnum(_raw(row_pk), llvm.intr_fabs(_raw(h_f32)))
                )
            peer_pk = fx.gpu.shuffle_xor(row_pk, 16, 32)
            row_pk = fx.Float32(llvm.intr_maxnum(_raw(row_pk), _raw(peer_pk)))
            row_pk = fx.Float32(
                llvm.select(_raw(tile_ok), _raw(row_pk), _raw(fx.Float32(0.0)))
            )
            if half == u32(0):
                llvm.store(
                    _raw(row_pk),
                    _gep(lds_ptr, u32(EP_PK_OFF) + (wave_n * u32(16) + sub) * u32(4)),
                    alignment=4,
                )
        if const_expr(not no_bar_mut):
            _lds_barrier()

        if is_up == u32(0):
            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            v4_bf = _load(
                _gep(
                    lds_ptr,
                    u32(EP_H_OFF) + wave_n * u32(512) + ep_row * u32(32) + ep_hc * u32(16),
                ),
                _vec(4, "i32"),
                16,
            )
            if (ep_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf,
                    h_rsrc,
                    ep_row * (half_n * u32(2))
                    + (g_t16 * u32(16) + ep_hc * u32(8)) * u32(2),
                    fx.Int32(0),
                )
            if (wave_n == u32(0)) & (half == u32(0)):
                p_acc = fx.Float32(
                    _load(_gep(lds_ptr, u32(EP_PK_OFF) + sub * u32(4)), _ty("f32"), 4)
                )
                for wn_j in range_constexpr(1, waves_n):
                    p_o = fx.Float32(
                        _load(
                            _gep(
                                lds_ptr,
                                u32(EP_PK_OFF) + (u32(wn_j * 16) + sub) * u32(4),
                            ),
                            _ty("f32"),
                            4,
                        )
                    )
                    p_acc = fx.Float32(llvm.intr_maxnum(_raw(p_acc), _raw(p_o)))
                if sub < m_u:
                    llvm.store(
                        _raw(p_acc),
                        _gep(pk_base, (sub * nw_u + wg_id) * u32(4)),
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
        num_wgs: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, n, num_wgs).launch(
            grid=(num_wgs, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Routing & Per-Op Spec Parsing (`VLLM_ROCM_GLIMMER_XTX_M16_V4_SPEC`)
# ---------------------------------------------------------------------------

_DEFAULT_GEMM_WINNERS: dict[tuple[int, int], str] = {
    (6656, 4096): "o_burst_sp4_bn32_h2",  # TP1 O: -0.851 ms/rd silicon proven (84 VGPR, 0 sp)
    (6656, 2048): "roll4k_sp4_bn32_h2",  # TP2 O: single 4 KB burst, 75 VGPR, 0 sp
    (8704, 6656): "roll4k_sp4_bn32_h0",  # TP1 QKVG: 4 KB rolling ring, 85 VGPR, 0 sp, 272 WGs
    (4352, 6656): "roll4k_sp4_bn16_h0",  # TP2 QKVG: 4 KB rolling ring, 85 VGPR, 0 sp, 272 WGs
}

_DEFAULT_SWIGLU_WINNERS: dict[tuple[int, int], str] = {
    (39936, 6656): "gu_reg_bn32_r2_h2",  # TP1 gate_up: 624 WGs, 85 VGPR, 0 spills, 2 bars total!
    (19968, 6656): "gu_reg_bn32_r2_h0",  # TP2 gate_up: 312 WGs, 85 VGPR, 0 spills, 2 bars total!
}


def _op_tag_w4a8(n: int, k: int) -> str | None:
    if (n, k) in ((6656, 4096), (6656, 2048)):
        return "o"
    if (n, k) in ((8704, 6656), (4352, 6656)):
        return "qkvg"
    if (n, k) in ((6656, 19968), (6656, 9984)):
        return "down"
    return None


def _parse_spec() -> dict[str, str]:
    global _spec_cache
    raw = (envs.VLLM_ROCM_GLIMMER_XTX_M16_V4_SPEC or "").strip()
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


def pick_xtx_m16_v4_w4a8(m: int, n: int, k: int) -> XtxM16V4GemmConfig | None:
    """Return selected v4 W4A8 config for `(m, n, k)`, or `None` to fall through."""
    if m < 1 or m > 16 or n % 32 != 0 or k % GROUP != 0:
        return None
    op = _op_tag_w4a8(n, k)
    if op is None:
        return None
    spec = _parse_spec()
    shape_key = f"{n}x{k}"
    name = spec.get(shape_key, spec.get(op))
    if name is not None:
        if name.lower() in ("off", "none", "0"):
            return None
        cfg = GEMM_CONFIGS.get(name)
        if cfg is None:
            raise ValueError(
                f"Unknown VLLM_ROCM_GLIMMER_XTX_M16_V4_SPEC gemm config: {name!r}"
            )
        return cfg
    def_name = _DEFAULT_GEMM_WINNERS.get((n, k))
    return GEMM_CONFIGS[def_name] if def_name is not None else None


def pick_xtx_m16_v4_swiglu(m: int, n: int, k: int) -> XtxM16V4SwiGluConfig | None:
    """Return selected v4 Fused SwiGLU config for `(m, n, k)`, or `None`."""
    if m < 1 or m > 16 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if (n, k) not in ((39936, 6656), (19968, 6656)):
        return None
    spec = _parse_spec()
    shape_key = f"{n}x{k}"
    name = spec.get(shape_key, spec.get("gu", spec.get("swiglu")))
    if name is not None:
        if name.lower() in ("off", "none", "0"):
            return None
        cfg = SWIGLU_CONFIGS.get(name)
        if cfg is None:
            raise ValueError(
                f"Unknown VLLM_ROCM_GLIMMER_XTX_M16_V4_SPEC swiglu config: {name!r}"
            )
        return cfg
    def_name = _DEFAULT_SWIGLU_WINNERS.get((n, k))
    return SWIGLU_CONFIGS[def_name] if def_name is not None else None


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def xtx_m16_v4_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: XtxM16V4GemmConfig | None = None,
    seg_parts: int | None = None,
    _mutant: str | None = None,
) -> torch.Tensor:
    """Execute `gfx1100` `M<=16` W4A8 (`O`, `QKVG`, `down`)."""
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    assert 1 <= m <= 16, f"xtx_m16_v4_w4a8 requires 1 <= M <= 16, got {m}"

    cfg = config or pick_xtx_m16_v4_w4a8(m, n, k)
    if cfg is None:
        raise ValueError(f"No XTX M16 v4 W4A8 config for shape ({m}, {n}, {k})")
    sp_seg = _seg_parts_for_n(n) if seg_parts is None else int(seg_parts)
    grid_n = (n + cfg.bn - 1) // cfg.bn

    if cfg.family == "o_burst":
        launch, _ = _get_o_burst_launcher(
            k, cfg.split, cfg.waves_n, cfg.w_hint, _mutant=_mutant
        )
        ckey = (
            "xtx_v4_o_burst",
            qx.device,
            k,
            cfg.split,
            cfg.waves_n,
            cfg.w_hint,
            _mutant,
        )
    elif cfg.family == "roll_reg":
        launch, _ = _get_roll_reg_launcher(
            k, cfg.split, cfg.waves_n, cfg.ring_depth, sp_seg, cfg.w_hint, _mutant=_mutant
        )
        ckey = (
            "xtx_v4_roll_reg",
            qx.device,
            k,
            cfg.split,
            cfg.waves_n,
            cfg.ring_depth,
            sp_seg,
            cfg.w_hint,
            _mutant,
        )
    elif cfg.family == "ldsx_roll":
        launch, _ = _get_ldsx_roll_launcher(
            k, cfg.waves_n, cfg.split, cfg.ring_depth, sp_seg, cfg.w_hint, _mutant=_mutant
        )
        ckey = (
            "xtx_v4_ldsx_roll",
            qx.device,
            k,
            cfg.waves_n,
            cfg.split,
            cfg.ring_depth,
            sp_seg,
            cfg.w_hint,
            _mutant,
        )
    else:
        raise ValueError(f"Unknown gemm family: {cfg.family!r}")

    tensors = (
        qx.reshape(-1).view(torch.int32),
        xs.reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        y.view(-1).view(torch.int32),
    )
    wpe = 12 if (cfg.family == "ldsx_roll" and sp_seg > 1) else 16
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (int(m), int(n), int(grid_n), _stream(qx)),
        waves_per_eu=wpe,
    )
    return y


def xtx_m16_v4_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: XtxM16V4SwiGluConfig | None = None,
    seg_parts: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of `gfx1100` `M<=16` fused SwiGLU: returns `(h_out, tile_peaks)`."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    assert 1 <= m <= 16, f"xtx_m16_v4_swiglu requires 1 <= M <= 16, got {m}"
    cfg = config or pick_xtx_m16_v4_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(f"No XTX M16 v4 SwiGLU config for shape ({m}, {n}, {k})")
    sp_seg = _seg_parts_for_n(n) if seg_parts is None else int(seg_parts)
    num_wgs = (half_n + cfg.bn_out - 1) // cfg.bn_out

    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    tile_peaks = torch.empty((m, num_wgs), dtype=torch.float32, device=qx.device)

    if cfg.family == "split_gu_ldsx":
        launch, _ = _get_split_gu_ldsx_launcher(
            k,
            cfg.waves_n,
            cfg.ring_depth,
            sp_seg,
            cfg.w_hint,
            single_round=single_round,
            _mutant=_mutant,
        )
    elif cfg.family == "split_gu_reg":
        launch, _ = _get_split_gu_reg_launcher(
            k,
            cfg.waves_n,
            cfg.ring_depth,
            sp_seg,
            cfg.w_hint,
            single_round=single_round,
            _mutant=_mutant,
        )
    else:
        raise ValueError(f"Unknown swiglu family: {cfg.family!r}")

    ckey = (
        f"xtx_v4_{cfg.family}",
        qx.device,
        k,
        cfg.waves_n,
        cfg.ring_depth,
        sp_seg,
        cfg.w_hint,
        bool(single_round),
        _mutant,
    )
    tensors = (
        qx.reshape(-1).view(torch.int32),
        xs.reshape(-1).view(torch.int32),
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        ws.reshape(-1).view(torch.int32),
        off.reshape(-1).view(torch.int32),
        h_out.reshape(-1).view(torch.int32),
        tile_peaks.reshape(-1),
    )
    wpe = 12 if (cfg.family == "split_gu_ldsx" and cfg.waves_n == 2 and cfg.ring_depth == 2) else 16
    _run_compiled(
        ckey,
        launch,
        tensors,
        range(len(tensors)),
        (int(m), int(n), int(num_wgs), _stream(qx)),
        waves_per_eu=wpe,
    )
    return h_out, tile_peaks


def xtx_m16_v4_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    peak_gather: Callable[[torch.Tensor], torch.Tensor] | None = None,
    config: XtxM16V4SwiGluConfig | None = None,
    seg_parts: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute `gfx1100` `M<=16` Split-Wave Fused `gate_up + SwiGLU + INT8 quant`."""
    from .int4_gfx11_v3_flydsl import (
        gfx11_v3_peak_act_quant,
        gfx11_v3_reduce_row_peaks,
    )

    (m, _), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = xtx_m16_v4_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        seg_parts=seg_parts,
        _mutant=_mutant,
    )
    if parallel:
        local_peaks = gfx11_v3_reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        return gfx11_v3_peak_act_quant(h_out, global_peaks)
    return gfx11_v3_peak_act_quant(h_out, tile_peaks)


def warm_up_xtx_m16_v4_w4a8(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile reachable `gfx1100` `M<=16` W4A8 kernel for `(N, K)` (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    cfg = pick_xtx_m16_v4_w4a8(16, n, k)
    if cfg is None:
        return
    device = qw.device
    qx = torch.zeros((16, k), dtype=torch.int8, device=device)
    xs = torch.ones((16,), dtype=torch.float32, device=device)
    sx = torch.zeros((16, groups), dtype=torch.int32, device=device)
    xtx_m16_v4_w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_xtx_m16_v4_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    parallel: bool = False,
    single_round: bool = False,
) -> None:
    """Precompile reachable `gfx1100` `M<=16` Fused SwiGLU + quant (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    cfg = pick_xtx_m16_v4_swiglu(16, n, k)
    if cfg is None:
        return
    device = qw.device
    qx = torch.zeros((16, k), dtype=torch.int8, device=device)
    xs = torch.ones((16,), dtype=torch.float32, device=device)
    sx = torch.zeros((16, groups), dtype=torch.int32, device=device)
    xtx_m16_v4_swiglu_quant(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        parallel=parallel,
        config=cfg,
        peak_gather=(lambda lp: torch.cat([lp, lp], dim=-1)) if parallel else None,
    )
