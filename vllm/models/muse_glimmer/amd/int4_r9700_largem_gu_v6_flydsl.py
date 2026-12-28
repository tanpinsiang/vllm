# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure Native FlyDSL 0.5.5 RDNA4 (`gfx1201`) Large-M Fused Gate+Up+SwiGLU v6
(`A-LDS` Activation Sharing + Interleaved Panel Weight/Scale Stream + Multi-Panel).

Opt-in behind `VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6=1` (default OFF).
Inspired by the MIT-licensed ZINC packed-engine RDNA4 layout (credited: ZINC
`tools/glimmer_loops.py` / `src/shaders/cuda/glimmer.cu`), adapted in 100% pure
native FlyDSL 0.5.5 (`0` HIP/C++, `0` inline asm, `0` `s_load_b256`, `0`
`v_permlanex16`, `0` spills) while preserving Meta's **EXACT `fractional_q4`
global per-token activation scale**, **exact `SEG=13` FP32 segmented reduction
order**, **exact BF16 SwiGLU rounding (`single_round=False|True`)**, and **exact
IEEE-754 INT8 quantization (`diff_bytes == 0` vs `int4_rdna4_iu4_swiglu_flydsl`)**!

Key structural inversions over incumbent `bl_iu4_128x64_w2x4_gn8`:
1. **Shared Double-Buffered `A`-LDS across 8 N-waves (`8x` activation reuse!):**
   Reads raw `qx [M, K]` directly via coalesced `buffer_load_b128`, performs
   inline nibble splitting on the way into `A`-LDS (`ds_store_b128`, `4 x b128`
   vs `64 x b64` in `bl_iu4` = **16x fewer activation VMEM instructions** and
   **ZERO `split_act_planes` kernel launch!**). Only **1 barrier per `K=256` group**!
2. **Interleaved `2,112`-byte Per-Group Panel Stream (`pack_gate_up_panels`):**
   Each `K=256` group of a 16-row panel sits contiguously as `64 B` (1 cache
   line) packed `(ws_f16, off_f16)` + `2,048 B` (32 cache lines) WMMA-lane-
   ordered codes (`2,112 B` = 100% 64-byte aligned, exact `1.000x` footprint!).
   Each wave streams its paired `(gate, up)` panels directly into registers via
   coalesced `buffer_load_b128` (**0 weight LDS!**) and loads `(ws, off)` via
   1 `buffer_load_b32` + 1-cycle `v_permlane16_b32` broadcast (**0 separate
   `ws`/`off` streams!**).
3. **Inline `0x3E22F983` (`0.15915494`) WMMA start + `v_lshlrev_b32` +
   exact `2^+-46` exponent shift:**
   Eliminates `v_mov_b32 acc, 0` and `+ 0x4B400000` literals while remaining
   **100% bit-exact (`diff_bytes == 0`)** to `ws * (dot + off * sx)` across
   the entire finite FP16 x INT8 x UINT4 range!
4. **Three structurally distinct zero-spill schedules for sustained 300 W hot clocks:**
   - **`alds_p2_64x128`:** `8` waves, `BM=64 (4 tiles)`, `BN_out=128` (`2`
     panels/wave = `256` matrix rows/WG), `32 KiB` A-LDS, `<= 256` VGPRs (`6` w/SIMD).
   - **`alds_p2_32x128`:** `8` waves, `BM=32 (2 tiles)`, `BN_out=128`, `16 KiB`
     A-LDS, `<= 192` VGPRs (`waves_per_eu=8` -> `8` w/SIMD = `4` WGs/WGP!).
   - **`alds_p4_32x256`:** `8` waves, `BM=32 (2 tiles)`, **`BN_out=256`**
     (`4` panels = `2` paired `(gate, up)` = `512` matrix rows/WG, ping-pong
     2-panel register reuse -> `<= 256` VGPRs, `6` w/SIMD, `2x` less A VMEM traffic!).
"""

from __future__ import annotations

import functools
import weakref
from dataclasses import dataclass

import torch

from vllm import envs
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

try:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm, scf
    from flydsl._mlir.dialects import math as fmath
    from flydsl.expr import const_expr, range_constexpr
except ImportError:  # pragma: no cover
    flyc = None
    fx = None
    ir = None
    llvm = None
    scf = None
    fmath = None
    const_expr = None
    range_constexpr = None

GROUP = 256
_GROUP_BYTES = 2112  # 64 B packed (ws_f16, off_f16) + 2048 B WMMA codes (64B aligned!)
_GROUP_BYTES_F32 = (
    2176  # 128 B pre-scaled FP32 (d*2^-46, z*2^46) + 2048 B codes (128B aligned!)
)
_LOW = 0x0F0F0F0F
_HIGH = 0xF0F0F0F0 - (1 << 32)
# Inline FP32 constant 0.15915494 (0x3E22F983); << 4 = 0xE22F9830.
# bitcast_f32(0xE22F9830) - bitcast_f32(0xE22F9830 + dot) == dot * 2^46 (EXACT!)
_C_INIT_I32 = 0x3E22F983
_C0_I32_SIGNED = 0xE22F9830 - (1 << 32)  # -500197328
_POW2_46 = float(2**46)
_POW2_M46 = float(2**-46)


def segment_groups(groups: int) -> int:
    """Exact segment size matching `int4_rdna4.segment_groups`."""
    for size in (13, 8):
        if groups % size == 0:
            return size
    return groups


# ---------------------------------------------------------------------------
# Interleaved Panel Weight + Scale/ZP Repacker (Exact, Vectorized, Cached)
# ---------------------------------------------------------------------------

_PACKED_CACHE: dict[tuple[int, int, int, tuple[int, ...], int], torch.Tensor] = {}


def pack_gate_up_panels(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    """Repack `int4_rdna4.pack()` `(qw, ws, off)` into contiguous `2,112`-byte
    per-group interleaved `(gate, up)` panel records `[half_tiles16, 2, G, 2112]`
    uint8.

    Zero numerical change (exact bit-for-bit permutation of nibbles and FP16
    scales/offsets). Exact `1.000x` memory footprint (`64 B` scales + `2,048 B`
    codes per `K=256` group, 100% 64-byte aligned).
    """
    n, groups = ws.shape
    assert n % 64 == 0 and groups >= 1
    k = groups * GROUP
    assert qw.shape == (n, k // 2) and off.shape == (n, groups)
    half_strips32 = n // 64
    half_tiles16 = n // 32

    # 1. Codes: qw logical [2(g/u), half_strips32, G, 4(c), 2(b_in_c),
    #                       2(sub16), 16(pos), 2(half), 8(bytes)]
    #    -> target [half_tiles16, 2(g/u), G, 4(c), 2(half), 16(pos), 2(b_in_c), 8]
    qw_v = qw.contiguous().view(2, half_strips32, groups, 4, 2, 2, 16, 2, 8)
    codes = (
        qw_v.permute(1, 5, 0, 2, 3, 7, 6, 4, 8)
        .contiguous()
        .view(half_tiles16, 2, groups, 2048)
    )

    # 2. Scales + Zero-Points: ws/off logical [2(g/u), half_strips32, G, 2(sub16), 2(h),
    # 8(i)]
    # -> [half_tiles16, 2(g/u), G, 2(h), 8(i), 2(ws,off)] fp16 = 64 bytes (1 cache
    # line!)
    ws_u16 = ws.contiguous().view(torch.uint16).view(2, half_strips32, groups, 2, 2, 8)
    off_u16 = (
        off.contiguous().view(torch.uint16).view(2, half_strips32, groups, 2, 2, 8)
    )
    fac_u16 = torch.stack((ws_u16, off_u16), dim=-1)  # (..., 8, 2)
    scales = (
        fac_u16.permute(1, 3, 0, 2, 4, 5, 6)
        .contiguous()
        .view(torch.uint8)
        .view(half_tiles16, 2, groups, 64)
    )

    return torch.cat((scales, codes), dim=-1).contiguous()


def get_packed_gate_up_panels(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    """Cached wrapper around `pack_gate_up_panels` with automatic weakref eviction."""
    dev_idx = -1 if qw.device.index is None else int(qw.device.index)
    key = (
        int(qw.data_ptr()),
        int(ws.data_ptr()),
        int(off.data_ptr()),
        tuple(qw.shape),
        dev_idx,
    )
    pw = _PACKED_CACHE.get(key)
    if pw is not None:
        return pw
    pw = pack_gate_up_panels(qw, ws, off)
    _PACKED_CACHE[key] = pw
    weakref.finalize(qw, _PACKED_CACHE.pop, key, None)
    return pw


_PACKED_F32_CACHE: dict[tuple[int, int, int, tuple[int, ...], int], torch.Tensor] = {}


def pack_gate_up_panels_f32f(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    """Repack `(qw, ws, off)` into 128-byte-aligned `2,176`-byte per-group
    interleaved `(gate, up)` panel records `[half_tiles16, 2, G, 2176]` uint8.

    Design 2A (`alds_f32f`): stores pre-converted, power-of-2 pre-scaled FP32
    `(ws_f32 * 2^-46, off_f32 * 2^46)` in the 128-byte header (`d[half=0]`,
    `d[half=1]`, `z[half=0]`, `z[half=1]`). Because `2^+-46` is an exact
    IEEE-754 exponent shift (0 mantissa bits altered), this is 100% bit-exact
    (`diff_bytes == 0`) while eliminating ALL `32` `v_permlane16_b32`, `4`
    `v_cvt_f32_f16`, and `4` `v_mul_f32` instructions per `K=256` group!
    """
    n, groups = ws.shape
    assert n % 64 == 0 and groups >= 1
    k = groups * GROUP
    assert qw.shape == (n, k // 2) and off.shape == (n, groups)
    half_strips32 = n // 64
    half_tiles16 = n // 32

    qw_v = qw.contiguous().view(2, half_strips32, groups, 4, 2, 2, 16, 2, 8)
    codes = (
        qw_v.permute(1, 5, 0, 2, 3, 7, 6, 4, 8)
        .contiguous()
        .view(half_tiles16, 2, groups, 2048)
    )

    ws_f32 = (
        ws.contiguous().view(2, half_strips32, groups, 2, 2, 8).to(torch.float32)
        * _POW2_M46
    )
    off_f32 = (
        off.contiguous().view(2, half_strips32, groups, 2, 2, 8).to(torch.float32)
        * _POW2_46
    )
    # [half_tiles16, 2(g/u), G, 2(d,z), 2(h), 8(i)] fp32 -> 128 bytes
    fac_f32 = torch.stack((ws_f32, off_f32), dim=4)
    scales = (
        fac_f32.permute(1, 3, 0, 2, 4, 5, 6)
        .contiguous()
        .view(torch.uint8)
        .view(half_tiles16, 2, groups, 128)
    )

    return torch.cat((scales, codes), dim=-1).contiguous()


_F32_FAC_CACHE: dict[tuple[int, int, tuple[int, ...], int], torch.Tensor] = {}


def pack_f32_factors(ws: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
    """Pre-convert `int4_rdna4.pack()` `(ws, off)` into a tiny 128B-aligned FP32
    sidecar `[strips32, G, 2(sub16), 2(d,z), 2(h), 8(i)]` fp32 (`256 B` per
    `(strip32, G)`) with **ZERO `qw` weight duplication**!

    Exact power-of-2 pre-scaling (`d = ws_f32 * 2^-46`, `z = off_f32 * 2^46`)
    alters 0 mantissa bits (`diff_bytes == 0`), eliminates all `32`
    `v_permlane16_b32` + `4` `v_cvt_f32_f16` + `4` `v_mul_f32` ops per group,
    and uses ONLY `~750 MiB` (`0.73 GiB`) across ALL 4 Glimmer projections
    (52 layers TP1) / `~375 MiB` per rank (TP2) instead of `+13.1 GiB`!
    """
    n, groups = ws.shape
    assert n % 32 == 0 and groups >= 1 and off.shape == (n, groups)
    strips32 = n // 32
    ws_f32 = (
        ws.contiguous().view(strips32, groups, 2, 2, 8).to(torch.float32) * _POW2_M46
    )
    off_f32 = (
        off.contiguous().view(strips32, groups, 2, 2, 8).to(torch.float32) * _POW2_46
    )
    # [strips32, G, 2(sub16), 2(d,z), 2(h), 8(i)] fp32 -> [strips32, G, 2, 128] uint8
    return (
        torch.stack((ws_f32, off_f32), dim=3)
        .contiguous()
        .view(torch.uint8)
        .view(strips32, groups, 2, 128)
    )


def get_f32_factor_sidecar(ws: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
    """Cached wrapper around `pack_f32_factors` with automatic weakref eviction."""
    dev_idx = -1 if ws.device.index is None else int(ws.device.index)
    key = (int(ws.data_ptr()), int(off.data_ptr()), tuple(ws.shape), dev_idx)
    fac = _F32_FAC_CACHE.get(key)
    if fac is not None:
        return fac
    fac = pack_f32_factors(ws, off)
    _F32_FAC_CACHE[key] = fac
    weakref.finalize(ws, _F32_FAC_CACHE.pop, key, None)
    return fac


def get_packed_gate_up_panels_f32f(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    """Cached wrapper around `pack_gate_up_panels_f32f` with weakref eviction."""
    dev_idx = -1 if qw.device.index is None else int(qw.device.index)
    key = (
        int(qw.data_ptr()),
        int(ws.data_ptr()),
        int(off.data_ptr()),
        tuple(qw.shape),
        dev_idx,
    )
    pw = _PACKED_F32_CACHE.get(key)
    if pw is not None:
        return pw
    pw = pack_gate_up_panels_f32f(qw, ws, off)
    _PACKED_F32_CACHE[key] = pw
    weakref.finalize(qw, _PACKED_F32_CACHE.pop, key, None)
    return pw


# ---------------------------------------------------------------------------
# Pure Native FlyDSL 0.5.5 `gfx1201` Primitives (0 inline asm!)
# ---------------------------------------------------------------------------


def _i16(v: int):
    return llvm.mlir_constant(ir.IntegerAttr.get(ir.IntegerType.get_signless(16), v))


def _i32(v):
    return fx.Int32(v).ir_value()


def _uniform(v):
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.readfirstlane.i32", [_i32(v)], [], [])
    )


def _lane_id():
    """Pure native Wave32 lane ID (ZERO inline asm)."""
    i32 = ir.IntegerType.get_signless(32)
    return fx.Int32(
        llvm.call_intrinsic(i32, "llvm.amdgcn.mbcnt.lo", [_i32(-1), _i32(0)], [], [])
    )


def _load(ptr, offset, width: int = 4, hint: int = 0, soffset=0):
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if width == 1 else ir.VectorType.get([width], i32)
    name = "i32" if width == 1 else f"v{width}i32"
    args = [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(hint)]
    res = llvm.call_intrinsic(
        ty, f"llvm.amdgcn.raw.ptr.buffer.load.{name}", args, [], []
    )
    return fx.Int32(res) if width == 1 else fx.Vector(res, shape=width, dtype=fx.Int32)


def _load_f32v4(ptr, offset, soffset=0):
    """128-bit FP32 broadcast buffer load (`buffer_load_b128` -> `v4f32`)."""
    v4 = ir.VectorType.get([4], ir.F32Type.get())
    res = llvm.call_intrinsic(
        v4,
        "llvm.amdgcn.raw.ptr.buffer.load.v4f32",
        [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)],
        [],
        [],
    )
    return fx.Vector(res, shape=4, dtype=fx.Float32)


def _load_u16_f32(ptr, offset, soffset=0):
    """16-bit FP16 buffer load + exact FP32 extend (`buffer_load_u16` + `v_cvt`)."""
    i16 = ir.IntegerType.get_signless(16)
    res = llvm.call_intrinsic(
        i16,
        "llvm.amdgcn.raw.ptr.buffer.load.i16",
        [fx.rocdl.get_buffer_rsrc(ptr), _i32(offset), _i32(soffset), _i32(0)],
        [],
        [],
    )
    return fx.Float32(llvm.fpext(ir.F32Type.get(), llvm.bitcast(ir.F16Type.get(), res)))


def _split_barrier_arrive(_strip: bool):
    if const_expr(not _strip):
        llvm.call_intrinsic(None, "llvm.amdgcn.s.wait.dscnt", [_i16(0)], [], [])
        llvm.call_intrinsic(None, "llvm.amdgcn.s.barrier.signal", [_i32(-1)], [], [])


def _split_barrier_wait(_strip: bool):
    if const_expr(not _strip):
        llvm.call_intrinsic(None, "llvm.amdgcn.s.barrier.wait", [_i16(-1)], [], [])


def _sched_barrier(mask: int = 0):
    llvm.call_intrinsic(None, "llvm.amdgcn.sched.barrier", [_i32(mask)], [], [])


def _permlane16_bcast(val_f32: fx.Float32, src_lane: int) -> fx.Float32:
    """Broadcast `val_f32` from half-wave lane `src_lane` (0..7) via 1-cycle
    `v_permlane16_b32` (stays within each 16-lane half; 0 `permlanex16`!)."""
    i32_ty = ir.IntegerType.get_signless(32)
    i1_ty = ir.IntegerType.get_signless(1)
    bits = llvm.bitcast(i32_ty, fx.Float32(val_f32).ir_value())
    sel = _i32(src_lane * 0x11111111)
    t1 = llvm.mlir_constant(ir.IntegerAttr.get(i1_ty, 1))
    f0 = llvm.mlir_constant(ir.IntegerAttr.get(i1_ty, 0))
    res = llvm.call_intrinsic(
        i32_ty, "llvm.amdgcn.permlane16.i32", [_i32(0), bits, sel, sel, t1, f0], [], []
    )
    return fx.Float32(llvm.bitcast(ir.F32Type.get(), res))


def _unpack_f16_pair_scaled(word: fx.Int32):
    """Unpack packed `(ws_f16, off_f16)` dword -> `(ws * 2^-46, off)` in FP32."""
    v2f16 = ir.VectorType.get([2], ir.F16Type.get())
    pair = llvm.bitcast(v2f16, _i32(word))
    d = fx.Float32(llvm.fpext(ir.F32Type.get(), llvm.extractelement(pair, _i32(0))))
    z = fx.Float32(llvm.fpext(ir.F32Type.get(), llvm.extractelement(pair, _i32(1))))
    return d * fx.Float32(_POW2_M46), z


def _wmma_iu4_init(a2, b2):
    """Start `v_wmma_i32_16x16x32_iu4` directly from inline const `0x3E22F983`."""
    i32_ty = ir.IntegerType.get_signless(32)
    v8 = ir.VectorType.get([8], i32_ty)
    a_v = fx.Vector.from_elements(a2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(b2, fx.Int32).ir_value()
    c_init = llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(v8, ir.IntegerAttr.get(i32_ty, _C_INIT_I32))
    )
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, c_init, sign_a=False, sign_b=True, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _wmma_iu4(a2, b2, acc, sign_b: bool):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    a_v = fx.Vector.from_elements(a2, fx.Int32).ir_value()
    b_v = fx.Vector.from_elements(b2, fx.Int32).ir_value()
    res = fx.rocdl.wmma_i32_16x16x32_iu4_(
        v8, a_v, b_v, acc.ir_value(), sign_a=False, sign_b=sign_b, clamp=False
    )
    return fx.Vector(res, shape=8, dtype=fx.Int32)


def _shift_acc4(acc):
    v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
    out = llvm.mlir_undef(v8)
    for i in range_constexpr(8):
        v = fx.Int32(acc[i]) << 4
        out = llvm.insertelement(out, v.ir_value(), _i32(i))
    return fx.Vector(out, shape=8, dtype=fx.Int32)


def _nibbles(words):
    high, low = [], []
    for d0, d1 in (words[:2], words[2:]):
        high.append(((d0 >> 4) & _LOW) | (d1 & _HIGH))
        low.append((d0 & _LOW) | ((d1 << 4) & _HIGH))
    return high, low


def _fma(a, b, c):
    return fx.Float32(
        fmath.fma(
            fx.Float32(a).ir_value(), fx.Float32(b).ir_value(), fx.Float32(c).ir_value()
        )
    )


def _maxnum(a, b):
    return fx.Float32(
        llvm.intr_maxnum(fx.Float32(a).ir_value(), fx.Float32(b).ir_value())
    )


def _fabs(a):
    return fx.Float32(llvm.intr_fabs(fx.Float32(a).ir_value()))


def _bf16_f32(val):
    bf = llvm.fptrunc(ir.BF16Type.get(), fx.Float32(val).ir_value())
    return fx.Float32(llvm.fpext(ir.F32Type.get(), bf))


def _swiglu_bf16(g_acc, u_acc, scale, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna4.w4a8()` + `fuse_mlp`."""
    g_bf16 = _bf16_f32(fx.Float32(g_acc) * scale)
    u_bf16 = _bf16_f32(fx.Float32(u_acc) * scale)
    exp_v = fx.Float32(llvm.intr_exp((-g_bf16).ir_value()))
    act = g_bf16 / (fx.Float32(1.0) + exp_v)
    if const_expr(not single_round):
        act = _bf16_f32(act)
    h_raw = llvm.fptrunc(ir.BF16Type.get(), (act * u_bf16).ir_value())
    h_f32 = fx.Float32(llvm.fpext(ir.F32Type.get(), h_raw))
    return h_raw, h_f32


def _bf16_pair_raw(h0_raw, h1_raw):
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    b0 = llvm.zext(i32, llvm.bitcast(i16, h0_raw))
    b1 = llvm.zext(i32, llvm.bitcast(i16, h1_raw))
    return fx.Int32(b0) | (fx.Int32(b1) << 16)


def _bf16_pair_f32(v0, v1):
    """Round two FP32 values to a packed BF16 pair in an `i32`."""
    h0 = llvm.fptrunc(ir.BF16Type.get(), fx.Float32(v0).ir_value())
    h1 = llvm.fptrunc(ir.BF16Type.get(), fx.Float32(v1).ir_value())
    return _bf16_pair_raw(h0, h1)


def _buffers(*tensors):
    return [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in tensors]


def _if_then(cond, fn):
    if_op = scf.IfOp(cond.ir_value(), [], has_else=False)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([])


def _lds_load_v4(lds_i32, v4_idx):
    """Aligned 16-byte LDS load -> `ds_load_b128`."""
    v4 = fx.Vector.make_type(4, fx.Int32)
    return fx.ptr_load(lds_i32 + (v4_idx << 2), result_type=v4)


def _lds_store_v4(lds_i32, v4_idx, words):
    """Aligned 16-byte LDS store -> `ds_store_b128`."""
    fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), lds_i32 + (v4_idx << 2))


# ---------------------------------------------------------------------------
# Configuration & Sweep Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LargeMGUConfig:
    name: str
    tiles_m: int  # M-tiles per wave (or per WG for alds_* where waves_m=1)
    pairs_per_wave: int  # 1 (BN_out=128/64) or 2 (BN_out=256)
    group_n: int = 4  # N-strip width for L2/L3 weight-reuse swizzle (1 = M-inner)
    wpe: int | None = (
        None  # optional waves_per_eu hint (8 -> <=192 VGPR, None -> <=256)
    )
    family: str = "alds_v1"  # "alds_v1" | "alds_f32f" | "blds_zig"
    waves_m: int = 1
    waves_n: int = 8

    @property
    def bm(self) -> int:
        return self.waves_m * self.tiles_m * 16

    @property
    def bn_out(self) -> int:
        return self.waves_n * self.pairs_per_wave * 16


V6_CONFIGS: dict[str, LargeMGUConfig] = {
    # Design 2A-NODUP (Flagship Production): ZERO `qw` weight duplication!
    # Reads untouched `qw` via 100%-coalesced 256B `b64` + tiny FP32 factor sidecar
    # (`412 MiB` TP1 / `206 MiB` TP2 vs `+7.17 GiB`!), VALU=156, LDS=36, 0 spills!
    "alds_nodup_64x128_gn1": LargeMGUConfig(
        "alds_nodup_64x128_gn1", 4, 1, group_n=1, wpe=None, family="alds_nodup"
    ),
    "alds_nodup_64x128_gn4": LargeMGUConfig(
        "alds_nodup_64x128_gn4", 4, 1, group_n=4, wpe=None, family="alds_nodup"
    ),
    "alds_nodup_64x128_gn8": LargeMGUConfig(
        "alds_nodup_64x128_gn8", 4, 1, group_n=8, wpe=None, family="alds_nodup"
    ),
    "alds_nodup_32x128_gn4": LargeMGUConfig(
        "alds_nodup_32x128_gn4", 2, 1, group_n=4, wpe=8, family="alds_nodup"
    ),
    "alds_nodup_32x128_gn8": LargeMGUConfig(
        "alds_nodup_32x128_gn8", 2, 1, group_n=8, wpe=8, family="alds_nodup"
    ),
    # Design 2A (Packed 2,176B panel stream): 209.3 TOPS verified on cr97-g0-57c (+14.2%
    # vs w4x4)!
    "alds_f32f_64x128_gn1": LargeMGUConfig(
        "alds_f32f_64x128_gn1", 4, 1, group_n=1, wpe=None, family="alds_f32f"
    ),
    "alds_f32f_64x128_gn4": LargeMGUConfig(
        "alds_f32f_64x128_gn4", 4, 1, group_n=4, wpe=None, family="alds_f32f"
    ),
    "alds_f32f_64x128_gn8": LargeMGUConfig(
        "alds_f32f_64x128_gn8", 4, 1, group_n=8, wpe=None, family="alds_f32f"
    ),
    "alds_f32f_32x128_gn4": LargeMGUConfig(
        "alds_f32f_32x128_gn4", 2, 1, group_n=4, wpe=8, family="alds_f32f"
    ),
    "alds_f32f_32x128_gn8": LargeMGUConfig(
        "alds_f32f_32x128_gn8", 2, 1, group_n=8, wpe=8, family="alds_f32f"
    ),
    # Design 2B (Zero-repack, ZERO extra VRAM!): B-LDS + zig-zag (r,p) reuse +
    # cross-chain VOPD!
    "blds_zig_128x64_w4x4_gn4": LargeMGUConfig(
        "blds_zig_128x64_w4x4_gn4",
        2,
        1,
        group_n=4,
        wpe=8,
        family="blds_zig",
        waves_m=4,
        waves_n=4,
    ),
    "blds_zig_128x64_w4x4_gn8": LargeMGUConfig(
        "blds_zig_128x64_w4x4_gn8",
        2,
        1,
        group_n=8,
        wpe=8,
        family="blds_zig",
        waves_m=4,
        waves_n=4,
    ),
    # Version 1 baselines (kept intact for apples-to-apples silicon comparison):
    "alds_p2_64x128_gn1": LargeMGUConfig(
        "alds_p2_64x128_gn1", 4, 1, group_n=1, wpe=None
    ),
    "alds_p2_64x128_gn4": LargeMGUConfig(
        "alds_p2_64x128_gn4", 4, 1, group_n=4, wpe=None
    ),
    "alds_p2_64x128_gn8": LargeMGUConfig(
        "alds_p2_64x128_gn8", 4, 1, group_n=8, wpe=None
    ),
    "alds_p2_32x128_gn1": LargeMGUConfig("alds_p2_32x128_gn1", 2, 1, group_n=1, wpe=8),
    "alds_p2_32x128_gn4": LargeMGUConfig("alds_p2_32x128_gn4", 2, 1, group_n=4, wpe=8),
    "alds_p2_32x128_gn8": LargeMGUConfig("alds_p2_32x128_gn8", 2, 1, group_n=8, wpe=8),
    "alds_p4_32x256_gn1": LargeMGUConfig(
        "alds_p4_32x256_gn1", 2, 2, group_n=1, wpe=None
    ),
    "alds_p4_32x256_gn4": LargeMGUConfig(
        "alds_p4_32x256_gn4", 2, 2, group_n=4, wpe=None
    ),
    "alds_p4_32x256_gn8": LargeMGUConfig(
        "alds_p4_32x256_gn8", 2, 2, group_n=8, wpe=None
    ),
}

# Standalone Linear W4A8 (`down_proj`, `qkv_proj`, `o_proj`) zero-duplication configs:
# Each wave owns 1 strip32 = 2 panels = 32 output cols -> BN = 256 cols/WG!
LIN_V6_CONFIGS: dict[str, LargeMGUConfig] = {
    "lin_nodup_64x256_gn1": LargeMGUConfig(
        "lin_nodup_64x256_gn1", 4, 2, group_n=1, wpe=None, family="lin_nodup"
    ),
    "lin_nodup_64x256_gn4": LargeMGUConfig(
        "lin_nodup_64x256_gn4", 4, 2, group_n=4, wpe=None, family="lin_nodup"
    ),
    "lin_nodup_64x256_gn8": LargeMGUConfig(
        "lin_nodup_64x256_gn8", 4, 2, group_n=8, wpe=None, family="lin_nodup"
    ),
    "lin_nodup_32x256_gn4": LargeMGUConfig(
        "lin_nodup_32x256_gn4", 2, 2, group_n=4, wpe=8, family="lin_nodup"
    ),
    "lin_nodup_32x256_gn8": LargeMGUConfig(
        "lin_nodup_32x256_gn8", 2, 2, group_n=8, wpe=8, family="lin_nodup"
    ),
}


def pick_largem_gu_v6_config(m: int, n: int, k: int) -> LargeMGUConfig | None:
    if m < 128 or n % 256 != 0 or k % GROUP != 0:
        return None
    spec = envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_GU_V6_MODE.strip().lower()
    if spec in V6_CONFIGS:
        return V6_CONFIGS[spec]
    # Smart auto-selection from cr97-g0-57c silicon curve:
    # BM=32 wins M<384 & ragged M%64 in 1..32 (+44% @ M=257!); BM=64 wins M>=384!
    use_32 = (m < 384) or (1 <= (m % 64) <= 32)
    if spec == "alds_f32f":
        return V6_CONFIGS["alds_f32f_32x128_gn4" if use_32 else "alds_f32f_64x128_gn4"]
    return V6_CONFIGS["alds_nodup_32x128_gn4" if use_32 else "alds_nodup_64x128_gn4"]


def pick_largem_lin_v6_config(m: int, n: int, k: int) -> LargeMGUConfig | None:
    """Pick the zero-duplication W4A8 tile for down, QKV or O."""
    # Exclude huge lm_head (N > 65536) so factor sidecar stays <= 750 MiB total!
    if m < 128 or n < 256 or n > 65536 or n % 32 != 0 or k % GROUP != 0:
        return None
    spec = envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_LIN_V6_MODE.strip().lower()
    if spec in LIN_V6_CONFIGS:
        return LIN_V6_CONFIGS[spec]
    use_32 = (m < 384) or (1 <= (m % 64) <= 32)
    return LIN_V6_CONFIGS["lin_nodup_32x256_gn4" if use_32 else "lin_nodup_64x256_gn4"]


# ---------------------------------------------------------------------------
# Unified Zero-Spill `A-LDS` + Interleaved-Panel Single-Loop Kernel Builder
# ---------------------------------------------------------------------------


@functools.cache
def _build_gu_v6_alds(
    K: int,
    cfg: LargeMGUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """Build pure-FlyDSL RDNA4 `A-LDS` + `2,112`-byte interleaved-panel kernel.

    Single nested loop (`for seg_i in range(SEGS): for step in range(SEG):`):
    - Compact `< 12 KiB` `.text` (0 I-cache pressure, fast compile!).
    - Strict `_sched_barrier(0)` discipline keeps live `A` to `8` VGPRs (`2 x v4`),
      live `W` to `32` VGPRs (`1` `(gate, up)` pair, dead-register prefetch for
      next pair/group), and live dequant temps to `4` VGPRs -> **0 spills**!
    - Preserves exact `SEG=13` FP32 reduction order (`diff_bytes == 0`!).
    """
    G = K // GROUP
    assert G >= 1
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    TILES = cfg.tiles_m
    PPW = cfg.pairs_per_wave  # 1 -> 2 panels (1 g+u), 2 -> 4 panels (2 g+u)
    PANELS = 2 * PPW
    BM = TILES * 16
    BN_OUT_TILES = 8 * PPW
    WAVES = 8
    THREADS = 256

    A_UNITS = TILES * 4
    assert A_UNITS % WAVES == 0
    A_UPW = A_UNITS // WAVES  # 2 for TILES=4, 1 for TILES=2

    HALF_V4 = TILES * 256  # v4i32 (16B) units per double-buffer half
    PEAK_DW = BM * WAVES
    LDS_V4 = max(2 * HALF_V4, (PEAK_DW + 3) // 4)
    PANEL_STRIDE = G * _GROUP_BYTES

    sr_tag = "sr1" if single_round else "sr0"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_gu_v6_{cfg.name}_k{K}_{sr_tag}{bar_tag}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        pw: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        half_n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        xp, sp, pwp = _buffers(qx, sx, pw)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        pos = lane & 15
        half = lane >> 4

        pid = _uniform(fx.block_idx.x)
        if const_expr(cfg.group_n == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * cfg.group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * cfg.group_n)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n < cfg.group_n).select(rem_n, fx.Int32(cfg.group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        row0 = _uniform(m_block * BM)
        out_tile0 = _uniform(n_block * BN_OUT_TILES)
        half_tiles16 = _uniform(half_n >> 4)

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        # Keep pre-loop live VGPRs ultra-slim (compute A/sx/f/w offsets inline -> 0
        # spills!)
        a_unit_tile = []
        a_src_pair_b = []
        a_dst_unit_v4 = []
        for u_i in range_constexpr(A_UPW):
            unit = _uniform(wave * A_UPW + u_i)
            a_unit_tile.append(_uniform(unit >> 2))
            u_pair = _uniform(unit & 3)
            a_src_pair_b.append(_uniform(u_pair * 64))
            a_dst_unit_v4.append(_uniform((unit >> 2) * 256 + u_pair * 32))

        # Per-wave panel base offsets in `pw` (SGPRs!)
        w_base_soffs = []
        tile_oks = []
        for pp in range_constexpr(PPW):
            raw_ot = _uniform(out_tile0 + wave * PPW + pp)
            t_ok = raw_ot < half_tiles16
            tile_oks.append(t_ok)
            safe_ot = _uniform(t_ok.select(raw_ot, fx.Int32(0)))
            if const_expr(_mutant == "swap_gate_up"):
                g_panel = _uniform(safe_ot * 2 + 1)
                u_panel = _uniform(safe_ot * 2 + 0)
            else:
                g_panel = _uniform(safe_ot * 2 + 0)
                u_panel = _uniform(safe_ot * 2 + 1)
            w_base_soffs.append(_uniform(g_panel * PANEL_STRIDE))
            w_base_soffs.append(_uniform(u_panel * PANEL_STRIDE))

        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))

        # ---- Helpers ----

        def _fetch_a_unit(u_i: int, g_val):
            r_idx = _clamp_m(row0 + a_unit_tile[u_i] * 16 + pos)
            voff = r_idx * K + (half << 4)
            so0 = _uniform(g_val * GROUP + a_src_pair_b[u_i])
            so1 = _uniform(so0 + 32)
            v0 = _load(xp, voff, width=4, soffset=so0)
            v1 = _load(xp, voff, width=4, soffset=so1)
            return (v0, v1)

        def _store_a_unit_lds(u_i: int, a_u, buf_v4):
            v0, v1 = a_u
            hi0, lo0 = _nibbles([fx.Int32(v0[i]) for i in range_constexpr(4)])
            hi1, lo1 = _nibbles([fx.Int32(v1[i]) for i in range_constexpr(4)])
            dst_hi = _uniform(buf_v4 + a_dst_unit_v4[u_i]) + lane
            _lds_store_v4(lds_i32, dst_hi, hi0 + hi1)
            _lds_store_v4(lds_i32, dst_hi + 128, lo0 + lo1)

        def _fetch_w_panel(p_idx: int, g_val):
            voff16 = lane << 4
            so = _uniform(w_base_soffs[p_idx] + g_val * _GROUP_BYTES + 64)
            return [
                _load(pwp, voff16, width=4, soffset=_uniform(so + c * 512))
                for c in range_constexpr(4)
            ]

        def _fetch_f_pair(pp: int, g_val):
            voff_f = ((half << 3) | (lane & 7)) << 2
            g_b = _uniform(g_val * _GROUP_BYTES)
            f0 = _load(
                pwp, voff_f, width=1, soffset=_uniform(w_base_soffs[2 * pp] + g_b)
            )
            f1 = _load(
                pwp, voff_f, width=1, soffset=_uniform(w_base_soffs[2 * pp + 1] + g_b)
            )
            return f0, f1

        def _fetch_sx_pair(g_val, t0: int):
            so = _uniform(g_val * 4)
            r0 = _clamp_m(row0 + t0 * 16 + pos)
            r1 = _clamp_m(row0 + (t0 + 1) * 16 + pos)
            return [
                _load(sp, r0 * (G * 4), width=1, soffset=so),
                _load(sp, r1 * (G * 4), width=1, soffset=so),
            ]

        # Accumulators: `part[p][t*8 + i]` and optional `total[p][t*8 + i]`
        CELLS_P = TILES * 8
        part = [
            fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(PANELS)
        ]
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(CELLS_P, fx.Float32)
                for _ in range_constexpr(PANELS)
            ]
            for p in range_constexpr(PANELS):
                total[p].fill(0)

        # Single active weight pair carried across groups (`32` VGPRs!)
        w_reg = [
            [fx.make_rmem_tensor(4, fx.Int32) for _ in range_constexpr(4)]
            for _ in range_constexpr(2)
        ]

        def _put_w2(w_pair):
            for p_loc in range_constexpr(2):
                for c in range_constexpr(4):
                    for k_i in range_constexpr(4):
                        w_reg[p_loc][c][k_i] = w_pair[p_loc][c][k_i]

        def _get_w2():
            return [
                [
                    fx.Vector.from_elements(
                        [fx.Int32(w_reg[p_loc][c][k_i]) for k_i in range_constexpr(4)],
                        fx.Int32,
                    )
                    for c in range_constexpr(4)
                ]
                for p_loc in range_constexpr(2)
            ]

        def _compute_pair_on_buf(
            pp: int,
            cur_v4,
            w_pair,
            f_pair,
            sx_01,
            next_pp: int,
            next_w_g,
            split_a_hook=None,
        ):
            """Execute 1 `(gate, up)` pair (`2` panels) across `t = 0..TILES-1`.

            When `split_a_hook` is provided (for `A_UPW == 2`, `BM=64`), it runs
            after `t == 1` (while `acc0`/`acc1` are dead!) to flush `a_next_u0`
            into disjoint `nxt_v4` and launch `a_next_u1` + `sx_23` in the same
            reused VGPRs!
            """
            p0 = 2 * pp
            p1 = 2 * pp + 1
            w0, w1 = w_pair[0], w_pair[1]
            f0_raw, f1_raw = f_pair
            wn0 = None
            wn1 = None
            a_hook_res = None
            sx_23 = None
            f_23 = None

            for t in range_constexpr(TILES):
                base_hi = cur_v4 + t * 256 + lane
                base_lo = base_hi + 128

                # High-plane: strict 2-chunk (`8` VGPRs) double-buffered LDS stream
                ah0 = _lds_load_v4(lds_i32, base_hi)
                ah1 = _lds_load_v4(lds_i32, base_hi + 32)
                _sched_barrier(0)
                acc0 = _wmma_iu4_init(
                    [fx.Int32(w0[0][0]), fx.Int32(w0[0][1])],
                    [fx.Int32(ah0[0]), fx.Int32(ah0[1])],
                )
                acc1 = _wmma_iu4_init(
                    [fx.Int32(w1[0][0]), fx.Int32(w1[0][1])],
                    [fx.Int32(ah0[0]), fx.Int32(ah0[1])],
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[0][2]), fx.Int32(w0[0][3])],
                    [fx.Int32(ah0[2]), fx.Int32(ah0[3])],
                    acc0,
                    True,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[0][2]), fx.Int32(w1[0][3])],
                    [fx.Int32(ah0[2]), fx.Int32(ah0[3])],
                    acc1,
                    True,
                )
                _sched_barrier(0)
                ah2 = _lds_load_v4(lds_i32, base_hi + 64)
                _sched_barrier(0)
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[1][0]), fx.Int32(w0[1][1])],
                    [fx.Int32(ah1[0]), fx.Int32(ah1[1])],
                    acc0,
                    True,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[1][0]), fx.Int32(w1[1][1])],
                    [fx.Int32(ah1[0]), fx.Int32(ah1[1])],
                    acc1,
                    True,
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[1][2]), fx.Int32(w0[1][3])],
                    [fx.Int32(ah1[2]), fx.Int32(ah1[3])],
                    acc0,
                    True,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[1][2]), fx.Int32(w1[1][3])],
                    [fx.Int32(ah1[2]), fx.Int32(ah1[3])],
                    acc1,
                    True,
                )
                _sched_barrier(0)
                ah3 = _lds_load_v4(lds_i32, base_hi + 96)
                _sched_barrier(0)
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[2][0]), fx.Int32(w0[2][1])],
                    [fx.Int32(ah2[0]), fx.Int32(ah2[1])],
                    acc0,
                    True,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[2][0]), fx.Int32(w1[2][1])],
                    [fx.Int32(ah2[0]), fx.Int32(ah2[1])],
                    acc1,
                    True,
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[2][2]), fx.Int32(w0[2][3])],
                    [fx.Int32(ah2[2]), fx.Int32(ah2[3])],
                    acc0,
                    True,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[2][2]), fx.Int32(w1[2][3])],
                    [fx.Int32(ah2[2]), fx.Int32(ah2[3])],
                    acc1,
                    True,
                )
                _sched_barrier(0)
                al0 = _lds_load_v4(lds_i32, base_lo)
                _sched_barrier(0)
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[3][0]), fx.Int32(w0[3][1])],
                    [fx.Int32(ah3[0]), fx.Int32(ah3[1])],
                    acc0,
                    True,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[3][0]), fx.Int32(w1[3][1])],
                    [fx.Int32(ah3[0]), fx.Int32(ah3[1])],
                    acc1,
                    True,
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[3][2]), fx.Int32(w0[3][3])],
                    [fx.Int32(ah3[2]), fx.Int32(ah3[3])],
                    acc0,
                    True,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[3][2]), fx.Int32(w1[3][3])],
                    [fx.Int32(ah3[2]), fx.Int32(ah3[3])],
                    acc1,
                    True,
                )
                _sched_barrier(0)
                al1 = _lds_load_v4(lds_i32, base_lo + 32)
                acc0 = _shift_acc4(acc0)
                _sched_barrier(0)
                acc1 = _shift_acc4(acc1)
                _sched_barrier(0)

                # Low-plane: strict 2-chunk (`8` VGPRs) stream
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[0][0]), fx.Int32(w0[0][1])],
                    [fx.Int32(al0[0]), fx.Int32(al0[1])],
                    acc0,
                    False,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[0][0]), fx.Int32(w1[0][1])],
                    [fx.Int32(al0[0]), fx.Int32(al0[1])],
                    acc1,
                    False,
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[0][2]), fx.Int32(w0[0][3])],
                    [fx.Int32(al0[2]), fx.Int32(al0[3])],
                    acc0,
                    False,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[0][2]), fx.Int32(w1[0][3])],
                    [fx.Int32(al0[2]), fx.Int32(al0[3])],
                    acc1,
                    False,
                )
                _sched_barrier(0)
                al2 = _lds_load_v4(lds_i32, base_lo + 64)
                _sched_barrier(0)
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[1][0]), fx.Int32(w0[1][1])],
                    [fx.Int32(al1[0]), fx.Int32(al1[1])],
                    acc0,
                    False,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[1][0]), fx.Int32(w1[1][1])],
                    [fx.Int32(al1[0]), fx.Int32(al1[1])],
                    acc1,
                    False,
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[1][2]), fx.Int32(w0[1][3])],
                    [fx.Int32(al1[2]), fx.Int32(al1[3])],
                    acc0,
                    False,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[1][2]), fx.Int32(w1[1][3])],
                    [fx.Int32(al1[2]), fx.Int32(al1[3])],
                    acc1,
                    False,
                )
                _sched_barrier(0)
                al3 = _lds_load_v4(lds_i32, base_lo + 96)
                _sched_barrier(0)
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[2][0]), fx.Int32(w0[2][1])],
                    [fx.Int32(al2[0]), fx.Int32(al2[1])],
                    acc0,
                    False,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[2][0]), fx.Int32(w1[2][1])],
                    [fx.Int32(al2[0]), fx.Int32(al2[1])],
                    acc1,
                    False,
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[2][2]), fx.Int32(w0[2][3])],
                    [fx.Int32(al2[2]), fx.Int32(al2[3])],
                    acc0,
                    False,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[2][2]), fx.Int32(w1[2][3])],
                    [fx.Int32(al2[2]), fx.Int32(al2[3])],
                    acc1,
                    False,
                )
                _sched_barrier(0)
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[3][0]), fx.Int32(w0[3][1])],
                    [fx.Int32(al3[0]), fx.Int32(al3[1])],
                    acc0,
                    False,
                )
                acc0 = _wmma_iu4(
                    [fx.Int32(w0[3][2]), fx.Int32(w0[3][3])],
                    [fx.Int32(al3[2]), fx.Int32(al3[3])],
                    acc0,
                    False,
                )
                if const_expr(t == TILES - 1):
                    _sched_barrier(0)
                    wn0 = _fetch_w_panel(2 * next_pp, next_w_g)
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[3][0]), fx.Int32(w1[3][1])],
                    [fx.Int32(al3[0]), fx.Int32(al3[1])],
                    acc1,
                    False,
                )
                acc1 = _wmma_iu4(
                    [fx.Int32(w1[3][2]), fx.Int32(w1[3][3])],
                    [fx.Int32(al3[2]), fx.Int32(al3[3])],
                    acc1,
                    False,
                )
                if const_expr(t == TILES - 1):
                    _sched_barrier(0)
                    wn1 = _fetch_w_panel(2 * next_pp + 1, next_w_g)
                _sched_barrier(0)

                # Tight dual-issuable dequant (f_23 breaks t=0..1 CSE at mid-group
                # swap!)
                sx_raw_t = sx_01[t] if const_expr(t < 2) else sx_23[t - 2]
                f0_t, f1_t = (f0_raw, f1_raw) if const_expr(t < 2) else f_23
                sx_t = fx.Int32(sx_raw_t).to(fx.Float32) * fx.Float32(_POW2_46)
                od0, oz0 = _unpack_f16_pair_scaled(f0_t)
                for chunk_i in range_constexpr(4):
                    i0 = 2 * chunk_i
                    i1 = i0 + 1
                    d0a = _permlane16_bcast(od0, i0)
                    z0a = _permlane16_bcast(oz0, i0)
                    d0b = _permlane16_bcast(od0, i1)
                    z0b = _permlane16_bcast(oz0, i1)
                    dot0a = c0_f32 - fx.Int32(acc0[i0]).bitcast(fx.Float32)
                    dot0b = c0_f32 - fx.Int32(acc0[i1]).bitcast(fx.Float32)
                    val0a = (
                        dot0a
                        if const_expr(_mutant == "drop_offset")
                        else _fma(z0a, sx_t, dot0a)
                    )
                    val0b = (
                        dot0b
                        if const_expr(_mutant == "drop_offset")
                        else _fma(z0b, sx_t, dot0b)
                    )
                    part[p0][t * 8 + i0] = _fma(d0a, val0a, part[p0][t * 8 + i0])
                    part[p0][t * 8 + i1] = _fma(d0b, val0b, part[p0][t * 8 + i1])
                    _sched_barrier(0)
                od1, oz1 = _unpack_f16_pair_scaled(f1_t)
                for chunk_i in range_constexpr(4):
                    i0 = 2 * chunk_i
                    i1 = i0 + 1
                    d1a = _permlane16_bcast(od1, i0)
                    z1a = _permlane16_bcast(oz1, i0)
                    d1b = _permlane16_bcast(od1, i1)
                    z1b = _permlane16_bcast(oz1, i1)
                    dot1a = c0_f32 - fx.Int32(acc1[i0]).bitcast(fx.Float32)
                    dot1b = c0_f32 - fx.Int32(acc1[i1]).bitcast(fx.Float32)
                    val1a = (
                        dot1a
                        if const_expr(_mutant == "drop_offset")
                        else _fma(z1a, sx_t, dot1a)
                    )
                    val1b = (
                        dot1b
                        if const_expr(_mutant == "drop_offset")
                        else _fma(z1b, sx_t, dot1b)
                    )
                    part[p1][t * 8 + i0] = _fma(d1a, val1a, part[p1][t * 8 + i0])
                    part[p1][t * 8 + i1] = _fma(d1b, val1b, part[p1][t * 8 + i1])
                    _sched_barrier(0)

                if const_expr(split_a_hook is not None and t == 1):
                    a_hook_res, sx_23, f_23 = split_a_hook()
                    _sched_barrier(0)

            return [wn0, wn1], a_hook_res

        # ---- Prologue: stage A[0] -> buf 0, prefetch Pair-0 W[0] ----
        for u_i in range_constexpr(A_UPW):
            a_u0 = _fetch_a_unit(u_i, fx.Int32(0))
            _store_a_unit_lds(u_i, a_u0, fx.Int32(0))
        w0_init = [_fetch_w_panel(0, fx.Int32(0)), _fetch_w_panel(1, fx.Int32(0))]
        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)
        _put_w2(w0_init)
        _sched_barrier(0)

        # ---- Single Nested K-Loop (exact `SEG` segmented reduction order!) ----
        for seg_i in range(SEGS):
            for p in range_constexpr(PANELS):
                part[p].fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                buf_bit = _uniform(g_val & 1)
                cur_v4 = _uniform(buf_bit * HALF_V4)
                nxt_v4 = _uniform((1 - buf_bit) * HALF_V4)

                # Strict FIFO VMEM ordering:
                # 1. `sx_01` & `f_p0` FIRST (consumed at t=0 -> never waits on a_next!)
                # 2. `a_next_u0` SECOND (`8` VGPRs only — even for BM=64 via mid-group
                # split!)
                sx_01 = _fetch_sx_pair(g_val, 0)
                f_p0 = _fetch_f_pair(0, g_val)
                _sched_barrier(0)
                a_next_u0 = _fetch_a_unit(0, g_nxt)
                _sched_barrier(0)

                if const_expr(PPW == 1):
                    if const_expr(A_UPW == 2):

                        def _mid_a_swap(
                            a_u0=a_next_u0, nxt_v4=nxt_v4, g_val=g_val, g_nxt=g_nxt
                        ):
                            _store_a_unit_lds(0, a_u0, nxt_v4)
                            _sched_barrier(0)
                            sx_23 = _fetch_sx_pair(g_val, 2)
                            f_23 = _fetch_f_pair(0, g_val)
                            _sched_barrier(0)
                            a_u1 = _fetch_a_unit(1, g_nxt)
                            return a_u1, sx_23, f_23

                        w_nxt, a_next_last = _compute_pair_on_buf(
                            0,
                            cur_v4,
                            _get_w2(),
                            f_p0,
                            sx_01,
                            0,
                            g_nxt,
                            split_a_hook=_mid_a_swap,
                        )
                        _put_w2(w_nxt)
                        _store_a_unit_lds(1, a_next_last, nxt_v4)
                    else:
                        w_nxt, _ = _compute_pair_on_buf(
                            0, cur_v4, _get_w2(), f_p0, sx_01, 0, g_nxt
                        )
                        _put_w2(w_nxt)
                        _store_a_unit_lds(0, a_next_u0, nxt_v4)
                else:
                    w_p1, _ = _compute_pair_on_buf(
                        0, cur_v4, _get_w2(), f_p0, sx_01, 1, g_val
                    )
                    f_p1 = _fetch_f_pair(1, g_val)
                    _sched_barrier(0)
                    w_nxt, _ = _compute_pair_on_buf(
                        1, cur_v4, w_p1, f_p1, sx_01, 0, g_nxt
                    )
                    _put_w2(w_nxt)
                    _store_a_unit_lds(0, a_next_u0, nxt_v4)

                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for p in range_constexpr(PANELS):
                    for c in range_constexpr(CELLS_P):
                        total[p][c] = fx.Float32(total[p][c]) + fx.Float32(part[p][c])

        # ---- Direct `global_store_b128` BF16 SwiGLU Epilogue + Row Peaks ----
        res = total if const_expr(HAS_TOTAL) else part
        n_half_dw = fx.Int64(half_n >> 1)
        grid_n_i64 = fx.Int64(grid_n)

        for t in range_constexpr(TILES):
            _sched_barrier(0)
            r_in_wg = t * 16 + pos
            row = row0 + r_in_wg
            row_valid = row < m
            row_safe = row_valid.select(row, fx.Int32(0))
            scale = fx.Float32(xs[row_safe])
            row_peak = fx.Float32(0.0)

            for pp in range_constexpr(PPW):
                pg_idx = 2 * pp
                pu_idx = 2 * pp + 1
                col0 = (out_tile0 + wave * PPW + pp) * 16 + half * 8
                col0_dw = fx.Int64(col0 >> 1)
                t_ok = tile_oks[pp]
                words = []
                for e in range_constexpr(4):
                    g0 = fx.Float32(res[pg_idx][t * 8 + 2 * e])
                    g1 = fx.Float32(res[pg_idx][t * 8 + 2 * e + 1])
                    u0 = fx.Float32(res[pu_idx][t * 8 + 2 * e])
                    u1 = fx.Float32(res[pu_idx][t * 8 + 2 * e + 1])
                    if const_expr(not HAS_TOTAL):
                        g0 = fx.Float32(0.0) + g0
                        g1 = fx.Float32(0.0) + g1
                        u0 = fx.Float32(0.0) + u0
                        u1 = fx.Float32(0.0) + u1
                    h0_raw, h0_f32 = _swiglu_bf16(g0, u0, scale, single_round)
                    h1_raw, h1_f32 = _swiglu_bf16(g1, u1, scale, single_round)
                    p_loc = _maxnum(_fabs(h0_f32), _fabs(h1_f32))
                    row_peak = _maxnum(row_peak, t_ok.select(p_loc, fx.Float32(0.0)))
                    words.append(_bf16_pair_raw(h0_raw, h1_raw))

                def _do_store(row=row, words=words, col0_dw=col0_dw):
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        hp + (fx.Int64(row) * n_half_dw + col0_dw),
                    )

                _if_then(row_valid & t_ok, _do_store)

            peer = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = _maxnum(row_peak, peer)

            def _store_pk(r_in_wg=r_in_wg, row_peak=row_peak):
                fx.ptr_store(
                    row_peak.bitcast(fx.Int32),
                    lds_i32 + (r_in_wg * WAVES + wave),
                )

            _if_then(half == 0, _store_pk)

        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)

        def _reduce_peaks():
            for r_pass in range_constexpr((BM + 31) // 32):
                lr = lane + r_pass * 32

                def _do_lr(lr=lr):
                    out_row = row0 + lr

                    def _do_row(out_row=out_row, lr=lr):
                        base_idx = lr * WAVES
                        p_val = fx.Int32(
                            fx.ptr_load(lds_i32 + base_idx, result_type=fx.Int32)
                        ).bitcast(fx.Float32)
                        for w_i in range_constexpr(1, WAVES):
                            other = fx.Int32(
                                fx.ptr_load(
                                    lds_i32 + (base_idx + w_i), result_type=fx.Int32
                                )
                            ).bitcast(fx.Float32)
                            p_val = _maxnum(p_val, other)
                        fx.ptr_store(
                            p_val,
                            peak_p
                            + (fx.Int64(out_row) * grid_n_i64 + fx.Int64(n_block)),
                        )

                    _if_then(out_row < m, _do_row)

                if const_expr((r_pass + 1) * 32 <= BM):
                    _do_lr()
                else:
                    _if_then(lr < BM, _do_lr)

        _if_then(wave == 0, _reduce_peaks)

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        pw: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        half_n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, pw, h_out, peaks, m, half_n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n,), block=(THREADS,), stream=stream
        )

    if cfg.wpe is not None:
        launch.compile_hints = {"waves_per_eu": cfg.wpe}
    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Design 2A: `alds_f32f` — Pre-Split `qp` + A-LDS + 2,176B FP32-Factor Panel
#            + Cross-Chain VOPD Dual-Issue Ping-Pong (VALU=159, -40% vs INC!)
# ---------------------------------------------------------------------------


@functools.cache
def _build_gu_v6_alds_f32f(
    K: int,
    cfg: LargeMGUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """Design 2A pure-FlyDSL RDNA4 kernel (`0` spills, `0` `permlane16`, `0`
    `v_cvt_f16`,
    `0` `v_mul_f32`, `VALU=159` on `64x128` / `154` on `32x128` vs incumbent `266`!).

    Consumes pre-split `qp = split_act_planes(qx)` (eliminating inline `_nibbles`
    VALU redundancy across all N-blocks) and 128B-aligned `2,176`B panels containing
    pre-scaled FP32 `(ws * 2^-46, off * 2^46)` broadcast directly via L1-cached
    `buffer_load_b128`. Chains `(t, p)` run in a cross-chain software pipeline so
    `acc << 4` pairs with `prev_sx * z + prev_dot` (`v_dual_fmac :: v_dual_lshlrev`)
    and `c0 - acc` pairs with `d * prev_val + part` (`v_dual_sub :: v_dual_fmac`).
    """
    G = K // GROUP
    assert G >= 1
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    TILES = cfg.tiles_m
    assert cfg.pairs_per_wave == 1
    BM = TILES * 16
    BN_OUT_TILES = 8
    WAVES = 8
    THREADS = 256
    A_CHUNKS = TILES  # 4 for 64x128, 2 for 32x128 (512B/chunk from `qp`)

    HALF_V4 = TILES * 256
    PEAK_DW = BM * WAVES
    LDS_V4 = max(2 * HALF_V4, (PEAK_DW + 3) // 4)
    PANEL_STRIDE = G * _GROUP_BYTES_F32

    sr_tag = "sr1" if single_round else "sr0"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_gu_v6_{cfg.name}_k{K}_{sr_tag}{bar_tag}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        pw: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        half_n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, pwp = _buffers(qp, sx, pw)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()

        pid = _uniform(fx.block_idx.x)
        if const_expr(cfg.group_n == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * cfg.group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * cfg.group_n)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n < cfg.group_n).select(rem_n, fx.Int32(cfg.group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        row0 = _uniform(m_block * BM)
        out_tile0 = _uniform(n_block * BN_OUT_TILES)
        half_tiles16 = _uniform(half_n >> 4)
        last_mt = _uniform(((m + 15) >> 4) - 1)
        m_tile0 = _uniform(m_block * TILES)

        def _clamp_mt(mt):
            return _uniform((mt < last_mt).select(mt, last_mt))

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        a_qp_base = []
        a_lds_off = []
        for ci in range_constexpr(A_CHUNKS):
            u = _uniform(wave * A_CHUNKS + ci)
            u_t = _uniform(u >> 3)
            u_c8 = _uniform(u & 7)
            a_qp_base.append(
                _uniform(_clamp_mt(m_tile0 + u_t) * (G * 4096) + u_c8 * 512)
            )
            a_lds_off.append(_uniform(u_t * 256 + u_c8 * 32))

        raw_ot = _uniform(out_tile0 + wave)
        tile_ok = raw_ot < half_tiles16
        safe_ot = _uniform(tile_ok.select(raw_ot, fx.Int32(0)))
        if const_expr(_mutant == "swap_gate_up"):
            g_panel = _uniform(safe_ot * 2 + 1)
            u_panel = _uniform(safe_ot * 2 + 0)
        else:
            g_panel = _uniform(safe_ot * 2 + 0)
            u_panel = _uniform(safe_ot * 2 + 1)
        wb = [_uniform(g_panel * PANEL_STRIDE), _uniform(u_panel * PANEL_STRIDE)]

        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        def _fetch_a1(g_val, ci: int):
            return _load(
                qpp, lane << 4, width=4, soffset=_uniform(a_qp_base[ci] + g_val * 4096)
            )

        def _store_a1(val, buf_v4, ci: int):
            fx.ptr_store(
                val, lds_i32 + ((_uniform(buf_v4 + a_lds_off[ci]) + lane) << 2)
            )

        def _fetch_w(p_idx: int, g_val):
            voff16 = lane << 4
            so = _uniform(wb[p_idx] + g_val * _GROUP_BYTES_F32 + 128)
            return [
                _load(pwp, voff16, width=4, soffset=_uniform(so + c * 512))
                for c in range_constexpr(4)
            ]

        def _fetch_dz(g_val):
            # Keep +16/+64/+80 in SGPR soffset (0 extra VGPRs!)
            voff_d0 = (lane >> 4) << 5
            gb = _uniform(g_val * _GROUP_BYTES_F32)
            d_list, z_list = [], []
            for p_idx in range_constexpr(2):
                so = _uniform(wb[p_idx] + gb)
                dv0 = _load_f32v4(pwp, voff_d0, soffset=so)
                dv1 = _load_f32v4(pwp, voff_d0, soffset=_uniform(so + 16))
                zv0 = _load_f32v4(pwp, voff_d0, soffset=_uniform(so + 64))
                zv1 = _load_f32v4(pwp, voff_d0, soffset=_uniform(so + 80))
                d_list.append(
                    [
                        fx.Float32(dv0[0]),
                        fx.Float32(dv0[1]),
                        fx.Float32(dv0[2]),
                        fx.Float32(dv0[3]),
                        fx.Float32(dv1[0]),
                        fx.Float32(dv1[1]),
                        fx.Float32(dv1[2]),
                        fx.Float32(dv1[3]),
                    ]
                )
                z_list.append(
                    [
                        fx.Float32(zv0[0]),
                        fx.Float32(zv0[1]),
                        fx.Float32(zv0[2]),
                        fx.Float32(zv0[3]),
                        fx.Float32(zv1[0]),
                        fx.Float32(zv1[1]),
                        fx.Float32(zv1[2]),
                        fx.Float32(zv1[3]),
                    ]
                )
            return d_list, z_list

        def _fetch_sx1(g_val, t: int):
            return _load(
                sp,
                _clamp_m(row0 + t * 16 + (lane & 15)) * (G * 4),
                width=1,
                soffset=_uniform(g_val * 4),
            )

        CELLS_P = TILES * 8
        part = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)]
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)
            ]
            for p_idx in range_constexpr(2):
                total[p_idx].fill(0)

        w_reg = [
            [fx.make_rmem_tensor(4, fx.Int32) for _ in range_constexpr(4)]
            for _ in range_constexpr(2)
        ]

        def _put_w2(w0, w1):
            for c in range_constexpr(4):
                for j in range_constexpr(4):
                    w_reg[0][c][j] = w0[c][j]
                    w_reg[1][c][j] = w1[c][j]

        def _get_w2():
            return [
                [
                    fx.Vector.from_elements(
                        [fx.Int32(w_reg[p_loc][c][j]) for j in range_constexpr(4)],
                        fx.Int32,
                    )
                    for c in range_constexpr(4)
                ]
                for p_loc in range_constexpr(2)
            ]

        # Prologue: stage A[0] into buf 0, prefetch W[0]
        for ci in range_constexpr(A_CHUNKS):
            _store_a1(_fetch_a1(fx.Int32(0), ci), fx.Int32(0), ci)
        w0i = _fetch_w(0, fx.Int32(0))
        w1i = _fetch_w(1, fx.Int32(0))
        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)
        _put_w2(w0i, w1i)
        _sched_barrier(0)

        for seg_i in range(SEGS):
            for p_idx in range_constexpr(2):
                part[p_idx].fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                bb = _uniform(g_val & 1)
                cur_v4 = _uniform(bb * HALF_V4)
                nxt_v4 = _uniform((1 - bb) * HALF_V4)

                d, z = _fetch_dz(g_val)
                sx_cur = _fetch_sx1(g_val, 0)
                _sched_barrier(0)

                w = _get_w2()
                wn = [None, None]
                prev_dot = None
                prev_p = 0
                prev_t = 0
                prev_sx = None
                ah = None
                al = None
                a_pf = None

                for k in range_constexpr(2 * TILES):
                    t = k // 2
                    p = k % 2
                    bhi = cur_v4 + t * 256 + lane
                    blo = bhi + 128
                    if const_expr(p == 0):
                        ah = [
                            _lds_load_v4(lds_i32, bhi + c * 32)
                            for c in range_constexpr(4)
                        ]
                    wp = w[p]
                    acc = _wmma_iu4_init(
                        [fx.Int32(wp[0][0]), fx.Int32(wp[0][1])],
                        [fx.Int32(ah[0][0]), fx.Int32(ah[0][1])],
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[0][2]), fx.Int32(wp[0][3])],
                        [fx.Int32(ah[0][2]), fx.Int32(ah[0][3])],
                        acc,
                        True,
                    )
                    for c in range_constexpr(1, 4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[c][0]), fx.Int32(wp[c][1])],
                            [fx.Int32(ah[c][0]), fx.Int32(ah[c][1])],
                            acc,
                            True,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[c][2]), fx.Int32(wp[c][3])],
                            [fx.Int32(ah[c][2]), fx.Int32(ah[c][3])],
                            acc,
                            True,
                        )
                    if const_expr(p == 0):
                        al = [
                            _lds_load_v4(lds_i32, blo + c * 32)
                            for c in range_constexpr(4)
                        ]

                    _sched_barrier(0)
                    if const_expr(p == 1):
                        # ah(16 VGPRs) is DEAD here! Issue a_pf(t) (and wn[0] on last
                        # tile)
                        # into ah's freed VGPRs -> 0 peak VGPR increase, 0 spills!
                        a_pf = _fetch_a1(g_nxt, t)
                        if const_expr(t == TILES - 1):
                            wn[0] = _fetch_w(0, g_nxt)
                        _sched_barrier(0)
                    sh_el = [None] * 8
                    prev_val = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                        if const_expr(k > 0):
                            if const_expr(_mutant == "drop_offset"):
                                prev_val[i] = prev_dot[i]
                            else:
                                prev_val[i] = _fma(prev_sx, z[prev_p][i], prev_dot[i])
                    sh = llvm.mlir_undef(v8)
                    for i in range_constexpr(8):
                        sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                    acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                    _sched_barrier(0)

                    for c in range_constexpr(4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[c][0]), fx.Int32(wp[c][1])],
                            [fx.Int32(al[c][0]), fx.Int32(al[c][1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[c][2]), fx.Int32(wp[c][3])],
                            [fx.Int32(al[c][2]), fx.Int32(al[c][3])],
                            acc,
                            False,
                        )

                    if const_expr(t == TILES - 1 and p == 1):
                        _sched_barrier(0)
                        wn[1] = _fetch_w(1, g_nxt)

                    _sched_barrier(0)
                    cur_dot = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                        if const_expr(k > 0):
                            part[prev_p][prev_t * 8 + i] = _fma(
                                d[prev_p][i], prev_val[i], part[prev_p][prev_t * 8 + i]
                            )
                    _sched_barrier(0)

                    prev_dot = cur_dot
                    prev_p = p
                    prev_t = t
                    if const_expr(p == 0):
                        prev_sx = fx.Int32(sx_cur).to(fx.Float32)
                    if const_expr(p == 1 and t + 1 < TILES):
                        # Issue sx_cur(t+1) BEFORE store_a1(t) -> store waits on
                        # loadcnt(1), NEVER 0!
                        sx_cur = _fetch_sx1(g_val, t + 1)
                        _sched_barrier(0)
                        _store_a1(a_pf, nxt_v4, t)
                        _sched_barrier(0)

                for i in range_constexpr(8):
                    pv = (
                        prev_dot[i]
                        if const_expr(_mutant == "drop_offset")
                        else _fma(prev_sx, z[prev_p][i], prev_dot[i])
                    )
                    part[prev_p][prev_t * 8 + i] = _fma(
                        d[prev_p][i], pv, part[prev_p][prev_t * 8 + i]
                    )

                _put_w2(wn[0], wn[1])
                _store_a1(a_pf, nxt_v4, A_CHUNKS - 1)
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(2):
                    for c in range_constexpr(CELLS_P):
                        total[p_idx][c] = fx.Float32(total[p_idx][c]) + fx.Float32(
                            part[p_idx][c]
                        )

        # ---- Direct `global_store_b128` BF16 SwiGLU Epilogue + Row Peaks ----
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_half_dw = fx.Int64(half_n >> 1)
        grid_n_i64 = fx.Int64(grid_n)
        col0 = (out_tile0 + wave) * 16 + ep_half * 8
        col0_dw = fx.Int64(col0 >> 1)

        for t in range_constexpr(TILES):
            _sched_barrier(0)
            r_in_wg = t * 16 + ep_pos
            row = row0 + r_in_wg
            row_valid = row < m
            row_safe = row_valid.select(row, fx.Int32(0))
            scale = fx.Float32(xs[row_safe])
            row_peak = fx.Float32(0.0)
            words = []
            for e in range_constexpr(4):
                g0 = fx.Float32(res[0][t * 8 + 2 * e])
                g1 = fx.Float32(res[0][t * 8 + 2 * e + 1])
                u0 = fx.Float32(res[1][t * 8 + 2 * e])
                u1 = fx.Float32(res[1][t * 8 + 2 * e + 1])
                if const_expr(not HAS_TOTAL):
                    g0 = fx.Float32(0.0) + g0
                    g1 = fx.Float32(0.0) + g1
                    u0 = fx.Float32(0.0) + u0
                    u1 = fx.Float32(0.0) + u1
                h0_raw, h0_f32 = _swiglu_bf16(g0, u0, scale, single_round)
                h1_raw, h1_f32 = _swiglu_bf16(g1, u1, scale, single_round)
                p_loc = _maxnum(_fabs(h0_f32), _fabs(h1_f32))
                row_peak = _maxnum(row_peak, tile_ok.select(p_loc, fx.Float32(0.0)))
                words.append(_bf16_pair_raw(h0_raw, h1_raw))

            def _do_store(row=row, words=words):
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    hp + (fx.Int64(row) * n_half_dw + col0_dw),
                )

            _if_then(row_valid & tile_ok, _do_store)

            peer = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = _maxnum(row_peak, peer)

            def _store_pk(r_in_wg=r_in_wg, row_peak=row_peak):
                fx.ptr_store(
                    row_peak.bitcast(fx.Int32), lds_i32 + (r_in_wg * WAVES + wave)
                )

            _if_then(ep_half == 0, _store_pk)

        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)

        def _reduce_peaks():
            for r_pass in range_constexpr((BM + 31) // 32):
                lr = ep_lane + r_pass * 32

                def _do_lr(lr=lr):
                    out_row = row0 + lr

                    def _do_row(out_row=out_row, lr=lr):
                        base_idx = lr * WAVES
                        p_val = fx.Int32(
                            fx.ptr_load(lds_i32 + base_idx, result_type=fx.Int32)
                        ).bitcast(fx.Float32)
                        for w_i in range_constexpr(1, WAVES):
                            other = fx.Int32(
                                fx.ptr_load(
                                    lds_i32 + (base_idx + w_i), result_type=fx.Int32
                                )
                            ).bitcast(fx.Float32)
                            p_val = _maxnum(p_val, other)
                        fx.ptr_store(
                            p_val,
                            peak_p
                            + (fx.Int64(out_row) * grid_n_i64 + fx.Int64(n_block)),
                        )

                    _if_then(out_row < m, _do_row)

                if const_expr((r_pass + 1) * 32 <= BM):
                    _do_lr()
                else:
                    _if_then(lr < BM, _do_lr)

        _if_then(wave == 0, _reduce_peaks)

    @flyc.jit
    def launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        pw: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        half_n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx, pw, h_out, peaks, m, half_n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n,), block=(THREADS,), stream=stream
        )

    if cfg.wpe is not None:
        launch.compile_hints = {"waves_per_eu": cfg.wpe}
    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Design 2B: `blds_zig` — ZERO Weight Repacking, ZERO Extra VRAM, B-LDS
#            + Zig-Zag `(r, p)` Reuse + `permlane16` + Cross-Chain VOPD!
# ---------------------------------------------------------------------------


@functools.cache
def _build_gu_v6_blds_zig(
    K: int,
    cfg: LargeMGUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """Design 2B pure-FlyDSL RDNA4 kernel (`0` weight repacking, `0` extra VRAM,
    `0` spills, `VALU=198` vs incumbent `266` `-25.6%`, `LDS=24`, `SUM=266`!).

    Drop-in replacement for incumbent `bl_iu4_128x64_w2x4_gn8` consuming raw
    `int4_rdna4.pack()` `(qw, ws, off)` and `qp = split_act_planes(qx)`:
    - Zig-zag `(r, p)` chain schedule
      `(0,0)->(0,1)->(1,1)->(1,0)->(2,0)->(2,1)->(3,1)->(3,0)`
      reuses register-resident weight panel `bv` across consecutive `r`-tiles
      (cutting LDS reads without increasing VGPRs or VMEM!).
    - Overlaps `a_lo(r)` with Plane 0 WMMAs and `a_hi(r+1)` with Plane 1 WMMAs!
    - Cross-chain `VOPD` ping-pong (`v_dual_fmac :: v_dual_lshlrev`,
      `v_dual_sub :: v_dual_fmac`) with hoisted `2^-46` segment scaling!
    """
    G = K // GROUP
    assert G >= 1
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    waves_m = cfg.waves_m
    waves_n = cfg.waves_n
    TM = cfg.tiles_m
    assert (
        waves_m in (2, 4) and waves_n == 4 and TM in (2, 4) and cfg.pairs_per_wave == 1
    )
    WAVES = waves_m * waves_n
    THREADS = WAVES * 32
    BM = cfg.bm  # 128
    BN_OUT = cfg.bn_out  # 64
    BN_OUT_TILES = BN_OUT // 16  # 4
    BN_OUT_STRIPS = BN_OUT // 32  # 2
    B_PER_WAVE = (BN_OUT_STRIPS * 16) // WAVES  # 2 for w4x4, 4 for w2x4
    assert B_PER_WAVE == TM
    STAGE_DW = BN_OUT_TILES * 1024  # 4096 dwords = 16 KiB / half -> 32 KiB
    LDS_DW = 2 * STAGE_DW

    sr_tag = "sr1" if single_round else "sr0"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_gu_v6_{cfg.name}_k{K}_{sr_tag}{bar_tag}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, wp, fp, zp = _buffers(qp, sx, qw, ws, off)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()
        wm = _uniform(wave // waves_n)
        wn = _uniform(wave % waves_n)

        pid = _uniform(fx.block_idx.x)
        if const_expr(cfg.group_n == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * cfg.group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * cfg.group_n)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n < cfg.group_n).select(rem_n, fx.Int32(cfg.group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        row0 = _uniform(m_block * BM)
        out_tile0 = _uniform(n_block * BN_OUT_TILES)
        out_strip0 = _uniform(n_block * BN_OUT_STRIPS)
        half_n = _uniform(n >> 1)
        half_tiles16 = _uniform(n >> 5)
        half_strips32 = _uniform(n >> 6)
        last_mt = _uniform(((m + 15) >> 4) - 1)
        m_tile_base = _uniform(m_block * (waves_m * TM) + wm * TM)

        def _clamp_mt(mt):
            return _uniform((mt < last_mt).select(mt, last_mt))

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        def _clamp_st(s):
            return _uniform((s < half_strips32).select(s, fx.Int32(0)))

        qp_soffs = [
            _uniform(_clamp_mt(m_tile_base + r) * (G * 4096))
            for r in range_constexpr(TM)
        ]

        b_unit_soffs = []
        b_lds_v2 = []
        for c in range_constexpr(B_PER_WAVE):
            u = _uniform(wave * B_PER_WAVE + c)
            u_is_up = _uniform(u // (BN_OUT_STRIPS * 8))
            u_rem = _uniform(u % (BN_OUT_STRIPS * 8))
            u_strip = _uniform(u_rem // 8)
            u_b32 = _uniform(u_rem % 8)
            st_base = _clamp_st(out_strip0 + u_strip)
            if const_expr(_mutant == "swap_gate_up"):
                st_actual = _uniform(st_base + (1 - u_is_up) * half_strips32)
            else:
                st_actual = _uniform(st_base + u_is_up * half_strips32)
            b_unit_soffs.append(_uniform(st_actual * (K * 16) + u_b32 * 512))
            b_lds_v2.append(
                _uniform(((u_strip * 2) * 1024 + u_b32 * 128 + u_is_up * 64) >> 1)
            )

        raw_ot = _uniform(out_tile0 + wn)
        tile_ok = raw_ot < half_tiles16
        safe_ot = _uniform(tile_ok.select(raw_ot, fx.Int32(0)))
        gs = _uniform(safe_ot >> 1)
        sub16 = _uniform(safe_ot & 1)
        us = _uniform(gs + half_strips32)
        if const_expr(_mutant == "swap_gate_up"):
            f_byte_base = [
                _uniform(us * (G * 64) + sub16 * 32),
                _uniform(gs * (G * 64) + sub16 * 32),
            ]
        else:
            f_byte_base = [
                _uniform(gs * (G * 64) + sub16 * 32),
                _uniform(us * (G * 64) + sub16 * 32),
            ]

        b_rd_s = [_uniform((wn * 1024) >> 1), _uniform((wn * 1024 + 64) >> 1)]
        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v2i32 = fx.Vector.make_type(2, fx.Int32)
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        def _fetch_b1(g_val, ci: int):
            return _load(
                wp,
                lane << 4,
                width=4,
                soffset=_uniform(b_unit_soffs[ci] + g_val * 4096),
            )

        def _store_b1(v, buf_v2, ci: int):
            b_lane_v2 = ((lane >> 4) << 9) + (lane & 15)
            bp = (_uniform(buf_v2 + b_lds_v2[ci]) + b_lane_v2) << 1
            fx.ptr_store(
                fx.Vector.from_elements([fx.Int32(v[0]), fx.Int32(v[1])], fx.Int32),
                lds_i32 + bp,
            )
            fx.ptr_store(
                fx.Vector.from_elements([fx.Int32(v[2]), fx.Int32(v[3])], fx.Int32),
                lds_i32 + (bp + 32),
            )

        def _load_b_panel(cur_v2, p_idx: int):
            base = _uniform(cur_v2 + b_rd_s[p_idx]) + lane
            return [
                fx.ptr_load(lds_i32 + ((base + b32 * 64) << 1), result_type=v2i32)
                for b32 in range_constexpr(8)
            ]

        def _fetch_a_plane(g_val, r: int, plane: int):
            voff16 = lane << 4
            so = _uniform(qp_soffs[r] + g_val * 4096 + plane * 2048)
            return [
                _load(qpp, voff16, width=4, soffset=_uniform(so + c * 512))
                for c in range_constexpr(4)
            ]

        def _fetch_f_pl(p_idx: int, g_val):
            voff_f16 = (((lane >> 4) << 3) | (lane & 7)) << 1
            so = _uniform(f_byte_base[p_idx] + g_val * 64)
            return _load_u16_f32(fp, voff_f16, soffset=so), _load_u16_f32(
                zp, voff_f16, soffset=so
            )

        def _fetch_sx_r(g_val, r: int):
            return _load(
                sp,
                _clamp_m(row0 + (wm * TM + r) * 16 + (lane & 15)) * (G * 4),
                width=1,
                soffset=_uniform(g_val * 4),
            )

        CELLS = TM * 8
        part = [fx.make_rmem_tensor(CELLS, fx.Float32) for _ in range_constexpr(2)]
        if const_expr(HAS_TOTAL):
            total = [fx.make_rmem_tensor(CELLS, fx.Float32) for _ in range_constexpr(2)]
            for p_idx in range_constexpr(2):
                total[p_idx].fill(0)

        for ci in range_constexpr(B_PER_WAVE):
            _store_b1(_fetch_b1(fx.Int32(0), ci), fx.Int32(0), ci)
        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)
        _sched_barrier(0)

        ZIG = [(r, (r & 1) ^ s) for r in range(TM) for s in range(2)]

        for seg_i in range(SEGS):
            for p_idx in range_constexpr(2):
                part[p_idx].fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                bb = _uniform(g_val & 1)
                cur_v2 = _uniform(bb * (STAGE_DW >> 1))
                nxt_v2 = _uniform((1 - bb) * (STAGE_DW >> 1))

                f_raw = [_fetch_f_pl(p_idx, g_val) for p_idx in range_constexpr(2)]
                sx_cur = _fetch_sx_r(g_val, 0)
                a_hi = _fetch_a_plane(g_val, 0, 0)
                _sched_barrier(0)

                d_all = [
                    [_permlane16_bcast(f_raw[p_idx][0], i) for i in range_constexpr(8)]
                    for p_idx in range_constexpr(2)
                ]
                z_all = [
                    [_permlane16_bcast(f_raw[p_idx][1], i) for i in range_constexpr(8)]
                    for p_idx in range_constexpr(2)
                ]

                prev_dot = None
                prev_p = 0
                prev_r = 0
                prev_sx = None
                a_lo = None
                bv = None
                b_pf = None
                cur_b_p = -1

                for k in range_constexpr(TM * 2):
                    r, p = ZIG[k]
                    is_new_r = (k % 2) == 0
                    if const_expr(p != cur_b_p):
                        bv = _load_b_panel(cur_v2, p)
                        cur_b_p = p
                    _sched_barrier(0)

                    acc = _wmma_iu4_init(
                        [fx.Int32(bv[0][0]), fx.Int32(bv[0][1])],
                        [fx.Int32(a_hi[0][0]), fx.Int32(a_hi[0][1])],
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(bv[1][0]), fx.Int32(bv[1][1])],
                        [fx.Int32(a_hi[0][2]), fx.Int32(a_hi[0][3])],
                        acc,
                        True,
                    )
                    for c in range_constexpr(1, 4):
                        acc = _wmma_iu4(
                            [fx.Int32(bv[2 * c][0]), fx.Int32(bv[2 * c][1])],
                            [fx.Int32(a_hi[c][0]), fx.Int32(a_hi[c][1])],
                            acc,
                            True,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(bv[2 * c + 1][0]), fx.Int32(bv[2 * c + 1][1])],
                            [fx.Int32(a_hi[c][2]), fx.Int32(a_hi[c][3])],
                            acc,
                            True,
                        )

                    _sched_barrier(0)
                    if const_expr(is_new_r):
                        # Fetch a_lo(r) after Plane 0 WMMA -> overlaps shift+dual-fmac,
                        # saves 16 VGPRs!
                        a_lo = _fetch_a_plane(g_val, r, 1)
                        _sched_barrier(0)
                    else:
                        # a_hi(r) is DEAD here! Issue b_pf(r) into a_hi's freed VGPRs ->
                        # 0 peak increase!
                        b_pf = _fetch_b1(g_nxt, r)
                        _sched_barrier(0)
                    sh_el = [None] * 8
                    prev_val = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                        if const_expr(k > 0):
                            if const_expr(_mutant == "drop_offset"):
                                prev_val[i] = prev_dot[i]
                            else:
                                prev_val[i] = _fma(
                                    prev_sx, z_all[prev_p][i], prev_dot[i]
                                )
                    sh = llvm.mlir_undef(v8)
                    for i in range_constexpr(8):
                        sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                    acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                    _sched_barrier(0)

                    for c in range_constexpr(4):
                        acc = _wmma_iu4(
                            [fx.Int32(bv[2 * c][0]), fx.Int32(bv[2 * c][1])],
                            [fx.Int32(a_lo[c][0]), fx.Int32(a_lo[c][1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(bv[2 * c + 1][0]), fx.Int32(bv[2 * c + 1][1])],
                            [fx.Int32(a_lo[c][2]), fx.Int32(a_lo[c][3])],
                            acc,
                            False,
                        )

                    _sched_barrier(0)
                    if const_expr((not is_new_r) and r + 1 < TM):
                        # Both a_hi(r) and a_lo(r) are DEAD here -> a_hi(r+1) reuses
                        # their VGPRs!
                        a_hi = _fetch_a_plane(g_val, r + 1, 0)
                        _sched_barrier(0)
                    cur_dot = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                        if const_expr(k > 0):
                            part[prev_p][prev_r * 8 + i] = _fma(
                                d_all[prev_p][i],
                                prev_val[i],
                                part[prev_p][prev_r * 8 + i],
                            )
                    _sched_barrier(0)

                    prev_dot = cur_dot
                    prev_p = p
                    prev_r = r
                    if const_expr(is_new_r):
                        prev_sx = fx.Int32(sx_cur).to(fx.Float32) * fx.Float32(_POW2_46)
                    if const_expr((not is_new_r) and r + 1 < TM):
                        sx_cur = _fetch_sx_r(g_val, r + 1)
                    if const_expr(not is_new_r):
                        _sched_barrier(0)
                        _store_b1(b_pf, nxt_v2, r)

                for i in range_constexpr(8):
                    pv = (
                        prev_dot[i]
                        if const_expr(_mutant == "drop_offset")
                        else _fma(prev_sx, z_all[prev_p][i], prev_dot[i])
                    )
                    part[prev_p][prev_r * 8 + i] = _fma(
                        d_all[prev_p][i], pv, part[prev_p][prev_r * 8 + i]
                    )

                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(2):
                    for c in range_constexpr(CELLS):
                        total[p_idx][c] = _fma(
                            part[p_idx][c], fx.Float32(_POW2_M46), total[p_idx][c]
                        )

        # ---- Direct `global_store_b128` BF16 SwiGLU Epilogue + Row Peaks ----
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        BM_WAVE = 16 * TM
        n_half_dw = fx.Int64(half_n >> 1)
        grid_n_i64 = fx.Int64(grid_n)
        col0 = (out_tile0 + wn) * 16 + ep_half * 8
        col0_dw = fx.Int64(col0 >> 1)
        wm_peak_off = wm * (BM_WAVE * waves_n)

        for r in range_constexpr(TM):
            _sched_barrier(0)
            r_in_wave = r * 16 + ep_pos
            row = row0 + wm * BM_WAVE + r_in_wave
            row_valid = row < m
            row_safe = row_valid.select(row, fx.Int32(0))
            scale = fx.Float32(xs[row_safe])
            row_peak = fx.Float32(0.0)
            words = []
            for e in range_constexpr(4):
                g0 = fx.Float32(res[0][r * 8 + 2 * e])
                g1 = fx.Float32(res[0][r * 8 + 2 * e + 1])
                u0 = fx.Float32(res[1][r * 8 + 2 * e])
                u1 = fx.Float32(res[1][r * 8 + 2 * e + 1])
                if const_expr(not HAS_TOTAL):
                    # Unscale 2^+46 once when SEGS == 1!
                    g0 = g0 * fx.Float32(_POW2_M46)
                    g1 = g1 * fx.Float32(_POW2_M46)
                    u0 = u0 * fx.Float32(_POW2_M46)
                    u1 = u1 * fx.Float32(_POW2_M46)
                h0_raw, h0_f32 = _swiglu_bf16(g0, u0, scale, single_round)
                h1_raw, h1_f32 = _swiglu_bf16(g1, u1, scale, single_round)
                p_loc = _maxnum(_fabs(h0_f32), _fabs(h1_f32))
                row_peak = _maxnum(row_peak, tile_ok.select(p_loc, fx.Float32(0.0)))
                words.append(_bf16_pair_raw(h0_raw, h1_raw))

            def _do_store(row=row, words=words):
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    hp + (fx.Int64(row) * n_half_dw + col0_dw),
                )

            _if_then(row_valid & tile_ok, _do_store)

            peer = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = _maxnum(row_peak, peer)

            def _store_pk(r_in_wave=r_in_wave, row_peak=row_peak):
                fx.ptr_store(
                    row_peak.bitcast(fx.Int32),
                    lds_i32 + (wm_peak_off + r_in_wave * waves_n + wn),
                )

            _if_then(ep_half == 0, _store_pk)

        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)

        def _reduce_peaks():
            for r_pass in range_constexpr(BM // 32):
                lr = ep_lane + r_pass * 32
                out_row = row0 + lr

                def _do_row(out_row=out_row, lr=lr):
                    base_idx = lr * waves_n
                    p_val = fx.Int32(
                        fx.ptr_load(lds_i32 + base_idx, result_type=fx.Int32)
                    ).bitcast(fx.Float32)
                    for w_i in range_constexpr(1, waves_n):
                        other = fx.Int32(
                            fx.ptr_load(
                                lds_i32 + (base_idx + w_i), result_type=fx.Int32
                            )
                        ).bitcast(fx.Float32)
                        p_val = _maxnum(p_val, other)
                    fx.ptr_store(
                        p_val,
                        peak_p + (fx.Int64(out_row) * grid_n_i64 + fx.Int64(n_block)),
                    )

                _if_then(out_row < m, _do_row)

        _if_then(wave == 0, _reduce_peaks)

    @flyc.jit
    def launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n,), block=(THREADS,), stream=stream
        )

    if cfg.wpe is not None:
        launch.compile_hints = {"waves_per_eu": cfg.wpe}
    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Design 2A-NODUP: ZERO Weight Duplication `alds_nodup` (Gate+Up SwiGLU &
#                  Standalone Linear W4A8 for `down`, `qkv`, `o`)
# ---------------------------------------------------------------------------


@functools.cache
def _build_gu_v6_alds_nodup(
    K: int,
    cfg: LargeMGUConfig,
    single_round: bool = False,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """Zero-duplication fused gate+up+SwiGLU (`VALU=156`, `0` spills, `0 B` `qw` dup!).

    Reads UNTOUCHED `int4_rdna4.pack()` `qw` via 100%-coalesced 256-byte
    `buffer_load_b64` + tiny 128B-aligned FP32 factor sidecar (`412 MiB` TP1 /
    `206 MiB` TP2 vs `+7.17 GiB` full weight copy!), keeping the exact
    `VALU=156` cross-chain `VOPD` dual-issue inner loop (`diff_bytes == 0`!).
    """
    G = K // GROUP
    assert G >= 1
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    TILES = cfg.tiles_m
    assert cfg.pairs_per_wave == 1
    BM = TILES * 16
    BN_OUT_TILES = 8
    WAVES = 8
    THREADS = 256
    A_CHUNKS = TILES

    HALF_V4 = TILES * 256
    PEAK_DW = BM * WAVES
    LDS_V4 = max(2 * HALF_V4, (PEAK_DW + 3) // 4)

    sr_tag = "sr1" if single_round else "sr0"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_gu_v6_{cfg.name}_k{K}_{sr_tag}{bar_tag}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        half_n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, qwp, fp = _buffers(qp, sx, qw, fac)
        hp = fx.get_iter(h_out)
        peak_p = fx.get_iter(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()

        pid = _uniform(fx.block_idx.x)
        if const_expr(cfg.group_n == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * cfg.group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * cfg.group_n)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n < cfg.group_n).select(rem_n, fx.Int32(cfg.group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        row0 = _uniform(m_block * BM)
        out_tile0 = _uniform(n_block * BN_OUT_TILES)
        half_tiles16 = _uniform(half_n >> 4)
        half_strips32 = _uniform(half_n >> 5)
        last_mt = _uniform(((m + 15) >> 4) - 1)
        m_tile0 = _uniform(m_block * TILES)

        def _clamp_mt(mt):
            return _uniform((mt < last_mt).select(mt, last_mt))

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        a_qp_base = []
        a_lds_off = []
        for ci in range_constexpr(A_CHUNKS):
            u = _uniform(wave * A_CHUNKS + ci)
            u_t = _uniform(u >> 3)
            u_c8 = _uniform(u & 7)
            a_qp_base.append(
                _uniform(_clamp_mt(m_tile0 + u_t) * (G * 4096) + u_c8 * 512)
            )
            a_lds_off.append(_uniform(u_t * 256 + u_c8 * 32))

        raw_ot = _uniform(out_tile0 + wave)
        tile_ok = raw_ot < half_tiles16
        safe_ot = _uniform(tile_ok.select(raw_ot, fx.Int32(0)))
        gs = _uniform(safe_ot >> 1)
        sub16 = _uniform(safe_ot & 1)
        us = _uniform(gs + half_strips32)
        if const_expr(_mutant == "swap_gate_up"):
            wb = [
                _uniform(us * (G * 4096) + sub16 * 256),
                _uniform(gs * (G * 4096) + sub16 * 256),
            ]
            fb = [
                _uniform(us * (G * 256) + sub16 * 128),
                _uniform(gs * (G * 256) + sub16 * 128),
            ]
        else:
            wb = [
                _uniform(gs * (G * 4096) + sub16 * 256),
                _uniform(us * (G * 4096) + sub16 * 256),
            ]
            fb = [
                _uniform(gs * (G * 256) + sub16 * 128),
                _uniform(us * (G * 256) + sub16 * 128),
            ]

        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        def _fetch_a1(g_val, ci: int):
            return _load(
                qpp, lane << 4, width=4, soffset=_uniform(a_qp_base[ci] + g_val * 4096)
            )

        def _store_a1(val, buf_v4, ci: int):
            fx.ptr_store(
                val, lds_i32 + ((_uniform(buf_v4 + a_lds_off[ci]) + lane) << 2)
            )

        def _fetch_w(p_idx: int, g_val):
            voff_w = (((lane & 15) << 1) | (lane >> 4)) << 3
            so0 = _uniform(wb[p_idx] + g_val * 4096)
            return [
                _load(qwp, voff_w, width=2, soffset=_uniform(so0 + b32 * 512))
                for b32 in range_constexpr(8)
            ]

        def _fetch_dz(g_val):
            voff_d0 = (lane >> 4) << 5
            gb = _uniform(g_val * 256)
            d_list, z_list = [], []
            for p_idx in range_constexpr(2):
                so = _uniform(fb[p_idx] + gb)
                dv0 = _load_f32v4(fp, voff_d0, soffset=so)
                dv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 16))
                zv0 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 64))
                zv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 80))
                d_list.append(
                    [
                        fx.Float32(dv0[0]),
                        fx.Float32(dv0[1]),
                        fx.Float32(dv0[2]),
                        fx.Float32(dv0[3]),
                        fx.Float32(dv1[0]),
                        fx.Float32(dv1[1]),
                        fx.Float32(dv1[2]),
                        fx.Float32(dv1[3]),
                    ]
                )
                z_list.append(
                    [
                        fx.Float32(zv0[0]),
                        fx.Float32(zv0[1]),
                        fx.Float32(zv0[2]),
                        fx.Float32(zv0[3]),
                        fx.Float32(zv1[0]),
                        fx.Float32(zv1[1]),
                        fx.Float32(zv1[2]),
                        fx.Float32(zv1[3]),
                    ]
                )
            return d_list, z_list

        def _fetch_sx1(g_val, t: int):
            return _load(
                sp,
                _clamp_m(row0 + t * 16 + (lane & 15)) * (G * 4),
                width=1,
                soffset=_uniform(g_val * 4),
            )

        CELLS_P = TILES * 8
        part = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)]
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)
            ]
            for p_idx in range_constexpr(2):
                total[p_idx].fill(0)

        w_reg = [
            [fx.make_rmem_tensor(2, fx.Int32) for _ in range_constexpr(8)]
            for _ in range_constexpr(2)
        ]

        def _put_w2(w0, w1):
            for b in range_constexpr(8):
                for j in range_constexpr(2):
                    w_reg[0][b][j] = w0[b][j]
                    w_reg[1][b][j] = w1[b][j]

        def _get_w2():
            return [
                [
                    fx.Vector.from_elements(
                        [fx.Int32(w_reg[p_loc][b][0]), fx.Int32(w_reg[p_loc][b][1])],
                        fx.Int32,
                    )
                    for b in range_constexpr(8)
                ]
                for p_loc in range_constexpr(2)
            ]

        for ci in range_constexpr(A_CHUNKS):
            _store_a1(_fetch_a1(fx.Int32(0), ci), fx.Int32(0), ci)
        w0i = _fetch_w(0, fx.Int32(0))
        w1i = _fetch_w(1, fx.Int32(0))
        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)
        _put_w2(w0i, w1i)
        _sched_barrier(0)

        for seg_i in range(SEGS):
            for p_idx in range_constexpr(2):
                part[p_idx].fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                bb = _uniform(g_val & 1)
                cur_v4 = _uniform(bb * HALF_V4)
                nxt_v4 = _uniform((1 - bb) * HALF_V4)

                d, z = _fetch_dz(g_val)
                sx_cur = _fetch_sx1(g_val, 0)
                _sched_barrier(0)

                w = _get_w2()
                wn = [None, None]
                prev_dot = None
                prev_p = 0
                prev_t = 0
                prev_sx = None
                ah = None
                al = None
                a_pf = None

                for k in range_constexpr(2 * TILES):
                    t = k // 2
                    p = k % 2
                    bhi = cur_v4 + t * 256 + lane
                    blo = bhi + 128
                    if const_expr(p == 0):
                        ah = [
                            _lds_load_v4(lds_i32, bhi + c * 32)
                            for c in range_constexpr(4)
                        ]
                    wp = w[p]
                    acc = _wmma_iu4_init(
                        [fx.Int32(wp[0][0]), fx.Int32(wp[0][1])],
                        [fx.Int32(ah[0][0]), fx.Int32(ah[0][1])],
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[1][0]), fx.Int32(wp[1][1])],
                        [fx.Int32(ah[0][2]), fx.Int32(ah[0][3])],
                        acc,
                        True,
                    )
                    for c in range_constexpr(1, 4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(ah[c][0]), fx.Int32(ah[c][1])],
                            acc,
                            True,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(ah[c][2]), fx.Int32(ah[c][3])],
                            acc,
                            True,
                        )
                    if const_expr(p == 0):
                        al = [
                            _lds_load_v4(lds_i32, blo + c * 32)
                            for c in range_constexpr(4)
                        ]

                    _sched_barrier(0)
                    if const_expr(p == 1):
                        a_pf = _fetch_a1(g_nxt, t)
                        if const_expr(t == TILES - 1):
                            wn[0] = _fetch_w(0, g_nxt)
                        _sched_barrier(0)
                    sh_el = [None] * 8
                    prev_val = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                        if const_expr(k > 0):
                            if const_expr(_mutant == "drop_offset"):
                                prev_val[i] = prev_dot[i]
                            else:
                                prev_val[i] = _fma(prev_sx, z[prev_p][i], prev_dot[i])
                    sh = llvm.mlir_undef(v8)
                    for i in range_constexpr(8):
                        sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                    acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                    _sched_barrier(0)

                    for c in range_constexpr(4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(al[c][0]), fx.Int32(al[c][1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(al[c][2]), fx.Int32(al[c][3])],
                            acc,
                            False,
                        )

                    if const_expr(t == TILES - 1 and p == 1):
                        _sched_barrier(0)
                        wn[1] = _fetch_w(1, g_nxt)

                    _sched_barrier(0)
                    cur_dot = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                        if const_expr(k > 0):
                            part[prev_p][prev_t * 8 + i] = _fma(
                                d[prev_p][i], prev_val[i], part[prev_p][prev_t * 8 + i]
                            )
                    _sched_barrier(0)

                    prev_dot = cur_dot
                    prev_p = p
                    prev_t = t
                    if const_expr(p == 0):
                        prev_sx = fx.Int32(sx_cur).to(fx.Float32)
                    if const_expr(p == 1 and t + 1 < TILES):
                        sx_cur = _fetch_sx1(g_val, t + 1)
                        _sched_barrier(0)
                        _store_a1(a_pf, nxt_v4, t)
                        _sched_barrier(0)

                for i in range_constexpr(8):
                    pv = (
                        prev_dot[i]
                        if const_expr(_mutant == "drop_offset")
                        else _fma(prev_sx, z[prev_p][i], prev_dot[i])
                    )
                    part[prev_p][prev_t * 8 + i] = _fma(
                        d[prev_p][i], pv, part[prev_p][prev_t * 8 + i]
                    )

                _put_w2(wn[0], wn[1])
                _store_a1(a_pf, nxt_v4, A_CHUNKS - 1)
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(2):
                    for c in range_constexpr(CELLS_P):
                        total[p_idx][c] = fx.Float32(total[p_idx][c]) + fx.Float32(
                            part[p_idx][c]
                        )

        # Direct `global_store_b128` BF16 SwiGLU Epilogue + Row Peaks
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_half_dw = fx.Int64(half_n >> 1)
        grid_n_i64 = fx.Int64(grid_n)
        col0 = (out_tile0 + wave) * 16 + ep_half * 8
        col0_dw = fx.Int64(col0 >> 1)

        for t in range_constexpr(TILES):
            _sched_barrier(0)
            r_in_wg = t * 16 + ep_pos
            row = row0 + r_in_wg
            row_valid = row < m
            row_safe = row_valid.select(row, fx.Int32(0))
            scale = fx.Float32(xs[row_safe])
            row_peak = fx.Float32(0.0)
            words = []
            for e in range_constexpr(4):
                g0 = fx.Float32(res[0][t * 8 + 2 * e])
                g1 = fx.Float32(res[0][t * 8 + 2 * e + 1])
                u0 = fx.Float32(res[1][t * 8 + 2 * e])
                u1 = fx.Float32(res[1][t * 8 + 2 * e + 1])
                if const_expr(not HAS_TOTAL):
                    g0 = fx.Float32(0.0) + g0
                    g1 = fx.Float32(0.0) + g1
                    u0 = fx.Float32(0.0) + u0
                    u1 = fx.Float32(0.0) + u1
                h0_raw, h0_f32 = _swiglu_bf16(g0, u0, scale, single_round)
                h1_raw, h1_f32 = _swiglu_bf16(g1, u1, scale, single_round)
                p_loc = _maxnum(_fabs(h0_f32), _fabs(h1_f32))
                row_peak = _maxnum(row_peak, tile_ok.select(p_loc, fx.Float32(0.0)))
                words.append(_bf16_pair_raw(h0_raw, h1_raw))

            def _do_store(row=row, words=words):
                fx.ptr_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    hp + (fx.Int64(row) * n_half_dw + col0_dw),
                )

            _if_then(row_valid & tile_ok, _do_store)

            peer = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = _maxnum(row_peak, peer)

            def _store_pk(r_in_wg=r_in_wg, row_peak=row_peak):
                fx.ptr_store(
                    row_peak.bitcast(fx.Int32), lds_i32 + (r_in_wg * WAVES + wave)
                )

            _if_then(ep_half == 0, _store_pk)

        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)

        def _reduce_peaks():
            for r_pass in range_constexpr((BM + 31) // 32):
                lr = ep_lane + r_pass * 32

                def _do_lr(lr=lr):
                    out_row = row0 + lr

                    def _do_row(out_row=out_row, lr=lr):
                        base_idx = lr * WAVES
                        p_val = fx.Int32(
                            fx.ptr_load(lds_i32 + base_idx, result_type=fx.Int32)
                        ).bitcast(fx.Float32)
                        for w_i in range_constexpr(1, WAVES):
                            other = fx.Int32(
                                fx.ptr_load(
                                    lds_i32 + (base_idx + w_i), result_type=fx.Int32
                                )
                            ).bitcast(fx.Float32)
                            p_val = _maxnum(p_val, other)
                        fx.ptr_store(
                            p_val,
                            peak_p
                            + (fx.Int64(out_row) * grid_n_i64 + fx.Int64(n_block)),
                        )

                    _if_then(out_row < m, _do_row)

                if const_expr((r_pass + 1) * 32 <= BM):
                    _do_lr()
                else:
                    _if_then(lr < BM, _do_lr)

        _if_then(wave == 0, _reduce_peaks)

    @flyc.jit
    def launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        h_out: fx.Tensor,
        peaks: fx.Tensor,
        m: fx.Int32,
        half_n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx, qw, fac, h_out, peaks, m, half_n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n,), block=(THREADS,), stream=stream
        )

    if cfg.wpe is not None:
        launch.compile_hints = {"waves_per_eu": cfg.wpe}
    return functools.partial(_run_compiled, launch)


@functools.cache
def _build_lin_v6_alds_nodup(
    K: int,
    cfg: LargeMGUConfig,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
):
    """Zero-duplication standalone W4A8 linear (`down_proj`, `qkv_proj`, `o_proj`).

    `VALU=156` (-49.4% vs incumbent `bl_iu4_v4`'s `308`!), `LDS=36`, `0` spills,
    `0 B` `qw` duplication (`~338 MiB` combined FP32 factor sidecar across all 3
    projections on TP1 / `~169 MiB` per rank on TP2!). Each wave owns 1 `strip32`
    (`2` panels = `32` contiguous BF16 output cols -> `BN = 256` cols/WG, guarded
    by `strip_ok` so any `N % 32 == 0` works cleanly!).
    """
    G = K // GROUP
    assert G >= 1
    SEG = segment_groups(G)
    SEGS = G // SEG
    HAS_TOTAL = SEGS > 1

    TILES = cfg.tiles_m
    assert cfg.pairs_per_wave == 2
    BM = TILES * 16
    THREADS = 256
    A_CHUNKS = TILES
    HALF_V4 = TILES * 256

    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = f"glimmer_lin_v6_{cfg.name}_k{K}{bar_tag}{mut_tag}"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _kernel(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qpp, sp, qwp, fp = _buffers(qp, sx, qw, fac)
        op = fx.get_iter(out)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, 2 * HALF_V4 * 4, 16]).peek()
        lds_i32 = lds_arr.ptr

        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = _lane_id()

        pid = _uniform(fx.block_idx.x)
        if const_expr(cfg.group_n == 1):
            m_block = _uniform(pid % grid_m)
            n_block = _uniform(pid // grid_m)
        else:
            strip_size = _uniform(grid_m * cfg.group_n)
            strip = _uniform(pid // strip_size)
            first_n = _uniform(strip * cfg.group_n)
            rem_n = _uniform(grid_n - first_n)
            gsz_n = _uniform((rem_n < cfg.group_n).select(rem_n, fx.Int32(cfg.group_n)))
            in_strip = _uniform(pid % strip_size)
            m_block = _uniform(in_strip // gsz_n)
            n_block = _uniform(first_n + in_strip % gsz_n)

        row0 = _uniform(m_block * BM)
        strip0 = _uniform(n_block * 8)
        strips32_total = _uniform(n >> 5)
        last_mt = _uniform(((m + 15) >> 4) - 1)
        m_tile0 = _uniform(m_block * TILES)

        def _clamp_mt(mt):
            return _uniform((mt < last_mt).select(mt, last_mt))

        def _clamp_m(r):
            return (r < m).select(r, fx.Int32(0))

        a_qp_base = []
        a_lds_off = []
        for ci in range_constexpr(A_CHUNKS):
            u = _uniform(wave * A_CHUNKS + ci)
            u_t = _uniform(u >> 3)
            u_c8 = _uniform(u & 7)
            a_qp_base.append(
                _uniform(_clamp_mt(m_tile0 + u_t) * (G * 4096) + u_c8 * 512)
            )
            a_lds_off.append(_uniform(u_t * 256 + u_c8 * 32))

        raw_strip = _uniform(strip0 + wave)
        strip_ok = raw_strip < strips32_total
        safe_strip = _uniform(strip_ok.select(raw_strip, fx.Int32(0)))
        w_strip_base = _uniform(safe_strip * (G * 4096))
        f_strip_base = _uniform(safe_strip * (G * 256))

        c0_f32 = fx.Float32(llvm.bitcast(ir.F32Type.get(), _i32(_C0_I32_SIGNED)))
        v8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))

        def _fetch_a1(g_val, ci: int):
            return _load(
                qpp, lane << 4, width=4, soffset=_uniform(a_qp_base[ci] + g_val * 4096)
            )

        def _store_a1(val, buf_v4, ci: int):
            fx.ptr_store(
                val, lds_i32 + ((_uniform(buf_v4 + a_lds_off[ci]) + lane) << 2)
            )

        def _fetch_w(p_idx: int, g_val):
            sub_i = (1 - p_idx) if const_expr(_mutant == "swap_panels") else p_idx
            voff_w = (((lane & 15) << 1) | (lane >> 4)) << 3
            so0 = _uniform(w_strip_base + g_val * 4096 + sub_i * 256)
            return [
                _load(qwp, voff_w, width=2, soffset=_uniform(so0 + b32 * 512))
                for b32 in range_constexpr(8)
            ]

        def _fetch_dz(g_val):
            voff_d0 = (lane >> 4) << 5
            base = _uniform(f_strip_base + g_val * 256)
            d_list, z_list = [], []
            for p_idx in range_constexpr(2):
                sub_i = (1 - p_idx) if const_expr(_mutant == "swap_panels") else p_idx
                so = _uniform(base + sub_i * 128)
                dv0 = _load_f32v4(fp, voff_d0, soffset=so)
                dv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 16))
                zv0 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 64))
                zv1 = _load_f32v4(fp, voff_d0, soffset=_uniform(so + 80))
                d_list.append(
                    [
                        fx.Float32(dv0[0]),
                        fx.Float32(dv0[1]),
                        fx.Float32(dv0[2]),
                        fx.Float32(dv0[3]),
                        fx.Float32(dv1[0]),
                        fx.Float32(dv1[1]),
                        fx.Float32(dv1[2]),
                        fx.Float32(dv1[3]),
                    ]
                )
                z_list.append(
                    [
                        fx.Float32(zv0[0]),
                        fx.Float32(zv0[1]),
                        fx.Float32(zv0[2]),
                        fx.Float32(zv0[3]),
                        fx.Float32(zv1[0]),
                        fx.Float32(zv1[1]),
                        fx.Float32(zv1[2]),
                        fx.Float32(zv1[3]),
                    ]
                )
            return d_list, z_list

        def _fetch_sx1(g_val, t: int):
            return _load(
                sp,
                _clamp_m(row0 + t * 16 + (lane & 15)) * (G * 4),
                width=1,
                soffset=_uniform(g_val * 4),
            )

        CELLS_P = TILES * 8
        part = [fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)]
        if const_expr(HAS_TOTAL):
            total = [
                fx.make_rmem_tensor(CELLS_P, fx.Float32) for _ in range_constexpr(2)
            ]
            for p_idx in range_constexpr(2):
                total[p_idx].fill(0)

        w_reg = [
            [fx.make_rmem_tensor(2, fx.Int32) for _ in range_constexpr(8)]
            for _ in range_constexpr(2)
        ]

        def _put_w2(w0, w1):
            for b in range_constexpr(8):
                for j in range_constexpr(2):
                    w_reg[0][b][j] = w0[b][j]
                    w_reg[1][b][j] = w1[b][j]

        def _get_w2():
            return [
                [
                    fx.Vector.from_elements(
                        [fx.Int32(w_reg[p_loc][b][0]), fx.Int32(w_reg[p_loc][b][1])],
                        fx.Int32,
                    )
                    for b in range_constexpr(8)
                ]
                for p_loc in range_constexpr(2)
            ]

        for ci in range_constexpr(A_CHUNKS):
            _store_a1(_fetch_a1(fx.Int32(0), ci), fx.Int32(0), ci)
        w0i = _fetch_w(0, fx.Int32(0))
        w1i = _fetch_w(1, fx.Int32(0))
        _split_barrier_arrive(_strip_barrier)
        _split_barrier_wait(_strip_barrier)
        _put_w2(w0i, w1i)
        _sched_barrier(0)

        for seg_i in range(SEGS):
            for p_idx in range_constexpr(2):
                part[p_idx].fill(0)
            for step in range(SEG):
                g_val = _uniform(seg_i * SEG + step)
                g_nxt = _uniform((g_val + 1 < G).select(g_val + 1, fx.Int32(0)))
                bb = _uniform(g_val & 1)
                cur_v4 = _uniform(bb * HALF_V4)
                nxt_v4 = _uniform((1 - bb) * HALF_V4)

                d, z = _fetch_dz(g_val)
                sx_cur = _fetch_sx1(g_val, 0)
                _sched_barrier(0)

                w = _get_w2()
                wn = [None, None]
                prev_dot = None
                prev_p = 0
                prev_t = 0
                prev_sx = None
                ah = None
                al = None
                a_pf = None

                for k in range_constexpr(2 * TILES):
                    t = k // 2
                    p = k % 2
                    bhi = cur_v4 + t * 256 + lane
                    blo = bhi + 128
                    if const_expr(p == 0):
                        ah = [
                            _lds_load_v4(lds_i32, bhi + c * 32)
                            for c in range_constexpr(4)
                        ]
                    wp = w[p]
                    acc = _wmma_iu4_init(
                        [fx.Int32(wp[0][0]), fx.Int32(wp[0][1])],
                        [fx.Int32(ah[0][0]), fx.Int32(ah[0][1])],
                    )
                    acc = _wmma_iu4(
                        [fx.Int32(wp[1][0]), fx.Int32(wp[1][1])],
                        [fx.Int32(ah[0][2]), fx.Int32(ah[0][3])],
                        acc,
                        True,
                    )
                    for c in range_constexpr(1, 4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(ah[c][0]), fx.Int32(ah[c][1])],
                            acc,
                            True,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(ah[c][2]), fx.Int32(ah[c][3])],
                            acc,
                            True,
                        )
                    if const_expr(p == 0):
                        al = [
                            _lds_load_v4(lds_i32, blo + c * 32)
                            for c in range_constexpr(4)
                        ]

                    _sched_barrier(0)
                    if const_expr(p == 1):
                        a_pf = _fetch_a1(g_nxt, t)
                        if const_expr(t == TILES - 1):
                            wn[0] = _fetch_w(0, g_nxt)
                        _sched_barrier(0)
                    sh_el = [None] * 8
                    prev_val = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        sh_el[m_i] = fx.Int32(acc[m_i]) << 4
                        if const_expr(k > 0):
                            if const_expr(_mutant == "drop_offset"):
                                prev_val[i] = prev_dot[i]
                            else:
                                prev_val[i] = _fma(prev_sx, z[prev_p][i], prev_dot[i])
                    sh = llvm.mlir_undef(v8)
                    for i in range_constexpr(8):
                        sh = llvm.insertelement(sh, sh_el[i].ir_value(), _i32(i))
                    acc = fx.Vector(sh, shape=8, dtype=fx.Int32)
                    _sched_barrier(0)

                    for c in range_constexpr(4):
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c][0]), fx.Int32(wp[2 * c][1])],
                            [fx.Int32(al[c][0]), fx.Int32(al[c][1])],
                            acc,
                            False,
                        )
                        acc = _wmma_iu4(
                            [fx.Int32(wp[2 * c + 1][0]), fx.Int32(wp[2 * c + 1][1])],
                            [fx.Int32(al[c][2]), fx.Int32(al[c][3])],
                            acc,
                            False,
                        )

                    if const_expr(t == TILES - 1 and p == 1):
                        _sched_barrier(0)
                        wn[1] = _fetch_w(1, g_nxt)

                    _sched_barrier(0)
                    cur_dot = [None] * 8
                    for i in range_constexpr(8):
                        m_i = (i + 1) & 7
                        cur_dot[m_i] = c0_f32 - fx.Int32(acc[m_i]).bitcast(fx.Float32)
                        if const_expr(k > 0):
                            part[prev_p][prev_t * 8 + i] = _fma(
                                d[prev_p][i], prev_val[i], part[prev_p][prev_t * 8 + i]
                            )
                    _sched_barrier(0)

                    prev_dot = cur_dot
                    prev_p = p
                    prev_t = t
                    if const_expr(p == 0):
                        prev_sx = fx.Int32(sx_cur).to(fx.Float32)
                    if const_expr(p == 1 and t + 1 < TILES):
                        sx_cur = _fetch_sx1(g_val, t + 1)
                        _sched_barrier(0)
                        _store_a1(a_pf, nxt_v4, t)
                        _sched_barrier(0)

                for i in range_constexpr(8):
                    pv = (
                        prev_dot[i]
                        if const_expr(_mutant == "drop_offset")
                        else _fma(prev_sx, z[prev_p][i], prev_dot[i])
                    )
                    part[prev_p][prev_t * 8 + i] = _fma(
                        d[prev_p][i], pv, part[prev_p][prev_t * 8 + i]
                    )

                _put_w2(wn[0], wn[1])
                _store_a1(a_pf, nxt_v4, A_CHUNKS - 1)
                _split_barrier_arrive(_strip_barrier)
                _split_barrier_wait(_strip_barrier)

            if const_expr(HAS_TOTAL):
                for p_idx in range_constexpr(2):
                    for c in range_constexpr(CELLS_P):
                        total[p_idx][c] = fx.Float32(total[p_idx][c]) + fx.Float32(
                            part[p_idx][c]
                        )

        # Direct `global_store_b128` BF16 Linear Epilogue (32 cols/wave, 0 epilogue
        # LDS!)
        res = total if const_expr(HAS_TOTAL) else part
        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n >> 1)

        for t in range_constexpr(TILES):
            _sched_barrier(0)
            row = row0 + t * 16 + ep_pos
            row_valid = row < m
            row_safe = row_valid.select(row, fx.Int32(0))
            scale = fx.Float32(xs[row_safe])
            row_base_dw = fx.Int64(row) * n_dw

            for p_idx in range_constexpr(2):
                col0_dw = fx.Int64((safe_strip * 32 + p_idx * 16 + ep_half * 8) >> 1)
                words = []
                for e in range_constexpr(4):
                    v0 = fx.Float32(res[p_idx][t * 8 + 2 * e])
                    v1 = fx.Float32(res[p_idx][t * 8 + 2 * e + 1])
                    if const_expr(not HAS_TOTAL):
                        v0 = fx.Float32(0.0) + v0
                        v1 = fx.Float32(0.0) + v1
                    words.append(_bf16_pair_f32(v0 * scale, v1 * scale))

                def _do_store(row_base_dw=row_base_dw, col0_dw=col0_dw, words=words):
                    fx.ptr_store(
                        fx.Vector.from_elements(words, fx.Int32),
                        op + (row_base_dw + col0_dw),
                    )

                _if_then(row_valid & strip_ok, _do_store)

    @flyc.jit
    def launch(
        qp: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        fac: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx, qw, fac, out, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n,), block=(THREADS,), stream=stream
        )

    if cfg.wpe is not None:
        launch.compile_hints = {"waves_per_eu": cfg.wpe}
    return functools.partial(_run_compiled, launch)


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def w4a8_largem_lin_v6(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    fac: torch.Tensor | None = None,
    config: LargeMGUConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> torch.Tensor:
    """Run the large-M standalone W4A8 kernel with BF16 output."""
    from .int4_rdna4_iu4_swiglu_flydsl import split_act_planes

    m, k = qx.shape
    n = ws.shape[0]
    cfg = config if config is not None else pick_largem_lin_v6_config(m, n, k)
    if cfg is None:
        raise ValueError(
            f"Unsupported R9700 large-M linear v6 shape: M={m}, N={n}, K={k}"
        )
    out = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    grid_m = -(-m // cfg.bm)
    grid_n = -(-n // cfg.bn_out)
    qp = split_act_planes(qx)
    sidecar = fac if fac is not None else get_f32_factor_sidecar(ws, off)
    _build_lin_v6_alds_nodup(
        k,
        cfg,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )(
        qp.view(-1).view(torch.int32),
        xs,
        sx.reshape(-1),
        qw.reshape(-1).view(torch.int32),
        sidecar.reshape(-1).view(torch.int32),
        out.view(-1).view(torch.int32),
        m,
        n,
        grid_m,
        grid_n,
        torch.cuda.current_stream(),
    )
    return out


def w4a8_largem_gu_v6_bf16(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    pw: torch.Tensor | None = None,
    fac: torch.Tensor | None = None,
    single_round: bool = False,
    config: LargeMGUConfig | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1: Fused large-M gate+up+SwiGLU -> `(h_out, tile_peaks)`."""
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    cfg = config if config is not None else pick_largem_gu_v6_config(m, n, k)
    if cfg is None:
        raise ValueError(f"Unsupported R9700 large-M GU v6 shape: M={m}, N={n}, K={k}")
    grid_m = -(-m // cfg.bm)
    grid_n = -(-half_n // cfg.bn_out)
    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    peaks = qx.new_empty((m, grid_n), dtype=torch.float32)
    if m == 0:
        return h_out, peaks

    stream = torch.cuda.current_stream()
    if cfg.family == "alds_nodup":
        from .int4_rdna4_iu4_swiglu_flydsl import split_act_planes

        qp = split_act_planes(qx)
        sidecar = fac if fac is not None else get_f32_factor_sidecar(ws, off)
        _build_gu_v6_alds_nodup(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qp.view(-1).view(torch.int32),
            xs,
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            sidecar.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
            m,
            half_n,
            grid_m,
            grid_n,
            stream,
        )
    elif cfg.family == "alds_f32f":
        from .int4_rdna4_iu4_swiglu_flydsl import split_act_planes

        qp = split_act_planes(qx)
        packed = pw if pw is not None else get_packed_gate_up_panels_f32f(qw, ws, off)
        _build_gu_v6_alds_f32f(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qp.view(-1).view(torch.int32),
            xs,
            sx.reshape(-1),
            packed.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
            m,
            half_n,
            grid_m,
            grid_n,
            stream,
        )
    elif cfg.family == "blds_zig":
        from .int4_rdna4_iu4_swiglu_flydsl import split_act_planes

        qp = split_act_planes(qx)
        _build_gu_v6_blds_zig(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qp.view(-1).view(torch.int32),
            xs,
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
            m,
            n,
            grid_m,
            grid_n,
            stream,
        )
    else:
        packed = pw if pw is not None else get_packed_gate_up_panels(qw, ws, off)
        _build_gu_v6_alds(
            k,
            cfg,
            single_round=bool(single_round),
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )(
            qx.reshape(-1).view(torch.int32),
            xs,
            sx.reshape(-1),
            packed.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
            m,
            half_n,
            grid_m,
            grid_n,
            stream,
        )
    return h_out, peaks


def w4a8_largem_gu_v6_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    pw: torch.Tensor | None = None,
    fac: torch.Tensor | None = None,
    single_round: bool = False,
    parallel: bool = False,
    config: LargeMGUConfig | None = None,
    peak_gather=None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """End-to-end fused large-M gate+up+SwiGLU+INT8 act_quant (`diff_bytes == 0`)."""
    from .int4_rdna4_iu4_swiglu_flydsl import _finish_swiglu_quant

    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = w4a8_largem_gu_v6_bf16(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        pw=pw,
        fac=fac,
        single_round=single_round,
        config=config,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    return _finish_swiglu_quant(
        h_out, tile_peaks, parallel=parallel, peak_gather=peak_gather
    )


def prepack_layer_v6(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor, *, is_gate_up: bool
) -> None:
    """Populate the lightweight sidecar (or explicit packed mode) for ONE layer."""
    n, groups = ws.shape
    k = groups * GROUP
    if groups < 1 or n < 256 or n > 65536 or n % 32 != 0:
        return
    if is_gate_up and n % 256 == 0:
        cfg = pick_largem_gu_v6_config(512, n, k)
        if cfg is None:
            if envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B:
                get_f32_factor_sidecar(ws, off)
            return
        if cfg.family == "alds_nodup":
            get_f32_factor_sidecar(ws, off)
        elif cfg.family == "alds_f32f":
            get_packed_gate_up_panels_f32f(qw, ws, off)
            if envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B:
                get_f32_factor_sidecar(ws, off)
        elif cfg.family == "alds_v1":
            get_packed_gate_up_panels(qw, ws, off)
            if envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B:
                get_f32_factor_sidecar(ws, off)
    elif (
        envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6
        or envs.VLLM_ROCM_GLIMMER_R9700_LARGEM_V6B
    ):
        get_f32_factor_sidecar(ws, off)


def warm_up_largem_gu_v6(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    warm_single_round: bool = True,
) -> None:
    """Precompile reachable gate/up v6 tiles for BM=32 and BM=64."""
    from . import int4_rdna4
    from .int4_rdna4_iu4_swiglu_flydsl import peak_act_quant, reduce_row_peaks

    n, groups = ws.shape
    k = groups * GROUP
    if n % 256 != 0 or groups < 1:
        return
    cfgs = []
    for sample_m in (256, 512):
        c = pick_largem_gu_v6_config(sample_m, n, k)
        if c is not None and c not in cfgs:
            cfgs.append(c)
    if not cfgs:
        return
    dev = qw.device
    x64 = torch.zeros((64, k), dtype=torch.bfloat16, device=dev)
    qx64, xs64, sx64 = int4_rdna4.act_quant(x64)
    sr_modes = (False, True) if warm_single_round else (False,)
    h_out = tile_peaks = None
    for cfg in cfgs:
        pw = None
        fac = None
        if cfg.family == "alds_nodup":
            fac = get_f32_factor_sidecar(ws, off)
        elif cfg.family == "alds_f32f":
            pw = get_packed_gate_up_panels_f32f(qw, ws, off)
        elif cfg.family == "alds_v1":
            pw = get_packed_gate_up_panels(qw, ws, off)
        for sr in sr_modes:
            h_out, tile_peaks = w4a8_largem_gu_v6_bf16(
                qx64,
                xs64,
                sx64,
                qw,
                ws,
                off,
                pw=pw,
                fac=fac,
                single_round=sr,
                config=cfg,
            )
    row_p = tile_peaks if tile_peaks.shape[1] == 1 else reduce_row_peaks(tile_peaks)
    peak_act_quant(h_out, row_p)
    dummy_h = torch.zeros((64, n // 2), dtype=torch.bfloat16, device=dev)
    dummy_p2 = torch.zeros((64, 2), dtype=torch.float32, device=dev)
    peak_act_quant(dummy_h, dummy_p2)


def warm_up_largem_lin_v6(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> None:
    """Precompile ALL reachable standalone linear `lin_v6` kernels (BM=32 & BM=64)."""
    from . import int4_rdna4

    n, groups = ws.shape
    k = groups * GROUP
    if n < 256 or n > 65536 or n % 32 != 0 or groups < 1:
        return
    cfgs = []
    for sample_m in (256, 512):
        c = pick_largem_lin_v6_config(sample_m, n, k)
        if c is not None and c not in cfgs:
            cfgs.append(c)
    if not cfgs:
        return
    fac = get_f32_factor_sidecar(ws, off)
    dev = qw.device
    x64 = torch.zeros((64, k), dtype=torch.bfloat16, device=dev)
    qx64, xs64, sx64 = int4_rdna4.act_quant(x64)
    for cfg in cfgs:
        w4a8_largem_lin_v6(qx64, xs64, sx64, qw, ws, off, fac=fac, config=cfg)
