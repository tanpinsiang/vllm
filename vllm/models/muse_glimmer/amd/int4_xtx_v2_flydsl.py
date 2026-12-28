# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL Wave32 Fused SwiGLU-Quant + W4A8 v2 Suite for 96-CU `gfx1100` (RX 7900
XTX).

Implements TWO independent default-OFF, 100% native FlyDSL kernel suites (zero
HIP C++, zero Triton, zero weight repacking, zero artificial LDS residency caps)
reusing `int4_rdna3.pack()`'s exact weight layout and preserving exact
`fractional_q4` integer math (`GROUP=256`, `seg_parts = 1 if N > 16384 else 4`,
exact BF16 SwiGLU for both `single_round=False` & `True`, exact IEEE-754 FP32
`v / scale` + `rint` INT8 quantization, `diff_elems == 0` / `diff_bytes == 0`
vs baseline `int4_rdna3.w4a8()` + `fuse_mlp_flydsl`, strict cross-M row
invariance across `M = 1..2048`) with FlyDSL 0.5.5 `<= 4`-dword (`<= 128-bit`)
scalar loads (`fx.rocdl.s_buffer_load(..., count=4)` / `count=1`, ZERO
`s_load_b256` / `s_buffer_load_b256`):

1. `VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2` (`M = 1..2048`, TP1 `N_half=19968` & TP2
`N_half=9984`):
   - `1 <= M <= 4` (`dot`): Pipelined half-group `v_dot4_i32_iu8` Ping-Pong burst
     fused SwiGLU (`<= 64` VGPRs = `16` w/SIMD, `0` K-loop `vmcnt(0)`, `0` K-barriers).
   - `5 <= M <= 32` (`small`): Low-VGPR Ping-Pong Full-Group Burst fused SwiGLU
     (`<= 94` VGPRs = `16` w/SIMD max occupancy at `M <= 16` vs `526cf512ee`'s `108`
     VGPRs / `12` w/SIMD; `<= 124` VGPRs single-pass at `M = 17..32`; `2 KiB`
     contiguous sequential bursts per wave; `0` K-loop `vmcnt(0)`).
   - `33 <= M <= 255` (`unpacked_lds`): Unpacked-in-LDS Paired `(gate, up)` `iu8`
     WMMA (`0` `planes`, `0` inner-loop weight-unpack VALU, `0` `v_permlanex16_b32`,
     `0` X LDS, `8-16 KiB` double-buffered LDS, `<= 120` VGPRs, `0` K-loop `vmcnt(0)`),
     eliminating `[M, 39936]`/`[M, 19968]` BF16 GDDR6 writeback & readback on
     `c8/c16/c32`.
   - `M >= 256` (`iu4`): Paired `(gate, up)` A/B-swapped `v_wmma_i32_16x16x16_iu4`
     (`0` weight unpack, `0` `permlanex16`, `0` K-loop LDS/barriers, `0` K-loop
     `vmcnt(0)`,
     eliminating `[M, 39936]`/`[M, 19968]` BF16 writeback/readback on `2K..128K`
     prefill!).
   - Respects `parallel = getattr(down_proj, "fractional_q4_tp_activations", False)`
     for `8/8` strict parity in BOTH `parallel=False` (0 MLP `all_gather`s) and
     `parallel=True` (`xs_r0 == xs_r1` bit-exact!).

2. `VLLM_ROCM_GLIMMER_XTX_W4A8_V2` (`M = 1..2048`, `qkv/o/down/lm_head`, TP1 & TP2):
   - `1 <= M <= 4` (`dot`): Pipelined half-group `v_dot4_i32_iu8` (`<= 64` VGPRs,
     `16` w/SIMD, `0` K-loop `vmcnt(0)`), fixing `526cf512ee`'s `M=1` regression.
   - `5 <= M <= 32`, `N > 16384` (`ldsx`): `<= 92` VGPR (`16` w/SIMD) `BN=128` (`wn=8`)
     activation-LDS pipelined GEMM with `<= b128` scalar factors and no loop-carried
     `x_q`.
   - `5 <= M <= 32`, `N <= 16384` (`reg_split`): `<= 92` VGPR (`16` w/SIMD at `M<=16`,
     `<= 120` single-pass at `M=17..32`) `SPLIT=4` barrier-free K-loop kernel with
     L0-broadcast `qx` (`0` `qx` `permlanex16`), K64 rolling weight prefetch (`0`
     `vmcnt(0)`),
     and coalesced `buffer_store_b128` epilogue — crushing `M=16` & `M=32` on BOTH TP1 &
     TP2.
   - `33 <= M <= 255` (`unpacked_lds`): Unpacked-in-LDS `iu8` (`<= 96-118` VGPRs,
     `4-16 KiB` LDS, `0` `planes`, `0` inner unpack, `0` `permlanex16`, `0` `vmcnt(0)`),
     crushing `c16` (`M=64`) & `c32` (`M=128`) on BOTH TP1 & TP2.
   - `M >= 256` (`iu4`): A/B-swapped `v_wmma_i32_16x16x16_iu4` (`0` K-loop
   LDS/barriers/unpack,
     `<= 128-184` VGPRs, coalesced `buffer_store_b128` epilogue, explicit 96-CU TP1 &
     TP2
     tile tables beating `int4_prefill_kernels` on `2K..128K` prefill!).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

import vllm.envs as envs
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from .int4_rdna3_kernels import (
    GROUP,
    _at,
    _base,
    _dot4,
    _f32,
    _fma,
    _gep,
    _lds_barrier,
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
# 1.5 * 2^23: adding to a small signed INT32 produces exact IEEE-754 FP32 bits.
_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000

_builders: dict[tuple, Callable] = {}
_compiled: dict[tuple, Callable[..., None]] = {}


def _seg_parts_for_n(n: int) -> int:
    """Exact `gfx1100` `int4_rdna3._split(n)` FP32 reduction segment count."""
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


def _uniform_i32(value) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _buf_ptr(tensor):
    return fx.get_iter(fx.rocdl.make_buffer_tensor(tensor))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(_buf_ptr(tensor))


def _sload4(ptr, dw_offset):
    """FlyDSL 0.5.5 strictly <= 4-dword (128-bit) scalar buffer load."""
    return fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=4)


def _sload1(ptr, dw_offset):
    """FlyDSL 0.5.5 32-bit scalar buffer load (`count=1`)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=1))


def _sload_f_pair(ws_ptr, of_ptr, dw_offset):
    """Load 16 FP16 `ws` + 16 FP16 `off` via interleaved 128-bit scalar loads.

    Interleaving `ws_lo`, `of_lo`, `ws_hi`, `of_hi` keeps every FlyDSL IR op
    strictly `count=4` AND prevents LLVM from merging adjacent loads into
    `s_buffer_load_b256`.
    """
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


def _buf_load_v4(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_v2(rsrc, voffset, soffset, hint=0):
    return llvm.call_intrinsic(
        _vec(2, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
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


def _buf_load_f16(rsrc, voffset, soffset, hint=0):
    half = llvm.call_intrinsic(
        _ty("f16"),
        "llvm.amdgcn.raw.ptr.buffer.load.f16",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )
    return _f32(half)


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _buf_store_v2(vec2, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
        [vec2, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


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


def _wmma_iu8_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 `iu8` WMMA (16x16x16): unsigned A=W cols, signed B=X rows.

    Lane `l` (`sub = l % 16`, `half = l // 16`) holds activation row `sub` and,
    in slot `v` (`0..7`), output column `2 * v + half`.
    """
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _wmma_iu4_wx(w_a, x_b, acc, signed_x: bool):
    """A/B-swapped GFX11 `iu4` WMMA (16x16x16): unsigned A=W u4, B=X nibble."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=signed_x, clamp=False
    )


def _pair_v2(v4_i32, index: int):
    return llvm.shufflevector(
        _vec(2, "i32"), v4_i32, v4_i32, [2 * index, 2 * index + 1]
    )


def _map8_i32(v8_i32, fn):
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(8):
        val = _raw(fn(fx.Uint32(_at(v8_i32, i))))
        out = llvm.insertelement(out, val, _raw(fx.Int32(i)))
    return out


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
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _select_f16_from_word(word_i32, odd):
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


def _swiglu_bf16(g_acc, u_acc, xs_v, single_round: bool):
    """Exact BF16 SwiGLU matching `int4_rdna3.w4a8()` + `fuse_mlp_flydsl`."""
    g_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(g_acc) * xs_v)))
    u_bf16 = _f32(llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(u_acc) * xs_v)))
    exp_v = fx.Float32(llvm.intr_exp(_raw(-g_bf16)))
    act = g_bf16 / (fx.Float32(1.0) + exp_v)
    if fx.const_expr(not single_round):
        act = _f32(llvm.fptrunc(_ty("bf16"), _raw(act)))
    h_raw = llvm.fptrunc(_ty("bf16"), _raw(act * u_bf16))
    return h_raw, _f32(h_raw)


def _run_compiled(key, launch, tensors, dynamic_dims, runtime_args):
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic_dims:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


# ===========================================================================
# Shared Phase-2 Quantizers (`reduce_row_peaks` + `peak_act_quant`) & `planes`
# ===========================================================================


def _get_reduce_row_peaks_launcher(peak_tiles: int):
    """Lean 0-LDS, 0-barrier single-wave32 reducer `[M, T] -> [M, 1]` FP32."""
    key = ("xtx_v2_reduce_row_peaks", peak_tiles)
    if key in _builders:
        return _builders[key]

    vec4 = peak_tiles % 4 == 0
    n_v4 = peak_tiles // 4
    kname = f"xtx_v2_reduce_row_peaks_t{peak_tiles}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(tile_peaks: fx.Tensor, row_peaks: fx.Tensor):
        tp_rsrc = _buf_rsrc(tile_peaks)
        row = fx.Uint32(fx.block_idx.x)
        lane = fx.Uint32(fx.thread_idx.x)
        row_byte = row * (peak_tiles * 4)

        p_loads = []
        if fx.const_expr(vec4):
            p_iters = (n_v4 + 31) // 32
            for it in fx.range_constexpr(p_iters):
                idx = fx.Uint32(it * 32) + lane
                if fx.const_expr((it + 1) * 32 <= n_v4):
                    p_loads.append((True, _buf_load_v4(tp_rsrc, idx * 16, row_byte, 0)))
                else:
                    idx_s = _min(idx, fx.Uint32(n_v4 - 1))
                    p_loads.append(
                        (idx < n_v4, _buf_load_v4(tp_rsrc, idx_s * 16, row_byte, 0))
                    )
        else:
            p_iters = (peak_tiles + 31) // 32
            for it in fx.range_constexpr(p_iters):
                idx = fx.Uint32(it * 32) + lane
                if fx.const_expr((it + 1) * 32 <= peak_tiles):
                    p_loads.append((True, _buf_load_i32(tp_rsrc, idx * 4, row_byte, 0)))
                else:
                    idx_s = _min(idx, fx.Uint32(peak_tiles - 1))
                    p_loads.append(
                        (
                            idx < peak_tiles,
                            _buf_load_i32(tp_rsrc, idx_s * 4, row_byte, 0),
                        )
                    )

        peak = fx.Float32(0.0)
        if fx.const_expr(vec4):
            for cond, v4 in p_loads:
                v4f = llvm.bitcast(_vec(4, "f32"), v4)
                lp = fx.Float32(0.0)
                for e in fx.range_constexpr(4):
                    lp = fx.Float32(llvm.intr_maxnum(_raw(lp), _at(v4f, e)))
                if not isinstance(cond, bool):
                    lp = fx.Float32(
                        llvm.select(_raw(cond), _raw(lp), _raw(fx.Float32(0.0)))
                    )
                peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(lp)))
        else:
            for cond, wi in p_loads:
                lp = fx.Float32(llvm.bitcast(_ty("f32"), wi))
                if not isinstance(cond, bool):
                    lp = fx.Float32(
                        llvm.select(_raw(cond), _raw(lp), _raw(fx.Float32(0.0)))
                    )
                peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(lp)))

        for shift in fx.range_constexpr(5):
            peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
            peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(peer)))

        if lane == 0:
            llvm.store(_raw(peak), _gep(_base(row_peaks), row * 4), alignment=4)

    @flyc.jit
    def _launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(tile_peaks, row_peaks).launch(
            grid=(m, 1, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def _get_peak_act_quant_launcher(k: int, peak_tiles: int, groups_per_wg: int):
    """Lean 0-LDS, 0-barrier exact `fractional_q4` INT8 quantizer.

    Supports:
    - `peak_tiles == 1`: single `s_buffer_load(..., count=1)` (0 shuffles)
    - `peak_tiles == 2`: two `s_buffer_load(..., count=1)` + `maxnum` (TP2)
    - `peak_tiles > 2`: vectorized `buffer_load_b128` tile-peak reduction
    Uses exact IEEE-754 FP32 division (`v / scale`) + `rint` (never `* rcp`).
    """
    key = ("xtx_v2_peak_act_quant", k, peak_tiles, groups_per_wg)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    n_blocks = (groups + groups_per_wg - 1) // groups_per_wg
    vec4 = peak_tiles % 4 == 0
    n_v4 = peak_tiles // 4
    kname = f"xtx_v2_peak_act_quant_k{k}_t{peak_tiles}_g{groups_per_wg}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
    ):
        h_rsrc = _buf_rsrc(h)
        p_ptr = _buf_ptr(peaks)
        p_rsrc = fx.rocdl.get_buffer_rsrc(p_ptr)
        q_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_base = _base(sx)

        wg_g = fx.Uint32(fx.block_idx.x)
        row = fx.Uint32(fx.block_idx.y)
        lane = fx.Uint32(fx.thread_idx.x)

        h_chunks = []
        row_h_byte = row * (k * 2)
        for j in fx.range_constexpr(groups_per_wg):
            g = wg_g * groups_per_wg + j
            g_safe = (
                g
                if fx.const_expr(groups % groups_per_wg == 0)
                else _min(g, fx.Uint32(groups - 1))
            )
            h_v4 = _buf_load_v4(h_rsrc, g_safe * 512 + lane * 16, row_h_byte, 0)
            h_chunks.append(llvm.bitcast(_vec(8, "bf16"), h_v4))

        if fx.const_expr(peak_tiles == 1):
            peak = _sload1(p_ptr, row).bitcast(fx.Float32)
        elif fx.const_expr(peak_tiles == 2):
            r2 = _uniform_i32(row * 2)
            p0 = _sload1(p_ptr, r2).bitcast(fx.Float32)
            p1 = _sload1(p_ptr, _uniform_i32(r2 + 1)).bitcast(fx.Float32)
            peak = fx.Float32(llvm.intr_maxnum(_raw(p0), _raw(p1)))
        else:
            row_p_byte = row * (peak_tiles * 4)
            p_loads = []
            if fx.const_expr(vec4):
                p_iters = (n_v4 + 31) // 32
                for it in fx.range_constexpr(p_iters):
                    idx = fx.Uint32(it * 32) + lane
                    if fx.const_expr((it + 1) * 32 <= n_v4):
                        p_loads.append(
                            (True, _buf_load_v4(p_rsrc, idx * 16, row_p_byte, 0))
                        )
                    else:
                        idx_s = _min(idx, fx.Uint32(n_v4 - 1))
                        p_loads.append(
                            (
                                idx < n_v4,
                                _buf_load_v4(p_rsrc, idx_s * 16, row_p_byte, 0),
                            )
                        )
            else:
                p_iters = (peak_tiles + 31) // 32
                for it in fx.range_constexpr(p_iters):
                    idx = fx.Uint32(it * 32) + lane
                    if fx.const_expr((it + 1) * 32 <= peak_tiles):
                        p_loads.append(
                            (True, _buf_load_i32(p_rsrc, idx * 4, row_p_byte, 0))
                        )
                    else:
                        idx_s = _min(idx, fx.Uint32(peak_tiles - 1))
                        p_loads.append(
                            (
                                idx < peak_tiles,
                                _buf_load_i32(p_rsrc, idx_s * 4, row_p_byte, 0),
                            )
                        )

            peak = fx.Float32(0.0)
            if fx.const_expr(vec4):
                for cond, v4 in p_loads:
                    v4f = llvm.bitcast(_vec(4, "f32"), v4)
                    lp = fx.Float32(0.0)
                    for e in fx.range_constexpr(4):
                        lp = fx.Float32(llvm.intr_maxnum(_raw(lp), _at(v4f, e)))
                    if not isinstance(cond, bool):
                        lp = fx.Float32(
                            llvm.select(_raw(cond), _raw(lp), _raw(fx.Float32(0.0)))
                        )
                    peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(lp)))
            else:
                for cond, wi in p_loads:
                    lp = fx.Float32(llvm.bitcast(_ty("f32"), wi))
                    if not isinstance(cond, bool):
                        lp = fx.Float32(
                            llvm.select(_raw(cond), _raw(lp), _raw(fx.Float32(0.0)))
                        )
                    peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(lp)))

            for shift in fx.range_constexpr(5):
                peer = fx.gpu.shuffle_xor(peak, 1 << shift, 32)
                peak = fx.Float32(llvm.intr_maxnum(_raw(peak), _raw(peer)))

        scale = fx.Float32(
            llvm.intr_maxnum(_raw(peak / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24)))
        )
        scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
        if (wg_g == 0) & (lane == 0):
            llvm.store(_raw(scale), _gep(xs_base, row * 4), alignment=4)

        row_q_byte = row * k
        for j in fx.range_constexpr(groups_per_wg):
            g = wg_g * groups_per_wg + j

            def _emit_group(hv, grp):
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
                _buf_store_v2(packed, q_rsrc, grp * GROUP + lane * 8, row_q_byte)
                for shift in fx.range_constexpr(5):
                    total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
                if lane == 0:
                    llvm.store(
                        _raw(total),
                        _gep(sx_base, (row * groups + grp) * 4),
                        alignment=4,
                    )

            if fx.const_expr(groups % groups_per_wg == 0):
                _emit_group(h_chunks[j], g)
            else:
                if g < groups:
                    _emit_group(h_chunks[j], g)

    @flyc.jit
    def _launch(
        h: fx.Tensor,
        peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(h, peaks, qx, xs, sx).launch(
            grid=(n_blocks, m, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def _default_groups_per_wg(groups: int, large_m: bool) -> int:
    if large_m:
        if groups >= 39 and groups % 3 == 0:
            return 3
        if groups >= 32 and groups % 2 == 0:
            return 2
        return 1
    return 2 if (groups >= 64 and groups % 2 == 0) else 1


def xtx_v2_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, peak_tiles = tile_peaks.shape
    row_peaks = torch.empty((m, 1), dtype=torch.float32, device=tile_peaks.device)
    if m == 0:
        return row_peaks
    launch = _get_reduce_row_peaks_launcher(peak_tiles)
    ckey = ("xtx_v2_reduce_row_peaks", tile_peaks.device, peak_tiles)
    _run_compiled(
        ckey,
        launch,
        (tile_peaks.reshape(-1).view(torch.int32), row_peaks.view(-1)),
        (0, 1),
        (m, _stream(tile_peaks)),
    )
    return row_peaks


def xtx_v2_peak_act_quant(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    groups_per_wg: int | None = None,
    *,
    large_m: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = h_out.shape
    peak_tiles = peaks.shape[1]
    groups = k // GROUP
    if groups_per_wg is None:
        groups_per_wg = _default_groups_per_wg(groups, large_m)
    qx = torch.empty((m, k), dtype=torch.int8, device=h_out.device)
    xs = torch.empty((m,), dtype=torch.float32, device=h_out.device)
    sx = torch.empty((m, groups), dtype=torch.int32, device=h_out.device)
    if m == 0:
        return qx, xs, sx
    launch = _get_peak_act_quant_launcher(k, peak_tiles, groups_per_wg)
    ckey = ("xtx_v2_peak_act_quant", h_out.device, k, peak_tiles, groups_per_wg)
    _run_compiled(
        ckey,
        launch,
        (
            h_out.reshape(-1).view(torch.int32),
            peaks.reshape(-1).view(torch.int32),
            qx.view(-1).view(torch.int32),
            xs,
            sx.view(-1),
        ),
        (0, 1, 2, 3, 4),
        (m, _stream(h_out)),
    )
    return qx, xs, sx


def _finish_swiglu_quant(
    h_out: torch.Tensor,
    tile_peaks: torch.Tensor,
    *,
    parallel: bool,
    large_m: bool,
    peak_gather=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = h_out.shape[0]
    if parallel:
        if peak_gather is None and envs.VLLM_ROCM_GLIMMER_RDNA_TP2_FUSED_SCALE_AR:
            from .rdna_tp2_fused_scale_flydsl import (
                try_rdna_tp2_p2p_reduce_peak_quant,
            )

            fused_res = try_rdna_tp2_p2p_reduce_peak_quant(h_out, tile_peaks)
            if fused_res is not None:
                return fused_res
        local_peaks = xtx_v2_reduce_row_peaks(tile_peaks)
        if peak_gather is None:
            from vllm.distributed import tensor_model_parallel_all_gather

            global_peaks = tensor_model_parallel_all_gather(local_peaks).contiguous()
        else:
            global_peaks = peak_gather(local_peaks).contiguous()
        if global_peaks.shape != (m, 2):
            raise ValueError(
                f"XTX v2 TP2 fused SwiGLU requires global peaks shape {(m, 2)}, "
                f"got {tuple(global_peaks.shape)}"
            )
        return xtx_v2_peak_act_quant(h_out, global_peaks, large_m=large_m)
    if m >= 256 and tile_peaks.shape[1] > 1:
        row_peaks = xtx_v2_reduce_row_peaks(tile_peaks)
        return xtx_v2_peak_act_quant(h_out, row_peaks, large_m=True)
    return xtx_v2_peak_act_quant(h_out, tile_peaks, large_m=large_m)


def _get_planes_launcher(k: int):
    """Lean 0-LDS, 0-barrier nibble-plane splitter `qx [M, K] -> qp`."""
    key = ("xtx_v2_planes", k)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    kname = f"xtx_v2_planes_k{k}"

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

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            src_soff = g_u * GROUP
            d_hi = _buf_load_v4(qx_rsrc, src_voff, src_soff, 0)
            d_lo = _buf_load_v4(qx_rsrc, src_voff + 16, src_soff, 0)
            high = llvm.mlir_undef(_vec(4, "i32"))
            low = llvm.mlir_undef(_vec(4, "i32"))
            for half_i in fx.range_constexpr(2):
                dv = d_hi if fx.const_expr(half_i == 0) else d_lo
                for pair in fx.range_constexpr(2):
                    w0 = fx.Uint32(_at(dv, 2 * pair))
                    w1 = fx.Uint32(_at(dv, 2 * pair + 1))
                    slot = _raw(fx.Int32(2 * half_i + pair))
                    hi_w = ((w0 >> 4) & mask) | (w1 & flip)
                    lo_w = (w0 & mask) | ((w1 << 4) & flip)
                    high = llvm.insertelement(high, _raw(hi_w), slot)
                    low = llvm.insertelement(low, _raw(lo_w), slot)
            g_dst = dst_soff + g_u * 4096
            _buf_store_v4(high, qp_rsrc, dst_voff, g_dst)
            _buf_store_v4(low, qp_rsrc, dst_voff + 256, g_dst)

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

    _builders[key] = _launch
    return _launch


def xtx_v2_planes(qx: torch.Tensor) -> torch.Tensor:
    m, k = qx.shape
    tiles = (m + 15) // 16
    qp = torch.empty((tiles, 16 * k), dtype=torch.int8, device=qx.device)
    if m == 0:
        return qp
    launch = _get_planes_launcher(k)
    ckey = ("xtx_v2_planes", qx.device, k)
    _run_compiled(
        ckey,
        launch,
        (qx.reshape(-1).view(torch.int32), qp.view(-1).view(torch.int32)),
        (0, 1),
        (m, tiles, _stream(qx)),
    )
    return qp


# ===========================================================================
# Deliverable 1: `VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2` (`M = 1..2048`)
# ===========================================================================


@dataclass(frozen=True)
class XtxSwigluV2Config:
    """Unified schedule descriptor for `XTX_FUSED_SWIGLU_V2` across `M = 1..2048`."""

    family: str  # "dot" | "small" | "unpacked_lds" | "iu4"
    # dot: rows_cap in {1,2,4}, waves_n in {1,2}
    # small: tiles_m in {1,2}, waves_n in {2,4,6,8}
    # unpacked_lds: bm, bn_out, waves_m, waves_n, k_stage, group_n
    # iu4: tiles_m, waves_m, waves_n, lead, band_rows
    rows_cap: int = 1
    tiles_m: int = 1
    bm: int = 64
    bn_out: int = 64
    waves_m: int = 2
    waves_n: int = 4
    k_stage: int = 64
    group_n: int = 4
    lead: int = 1
    band_rows: int = 256
    w_hint: int = 0


XTX_SWIGLU_V2_M16_SWEEP: tuple[tuple[str, XtxSwigluV2Config], ...] = (
    ("sw_small_m16_wn2_h0", XtxSwigluV2Config("small", tiles_m=1, waves_n=2, w_hint=0)),
    ("sw_small_m16_wn4_h0", XtxSwigluV2Config("small", tiles_m=1, waves_n=4, w_hint=0)),
    ("sw_small_m16_wn4_h2", XtxSwigluV2Config("small", tiles_m=1, waves_n=4, w_hint=2)),
    ("sw_small_m16_wn6_h0", XtxSwigluV2Config("small", tiles_m=1, waves_n=6, w_hint=0)),
    ("sw_small_m16_wn8_h0", XtxSwigluV2Config("small", tiles_m=1, waves_n=8, w_hint=0)),
    ("sw_small_m16_wn8_h2", XtxSwigluV2Config("small", tiles_m=1, waves_n=8, w_hint=2)),
)

XTX_SWIGLU_V2_M32_SWEEP: tuple[tuple[str, XtxSwigluV2Config], ...] = (
    ("sw_small_m32_wn4_h0", XtxSwigluV2Config("small", tiles_m=2, waves_n=4, w_hint=0)),
    ("sw_small_m32_wn4_h2", XtxSwigluV2Config("small", tiles_m=2, waves_n=4, w_hint=2)),
    ("sw_small_m32_wn8_h0", XtxSwigluV2Config("small", tiles_m=2, waves_n=8, w_hint=0)),
    (
        "sw_ulds_32x64_w2x4",
        XtxSwigluV2Config(
            "unpacked_lds",
            bm=32,
            bn_out=64,
            waves_m=2,
            waves_n=4,
            k_stage=64,
            group_n=2,
        ),
    ),
    (
        "sw_ulds_32x32_w2x2",
        XtxSwigluV2Config(
            "unpacked_lds",
            bm=32,
            bn_out=32,
            waves_m=2,
            waves_n=2,
            k_stage=64,
            group_n=2,
        ),
    ),
    (
        "sw_iu4_tm2_w1x4_l1",
        XtxSwigluV2Config("iu4", tiles_m=2, waves_m=1, waves_n=4, lead=1),
    ),
)

XTX_SWIGLU_V2_LARGEM_SWEEP: tuple[tuple[str, XtxSwigluV2Config], ...] = (
    (
        "sw_ulds_64x32_w2x2_ks64",
        XtxSwigluV2Config(
            "unpacked_lds",
            bm=64,
            bn_out=32,
            waves_m=2,
            waves_n=2,
            k_stage=64,
            group_n=2,
        ),
    ),
    (
        "sw_ulds_64x64_w2x4_ks64",
        XtxSwigluV2Config(
            "unpacked_lds",
            bm=64,
            bn_out=64,
            waves_m=2,
            waves_n=4,
            k_stage=64,
            group_n=2,
        ),
    ),
    (
        "sw_ulds_128x32_w4x2_ks64",
        XtxSwigluV2Config(
            "unpacked_lds",
            bm=128,
            bn_out=32,
            waves_m=4,
            waves_n=2,
            k_stage=64,
            group_n=2,
        ),
    ),
    (
        "sw_ulds_128x64_w4x4_ks64",
        XtxSwigluV2Config(
            "unpacked_lds",
            bm=128,
            bn_out=64,
            waves_m=4,
            waves_n=4,
            k_stage=64,
            group_n=4,
        ),
    ),
    (
        "sw_ulds_128x64_w4x4_ks128",
        XtxSwigluV2Config(
            "unpacked_lds",
            bm=128,
            bn_out=64,
            waves_m=4,
            waves_n=4,
            k_stage=128,
            group_n=4,
        ),
    ),
    (
        "sw_iu4_tm2_w1x4_l1",
        XtxSwigluV2Config("iu4", tiles_m=2, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "sw_iu4_tm3_w1x4_l1",
        XtxSwigluV2Config("iu4", tiles_m=3, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "sw_iu4_tm4_w1x4_l1",
        XtxSwigluV2Config("iu4", tiles_m=4, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "sw_iu4_tm4_w1x4_l2",
        XtxSwigluV2Config("iu4", tiles_m=4, waves_m=1, waves_n=4, lead=2),
    ),
    (
        "sw_iu4_tm4_w1x8_l1",
        XtxSwigluV2Config("iu4", tiles_m=4, waves_m=1, waves_n=8, lead=1),
    ),
)


# ---------------------------------------------------------------------------
# 1A. Tiny-M (`1 <= M <= 4`) Pipelined `v_dot4` Ping-Pong Fused SwiGLU
# ---------------------------------------------------------------------------


def _get_swiglu_dot_launcher(
    k: int,
    rows_cap: int,
    waves_n: int,
    seg_parts: int,
    single_round: bool,
    w_hint: int,
    _strip_barrier: bool = False,
):
    key = (
        "xtx_v2_swiglu_dot",
        k,
        rows_cap,
        waves_n,
        seg_parts,
        single_round,
        w_hint,
        _strip_barrier,
    )
    if key in _builders:
        return _builders[key]

    assert rows_cap in (1, 2, 4)
    assert waves_n in (1, 2)
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    THREADS = 32 * waves_n
    PEAK_LDS_ELEMS = waves_n * rows_cap if waves_n > 1 else 0
    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"xtx_v2_swiglu_dot_k{k}_r{rows_cap}_wn{waves_n}"
        f"_s{seg_parts}_h{w_hint}_{sr_tag}" + ("_noracebar" if _strip_barrier else "")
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        qx_ptr = _buf_ptr(qx)
        xs_ptr = _buf_ptr(xs)
        sx_ptr = _buf_ptr(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        of_rsrc = _buf_rsrc(off)
        h_base = _base(h_out)
        peaks_base = _base(peaks)

        if fx.const_expr(PEAK_LDS_ELEMS > 0):
            shared = fx.SharedAllocator()
            pk_lds = shared.allocate(fx.Array[fx.Int32, PEAK_LDS_ELEMS, 16]).peek()
            pk_ptr = fx.to_llvm_ptr(pk_lds.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        gn_u = fx.Uint32(_raw(grid_n))
        last_row = m_u - 1
        half_n = n_u >> 1
        half_strips32 = half_n >> 5

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        wn = _uniform(tid >> 5) if fx.const_expr(waves_n > 1) else fx.Uint32(0)
        blk_n = fx.Uint32(fx.block_idx.x)

        raw_strip = blk_n * waves_n + wn
        strip_ok = raw_strip < half_strips32
        g_strip = _min(raw_strip, half_strips32 - 1)
        u_strip = g_strip + half_strips32

        w_soff_g = _uniform(g_strip * (16 * k))
        w_soff_u = _uniform(u_strip * (16 * k))
        w_voff = lane * 16
        f_soff_g = _uniform(g_strip * (groups * 64))
        f_soff_u = _uniform(u_strip * (groups * 64))
        f_voff = lane * 2

        rows_u = [_min(fx.Uint32(r), last_row) for r in fx.range_constexpr(rows_cap)]
        qx_row_dws = [
            _uniform_i32(rows_u[r] * (k // 4)) for r in fx.range_constexpr(rows_cap)
        ]
        sx_row_dws = [
            _uniform_i32(rows_u[r] * groups) for r in fx.range_constexpr(rows_cap)
        ]

        def fetch_w_half(w_soff_base, g_u, half_idx: int):
            soff = _uniform(w_soff_base + g_u * 4096 + half_idx * 2048)
            return [
                _buf_load_v4(qw_rsrc, w_voff + c * 512, soff, w_hint)
                for c in fx.range_constexpr(4)
            ]

        def compute_half_pair(wg_vecs, wu_vecs, g_u, half_idx: int, dots_g, dots_u):
            mask = fx.Uint32(0x0F0F0F0F)
            g_dw = _uniform_i32(fx.Int32(_raw(g_u)) * 64 + half_idx * 32)
            for c in fx.range_constexpr(4):
                wg_v = wg_vecs[c]
                wu_v = wu_vecs[c]
                for sub_half in fx.range_constexpr(2):
                    c_dw = _uniform_i32(g_dw + (c * 8 + sub_half * 4))
                    acts = [
                        _sload4(qx_ptr, _uniform_i32(qx_row_dws[r] + c_dw))
                        for r in fx.range_constexpr(rows_cap)
                    ]
                    for word_i in fx.range_constexpr(2):
                        pg = fx.Uint32(_at(wg_v, sub_half * 2 + word_i))
                        pu = fx.Uint32(_at(wu_v, sub_half * 2 + word_i))
                        lg = _raw(pg & mask)
                        hg = _raw((pg >> 4) & mask)
                        lu = _raw(pu & mask)
                        hu = _raw((pu >> 4) & mask)
                        for r in fx.range_constexpr(rows_cap):
                            a0 = _raw(fx.Int32(acts[r][2 * word_i]))
                            a1 = _raw(fx.Int32(acts[r][2 * word_i + 1]))
                            dots_g[r] = _dot4(lg, a0, dots_g[r])
                            dots_g[r] = _dot4(hg, a1, dots_g[r])
                            dots_u[r] = _dot4(lu, a0, dots_u[r])
                            dots_u[r] = _dot4(hu, a1, dots_u[r])
                    fx.rocdl.sched_barrier(0)
            return dots_g, dots_u

        part_g = fx.make_rmem_tensor(rows_cap, fx.Float32)
        part_u = fx.make_rmem_tensor(rows_cap, fx.Float32)
        total_g = fx.make_rmem_tensor(rows_cap if seg_parts > 1 else 1, fx.Float32)
        total_u = fx.make_rmem_tensor(rows_cap if seg_parts > 1 else 1, fx.Float32)
        part_g.fill(0)
        part_u.fill(0)
        total_g.fill(0)
        total_u.fill(0)

        w_qg = fx.make_rmem_tensor(16, fx.Int32)
        w_qu = fx.make_rmem_tensor(16, fx.Int32)
        _save_v4_list(w_qg, 0, fetch_w_half(w_soff_g, fx.Uint32(0), 0))
        _save_v4_list(w_qu, 0, fetch_w_half(w_soff_u, fx.Uint32(0), 0))
        g_last = fx.Uint32(groups - 1)

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            g_f_off = _uniform(g_u * 64)
            sx_f = [
                fx.Float32(
                    llvm.sitofp(
                        _ty("f32"),
                        _raw(
                            _sload1(
                                sx_ptr,
                                _uniform_i32(sx_row_dws[r] + fx.Int32(_raw(g_u))),
                            )
                        ),
                    )
                )
                for r in fx.range_constexpr(rows_cap)
            ]

            # Half 0: consume (wg0, wu0) while prefetching (wg1, wu1) (0 vmcnt(0), 0
            # SGPR spills!)
            wg0 = _load_v4_list(w_qg, 0, 4)
            wu0 = _load_v4_list(w_qu, 0, 4)
            _save_v4_list(w_qg, 0, fetch_w_half(w_soff_g, g_u, 1))
            _save_v4_list(w_qu, 0, fetch_w_half(w_soff_u, g_u, 1))
            fx.rocdl.sched_barrier(0)
            dots_g = [_raw(fx.Int32(0)) for _ in fx.range_constexpr(rows_cap)]
            dots_u = [_raw(fx.Int32(0)) for _ in fx.range_constexpr(rows_cap)]
            dots_g, dots_u = compute_half_pair(wg0, wu0, g_u, 0, dots_g, dots_u)

            # Half 1: issue (ws, off) BEFORE prefetching next group's (wg0, wu0) ->
            # vmcnt(8)!
            wg1 = _load_v4_list(w_qg, 0, 4)
            wu1 = _load_v4_list(w_qu, 0, 4)
            ws_g = _buf_load_f16(ws_rsrc, f_voff, _uniform(f_soff_g + g_f_off), 0)
            of_g = _buf_load_f16(of_rsrc, f_voff, _uniform(f_soff_g + g_f_off), 0)
            ws_u = _buf_load_f16(ws_rsrc, f_voff, _uniform(f_soff_u + g_f_off), 0)
            of_u = _buf_load_f16(of_rsrc, f_voff, _uniform(f_soff_u + g_f_off), 0)
            fx.rocdl.sched_barrier(0)
            _save_v4_list(w_qg, 0, fetch_w_half(w_soff_g, g_nxt, 0))
            _save_v4_list(w_qu, 0, fetch_w_half(w_soff_u, g_nxt, 0))
            fx.rocdl.sched_barrier(0)
            dots_g, dots_u = compute_half_pair(wg1, wu1, g_u, 1, dots_g, dots_u)
            for r in fx.range_constexpr(rows_cap):
                vg = _fma(of_g, sx_f[r], fx.Float32(llvm.sitofp(_ty("f32"), dots_g[r])))
                part_g[r] = _fma(ws_g, vg, fx.Float32(part_g[r]))
                vu = _fma(of_u, sx_f[r], fx.Float32(llvm.sitofp(_ty("f32"), dots_u[r])))
                part_u[r] = _fma(ws_u, vu, fx.Float32(part_u[r]))

            if fx.const_expr(len(ends) > 1):
                if g_u == ends[0]:
                    for r in fx.range_constexpr(rows_cap):
                        total_g[r] = fx.Float32(part_g[r])
                        total_u[r] = fx.Float32(part_u[r])
                        part_g[r] = fx.Float32(0)
                        part_u[r] = fx.Float32(0)
                else:
                    is_end = g_u == ends[1]
                    for e_i in fx.range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == ends[e_i])
                    if is_end:
                        for r in fx.range_constexpr(rows_cap):
                            total_g[r] = fx.Float32(total_g[r]) + fx.Float32(part_g[r])
                            total_u[r] = fx.Float32(total_u[r]) + fx.Float32(part_u[r])
                            part_g[r] = fx.Float32(0)
                            part_u[r] = fx.Float32(0)

        res_g = total_g if len(ends) > 1 else part_g
        res_u = total_u if len(ends) > 1 else part_u
        out_col = g_strip * 32 + lane

        for r in fx.range_constexpr(rows_cap):
            xs_v = _sload1(xs_ptr, _uniform_i32(rows_u[r])).bitcast(fx.Float32)
            h_raw, h_val = _swiglu_bf16(res_g[r], res_u[r], xs_v, single_round)
            if (fx.Uint32(r) < m_u) & strip_ok:
                llvm.store(
                    h_raw,
                    _gep(h_base, (fx.Uint32(r) * half_n + out_col) * 2),
                    alignment=2,
                )
            p_val = fx.Float32(
                llvm.select(
                    _raw(strip_ok), llvm.intr_fabs(_raw(h_val)), _raw(fx.Float32(0.0))
                )
            )
            for shift in fx.range_constexpr(5):
                peer = fx.gpu.shuffle_xor(p_val, 1 << shift, 32)
                p_val = fx.Float32(llvm.intr_maxnum(_raw(p_val), _raw(peer)))
            if fx.const_expr(waves_n == 1):
                if (lane == 0) & (fx.Uint32(r) < m_u):
                    llvm.store(
                        _raw(p_val),
                        _gep(peaks_base, (fx.Uint32(r) * gn_u + blk_n) * 4),
                        alignment=4,
                    )
            else:
                if lane == 0:
                    llvm.store(
                        _raw(p_val),
                        _gep(pk_ptr, (wn * rows_cap + r) * 4),
                        alignment=4,
                    )

        if fx.const_expr(waves_n > 1):
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()
            if (wn == 0) & (lane < rows_cap):
                p_acc = fx.Float32(_load(_gep(pk_ptr, lane * 4), _ty("f32"), 4))
                for w_i in fx.range_constexpr(1, waves_n):
                    other = fx.Float32(
                        _load(_gep(pk_ptr, (w_i * rows_cap + lane) * 4), _ty("f32"), 4)
                    )
                    p_acc = fx.Float32(llvm.intr_maxnum(_raw(p_acc), _raw(other)))
                if lane < m_u:
                    llvm.store(
                        _raw(p_acc),
                        _gep(peaks_base, (lane * gn_u + blk_n) * 4),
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_n).launch(
            grid=(grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


# ---------------------------------------------------------------------------
# 1B. Small-M (`5 <= M <= 32`) Ping-Pong Full-Group Burst Fused SwiGLU
# ---------------------------------------------------------------------------


def _get_swiglu_small_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    seg_parts: int,
    single_round: bool,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Low-VGPR (`<= 94` VGPR = `16` w/SIMD at `M<=16`) Ping-Pong Burst SwiGLU."""
    key = (
        "xtx_v2_swiglu_small",
        k,
        tiles_m,
        waves_n,
        seg_parts,
        single_round,
        w_hint,
        _strip_barrier,
    )
    if key in _builders:
        return _builders[key]

    assert tiles_m in (1, 2)
    assert waves_n in (2, 4, 6, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    N_X_CHUNKS = R * 16
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    X_EXACT = X_ITERS * THREADS == N_X_CHUNKS

    SX_BUF_BYTES = R * 256
    EP_BF16_BYTES = waves_n * R * 32
    EP_PEAK_BYTES = waves_n * R * 4
    CELLS = tiles_m * 8
    TOTAL_IN_LDS = (
        seg_parts > 1
        and tiles_m == 2
        and (2 * SX_BUF_BYTES + waves_n * 2 * CELLS * 32 * 4 <= 64 * 1024)
    )
    TOTAL_LDS_OFF = 2 * SX_BUF_BYTES
    TOTAL_LDS_BYTES = (waves_n * 2 * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(2 * SX_BUF_BYTES + TOTAL_LDS_BYTES, EP_BF16_BYTES + EP_PEAK_BYTES)
    LDS_DW = LDS_BYTES // 4

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"xtx_v2_swiglu_small_k{k}_m{R}_bn{16 * waves_n}"
        f"_w{waves_n}_s{seg_parts}_h{w_hint}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        xs_rsrc = _buf_rsrc(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        h_rsrc = _buf_rsrc(h_out)
        peaks_base = _base(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        grid_n_u = fx.Uint32(_raw(grid_n))
        last_row = m_u - 1
        half_n = n_u >> 1
        half_tiles16 = n_u >> 5
        half_strips32 = n_u >> 6

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave_n = _uniform(tid >> 5)
        blk_n = fx.Uint32(fx.block_idx.x)
        row0 = fx.Uint32(fx.block_idx.y) * R

        raw_out_tile16 = blk_n * waves_n + wave_n
        tile_ok = raw_out_tile16 < half_tiles16
        out_tile16 = _min(raw_out_tile16, half_tiles16 - 1)
        gate_strip32 = out_tile16 >> 1
        sub16 = out_tile16 & 1
        up_strip32 = gate_strip32 + half_strips32

        w_soff_g = gate_strip32 * (16 * k) + sub16 * 256
        w_soff_u = up_strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16

        f_dw_g = _uniform_i32(gate_strip32 * (groups * 16) + sub16 * 8)
        f_dw_u = _uniform_i32(up_strip32 * (groups * 16) + sub16 * 8)

        PRECOMP_X = X_ITERS <= 1
        x_voffs, x_lds_offs, x_guards = [], [], []
        if fx.const_expr(PRECOMP_X):
            for it in fx.range_constexpr(X_ITERS):
                idx = tid + it * THREADS
                if fx.const_expr(X_EXACT):
                    c_idx = idx
                    valid = None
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

        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_x(g):
            soff = g * GROUP
            if fx.const_expr(PRECOMP_X):
                return [_buf_load_v4(qx_rsrc, vo, soff, 0) for vo in x_voffs]
            out = []
            for it in fx.range_constexpr(X_ITERS):
                idx = tid + it * THREADS
                c_idx = (
                    idx
                    if fx.const_expr(X_EXACT)
                    else _min(idx, fx.Uint32(N_X_CHUNKS - 1))
                )
                xr = c_idx >> 4
                xk = c_idx & 15
                src_r = _min(row0 + xr, last_row)
                out.append(_buf_load_v4(qx_rsrc, src_r * k + xk * 16, soff, 0))
            return out

        def commit_x(base_b, x_vecs):
            for it in fx.range_constexpr(X_ITERS):
                if fx.const_expr(PRECOMP_X):
                    if fx.const_expr(x_guards[it] is None):
                        llvm.store(
                            x_vecs[it],
                            _gep(lds_ptr, x_lds_offs[it] + base_b),
                            alignment=16,
                        )
                    else:
                        if x_guards[it]:
                            llvm.store(
                                x_vecs[it],
                                _gep(lds_ptr, x_lds_offs[it] + base_b),
                                alignment=16,
                            )
                else:
                    idx = tid + it * THREADS
                    c_idx = (
                        idx
                        if fx.const_expr(X_EXACT)
                        else _min(idx, fx.Uint32(N_X_CHUNKS - 1))
                    )
                    xr = c_idx >> 4
                    xk = c_idx & 15
                    swiz_k = xk ^ (xr & 7)
                    if fx.const_expr(X_EXACT):
                        llvm.store(
                            x_vecs[it],
                            _gep(lds_ptr, (xr * 16 + swiz_k) * 16 + base_b),
                            alignment=16,
                        )
                    else:
                        if idx < N_X_CHUNKS:
                            llvm.store(
                                x_vecs[it],
                                _gep(lds_ptr, (xr * 16 + swiz_k) * 16 + base_b),
                                alignment=16,
                            )

        def fetch_w_p(w_soff_base, g, p: int):
            return _buf_load_v4(
                qw_rsrc, w_voff + p * 1024, w_soff_base + g * 4096, w_hint
            )

        def fetch_f_stream(f_dw_base, g):
            return _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g)) * 16)
            )

        def fetch_sx(g):
            soff = g * 4
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
        part_g = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_u = fx.make_rmem_tensor(CELLS, fx.Float32)
        total_g = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        total_u = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part_g.fill(0)
        part_u.fill(0)
        total_g.fill(0)
        total_u.fill(0)

        # 2-deep K64 rolling weight ring (8 VGPRs instead of 32 VGPRs -> <=94 VGPRs / 16
        # w/SIMD!)
        g_last = fx.Uint32(groups - 1)
        w_q = fx.make_rmem_tensor(8, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        x0 = fetch_x(fx.Uint32(0))
        sx0 = fetch_sx(fx.Uint32(0))
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])
        _save_v4(w_q, 0, fetch_w_p(w_soff_g, fx.Uint32(0), 0))
        _save_v4(w_q, 4, fetch_w_p(w_soff_g, fx.Uint32(0), 1))
        commit_x(fx.Uint32(0), x0)
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()

        sub_swiz = sub & 7
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = TOTAL_LDS_OFF + wave_n * (2 * CELLS * 32 * 4) + lane * 4

        def _wmma_chunk(w_pair, p: int, buf_b, dots):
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
                    dots[rm] = _wmma_iu8_wx(w_even, xb, dots[rm])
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
                    dots[rm] = _wmma_iu8_wx(w_odd, xb, dots[rm])
                fx.rocdl.sched_barrier(0)
            return dots

        def _dequant_acc(dots, ws_cur, of_cur, sx_f, part_dst):
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    val = _fma(z_of, sx_f[rm], dot_f)
                    cell = rm * 8 + v
                    part_dst[cell] = _fma(w_sc, val, fx.Float32(part_dst[cell]))

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * SX_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * SX_BUF_BYTES
            g_nxt = _min(g_u + 1, g_last)

            # Phase A: compute gate(g) with 2-deep K64 ring prefetching gate[2,3] ->
            # up[0,1]
            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]
            wsg_cur, ofg_cur = fetch_f_stream(f_dw_g, g_u)
            dots_g = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                slot = (p & 1) * 4
                wp = _load_v4(w_q, slot)
                if fx.const_expr(p < 2):
                    _save_v4(w_q, slot, fetch_w_p(w_soff_g, g_u, p + 2))
                else:
                    _save_v4(w_q, slot, fetch_w_p(w_soff_u, g_u, p - 2))
                fx.rocdl.sched_barrier(0)
                dots_g = _wmma_chunk(wp, p, buf_b, dots_g)
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            _dequant_acc(dots_g, wsg_cur, ofg_cur, sx_f, part_g)

            # Phase B: compute up(g); issue x(g+1) + sx(g+1) BEFORE up[2,3] ->
            # gate(g+1)[0,1]
            wsu_cur, ofu_cur = fetch_f_stream(f_dw_u, g_u)
            x_nxt = fetch_x(g_nxt)
            sx_n = fetch_sx(g_nxt)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])
            fx.rocdl.sched_barrier(0)
            dots_u = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                slot = (p & 1) * 4
                wp = _load_v4(w_q, slot)
                if fx.const_expr(p < 2):
                    _save_v4(w_q, slot, fetch_w_p(w_soff_u, g_u, p + 2))
                else:
                    _save_v4(w_q, slot, fetch_w_p(w_soff_g, g_nxt, p - 2))
                fx.rocdl.sched_barrier(0)
                dots_u = _wmma_chunk(wp, p, buf_b, dots_u)
            _dequant_acc(dots_u, wsu_cur, ofu_cur, sx_f, part_u)

            if fx.const_expr(len(ends) > 1):
                if fx.const_expr(TOTAL_IN_LDS):
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part_g[cell])),
                                _gep(lds_ptr, tot_lds_base + cell * 128),
                                alignment=4,
                            )
                            llvm.store(
                                _raw(fx.Float32(part_u[cell])),
                                _gep(lds_ptr, tot_lds_base + (CELLS + cell) * 128),
                                alignment=4,
                            )
                            part_g[cell] = fx.Float32(0)
                            part_u[cell] = fx.Float32(0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                tg = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + cell * 128),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(tg + fx.Float32(part_g[cell])),
                                    _gep(lds_ptr, tot_lds_base + cell * 128),
                                    alignment=4,
                                )
                                tu = fx.Float32(
                                    _load(
                                        _gep(
                                            lds_ptr, tot_lds_base + (CELLS + cell) * 128
                                        ),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(tu + fx.Float32(part_u[cell])),
                                    _gep(lds_ptr, tot_lds_base + (CELLS + cell) * 128),
                                    alignment=4,
                                )
                                part_g[cell] = fx.Float32(0)
                                part_u[cell] = fx.Float32(0)
                else:
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            total_g[cell] = fx.Float32(part_g[cell])
                            total_u[cell] = fx.Float32(part_u[cell])
                            part_g[cell] = fx.Float32(0)
                            part_u[cell] = fx.Float32(0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                total_g[cell] = fx.Float32(total_g[cell]) + fx.Float32(
                                    part_g[cell]
                                )
                                total_u[cell] = fx.Float32(total_u[cell]) + fx.Float32(
                                    part_u[cell]
                                )
                                part_g[cell] = fx.Float32(0)
                                part_u[cell] = fx.Float32(0)

            commit_x(nxt_b, x_nxt)
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()

        if fx.const_expr(TOTAL_IN_LDS):
            for cell in fx.range_constexpr(CELLS):
                part_g[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + cell * 128), _ty("f32"), 4)
                )
                part_u[cell] = fx.Float32(
                    _load(
                        _gep(lds_ptr, tot_lds_base + (CELLS + cell) * 128),
                        _ty("f32"),
                        4,
                    )
                )
            _lds_barrier()
        res_g = total_g if USE_TOTAL_RMEM else part_g
        res_u = total_u if USE_TOTAL_RMEM else part_u

        wave_lds_base = wave_n * (R * 32)
        peak_lds_base = EP_BF16_BYTES + wave_n * (R * 4)
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + sub
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min(row0 + r_in_wg, last_row) * 4, fx.Int32(0), 0
                    ),
                )
            )
            row_lds = wave_lds_base + r_in_wg * 32
            row_peak = fx.Float32(0.0)
            for v in fx.range_constexpr(8):
                cell = rm * 8 + v
                h_raw, h_val = _swiglu_bf16(
                    res_g[cell], res_u[cell], xs_v, single_round
                )
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(h_raw, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2)
                row_peak = fx.Float32(
                    llvm.intr_maxnum(_raw(row_peak), llvm.intr_fabs(_raw(h_val)))
                )
            peer_p = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = fx.Float32(llvm.intr_maxnum(_raw(row_peak), _raw(peer_p)))
            row_peak = fx.Float32(
                llvm.select(_raw(tile_ok), _raw(row_peak), _raw(fx.Float32(0.0)))
            )
            if half == 0:
                llvm.store(
                    _raw(row_peak),
                    _gep(lds_ptr, peak_lds_base + r_in_wg * 4),
                    alignment=4,
                )
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()

        ep_row_in_tile = lane >> 1
        ep_half_col = lane & 1
        col_byte_base = (out_tile16 * 16 + ep_half_col * 8) * 2
        row_stride_b = half_n * 2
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
                    v4_bf16, h_rsrc, out_row * row_stride_b + col_byte_base, fx.Int32(0)
                )

        if wave_n == 0:  # noqa: SIM102
            if lane < R:
                out_row = row0 + lane
                p_val = fx.Float32(
                    _load(_gep(lds_ptr, EP_BF16_BYTES + lane * 4), _ty("f32"), 4)
                )
                for w_i in fx.range_constexpr(1, waves_n):
                    other_p = fx.Float32(
                        _load(
                            _gep(lds_ptr, EP_BF16_BYTES + (w_i * R + lane) * 4),
                            _ty("f32"),
                            4,
                        )
                    )
                    p_val = fx.Float32(llvm.intr_maxnum(_raw(p_val), _raw(other_p)))
                if out_row < m_u:
                    llvm.store(
                        _raw(p_val),
                        _gep(peaks_base, (out_row * grid_n_u + blk_n) * 4),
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


# ---------------------------------------------------------------------------
# 1C. Mid-M (`33 <= M <= 255`) Unpacked-in-LDS Paired `(gate, up)` `iu8` SwiGLU
# ---------------------------------------------------------------------------


def _get_swiglu_unpacked_lds_launcher(
    k: int,
    bm: int,
    bn_out: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    seg_parts: int,
    single_round: bool,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Unpacked-in-LDS paired `(gate, up)` `iu8` SwiGLU (`0` inner unpack, `0`
    permlanex16)."""
    key = (
        "xtx_v2_swiglu_ulds",
        k,
        bm,
        bn_out,
        waves_m,
        waves_n,
        k_stage,
        group_n,
        seg_parts,
        single_round,
        w_hint,
        _strip_barrier,
    )
    if key in _builders:
        return _builders[key]

    assert k_stage in (64, 128)
    assert bm % (16 * waves_m) == 0
    assert bn_out % (16 * waves_n) == 0

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    BN_OUT_TILES = bn_out // 16
    TN_PAIR = BN_OUT_TILES // waves_n
    TOTAL_TILES = 2 * BN_OUT_TILES

    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    B_UNITS = K_BLK32 * TOTAL_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    B_HALF = B_PER_WAVE // 2

    # Unpacked UINT8 panel: [2 k16, 16 cols, 16 B] = 512 B -> 0 bank conflicts, 0 inner
    # unpack!
    PANEL_BYTES = 512
    STAGE_BYTES = K_BLK32 * TOTAL_TILES * PANEL_BYTES
    HOLD_DW = B_PER_WAVE * 2
    CELLS = TM * TN_PAIR * 2 * 8

    EP_BF16_BYTES = WAVES * 512
    EP_PEAK_BYTES = bm * waves_n * 4
    EP_LDS_BYTES = EP_BF16_BYTES + EP_PEAK_BYTES
    TOTAL_IN_LDS = seg_parts > 1 and (
        2 * STAGE_BYTES + WAVES * CELLS * 32 * 4 <= 64 * 1024
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_OFF = 2 * STAGE_BYTES
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(2 * STAGE_BYTES + TOTAL_LDS_BYTES, EP_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"xtx_v2_swiglu_ulds_k{k}_{bm}x{bn_out}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_s{seg_parts}_h{w_hint}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
        qx_rsrc = _buf_rsrc(qx)
        xs_rsrc = _buf_rsrc(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        h_rsrc = _buf_rsrc(h_out)
        peaks_base = _base(peaks)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        gm_u = fx.Uint32(_raw(grid_m))
        gn_u = fx.Uint32(_raw(grid_n))
        last_row = m_u - 1
        half_n = n_u >> 1
        half_tiles16 = half_n >> 4

        pid = fx.Uint32(fx.block_idx.x)
        if fx.const_expr(group_n > 1):
            strip_size = gm_u * group_n
            strip = pid // strip_size
            first_n = strip * group_n
            gsz_n = _min(fx.Uint32(group_n), gn_u - first_n)
            in_strip = pid - first_n * gm_u
            blk_m = _uniform(in_strip // gsz_n)
            blk_n = _uniform(first_n + in_strip % gsz_n)
        else:
            blk_m = _uniform(pid % gm_u)
            blk_n = _uniform(pid // gm_u)

        tid = fx.Uint32(fx.thread_idx.x)
        wave = _uniform(tid >> 5)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        odd = _raw(half == 1)
        wm = _uniform(wave // waves_n) if fx.const_expr(waves_m > 1) else fx.Uint32(0)
        wn = _uniform(wave % waves_n)

        row0 = blk_m * bm
        tile0 = blk_n * BN_OUT_TILES
        band0 = wm * TM
        wtile0 = wn * TN_PAIR

        x_voffs = [
            _min(row0 + (band0 + b) * 16 + sub, last_row) * k
            for b in fx.range_constexpr(TM)
        ]
        sx_voffs = [
            _min(row0 + (band0 + b) * 16 + sub, last_row) * (groups * 4)
            for b in fx.range_constexpr(TM)
        ]

        # Coalesced 256B `buffer_load_b64` weight staging (0 permlanex16!).
        w_voff = sub * 16 + half * 8
        w_unit_soffs = []
        w_lds_panel_offs = []
        for c in fx.range_constexpr(B_PER_WAVE):
            u = (
                _uniform(wave * B_PER_WAVE + c)
                if fx.const_expr(B_PER_WAVE > 1)
                else wave
            )
            u_k32 = _uniform(u // TOTAL_TILES)
            u_ltile = _uniform(u % TOTAL_TILES)
            u_is_up = _uniform(u_ltile // BN_OUT_TILES)
            u_t = _uniform(u_ltile % BN_OUT_TILES)
            tl_gate = _min(tile0 + u_t, half_tiles16 - 1)
            tl_glob = _uniform(tl_gate + u_is_up * half_tiles16)
            w_unit_soffs.append(
                _uniform((tl_glob >> 1) * (16 * k) + u_k32 * 512 + (tl_glob & 1) * 256)
            )
            w_lds_panel_offs.append(
                _uniform((u_k32 * TOTAL_TILES + u_ltile) * PANEL_BYTES)
            )

        w_rd_g_voff = wtile0 * PANEL_BYTES + sub * 16
        w_rd_u_voff = (BN_OUT_TILES + wtile0) * PANEL_BYTES + sub * 16

        hold = fx.make_rmem_tensor(HOLD_DW, fx.Int32)

        def wfetch_range(g_u, s_idx_u, c_lo: int, c_hi: int):
            stage_soff = _uniform(g_u * 4096 + s_idx_u * (K_BLK32 * 512))
            for c in fx.range_constexpr(c_lo, c_hi):
                v2 = _buf_load_v2(
                    qw_rsrc, w_voff, _uniform(w_unit_soffs[c] + stage_soff), w_hint
                )
                hold[c * 2 + 0] = fx.Int32(_at(v2, 0))
                hold[c * 2 + 1] = fx.Int32(_at(v2, 1))

        def wfetch_all(g_u, s_idx_u):
            wfetch_range(g_u, s_idx_u, 0, B_PER_WAVE)

        def wstore(buf_b):
            l16 = lane * 16
            for c in fx.range_constexpr(B_PER_WAVE):
                w0 = _raw(fx.Int32(hold[c * 2 + 0]))
                w1 = _raw(fx.Int32(hold[c * 2 + 1]))
                unpacked = _unpack_2words(w0, w1)
                llvm.store(
                    unpacked,
                    _gep(lds_ptr, buf_b + w_lds_panel_offs[c] + l16),
                    alignment=16,
                )

        def load_x_band(g_u, k16_byte_off: int, b: int):
            return _buf_load_v4(
                qx_rsrc, x_voffs[b], _uniform(g_u * GROUP + k16_byte_off), 0
            )

        def load_sx_band(g_u, b: int):
            return _buf_load_i32(sx_rsrc, sx_voffs[b], _uniform(g_u * 4), 0)

        def pf_target(g_u, g_nxt, s_idx: int):
            if fx.const_expr(s_idx + 2 < STAGES_PER_G):
                return g_u, fx.Uint32(s_idx + 2)
            return g_nxt, fx.Uint32((s_idx + 2) - STAGES_PER_G)

        def dequant_group(g_u, acc, sx_raw, part):
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_raw[b]))
                for b in fx.range_constexpr(TM)
            ]
            g_f_dw = _uniform_i32(fx.Int32(_raw(g_u)) * 16)
            for j in fx.range_constexpr(TN_PAIR):
                tl_g = _min(tile0 + wtile0 + j, half_tiles16 - 1)
                tl_u = _uniform(tl_g + half_tiles16)
                for pair_k, tl in ((0, tl_g), (1, tl_u)):
                    f_dw = _uniform_i32(
                        fx.Int32(_raw(tl >> 1)) * (groups * 16)
                        + g_f_dw
                        + fx.Int32(_raw(tl & 1)) * 8
                    )
                    for half_v in fx.range_constexpr(2):
                        h_dw = _uniform_i32(f_dw + half_v * 4)
                        ws_4 = _sload4(ws_ptr, h_dw)
                        of_4 = _sload4(of_ptr, h_dw)
                        for v_sub in fx.range_constexpr(4):
                            v = half_v * 4 + v_sub
                            w_sc = _select_f16_from_word(fx.Int32(ws_4[v_sub]), odd)
                            z_of = _select_f16_from_word(fx.Int32(of_4[v_sub]), odd)
                            for b in fx.range_constexpr(TM):
                                c_idx = (b * TN_PAIR + j) * 2 + pair_k
                                dot_f = fx.Float32(
                                    llvm.sitofp(_ty("f32"), _at(acc[c_idx], v))
                                )
                                part[c_idx * 8 + v] = _fma(
                                    w_sc,
                                    _fma(z_of, sx_f[b], dot_f),
                                    fx.Float32(part[c_idx * 8 + v]),
                                )
                        fx.rocdl.sched_barrier(0)

        def run_stage(g_u, g_nxt, s_idx: int, cur_b, nxt_b, acc, is_last: bool):
            k_base_b = s_idx * k_stage
            rx = [load_x_band(g_u, k_base_b, b) for b in fx.range_constexpr(TM)]
            fx.rocdl.sched_barrier(0)
            wstore(nxt_b)
            fx.rocdl.sched_barrier(0)
            sx_raw = [None] * TM
            g_pf, s_pf = pf_target(g_u, g_nxt, s_idx)

            N_K16 = K_BLK32 * 2
            if fx.const_expr(TM == 2 and TN_PAIR == 1):
                for k16_i in fx.range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = cur_b + k32 * TOTAL_TILES * PANEL_BYTES + k16 * 256
                    bw_g = _load(_gep(lds_ptr, p_off + w_rd_g_voff), _vec(4, "i32"), 16)
                    bw_u = _load(_gep(lds_ptr, p_off + w_rd_u_voff), _vec(4, "i32"), 16)
                    fx.rocdl.sched_barrier(0)

                    acc[0] = _wmma_iu8_wx(bw_g, rx[0], acc[0])
                    acc[1] = _wmma_iu8_wx(bw_u, rx[0], acc[1])
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx[0] = load_x_band(g_u, k_base_b + (k16_i + 1) * 16, 0)
                    else:
                        if fx.const_expr(is_last):
                            sx_raw[0] = load_sx_band(g_u, 0)
                        if fx.const_expr(B_PER_WAVE == 1):
                            if fx.const_expr(not is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, 0, B_HALF)
                    fx.rocdl.sched_barrier(0)

                    acc[2] = _wmma_iu8_wx(bw_g, rx[1], acc[2])
                    acc[3] = _wmma_iu8_wx(bw_u, rx[1], acc[3])
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx[1] = load_x_band(g_u, k_base_b + (k16_i + 1) * 16, 1)
                    else:
                        if fx.const_expr(is_last):
                            sx_raw[1] = load_sx_band(g_u, 1)
                        if fx.const_expr(B_PER_WAVE == 1):
                            if fx.const_expr(is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, B_HALF, B_PER_WAVE)
                    fx.rocdl.sched_barrier(0)
            else:
                for k16_i in fx.range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = cur_b + k32 * TOTAL_TILES * PANEL_BYTES + k16 * 256
                    rx_nxt = None
                    for j in fx.range_constexpr(TN_PAIR):
                        for pair_k, base_rd in ((0, w_rd_g_voff), (1, w_rd_u_voff)):
                            bw = _load(
                                _gep(lds_ptr, p_off + base_rd + j * PANEL_BYTES),
                                _vec(4, "i32"),
                                16,
                            )
                            if fx.const_expr(j == 0 and pair_k == 0):
                                if fx.const_expr(k16_i + 1 < N_K16):
                                    rx_nxt = [
                                        load_x_band(g_u, k_base_b + (k16_i + 1) * 16, b)
                                        for b in fx.range_constexpr(TM)
                                    ]
                                else:
                                    if fx.const_expr(is_last):
                                        sx_raw = [
                                            load_sx_band(g_u, b)
                                            for b in fx.range_constexpr(TM)
                                        ]
                                    wfetch_all(g_pf, s_pf)
                            fx.rocdl.sched_barrier(0)
                            for b in fx.range_constexpr(TM):
                                c_idx = (b * TN_PAIR + j) * 2 + pair_k
                                acc[c_idx] = _wmma_iu8_wx(bw, rx[b], acc[c_idx])
                            fx.rocdl.sched_barrier(0)
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx = rx_nxt
            return acc, sx_raw

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0)
        total.fill(0)
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = fx.Uint32(TOTAL_LDS_OFF) + wave * (CELLS * 128) + lane * 4

        # Prologue: load stage 0 -> LDS[0], barrier, prefetch stage 1
        wfetch_all(fx.Uint32(0), fx.Uint32(0))
        wstore(fx.Uint32(0))
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()
        wfetch_all(fx.Uint32(0), fx.Uint32(1))

        g_last = fx.Uint32(groups - 1)
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            acc = [_zeros_v8_i32() for _ in fx.range_constexpr(TM * TN_PAIR * 2)]

            for s_idx in fx.range_constexpr(STAGES_PER_G):
                cur_b = fx.Uint32(0 if (s_idx % 2 == 0) else STAGE_BYTES)
                nxt_b = fx.Uint32(STAGE_BYTES if (s_idx % 2 == 0) else 0)
                is_last = s_idx == STAGES_PER_G - 1
                acc, sx_raw = run_stage(g_u, g_nxt, s_idx, cur_b, nxt_b, acc, is_last)
                if fx.const_expr(is_last):
                    dequant_group(g_u, acc, sx_raw, part)
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()

            if fx.const_expr(len(ends) > 1):
                if fx.const_expr(TOTAL_IN_LDS):
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + cell * 128),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0)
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
                                part[cell] = fx.Float32(0)
                else:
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

        # Epilogue: slice-by-slice BF16 SwiGLU + coalesced `buffer_store_b128` + row
        # peaks
        wave_bf16_base = wave * 512
        peak_lds_base = EP_BF16_BYTES
        row_stride_b = half_n * 2
        ep_row = lane >> 1
        ep_hc = lane & 1

        for b in fx.range_constexpr(TM):
            lr = (band0 + b) * 16 + sub
            out_r_sub = row0 + lr
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min(out_r_sub, last_row) * 4, fx.Int32(0), 0
                    ),
                )
            )
            row_peak = fx.Float32(0.0)
            for j in fx.range_constexpr(TN_PAIR):
                raw_t = tile0 + wtile0 + j
                t_ok = raw_t < half_tiles16
                cg = (b * TN_PAIR + j) * 2 + 0
                cu = (b * TN_PAIR + j) * 2 + 1
                row_lds = wave_bf16_base + sub * 32
                for v in fx.range_constexpr(8):
                    h_raw, h_val = _swiglu_bf16(
                        res_arr[cg * 8 + v], res_arr[cu * 8 + v], xs_v, single_round
                    )
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        h_raw, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                    )
                    av = fx.Float32(
                        llvm.select(
                            _raw(t_ok),
                            llvm.intr_fabs(_raw(h_val)),
                            _raw(fx.Float32(0.0)),
                        )
                    )
                    row_peak = fx.Float32(llvm.intr_maxnum(_raw(row_peak), _raw(av)))
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_bf16_base + ep_row * 32 + ep_hc * 16),
                    _vec(4, "i32"),
                    16,
                )
                store_r = row0 + (band0 + b) * 16 + ep_row
                if (store_r < m_u) & t_ok:
                    col_b = (raw_t * 16 + ep_hc * 8) * 2
                    _buf_store_v4(
                        v4_bf16, h_rsrc, store_r * row_stride_b + col_b, fx.Int32(0)
                    )
                if fx.const_expr(j + 1 < TN_PAIR or b + 1 < TM):  # noqa: SIM102
                    if fx.const_expr(not _strip_barrier):
                        _lds_barrier()

            peer_p = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = fx.Float32(llvm.intr_maxnum(_raw(row_peak), _raw(peer_p)))
            if fx.const_expr(waves_n == 1):
                if (half == 0) & (out_r_sub < m_u):
                    llvm.store(
                        _raw(row_peak),
                        _gep(peaks_base, (out_r_sub * gn_u + blk_n) * 4),
                        alignment=4,
                    )
            else:
                if half == 0:
                    llvm.store(
                        _raw(row_peak),
                        _gep(lds_ptr, peak_lds_base + (lr * waves_n + wn) * 4),
                        alignment=4,
                    )

        if fx.const_expr(waves_n > 1):
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()
            if wn == 0:
                bm_w = TM * 16
                for r_pass in fx.range_constexpr((bm_w + 31) // 32):
                    lr_w = lane + r_pass * 32
                    if lr_w < bm_w:
                        lr = band0 * 16 + lr_w
                        out_r = row0 + lr
                        p_acc = fx.Float32(
                            _load(
                                _gep(lds_ptr, peak_lds_base + (lr * waves_n) * 4),
                                _ty("f32"),
                                4,
                            )
                        )
                        for w_i in fx.range_constexpr(1, waves_n):
                            other = fx.Float32(
                                _load(
                                    _gep(
                                        lds_ptr,
                                        peak_lds_base + (lr * waves_n + w_i) * 4,
                                    ),
                                    _ty("f32"),
                                    4,
                                )
                            )
                            p_acc = fx.Float32(
                                llvm.intr_maxnum(_raw(p_acc), _raw(other))
                            )
                        if out_r < m_u:
                            llvm.store(
                                _raw(p_acc),
                                _gep(peaks_base, (out_r * gn_u + blk_n) * 4),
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


# ---------------------------------------------------------------------------
# 1D. Large-M (`M >= 256`) Paired `(gate, up)` A/B-Swapped `iu4` Fused SwiGLU
# ---------------------------------------------------------------------------


def _get_swiglu_iu4_launcher(
    k: int,
    tiles_m: int,
    waves_m: int,
    waves_n: int,
    lead: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool,
    _strip_barrier: bool = False,
):
    """Paired `(gate, up)` A/B-swapped `iu4` WMMA fused SwiGLU (`0` K-loop
    LDS/barriers)."""
    key = (
        "xtx_v2_swiglu_iu4",
        k,
        tiles_m,
        waves_m,
        waves_n,
        lead,
        seg_parts,
        w_hint,
        single_round,
        _strip_barrier,
    )
    if key in _builders:
        return _builders[key]

    assert tiles_m in (2, 3, 4)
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
    CELLS = tiles_m * 8

    EP_BF16_BYTES = WAVES * 512
    EP_PEAK_BYTES = waves_m * BM_WAVE * waves_n * 4
    EP_LDS_BYTES = EP_BF16_BYTES + EP_PEAK_BYTES

    TOTAL_IN_LDS = (
        seg_parts > 1 and tiles_m >= 3 and (WAVES * 2 * CELLS * 32 * 4 <= 64 * 1024)
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_BYTES = (WAVES * 2 * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(EP_LDS_BYTES, TOTAL_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"xtx_v2_swiglu_iu4_k{k}_tm{tiles_m}_w{waves_m}x{waves_n}"
        f"_l{lead}_s{seg_parts}_h{w_hint}_{sr_tag}"
        + ("_noracebar" if _strip_barrier else "")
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
        peaks: fx.Tensor,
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
        h_rsrc = _buf_rsrc(h_out)
        peaks_base = _base(peaks)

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
        half_n = n_u >> 1
        half_tiles16 = n_u >> 5
        half_strips32 = n_u >> 6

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

        row0_wg = blk_m * BM
        row0_wave = row0_wg + wm * BM_WAVE
        row_tile_0 = blk_m * (waves_m * tiles_m) + wm * tiles_m

        raw_out_tile16 = blk_n * waves_n + wn
        tile_ok = raw_out_tile16 < half_tiles16
        out_tile16 = _min(raw_out_tile16, half_tiles16 - 1)
        gate_strip32 = out_tile16 >> 1
        sub16 = out_tile16 & 1
        up_strip32 = gate_strip32 + half_strips32

        qp_soffs = [
            _uniform(_min(row_tile_0 + r, last_tile16) * (16 * k))
            for r in fx.range_constexpr(tiles_m)
        ]
        w_soff_g = _uniform(gate_strip32 * (16 * k) + sub16 * 256)
        w_soff_u = _uniform(up_strip32 * (16 * k) + sub16 * 256)
        f_dw_g = _uniform_i32(gate_strip32 * (groups * 16) + sub16 * 8)
        f_dw_u = _uniform_i32(up_strip32 * (groups * 16) + sub16 * 8)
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
            wg = _buf_load_v4(qw_rsrc, voff16, w_soff_g + w_stage, w_hint)
            wu = _buf_load_v4(qw_rsrc, voff16, w_soff_u + w_stage, w_hint)
            return a_vecs + [wg, wu]

        def fetch_f(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            wsg, ofg = _sload_f_pair(ws_ptr, of_ptr, _uniform_i32(f_dw_g + g_dw))
            wsu, ofu = _sload_f_pair(ws_ptr, of_ptr, _uniform_i32(f_dw_u + g_dw))
            return wsg, ofg, wsu, ofu

        def fetch_sx(g_u):
            soff = g_u * 4
            return [
                _buf_load_i32(sx_rsrc, sx_voffs[r], soff, 0)
                for r in fx.range_constexpr(tiles_m)
            ]

        part_g = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_u = fx.make_rmem_tensor(CELLS, fx.Float32)
        total_g = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        total_u = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part_g.fill(0)
        part_u.fill(0)
        total_g.fill(0)
        total_u.fill(0)

        N_VECS = tiles_m + 2
        WORDS = N_VECS * 4
        queue = fx.make_rmem_tensor(lead * WORDS, fx.Int32)

        for slot in fx.range_constexpr(lead):
            _save_v4_list(queue, slot * WORDS, fetch_stage(fx.Uint32(0), slot))

        g_last = fx.Uint32(groups - 1)
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = wave * (2 * CELLS * 32 * 4) + lane * 4

        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            waiting = [
                _load_v4_list(queue, slot * WORDS, N_VECS) for slot in range(lead)
            ]
            wsg_cur, ofg_cur, wsu_cur, ofu_cur = fetch_f(g_u)

            acc_g = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            acc_u = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            sx_cur = None

            for stage in fx.range_constexpr(STAGES):
                if fx.const_expr(stage == BLOCKS):
                    for r in fx.range_constexpr(tiles_m):
                        acc_g[r] = _map8_i32(
                            acc_g[r], lambda v: (v << 4) + fx.Uint32(_MAGIC_BITS)
                        )
                        acc_u[r] = _map8_i32(
                            acc_u[r], lambda v: (v << 4) + fx.Uint32(_MAGIC_BITS)
                        )

                if fx.const_expr(stage == STAGES - 2):
                    sx_cur = fetch_sx(g_u)

                ahead = stage + lead
                if fx.const_expr(ahead < STAGES):
                    waiting.append(fetch_stage(g_u, ahead))
                else:
                    waiting.append(fetch_stage(g_nxt, ahead - STAGES))
                fx.rocdl.sched_barrier(0)

                now = waiting.pop(0)
                a_now = now[:tiles_m]
                wg_now = now[tiles_m]
                wu_now = now[tiles_m + 1]
                signed_x = stage < BLOCKS
                for t in fx.range_constexpr(2):
                    wg_p = _pair_v2(wg_now, t)
                    wu_p = _pair_v2(wu_now, t)
                    for r in fx.range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_now[r], t)
                        acc_g[r] = _wmma_iu4_wx(wg_p, xb_p, acc_g[r], signed_x)
                        acc_u[r] = _wmma_iu4_wx(wu_p, xb_p, acc_u[r], signed_x)
                fx.rocdl.sched_barrier(0)

            for slot in fx.range_constexpr(lead):
                _save_v4_list(queue, slot * WORDS, waiting[slot])

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_g = _select_f16_from_word(wsg_cur[v], odd)
                z_g = _select_f16_from_word(ofg_cur[v], odd)
                w_u = _select_f16_from_word(wsu_cur[v], odd)
                z_u = _select_f16_from_word(ofu_cur[v], odd)
                for r in fx.range_constexpr(tiles_m):
                    cell = r * 8 + v
                    dg = fx.Float32(
                        llvm.bitcast(_ty("f32"), _at(acc_g[r], v))
                    ) - fx.Float32(_MAGIC)
                    du = fx.Float32(
                        llvm.bitcast(_ty("f32"), _at(acc_u[r], v))
                    ) - fx.Float32(_MAGIC)
                    part_g[cell] = _fma(
                        w_g, _fma(z_g, sx_f[r], dg), fx.Float32(part_g[cell])
                    )
                    part_u[cell] = _fma(
                        w_u, _fma(z_u, sx_f[r], du), fx.Float32(part_u[cell])
                    )

            if fx.const_expr(len(ends) > 1):
                if fx.const_expr(TOTAL_IN_LDS):
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part_g[cell])),
                                _gep(lds_ptr, tot_lds_base + cell * 128),
                                alignment=4,
                            )
                            llvm.store(
                                _raw(fx.Float32(part_u[cell])),
                                _gep(lds_ptr, tot_lds_base + (CELLS + cell) * 128),
                                alignment=4,
                            )
                            part_g[cell] = fx.Float32(0)
                            part_u[cell] = fx.Float32(0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                tg = fx.Float32(
                                    _load(
                                        _gep(lds_ptr, tot_lds_base + cell * 128),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(tg + fx.Float32(part_g[cell])),
                                    _gep(lds_ptr, tot_lds_base + cell * 128),
                                    alignment=4,
                                )
                                tu = fx.Float32(
                                    _load(
                                        _gep(
                                            lds_ptr, tot_lds_base + (CELLS + cell) * 128
                                        ),
                                        _ty("f32"),
                                        4,
                                    )
                                )
                                llvm.store(
                                    _raw(tu + fx.Float32(part_u[cell])),
                                    _gep(lds_ptr, tot_lds_base + (CELLS + cell) * 128),
                                    alignment=4,
                                )
                                part_g[cell] = fx.Float32(0)
                                part_u[cell] = fx.Float32(0)
                else:
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            total_g[cell] = fx.Float32(part_g[cell])
                            total_u[cell] = fx.Float32(part_u[cell])
                            part_g[cell] = fx.Float32(0)
                            part_u[cell] = fx.Float32(0)
                    else:
                        is_end = g_u == ends[1]
                        for e_i in fx.range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == ends[e_i])
                        if is_end:
                            for cell in fx.range_constexpr(CELLS):
                                total_g[cell] = fx.Float32(total_g[cell]) + fx.Float32(
                                    part_g[cell]
                                )
                                total_u[cell] = fx.Float32(total_u[cell]) + fx.Float32(
                                    part_u[cell]
                                )
                                part_g[cell] = fx.Float32(0)
                                part_u[cell] = fx.Float32(0)

        if fx.const_expr(TOTAL_IN_LDS):
            for cell in fx.range_constexpr(CELLS):
                part_g[cell] = fx.Float32(
                    _load(_gep(lds_ptr, tot_lds_base + cell * 128), _ty("f32"), 4)
                )
                part_u[cell] = fx.Float32(
                    _load(
                        _gep(lds_ptr, tot_lds_base + (CELLS + cell) * 128),
                        _ty("f32"),
                        4,
                    )
                )
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()
        res_g = total_g if USE_TOTAL_RMEM else part_g
        res_u = total_u if USE_TOTAL_RMEM else part_u

        wm_bf16_base = wm * (waves_n * 512)
        wm_peak_base = EP_BF16_BYTES + wm * (BM_WAVE * waves_n * 4)
        row_stride_b = half_n * 2
        ep_row_in_tile = lane >> 1
        ep_half_col = lane & 1
        col_byte_base = (out_tile16 * 16 + ep_half_col * 8) * 2

        for rm in fx.range_constexpr(tiles_m):
            r_in_wave = rm * 16 + sub
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc,
                        _min(row0_wave + r_in_wave, last_row) * 4,
                        fx.Int32(0),
                        0,
                    ),
                )
            )
            tile_lds = wm_bf16_base + wn * 512 + sub * 32
            row_peak = fx.Float32(0.0)
            for v in fx.range_constexpr(8):
                cell = rm * 8 + v
                h_raw, h_val = _swiglu_bf16(
                    res_g[cell], res_u[cell], xs_v, single_round
                )
                col_in_tile = fx.Uint32(2 * v) + half
                llvm.store(
                    h_raw, _gep(lds_ptr, tile_lds + col_in_tile * 2), alignment=2
                )
                row_peak = fx.Float32(
                    llvm.intr_maxnum(_raw(row_peak), llvm.intr_fabs(_raw(h_val)))
                )
            peer_p = fx.gpu.shuffle_xor(row_peak, 16, 32)
            row_peak = fx.Float32(llvm.intr_maxnum(_raw(row_peak), _raw(peer_p)))
            row_peak = fx.Float32(
                llvm.select(_raw(tile_ok), _raw(row_peak), _raw(fx.Float32(0.0)))
            )
            if half == 0:
                llvm.store(
                    _raw(row_peak),
                    _gep(lds_ptr, wm_peak_base + (r_in_wave * waves_n + wn) * 4),
                    alignment=4,
                )
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()

            out_row = row0_wave + rm * 16 + ep_row_in_tile
            v4_bf16 = _load(
                _gep(
                    lds_ptr,
                    wm_bf16_base + wn * 512 + ep_row_in_tile * 32 + ep_half_col * 16,
                ),
                _vec(4, "i32"),
                16,
            )
            if (out_row < m_u) & tile_ok:
                _buf_store_v4(
                    v4_bf16, h_rsrc, out_row * row_stride_b + col_byte_base, fx.Int32(0)
                )
            if fx.const_expr(rm + 1 < tiles_m):  # noqa: SIM102
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()

        if wn == 0:
            for r_pass in fx.range_constexpr((BM_WAVE + 31) // 32):
                lr = lane + r_pass * 32
                if lr < BM_WAVE:
                    out_row = row0_wave + lr
                    p_val = fx.Float32(
                        _load(
                            _gep(lds_ptr, wm_peak_base + (lr * waves_n) * 4),
                            _ty("f32"),
                            4,
                        )
                    )
                    for w_i in fx.range_constexpr(1, waves_n):
                        other_p = fx.Float32(
                            _load(
                                _gep(lds_ptr, wm_peak_base + (lr * waves_n + w_i) * 4),
                                _ty("f32"),
                                4,
                            )
                        )
                        p_val = fx.Float32(llvm.intr_maxnum(_raw(p_val), _raw(other_p)))
                    if out_row < m_u:
                        llvm.store(
                            _raw(p_val),
                            _gep(peaks_base, (out_row * gn_u + blk_n) * 4),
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
        peaks: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        bands: fx.Int32,
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qp, xs, sx, qw, ws, off, h_out, peaks, m, n, bands, grid_m, grid_n
        ).launch(grid=(grid_m * grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream)

    _builders[key] = _launch
    return _launch


def xtx_v2_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: XtxSwigluV2Config | None = None,
    single_round: bool = False,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of `XTX_FUSED_SWIGLU_V2` -> `(h_out [M, N/2] BF16, tile_peaks)`."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config if config is not None else pick_xtx_swiglu_v2(m, n, k)
    if cfg is None:
        raise ValueError(f"Unsupported XTX SwiGLU v2 shape: M={m}, N={n}, K={k}")
    sp = _seg_parts_for_n(n)
    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)

    if cfg.family == "dot":
        half_strips32 = half_n // 32
        grid_n = (half_strips32 + cfg.waves_n - 1) // cfg.waves_n
        peaks = torch.empty((m, grid_n), dtype=torch.float32, device=qx.device)
        if m == 0:
            return h_out, peaks
        launch = _get_swiglu_dot_launcher(
            k,
            cfg.rows_cap,
            cfg.waves_n,
            sp,
            bool(single_round),
            cfg.w_hint,
            _strip_barrier,
        )
        ckey = (
            "xtx_v2_swiglu_dot",
            qx.device,
            k,
            cfg.rows_cap,
            cfg.waves_n,
            sp,
            bool(single_round),
            cfg.w_hint,
            _strip_barrier,
        )
        tensors = (
            qx.reshape(-1).view(torch.int32),
            xs.reshape(-1).view(torch.int32),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
        )
        _run_compiled(
            ckey, launch, tensors, range(len(tensors)), (m, n, grid_n, _stream(qx))
        )
        return h_out, peaks

    if cfg.family == "small":
        half_tiles16 = half_n // 16
        bm = 16 * cfg.tiles_m
        grid_n = (half_tiles16 + cfg.waves_n - 1) // cfg.waves_n
        grid_m = (m + bm - 1) // bm
        peaks = torch.empty((m, grid_n), dtype=torch.float32, device=qx.device)
        if m == 0:
            return h_out, peaks
        launch = _get_swiglu_small_launcher(
            k,
            cfg.tiles_m,
            cfg.waves_n,
            sp,
            bool(single_round),
            cfg.w_hint,
            _strip_barrier,
        )
        ckey = (
            "xtx_v2_swiglu_small",
            qx.device,
            k,
            cfg.tiles_m,
            cfg.waves_n,
            sp,
            bool(single_round),
            cfg.w_hint,
            _strip_barrier,
        )
        tensors = (
            qx.reshape(-1).view(torch.int32),
            xs.reshape(-1).view(torch.int32),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
        )
        _run_compiled(
            ckey,
            launch,
            tensors,
            range(len(tensors)),
            (m, n, grid_n, grid_m, _stream(qx)),
        )
        return h_out, peaks

    if cfg.family == "unpacked_lds":
        grid_m = (m + cfg.bm - 1) // cfg.bm
        grid_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
        peaks = torch.empty((m, grid_n), dtype=torch.float32, device=qx.device)
        if m == 0:
            return h_out, peaks
        launch = _get_swiglu_unpacked_lds_launcher(
            k,
            cfg.bm,
            cfg.bn_out,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            sp,
            bool(single_round),
            cfg.w_hint,
            _strip_barrier,
        )
        ckey = (
            "xtx_v2_swiglu_ulds",
            qx.device,
            k,
            cfg.bm,
            cfg.bn_out,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            sp,
            bool(single_round),
            cfg.w_hint,
            _strip_barrier,
        )
        tensors = (
            qx.reshape(-1).view(torch.int32),
            xs.reshape(-1).view(torch.int32),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
        )
        _run_compiled(
            ckey,
            launch,
            tensors,
            range(len(tensors)),
            (m, n, grid_m, grid_n, _stream(qx)),
        )
        return h_out, peaks

    if cfg.family == "iu4":
        bm = 16 * cfg.tiles_m * cfg.waves_m
        bn_out = 16 * cfg.waves_n
        grid_m = (m + bm - 1) // bm
        grid_n = (half_n + bn_out - 1) // bn_out
        bands = max(1, cfg.band_rows // bm)
        peaks = torch.empty((m, grid_n), dtype=torch.float32, device=qx.device)
        if m == 0:
            return h_out, peaks
        qp = xtx_v2_planes(qx)
        launch = _get_swiglu_iu4_launcher(
            k,
            cfg.tiles_m,
            cfg.waves_m,
            cfg.waves_n,
            cfg.lead,
            sp,
            cfg.w_hint,
            bool(single_round),
            _strip_barrier,
        )
        ckey = (
            "xtx_v2_swiglu_iu4",
            qx.device,
            k,
            cfg.tiles_m,
            cfg.waves_m,
            cfg.waves_n,
            cfg.lead,
            sp,
            cfg.w_hint,
            bool(single_round),
            _strip_barrier,
        )
        tensors = (
            qp.view(-1).view(torch.int32),
            xs.reshape(-1).view(torch.int32),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            h_out.view(-1).view(torch.int32),
            peaks.view(-1),
        )
        _run_compiled(
            ckey,
            launch,
            tensors,
            range(len(tensors)),
            (m, n, bands, grid_m, grid_n, _stream(qx)),
        )
        return h_out, peaks

    raise ValueError(f"Unknown XtxSwigluV2Config.family: {cfg.family!r}")


def xtx_v2_w4a8_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    parallel: bool = False,
    config: XtxSwigluV2Config | None = None,
    peak_gather=None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute `VLLM_ROCM_GLIMMER_XTX_FUSED_SWIGLU_V2` (`M = 1..2048`, TP1 & TP2)."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    if n % (2 * GROUP) != 0 or k % GROUP != 0:
        from . import int4_rdna3
        from .fuse_mlp import fused_silu_and_mul_int8_quant

        gate_up = int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)
        return tuple(
            fused_silu_and_mul_int8_quant(
                gate_up, "flydsl", parallel=parallel, single_round=single_round
            )
        )
    cfg = config if config is not None else pick_xtx_swiglu_v2(m, n, k)
    h_out, tile_peaks = xtx_v2_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        config=cfg,
        single_round=single_round,
        _strip_barrier=_strip_barrier,
    )
    large_m = cfg.family in ("unpacked_lds", "iu4")
    return _finish_swiglu_quant(
        h_out, tile_peaks, parallel=parallel, large_m=large_m, peak_gather=peak_gather
    )


# ===========================================================================
# Deliverable 2: `VLLM_ROCM_GLIMMER_XTX_W4A8_V2` (`M = 1..2048`, TP1 & TP2)
# ===========================================================================


@dataclass(frozen=True)
class XtxW4a8V2Config:
    """Unified schedule descriptor for `XTX_W4A8_V2` across `M = 1..2048`."""

    family: str  # "dot" | "ldsx" | "reg_split" | "unpacked_lds" | "iu4"
    rows_cap: int = 1
    tiles_m: int = 1
    tiles_n: int = 2
    bm: int = 64
    bn: int = 64
    waves_m: int = 2
    waves_n: int = 4
    split: int = 4
    k_stage: int = 64
    group_n: int = 4
    lead: int = 1
    band_rows: int = 256
    w_hint: int = 0


XTX_W4A8_V2_M16_SWEEP: tuple[tuple[str, XtxW4a8V2Config], ...] = (
    ("v2_ldsx_bn128_w8_h0", XtxW4a8V2Config("ldsx", tiles_m=1, waves_n=8, w_hint=0)),
    ("v2_ldsx_bn128_w8_h2", XtxW4a8V2Config("ldsx", tiles_m=1, waves_n=8, w_hint=2)),
    ("v2_ldsx_bn64_w4_h0", XtxW4a8V2Config("ldsx", tiles_m=1, waves_n=4, w_hint=0)),
    (
        "v2_reg_bn16_sp4_h0",
        XtxW4a8V2Config("reg_split", tiles_m=1, waves_n=1, split=4, w_hint=0),
    ),
    (
        "v2_reg_bn32_sp4_h0",
        XtxW4a8V2Config("reg_split", tiles_m=1, waves_n=2, split=4, w_hint=0),
    ),
    (
        "v2_reg_bn32_sp4_h2",
        XtxW4a8V2Config("reg_split", tiles_m=1, waves_n=2, split=4, w_hint=2),
    ),
    (
        "v2_reg_bn64_sp4_h0",
        XtxW4a8V2Config("reg_split", tiles_m=1, waves_n=4, split=4, w_hint=0),
    ),
)

XTX_W4A8_V2_M32_SWEEP: tuple[tuple[str, XtxW4a8V2Config], ...] = (
    ("v2_ldsx_m32_bn128_w8", XtxW4a8V2Config("ldsx", tiles_m=2, waves_n=8, w_hint=0)),
    (
        "v2_reg_m32_bn16_sp4",
        XtxW4a8V2Config("reg_split", tiles_m=2, waves_n=1, split=4, w_hint=0),
    ),
    (
        "v2_reg_m32_bn32_sp4",
        XtxW4a8V2Config("reg_split", tiles_m=2, waves_n=2, split=4, w_hint=0),
    ),
    (
        "v2_reg_m16x2_bn16_sp4",
        XtxW4a8V2Config("reg_split", tiles_m=1, waves_n=1, split=4, w_hint=0),
    ),
    (
        "v2_reg_m16x2_bn32_sp4",
        XtxW4a8V2Config("reg_split", tiles_m=1, waves_n=2, split=4, w_hint=0),
    ),
    (
        "v2_ulds_32x32_w2x2",
        XtxW4a8V2Config(
            "unpacked_lds", bm=32, bn=32, waves_m=2, waves_n=2, k_stage=64, group_n=2
        ),
    ),
    (
        "v2_ulds_32x64_w2x4",
        XtxW4a8V2Config(
            "unpacked_lds", bm=32, bn=64, waves_m=2, waves_n=4, k_stage=64, group_n=2
        ),
    ),
)

XTX_W4A8_V2_MIDM_SWEEP: tuple[tuple[str, XtxW4a8V2Config], ...] = (
    (
        "v2_ulds_64x32_w2x2_ks64",
        XtxW4a8V2Config(
            "unpacked_lds", bm=64, bn=32, waves_m=2, waves_n=2, k_stage=64, group_n=2
        ),
    ),
    (
        "v2_ulds_64x64_w2x4_ks64",
        XtxW4a8V2Config(
            "unpacked_lds", bm=64, bn=64, waves_m=2, waves_n=4, k_stage=64, group_n=2
        ),
    ),
    (
        "v2_ulds_64x128_w2x4_ks64",
        XtxW4a8V2Config(
            "unpacked_lds", bm=64, bn=128, waves_m=2, waves_n=4, k_stage=64, group_n=2
        ),
    ),
    (
        "v2_ulds_128x64_w4x4_ks128",
        XtxW4a8V2Config(
            "unpacked_lds", bm=128, bn=64, waves_m=4, waves_n=4, k_stage=128, group_n=4
        ),
    ),
    (
        "v2_ulds_128x128_w4x4_ks64",
        XtxW4a8V2Config(
            "unpacked_lds", bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4
        ),
    ),
    (
        "v2_iu4_tm2_tn2_w1x4_l1",
        XtxW4a8V2Config("iu4", tiles_m=2, tiles_n=2, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "v2_iu4_tm3_tn2_w1x4_l1",
        XtxW4a8V2Config("iu4", tiles_m=3, tiles_n=2, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "v2_iu4_tm4_tn2_w1x4_l1",
        XtxW4a8V2Config("iu4", tiles_m=4, tiles_n=2, waves_m=1, waves_n=4, lead=1),
    ),
)

XTX_W4A8_V2_LARGEM_SWEEP: tuple[tuple[str, XtxW4a8V2Config], ...] = (
    (
        "v2_iu4_tm2_tn2_w1x4_l1",
        XtxW4a8V2Config("iu4", tiles_m=2, tiles_n=2, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "v2_iu4_tm2_tn2_w1x4_l2",
        XtxW4a8V2Config("iu4", tiles_m=2, tiles_n=2, waves_m=1, waves_n=4, lead=2),
    ),
    (
        "v2_iu4_tm3_tn2_w1x4_l1",
        XtxW4a8V2Config("iu4", tiles_m=3, tiles_n=2, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "v2_iu4_tm3_tn2_w1x4_l2",
        XtxW4a8V2Config("iu4", tiles_m=3, tiles_n=2, waves_m=1, waves_n=4, lead=2),
    ),
    (
        "v2_iu4_tm4_tn2_w1x4_l1",
        XtxW4a8V2Config("iu4", tiles_m=4, tiles_n=2, waves_m=1, waves_n=4, lead=1),
    ),
    (
        "v2_iu4_tm4_tn2_w1x4_l2",
        XtxW4a8V2Config("iu4", tiles_m=4, tiles_n=2, waves_m=1, waves_n=4, lead=2),
    ),
    (
        "v2_iu4_tm4_tn2_w1x8_l1",
        XtxW4a8V2Config("iu4", tiles_m=4, tiles_n=2, waves_m=1, waves_n=8, lead=1),
    ),
    (
        "v2_ulds_128x64_w4x4_ks128",
        XtxW4a8V2Config(
            "unpacked_lds", bm=128, bn=64, waves_m=4, waves_n=4, k_stage=128, group_n=4
        ),
    ),
    (
        "v2_ulds_128x128_w4x4_ks64",
        XtxW4a8V2Config(
            "unpacked_lds", bm=128, bn=128, waves_m=4, waves_n=4, k_stage=64, group_n=4
        ),
    ),
)


# ---------------------------------------------------------------------------
# 2A. Tiny-M (`1 <= M <= 4`) Pipelined `v_dot4` W4A8 Matmul
# ---------------------------------------------------------------------------


def _get_w4a8_dot_launcher(
    k: int,
    rows_cap: int,
    split: int,
    w_hint: int,
    _strip_barrier: bool = False,
):
    key = ("xtx_v2_w4a8_dot", k, rows_cap, split, w_hint, _strip_barrier)
    if key in _builders:
        return _builders[key]

    assert rows_cap in (1, 2, 4)
    assert split in (1, 4)
    groups = k // GROUP
    THREADS = 32 * split
    LDS_ELEMS = (split * rows_cap * 32) if split > 1 else 0
    kname = f"xtx_v2_w4a8_dot_k{k}_r{rows_cap}_sp{split}_h{w_hint}" + (
        "_noracebar" if _strip_barrier else ""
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
        qx_ptr = _buf_ptr(qx)
        xs_ptr = _buf_ptr(xs)
        sx_ptr = _buf_ptr(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        of_rsrc = _buf_rsrc(off)
        y_base = _base(y)

        if fx.const_expr(LDS_ELEMS > 0):
            shared = fx.SharedAllocator()
            red_lds = shared.allocate(fx.Array[fx.Int32, LDS_ELEMS, 16]).peek()
            red_ptr = fx.to_llvm_ptr(red_lds.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - 1
        strip = fx.Uint32(fx.block_idx.x)
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sp = _uniform(tid >> 5) if fx.const_expr(split > 1) else fx.Uint32(0)

        w_soff_base = _uniform(strip * (16 * k))
        w_voff = lane * 16
        f_soff_base = _uniform(strip * (groups * 64))
        f_voff = lane * 2

        rows_u = [_min(fx.Uint32(r), last_row) for r in fx.range_constexpr(rows_cap)]
        qx_row_dws = [
            _uniform_i32(rows_u[r] * (k // 4)) for r in fx.range_constexpr(rows_cap)
        ]
        sx_row_dws = [
            _uniform_i32(rows_u[r] * groups) for r in fx.range_constexpr(rows_cap)
        ]

        def fetch_w_half(g_u, half_idx: int):
            soff = _uniform(w_soff_base + g_u * 4096 + half_idx * 2048)
            return [
                _buf_load_v4(qw_rsrc, w_voff + c * 512, soff, w_hint)
                for c in fx.range_constexpr(4)
            ]

        def compute_half(w_vecs, g_u, half_idx: int, dots):
            mask = fx.Uint32(0x0F0F0F0F)
            g_dw = _uniform_i32(fx.Int32(_raw(g_u)) * 64 + half_idx * 32)
            for c in fx.range_constexpr(4):
                w_vec = w_vecs[c]
                for sub_half in fx.range_constexpr(2):
                    c_dw = _uniform_i32(g_dw + (c * 8 + sub_half * 4))
                    acts = [
                        _sload4(qx_ptr, _uniform_i32(qx_row_dws[r] + c_dw))
                        for r in fx.range_constexpr(rows_cap)
                    ]
                    for word_i in fx.range_constexpr(2):
                        packed = fx.Uint32(_at(w_vec, sub_half * 2 + word_i))
                        lo = _raw(packed & mask)
                        hi = _raw((packed >> 4) & mask)
                        for r in fx.range_constexpr(rows_cap):
                            a0 = _raw(fx.Int32(acts[r][2 * word_i]))
                            a1 = _raw(fx.Int32(acts[r][2 * word_i + 1]))
                            dots[r] = _dot4(lo, a0, dots[r])
                            dots[r] = _dot4(hi, a1, dots[r])
                    fx.rocdl.sched_barrier(0)
            return dots

        first, count = _share(groups, sp, split)
        g_end = first + count - 1
        total = fx.make_rmem_tensor(rows_cap, fx.Float32)
        total.fill(0)

        w_q = fx.make_rmem_tensor(16, fx.Int32)
        _save_v4_list(w_q, 0, fetch_w_half(first, 0))

        for step in range(fx.Int32(_raw(count))):
            g_u = first + fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_end)
            g_f_off = _uniform(g_u * 64)

            w0 = _load_v4_list(w_q, 0, 4)
            _save_v4_list(w_q, 0, fetch_w_half(g_u, 1))
            fx.rocdl.sched_barrier(0)
            dots = [_raw(fx.Int32(0)) for _ in fx.range_constexpr(rows_cap)]
            dots = compute_half(w0, g_u, 0, dots)

            w1 = _load_v4_list(w_q, 0, 4)
            ws_v = _buf_load_f16(ws_rsrc, f_voff, _uniform(f_soff_base + g_f_off), 0)
            of_v = _buf_load_f16(of_rsrc, f_voff, _uniform(f_soff_base + g_f_off), 0)
            sx_f = [
                fx.Float32(
                    llvm.sitofp(
                        _ty("f32"),
                        _raw(
                            _sload1(
                                sx_ptr,
                                _uniform_i32(sx_row_dws[r] + fx.Int32(_raw(g_u))),
                            )
                        ),
                    )
                )
                for r in fx.range_constexpr(rows_cap)
            ]
            fx.rocdl.sched_barrier(0)
            _save_v4_list(w_q, 0, fetch_w_half(g_nxt, 0))
            fx.rocdl.sched_barrier(0)
            dots = compute_half(w1, g_u, 1, dots)

            for r in fx.range_constexpr(rows_cap):
                val = _fma(of_v, sx_f[r], fx.Float32(llvm.sitofp(_ty("f32"), dots[r])))
                total[r] = _fma(ws_v, val, fx.Float32(total[r]))

        out_col = strip * 32 + lane

        def publish(r_idx: int, val):
            xs_v = _sload1(xs_ptr, _uniform_i32(rows_u[r_idx])).bitcast(fx.Float32)
            out_v = val * xs_v
            if fx.Uint32(r_idx) < m_u:
                llvm.store(
                    llvm.fptrunc(_ty("bf16"), _raw(out_v)),
                    _gep(y_base, (fx.Uint32(r_idx) * n_u + out_col) * 2),
                    alignment=2,
                )

        if fx.const_expr(split == 1):
            for r in fx.range_constexpr(rows_cap):
                publish(r, fx.Float32(total[r]))
        else:
            for r in fx.range_constexpr(rows_cap):
                llvm.store(
                    _raw(fx.Float32(total[r])),
                    _gep(red_ptr, ((sp * rows_cap + r) * 32 + lane) * 4),
                    alignment=4,
                )
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()
            if sp == 0:
                for r in fx.range_constexpr(rows_cap):
                    acc_v = fx.Float32(total[r])
                    for p_i in fx.range_constexpr(1, split):
                        other = fx.Float32(
                            _load(
                                _gep(red_ptr, ((p_i * rows_cap + r) * 32 + lane) * 4),
                                _ty("f32"),
                                4,
                            )
                        )
                        acc_v = acc_v + other
                    publish(r, acc_v)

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

    _builders[key] = _launch
    return _launch


# ---------------------------------------------------------------------------
# 2B. Small-M (`5 <= M <= 32`, `N > 16384`) Low-VGPR `ldsx` W4A8
# ---------------------------------------------------------------------------


def _get_w4a8_ldsx_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Low-VGPR (`<= 92` VGPRs = `16` w/SIMD at `M<=16`) `ldsx` W4A8 (`<= b128` scalar
    loads)."""
    key = ("xtx_v2_w4a8_ldsx", k, tiles_m, waves_n, seg_parts, w_hint, _strip_barrier)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    N_X_CHUNKS = R * 16
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    X_EXACT = X_ITERS * THREADS == N_X_CHUNKS
    SX_BUF_BYTES = R * 256
    CELLS = tiles_m * 8
    LDS_BYTES = max(2 * SX_BUF_BYTES, waves_n * R * 32)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"xtx_v2_w4a8_ldsx_k{k}_m{R}_bn{16 * waves_n}_w{waves_n}_s{seg_parts}_h{w_hint}"
        + ("_noracebar" if _strip_barrier else "")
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

        w_soff_base = strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16
        f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)

        x_voffs, x_lds_offs, x_guards = [], [], []
        for it in fx.range_constexpr(X_ITERS):
            idx = tid + it * THREADS
            if fx.const_expr(X_EXACT):
                c_idx, valid = idx, None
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

        def fetch_w_p(g, p: int):
            return _buf_load_v4(
                qw_rsrc, w_voff + p * 1024, w_soff_base + g * 4096, w_hint
            )

        def fetch_f(g):
            return _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g)) * 16)
            )

        def fetch_sx(g):
            soff = g * 4
            return [_buf_load_i32(sx_rsrc, vo, soff, 0) for vo in sx_voffs]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if seg_parts > 1 else 1, fx.Float32)
        part.fill(0)
        total.fill(0)

        # 2-deep K64 rolling weight ring (8 VGPRs instead of 32 -> <=82 VGPRs / 16
        # w/SIMD!)
        g_last = fx.Uint32(groups - 1)
        w_q = fx.make_rmem_tensor(8, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        x0 = fetch_x(fx.Uint32(0))
        sx0 = fetch_sx(fx.Uint32(0))
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])
        _save_v4(w_q, 0, fetch_w_p(fx.Uint32(0), 0))
        _save_v4(w_q, 4, fetch_w_p(fx.Uint32(0), 1))
        commit_x(fx.Uint32(0), x0)
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()

        sub_swiz = sub & 7
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            buf_bit = g_u & 1
            buf_b = buf_bit * SX_BUF_BYTES
            nxt_b = (buf_bit ^ 1) * SX_BUF_BYTES
            g_nxt = _min(g_u + 1, g_last)

            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]
            ws_cur, of_cur = fetch_f(g_u)

            # Issue `fetch_x(g_nxt)` + `fetch_sx(g_nxt)` BEFORE K64 ring prefetches ->
            # vmcnt(2)!
            x_nxt = fetch_x(g_nxt)
            sx_n = fetch_sx(g_nxt)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])
            fx.rocdl.sched_barrier(0)

            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            for p in fx.range_constexpr(4):
                slot = (p & 1) * 4
                w_pair = _load_v4(w_q, slot)
                if fx.const_expr(p < 2):
                    _save_v4(w_q, slot, fetch_w_p(g_u, p + 2))
                else:
                    _save_v4(w_q, slot, fetch_w_p(g_nxt, p - 2))
                fx.rocdl.sched_barrier(0)
                for h in fx.range_constexpr(2):
                    m0 = _at(w_pair, 2 * h)
                    m1 = _at(w_pair, 2 * h + 1)
                    o0 = _permlanex16_i32(m0)
                    o1 = _permlanex16_i32(m1)
                    w_even = _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    )
                    k_even = 4 * p + h
                    sw_e = (fx.Uint32(k_even & 7) ^ sub_swiz) * 16
                    hi_e = 128 if (k_even & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_e + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_e), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_iu8_wx(w_even, xb, dots[rm])
                    w_odd = _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    )
                    k_odd = 4 * p + 2 + h
                    sw_o = (fx.Uint32(k_odd & 7) ^ sub_swiz) * 16
                    hi_o = 128 if (k_odd & 8) else 0
                    for rm in fx.range_constexpr(tiles_m):
                        x_off = (rm * 16 + sub) * 256 + sw_o + buf_b
                        xb = _load(_gep(_gep(lds_ptr, x_off), hi_o), _vec(4, "i32"), 16)
                        dots[rm] = _wmma_iu8_wx(w_odd, xb, dots[rm])
                    fx.rocdl.sched_barrier(0)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    cell = rm * 8 + v
                    part[cell] = _fma(
                        w_sc, _fma(z_of, sx_f[rm], dot_f), fx.Float32(part[cell])
                    )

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

            commit_x(nxt_b, x_nxt)
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()

        result = total if len(ends) > 1 else part
        wave_lds_base = wave_n * (R * 32)
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + sub
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min(row0 + r_in_wg, last_row) * 4, fx.Int32(0), 0
                    ),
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
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()

        ep_row = lane >> 1
        ep_hc = lane & 1
        col_byte_base = (tile16 * 16 + ep_hc * 8) * 2
        row_stride_b = n_u * 2
        for rm in fx.range_constexpr(tiles_m):
            r_in_wg = rm * 16 + ep_row
            out_row = row0 + r_in_wg
            v4_bf16 = _load(
                _gep(lds_ptr, wave_lds_base + r_in_wg * 32 + ep_hc * 16),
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
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


# ---------------------------------------------------------------------------
# 2C. Small-M (`5 <= M <= 32`, `N <= 16384`) Low-VGPR `reg_split` v2 W4A8
# ---------------------------------------------------------------------------


def _get_w4a8_reg_split_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    split: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Low-VGPR (`<= 92` VGPRs = `16` w/SIMD at `M<=16`) barrier-free K-loop `reg_split`
    v2.

    Eliminates `526cf512ee`'s `32`-VGPR `qx_cur` bloat and `32` `qx` `permlanex16`s
    via direct L0-broadcast `qx` loads per K64 sub-step + K64 rolling weight
    prefetch (`0` K-loop `vmcnt(0)`) + coalesced `buffer_store_b128` epilogue!
    """
    key = (
        "xtx_v2_w4a8_reg_split",
        k,
        tiles_m,
        waves_n,
        split,
        seg_parts,
        w_hint,
        _strip_barrier,
    )
    if key in _builders:
        return _builders[key]

    assert tiles_m in (1, 2)
    assert split in (1, 4)
    assert not (split > 1 and seg_parts == 1)
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n * split
    CELLS = tiles_m * 8
    RED_BYTES = (waves_n * split * CELLS * 32 * 4) if split > 1 else 0
    EP_BYTES = waves_n * R * 32
    LDS_BYTES = max(RED_BYTES, EP_BYTES)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"xtx_v2_w4a8_reg_k{k}_m{R}_bn{16 * waves_n}_wn{waves_n}"
        f"_sp{split}_s{seg_parts}_h{w_hint}"
        + ("_noracebar" if _strip_barrier else "")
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
        last_row = m_u - 1
        max_tiles16 = n_u >> 4
        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        is_half0 = _raw(half == 0)
        odd = _raw(half == 1)
        wave = _uniform(tid >> 5)
        sp = _uniform(wave % split) if fx.const_expr(split > 1) else fx.Uint32(0)
        wave_n = _uniform(wave // split) if fx.const_expr(split > 1) else wave

        raw_tile16 = fx.Uint32(fx.block_idx.x) * waves_n + wave_n
        tile_ok = raw_tile16 < max_tiles16
        tile16 = _min(raw_tile16, max_tiles16 - 1)
        strip32 = tile16 >> 1
        sub16 = tile16 & 1
        row0 = fx.Uint32(fx.block_idx.y) * R

        w_soff_base = _uniform(strip32 * (16 * k) + sub16 * 256)
        w_voff = half * 512 + sub * 16
        f_dw_base = _uniform_i32(strip32 * (groups * 16) + sub16 * 8)

        # Direct L0-broadcast `qx` offsets: lanes 0..15 and 16..31 load identical rows
        # -> ZERO `qx` `permlanex16`, ZERO `qx` `cndmask`, ZERO 32-VGPR `qx_cur` bloat!
        qx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * k
            for rm in fx.range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min(row0 + rm * 16 + sub, last_row) * (groups * 4)
            for rm in fx.range_constexpr(tiles_m)
        ]

        def fetch_w_p(g_u, p_const: int):
            soff = _uniform(w_soff_base + g_u * 4096)
            return _buf_load_v4(qw_rsrc, w_voff + p_const * 1024, soff, w_hint)

        def fetch_qx_k16(g_u, k16_const: int):
            soff = _uniform(g_u * GROUP + k16_const * 16)
            return [
                _buf_load_v4(qx_rsrc, qx_voffs[rm], soff, 0)
                for rm in fx.range_constexpr(tiles_m)
            ]

        first, count = _share(groups, sp, split)
        g_end = first + count - 1

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(
            CELLS if (split == 1 and seg_parts > 1) else 1, fx.Float32
        )
        part.fill(0)
        total.fill(0)

        w_q = fx.make_rmem_tensor(4, fx.Int32)
        _save_v4(w_q, 0, fetch_w_p(first, 0))

        for step in range(fx.Int32(_raw(count))):
            g_u = first + fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_end)
            ws_cur, of_cur = _sload_f_pair(
                ws_ptr, of_ptr, _uniform_i32(f_dw_base + fx.Int32(_raw(g_u)) * 16)
            )
            dots = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            sx_cur = None

            for p in fx.range_constexpr(4):
                w_pair = _load_v4(w_q, 0)
                # Issue `qx` (and on p==3, `sx`) BEFORE `fetch_w_p(next)` so
                # `w_next` sits at the tail of VMEM FIFO -> `vmcnt >= 1`, 0 `vmcnt(0)`!
                qx_e0 = fetch_qx_k16(g_u, 4 * p + 0)
                qx_e1 = fetch_qx_k16(g_u, 4 * p + 1)
                qx_o0 = fetch_qx_k16(g_u, 4 * p + 2)
                qx_o1 = fetch_qx_k16(g_u, 4 * p + 3)
                if fx.const_expr(p == 3):
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[rm], _uniform(g_u * 4), 0)
                        for rm in fx.range_constexpr(tiles_m)
                    ]
                    w_n = fetch_w_p(g_nxt, 0)
                else:
                    w_n = fetch_w_p(g_u, p + 1)
                fx.rocdl.sched_barrier(0)

                for h in fx.range_constexpr(2):
                    m0 = _at(w_pair, 2 * h)
                    m1 = _at(w_pair, 2 * h + 1)
                    o0 = _permlanex16_i32(m0)
                    o1 = _permlanex16_i32(m1)
                    w_even = _unpack_2words(
                        llvm.select(is_half0, m0, o0), llvm.select(is_half0, m1, o1)
                    )
                    xe = qx_e0 if fx.const_expr(h == 0) else qx_e1
                    for rm in fx.range_constexpr(tiles_m):
                        dots[rm] = _wmma_iu8_wx(w_even, xe[rm], dots[rm])
                    w_odd = _unpack_2words(
                        llvm.select(is_half0, o0, m0), llvm.select(is_half0, o1, m1)
                    )
                    xo = qx_o0 if fx.const_expr(h == 0) else qx_o1
                    for rm in fx.range_constexpr(tiles_m):
                        dots[rm] = _wmma_iu8_wx(w_odd, xo[rm], dots[rm])
                fx.rocdl.sched_barrier(0)
                _save_v4(w_q, 0, w_n)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            for v in fx.range_constexpr(8):
                w_sc = _select_f16_from_word(ws_cur[v], odd)
                z_of = _select_f16_from_word(of_cur[v], odd)
                for rm in fx.range_constexpr(tiles_m):
                    dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(dots[rm], v)))
                    cell = rm * 8 + v
                    part[cell] = _fma(
                        w_sc, _fma(z_of, sx_f[rm], dot_f), fx.Float32(part[cell])
                    )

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

        if fx.const_expr(split == 4):
            stride_sp = CELLS * 32 * 4
            stride_wn = 4 * stride_sp
            my_base = wave_n * stride_wn + sp * stride_sp + lane * 4
            for cell in fx.range_constexpr(CELLS):
                llvm.store(
                    _raw(fx.Float32(part[cell])),
                    _gep(lds_ptr, my_base + cell * 128),
                    alignment=4,
                )
            if fx.const_expr(not _strip_barrier):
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
                    part[cell] = val
            if fx.const_expr(not _strip_barrier):
                _lds_barrier()

        # Coalesced 16-byte BF16 epilogue via union LDS (reusing reduction LDS!)
        res_arr = total if (split == 1 and len(ends) > 1) else part
        wave_ep_base = wave_n * (R * 32)
        if sp == 0:
            for rm in fx.range_constexpr(tiles_m):
                r_in_wg = rm * 16 + sub
                xs_v = fx.Float32(
                    llvm.bitcast(
                        _ty("f32"),
                        _buf_load_i32(
                            xs_rsrc, _min(row0 + r_in_wg, last_row) * 4, fx.Int32(0), 0
                        ),
                    )
                )
                row_lds = wave_ep_base + r_in_wg * 32
                for v in fx.range_constexpr(8):
                    val = fx.Float32(res_arr[rm * 8 + v]) * xs_v
                    bf16_v = llvm.fptrunc(_ty("bf16"), _raw(val))
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        bf16_v, _gep(lds_ptr, row_lds + col_in_tile * 2), alignment=2
                    )
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()
        if sp == 0:
            ep_row = lane >> 1
            ep_hc = lane & 1
            col_byte_base = (tile16 * 16 + ep_hc * 8) * 2
            row_stride_b = n_u * 2
            for rm in fx.range_constexpr(tiles_m):
                r_in_wg = rm * 16 + ep_row
                out_row = row0 + r_in_wg
                v4_bf16 = _load(
                    _gep(lds_ptr, wave_ep_base + r_in_wg * 32 + ep_hc * 16),
                    _vec(4, "i32"),
                    16,
                )
                if (out_row < m_u) & tile_ok:
                    _buf_store_v4(
                        v4_bf16,
                        y_rsrc,
                        out_row * row_stride_b + col_byte_base,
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
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


# ---------------------------------------------------------------------------
# 2D. Mid-M (`33 <= M <= 255`) Unpacked-in-LDS `iu8` W4A8
# ---------------------------------------------------------------------------


def _get_w4a8_unpacked_lds_launcher(
    k: int,
    bm: int,
    bn: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
):
    """Unpacked-in-LDS `iu8` W4A8 (`<= 96-118` VGPRs, `0` inner unpack, `0`
    permlanex16)."""
    key = (
        "xtx_v2_w4a8_ulds",
        k,
        bm,
        bn,
        waves_m,
        waves_n,
        k_stage,
        group_n,
        seg_parts,
        w_hint,
        _strip_barrier,
    )
    if key in _builders:
        return _builders[key]

    assert k_stage in (64, 128)
    assert bm % (16 * waves_m) == 0
    assert bn % (16 * waves_n) == 0

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    TM = bm // (16 * waves_m)
    BN_TILES = bn // 16
    TN = BN_TILES // waves_n

    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    B_UNITS = K_BLK32 * BN_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    B_HALF = B_PER_WAVE // 2

    PANEL_BYTES = 512
    STAGE_BYTES = K_BLK32 * BN_TILES * PANEL_BYTES
    HOLD_DW = B_PER_WAVE * 2
    CELLS = TM * TN * 8

    # Keep `total` in LDS for `seg_parts > 1` and `TM * TN >= 4` so VGPRs stay <= 118!
    TOTAL_IN_LDS = (
        seg_parts > 1
        and (TM * TN >= 4)
        and (2 * STAGE_BYTES + WAVES * CELLS * 32 * 4 <= 64 * 1024)
    )
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_OFF = 2 * STAGE_BYTES
    TOTAL_LDS_BYTES = (WAVES * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(2 * STAGE_BYTES + TOTAL_LDS_BYTES, WAVES * 512)
    LDS_DW = LDS_BYTES // 4

    kname = (
        f"xtx_v2_w4a8_ulds_k{k}_{bm}x{bn}_w{waves_m}x{waves_n}"
        f"_ks{k_stage}_gn{group_n}_s{seg_parts}_h{w_hint}"
        + ("_noracebar" if _strip_barrier else "")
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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
    ):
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

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        gm_u = fx.Uint32(_raw(grid_m))
        gn_u = fx.Uint32(_raw(grid_n))
        last_row = m_u - 1
        max_tiles16 = n_u >> 4

        pid = fx.Uint32(fx.block_idx.x)
        if fx.const_expr(group_n > 1):
            strip_size = gm_u * group_n
            strip = pid // strip_size
            first_n = strip * group_n
            gsz_n = _min(fx.Uint32(group_n), gn_u - first_n)
            in_strip = pid - first_n * gm_u
            blk_m = _uniform(in_strip // gsz_n)
            blk_n = _uniform(first_n + in_strip % gsz_n)
        else:
            blk_m = _uniform(pid % gm_u)
            blk_n = _uniform(pid // gm_u)

        tid = fx.Uint32(fx.thread_idx.x)
        wave = _uniform(tid >> 5)
        lane = tid & 31
        sub = lane & 15
        half = lane >> 4
        odd = _raw(half == 1)
        wm = _uniform(wave // waves_n) if fx.const_expr(waves_m > 1) else fx.Uint32(0)
        wn = _uniform(wave % waves_n)

        row0 = blk_m * bm
        tile0 = blk_n * BN_TILES
        band0 = wm * TM
        wtile0 = wn * TN

        x_voffs = [
            _min(row0 + (band0 + b) * 16 + sub, last_row) * k
            for b in fx.range_constexpr(TM)
        ]
        sx_voffs = [
            _min(row0 + (band0 + b) * 16 + sub, last_row) * (groups * 4)
            for b in fx.range_constexpr(TM)
        ]

        w_voff = sub * 16 + half * 8
        w_unit_soffs = []
        w_lds_panel_offs = []
        for c in fx.range_constexpr(B_PER_WAVE):
            u = (
                _uniform(wave * B_PER_WAVE + c)
                if fx.const_expr(B_PER_WAVE > 1)
                else wave
            )
            u_k32 = _uniform(u // BN_TILES)
            u_t = _uniform(u % BN_TILES)
            tl = _min(tile0 + u_t, max_tiles16 - 1)
            w_unit_soffs.append(
                _uniform((tl >> 1) * (16 * k) + u_k32 * 512 + (tl & 1) * 256)
            )
            w_lds_panel_offs.append(_uniform((u_k32 * BN_TILES + u_t) * PANEL_BYTES))

        w_rd_voff = wtile0 * PANEL_BYTES + sub * 16
        hold = fx.make_rmem_tensor(HOLD_DW, fx.Int32)

        def wfetch_range(g_u, s_idx_u, c_lo: int, c_hi: int):
            stage_soff = _uniform(g_u * 4096 + s_idx_u * (K_BLK32 * 512))
            for c in fx.range_constexpr(c_lo, c_hi):
                v2 = _buf_load_v2(
                    qw_rsrc, w_voff, _uniform(w_unit_soffs[c] + stage_soff), w_hint
                )
                hold[c * 2 + 0] = fx.Int32(_at(v2, 0))
                hold[c * 2 + 1] = fx.Int32(_at(v2, 1))

        def wfetch_all(g_u, s_idx_u):
            wfetch_range(g_u, s_idx_u, 0, B_PER_WAVE)

        def wstore(buf_b):
            l16 = lane * 16
            for c in fx.range_constexpr(B_PER_WAVE):
                w0 = _raw(fx.Int32(hold[c * 2 + 0]))
                w1 = _raw(fx.Int32(hold[c * 2 + 1]))
                unpacked = _unpack_2words(w0, w1)
                llvm.store(
                    unpacked,
                    _gep(lds_ptr, buf_b + w_lds_panel_offs[c] + l16),
                    alignment=16,
                )

        def load_x_band(g_u, k16_byte_off: int, b: int):
            return _buf_load_v4(
                qx_rsrc, x_voffs[b], _uniform(g_u * GROUP + k16_byte_off), 0
            )

        def load_sx_band(g_u, b: int):
            return _buf_load_i32(sx_rsrc, sx_voffs[b], _uniform(g_u * 4), 0)

        def pf_target(g_u, g_nxt, s_idx: int):
            if fx.const_expr(s_idx + 2 < STAGES_PER_G):
                return g_u, fx.Uint32(s_idx + 2)
            return g_nxt, fx.Uint32((s_idx + 2) - STAGES_PER_G)

        def dequant_group(g_u, acc, sx_raw, part):
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_raw[b]))
                for b in fx.range_constexpr(TM)
            ]
            g_f_dw = _uniform_i32(fx.Int32(_raw(g_u)) * 16)
            for j in fx.range_constexpr(TN):
                tl = _min(tile0 + wtile0 + j, max_tiles16 - 1)
                f_dw = _uniform_i32(
                    fx.Int32(_raw(tl >> 1)) * (groups * 16)
                    + g_f_dw
                    + fx.Int32(_raw(tl & 1)) * 8
                )
                ws_s, of_s = _sload_f_pair(ws_ptr, of_ptr, f_dw)
                for v in fx.range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_s[v], odd)
                    z_of = _select_f16_from_word(of_s[v], odd)
                    for b in fx.range_constexpr(TM):
                        c_idx = b * TN + j
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc[c_idx], v)))
                        part[c_idx * 8 + v] = _fma(
                            w_sc,
                            _fma(z_of, sx_f[b], dot_f),
                            fx.Float32(part[c_idx * 8 + v]),
                        )
                fx.rocdl.sched_barrier(0)

        def run_stage(g_u, g_nxt, s_idx: int, cur_b, nxt_b, acc, is_last: bool):
            k_base_b = s_idx * k_stage
            rx = [load_x_band(g_u, k_base_b, b) for b in fx.range_constexpr(TM)]
            fx.rocdl.sched_barrier(0)
            wstore(nxt_b)
            fx.rocdl.sched_barrier(0)
            sx_raw = [None] * TM
            g_pf, s_pf = pf_target(g_u, g_nxt, s_idx)

            N_K16 = K_BLK32 * 2
            if fx.const_expr(TM == 2 and TN == 1):
                for k16_i in fx.range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = cur_b + k32 * BN_TILES * PANEL_BYTES + k16 * 256
                    bw = _load(_gep(lds_ptr, p_off + w_rd_voff), _vec(4, "i32"), 16)
                    fx.rocdl.sched_barrier(0)

                    acc[0] = _wmma_iu8_wx(bw, rx[0], acc[0])
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx[0] = load_x_band(g_u, k_base_b + (k16_i + 1) * 16, 0)
                    else:
                        if fx.const_expr(is_last):
                            sx_raw[0] = load_sx_band(g_u, 0)
                        if fx.const_expr(B_PER_WAVE == 1):
                            if fx.const_expr(not is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, 0, B_HALF)
                    fx.rocdl.sched_barrier(0)

                    acc[1] = _wmma_iu8_wx(bw, rx[1], acc[1])
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx[1] = load_x_band(g_u, k_base_b + (k16_i + 1) * 16, 1)
                    else:
                        if fx.const_expr(is_last):
                            sx_raw[1] = load_sx_band(g_u, 1)
                        if fx.const_expr(B_PER_WAVE == 1):
                            if fx.const_expr(is_last):
                                wfetch_all(g_pf, s_pf)
                        else:
                            wfetch_range(g_pf, s_pf, B_HALF, B_PER_WAVE)
                    fx.rocdl.sched_barrier(0)
            else:
                for k16_i in fx.range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = cur_b + k32 * BN_TILES * PANEL_BYTES + k16 * 256
                    rx_nxt = None
                    for j in fx.range_constexpr(TN):
                        bw = _load(
                            _gep(lds_ptr, p_off + w_rd_voff + j * PANEL_BYTES),
                            _vec(4, "i32"),
                            16,
                        )
                        if fx.const_expr(j == 0):
                            if fx.const_expr(k16_i + 1 < N_K16):
                                rx_nxt = [
                                    load_x_band(g_u, k_base_b + (k16_i + 1) * 16, b)
                                    for b in fx.range_constexpr(TM)
                                ]
                            else:
                                if fx.const_expr(is_last):
                                    sx_raw = [
                                        load_sx_band(g_u, b)
                                        for b in fx.range_constexpr(TM)
                                    ]
                                wfetch_all(g_pf, s_pf)
                        fx.rocdl.sched_barrier(0)
                        for b in fx.range_constexpr(TM):
                            c_idx = b * TN + j
                            acc[c_idx] = _wmma_iu8_wx(bw, rx[b], acc[c_idx])
                        fx.rocdl.sched_barrier(0)
                    if fx.const_expr(k16_i + 1 < N_K16):
                        rx = rx_nxt
            return acc, sx_raw

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS if USE_TOTAL_RMEM else 1, fx.Float32)
        part.fill(0)
        total.fill(0)
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = fx.Uint32(TOTAL_LDS_OFF) + wave * (CELLS * 128) + lane * 4

        wfetch_all(fx.Uint32(0), fx.Uint32(0))
        wstore(fx.Uint32(0))
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()
        wfetch_all(fx.Uint32(0), fx.Uint32(1))

        g_last = fx.Uint32(groups - 1)
        for step in range(groups):
            g_u = fx.Uint32(_raw(step))
            g_nxt = _min(g_u + 1, g_last)
            acc = [_zeros_v8_i32() for _ in fx.range_constexpr(TM * TN)]

            for s_idx in fx.range_constexpr(STAGES_PER_G):
                cur_b = fx.Uint32(0 if (s_idx % 2 == 0) else STAGE_BYTES)
                nxt_b = fx.Uint32(STAGE_BYTES if (s_idx % 2 == 0) else 0)
                is_last = s_idx == STAGES_PER_G - 1
                acc, sx_raw = run_stage(g_u, g_nxt, s_idx, cur_b, nxt_b, acc, is_last)
                if fx.const_expr(is_last):
                    dequant_group(g_u, acc, sx_raw, part)
                if fx.const_expr(not _strip_barrier):
                    _lds_barrier()

            if fx.const_expr(len(ends) > 1):
                if fx.const_expr(TOTAL_IN_LDS):
                    if g_u == ends[0]:
                        for cell in fx.range_constexpr(CELLS):
                            llvm.store(
                                _raw(fx.Float32(part[cell])),
                                _gep(lds_ptr, tot_lds_base + cell * 128),
                                alignment=4,
                            )
                            part[cell] = fx.Float32(0)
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
                                part[cell] = fx.Float32(0)
                else:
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

        wave_ep_base = wave * 512
        ep_row = lane >> 1
        ep_hc = lane & 1
        row_stride_b = n_u * 2
        for b in fx.range_constexpr(TM):
            r_base = row0 + (band0 + b) * 16
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min(r_base + sub, last_row) * 4, fx.Int32(0), 0
                    ),
                )
            )
            for j in fx.range_constexpr(TN):
                raw_t = tile0 + wtile0 + j
                t_ok = raw_t < max_tiles16
                row_lds = wave_ep_base + sub * 32
                for v in fx.range_constexpr(8):
                    cell = (b * TN + j) * 8 + v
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
                if (out_row < m_u) & t_ok:
                    col_b = (raw_t * 16 + ep_hc * 8) * 2
                    _buf_store_v4(
                        v4_bf16, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )
                if fx.const_expr(j + 1 < TN or b + 1 < TM):  # noqa: SIM102
                    if fx.const_expr(not _strip_barrier):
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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, y, m, n, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


# ---------------------------------------------------------------------------
# 2E. Large-M (`M >= 256`) A/B-Swapped `iu4` W4A8
# ---------------------------------------------------------------------------


def _get_w4a8_iu4_launcher(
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
    """A/B-swapped `v_wmma_i32_16x16x16_iu4` W4A8 (`0` K-loop LDS/barriers/unpack)."""
    key = (
        "xtx_v2_w4a8_iu4",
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
    if key in _builders:
        return _builders[key]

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
        f"xtx_v2_w4a8_iu4_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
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
                fx.rocdl.sched_barrier(0)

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
                            part[cell] = fx.Float32(0)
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
                                part[cell] = fx.Float32(0)
                else:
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

        # Coalesced `buffer_store_b128` epilogue via tiny union LDS (512 B/wave).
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
        stream: fx.Stream,
    ):
        _kernel(qp, xs, sx, qw, ws, off, y, m, n, bands, grid_m, grid_n).launch(
            grid=(grid_m * grid_n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    _builders[key] = _launch
    return _launch


def xtx_w4a8_v2(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: XtxW4a8V2Config | None = None,
    _strip_barrier: bool = False,
) -> torch.Tensor:
    """Execute `VLLM_ROCM_GLIMMER_XTX_W4A8_V2` (`M = 1..2048`, TP1 & TP2)."""
    (m, k), n = qx.shape, ws.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    if m == 0:
        return y
    cfg = config if config is not None else pick_xtx_w4a8_v2(m, n, k)
    if cfg is None:
        raise ValueError(f"Unsupported XTX W4A8 v2 shape: M={m}, N={n}, K={k}")
    sp = _seg_parts_for_n(n)

    if cfg.family == "dot":
        split = 1 if sp == 1 else cfg.split
        grid_n = n // 32
        launch = _get_w4a8_dot_launcher(
            k, cfg.rows_cap, split, cfg.w_hint, _strip_barrier
        )
        ckey = (
            "xtx_v2_w4a8_dot",
            qx.device,
            k,
            cfg.rows_cap,
            split,
            cfg.w_hint,
            _strip_barrier,
        )
        tensors = (
            qx.reshape(-1).view(torch.int32),
            xs.reshape(-1).view(torch.int32),
            sx.reshape(-1),
            qw.reshape(-1).view(torch.int32),
            ws.reshape(-1).view(torch.int32),
            off.reshape(-1).view(torch.int32),
            y.view(-1).view(torch.int32),
        )
        _run_compiled(
            ckey, launch, tensors, range(len(tensors)), (m, n, grid_n, _stream(qx))
        )
        return y

    if cfg.family == "ldsx":
        bm = 16 * cfg.tiles_m
        bn = 16 * cfg.waves_n
        grid_n = (n + bn - 1) // bn
        grid_m = (m + bm - 1) // bm
        launch = _get_w4a8_ldsx_launcher(
            k, cfg.tiles_m, cfg.waves_n, sp, cfg.w_hint, _strip_barrier
        )
        ckey = (
            "xtx_v2_w4a8_ldsx",
            qx.device,
            k,
            cfg.tiles_m,
            cfg.waves_n,
            sp,
            cfg.w_hint,
            _strip_barrier,
        )
        tensors = (
            qx.reshape(-1).view(torch.int32),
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
            (m, n, grid_n, grid_m, _stream(qx)),
        )
        return y

    if cfg.family == "reg_split":
        split = 1 if sp == 1 else cfg.split
        bm = 16 * cfg.tiles_m
        bn = 16 * cfg.waves_n
        grid_n = (n + bn - 1) // bn
        grid_m = (m + bm - 1) // bm
        launch = _get_w4a8_reg_split_launcher(
            k, cfg.tiles_m, cfg.waves_n, split, sp, cfg.w_hint, _strip_barrier
        )
        ckey = (
            "xtx_v2_w4a8_reg_split",
            qx.device,
            k,
            cfg.tiles_m,
            cfg.waves_n,
            split,
            sp,
            cfg.w_hint,
            _strip_barrier,
        )
        tensors = (
            qx.reshape(-1).view(torch.int32),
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
            (m, n, grid_n, grid_m, _stream(qx)),
        )
        return y

    if cfg.family == "unpacked_lds":
        grid_m = (m + cfg.bm - 1) // cfg.bm
        grid_n = (n + cfg.bn - 1) // cfg.bn
        launch = _get_w4a8_unpacked_lds_launcher(
            k,
            cfg.bm,
            cfg.bn,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _strip_barrier,
        )
        ckey = (
            "xtx_v2_w4a8_ulds",
            qx.device,
            k,
            cfg.bm,
            cfg.bn,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _strip_barrier,
        )
        tensors = (
            qx.reshape(-1).view(torch.int32),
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
            (m, n, grid_m, grid_n, _stream(qx)),
        )
        return y

    if cfg.family == "iu4":
        bm = 16 * cfg.tiles_m * cfg.waves_m
        bn = 16 * cfg.tiles_n * cfg.waves_n
        # Respect 64 KiB LDS limit if a sweep passes waves_n=8 on seg_parts=4 + tm>=3
        eff_wn = (
            4
            if (sp > 1 and cfg.tiles_m * cfg.tiles_n >= 6 and cfg.waves_n > 4)
            else cfg.waves_n
        )
        bn = 16 * cfg.tiles_n * eff_wn
        grid_m = (m + bm - 1) // bm
        grid_n = (n + bn - 1) // bn
        bands = max(1, cfg.band_rows // bm)
        qp = xtx_v2_planes(qx)
        launch = _get_w4a8_iu4_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            eff_wn,
            cfg.lead,
            sp,
            cfg.w_hint,
            _strip_barrier,
        )
        ckey = (
            "xtx_v2_w4a8_iu4",
            qx.device,
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            eff_wn,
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
            (m, n, bands, grid_m, grid_n, _stream(qx)),
        )
        return y

    raise ValueError(f"Unknown XtxW4a8V2Config.family: {cfg.family!r}")


# ===========================================================================
# Zero-Late-JIT Warmup (`0` Late Compiles Across ALL Reachable M Buckets)
# ===========================================================================


def warm_up_w4a8_v2(qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor) -> None:
    """Precompile EVERY reachable `XTX_W4A8_V2` kernel for `(N, K)` -> 0 late JIT."""
    from . import int4_rdna3_kernels as base_k

    n, groups = ws.shape
    k = groups * GROUP
    dev = qw.device
    seen: set[XtxW4a8V2Config] = set()
    # Cover every bucket boundary across M = 1..2048 using compact dynamic shapes.
    for m_probe in (1, 2, 4, 16, 32, 64, 128, 256, 512, 1024):
        cfg = pick_xtx_w4a8_v2(m_probe, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        m_run = min(m_probe, 64)
        x = torch.zeros((m_run, k), dtype=torch.bfloat16, device=dev)
        qx, xs, sx = base_k.act_quant(x)
        xtx_w4a8_v2(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_swiglu_v2(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_rounds: tuple[bool, ...] = (False, True),
) -> None:
    """Precompile EVERY reachable `XTX_FUSED_SWIGLU_V2` + quant kernel -> 0 late JIT.

    Warms BOTH `parallel=False` (local row peaks, 0 all_gathers) AND
    `parallel=True` (`reduce_row_peaks` + `peak_act_quant(peak_tiles=2)`),
    and BOTH `single_round=False` and `single_round=True` across `M = 1..2048`.
    """
    from . import int4_rdna3_kernels as base_k

    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    half_n = n // 2
    dev = qw.device

    seen: set[XtxSwigluV2Config] = set()
    seen_small_t: set[int] = set()
    seen_large_t: set[int] = set()

    for m_probe in (1, 2, 4, 16, 32, 64, 128, 256, 512, 1024):
        cfg = pick_xtx_swiglu_v2(m_probe, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        m_run = min(m_probe, 64)
        x = torch.zeros((m_run, k), dtype=torch.bfloat16, device=dev)
        qx, xs, sx = base_k.act_quant(x)
        large_m = cfg.family in ("unpacked_lds", "iu4")
        for sr in single_rounds:
            h_out, tile_peaks = xtx_v2_swiglu_peaks(
                qx, xs, sx, qw, ws, off, config=cfg, single_round=sr
            )
        t_val = tile_peaks.shape[1]
        if large_m:
            if t_val not in seen_large_t:
                seen_large_t.add(t_val)
                row_p = xtx_v2_reduce_row_peaks(tile_peaks)
                xtx_v2_peak_act_quant(h_out, row_p, large_m=True)
                xtx_v2_peak_act_quant(h_out, tile_peaks, large_m=True)
        else:
            if t_val not in seen_small_t:
                seen_small_t.add(t_val)
                xtx_v2_peak_act_quant(h_out, tile_peaks, large_m=False)
                xtx_v2_reduce_row_peaks(tile_peaks)

    # Always warm `peak_tiles == 2` for TP2 `parallel=True` in both small & large M.
    dummy_h = torch.zeros((16, half_n), dtype=torch.bfloat16, device=dev)
    dummy_p2 = torch.zeros((16, 2), dtype=torch.float32, device=dev)
    xtx_v2_peak_act_quant(dummy_h, dummy_p2, large_m=False)
    xtx_v2_peak_act_quant(dummy_h, dummy_p2, large_m=True)


# Silicon-qualified gfx1100 ranges from xtx-g1-33 (TP1) and xtx-g1-32 (TP2).
_PINNED_W4 = {
    (6656, 4096): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=32,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (6656, 19968): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=32,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (8704, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            33,
            64,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=64,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=128,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (39936, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="ldsx",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=8,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            33,
            64,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=128,
                waves_m=2,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (202048, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="ldsx",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=8,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="ldsx",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=8,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            33,
            64,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=128,
                waves_m=2,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (2048, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=1,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=1,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=3,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (2304, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=1,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=1,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (4352, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=1,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (6656, 2048): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            33,
            64,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=32,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=3,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (6656, 9984): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=32,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (19968, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="ldsx",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=8,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            33,
            64,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=128,
                waves_m=2,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxW4a8V2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=1,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=128,
                bn=128,
                waves_m=4,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (101024, 6656): (
        (
            5,
            16,
            XtxW4a8V2Config(
                family="ldsx",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=8,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            17,
            32,
            XtxW4a8V2Config(
                family="reg_split",
                rows_cap=1,
                tiles_m=2,
                tiles_n=2,
                bm=64,
                bn=64,
                waves_m=2,
                waves_n=2,
                split=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            33,
            64,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=128,
                waves_m=2,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxW4a8V2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                tiles_n=2,
                bm=64,
                bn=128,
                waves_m=2,
                waves_n=4,
                split=4,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
}


def pick_xtx_w4a8_v2(m: int, n: int, k: int) -> XtxW4a8V2Config | None:
    for first, last, config in _PINNED_W4.get((n, k), ()):
        if first <= m <= last:
            return config
    return None


_PINNED_SW = {
    (39936, 6656): (
        (
            33,
            64,
            XtxSwigluV2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                bm=64,
                bn_out=64,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxSwigluV2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                bm=64,
                bn_out=64,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxSwigluV2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                bm=64,
                bn_out=64,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxSwigluV2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                bm=128,
                bn_out=64,
                waves_m=4,
                waves_n=4,
                k_stage=128,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxSwigluV2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                bm=128,
                bn_out=64,
                waves_m=4,
                waves_n=4,
                k_stage=128,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
    (19968, 6656): (
        (
            33,
            64,
            XtxSwigluV2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                bm=64,
                bn_out=32,
                waves_m=2,
                waves_n=2,
                k_stage=64,
                group_n=2,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            65,
            255,
            XtxSwigluV2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=2,
                bm=64,
                bn_out=64,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            256,
            511,
            XtxSwigluV2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                bm=64,
                bn_out=64,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                group_n=4,
                lead=2,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            512,
            1023,
            XtxSwigluV2Config(
                family="iu4",
                rows_cap=1,
                tiles_m=4,
                bm=64,
                bn_out=64,
                waves_m=1,
                waves_n=4,
                k_stage=64,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
        (
            1024,
            2048,
            XtxSwigluV2Config(
                family="unpacked_lds",
                rows_cap=1,
                tiles_m=1,
                bm=128,
                bn_out=64,
                waves_m=4,
                waves_n=4,
                k_stage=128,
                group_n=4,
                lead=1,
                band_rows=256,
                w_hint=0,
            ),
        ),
    ),
}


def pick_xtx_swiglu_v2(m: int, n: int, k: int) -> XtxSwigluV2Config | None:
    for first, last, config in _PINNED_SW.get((n, k), ()):
        if first <= m <= last:
            return config
    return None
