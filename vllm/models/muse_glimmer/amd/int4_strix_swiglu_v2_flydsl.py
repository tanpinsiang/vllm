# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FlyDSL Wave32 fused SwiGLU + INT8 act_quant kernels for Strix Halo
(`gfx1151`).

Implements two independent default-OFF native FlyDSL kernel suites reusing
`int4_rdna3.pack()`'s exact weight layout (ZERO weight repacking) and preserving
the exact `fractional_q4` `GROUP=256` integer dot-product, segmented FP32 group
reduction order (`diff_bytes == 0` across `qx`, `xs`, `sx` vs unfused
`int4_rdna3.w4a8()` + `fuse_mlp_flydsl`), FlyDSL 0.5.5 `<= 4`-dword scalar loads
(`fx.rocdl.s_buffer_load(..., count=4)` / `count=1`), and zero-recompile runtime
dynamic shared memory CU LDS residency caps (`lds_cap_kb in {0, 16, 32, 48, 64}`):

1. `VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2` (`1 <= M <= 32`, `c1` `4K` & `c4`):
   Forensic fix of `0a4555f5db`'s `+2.08 ms / 52L` regression at `M=16` and
   `+1.50 ms / 52L` regression at `M=32`:
   - Built directly on top of winning `K2` (`strix_k2_ldsx`, `228.5 GB/s` on
     Strix Halo) with **Ping-Pong Full-Group Burst Streaming**:
     - Phase A computes ALL `16 * tiles_m` WMMAs + dequant of `gate(g)` while
       prefetching ALL `4 x buffer_load_b128` (`2 KiB` contiguous burst!) of
       `up(g)` + `s_buffer_load(..., count=4)` factors (`ws_u`, `off_u`).
     - Phase B computes ALL `16 * tiles_m` WMMAs + dequant of `up(g)` while
       prefetching ALL `4 x buffer_load_b128` (`2 KiB` contiguous burst!) of
       `gate(g+1)` + `s_buffer_load(..., count=4)` factors (`ws_g`, `off_g`) +
       `sx(g+1)`, then commits pre-fetched `x(g+1)` -> `LDS[nxt_b]` and issues
       `fetch_x(g+2)` (**ALWAYS** prefetched, even at `M=32` -> `0` K-loop
       `vmcnt(0)` stalls!).
   - Eliminates `0a4555f5db`'s 5 regressions:
     (a) Single contiguous `2 KiB` DRAM burst per wave at any instant (eliminates
         simultaneous interleaved `gate`/`up` requests `66.5 MB` apart).
     (b) Full 16-WMMA prefetch window + only 2 `sched_barrier(0)` per group
         (vs `0a4555f5db`'s 8-WMMA window + 16 `sched_barrier(0)`).
     (c) Shared `dots` & `w_q` VGPRs between `gate` and `up` -> `<= 96` VGPRs
         (`16 w/SIMD` max occupancy at `M=1..16`) and `<= 124` VGPRs (`12 w/SIMD`
         at `M=17..32`), `0` spills, `0` private scratch.
     (d) Prefetched `ws`/`off`/`sx` via FlyDSL 0.5.5 `<= 4`-dword scalar loads.
     (e) Full `waves_n in {2, 4, 6, 8}` sweep (including `wn=2` matching K2's
         64-total-col WG footprint & 624 WGs!) + runtime `lds_cap_kb` + `M=1`
         support!

2. `VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU` (`M >= 32`, `c4..c64` & Prefill):
   Paired `(gate, up)` A/B-swapped `v_wmma_i32_16x16x16_iu4` large-M kernel:
   - Consumes raw packed `int4_rdna3.pack()` UINT4 weights directly with **ZERO
     weight-unpack VALU**, **ZERO `v_permlanex16_b32`**, **ZERO K-loop LDS**,
     and **ZERO K-loop barriers**, hitting GFX11's peak `48.4 TF` WMMA rate!
   - A/B swap (`A = qw` unsigned u4, `B = qp` signed high / unsigned low nibble)
     gives each lane a single row `sub = lane % 16` and 8 columns `2*v + half`,
     which:
     - Cuts `sx` register pressure `8x` (`TILES_M` VGPRs instead of `8*TILES_M`,
       eliminating `sf` packing in `planes`!).
     - Uses wave-uniform `soffset` + shared single `voffset = sub * 16` for all
       `qp` and `qw` `buffer_load_b128`s (eliminating `20+` 64-bit pointer VGPRs).
     - Uses FlyDSL 0.5.5 `<= 4`-dword `s_buffer_load(..., count=4)` for `ws`/`off`
       (0 factor VGPRs, 0 factor VMEM).
     - Fuses exact BF16 `SiLU(gate) * up` in registers, writes `h_out [M, N/2]`
       BF16 via coalesced 16-byte `buffer_store_b128`, emits per-WG `tile_peaks`
       via 1-shuffle (`shuffle_xor(16)`) + LDS reduction, and eliminates writing
       & reading back `[M, 39936]` BF16 (`~8.5 GB / 52L` saved at `M=2048`!).
   - Supports zero-recompile runtime dynamic LDS cap (`lds_cap_kb in {0,16,32,48,64}`
     matching `ROCm/plasm` PR #144 & `stx-13` `-94.4 ms` winner!) + `band_rows`
     MALL swizzle + clean 2-phase `reduce_row_peaks + peak_act_quant` (`0`-shuffle
     scalar-peak fast path, exact IEEE-754 FP32 division + `rint`).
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

_compiled_strix_v2: dict[tuple, Callable[..., None]] = {}
_strix_v2_builders: dict[tuple, tuple[Callable, int]] = {}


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


def _strix_seg_parts(n: int, m: int | None = None) -> int:
    """Exact `int4_rdna3.w4a8()` FP32 segment count for `(N, M)`.

    - Wide layers (`N > 16384`, e.g. `gate_up 39936`): always `1` across all M.
    - Narrow layers (`N <= 16384`): `1` when `M >= 512` and
      `VLLM_ROCM_GLIMMER_INT4_PREFILL` is enabled (matching `int4_prefill_kernels`
      single-chain `ends=(k // GROUP - 1,)` — fixes `0a4555f5db` M=512 mismatch!),
      otherwise `4`.
    """
    if n > 16384:
        return 1
    if m is not None and m >= 512:
        from vllm import envs

        if envs.VLLM_ROCM_GLIMMER_INT4_PREFILL:
            return 1
    return 4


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


def _sload1(ptr, dw_offset):
    """FlyDSL 0.5.5 compatible 32-bit scalar buffer load (`count=1`)."""
    return fx.Int32(fx.rocdl.s_buffer_load(ptr, _uniform_i32(dw_offset), count=1))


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
    """A/B-swapped GFX11 `iu4` WMMA (16x16x16): unsigned A=W u4, B=X nibble.

    Identical accumulator mapping to `_wmma_iu8_wx`: lane `l` (`sub = l % 16`,
    `half = l // 16`) holds row `sub` and columns `2 * v + half` (`v = 0..7`).
    Consumes raw `int4_rdna3.pack()` UINT4 words directly (0 unpack VALU!).
    """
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
    """Explicit DenseElementsAttr zero splat for single-chain WMMA loops."""
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _zeros_v8_i32_fresh():
    """Coalescer-proof zero `v8i32` for multi-chain GFX11 `v_wmma` loops.

    Works around an LLVM AMDGPU `gfx1151` backend miscompilation where a second
    `llvm.amdgcn.wmma.i32.16x16x16.iu8(..., <8 x i32> zeroinitializer)` chain in
    the same loop body drops the zero-copy and reuses stale VGPRs as `src2`.
    Eight scalar `v_mov_b32 $0, 0` (`=v`, legal for any VGPR parity) allow LLVM's
    VOPD combiner to pair them into 4x `v_dual_mov_b32` (4 cycles) while
    guaranteeing fresh zero-initialization before every chain.
    """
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


def _select_f16_from_word(word_i32, odd):
    """Extract even (`odd=False`) or odd (`odd=True`) FP16 from an i32 as FP32."""
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    lo = _at(pair, 0)
    hi = _at(pair, 1)
    return _f32(llvm.select(odd, hi, lo))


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
    compiled = _compiled_strix_v2.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for index in dynamic_dims:
        wrapped[index].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled_strix_v2[key] = compiled


# ===========================================================================
# Shared Phase-2 Quantizers (`reduce_row_peaks` + `peak_act_quant`)
# ===========================================================================


def _get_strix_v2_reduce_row_peaks_launcher(peak_tiles: int):
    """Lean 0-LDS, 0-barrier single-wave32 reducer `[M, T] -> [M, 1]` FP32."""
    key = ("strix_v2_reduce_row_peaks", peak_tiles)
    if key in _strix_v2_builders:
        return _strix_v2_builders[key]

    vec4 = peak_tiles % 4 == 0
    n_v4 = peak_tiles // 4
    kname = f"strix_v2_reduce_row_peaks_t{peak_tiles}"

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

    _strix_v2_builders[key] = (_launch, 0)
    return _launch, 0


def _get_strix_v2_peak_act_quant_launcher(
    k: int,
    peak_tiles: int,
    groups_per_wg: int,
):
    """Lean 0-LDS, 0-barrier exact `fractional_q4` INT8 quantizer.

    - `peak_tiles == 1`: single FlyDSL 0.5.5 `s_buffer_load(..., count=1)`
      (0 shuffles, 0 peak VMEM reads!).
    - `peak_tiles > 1`: vectorized `buffer_load_b128` tile-peak reduction.
    - Uses exact IEEE-754 FP32 division (`v / scale`) + `rint` (`diff_bytes == 0`).
    """
    key = ("strix_v2_peak_act_quant", k, peak_tiles, groups_per_wg)
    if key in _strix_v2_builders:
        return _strix_v2_builders[key]

    groups = k // GROUP
    n_blocks = (groups + groups_per_wg - 1) // groups_per_wg
    vec4 = peak_tiles % 4 == 0
    n_v4 = peak_tiles // 4
    kname = f"strix_v2_peak_act_quant_k{k}_t{peak_tiles}_g{groups_per_wg}"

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

        # Hoist vectorized 16B BF16 loads (8 BF16s/lane = 512B coalesced wave32).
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

        # Exact fractional_q4 scale: max(peak / 127.0, 2^-24) rounded to fp16 -> f32.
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
                    # Exact IEEE-754 FP32 division + rint (NEVER * rcp!).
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

    _strix_v2_builders[key] = (_launch, 0)
    return _launch, 0


def _default_groups_per_wg(groups: int, large_m: bool) -> int:
    if groups >= 39 and groups % 3 == 0:
        return 3
    if groups >= 32 and groups % 2 == 0:
        return 2
    return 1


def strix_v2_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    """Lean 0-LDS `[M, T] -> [M, 1]` FP32 row max-abs reducer."""
    m, peak_tiles = tile_peaks.shape
    row_peaks = torch.empty((m, 1), dtype=torch.float32, device=tile_peaks.device)
    if m == 0:
        return row_peaks
    launch, _ = _get_strix_v2_reduce_row_peaks_launcher(peak_tiles)
    ckey = ("strix_v2_reduce_row_peaks", tile_peaks.device, peak_tiles)
    _run_compiled(
        ckey,
        launch,
        (tile_peaks.view(-1).view(torch.int32), row_peaks.view(-1)),
        (0, 1),
        (m, _stream(tile_peaks)),
    )
    return row_peaks


def strix_v2_peak_act_quant(
    h_out: torch.Tensor,
    peaks: torch.Tensor,
    groups_per_wg: int | None = None,
    *,
    large_m: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lean 0-LDS exact `fractional_q4` INT8 quantizer."""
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
    launch, _ = _get_strix_v2_peak_act_quant_launcher(k, peak_tiles, groups_per_wg)
    ckey = ("strix_v2_peak_act_quant", h_out.device, k, peak_tiles, groups_per_wg)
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


# ===========================================================================
# Deliverable 1: `VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2` (`1 <= M <= 32`)
# ===========================================================================


@dataclass(frozen=True)
class StrixK2SwigluV2Config:
    """Ping-Pong Full-Group Burst schedule for Strix Halo `M=1..32` SwiGLU."""

    tiles_m: int  # 1 (1 <= M <= 16) or 2 (17 <= M <= 32)
    waves_n: int  # 2, 4, 6, or 8 (output cols per WG = 16 * waves_n)
    w_hint: int = 0  # buffer_load aux hint (0=default, 2=SLC streaming)
    lds_cap_kb: int = 0  # runtime dynamic smem cap (0 optimal for M=1..32 per stx-15)
    two_stage_peak: bool = False  # True -> reduce_row_peaks + peak_act_quant(1)

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m

    @property
    def bn_out(self) -> int:
        return 16 * self.waves_n


STRIX_K2_SWIGLU_V2_M16_SWEEP: tuple[tuple[str, StrixK2SwigluV2Config], ...] = (
    ("k2sw_m16_wn2_h0", StrixK2SwigluV2Config(1, 2, 0, 0, False)),
    ("k2sw_m16_wn2_h2", StrixK2SwigluV2Config(1, 2, 2, 0, False)),
    ("k2sw_m16_wn4_h0", StrixK2SwigluV2Config(1, 4, 0, 0, False)),
    ("k2sw_m16_wn4_h2", StrixK2SwigluV2Config(1, 4, 2, 0, False)),
    ("k2sw_m16_wn4_h0_2stg", StrixK2SwigluV2Config(1, 4, 0, 0, True)),
    ("k2sw_m16_wn6_h0", StrixK2SwigluV2Config(1, 6, 0, 0, False)),
    ("k2sw_m16_wn8_h0", StrixK2SwigluV2Config(1, 8, 0, 0, False)),
    ("k2sw_m16_wn8_h2", StrixK2SwigluV2Config(1, 8, 2, 0, False)),
)

STRIX_K2_SWIGLU_V2_M32_SWEEP: tuple[tuple[str, StrixK2SwigluV2Config], ...] = (
    ("k2sw_m32_wn4_h0", StrixK2SwigluV2Config(2, 4, 0, 0, False)),
    ("k2sw_m32_wn4_h2", StrixK2SwigluV2Config(2, 4, 2, 0, False)),
    ("k2sw_m32_wn4_h0_2stg", StrixK2SwigluV2Config(2, 4, 0, 0, True)),
    ("k2sw_m32_wn6_h0", StrixK2SwigluV2Config(2, 6, 0, 0, False)),
    ("k2sw_m32_wn8_h0", StrixK2SwigluV2Config(2, 8, 0, 0, False)),
    ("k2sw_m32_wn8_h2", StrixK2SwigluV2Config(2, 8, 2, 0, False)),
)


def pick_strix_k2_swiglu_v2(m: int, n: int, k: int) -> StrixK2SwigluV2Config | None:
    """Default Strix Halo K2 SwiGLU v2 schedule (`1 <= M <= 32`).

    Uses `lds_cap_kb=0` (native static LDS) because `stx-15` silicon proved
    explicit LDS caps hurt `M=16..256` (`58.05 ms` vs `58.69..59.00 ms` at M=16;
    `60.52 ms` vs `61.49..64.54 ms` at M=32); `32 KiB` caps are reserved for
    `M >= 512` large-M prefill (`stx-13` `-94.39 ms` winner).
    """
    if m < 1 or m > 32 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if m <= 16:
        return StrixK2SwigluV2Config(
            tiles_m=1, waves_n=4, w_hint=0, lds_cap_kb=_env_lds_cap_kb(0)
        )
    return StrixK2SwigluV2Config(
        tiles_m=2, waves_n=4, w_hint=0, lds_cap_kb=_env_lds_cap_kb(0)
    )


def _get_strix_k2_swiglu_v2_launcher(
    k: int,
    tiles_m: int,
    waves_n: int,
    seg_parts: int,
    w_hint: int,
    single_round: bool,
    _strip_barrier: bool = False,
):
    """Build K2 Ping-Pong Full-Group Burst fused gate+up SwiGLU kernel."""
    key = (
        "strix_k2_swiglu_v2",
        k,
        tiles_m,
        waves_n,
        seg_parts,
        w_hint,
        single_round,
        _strip_barrier,
    )
    if key in _strix_v2_builders:
        return _strix_v2_builders[key]

    assert tiles_m in (1, 2)
    assert waves_n in (2, 4, 6, 8)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    R = 16 * tiles_m
    THREADS = 32 * waves_n
    N_X_CHUNKS = R * 16  # 16 uint4s per row per K=256 group
    X_ITERS = (N_X_CHUNKS + THREADS - 1) // THREADS
    X_EXACT = X_ITERS * THREADS == N_X_CHUNKS

    SX_BUF_BYTES = R * 256  # 4096 B (M<=16) or 8192 B (M<=32)
    EP_BF16_BYTES = waves_n * R * 32
    EP_PEAK_BYTES = waves_n * R * 4
    CELLS = tiles_m * 8
    # Narrow unit tests (`seg_parts == 4`) with `tiles_m == 2` keep `total` in a
    # dedicated LDS tail (touched 4 times total) so VGPRs stay <= 124 (0 spills).
    # Production `gate_up` (`N=39936`) has `seg_parts == 1` -> 0 extra LDS!
    TOTAL_IN_LDS = seg_parts > 1 and tiles_m == 2
    TOTAL_LDS_OFF = 2 * SX_BUF_BYTES
    TOTAL_LDS_BYTES = (waves_n * 2 * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(2 * SX_BUF_BYTES + TOTAL_LDS_BYTES, EP_BF16_BYTES + EP_PEAK_BYTES)
    LDS_DW = LDS_BYTES // 4

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"strix_k2_swiglu_v2_k{k}_m{R}_bn{16 * waves_n}"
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

        # Uniform weight base offsets (512B coalesced wave32 loads -> 2 KiB burst!).
        w_soff_g = gate_strip32 * (16 * k) + sub16 * 256
        w_soff_u = up_strip32 * (16 * k) + sub16 * 256
        w_voff = half * 512 + sub * 16

        # Uniform dword offsets for FlyDSL 0.5.5 `s_buffer_load(..., count=4)`.
        f_dw_g = _uniform_i32(gate_strip32 * (groups * 16) + sub16 * 8)
        f_dw_u = _uniform_i32(up_strip32 * (groups * 16) + sub16 * 8)

        # Precompute cooperative X offsets when X_ITERS <= 2 (cheap 2-4 VGPRs);
        # recompute on the fly when X_ITERS >= 3 (saves 6-8 VGPRs on wn=2 / M=32).
        PRECOMP_X = X_ITERS <= 2
        x_voffs = []
        x_lds_offs = []
        x_guards = []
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

        def fetch_w_stream(w_soff_base, g):
            """Issue ALL 4 contiguous `buffer_load_b128` (2 KiB
            burst) for one stream.
            """
            soff = w_soff_base + g * 4096
            return [
                _buf_load_v4(qw_rsrc, w_voff + p * 1024, soff, w_hint)
                for p in fx.range_constexpr(4)
            ]

        def fetch_f_stream(f_dw_base, g):
            """Issue FlyDSL 0.5.5 `<= 4`-dword scalar loads (`<= b128`) for ws & off."""
            off_lo = _uniform_i32(f_dw_base + fx.Int32(_raw(g)) * 16)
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

        # Single shared rolling 2 KiB weight queue + factor queue (NO loop-carried
        # `x_q`! `x(g+1)` is prefetched inside Phase B hidden behind all 16*tiles_m
        # `up(g)` WMMAs + dequant, saving `4*X_ITERS` VGPRs with 0 vmcnt(0)!).
        g_last = fx.Uint32(groups - 1)
        w_q = fx.make_rmem_tensor(16, fx.Int32)
        ws_q = fx.make_rmem_tensor(8, fx.Int32)
        of_q = fx.make_rmem_tensor(8, fx.Int32)
        sx_q = fx.make_rmem_tensor(tiles_m, fx.Int32)

        # Prologue: load x(0), gate(0) 2 KiB burst + factors + sx(0); commit x(0).
        x0 = fetch_x(fx.Uint32(0))
        _save_v4_list(w_q, 0, fetch_w_stream(w_soff_g, fx.Uint32(0)))
        ws0, of0 = fetch_f_stream(f_dw_g, fx.Uint32(0))
        _save_words8(ws_q, 0, ws0)
        _save_words8(of_q, 0, of0)
        sx0 = fetch_sx(fx.Uint32(0))
        for rm in fx.range_constexpr(tiles_m):
            sx_q[rm] = fx.Int32(sx0[rm])
        commit_x(fx.Uint32(0), x0)
        if fx.const_expr(not _strip_barrier):
            _lds_barrier()

        sub_swiz = sub & 7
        tot_lds_base = fx.Uint32(0)
        if fx.const_expr(TOTAL_IN_LDS):
            tot_lds_base = TOTAL_LDS_OFF + wave_n * (2 * CELLS * 32 * 4) + lane * 4

        def _compute_and_dequant(w_cur, ws_cur, of_cur, sx_f, buf_b, part_dst):
            """Exact K2 16*tiles_m WMMA chain + group dequant."""
            dots = [None for _ in fx.range_constexpr(tiles_m)]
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
                        if fx.const_expr(p == 0 and h == 0):
                            dots[rm] = _zeros_v8_i32_fresh()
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
                if fx.const_expr(not X_EXACT or (tiles_m == 1 and X_ITERS >= 3)):
                    fx.rocdl.sched_barrier(0)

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

            # ---- Phase A: compute gate(g) while prefetching up(g) 2 KiB burst ----
            wg_cur = _load_v4_list(w_q, 0, 4)
            wsg_cur = _load_words8(ws_q, 0)
            ofg_cur = _load_words8(of_q, 0)
            sx_cur = [_raw(fx.Int32(sx_q[rm])) for rm in fx.range_constexpr(tiles_m)]

            _save_v4_list(w_q, 0, fetch_w_stream(w_soff_u, g_u))
            wsu_n, ofu_n = fetch_f_stream(f_dw_u, g_u)
            _save_words8(ws_q, 0, wsu_n)
            _save_words8(of_q, 0, ofu_n)
            fx.rocdl.sched_barrier(0)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[rm]))
                for rm in fx.range_constexpr(tiles_m)
            ]
            _compute_and_dequant(wg_cur, wsg_cur, ofg_cur, sx_f, buf_b, part_g)

            # ---- Phase B: compute up(g) while prefetching x(g+1) + gate(g+1) ----
            # Issue `fetch_x(g_nxt)` BEFORE `fetch_w_stream(gate, g_nxt)` so `x(g+1)`
            # finishes strictly ahead of `gate(g+1)` + `sx(g+1)` in VMEM FIFO ->
            # `commit_x` waits on `vmcnt(4 + tiles_m)` (`0` vmcnt(0) stalls!) and
            # `x_nxt` is NOT loop-carried across Phase A (saves `4*X_ITERS` VGPRs!).
            wu_cur = _load_v4_list(w_q, 0, 4)
            wsu_cur = _load_words8(ws_q, 0)
            ofu_cur = _load_words8(of_q, 0)

            x_nxt = fetch_x(g_nxt)
            fx.rocdl.sched_barrier(0)
            _save_v4_list(w_q, 0, fetch_w_stream(w_soff_g, g_nxt))
            wsg_n, ofg_n = fetch_f_stream(f_dw_g, g_nxt)
            _save_words8(ws_q, 0, wsg_n)
            _save_words8(of_q, 0, ofg_n)
            sx_n = fetch_sx(g_nxt)
            for rm in fx.range_constexpr(tiles_m):
                sx_q[rm] = fx.Int32(sx_n[rm])
            fx.rocdl.sched_barrier(0)

            _compute_and_dequant(wu_cur, wsu_cur, ofu_cur, sx_f, buf_b, part_u)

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
                                            lds_ptr,
                                            tot_lds_base + (CELLS + cell) * 128,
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

        # Epilogue: exact BF16 SwiGLU + 1-shuffle row peak + union-LDS coalesced
        # 16-byte `buffer_store_b128` + cross-wave row peak emission!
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
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, h_out, peaks, m, n, grid_n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _strix_v2_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def strix_k2_swiglu_v2_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixK2SwigluV2Config | None = None,
    single_round: bool = False,
    lds_cap_kb: int | None = None,
    seg_parts: int | None = None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of Deliverable 1 (`1 <= M <= 32`) -> `(h_out
    [M, N/2] BF16, tile_peaks)`.
    """
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config if config is not None else pick_strix_k2_swiglu_v2(m, n, k)
    if cfg is None:
        raise ValueError(f"Unsupported Strix K2 SwiGLU v2 shape: M={m}, N={n}, K={k}")
    eff_cap = cfg.lds_cap_kb if lds_cap_kb is None else lds_cap_kb
    sp = _strix_seg_parts(n, m) if seg_parts is None else seg_parts
    half_tiles16 = half_n // 16
    grid_n = (half_tiles16 + cfg.waves_n - 1) // cfg.waves_n
    grid_m = (m + cfg.bm - 1) // cfg.bm

    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    peaks = torch.empty((m, grid_n), dtype=torch.float32, device=qx.device)
    if m == 0:
        return h_out, peaks
    launch, static_lds = _get_strix_k2_swiglu_v2_launcher(
        k,
        cfg.tiles_m,
        cfg.waves_n,
        sp,
        cfg.w_hint,
        bool(single_round),
        _strip_barrier=_strip_barrier,
    )
    extra_smem = _strix_extra_smem(static_lds, eff_cap)
    ckey = (
        "strix_k2_swiglu_v2",
        qx.device,
        k,
        cfg.tiles_m,
        cfg.waves_n,
        sp,
        cfg.w_hint,
        bool(single_round),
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
        (m, n, grid_n, grid_m, extra_smem, _stream(qx)),
    )
    return h_out, peaks


def w4a8_k2_swiglu_v2_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixK2SwigluV2Config | None = None,
    lds_cap_kb: int | None = None,
    seg_parts: int | None = None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Deliverable 1
    (`VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2`, `1 <= M <= 32`).
    """
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    cfg = config if config is not None else pick_strix_k2_swiglu_v2(m, n, k)
    if cfg is None:
        from . import int4_rdna3
        from .fuse_mlp import fused_silu_and_mul_int8_quant

        gate_up = int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)
        return tuple(fused_silu_and_mul_int8_quant(gate_up, "flydsl"))
    h_out, tile_peaks = strix_k2_swiglu_v2_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        config=cfg,
        single_round=single_round,
        lds_cap_kb=lds_cap_kb,
        seg_parts=seg_parts,
        _strip_barrier=_strip_barrier,
    )
    if cfg.two_stage_peak:
        row_peaks = strix_v2_reduce_row_peaks(tile_peaks)
        return strix_v2_peak_act_quant(h_out, row_peaks, large_m=False)
    return strix_v2_peak_act_quant(h_out, tile_peaks, large_m=False)


# ===========================================================================
# Deliverable 2: `VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU` (`M >= 32`)
# ===========================================================================


@dataclass(frozen=True)
class StrixLargeMSwigluConfig:
    """Paired-(gate, up) A/B-swapped `iu4` WMMA schedule for Strix Halo (`M >= 32`)."""

    tiles_m: int  # 2, 3, or 4 (16-row tiles per wave)
    waves_m: int = 1  # waves along M (`BM = 16 * tiles_m * waves_m`)
    waves_n: int = 4  # waves along N_half (`BN_out = 16 * waves_n`)
    lead: int = 1  # software prefetch depth in K32-plane stages (1 or 2)
    w_hint: int = 0  # buffer_load aux hint (0=default, 2=SLC streaming)
    lds_cap_kb: int = 0  # runtime dynamic smem CU residency cap (0/16/32/48/64)
    band_rows: int = 256  # MALL weight-sharing row band width

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn_out(self) -> int:
        return 16 * self.waves_n

    @property
    def waves(self) -> int:
        return self.waves_m * self.waves_n


STRIX_LARGEM_SWIGLU_SWEEP: tuple[tuple[str, StrixLargeMSwigluConfig], ...] = (
    # Mid-M (M=32..128): low-VGPR `12 w/SIMD` tiles (0 unpack VALU, 0 K-barriers)
    ("lm_tm2_w1x4_l1_h0", StrixLargeMSwigluConfig(2, 1, 4, 1, 0, 0, 256)),
    ("lm_tm2_w2x4_l1_h0", StrixLargeMSwigluConfig(2, 2, 4, 1, 0, 0, 256)),
    ("lm_tm2_w2x4_l2_h0", StrixLargeMSwigluConfig(2, 2, 4, 2, 0, 0, 256)),
    ("lm_tm3_w1x4_l1_h0", StrixLargeMSwigluConfig(3, 1, 4, 1, 0, 0, 256)),
    # High-reuse `TILES_M=4` prefill & c32/c64 tiles (matches stx-13 4x4 winner!)
    ("lm_tm4_w1x2_l1_h0", StrixLargeMSwigluConfig(4, 1, 2, 1, 0, 32, 256)),
    ("lm_tm4_w1x4_l1_h0", StrixLargeMSwigluConfig(4, 1, 4, 1, 0, 32, 256)),
    ("lm_tm4_w1x4_l1_h2", StrixLargeMSwigluConfig(4, 1, 4, 1, 2, 32, 256)),
    ("lm_tm4_w1x8_l1_h0", StrixLargeMSwigluConfig(4, 1, 8, 1, 0, 32, 256)),
    ("lm_tm4_w2x4_l1_h0", StrixLargeMSwigluConfig(4, 2, 4, 1, 0, 32, 256)),
)


def pick_strix_largem_swiglu(m: int, n: int, k: int) -> StrixLargeMSwigluConfig | None:
    """Default 40-CU Strix Halo Large-M (`M >= 32`) paired-`iu4` SwiGLU schedule."""
    if m < 32 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if m < 64:
        # M=32..63 (c4/c8): 312 WGs @ M=32 (7.8/CU), <= 128 VGPRs (12 w/SIMD).
        return StrixLargeMSwigluConfig(
            tiles_m=2,
            waves_m=1,
            waves_n=4,
            lead=1,
            w_hint=0,
            lds_cap_kb=_env_lds_cap_kb(0),
            band_rows=256,
        )
    if m < 512:
        # M=64..511 (c8/c16/c32/c64 & 256-row prefill): 4x register weight reuse!
        return StrixLargeMSwigluConfig(
            tiles_m=4,
            waves_m=1,
            waves_n=4,
            lead=1,
            w_hint=0,
            lds_cap_kb=_env_lds_cap_kb(0),
            band_rows=256,
        )
    # M >= 512 (2K..128K prefill): stx-13 measured 32 KiB LDS residency cap!
    return StrixLargeMSwigluConfig(
        tiles_m=4,
        waves_m=1,
        waves_n=4,
        lead=1,
        w_hint=0,
        lds_cap_kb=_env_lds_cap_kb(32),
        band_rows=256,
    )


def _get_strix_largem_planes_launcher(k: int):
    """Lean 0-LDS, 0-barrier nibble-plane splitter for `qx [M, K]` -> `qp`.

    Handles ANY `K % 256 == 0` using 128 threads/WG (1 `GROUP=256` per step,
    coalesced 16-byte `buffer_load_b128` + `buffer_store_b128`). Because our
    A/B-swapped `iu4` kernel reads `sx`/`xs` directly, no `sf` buffer is needed!
    """
    key = ("strix_largem_planes", k)
    if key in _strix_v2_builders:
        return _strix_v2_builders[key]

    groups = k // GROUP
    kname = f"strix_largem_planes_k{k}"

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

    _strix_v2_builders[key] = (_launch, 0)
    return _launch, 0


def strix_largem_planes(qx: torch.Tensor) -> torch.Tensor:
    """Split INT8 `qx [M, K]` into signed-high / unsigned-low UINT4 nibble planes."""
    m, k = qx.shape
    tiles = (m + 15) // 16
    qp = torch.empty((tiles, 16 * k), dtype=torch.int8, device=qx.device)
    if m == 0:
        return qp
    launch, _ = _get_strix_largem_planes_launcher(k)
    ckey = ("strix_largem_planes", qx.device, k)
    _run_compiled(
        ckey,
        launch,
        (qx.reshape(-1).view(torch.int32), qp.view(-1).view(torch.int32)),
        (0, 1),
        (m, tiles, _stream(qx)),
    )
    return qp


def _get_strix_largem_iu4_swiglu_launcher(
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
    """Build A/B-swapped paired `(gate, up)` `iu4` WMMA fused SwiGLU kernel."""
    key = (
        "strix_largem_iu4_swiglu",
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
    if key in _strix_v2_builders:
        return _strix_v2_builders[key]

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

    # Epilogue LDS: stage one 16-row slice per wave for coalesced `buffer_store_b128`
    # (`WAVES * 512` B = 2..4 KiB!) + cross-wave row peak scratch (`waves_m * BM_WAVE *
    # waves_n * 4` B).
    EP_BF16_BYTES = WAVES * 512
    EP_PEAK_BYTES = waves_m * BM_WAVE * waves_n * 4
    EP_LDS_BYTES = EP_BF16_BYTES + EP_PEAK_BYTES

    # For narrow `seg_parts == 4` unit tests, keep `total_g`/`total_u` in LDS
    # union with epilogue so VGPRs stay low and `0` spills even at `TILES_M = 4`!
    # Production `gate_up` (`N=39936`) has `seg_parts == 1` -> `TOTAL_IN_LDS=False`.
    TOTAL_IN_LDS = seg_parts > 1 and tiles_m >= 3
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_BYTES = (WAVES * 2 * CELLS * 32 * 4) if TOTAL_IN_LDS else 0
    LDS_BYTES = max(EP_LDS_BYTES, TOTAL_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    sr_tag = "sr1" if single_round else "sr0"
    kname = (
        f"strix_largem_iu4_swiglu_k{k}_tm{tiles_m}_w{waves_m}x{waves_n}"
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

        row0_wg = blk_m * BM
        row0_wave = row0_wg + wm * BM_WAVE
        row_tile_0 = blk_m * (waves_m * tiles_m) + wm * tiles_m

        raw_out_tile16 = blk_n * waves_n + wn
        tile_ok = raw_out_tile16 < half_tiles16
        out_tile16 = _min(raw_out_tile16, half_tiles16 - 1)
        gate_strip32 = out_tile16 >> 1
        sub16 = out_tile16 & 1
        up_strip32 = gate_strip32 + half_strips32

        # Wave-uniform SGPR base offsets + ONE shared VGPR `voff16 = sub * 16`!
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
            off_g = _uniform_i32(f_dw_g + g_dw)
            off_u = _uniform_i32(f_dw_u + g_dw)
            return (
                _sload8(ws_ptr, off_g),
                _sload8(of_ptr, off_g),
                _sload8(ws_ptr, off_u),
                _sload8(of_ptr, off_u),
            )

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

        # Prologue: prefetch first `lead` K32-plane stages.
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

            # Issue FlyDSL 0.5.5 `<= 4`-dword scalar factor loads at top of group
            # (SMEM, independent of VMEM, hidden behind all 16 stages!).
            wsg_cur, ofg_cur, wsu_cur, ofu_cur = fetch_f(g_u)

            acc_g = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            acc_u = [_zeros_v8_i32() for _ in fx.range_constexpr(tiles_m)]
            sx_cur = None

            for stage in fx.range_constexpr(STAGES):
                if fx.const_expr(stage == BLOCKS):
                    # High plane finished: scale by 16 and bias by 1.5*2^23 so low
                    # plane accumulates straight into exact IEEE-754 FP32 bits!
                    for r in fx.range_constexpr(tiles_m):
                        acc_g[r] = _map8_i32(
                            acc_g[r], lambda v: (v << 4) + fx.Uint32(_MAGIC_BITS)
                        )
                        acc_u[r] = _map8_i32(
                            acc_u[r], lambda v: (v << 4) + fx.Uint32(_MAGIC_BITS)
                        )

                # Issue `sx(g)` BEFORE `fetch_stage(ahead)` at stage 14 so `sx`
                # drains ahead of the next 2 stages (`vmcnt >= 2*N_VECS`, 0 vmcnt(0)!).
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

            # Group dequantization (exact bitcast - _MAGIC, 0 v_cvt_f32_i32 on dots!).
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
                                            lds_ptr,
                                            tot_lds_base + (CELLS + cell) * 128,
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

        # Epilogue: reload LDS totals if `TOTAL_IN_LDS`, then slice-by-slice
        # exact BF16 SwiGLU + coalesced `buffer_store_b128` + cross-wave peak reduce!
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

        # `ep_bf16_lds`: [waves_m][16 rows][waves_n * 16 cols] BF16 -> contiguous
        # across `waves_n` so all waves in a row-group write full cache lines!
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

        # Wave `wn == 0` of each `wm` reduces row peaks across `waves_n` and stores
        # `peaks[row, blk_n]` (`ep_peak_lds` already synced by the last
        # `_lds_barrier()`!).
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
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qp, xs, sx, qw, ws, off, h_out, peaks, m, n, bands, grid_m, grid_n
        ).launch(
            grid=(grid_m * grid_n, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _strix_v2_builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


def strix_largem_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixLargeMSwigluConfig | None = None,
    single_round: bool = False,
    lds_cap_kb: int | None = None,
    band_rows: int | None = None,
    seg_parts: int | None = None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1 of Deliverable 2 (`M >= 32`) -> `(h_out [M, N/2] BF16, tile_peaks)`."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config if config is not None else pick_strix_largem_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(f"Unsupported Strix Large-M SwiGLU shape: M={m}, N={n}, K={k}")
    eff_cap = cfg.lds_cap_kb if lds_cap_kb is None else lds_cap_kb
    eff_band_rows = cfg.band_rows if band_rows is None else band_rows
    sp = _strix_seg_parts(n, m) if seg_parts is None else seg_parts
    grid_m = (m + cfg.bm - 1) // cfg.bm
    grid_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    bands = max(1, eff_band_rows // cfg.bm)

    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    peaks = torch.empty((m, grid_n), dtype=torch.float32, device=qx.device)
    if m == 0:
        return h_out, peaks

    qp = strix_largem_planes(qx)
    launch, static_lds = _get_strix_largem_iu4_swiglu_launcher(
        k,
        cfg.tiles_m,
        cfg.waves_m,
        cfg.waves_n,
        cfg.lead,
        sp,
        cfg.w_hint,
        bool(single_round),
        _strip_barrier=_strip_barrier,
    )
    extra_smem = _strix_extra_smem(static_lds, eff_cap)
    ckey = (
        "strix_largem_iu4_swiglu",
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
        (m, n, bands, grid_m, grid_n, extra_smem, _stream(qx)),
    )
    return h_out, peaks


def w4a8_largem_fused_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixLargeMSwigluConfig | None = None,
    lds_cap_kb: int | None = None,
    band_rows: int | None = None,
    seg_parts: int | None = None,
    _strip_barrier: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute Deliverable 2
    (`VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU`, `M >= 32`).
    """
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    cfg = config if config is not None else pick_strix_largem_swiglu(m, n, k)
    if cfg is None:
        from . import int4_rdna3
        from .fuse_mlp import fused_silu_and_mul_int8_quant

        gate_up = int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)
        return tuple(fused_silu_and_mul_int8_quant(gate_up, "flydsl"))
    h_out, tile_peaks = strix_largem_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        config=cfg,
        single_round=single_round,
        lds_cap_kb=lds_cap_kb,
        band_rows=band_rows,
        seg_parts=seg_parts,
        _strip_barrier=_strip_barrier,
    )
    if tile_peaks.shape[1] > 1:
        row_peaks = strix_v2_reduce_row_peaks(tile_peaks)
        return strix_v2_peak_act_quant(h_out, row_peaks, large_m=True)
    return strix_v2_peak_act_quant(h_out, tile_peaks, large_m=True)


# ===========================================================================
# Unified Dispatcher & Zero-Late-JIT Warmup
# ===========================================================================


def w4a8_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified Strix Halo (`gfx1151`) fused SwiGLU v2 entry point (D1 & D2)."""
    from vllm import envs

    m = qx.shape[0]
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    if n % (2 * GROUP) == 0:
        if 1 <= m <= 32 and envs.VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2:
            return w4a8_k2_swiglu_v2_quant(
                qx, xs, sx, qw, ws, off, single_round=single_round
            )
        if m >= 32 and envs.VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU:
            return w4a8_largem_fused_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=single_round
            )
    from . import int4_rdna3
    from .fuse_mlp import fused_silu_and_mul_int8_quant

    gate_up = int4_rdna3.w4a8(qx, xs, sx, qw, ws, off)
    return tuple(fused_silu_and_mul_int8_quant(gate_up, "flydsl"))


def warm_up_swiglu_v2(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    k2_v2: bool | None = None,
    largem: bool | None = None,
    warm_single_round: bool = True,
) -> None:
    """Precompile EVERY reachable D1/D2 Strix SwiGLU v2 kernel for 0 late JIT."""
    from vllm import envs

    from . import int4_rdna3

    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    use_d1 = envs.VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2 if k2_v2 is None else k2_v2
    use_d2 = (
        envs.VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU if largem is None else largem
    )
    if not (use_d1 or use_d2):
        return

    sr_modes = (False, True) if warm_single_round else (False,)
    dev = qw.device

    if use_d1:
        seen_d1: set[tuple] = set()
        for m_probe in (1, 16, 32):
            cfg = pick_strix_k2_swiglu_v2(m_probe, n, k)
            if cfg is None:
                continue
            sp = _strix_seg_parts(n, m_probe)
            sig = (cfg.tiles_m, cfg.waves_n, cfg.w_hint, cfg.two_stage_peak, sp)
            if sig in seen_d1:
                continue
            seen_d1.add(sig)
            x = torch.zeros((m_probe, k), dtype=torch.bfloat16, device=dev)
            qx, xs, sx = int4_rdna3.act_quant(x)
            for sr in sr_modes:
                w4a8_k2_swiglu_v2_quant(
                    qx, xs, sx, qw, ws, off, single_round=sr, config=cfg, seg_parts=sp
                )

    if use_d2:
        seen_d2: set[tuple] = set()
        for m_probe in (32, 64, 512):
            cfg = pick_strix_largem_swiglu(m_probe, n, k)
            if cfg is None:
                continue
            sp = _strix_seg_parts(n, m_probe)
            sig = (cfg.tiles_m, cfg.waves_m, cfg.waves_n, cfg.lead, cfg.w_hint, sp)
            if sig in seen_d2:
                continue
            seen_d2.add(sig)
            # Only compile with a compact row count (`<= 64`) since M is dynamic!
            m_run = min(m_probe, 64)
            x = torch.zeros((m_run, k), dtype=torch.bfloat16, device=dev)
            qx, xs, sx = int4_rdna3.act_quant(x)
            for sr in sr_modes:
                w4a8_largem_fused_swiglu_quant(
                    qx, xs, sx, qw, ws, off, single_round=sr, config=cfg, seg_parts=sp
                )


# Only cold-ring winners with exact output and 20 HIP graph replays.
_STRIX_V2_PINNED = {
    1: (
        "D1",
        StrixK2SwigluV2Config(
            tiles_m=1, waves_n=4, w_hint=2, lds_cap_kb=0, two_stage_peak=False
        ),
        48,
    ),
    16: (
        "D1",
        StrixK2SwigluV2Config(
            tiles_m=1, waves_n=4, w_hint=2, lds_cap_kb=0, two_stage_peak=False
        ),
        48,
    ),
    32: (
        "D1",
        StrixK2SwigluV2Config(
            tiles_m=2, waves_n=8, w_hint=0, lds_cap_kb=0, two_stage_peak=False
        ),
        48,
    ),
    64: (
        "D2",
        StrixLargeMSwigluConfig(
            tiles_m=2,
            waves_m=2,
            waves_n=4,
            lead=2,
            w_hint=0,
            lds_cap_kb=0,
            band_rows=256,
        ),
        48,
    ),
    128: (
        "D2",
        StrixLargeMSwigluConfig(
            tiles_m=4,
            waves_m=1,
            waves_n=4,
            lead=1,
            w_hint=0,
            lds_cap_kb=32,
            band_rows=256,
        ),
        32,
    ),
    256: (
        "D2",
        StrixLargeMSwigluConfig(
            tiles_m=4,
            waves_m=1,
            waves_n=4,
            lead=1,
            w_hint=0,
            lds_cap_kb=32,
            band_rows=256,
        ),
        16,
    ),
    512: (
        "D2",
        StrixLargeMSwigluConfig(
            tiles_m=4,
            waves_m=1,
            waves_n=4,
            lead=1,
            w_hint=0,
            lds_cap_kb=32,
            band_rows=256,
        ),
        32,
    ),
}


def pinned_swiglu_enabled(rows: int) -> bool:
    from vllm import envs

    if envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1 and rows >= 512:
        from . import int4_strix_prefill_w4a8_v1_flydsl as strix_pf

        if strix_pf.pick_strix_prefill_swiglu(rows, 39936, 6656) is not None:
            return True
    if 32 <= rows < 512 and (
        envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
        or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
    ):
        from . import int4_strix_midm_iu8_v2_flydsl as strix_midm_v2

        if strix_midm_v2.pick_midm_config(rows, 39936, 6656, swiglu=True) is not None:
            return True
    if envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1 and 32 <= rows <= 256:
        from . import int4_strix_midm_flydsl as strix_midm

        if strix_midm.pick_strix_midm_swiglu(rows, 39936, 6656) is not None:
            return True
    if envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD and rows >= 32:
        from . import int4_strix_m64_single_load_flydsl as strix_sl

        if strix_sl.pick_strix_m64_swiglu(rows, 39936, 6656) is not None:
            return True
    entry = _STRIX_V2_PINNED.get(rows)
    if entry is None:
        return False
    return (
        envs.VLLM_ROCM_GLIMMER_STRIX_K2_SWIGLU_V2
        if entry[0] == "D1"
        else envs.VLLM_ROCM_GLIMMER_STRIX_LARGEM_FUSED_SWIGLU
    )


def pinned_swiglu_quant(qx, xs, sx, qw, ws, off):
    from vllm import envs

    if envs.VLLM_ROCM_GLIMMER_STRIX_PREFILL_W4A8_V1 and qx.shape[0] >= 512:
        from . import int4_strix_prefill_w4a8_v1_flydsl as strix_pf

        cfg = strix_pf.pick_strix_prefill_swiglu(qx.shape[0], ws.shape[0], qx.shape[1])
        if cfg is not None:
            return strix_pf.strix_prefill_swiglu_quant(
                qx, xs, sx, qw, ws, off, config=cfg
            )
    if 32 <= qx.shape[0] < 512 and (
        envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1
        or envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2
    ):
        from . import int4_strix_midm_iu8_v2_flydsl as strix_midm_v2

        midm_v2_cfg = strix_midm_v2.pick_midm_config(
            qx.shape[0], ws.shape[0], qx.shape[1], swiglu=True
        )
        if midm_v2_cfg is not None:
            return strix_midm_v2.strix_midm_iu8_v2_swiglu_quant(
                qx, xs, sx, qw, ws, off, config=midm_v2_cfg
            )
    if envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1 and 32 <= qx.shape[0] <= 256:
        from . import int4_strix_midm_flydsl as strix_midm

        midm_cfg = strix_midm.pick_strix_midm_swiglu(
            qx.shape[0], ws.shape[0], qx.shape[1]
        )
        if midm_cfg is not None:
            return strix_midm.strix_midm_swiglu_quant(
                qx, xs, sx, qw, ws, off, config=midm_cfg
            )
    if envs.VLLM_ROCM_GLIMMER_STRIX_M64_SINGLE_LOAD and qx.shape[0] >= 32:
        from . import int4_strix_m64_single_load_flydsl as strix_sl

        cfg = strix_sl.pick_strix_m64_swiglu(qx.shape[0], ws.shape[0], qx.shape[1])
        if cfg is not None:
            return strix_sl.strix_m64_swiglu_quant(qx, xs, sx, qw, ws, off, config=cfg)
    if envs.VLLM_ROCM_GLIMMER_GFX11_MLP_V4:
        from . import int4_gfx11_mlp_v4_flydsl as mlp_v4

        m, k = qx.shape
        if mlp_v4.should_dispatch_v4_swiglu(m, ws.shape[0], k):
            return mlp_v4.gfx11_mlp_v4_swiglu_quant(qx, xs, sx, qw, ws, off)
    if envs.VLLM_ROCM_GLIMMER_GFX11_SWIGLU_V3:
        from . import int4_gfx11_v3_flydsl as gfx11_v3

        (m, k), n = qx.shape, ws.shape[0]
        winner = gfx11_v3._GFX1151_SWIGLU_WINNERS.get((m, n, k))
        if winner is not None:
            return gfx11_v3.gfx11_v3_w4a8_swiglu_quant(
                qx,
                xs,
                sx,
                qw,
                ws,
                off,
                config=gfx11_v3.gfx1151_winner_config(winner, m, swiglu=True),
            )
    family, config, cap = _STRIX_V2_PINNED[qx.shape[0]]
    kernel = (
        w4a8_k2_swiglu_v2_quant if family == "D1" else w4a8_largem_fused_swiglu_quant
    )
    return kernel(qx, xs, sx, qw, ws, off, config=config, lds_cap_kb=cap)
