# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-Load Paired-Plane Target W4A8 & Paired-Wave SwiGLU FlyDSL Kernels for
Strix Halo (`gfx1151`, 40 CUs / 20 WGPs, LPDDR5X, `M = 32..256`).

Targets ALL 5 Strix Halo target W4A8 projections (`gate+up`, `down`, `qkv`,
`o`, `lm_head`) across `M in {32, 48, 64, 96, 128, 160, 192, 256}` (`4u`, `8u`,
`16u`, `32u`, `64u`, and mid-M prompt/tail chunks), closing four measured gaps
in the shipped `rc1-train7` `strix` preset:

1. **Zero-Waste `BM=48` (`3x2`/`3x4` `tm=1` & `1x2`/`1x4` `tm=3`) & `BM=96`:**
   Eliminates the 25% wasted padding rows at `M=48` (`90.16 ms/52L`, only
   23.6-28.1 TOPS!) and the 3x DRAM weight reloads (`BM=32`) + `_w4_wmma`
   fallback at `M=96`, plus the unfused `_w4_wmma` cliff at `M=160` & `M=192`!
2. **Paired-Wave Single-Load Fused `gate+up + SwiGLU` (`reg_sw_p` & `alds_sw_p`):**
   Every wave computes BOTH Gate AND Up in registers from ONE single-load
   weight pass (`b32 in 0..7`: 2x fewer weight VMEM loads than `strix_largem`),
   reusing EVERY activation tile across both Gate and Up (2x fewer activation
   loads than split-wave) with ZERO `U`-LDS epilogue exchange, `V <= 96..126`
   (`12-16 w/SIMD`), and `<= 12 KiB` union LDS!
3. **Zero-`planes` Cooperative A-LDS (`alds_paired` & `alds_sw_p`):**
   Reads raw INT8 `qx [M, K]` directly and splits `(hi_s4, lo_u4)` on the fly
   into `4-12 KiB` double-buffered A-LDS (`1` coalesced `b128` load/thread with
   zero predication for `3x2 BM=48`, `4x2/2x4 BM=64`, `3x4 BM=96`!), eliminating
   all `planes` launches (`-1.09 ms/round` at `M=64` alone!).
4. **40-CU Tail-Matched `BN=32/64` & `BM=64` Single-Load GEMMs (`down`, `qkv`,
   `o`, `lm_head`):** Fixes `down M=64`'s `BM=32` 2x weight reload, `qkv M=128`'s
   `BM=32` 4x weight reload, and `lm_head` (`202048x6656`) 2x plane reloads!

100% pure native FlyDSL: pointer-only ABI (ZERO `mark_shape_dynamic`), ZERO
Triton, ZERO HIP C++, ZERO inline asm, ZERO `s_buffer_load_b256`, ZERO
`permlanex16`, ZERO register spills, `<= 48 KiB` LDS, literal `diff_bytes == 0`
against the shipped `rc1-train7` `strix` preset.

Default-OFF switch: `VLLM_ROCM_GLIMMER_STRIX_MIDM_V1=0` with per-op / per-M
override `VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC="auto"`.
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
from vllm.logger import init_logger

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

logger = init_logger(__name__)

_MAGIC = 12582912.0
_MAGIC_BITS = 0x4B400000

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
# Pure Native FlyDSL Primitives (0 asm, 0 b256, 0 permlanex16, pointer-only)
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
    """Load 16 FP16 `ws` + 16 FP16 `off` via 4x `s_buffer_load_b128` (0 b256)."""
    off0 = _uniform_i32(dw_off)
    off4 = _uniform_i32(off0 + fx.Int32(4))
    w_lo = fx.rocdl.s_buffer_load(ws_ptr, off0, count=4)
    o_lo = fx.rocdl.s_buffer_load(of_ptr, off0, count=4)
    fx.rocdl.sched_barrier(0)
    w_hi = fx.rocdl.s_buffer_load(ws_ptr, off4, count=4)
    o_hi = fx.rocdl.s_buffer_load(of_ptr, off4, count=4)
    ws_v = tuple(fx.Int32(w_lo[i]) for i in range(4)) + tuple(
        fx.Int32(w_hi[i]) for i in range(4)
    )
    of_v = tuple(fx.Int32(o_lo[i]) for i in range(4)) + tuple(
        fx.Int32(o_hi[i]) for i in range(4)
    )
    return ws_v, of_v


def _wmma_iu4_wx(w_a, x_b, acc, signed_x: bool):
    """A/B-swapped GFX11.5 `iu4` WMMA (16x16x16): unsigned A=W u4, B=X nibble."""
    return fx.rocdl.wmma_i32_16x16x16_iu4_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=signed_x, clamp=False
    )


def _pair_v2(v4_i32, index: int):
    return llvm.shufflevector(
        _vec(2, "i32"), v4_i32, v4_i32, [2 * index, 2 * index + 1]
    )


def _zeros_v8_i32():
    """Runtime-opaque zero `<8 x i32>` preventing LLVM `V_WMMA_twoaddr` miscompile."""
    z = _uniform_i32(fx.Int32(_raw(fx.Uint32(fx.block_idx.x) >> fx.Uint32(30))))
    vec = llvm.mlir_undef(_vec(8, "i32"))
    for i in range_constexpr(8):
        vec = llvm.insertelement(vec, _raw(z), _raw(fx.Int32(i)))
    return vec


def _split_qx_v4_to_nibble_v2(qx_v4):
    """Split 16 contiguous INT8 bytes (`v4i32`) into `(hi_s4, lo_u4)` `v2i32`."""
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
    cap_bytes = min(int(lds_cap_kb), 48) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _strix_seg_parts(n: int) -> int:
    """Exact `rc1-train7` Strix Halo mid-M (`M <= 256`) FP32 segment count."""
    return 1 if n > 16384 else 4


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
    key,
    launch,
    tensors,
    runtime_args,
    *,
    waves_per_eu: int | None = None,
) -> None:
    """Pointer-only FlyDSL compile/launch (`0` `mark_shape_dynamic`)."""
    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    if waves_per_eu is not None:
        with CompilationContext.compile_hints({"waves_per_eu": waves_per_eu}):
            compiled = flyc.compile(launch, *wrapped, *runtime_args)
    else:
        compiled = flyc.compile(launch, *wrapped, *runtime_args)
    _compile_counter[0] += 1
    if compiled is not None:
        _compiled[key] = compiled
        compiled(*tensors, *runtime_args)


# ---------------------------------------------------------------------------
# Pointer-Only Helper Kernels: `planes`, `reduce_row_peaks`, `peak_act_quant`
# ---------------------------------------------------------------------------


def _get_planes_launcher(k: int) -> Callable:
    """Lean 0-LDS, 0-barrier pointer-only nibble-plane splitter (`qx -> qp`)."""
    key = ("strix_midm_planes", k)
    if key in _builders:
        return _builders[key][0]

    assert k % GROUP == 0 and k >= GROUP
    groups = k // GROUP
    kname = f"strix_midm_planes_k{k}"

    @flyc.kernel(name=kname, known_block_size=[128, 1, 1])
    def _kernel(qx: fx.Tensor, qp: fx.Tensor, m: fx.Int32):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        qp_rsrc = _buf_rsrc(qp)

        band = u32(fx.block_idx.x)
        tid = u32(fx.thread_idx.x)
        line = tid & u32(15)
        k32 = tid >> u32(4)  # 0..7
        row = _min_u32(band * u32(16) + line, u32(_raw(m)) - u32(1))

        row_off = row * u32(k)
        out_band_off = band * u32(16 * k)
        v_in_k32 = k32 * u32(32)
        v_out_base = k32 * u32(512) + line * u32(16)

        for step in range(groups):
            g_u = u32(_raw(step))
            g_in = _uniform_u32(g_u * u32(GROUP))
            g_out = _uniform_u32(out_band_off + g_u * u32(4096))
            q0 = _buf_load_v4(qx_rsrc, row_off + v_in_k32, g_in, 0)
            q1 = _buf_load_v4(qx_rsrc, row_off + v_in_k32 + u32(16), g_in, 0)
            h0, l0 = _split_qx_v4_to_nibble_v2(q0)
            h1, l1 = _split_qx_v4_to_nibble_v2(q1)
            v_hi = llvm.shufflevector(_vec(4, "i32"), h0, h1, [0, 1, 2, 3])
            v_lo = llvm.shufflevector(_vec(4, "i32"), l0, l1, [0, 1, 2, 3])
            _buf_store_v4(v_hi, qp_rsrc, v_out_base, g_out)
            _buf_store_v4(v_lo, qp_rsrc, v_out_base + u32(256), g_out)

    @flyc.jit
    def _launch(
        qx: fx.Tensor,
        qp: fx.Tensor,
        m: fx.Int32,
        bands: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, qp, m).launch(grid=(bands, 1, 1), block=(128, 1, 1), stream=stream)

    _builders[key] = (_launch, 0)
    return _launch


def _make_qp(qx: torch.Tensor) -> torch.Tensor:
    m, k = qx.shape
    bands = (m + 15) // 16
    qp = qx.new_empty((bands, 16 * k), dtype=torch.uint8)
    launch = _get_planes_launcher(k)
    _run_compiled(
        ("strix_midm_planes", qx.device, k),
        launch,
        (qx, qp),
        (int(m), int(bands), _stream(qx)),
    )
    return qp


def _get_reduce_peaks_launcher() -> Callable:
    """Pointer-only 2-wave row-max reducer (`tile_peaks [M, T] -> [M, 1]`)."""
    key = ("strix_midm_reduce_row_peaks",)
    if key in _builders:
        return _builders[key][0]

    @flyc.kernel(name="strix_midm_reduce_row_peaks", known_block_size=[64, 1, 1])
    def _kernel(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        num_tiles: fx.Int32,
    ):
        u32 = fx.Uint32
        tp_base = _base(tile_peaks)
        rp_base = _base(row_peaks)
        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Float32, 64, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        row = u32(fx.block_idx.x)
        tid = u32(fx.thread_idx.x)
        nt = u32(_raw(num_tiles))
        row_off = row * nt

        best = fx.Float32(0.0)
        idx = tid
        while idx < nt:
            v = fx.Float32(_load(_gep(tp_base, (row_off + idx) * u32(4)), _ty("f32"), 4))
            best = fx.Float32(llvm.intr_maxnum(_raw(best), _raw(v)))
            idx = idx + u32(64)

        llvm.store(_raw(best), _gep(lds_ptr, tid * u32(4)), alignment=4)
        _lds_barrier()
        if tid < u32(32):
            v2 = fx.Float32(_load(_gep(lds_ptr, (tid + u32(32)) * u32(4)), _ty("f32"), 4))
            best = fx.Float32(llvm.intr_maxnum(_raw(best), _raw(v2)))
            llvm.store(_raw(best), _gep(lds_ptr, tid * u32(4)), alignment=4)
        _lds_barrier()
        if tid == u32(0):
            acc = fx.Float32(0.0)
            for i in range_constexpr(32):
                vi = fx.Float32(_load(_gep(lds_ptr, u32(i * 4)), _ty("f32"), 4))
                acc = fx.Float32(llvm.intr_maxnum(_raw(acc), _raw(vi)))
            llvm.store(_raw(acc), _gep(rp_base, row * u32(4)), alignment=4)

    @flyc.jit
    def _launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        num_tiles: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(tile_peaks, row_peaks, num_tiles).launch(
            grid=(m, 1, 1), block=(64, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 256)
    return _launch


def strix_midm_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, t = tile_peaks.shape
    out = tile_peaks.new_empty((m, 1), dtype=torch.float32)
    if m == 0:
        return out
    launch = _get_reduce_peaks_launcher()
    _run_compiled(
        ("strix_midm_reduce_row_peaks", tile_peaks.device),
        launch,
        (tile_peaks, out),
        (int(t), int(m), _stream(tile_peaks)),
    )
    return out


def _get_peak_act_quant_launcher(half_n: int, groups_per_wg: int = 3) -> Callable:
    """Pointer-only multi-WG exact INT8 quantizer (`diff_bytes == 0` vs `int4_rdna3`)."""
    key = ("strix_midm_peak_act_quant", half_n, groups_per_wg)
    if key in _builders:
        return _builders[key][0]

    assert half_n % GROUP == 0
    groups = half_n // GROUP
    kname = f"strix_midm_peak_act_quant_k{half_n}_g{groups_per_wg}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        h_out: fx.Tensor,
        row_peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
    ):
        u32 = fx.Uint32
        h_rsrc = _buf_rsrc(h_out)
        rp_base = _base(row_peaks)
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_base = _base(sx)

        g_blk = u32(fx.block_idx.x)
        row = u32(fx.block_idx.y)
        lane = u32(fx.thread_idx.x)

        peak = fx.Float32(_load(_gep(rp_base, row * u32(4)), _ty("f32"), 4))
        scale = fx.Float32(
            llvm.intr_maxnum(_raw(peak / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24)))
        )
        scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
        if (g_blk == u32(0)) & (lane == u32(0)):
            llvm.store(_raw(scale), _gep(xs_base, row * u32(4)), alignment=4)

        g_start = g_blk * u32(groups_per_wg)
        row_h_b = row * u32(half_n * 2)
        row_q_b = row * u32(half_n)
        row_sx_b = row * u32(groups * 4)

        for gi in range_constexpr(groups_per_wg):
            g = g_start + u32(gi)
            if g < u32(groups):
                # Each of 32 lanes processes 8 contiguous BF16 values (= 16 bytes -> 8 INT8)
                h_v4 = _buf_load_v4(
                    h_rsrc, row_h_b + g * u32(512) + lane * u32(16), fx.Int32(0), 0
                )
                bf8 = llvm.bitcast(_vec(8, "bf16"), h_v4)
                lane_sum = fx.Int32(0)
                q_words = [fx.Uint32(0), fx.Uint32(0)]
                for w_i in range_constexpr(2):
                    word = u32(0)
                    for b_i in range_constexpr(4):
                        idx = w_i * 4 + b_i
                        val = _f32(_at(bf8, idx))
                        qf = fx.Float32(llvm.intr_rint(_raw(val / scale)))
                        qf = fx.Float32(llvm.intr_maxnum(_raw(qf), _raw(fx.Float32(-127.0))))
                        qf = fx.Float32(llvm.intr_minnum(_raw(qf), _raw(fx.Float32(127.0))))
                        qi = fx.Int32(llvm.fptosi(_ty("i32"), _raw(qf)))
                        lane_sum = lane_sum + qi
                        qb = u32(_raw(qi)) & u32(0xFF)
                        word = word | (qb << u32(b_i * 8))
                    q_words[w_i] = word

                # Store 8 INT8 bytes (`v2i32` buffer store -> 32 lanes = 256 bytes coalesced!)
                v2q = llvm.mlir_undef(_vec(2, "i32"))
                v2q = llvm.insertelement(v2q, _raw(q_words[0]), _raw(fx.Int32(0)))
                v2q = llvm.insertelement(v2q, _raw(q_words[1]), _raw(fx.Int32(1)))
                llvm.call_intrinsic(
                    None,
                    "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
                    [
                        v2q,
                        qx_rsrc,
                        _raw(row_q_b + g * u32(256) + lane * u32(8)),
                        _raw(fx.Int32(0)),
                        _raw(fx.Int32(0)),
                    ],
                    [],
                    [],
                )

                # Wave32 butterfly sum via `ds_bpermute` (0 permlanex16!)
                s = lane_sum
                for d in range_constexpr(5):
                    partner = (lane ^ u32(1 << d)) * u32(4)
                    other = fx.Int32(
                        llvm.call_intrinsic(
                            _ty("i32"),
                            "llvm.amdgcn.ds.bpermute",
                            [_raw(partner), _raw(s)],
                            [],
                            [],
                        )
                    )
                    s = s + other
                if lane == u32(0):
                    llvm.store(
                        _raw(s), _gep(sx_base, row_sx_b + g * u32(4)), alignment=4
                    )

    @flyc.jit
    def _launch(
        h_out: fx.Tensor,
        row_peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        grid_x: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(h_out, row_peaks, qx, xs, sx).launch(
            grid=(grid_x, m, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def strix_midm_peak_act_quant(
    h_out: torch.Tensor, row_peaks: torch.Tensor, groups_per_wg: int = 3
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, half_n = h_out.shape
    groups = half_n // GROUP
    qx = h_out.new_empty((m, half_n), dtype=torch.int8)
    xs = h_out.new_empty((m,), dtype=torch.float32)
    sx = h_out.new_empty((m, groups), dtype=torch.int32)
    if m == 0:
        return qx, xs, sx
    grid_x = (groups + groups_per_wg - 1) // groups_per_wg
    launch = _get_peak_act_quant_launcher(half_n, groups_per_wg)
    _run_compiled(
        ("strix_midm_peak_act_quant", h_out.device, half_n, groups_per_wg),
        launch,
        (h_out, row_peaks, qx, xs, sx),
        (int(grid_x), int(m), _stream(h_out)),
    )
    return qx, xs, sx


# ---------------------------------------------------------------------------
# Configuration Registry (40-CU gfx1151, BM in {32, 48, 64, 96})
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrixMidmGemmConfig:
    """Schedule for Strix Halo (`gfx1151`) mid-M single-load W4A8 GEMM."""

    family: str  # "reg_paired" | "alds_paired"
    tiles_m: int  # 1, 2, 3, or 4
    tiles_n: int  # 1 or 2
    waves_m: int  # 1, 2, 3, or 4
    waves_n: int  # 2 or 4
    group_n: int = 4
    w_hint: int = 0
    lds_cap_kb: int = 0
    waves_per_eu: int = 0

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
class StrixMidmSwiGluConfig:
    """Schedule for Strix Halo (`gfx1151`) mid-M PAIRED-WAVE Fused SwiGLU."""

    family: str  # "reg_sw_p" | "alds_sw_p"
    tiles_m: int  # 1, 2, or 3
    waves_m: int  # 1, 2, 3, or 4
    waves_n: int  # 2 or 4 (each wave computes BOTH 16 Gate + 16 Up!)
    group_n: int = 4
    w_hint: int = 0
    lds_cap_kb: int = 0
    waves_per_eu: int = 0

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn_out(self) -> int:
        return 16 * self.waves_n

    @property
    def waves(self) -> int:
        return self.waves_m * self.waves_n


GEMM_CONFIGS: dict[str, StrixMidmGemmConfig] = {
    # --- Design 1B: `reg_paired` (0 inner barriers, 0 inner LDS, 1x W loads) ---
    # BM=32 (M=32, 96, 160)
    "reg_32x32_1x2_tm2_tn1": StrixMidmGemmConfig("reg_paired", 2, 1, 1, 2, 4, 0, 0, 0),
    "reg_32x64_1x4_tm2_tn1": StrixMidmGemmConfig("reg_paired", 2, 1, 1, 4, 4, 0, 0, 0),
    "reg_32x64_2x4_tm1_tn1": StrixMidmGemmConfig("reg_paired", 1, 1, 2, 4, 4, 0, 0, 0),
    "reg_32x128_1x4_tm2_tn2": StrixMidmGemmConfig("reg_paired", 2, 2, 1, 4, 4, 0, 0, 0),
    # BM=48 (0 wasted rows at M=48, 96, 192!)
    "reg_48x32_1x2_tm3_tn1": StrixMidmGemmConfig("reg_paired", 3, 1, 1, 2, 4, 0, 0, 0),
    "reg_48x64_1x4_tm3_tn1": StrixMidmGemmConfig("reg_paired", 3, 1, 1, 4, 4, 0, 0, 0),
    "reg_48x32_3x2_tm1_tn1": StrixMidmGemmConfig("reg_paired", 1, 1, 3, 2, 4, 0, 0, 0),
    "reg_48x64_3x2_tm1_tn2": StrixMidmGemmConfig("reg_paired", 1, 2, 3, 2, 4, 0, 0, 0),
    "reg_48x64_3x4_tm1_tn1": StrixMidmGemmConfig("reg_paired", 1, 1, 3, 4, 4, 0, 0, 0),
    "reg_48x128_3x4_tm1_tn2": StrixMidmGemmConfig("reg_paired", 1, 2, 3, 4, 4, 0, 0, 0),
    # BM=64 (1x DRAM weight reads at M=64, 128, 256!)
    "reg_64x32_2x2_tm2_tn1": StrixMidmGemmConfig("reg_paired", 2, 1, 2, 2, 4, 0, 0, 0),
    "reg_64x32_2x2_tm2_tn1_h2": StrixMidmGemmConfig("reg_paired", 2, 1, 2, 2, 4, 2, 0, 0),
    "reg_64x32_1x2_tm4_tn1": StrixMidmGemmConfig("reg_paired", 4, 1, 1, 2, 4, 0, 0, 0),
    "reg_64x64_2x4_tm2_tn1": StrixMidmGemmConfig("reg_paired", 2, 1, 2, 4, 4, 0, 0, 0),
    "reg_64x64_2x2_tm2_tn2": StrixMidmGemmConfig("reg_paired", 2, 2, 2, 2, 4, 0, 0, 0),
    "reg_64x64_4x2_tm1_tn2": StrixMidmGemmConfig("reg_paired", 1, 2, 4, 2, 4, 0, 0, 0),
    "reg_64x128_2x4_tm2_tn2": StrixMidmGemmConfig("reg_paired", 2, 2, 2, 4, 4, 0, 0, 0),
    "reg_64x128_4x4_tm1_tn2": StrixMidmGemmConfig("reg_paired", 1, 2, 4, 4, 4, 0, 0, 0),
    # BM=96 (1x DRAM at M=96 & M=192!)
    "reg_96x64_2x4_tm3_tn1": StrixMidmGemmConfig("reg_paired", 3, 1, 2, 4, 4, 0, 0, 0),
    "reg_96x64_3x4_tm2_tn1": StrixMidmGemmConfig("reg_paired", 2, 1, 3, 4, 4, 0, 0, 0),
    # --- Design 2B: `alds_paired` (0 planes launch, cooperative A-LDS + 1x reg W) ---
    # BM=32
    "alds_32x32_2x2_tm1_tn1": StrixMidmGemmConfig("alds_paired", 1, 1, 2, 2, 4, 0, 0, 0),
    "alds_32x64_1x4_tm2_tn1": StrixMidmGemmConfig("alds_paired", 2, 1, 1, 4, 4, 0, 0, 0),
    "alds_32x64_2x4_tm1_tn1": StrixMidmGemmConfig("alds_paired", 1, 1, 2, 4, 4, 0, 0, 0),
    "alds_32x128_2x4_tm1_tn2": StrixMidmGemmConfig("alds_paired", 1, 2, 2, 4, 4, 0, 0, 0),
    # BM=48 (EXACT 1 load/thread at 3x2=192 threads, 6 KiB A-LDS, 0 wasted rows!)
    "alds_48x32_3x2_tm1_tn1": StrixMidmGemmConfig("alds_paired", 1, 1, 3, 2, 4, 0, 0, 0),
    "alds_48x64_3x2_tm1_tn2": StrixMidmGemmConfig("alds_paired", 1, 2, 3, 2, 4, 0, 0, 0),
    "alds_48x64_3x4_tm1_tn1": StrixMidmGemmConfig("alds_paired", 1, 1, 3, 4, 4, 0, 0, 0),
    "alds_48x64_1x4_tm3_tn1": StrixMidmGemmConfig("alds_paired", 3, 1, 1, 4, 4, 0, 0, 0),
    "alds_48x128_3x4_tm1_tn2": StrixMidmGemmConfig("alds_paired", 1, 2, 3, 4, 4, 0, 0, 0),
    # BM=64 (8 KiB A-LDS, 0 planes launch!)
    "alds_64x32_2x2_tm2_tn1": StrixMidmGemmConfig("alds_paired", 2, 1, 2, 2, 4, 0, 0, 0),
    "alds_64x32_4x2_tm1_tn1": StrixMidmGemmConfig("alds_paired", 1, 1, 4, 2, 4, 0, 0, 0),
    "alds_64x64_2x4_tm2_tn1": StrixMidmGemmConfig("alds_paired", 2, 1, 2, 4, 4, 0, 0, 0),
    "alds_64x64_4x2_tm1_tn2": StrixMidmGemmConfig("alds_paired", 1, 2, 4, 2, 4, 0, 0, 0),
    "alds_64x64_2x2_tm2_tn2": StrixMidmGemmConfig("alds_paired", 2, 2, 2, 2, 4, 0, 0, 0),
    "alds_64x128_2x4_tm2_tn2": StrixMidmGemmConfig("alds_paired", 2, 2, 2, 4, 4, 0, 0, 0),
    "alds_64x128_4x4_tm1_tn2": StrixMidmGemmConfig("alds_paired", 1, 2, 4, 4, 4, 0, 0, 0),
    # BM=96 (EXACT 1 load/thread at 3x4=384 threads, 12 KiB A-LDS!)
    "alds_96x64_3x4_tm2_tn1": StrixMidmGemmConfig("alds_paired", 2, 1, 3, 4, 4, 0, 0, 0),
    "alds_96x64_2x4_tm3_tn1": StrixMidmGemmConfig("alds_paired", 3, 1, 2, 4, 4, 0, 0, 0),
}

SWIGLU_CONFIGS: dict[str, StrixMidmSwiGluConfig] = {
    # --- Design 1A: `reg_sw_p` (PAIRED-WAVE Gate+Up, 0 inner barriers, 0 U-LDS!) ---
    # BM=32
    "reg_swp_32x32_1x2_tm2": StrixMidmSwiGluConfig("reg_sw_p", 2, 1, 2, 4, 0, 0, 0),
    "reg_swp_32x64_1x4_tm2": StrixMidmSwiGluConfig("reg_sw_p", 2, 1, 4, 4, 0, 0, 0),
    "reg_swp_32x64_2x4_tm1": StrixMidmSwiGluConfig("reg_sw_p", 1, 2, 4, 4, 0, 0, 0),
    # BM=48 (0 wasted rows at M=48, 96, 192!)
    "reg_swp_48x32_3x2_tm1": StrixMidmSwiGluConfig("reg_sw_p", 1, 3, 2, 4, 0, 0, 0),
    "reg_swp_48x64_3x4_tm1": StrixMidmSwiGluConfig("reg_sw_p", 1, 3, 4, 4, 0, 0, 0),
    "reg_swp_48x32_1x2_tm3": StrixMidmSwiGluConfig("reg_sw_p", 3, 1, 2, 4, 0, 0, 0),
    "reg_swp_48x64_1x4_tm3": StrixMidmSwiGluConfig("reg_sw_p", 3, 1, 4, 4, 0, 0, 0),
    # BM=64 (direct 1x-weight-load upgrade of strix_largem_iu4_swiglu!)
    "reg_swp_64x32_4x2_tm1": StrixMidmSwiGluConfig("reg_sw_p", 1, 4, 2, 4, 0, 0, 0),
    "reg_swp_64x64_4x4_tm1": StrixMidmSwiGluConfig("reg_sw_p", 1, 4, 4, 4, 0, 0, 0),
    "reg_swp_64x32_2x2_tm2": StrixMidmSwiGluConfig("reg_sw_p", 2, 2, 2, 4, 0, 0, 0),
    "reg_swp_64x64_2x4_tm2": StrixMidmSwiGluConfig("reg_sw_p", 2, 2, 4, 4, 0, 0, 0),
    "reg_swp_64x64_2x4_tm2_c32": StrixMidmSwiGluConfig("reg_sw_p", 2, 2, 4, 4, 0, 32, 0),
    # BM=96 (1x DRAM at M=96 & M=192!)
    "reg_swp_96x64_3x4_tm2": StrixMidmSwiGluConfig("reg_sw_p", 2, 3, 4, 4, 0, 0, 0),
    "reg_swp_96x64_2x4_tm3": StrixMidmSwiGluConfig("reg_sw_p", 3, 2, 4, 4, 0, 0, 0),
    # --- Design 2A: `alds_sw_p` (ZERO planes, A-LDS + PAIRED-WAVE 1x reg W!) ---
    # BM=32 (4 KiB A-LDS)
    "alds_swp_32x32_2x2_tm1": StrixMidmSwiGluConfig("alds_sw_p", 1, 2, 2, 4, 0, 0, 0),
    "alds_swp_32x64_2x4_tm1": StrixMidmSwiGluConfig("alds_sw_p", 1, 2, 4, 4, 0, 0, 0),
    "alds_swp_32x64_1x4_tm2": StrixMidmSwiGluConfig("alds_sw_p", 2, 1, 4, 4, 0, 0, 0),
    # BM=48 (6 KiB A-LDS, 0 wasted rows at M=48, 96, 192!)
    "alds_swp_48x32_3x2_tm1": StrixMidmSwiGluConfig("alds_sw_p", 1, 3, 2, 4, 0, 0, 0),
    "alds_swp_48x64_3x4_tm1": StrixMidmSwiGluConfig("alds_sw_p", 1, 3, 4, 4, 0, 0, 0),
    "alds_swp_48x64_1x4_tm3": StrixMidmSwiGluConfig("alds_sw_p", 3, 1, 4, 4, 0, 0, 0),
    # BM=64 (8 KiB A-LDS, 4x L1 W sharing across waves_m, 0 planes!)
    "alds_swp_64x32_4x2_tm1": StrixMidmSwiGluConfig("alds_sw_p", 1, 4, 2, 4, 0, 0, 0),
    "alds_swp_64x32_4x2_tm1_c32": StrixMidmSwiGluConfig("alds_sw_p", 1, 4, 2, 4, 0, 32, 0),
    "alds_swp_64x64_4x4_tm1": StrixMidmSwiGluConfig("alds_sw_p", 1, 4, 4, 4, 0, 0, 0),
    "alds_swp_64x32_2x2_tm2": StrixMidmSwiGluConfig("alds_sw_p", 2, 2, 2, 4, 0, 0, 0),
    "alds_swp_64x64_2x4_tm2": StrixMidmSwiGluConfig("alds_sw_p", 2, 2, 4, 4, 0, 0, 0),
    "alds_swp_64x64_2x4_tm2_c32": StrixMidmSwiGluConfig("alds_sw_p", 2, 2, 4, 4, 0, 32, 0),
    # BM=96 (12 KiB A-LDS, 1x DRAM at M=96 & M=192!)
    "alds_swp_96x64_3x4_tm2": StrixMidmSwiGluConfig("alds_sw_p", 2, 3, 4, 4, 0, 0, 0),
    "alds_swp_96x64_2x4_tm3": StrixMidmSwiGluConfig("alds_sw_p", 3, 2, 4, 4, 0, 0, 0),
}


# ===========================================================================
# Design 1B: `reg_paired` — Zero-Inner-Barrier Single-Load Direct-Reg GEMM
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
    key = (
        "strix_midm_reg_w4a8",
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
    assert tiles_m in (1, 2, 3, 4) and tiles_n in (1, 2)
    assert waves_m in (1, 2, 3, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    # Keep total static LDS <= 48 KiB strictly on Strix Halo!
    EP_LDS_BYTES = WAVES * tiles_n * 512
    TOTAL_BYTES = WAVES * CELLS * 32 * 4
    TOTAL_IN_LDS = seg_parts > 1 and (TOTAL_BYTES <= 48 * 1024)
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    LDS_BYTES = max(EP_LDS_BYTES, TOTAL_BYTES if TOTAL_IN_LDS else 0)
    LDS_DW = max(LDS_BYTES // 4, 64)

    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_midm_reg_w4a8_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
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
            _lds_barrier()
            res_arr = part
        else:
            res_arr = total if USE_TOTAL_RMEM else part

        # Wave-private coalesced BF16 store via LDS (0 cross-wave barrier needed!)
        row_stride_b = n_u * u32(2)
        wave_ep_base = wave * u32(tiles_n * 512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        for rm in range_constexpr(tiles_m):
            r_idx = row0_wave + u32(rm * 16) + sub
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min_u32(r_idx, last_row) * u32(4), fx.Int32(0), 0
                    ),
                )
            )
            for j in range_constexpr(tiles_n):
                tile_lds = wave_ep_base + u32(j * 512) + sub * u32(32)
                for v in range_constexpr(8):
                    cell = (rm * tiles_n + j) * 8 + v
                    y_bf = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(res_arr[cell]) * xs_v)
                    )
                    col_t = u32(2 * v) + half
                    llvm.store(
                        y_bf, _gep(lds_ptr, tile_lds + col_t * u32(2)), alignment=2
                    )
            fx.rocdl.sched_barrier(0)
            out_row = row0_wave + u32(rm * 16) + ep_row
            for j in range_constexpr(tiles_n):
                v4_bf = _load(
                    _gep(
                        lds_ptr,
                        wave_ep_base + u32(j * 512) + ep_row * u32(32) + ep_hc * u32(16),
                    ),
                    _vec(4, "i32"),
                    16,
                )
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                    _buf_store_v4(
                        v4_bf, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )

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
# Design 2B: `alds_paired` — Zero-`planes` Cooperative A-LDS + 1x Reg W GEMM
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
    key = (
        "strix_midm_alds_w4a8",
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
    assert tiles_m in (1, 2, 3) and tiles_n in (1, 2)
    assert waves_m in (1, 2, 3, 4) and waves_n in (2, 4)
    assert seg_parts in (1, 4)

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    # Double-buffered A-ONLY LDS (`K_STAGE=64`, 64B/row/stage -> 128*BM B total!)
    A_PLANE_BYTES = BM * 32
    STAGE_BYTES = 2 * A_PLANE_BYTES
    A_LDS_BYTES = 2 * STAGE_BYTES
    A_LOADS = (BM * 4 + THREADS - 1) // THREADS

    EP_LDS_BYTES = WAVES * tiles_n * 512
    TOTAL_BYTES = WAVES * CELLS * 32 * 4
    TOTAL_IN_LDS = seg_parts > 1 and (A_LDS_BYTES + TOTAL_BYTES <= 48 * 1024)
    USE_TOTAL_RMEM = seg_parts > 1 and not TOTAL_IN_LDS
    TOTAL_LDS_OFF = A_LDS_BYTES
    LDS_BYTES = max(
        A_LDS_BYTES + (TOTAL_BYTES if TOTAL_IN_LDS else 0),
        EP_LDS_BYTES,
    )
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_midm_alds_w4a8_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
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

        # Precompute cooperative A-LDS indices (0 bank conflicts!)
        a_voffs, a_lds_offs, a_valids = [], [], []
        for p in range_constexpr(A_LOADS):
            elem = tid + u32(p * THREADS)
            valid = elem < u32(BM * 4)
            safe_e = _min_u32(elem, u32(BM * 4 - 1))
            lr = safe_e >> u32(2)
            k16 = safe_e & u32(3)
            g_row = _min_u32(row0_wg + lr, last_row)
            a_voffs.append(g_row * u32(k) + k16 * u32(16))
            r_tile = lr >> u32(4)
            r_in = lr & u32(15)
            k32_s = k16 >> u32(1)
            k16_s = k16 & u32(1)
            a_lds_offs.append(
                r_tile * u32(512) + k32_s * u32(256) + r_in * u32(16) + k16_s * u32(8)
            )
            a_valids.append(valid)

        a_rd_bases = [
            (wm * u32(tiles_m) + u32(r)) * u32(512) + sub * u32(16)
            for r in range_constexpr(tiles_m)
        ]

        def fetch_a_stage(g_u, ks: int):
            s_off = _uniform_u32(g_u * u32(GROUP) + u32(ks * 64))
            return [
                _buf_load_v4(qx_rsrc, a_voffs[p], s_off, 0)
                for p in range_constexpr(A_LOADS)
            ]

        def commit_a_stage(slot: int, a_vecs) -> None:
            sb = u32(slot * STAGE_BYTES)
            for p in range_constexpr(A_LOADS):
                v_hi, v_lo = _split_qx_v4_to_nibble_v2(a_vecs[p])
                if const_expr((BM * 4) % THREADS == 0):
                    llvm.store(v_hi, _gep(lds_ptr, sb + a_lds_offs[p]), alignment=8)
                    llvm.store(
                        v_lo,
                        _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_lds_offs[p]),
                        alignment=8,
                    )
                else:
                    if a_valids[p]:
                        llvm.store(v_hi, _gep(lds_ptr, sb + a_lds_offs[p]), alignment=8)
                        llvm.store(
                            v_lo,
                            _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_lds_offs[p]),
                            alignment=8,
                        )

        def fetch_w_b32(g_u, b32: int):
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

                av_nxt = (
                    fetch_a_stage(g_u, ks + 1)
                    if const_expr(ks < 3)
                    else fetch_a_stage(g_nxt, 0)
                )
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

                w_next_st = (
                    fetch_w_b32(g_u, 2 * ks + 2)
                    if const_expr(ks < 3)
                    else fetch_w_b32(g_nxt, 0)
                )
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

        # Union-LDS wave-private coalesced BF16 store (K-loop ended with barrier!)
        row_stride_b = n_u * u32(2)
        wave_ep_base = wave * u32(tiles_n * 512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        for rm in range_constexpr(tiles_m):
            r_idx = row0_wave + u32(rm * 16) + sub
            xs_v = fx.Float32(
                llvm.bitcast(
                    _ty("f32"),
                    _buf_load_i32(
                        xs_rsrc, _min_u32(r_idx, last_row) * u32(4), fx.Int32(0), 0
                    ),
                )
            )
            for j in range_constexpr(tiles_n):
                tile_lds = wave_ep_base + u32(j * 512) + sub * u32(32)
                for v in range_constexpr(8):
                    cell = (rm * tiles_n + j) * 8 + v
                    y_bf = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(res_arr[cell]) * xs_v)
                    )
                    col_t = u32(2 * v) + half
                    llvm.store(
                        y_bf, _gep(lds_ptr, tile_lds + col_t * u32(2)), alignment=2
                    )
            fx.rocdl.sched_barrier(0)
            out_row = row0_wave + u32(rm * 16) + ep_row
            for j in range_constexpr(tiles_n):
                v4_bf = _load(
                    _gep(
                        lds_ptr,
                        wave_ep_base + u32(j * 512) + ep_row * u32(32) + ep_hc * u32(16),
                    ),
                    _vec(4, "i32"),
                    16,
                )
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                    _buf_store_v4(
                        v4_bf, y_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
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
# Design 1A: `reg_sw_p` — Zero-Inner-Barrier PAIRED-WAVE Single-Load SwiGLU!
# ===========================================================================


def _get_reg_paired_wave_swiglu_launcher(
    k: int,
    tiles_m: int,
    waves_m: int,
    waves_n: int,
    group_n: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Paired-Wave Single-Load Fused `gate+up + SwiGLU` (`seg_parts=1`, `bar=0`).

    Each wave computes BOTH 16 Gate cols AND 16 Up cols in registers:
      - 2x fewer weight loads vs `strix_largem_iu4_swiglu` (loads `wg` + `wu`
        ONCE per `b32`, reusing across both `hi` and `lo` planes!),
      - 2x fewer activation loads vs split-wave (reuses `a_hi` & `a_lo` across
        both `wg` and `wu`!),
      - ZERO `U`-LDS exchange in the epilogue (`h_out` + `tile_peaks` direct!).
    """
    key = (
        "strix_midm_reg_sw_p",
        k,
        tiles_m,
        waves_m,
        waves_n,
        group_n,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (1, 2, 3)
    assert waves_m in (1, 2, 3, 4) and waves_n in (2, 4)

    groups = k // GROUP
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * 8

    # Compact epilogue-only LDS:
    #   [0 .. EP_H_BYTES): coalesced BF16 staging for 1 M-slice (`waves_m * waves_n * 512 B`)
    #   [EP_PK_OFF .. +EP_PK_BYTES): `2 * waves_n` half-wave peaks per row
    EP_H_BYTES = WAVES * 512
    EP_PK_OFF = EP_H_BYTES
    EP_PK_COLS = 2 * waves_n
    EP_PK_BYTES = waves_m * BM_WAVE * EP_PK_COLS * 4
    LDS_BYTES = ((EP_PK_OFF + EP_PK_BYTES) + 255) & ~255
    LDS_DW = max(LDS_BYTES // 4, 64)

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_midm_reg_swp_k{k}_tm{tiles_m}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_h{w_hint}_sr{int(single_round)}{mut_tag}"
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
        wm = _uniform_u32(wave // u32(waves_n)) if const_expr(waves_m > 1) else u32(0)
        wn = _uniform_u32(wave % u32(waves_n))

        row0_wave = blk_m * u32(BM) + wm * u32(BM_WAVE)
        row_tile_0 = blk_m * u32(waves_m * tiles_m) + wm * u32(tiles_m)
        raw_out_t = blk_n * u32(waves_n) + wn
        tile_ok = raw_out_t < half_tiles16
        out_tile = _min_u32(raw_out_t, half_tiles16 - u32(1))

        g_st32 = out_tile >> u32(1)
        sb16 = out_tile & u32(1)
        u_t16 = out_tile + half_tiles16
        u_st32 = u_t16 >> u32(1)

        wg_soff = _uniform_u32(g_st32 * u32(16 * k) + sb16 * u32(256))
        wu_soff = _uniform_u32(u_st32 * u32(16 * k) + sb16 * u32(256))
        fg_dw = _uniform_i32(fx.Int32(_raw(g_st32 * u32(groups * 16) + sb16 * u32(8))))
        fu_dw = _uniform_i32(fx.Int32(_raw(u_st32 * u32(groups * 16) + sb16 * u32(8))))

        qp_soffs = [
            _uniform_u32(_min_u32(row_tile_0 + u32(r), last_tile16) * u32(16 * k))
            for r in range_constexpr(tiles_m)
        ]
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

        def fetch_w_gu(g_u, b32: int):
            w_off = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, wg_soff + w_off, w_hint),
                _buf_load_v4(qw_rsrc, voff16, wu_soff + w_off, w_hint),
            ]

        def fetch_f_gu(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            wsg, ofg = _sload_f_pair(ws_ptr, of_ptr, _uniform_i32(fg_dw + g_dw))
            wsu, ofu = _sload_f_pair(ws_ptr, of_ptr, _uniform_i32(fu_dw + g_dw))
            return wsg, ofg, wsu, ofu

        part_g = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_u = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_g.fill(0.0)
        part_u.fill(0.0)

        a_buf = fx.make_rmem_tensor(tiles_m * 4, fx.Int32)
        w_buf = fx.make_rmem_tensor(8, fx.Int32)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        _save_v4_list(a_buf, 0, fetch_a_plane(u32(0), 0, 0))
        _save_v4_list(w_buf, 0, fetch_w_gu(u32(0), 0))
        fx.rocdl.sched_barrier(0)

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            wsg, ofg, wsu, ofu = fetch_f_gu(g_u)

            acc_gh = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            acc_gl = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            acc_uh = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            acc_ul = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            sx_cur = None

            a_hi_cur = _load_v4_list(a_buf, 0, tiles_m)
            w_cur = _load_v4_list(w_buf, 0, 2)

            for b32 in range_constexpr(8):
                a_lo_cur = fetch_a_plane(g_u, b32, 1)
                if const_expr(b32 == 7):
                    sx_cur = [
                        _buf_load_i32(sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0)
                        for r in range_constexpr(tiles_m)
                    ]
                fx.rocdl.sched_barrier(0)

                for t in range_constexpr(2):
                    wg_p = _pair_v2(w_cur[0], t)
                    wu_p = _pair_v2(w_cur[1], t)
                    for r in range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_hi_cur[r], t)
                        acc_gh[r] = _wmma_iu4_wx(wg_p, xb_p, acc_gh[r], True)
                        acc_uh[r] = _wmma_iu4_wx(wu_p, xb_p, acc_uh[r], True)

                if const_expr(b32 < 7):
                    a_hi_nxt = fetch_a_plane(g_u, b32 + 1, 0)
                    w_nxt = fetch_w_gu(g_u, b32 + 1)
                else:
                    a_hi_nxt = fetch_a_plane(g_nxt, 0, 0)
                    w_nxt = fetch_w_gu(g_nxt, 0)
                fx.rocdl.sched_barrier(0)

                for t in range_constexpr(2):
                    wg_p = _pair_v2(w_cur[0], t)
                    wu_p = _pair_v2(w_cur[1], t)
                    for r in range_constexpr(tiles_m):
                        xb_p = _pair_v2(a_lo_cur[r], t)
                        acc_gl[r] = _wmma_iu4_wx(wg_p, xb_p, acc_gl[r], False)
                        acc_ul[r] = _wmma_iu4_wx(wu_p, xb_p, acc_ul[r], False)

                a_hi_cur = a_hi_nxt
                w_cur = w_nxt
                fx.rocdl.sched_barrier(0)

            _save_v4_list(a_buf, 0, a_hi_cur)
            _save_v4_list(w_buf, 0, w_cur)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            for v in range_constexpr(8):
                w_g = _select_f16_from_word(wsg[v], odd)
                z_g = _select_f16_from_word(ofg[v], odd)
                w_u = _select_f16_from_word(wsu[v], odd)
                z_u = _select_f16_from_word(ofu[v], odd)
                for r in range_constexpr(tiles_m):
                    cell = r * 8 + v
                    gh_u = u32(_at(acc_gh[r], v))
                    gl_u = u32(_at(acc_gl[r], v))
                    dg = fx.Float32(
                        llvm.bitcast(_ty("f32"), _raw((gh_u << u32(4)) + u32(_MAGIC_BITS) + gl_u))
                    ) - fx.Float32(_MAGIC)
                    uh_u = u32(_at(acc_uh[r], v))
                    ul_u = u32(_at(acc_ul[r], v))
                    du = fx.Float32(
                        llvm.bitcast(_ty("f32"), _raw((uh_u << u32(4)) + u32(_MAGIC_BITS) + ul_u))
                    ) - fx.Float32(_MAGIC)
                    part_g[cell] = _fma(
                        w_g, _fma(z_g, sx_f[r], dg), fx.Float32(part_g[cell])
                    )
                    part_u[cell] = _fma(
                        w_u, _fma(z_u, sx_f[r], du), fx.Float32(part_u[cell])
                    )

        # Direct Paired-Wave SwiGLU + Row-Peak Epilogue (0 U-LDS traffic!)
        row_stride_b = half_n * u32(2)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        wave_h_base = wave * u32(512)
        wm_pk_base = u32(EP_PK_OFF) + wm * u32(BM_WAVE * EP_PK_COLS * 4)

        for rm in range_constexpr(tiles_m):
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
            h_row_lds = wave_h_base + sub * u32(32)
            tile_pk = fx.Float32(0.0)
            for v in range_constexpr(8):
                cell = rm * 8 + v
                h_raw, h_f32 = _swiglu_bf16(
                    part_g[cell], part_u[cell], xs_v, single_round
                )
                col_t = u32(2 * v) + half
                llvm.store(h_raw, _gep(lds_ptr, h_row_lds + col_t * u32(2)), alignment=2)
                tile_pk = fx.Float32(
                    llvm.intr_maxnum(_raw(tile_pk), llvm.intr_fabs(_raw(h_f32)))
                )
            tile_pk = fx.Float32(
                llvm.select(_raw(tile_ok), _raw(tile_pk), _raw(fx.Float32(0.0)))
            )
            llvm.store(
                _raw(tile_pk),
                _gep(
                    lds_ptr,
                    wm_pk_base + (r_in_wave * u32(EP_PK_COLS) + wn * u32(2) + half) * u32(4),
                ),
                alignment=4,
            )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            out_row = row0_wave + u32(rm * 16) + ep_row
            v4_bf = _load(
                _gep(lds_ptr, wave_h_base + ep_row * u32(32) + ep_hc * u32(16)),
                _vec(4, "i32"),
                16,
            )
            if (out_row < m_u) & tile_ok:
                col_b = (out_tile * u32(16) + ep_hc * u32(8)) * u32(2)
                _buf_store_v4(
                    v4_bf, h_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                )
            if const_expr(rm + 1 < tiles_m):
                if const_expr(not no_bar_mut):
                    _lds_barrier()

        # All `pk_lds` writes happened before the last `rm` barrier -> 0 extra barrier!
        if wn == u32(0):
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
                                    wm_pk_base + (lr * u32(EP_PK_COLS) + u32(w_i)) * u32(4),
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
# Design 2A: `alds_sw_p` — Zero-`planes` A-LDS + PAIRED-WAVE Single-Load SwiGLU!
# ===========================================================================


def _get_alds_paired_wave_swiglu_launcher(
    k: int,
    tiles_m: int,
    waves_m: int,
    waves_n: int,
    group_n: int,
    w_hint: int,
    single_round: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-`planes` Cooperative A-LDS + Paired-Wave Single-Load Fused SwiGLU.

    Combines every advantage for Strix Halo (`gfx1151`):
      - Reads raw INT8 `qx [M, K]` directly -> ZERO `planes` launch!
      - 4-12 KiB double-buffered A-LDS (`1` load/thread at `3x2 BM=48`,
        `4x2/2x4 BM=64`, `3x4 BM=96`)!
      - Paired-wave Gate+Up: HALF the `ds_load`s, ZERO `U`-LDS exchange,
        `V <= 96..126` (`12-16 w/SIMD`), and union-LDS epilogue (`0` extra LDS)!
    """
    key = (
        "strix_midm_alds_sw_p",
        k,
        tiles_m,
        waves_m,
        waves_n,
        group_n,
        w_hint,
        single_round,
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert tiles_m in (1, 2, 3)
    assert waves_m in (1, 2, 3, 4) and waves_n in (2, 4)

    groups = k // GROUP
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * 8

    A_PLANE_BYTES = BM * 32
    STAGE_BYTES = 2 * A_PLANE_BYTES
    A_LDS_BYTES = 2 * STAGE_BYTES
    A_LOADS = (BM * 4 + THREADS - 1) // THREADS

    EP_H_BYTES = WAVES * 512
    EP_PK_OFF = EP_H_BYTES
    EP_PK_COLS = 2 * waves_n
    EP_PK_BYTES = waves_m * BM_WAVE * EP_PK_COLS * 4
    EP_LDS_BYTES = ((EP_PK_OFF + EP_PK_BYTES) + 255) & ~255
    LDS_BYTES = max(A_LDS_BYTES, EP_LDS_BYTES)
    LDS_DW = LDS_BYTES // 4

    no_bar_mut = _mutant == "no_lds_bar"
    drop_k_mut = _mutant == "drop_k_tail"
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_midm_alds_swp_k{k}_tm{tiles_m}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_h{w_hint}_sr{int(single_round)}{mut_tag}"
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
        wm = _uniform_u32(wave // u32(waves_n)) if const_expr(waves_m > 1) else u32(0)
        wn = _uniform_u32(wave % u32(waves_n))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)
        raw_out_t = blk_n * u32(waves_n) + wn
        tile_ok = raw_out_t < half_tiles16
        out_tile = _min_u32(raw_out_t, half_tiles16 - u32(1))

        g_st32 = out_tile >> u32(1)
        sb16 = out_tile & u32(1)
        u_t16 = out_tile + half_tiles16
        u_st32 = u_t16 >> u32(1)

        wg_soff = _uniform_u32(g_st32 * u32(16 * k) + sb16 * u32(256))
        wu_soff = _uniform_u32(u_st32 * u32(16 * k) + sb16 * u32(256))
        fg_dw = _uniform_i32(fx.Int32(_raw(g_st32 * u32(groups * 16) + sb16 * u32(8))))
        fu_dw = _uniform_i32(fx.Int32(_raw(u_st32 * u32(groups * 16) + sb16 * u32(8))))

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        a_voffs, a_lds_offs, a_valids = [], [], []
        for p in range_constexpr(A_LOADS):
            elem = tid + u32(p * THREADS)
            valid = elem < u32(BM * 4)
            safe_e = _min_u32(elem, u32(BM * 4 - 1))
            lr = safe_e >> u32(2)
            k16 = safe_e & u32(3)
            g_row = _min_u32(row0_wg + lr, last_row)
            a_voffs.append(g_row * u32(k) + k16 * u32(16))
            r_tile = lr >> u32(4)
            r_in = lr & u32(15)
            k32_s = k16 >> u32(1)
            k16_s = k16 & u32(1)
            a_lds_offs.append(
                r_tile * u32(512) + k32_s * u32(256) + r_in * u32(16) + k16_s * u32(8)
            )
            a_valids.append(valid)

        a_rd_bases = [
            (wm * u32(tiles_m) + u32(r)) * u32(512) + sub * u32(16)
            for r in range_constexpr(tiles_m)
        ]

        def fetch_a_stage(g_u, ks: int):
            s_off = _uniform_u32(g_u * u32(GROUP) + u32(ks * 64))
            return [
                _buf_load_v4(qx_rsrc, a_voffs[p], s_off, 0)
                for p in range_constexpr(A_LOADS)
            ]

        def commit_a_stage(slot: int, a_vecs) -> None:
            sb = u32(slot * STAGE_BYTES)
            for p in range_constexpr(A_LOADS):
                v_hi, v_lo = _split_qx_v4_to_nibble_v2(a_vecs[p])
                if const_expr((BM * 4) % THREADS == 0):
                    llvm.store(v_hi, _gep(lds_ptr, sb + a_lds_offs[p]), alignment=8)
                    llvm.store(
                        v_lo,
                        _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_lds_offs[p]),
                        alignment=8,
                    )
                else:
                    if a_valids[p]:
                        llvm.store(v_hi, _gep(lds_ptr, sb + a_lds_offs[p]), alignment=8)
                        llvm.store(
                            v_lo,
                            _gep(lds_ptr, sb + u32(A_PLANE_BYTES) + a_lds_offs[p]),
                            alignment=8,
                        )

        def fetch_w_gu(g_u, b32: int):
            w_off = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, wg_soff + w_off, w_hint),
                _buf_load_v4(qw_rsrc, voff16, wu_soff + w_off, w_hint),
            ]

        def fetch_f_gu(g_u):
            g_dw = fx.Int32(_raw(g_u)) * 16
            wsg, ofg = _sload_f_pair(ws_ptr, of_ptr, _uniform_i32(fg_dw + g_dw))
            wsu, ofu = _sload_f_pair(ws_ptr, of_ptr, _uniform_i32(fu_dw + g_dw))
            return wsg, ofg, wsu, ofu

        part_g = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_u = fx.make_rmem_tensor(CELLS, fx.Float32)
        part_g.fill(0.0)
        part_u.fill(0.0)

        w_pend_buf = fx.make_rmem_tensor(8, fx.Int32)

        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        av0 = fetch_a_stage(u32(0), 0)
        w0 = fetch_w_gu(u32(0), 0)
        fx.rocdl.sched_barrier(0)
        commit_a_stage(0, av0)
        _save_v4_list(w_pend_buf, 0, w0)
        if const_expr(not no_bar_mut):
            _lds_barrier()

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            wsg, ofg, wsu, ofu = fetch_f_gu(g_u)

            acc_gh = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            acc_gl = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            acc_uh = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            acc_ul = [_zeros_v8_i32() for _ in range_constexpr(tiles_m)]
            sx_cur = None
            w_cur = _load_v4_list(w_pend_buf, 0, 2)

            for ks in range_constexpr(4):
                cur_slot = ks & 1
                nxt_slot = cur_slot ^ 1
                sb = u32(cur_slot * STAGE_BYTES)

                av_nxt = (
                    fetch_a_stage(g_u, ks + 1)
                    if const_expr(ks < 3)
                    else fetch_a_stage(g_nxt, 0)
                )
                w_b1 = fetch_w_gu(g_u, 2 * ks + 1)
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
                    wg_p = _pair_v2(w_cur[0], t)
                    wu_p = _pair_v2(w_cur[1], t)
                    for r in range_constexpr(tiles_m):
                        xh = _pair_v2(a_h0[r], t)
                        xl = _pair_v2(a_l0[r], t)
                        acc_gh[r] = _wmma_iu4_wx(wg_p, xh, acc_gh[r], True)
                        acc_gl[r] = _wmma_iu4_wx(wg_p, xl, acc_gl[r], False)
                        acc_uh[r] = _wmma_iu4_wx(wu_p, xh, acc_uh[r], True)
                        acc_ul[r] = _wmma_iu4_wx(wu_p, xl, acc_ul[r], False)

                w_next_st = (
                    fetch_w_gu(g_u, 2 * ks + 2)
                    if const_expr(ks < 3)
                    else fetch_w_gu(g_nxt, 0)
                )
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
                    wg_p = _pair_v2(w_b1[0], t)
                    wu_p = _pair_v2(w_b1[1], t)
                    for r in range_constexpr(tiles_m):
                        xh = _pair_v2(a_h1[r], t)
                        xl = _pair_v2(a_l1[r], t)
                        acc_gh[r] = _wmma_iu4_wx(wg_p, xh, acc_gh[r], True)
                        acc_gl[r] = _wmma_iu4_wx(wg_p, xl, acc_gl[r], False)
                        acc_uh[r] = _wmma_iu4_wx(wu_p, xh, acc_uh[r], True)
                        acc_ul[r] = _wmma_iu4_wx(wu_p, xl, acc_ul[r], False)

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
            for v in range_constexpr(8):
                w_g = _select_f16_from_word(wsg[v], odd)
                z_g = _select_f16_from_word(ofg[v], odd)
                w_u = _select_f16_from_word(wsu[v], odd)
                z_u = _select_f16_from_word(ofu[v], odd)
                for r in range_constexpr(tiles_m):
                    cell = r * 8 + v
                    gh_u = u32(_at(acc_gh[r], v))
                    gl_u = u32(_at(acc_gl[r], v))
                    dg = fx.Float32(
                        llvm.bitcast(_ty("f32"), _raw((gh_u << u32(4)) + u32(_MAGIC_BITS) + gl_u))
                    ) - fx.Float32(_MAGIC)
                    uh_u = u32(_at(acc_uh[r], v))
                    ul_u = u32(_at(acc_ul[r], v))
                    du = fx.Float32(
                        llvm.bitcast(_ty("f32"), _raw((uh_u << u32(4)) + u32(_MAGIC_BITS) + ul_u))
                    ) - fx.Float32(_MAGIC)
                    part_g[cell] = _fma(
                        w_g, _fma(z_g, sx_f[r], dg), fx.Float32(part_g[cell])
                    )
                    part_u[cell] = _fma(
                        w_u, _fma(z_u, sx_f[r], du), fx.Float32(part_u[cell])
                    )

        # Union-LDS Paired-Wave SwiGLU + Row-Peak Epilogue (K-loop ended with barrier!)
        row_stride_b = half_n * u32(2)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        wave_h_base = wave * u32(512)
        wm_pk_base = u32(EP_PK_OFF) + wm * u32(BM_WAVE * EP_PK_COLS * 4)

        for rm in range_constexpr(tiles_m):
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
            h_row_lds = wave_h_base + sub * u32(32)
            tile_pk = fx.Float32(0.0)
            for v in range_constexpr(8):
                cell = rm * 8 + v
                h_raw, h_f32 = _swiglu_bf16(
                    part_g[cell], part_u[cell], xs_v, single_round
                )
                col_t = u32(2 * v) + half
                llvm.store(h_raw, _gep(lds_ptr, h_row_lds + col_t * u32(2)), alignment=2)
                tile_pk = fx.Float32(
                    llvm.intr_maxnum(_raw(tile_pk), llvm.intr_fabs(_raw(h_f32)))
                )
            tile_pk = fx.Float32(
                llvm.select(_raw(tile_ok), _raw(tile_pk), _raw(fx.Float32(0.0)))
            )
            llvm.store(
                _raw(tile_pk),
                _gep(
                    lds_ptr,
                    wm_pk_base + (r_in_wave * u32(EP_PK_COLS) + wn * u32(2) + half) * u32(4),
                ),
                alignment=4,
            )
            if const_expr(not no_bar_mut):
                _lds_barrier()

            out_row = row0_wave + u32(rm * 16) + ep_row
            v4_bf = _load(
                _gep(lds_ptr, wave_h_base + ep_row * u32(32) + ep_hc * u32(16)),
                _vec(4, "i32"),
                16,
            )
            if (out_row < m_u) & tile_ok:
                col_b = (out_tile * u32(16) + ep_hc * u32(8)) * u32(2)
                _buf_store_v4(
                    v4_bf, h_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                )
            if const_expr(rm + 1 < tiles_m):
                if const_expr(not no_bar_mut):
                    _lds_barrier()

        if wn == u32(0):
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
                                    wm_pk_base + (lr * u32(EP_PK_COLS) + u32(w_i)) * u32(4),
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
# Routing & Per-Op Spec Parsing (`VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC`)
# ---------------------------------------------------------------------------


def _op_tag(n: int, k: int) -> str | None:
    return {
        (39936, 6656): "gu",
        (6656, 19968): "down",
        (8704, 6656): "qkv",
        (6656, 4096): "o",
        (202048, 6656): "head",
    }.get((n, k))


def _parse_spec() -> dict[str, str]:
    global _spec_cache
    raw = str(envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC or "auto").strip()
    if _spec_cache is not None and _spec_cache[0] == raw:
        return _spec_cache[1]
    out: dict[str, str] = {}
    if raw and raw.lower() != "auto":
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                k_s, v_s = item.split("=", 1)
                out[k_s.strip().lower()] = v_s.strip()
            else:
                out["all"] = item
    _spec_cache = (raw, out)
    return out


def pick_strix_midm_w4a8(m: int, n: int, k: int) -> StrixMidmGemmConfig | None:
    """Select Strix Halo (`gfx1151`) mid-M W4A8 GEMM config (`32 <= M <= 256`)."""
    if m < 32 or m > 256 or n % 32 != 0 or k % GROUP != 0:
        return None
    op = _op_tag(n, k)
    if op is None or op == "gu":
        return None
    spec = _parse_spec()
    for key in (f"{op}:{m}", f"{n}x{k}:{m}", f"{n}x{k}", op, "all"):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = GEMM_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC gemm: {name!r}"
                )
            return cfg
    # Version 1 auto defaults (M=32 already at 220 GB/s DRAM wall -> keep off unless SPEC):
    if m <= 32:
        return None
    if m <= 48:
        if op == "head":
            return GEMM_CONFIGS["alds_48x128_3x4_tm1_tn2"]
        return GEMM_CONFIGS["alds_48x64_3x2_tm1_tn2"]
    if m <= 64:
        if op == "head":
            return GEMM_CONFIGS["alds_64x128_4x4_tm1_tn2"]
        if op in ("down", "o"):
            return GEMM_CONFIGS["reg_64x32_2x2_tm2_tn1"]
        return GEMM_CONFIGS["reg_64x64_2x2_tm2_tn2"]
    if m <= 96:
        if op == "head":
            return GEMM_CONFIGS["alds_48x128_3x4_tm1_tn2"]
        return GEMM_CONFIGS["alds_48x64_3x2_tm1_tn2"]
    if m <= 128:
        if op == "head":
            return GEMM_CONFIGS["alds_64x128_2x4_tm2_tn2"]
        return GEMM_CONFIGS["alds_64x64_2x4_tm2_tn1"]
    if m <= 192:
        return GEMM_CONFIGS["alds_48x64_3x2_tm1_tn2"]
    return GEMM_CONFIGS["alds_64x128_2x4_tm2_tn2"]


def pick_strix_midm_swiglu(m: int, n: int, k: int) -> StrixMidmSwiGluConfig | None:
    """Select Strix Halo (`gfx1151`) mid-M Fused SwiGLU config (`32 <= M <= 256`)."""
    if m < 32 or m > 256 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if (n, k) != (39936, 6656):
        return None
    spec = _parse_spec()
    for key in (f"gu:{m}", f"swiglu:{m}", f"{n}x{k}:{m}", f"{n}x{k}", "gu", "swiglu", "all"):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = SWIGLU_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_STRIX_MIDM_V1_SPEC swiglu: {name!r}"
                )
            return cfg
    if m <= 32:
        return None
    if m <= 48:
        return SWIGLU_CONFIGS["alds_swp_48x32_3x2_tm1"]
    if m <= 64:
        return SWIGLU_CONFIGS["alds_swp_64x32_4x2_tm1"]
    if m <= 96:
        return SWIGLU_CONFIGS["alds_swp_48x64_3x4_tm1"]
    if m <= 128:
        return SWIGLU_CONFIGS["alds_swp_64x64_2x4_tm2"]
    if m <= 192:
        return SWIGLU_CONFIGS["alds_swp_48x64_3x4_tm1"]
    return SWIGLU_CONFIGS["alds_swp_64x64_2x4_tm2"]


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def strix_midm_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixMidmGemmConfig | None = None,
    seg_parts: int | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> torch.Tensor:
    """Execute Strix Halo (`gfx1151`) mid-M single-load W4A8 GEMM."""
    (m, k), n = qx.shape, ws.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    cfg = config or pick_strix_midm_w4a8(m, n, k)
    if cfg is None:
        raise ValueError(f"No Strix mid-M W4A8 config for ({m}, {n}, {k})")
    sp = _strix_seg_parts(n) if seg_parts is None else int(seg_parts)
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    grid_total = blocks_m * blocks_n
    cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)

    logger.info_once("Glimmer Strix mid-M v1 (%s) is active.", cfg.family)

    if cfg.family == "reg_paired":
        qp = _make_qp(qx)
        launch, static_lds = _get_reg_paired_w4a8_launcher(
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
        ckey = (
            "strix_midm_reg_w4a8",
            qx.device,
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.group_n,
            sp,
            cfg.w_hint,
            cfg.waves_per_eu,
            _mutant,
        )
        _run_compiled(
            ckey,
            launch,
            (qp, xs, sx, qw, ws, off, y),
            (
                int(m),
                int(n),
                int(blocks_m),
                int(blocks_n),
                int(grid_total),
                _extra_smem_bytes(static_lds, cap),
                _stream(qx),
            ),
            waves_per_eu=cfg.waves_per_eu or None,
        )
        return y

    launch, static_lds = _get_alds_paired_w4a8_launcher(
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
    ckey = (
        "strix_midm_alds_w4a8",
        qx.device,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.group_n,
        sp,
        cfg.w_hint,
        cfg.waves_per_eu,
        _mutant,
    )
    _run_compiled(
        ckey,
        launch,
        (qx, xs, sx, qw, ws, off, y),
        (
            int(m),
            int(n),
            int(blocks_m),
            int(blocks_n),
            int(grid_total),
            _extra_smem_bytes(static_lds, cap),
            _stream(qx),
        ),
        waves_per_eu=cfg.waves_per_eu or None,
    )
    return y


def strix_midm_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixMidmSwiGluConfig | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 1: paired-wave single-load W4A8 `gate+up` + BF16 SwiGLU."""
    (m, k), n = qx.shape, ws.shape[0]
    half_n = n // 2
    cfg = config or pick_strix_midm_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(f"No Strix mid-M SwiGLU config for ({m}, {n}, {k})")
    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    grid_total = blocks_m * blocks_n
    cap = cfg.lds_cap_kb if lds_cap_kb is None else int(lds_cap_kb)

    h_out = qx.new_empty((m, half_n), dtype=torch.bfloat16)
    tile_peaks = qx.new_empty((m, blocks_n), dtype=torch.float32)
    if m == 0:
        return h_out, tile_peaks

    logger.info_once("Glimmer Strix mid-M v1 (%s) is active.", cfg.family)

    if cfg.family == "reg_sw_p":
        qp = _make_qp(qx)
        launch, static_lds = _get_reg_paired_wave_swiglu_launcher(
            k,
            cfg.tiles_m,
            cfg.waves_m,
            cfg.waves_n,
            cfg.group_n,
            cfg.w_hint,
            single_round,
            _mutant,
        )
        ckey = (
            "strix_midm_reg_sw_p",
            qx.device,
            k,
            cfg.tiles_m,
            cfg.waves_m,
            cfg.waves_n,
            cfg.group_n,
            cfg.w_hint,
            bool(single_round),
            cfg.waves_per_eu,
            _mutant,
        )
        _run_compiled(
            ckey,
            launch,
            (qp, xs, sx, qw, ws, off, h_out, tile_peaks),
            (
                int(m),
                int(n),
                int(blocks_m),
                int(blocks_n),
                int(grid_total),
                _extra_smem_bytes(static_lds, cap),
                _stream(qx),
            ),
            waves_per_eu=cfg.waves_per_eu or None,
        )
        return h_out, tile_peaks

    launch, static_lds = _get_alds_paired_wave_swiglu_launcher(
        k,
        cfg.tiles_m,
        cfg.waves_m,
        cfg.waves_n,
        cfg.group_n,
        cfg.w_hint,
        single_round,
        _mutant,
    )
    ckey = (
        "strix_midm_alds_sw_p",
        qx.device,
        k,
        cfg.tiles_m,
        cfg.waves_m,
        cfg.waves_n,
        cfg.group_n,
        cfg.w_hint,
        bool(single_round),
        cfg.waves_per_eu,
        _mutant,
    )
    _run_compiled(
        ckey,
        launch,
        (qx, xs, sx, qw, ws, off, h_out, tile_peaks),
        (
            int(m),
            int(n),
            int(blocks_m),
            int(blocks_n),
            int(grid_total),
            _extra_smem_bytes(static_lds, cap),
            _stream(qx),
        ),
        waves_per_eu=cfg.waves_per_eu or None,
    )
    return h_out, tile_peaks


def strix_midm_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixMidmSwiGluConfig | None = None,
    lds_cap_kb: int | None = None,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full fused W4A8 `gate+up` + BF16 SwiGLU + exact INT8 quantization."""
    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            qx.new_empty((0, half_n), dtype=torch.int8),
            qx.new_empty((0,), dtype=torch.float32),
            qx.new_empty((0, half_n // GROUP), dtype=torch.int32),
        )
    h_out, tile_peaks = strix_midm_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        lds_cap_kb=lds_cap_kb,
        _mutant=_mutant,
    )
    row_peaks = (
        strix_midm_reduce_row_peaks(tile_peaks)
        if tile_peaks.shape[1] > 1
        else tile_peaks
    )
    return strix_midm_peak_act_quant(h_out, row_peaks)


def warm_up_strix_midm_w4a8(
    qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> None:
    """Precompile reachable `gfx1151` mid-M W4A8 GEMM kernels (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    seen: set[StrixMidmGemmConfig] = set()
    # Scan every M in [32, 256] (deduplicated by config) so both exact-M SPEC
    # overrides and non-bucket auto-default fallbacks compile at startup.
    for m in range(32, 257):
        cfg = pick_strix_midm_w4a8(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((16, k), dtype=torch.int8, device=device)
        xs = torch.ones((16,), dtype=torch.float32, device=device)
        sx = torch.zeros((16, groups), dtype=torch.int32, device=device)
        strix_midm_w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_strix_midm_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_rounds: tuple[bool, ...] = (False, True),
) -> None:
    """Precompile reachable `gfx1151` mid-M Fused SwiGLU + quant (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    if n % (2 * GROUP) != 0:
        return
    device = qw.device
    seen: set[StrixMidmSwiGluConfig] = set()
    # Scan every M in [32, 256] (deduplicated by config) so both exact-M SPEC
    # overrides and non-bucket auto-default fallbacks compile at startup.
    for m in range(32, 257):
        cfg = pick_strix_midm_swiglu(m, n, k)
        if cfg is None or cfg in seen:
            continue
        seen.add(cfg)
        qx = torch.zeros((16, k), dtype=torch.int8, device=device)
        xs = torch.ones((16,), dtype=torch.float32, device=device)
        sx = torch.zeros((16, groups), dtype=torch.int32, device=device)
        for sr in single_rounds:
            strix_midm_swiglu_quant(qx, xs, sx, qw, ws, off, single_round=sr, config=cfg)
