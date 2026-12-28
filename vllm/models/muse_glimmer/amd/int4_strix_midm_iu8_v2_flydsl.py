# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strix Halo (`gfx1151`) Mid-M (`M = 32..256`) `iu8` Single-Load W4A8 & Fused
SwiGLU FlyDSL Suite (`VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2`).

Targets the Strix Halo (`gfx1151`, RDNA 3.5, 40 CUs = 20 WGPs, ~225 GB/s
LPDDR5X, 43-45 TOPS sustained `iu8` WMMA) many-user decode gaps:
  * `64 users` (`K=0, M=64`) and `32 users` (`K=1, M=64`), where target W4A8
    GEMMs + `planes` + `peak_act_quant` are 79-91% of the decode round yet
    currently run at only 31-37 TOPS (`90.6-96.4 ms/rd`) because:
      1. `strix_largem_iu4_swiglu` / `strix_largem_w4a8_iu4` double-load every
         4-bit weight (`2x` DRAM traffic, dropping effective AI below the
         ridge point!) and invoke 4 separate `planes` kernels (`1.09 ms/rd`).
      2. `gfx11_v3_ab_iu4_k19968_bm32` uses `BM=32` (`2x` M-blocks x `2x`
         planes = `4x` weight loads at `M=64`!).
      3. Prior `iu4` single-load attempts (`stx-47`, `stx-55`) doubled live
         WMMA accumulator VGPRs (`acc_hi + acc_lo`), blocking `tm=4, tn=2`
         high-reuse tiles and capping at 31-37 TOPS.
      4. `down (6656)`, `qkv (8704)`, and `o (6656)` at `BM=64, BN=128` launch
         only 52-68 WGs across 40 CUs (~35% wave-tail idle loss!).
  * `4 users` (`K=7, M=32`), `M=48`, `M=96`, and `M=128` (`c64 K=1` / `c32 K=3`).

Two orthogonal pure-FlyDSL `v_wmma_i32_16x16x16_iu8` engines (pointer-only ABI,
0 `mark_shape_dynamic`, 0 `planes` launches, 0 inline asm, 0 `permlanex16`,
FlyDSL 0.5.5 `<= 4`-dword scalar factor loads, `<= 48 KiB` LDS, 0 spills):

1. Design 1 (`iu8_ks_alds` / `iu8_ks_sw_split`):
   Sub-stage (`k_stage in {64, 128}`) XOR-swizzled 0-bank-conflict DB A-LDS +
   direct-reg unpacked W, covering:
   - `waves_m=1, tm=4` (`BM=64`, all 64 rows/wave!) with narrow `BN=32/64`
     (208-272 WGs on `down`/`qkv`/`o`, 0 split-K reduce) AND `BN=128`;
   - `waves_m=2, tm=2, waves_n=4, tn=2` (`BM=64, BN=128`, 8 waves/WG,
     `<= 128V`, 3 WGs/WGP — matching MIT `ROCm/plasm` `k_q4k_wmma_pf.s` &
     `k_q4k_wmma_pf_gu.s` tile geometry!);
   - **Exact-Segment `split_k in {2, 4}`** aligned to `int4_rdna3.w4a8`'s
     exact `seg_parts=4` `_share` intervals: eliminates `total` VGPRs
     (`-32..-64` VGPRs!), scales `down`/`qkv`/`o` to 208-544 WGs, and reduces
     `(((p0 + p1) + p2) + p3) * xs` in MALL for **literal `diff_bytes == 0`**!

2. Design 2 (`iu8_wlds` / `iu8_wlds_sw`):
   Ping-pong DB unpacked W-in-LDS + L0-broadcast Reg-X + **in-register exact
   BF16 SwiGLU** (0 inner weight-unpack VALU, 0 cross-wave SwiGLU LDS exchange,
   also supporting `split_k in {1, 2, 4}` for GEMMs!).

Default-OFF switches:
  `VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1=0` (M=129..511)
  `VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1_SPEC="auto"`
  `VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2=0`
  `VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC="auto"`
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm
from flydsl.expr import const_expr, range_constexpr

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

GROUP = 256

_builders: dict[tuple, tuple[Callable, int]] = {}
_compiled: dict[tuple, Callable[..., None]] = {}
_compile_counter = [0]


def get_compile_count() -> int:
    return _compile_counter[0]


def reset_compile_count() -> None:
    _compile_counter[0] = 0


def reset_cache() -> None:
    _builders.clear()
    _compiled.clear()
    _parse_spec.cache_clear()
    _compile_counter[0] = 0


# ---------------------------------------------------------------------------
# Low-level MLIR / ROCDL Helpers (FlyDSL 0.5.5, gfx1151 Wave32)
# ---------------------------------------------------------------------------


def _ty(name: str):
    if name == "i8":
        return ir.IntegerType.get_signless(8)
    if name == "i16":
        return ir.IntegerType.get_signless(16)
    if name == "i32":
        return ir.IntegerType.get_signless(32)
    if name == "i64":
        return ir.IntegerType.get_signless(64)
    if name == "f32":
        return ir.F32Type.get()
    if name == "f16":
        return ir.F16Type.get()
    if name == "bf16":
        return ir.BF16Type.get()
    raise ValueError(f"Unknown MLIR type {name!r}")


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _at(vec, index: int):
    return llvm.extractelement(vec, _raw(fx.Int32(index)))


def _f32(v) -> fx.Float32:
    return fx.Float32(llvm.fpext(_ty("f32"), _raw(v)))


def _fma(a: fx.Float32, b: fx.Float32, c: fx.Float32) -> fx.Float32:
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min_u32(a, b) -> fx.Uint32:
    return fx.Uint32(arith.minui(_raw(a), _raw(b)))


def _uniform_u32(v) -> fx.Uint32:
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(v)))


def _uniform_i32(v) -> fx.Int32:
    return fx.Int32(fx.rocdl.readfirstlane(_ty("i32"), _raw(v)))


def _lds_barrier(_strip: bool = False) -> None:
    if not _strip:
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, byte_off):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(byte_off, int):
        return llvm.getelementptr(ptr.type, ptr, [], [byte_off], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(byte_off))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _load(ptr, ty, align: int):
    return llvm.load(ty, ptr, alignment=align)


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


def _buf_load_v4f(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "f32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4f32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _buf_load_v2(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(2, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v2i32",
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


def _buf_store_v2(vec2, rsrc, voffset, soffset) -> None:
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v2i32",
        [vec2, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _buf_store_i32(val_i32, rsrc, voffset, soffset) -> None:
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.i32",
        [_raw(val_i32), rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _bperm_i32(val_i32, peer_byte_addr: fx.Uint32):
    return llvm.call_intrinsic(
        _ty("i32"),
        "llvm.amdgcn.ds.bpermute",
        [_raw(peer_byte_addr), _raw(val_i32)],
        [],
        [],
    )


def _bperm_f32(x: fx.Float32, peer_byte_addr: fx.Uint32) -> fx.Float32:
    xb = llvm.bitcast(_ty("i32"), _raw(x))
    return fx.Float32(llvm.bitcast(_ty("f32"), _bperm_i32(xb, peer_byte_addr)))


def _sload_f_pair(ws_ptr, of_ptr, dw_off):
    """Load 16 FP16 scales + 16 FP16 offsets via four FlyDSL 0.5.5 `count=4` scalar loads."""
    off = _uniform_i32(dw_off)
    off4 = _uniform_i32(off + fx.Int32(4))
    wlo = fx.rocdl.s_buffer_load(ws_ptr, off, count=4)
    whi = fx.rocdl.s_buffer_load(ws_ptr, off4, count=4)
    olo = fx.rocdl.s_buffer_load(of_ptr, off, count=4)
    ohi = fx.rocdl.s_buffer_load(of_ptr, off4, count=4)
    ws8 = (
        fx.Int32(wlo[0]),
        fx.Int32(wlo[1]),
        fx.Int32(wlo[2]),
        fx.Int32(wlo[3]),
        fx.Int32(whi[0]),
        fx.Int32(whi[1]),
        fx.Int32(whi[2]),
        fx.Int32(whi[3]),
    )
    of8 = (
        fx.Int32(olo[0]),
        fx.Int32(olo[1]),
        fx.Int32(olo[2]),
        fx.Int32(olo[3]),
        fx.Int32(ohi[0]),
        fx.Int32(ohi[1]),
        fx.Int32(ohi[2]),
        fx.Int32(ohi[3]),
    )
    return ws8, of8


def _wmma_iu8_wx(w_a, x_b, acc):
    """A/B-swapped GFX11 `iu8` WMMA (16x16x16): unsigned A=W u8, signed B=X i8."""
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), w_a, x_b, acc, sign_a=False, sign_b=True, clamp=False
    )


def _unpack_2words(w0, w1, mask_s=None):
    """Two packed u4 words -> `v4i32` of 16 u8 codes (K ascending)."""
    mask = mask_s if mask_s is not None else fx.Uint32(0x0F0F0F0F)
    u0, u1 = fx.Uint32(w0), fx.Uint32(w1)
    out = llvm.mlir_undef(_vec(4, "i32"))
    out = llvm.insertelement(out, _raw(u0 & mask), _raw(fx.Int32(0)))
    out = llvm.insertelement(out, _raw((u0 >> fx.Uint32(4)) & mask), _raw(fx.Int32(1)))
    out = llvm.insertelement(out, _raw(u1 & mask), _raw(fx.Int32(2)))
    out = llvm.insertelement(out, _raw((u1 >> fx.Uint32(4)) & mask), _raw(fx.Int32(3)))
    return out


def _zeros_v8_i32():
    return llvm.mlir_constant(
        ir.DenseElementsAttr.get_splat(
            _vec(8, "i32"), ir.IntegerAttr.get(_ty("i32"), 0)
        )
    )


def _select_f16_from_word(word_i32, odd) -> fx.Float32:
    pair = llvm.bitcast(_vec(2, "f16"), _raw(word_i32))
    return _f32(llvm.select(odd, _at(pair, 1), _at(pair, 0)))


def _swiglu_bf16_from_bf16(g_bf_raw, u_bf_raw, single_round: bool):
    """Exact BF16 SiLU(gate) * up matching `fuse_mlp_flydsl` & `int4_rdna3`."""
    g_f = fx.Float32(llvm.fpext(_ty("f32"), g_bf_raw))
    u_f = fx.Float32(llvm.fpext(_ty("f32"), u_bf_raw))
    neg_g = fx.Float32(0.0) - g_f
    denom = fx.Float32(1.0) + fx.Float32(llvm.intr_exp(_raw(neg_g)))
    silu = g_f / denom
    if single_round:
        h_bf = llvm.fptrunc(_ty("bf16"), _raw(silu * u_f))
    else:
        silu_bf = llvm.fptrunc(_ty("bf16"), _raw(silu))
        silu_f = fx.Float32(llvm.fpext(_ty("f32"), silu_bf))
        h_bf = llvm.fptrunc(_ty("bf16"), _raw(silu_f * u_f))
    return h_bf, fx.Float32(llvm.fpext(_ty("f32"), h_bf))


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


def _rmem_set(rmem, idx: int, val) -> None:
    rmem[idx] = val


def _load_v4_list(rmem, offset: int, count: int):
    return [_load_v4(rmem, offset + i * 4) for i in range_constexpr(count)]


def _stream(t: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(t.device))


def _extra_smem_bytes(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(int(lds_cap_kb), 48) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _strix_seg_parts(n: int) -> int:
    """Exact `int4_rdna3.w4a8()` mid-M (`M <= 256`) FP32 segment count."""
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
) -> None:
    """Pointer-only FlyDSL compile/launch."""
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
# Fast Auxiliary Kernels: `sk4_reduce`, `reduce_row_peaks`, `peak_act_quant`
# ---------------------------------------------------------------------------


def _get_sk4_reduce_launcher() -> Callable:
    """Exact 4-segment FP32 -> BF16 split-K reducer (`(((p0+p1)+p2)+p3)*xs`)."""
    key = ("strix_midm_iu8_sk4_reduce",)
    if key in _builders:
        return _builders[key][0]

    @flyc.kernel(name="strix_midm_iu8_sk4_reduce", known_block_size=[256, 1, 1])
    def _kernel(
        partials: fx.Tensor,
        xs: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        u32 = fx.Uint32
        p_rsrc = _buf_rsrc(partials)
        xs_base = _base(xs)
        y_rsrc = _buf_rsrc(y)

        n_u = u32(_raw(n))
        m_u = u32(_raw(m))
        n4 = n_u >> u32(2)
        total_v4 = m_u * n4
        idx = u32(fx.block_idx.x) * u32(256) + u32(fx.thread_idx.x)
        if idx < total_v4:
            row = idx // n4
            col4 = idx - row * n4
            plane_b = m_u * n_u * u32(4)
            voff = (row * n4 + col4) * u32(16)
            p0 = _buf_load_v4f(p_rsrc, voff, fx.Int32(0), 0)
            p1 = _buf_load_v4f(p_rsrc, voff, _uniform_u32(plane_b), 0)
            p2 = _buf_load_v4f(p_rsrc, voff, _uniform_u32(plane_b * u32(2)), 0)
            p3 = _buf_load_v4f(p_rsrc, voff, _uniform_u32(plane_b * u32(3)), 0)
            xs_v = fx.Float32(_load(_gep(xs_base, row * u32(4)), _ty("f32"), 4))
            out_bf4 = llvm.mlir_undef(_vec(4, "bf16"))
            for c in range_constexpr(4):
                s01 = fx.Float32(_at(p0, c)) + fx.Float32(_at(p1, c))
                s012 = s01 + fx.Float32(_at(p2, c))
                s0123 = s012 + fx.Float32(_at(p3, c))
                bf = llvm.fptrunc(_ty("bf16"), _raw(s0123 * xs_v))
                out_bf4 = llvm.insertelement(out_bf4, bf, _raw(fx.Int32(c)))
            out_v2 = llvm.bitcast(_vec(2, "i32"), out_bf4)
            _buf_store_v2(out_v2, y_rsrc, (row * n4 + col4) * u32(8), fx.Int32(0))

    @flyc.jit
    def _launch(
        partials: fx.Tensor,
        xs: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(partials, xs, y, m, n).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def strix_midm_iu8_sk4_reduce(
    partials: torch.Tensor, xs: torch.Tensor
) -> torch.Tensor:
    _, m, n = partials.shape
    y = torch.empty((m, n), dtype=torch.bfloat16, device=partials.device)
    if m == 0:
        return y
    launch = _get_sk4_reduce_launcher()
    grid_x = (m * (n // 4) + 255) // 256
    _run_compiled(
        ("strix_midm_iu8_sk4_reduce", partials.device),
        launch,
        (partials, xs, y),
        (fx.Int32(m), fx.Int32(n), fx.Int32(grid_x), _stream(partials)),
    )
    return y


def _get_reduce_peaks_launcher() -> Callable:
    """Zero-LDS wave32 bperm reduction of `[M, T]` tile peaks -> `[M, 1]`."""
    key = ("strix_midm_iu8_reduce_row_peaks",)
    if key in _builders:
        return _builders[key][0]

    @flyc.kernel(name="strix_midm_iu8_reduce_row_peaks", known_block_size=[32, 1, 1])
    def _kernel(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        m: fx.Int32,
        tiles: fx.Int32,
    ):
        u32 = fx.Uint32
        tp_base = _base(tile_peaks)
        rp_base = _base(row_peaks)
        row = u32(fx.block_idx.x)
        lane = u32(fx.thread_idx.x)
        tiles_u = u32(_raw(tiles))
        row_off = row * tiles_u * u32(4)

        pk = fx.Float32(0.0)
        idx = lane
        while idx < tiles_u:
            v = fx.Float32(_load(_gep(tp_base, row_off + idx * u32(4)), _ty("f32"), 4))
            pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(v)))
            idx = idx + u32(32)

        for mask in range_constexpr(5):
            sh = 1 << mask
            peer = (lane ^ u32(sh)) << u32(2)
            pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(_bperm_f32(pk, peer))))

        if lane == u32(0):
            llvm.store(_raw(pk), _gep(rp_base, row * u32(4)), alignment=4)

    @flyc.jit
    def _launch(
        tile_peaks: fx.Tensor,
        row_peaks: fx.Tensor,
        m: fx.Int32,
        tiles: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(tile_peaks, row_peaks, m, tiles).launch(
            grid=(m, 1, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def strix_midm_iu8_reduce_row_peaks(tile_peaks: torch.Tensor) -> torch.Tensor:
    m, tiles = tile_peaks.shape
    row_peaks = torch.empty((m, 1), dtype=torch.float32, device=tile_peaks.device)
    if m == 0:
        return row_peaks
    launch = _get_reduce_peaks_launcher()
    _run_compiled(
        ("strix_midm_iu8_reduce_row_peaks", tile_peaks.device),
        launch,
        (tile_peaks, row_peaks),
        (fx.Int32(m), fx.Int32(tiles), _stream(tile_peaks)),
    )
    return row_peaks


def _get_peak_act_quant_launcher(half_n: int, groups_per_wg: int = 13) -> Callable:
    """Burst-prefetched scalar-peak exact INT8 quantizer (`0`-shuffle peak)."""
    key = ("strix_midm_iu8_peak_act_quant", half_n, groups_per_wg)
    if key in _builders:
        return _builders[key][0]

    assert half_n % GROUP == 0
    groups = half_n // GROUP
    kname = f"strix_midm_iu8_peak_quant_k{half_n}_g{groups_per_wg}"

    @flyc.kernel(name=kname, known_block_size=[32, 1, 1])
    def _kernel(
        h_out: fx.Tensor,
        row_peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        m: fx.Int32,
        chunks: fx.Int32,
    ):
        u32 = fx.Uint32
        h_rsrc = _buf_rsrc(h_out)
        rp_base = _base(row_peaks)
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_base = _base(sx)

        pid = u32(fx.block_idx.x)
        chunks_u = u32(_raw(chunks))
        row = _uniform_u32(pid // chunks_u)
        chunk = _uniform_u32(pid - row * chunks_u)
        lane = u32(fx.thread_idx.x)

        peak_f = fx.Float32(_load(_gep(rp_base, row * u32(4)), _ty("f32"), 4))
        scale = fx.Float32(
            llvm.intr_maxnum(
                _raw(peak_f / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24))
            )
        )
        scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
        if (chunk == u32(0)) & (lane == u32(0)):
            llvm.store(_raw(scale), _gep(xs_base, row * u32(4)), alignment=4)

        g0 = chunk * u32(groups_per_wg)
        row_h_b = row * u32(half_n * 2)
        row_q_b = row * u32(half_n)
        lane_h = lane * u32(16)
        lane_q = lane * u32(8)

        def quant_one(g_idx: fx.Uint32, v4_bf):
            bf8 = llvm.bitcast(_vec(8, "bf16"), v4_bf)
            q_lo = fx.Uint32(0)
            q_hi = fx.Uint32(0)
            g_sum = fx.Int32(0)
            for e in range_constexpr(8):
                vf = fx.Float32(llvm.fpext(_ty("f32"), _at(bf8, e)))
                qf = fx.Float32(llvm.intr_rint(_raw(vf / scale)))
                qf = fx.Float32(llvm.intr_minnum(_raw(qf), _raw(fx.Float32(127.0))))
                qf = fx.Float32(llvm.intr_maxnum(_raw(qf), _raw(fx.Float32(-127.0))))
                qi = fx.Int32(llvm.fptosi(_ty("i32"), _raw(qf)))
                g_sum = g_sum + qi
                qb = fx.Uint32(_raw(qi)) & fx.Uint32(0xFF)
                if const_expr(e < 4):
                    q_lo = q_lo | (qb << fx.Uint32(e * 8))
                else:
                    q_hi = q_hi | (qb << fx.Uint32((e - 4) * 8))

            v2_q = llvm.mlir_undef(_vec(2, "i32"))
            v2_q = llvm.insertelement(v2_q, _raw(q_lo), _raw(fx.Int32(0)))
            v2_q = llvm.insertelement(v2_q, _raw(q_hi), _raw(fx.Int32(1)))
            _buf_store_v2(
                v2_q, qx_rsrc, lane_q, _uniform_u32(row_q_b + g_idx * u32(GROUP))
            )

            s_acc = g_sum
            for mask in range_constexpr(5):
                sh = 1 << mask
                peer = (lane ^ u32(sh)) << u32(2)
                s_acc = s_acc + fx.Int32(_bperm_i32(_raw(s_acc), peer))
            if lane == u32(0):
                llvm.store(
                    _raw(s_acc),
                    _gep(sx_base, (row * u32(groups) + g_idx) * u32(4)),
                    alignment=4,
                )

        if g0 < u32(groups):
            cur = _buf_load_v4(
                h_rsrc, lane_h, _uniform_u32(row_h_b + g0 * u32(GROUP * 2)), 0
            )
            g_last_h = u32(groups - 1)
            for gi in range_constexpr(groups_per_wg):
                g_cur = g0 + u32(gi)
                if const_expr(gi + 1 < groups_per_wg):
                    g_nxt = _min_u32(g0 + u32(gi + 1), g_last_h)
                    nxt = _buf_load_v4(
                        h_rsrc,
                        lane_h,
                        _uniform_u32(row_h_b + g_nxt * u32(GROUP * 2)),
                        0,
                    )
                if g_cur < u32(groups):
                    quant_one(g_cur, cur)
                if const_expr(gi + 1 < groups_per_wg):
                    cur = nxt

    @flyc.jit
    def _launch(
        h_out: fx.Tensor,
        row_peaks: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        m: fx.Int32,
        chunks: fx.Int32,
        grid_total: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(h_out, row_peaks, qx, xs, sx, m, chunks).launch(
            grid=(grid_total, 1, 1), block=(32, 1, 1), stream=stream
        )

    _builders[key] = (_launch, 0)
    return _launch


def _peak_quant_gpw(m: int, groups: int) -> int:
    if groups % 13 == 0:
        return 13 if m >= 48 else 6
    if groups % 6 == 0:
        return 6
    return 1


def strix_midm_iu8_peak_act_quant(
    h_out: torch.Tensor, row_peaks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, half_n = h_out.shape
    groups = half_n // GROUP
    qx = torch.empty((m, half_n), dtype=torch.int8, device=h_out.device)
    xs = torch.empty((m,), dtype=torch.float32, device=h_out.device)
    sx = torch.empty((m, groups), dtype=torch.int32, device=h_out.device)
    if m == 0:
        return qx, xs, sx
    gpw = _peak_quant_gpw(m, groups)
    chunks = (groups + gpw - 1) // gpw
    launch = _get_peak_act_quant_launcher(half_n, gpw)
    _run_compiled(
        ("strix_midm_iu8_peak_act_quant", h_out.device, half_n, gpw),
        launch,
        (h_out, row_peaks, qx, xs, sx),
        (fx.Int32(m), fx.Int32(chunks), fx.Int32(m * chunks), _stream(h_out)),
    )
    return qx, xs, sx


# ---------------------------------------------------------------------------
# Configuration Dataclasses & Mid-M Candidate Catalogs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrixMidmIu8GemmConfig:
    engine: str  # "iu8_ks_alds" | "iu8_wlds" | "iu8_reg_kw4"
    tiles_m: int
    tiles_n: int
    waves_m: int
    waves_n: int
    k_stage: int = 128
    split_k: int = 1  # 1, 2, or 4 (2/4 require seg_parts==4 -> diff_bytes==0!)
    group_n: int = 8
    w_hint: int = 0
    lds_cap_kb: int = 0
    w_depth: int = 1

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn(self) -> int:
        return 16 * self.tiles_n * self.waves_n


@dataclass(frozen=True)
class StrixMidmIu8SwiGluConfig:
    engine: str  # "iu8_ks_sw_split" | "iu8_wlds_sw"
    tiles_m: int
    tiles_n: int  # split-wave: N-tiles/wave; wlds_sw: 2*tn_pair (gate+up tiles/wave)
    waves_m: int
    waves_n: int
    k_stage: int = 128
    group_n: int = 8
    w_hint: int = 0
    lds_cap_kb: int = 0
    w_depth: int = 1

    @property
    def bm(self) -> int:
        return 16 * self.tiles_m * self.waves_m

    @property
    def bn_out(self) -> int:
        return 16 * self.tiles_n * self.waves_n // 2


GEMM_CONFIGS: dict[str, StrixMidmIu8GemmConfig] = {
    # --- BM = 64 (Primary M=64 c64/c32 & M=128): Design 1 (iu8_ks_alds) ---
    # Narrow-BN sk=1 (0 split-K reduce; 208 WGs on down/o, 272 on qkv!)
    "iu8_64x32_1x2_tm4_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 2, 64, 1, 8, 0, 0),
    "iu8_64x32_1x2_tm4_tn1_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 2, 128, 1, 8, 0, 0),
    "iu8_64x32_2x2_tm2_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 1, 2, 2, 64, 1, 8, 0, 0),
    "iu8_64x64_1x4_tm4_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 4, 64, 1, 8, 0, 0),
    "iu8_64x64_1x4_tm4_tn1_k64_h2": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 4, 64, 1, 8, 2, 0),
    "iu8_64x64_1x4_tm4_tn1_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 4, 128, 1, 8, 0, 0),
    "iu8_64x64_1x2_tm4_tn2_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 2, 64, 1, 8, 0, 0),
    "iu8_64x64_2x2_tm2_tn2_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 2, 2, 64, 1, 8, 0, 0),
    "iu8_64x64_2x2_tm2_tn2_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 2, 2, 128, 1, 8, 0, 0),
    # Wide-BN sk=1 (head & plasm 2x4 & 1x8 geometry!)
    "iu8_64x128_1x8_tm4_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 8, 64, 1, 8, 0, 0),
    "iu8_64x128_1x8_tm4_tn1_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 8, 128, 1, 8, 0, 0),
    "iu8_64x128_1x4_tm4_tn2_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 4, 64, 1, 8, 0, 0),
    "iu8_64x128_1x4_tm4_tn2_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 4, 128, 1, 8, 0, 0),
    "iu8_64x128_2x4_tm2_tn2_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 2, 4, 64, 1, 8, 0, 0),
    "iu8_64x128_2x4_tm2_tn2_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 2, 4, 128, 1, 8, 0, 0),
    # Design 2b-A: Zero-K-Barrier In-WG Exact seg_parts=4 K-Split (`iu8_reg_kw4`, 0 global partials!)
    "regkw4_64x16_1x1_tm4_tn1": StrixMidmIu8GemmConfig("iu8_reg_kw4", 4, 1, 1, 1, 64, 1, 8, 0, 0),
    "regkw4_64x32_1x1_tm4_tn2": StrixMidmIu8GemmConfig("iu8_reg_kw4", 4, 2, 1, 1, 64, 1, 8, 0, 0),
    "regkw4_64x32_1x1_tm4_tn2_h2": StrixMidmIu8GemmConfig("iu8_reg_kw4", 4, 2, 1, 1, 64, 1, 8, 2, 0),
    "regkw4_64x32_2x1_tm2_tn2": StrixMidmIu8GemmConfig("iu8_reg_kw4", 2, 2, 2, 1, 64, 1, 8, 0, 0),
    "regkw4_64x64_2x1_tm2_tn4": StrixMidmIu8GemmConfig("iu8_reg_kw4", 2, 4, 2, 1, 64, 1, 8, 0, 0),
    "regkw4_32x32_1x1_tm2_tn2": StrixMidmIu8GemmConfig("iu8_reg_kw4", 2, 2, 1, 1, 64, 1, 8, 0, 0),
    "regkw4_48x16_1x1_tm3_tn1": StrixMidmIu8GemmConfig("iu8_reg_kw4", 3, 1, 1, 1, 64, 1, 8, 0, 0),
    "regkw4_48x32_1x1_tm3_tn2": StrixMidmIu8GemmConfig("iu8_reg_kw4", 3, 2, 1, 1, 64, 1, 8, 0, 0),
    # Exact-segment split-K=2/4 (0 `total` VGPRs, 104-544 WGs, diff_bytes==0!)
    "iu8_64x128_1x4_tm4_tn2_k128_sk2": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 4, 128, 2, 8, 0, 0),
    "iu8_64x128_1x4_tm4_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 4, 128, 4, 8, 0, 0),
    "iu8_64x128_1x4_tm4_tn2_k64_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 4, 64, 4, 8, 0, 0),
    "iu8_64x64_1x4_tm4_tn1_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 1, 4, 128, 4, 8, 0, 0),
    "iu8_64x64_1x2_tm4_tn2_k128_sk2": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 2, 128, 2, 8, 0, 0),
    "iu8_64x64_1x2_tm4_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 2, 128, 4, 8, 0, 0),
    "iu8_64x64_1x2_tm4_tn2_k64_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 1, 2, 64, 4, 8, 0, 0),
    "iu8_64x128_2x4_tm2_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 2, 4, 128, 4, 8, 0, 0),
    # --- BM = 64: Design 2 (iu8_wlds, 0 inner weight-unpack VALU!) ---
    "wlds_64x32_1x2_tm4_tn1_k128": StrixMidmIu8GemmConfig("iu8_wlds", 4, 1, 1, 2, 128, 1, 8, 0, 0),
    "wlds_64x64_1x2_tm4_tn2_k64": StrixMidmIu8GemmConfig("iu8_wlds", 4, 2, 1, 2, 64, 1, 8, 0, 0),
    "wlds_64x64_1x2_tm4_tn2_k128": StrixMidmIu8GemmConfig("iu8_wlds", 4, 2, 1, 2, 128, 1, 8, 0, 0),
    "wlds_64x64_1x2_tm4_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_wlds", 4, 2, 1, 2, 128, 4, 8, 0, 0),
    "wlds_64x128_1x4_tm4_tn2_k64": StrixMidmIu8GemmConfig("iu8_wlds", 4, 2, 1, 4, 64, 1, 8, 0, 0),
    "wlds_64x128_1x4_tm4_tn2_k128": StrixMidmIu8GemmConfig("iu8_wlds", 4, 2, 1, 4, 128, 1, 8, 0, 0),
    "wlds_64x128_1x4_tm4_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_wlds", 4, 2, 1, 4, 128, 4, 8, 0, 0),
    "wlds_64x128_2x4_tm2_tn2_k64": StrixMidmIu8GemmConfig("iu8_wlds", 2, 2, 2, 4, 64, 1, 8, 0, 0),
    "wlds_64x128_2x4_tm2_tn2_k64_sk4": StrixMidmIu8GemmConfig("iu8_wlds", 2, 2, 2, 4, 64, 4, 8, 0, 0),
    "wlds_64x128_2x4_tm2_tn2_k128": StrixMidmIu8GemmConfig("iu8_wlds", 2, 2, 2, 4, 128, 1, 8, 0, 0),
    "wlds_64x128_2x4_tm2_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_wlds", 2, 2, 2, 4, 128, 4, 8, 0, 0),
    # --- BM = 32 (c4 K=7 M=32) ---
    "iu8_32x32_1x2_tm2_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 1, 1, 2, 64, 1, 8, 0, 0),
    "iu8_32x64_1x4_tm2_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 1, 1, 4, 64, 1, 8, 0, 0),
    "iu8_32x64_1x2_tm2_tn2_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 1, 2, 64, 1, 8, 0, 0),
    "iu8_32x64_1x2_tm2_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 1, 2, 128, 4, 8, 0, 0),
    "iu8_32x128_1x4_tm2_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 2, 2, 1, 4, 128, 4, 8, 0, 0),
    "wlds_32x64_1x2_tm2_tn2_k128": StrixMidmIu8GemmConfig("iu8_wlds", 2, 2, 1, 2, 128, 1, 8, 0, 0),
    "wlds_32x64_1x2_tm2_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_wlds", 2, 2, 1, 2, 128, 4, 8, 0, 0),
    # --- BM = 48 (M=48 & M=96, 0 padding waste!) ---
    "iu8_48x64_1x4_tm3_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 1, 1, 4, 64, 1, 8, 0, 0),
    "iu8_48x64_1x2_tm3_tn2_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 2, 1, 2, 64, 1, 8, 0, 0),
    "iu8_48x128_1x8_tm3_tn1_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 1, 1, 8, 64, 1, 8, 0, 0),
    "iu8_48x128_1x8_tm3_tn1_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 1, 1, 8, 128, 1, 8, 0, 0),
    "iu8_48x128_1x4_tm3_tn2_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 2, 1, 4, 128, 1, 8, 0, 0),
    "iu8_48x128_1x4_tm3_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 2, 1, 4, 128, 4, 8, 0, 0),
    "wlds_48x64_1x2_tm3_tn2_k128": StrixMidmIu8GemmConfig("iu8_wlds", 3, 2, 1, 2, 128, 1, 8, 0, 0),
    # --- BM = 96 & BM = 128 (M=96 & M=128 c64 K=1 / c32 K=3) ---
    "iu8_96x128_2x4_tm3_tn2_k64": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 2, 2, 4, 64, 1, 8, 0, 0),
    "iu8_96x128_2x4_tm3_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 3, 2, 2, 4, 128, 4, 8, 0, 0),
    "iu8_128x128_2x4_tm4_tn2_k128": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 2, 4, 128, 1, 8, 0, 0),
    "iu8_128x128_2x4_tm4_tn2_k128_sk2": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 2, 4, 128, 2, 8, 0, 0),
    "iu8_128x128_2x4_tm4_tn2_k128_sk4": StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 2, 2, 4, 128, 4, 8, 0, 0),
    "wlds_128x128_2x4_tm4_tn2_k128": StrixMidmIu8GemmConfig("iu8_wlds", 4, 2, 2, 4, 128, 1, 8, 0, 0),
}

SWIGLU_CONFIGS: dict[str, StrixMidmIu8SwiGluConfig] = {
    # --- BM = 64 (Primary M=64 c64/c32 & M=128): Design 1 (iu8_ks_sw_split) ---
    "iu8_sw_64x64_1x4_tm4_tn2_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 2, 1, 4, 64, 8, 0, 0),
    "iu8_sw_64x64_1x4_tm4_tn2_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 2, 1, 4, 128, 8, 0, 0),
    "iu8_sw_64x64_1x4_tm4_tn2_k128_h2": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 2, 1, 4, 128, 8, 2, 0),
    "iu8_sw_64x32_1x4_tm4_tn1_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 1, 1, 4, 64, 8, 0, 0),
    "iu8_sw_64x32_1x4_tm4_tn1_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 1, 1, 4, 128, 8, 0, 0),
    "iu8_sw_64x32_1x4_tm4_tn1_k128_h2": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 1, 1, 4, 128, 8, 2, 0),
    "iu8_sw_64x64_1x8_tm4_tn1_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 1, 1, 8, 64, 8, 0, 0),
    "iu8_sw_64x64_1x8_tm4_tn1_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 1, 1, 8, 128, 8, 0, 0),
    "iu8_sw_64x64_1x8_tm4_tn1_k128_h2": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 1, 1, 8, 128, 8, 2, 0),
    "iu8_sw_64x64_2x4_tm2_tn2_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 2, 2, 2, 4, 64, 8, 0, 0),
    "iu8_sw_64x64_2x4_tm2_tn2_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 2, 2, 2, 4, 128, 8, 0, 0),
    # --- BM = 64: Design 2 (iu8_wlds_sw, in-register SwiGLU!) ---
    "wlds_sw_64x64_1x4_tm4_tp1_k64": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 4, 2, 1, 4, 64, 8, 0, 0),
    "wlds_sw_64x64_1x4_tm4_tp1_k128": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 4, 2, 1, 4, 128, 8, 0, 0),
    "wlds_sw_64x64_1x4_tm4_tp1_k128_h2": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 4, 2, 1, 4, 128, 8, 2, 0),
    "wlds_sw_64x64_2x4_tm2_tp1_k64": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 2, 2, 2, 4, 64, 8, 0, 0),
    "wlds_sw_64x64_2x4_tm2_tp1_k128": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 2, 2, 2, 4, 128, 8, 0, 0),
    "wlds_sw_64x32_1x2_tm4_tp1_k128": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 4, 2, 1, 2, 128, 8, 0, 0),
    # --- BM = 32 (c4 K=7 M=32) ---
    "iu8_sw_32x64_1x4_tm2_tn2_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 2, 2, 1, 4, 64, 8, 0, 0),
    "iu8_sw_32x32_1x4_tm2_tn1_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 2, 1, 1, 4, 64, 8, 0, 0),
    "wlds_sw_32x64_1x4_tm2_tp1_k128": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 2, 2, 1, 4, 128, 8, 0, 0),
    # --- BM = 48 (M=48 & M=96) ---
    "iu8_sw_48x64_1x4_tm3_tn2_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 3, 2, 1, 4, 64, 8, 0, 0),
    "iu8_sw_48x32_1x4_tm3_tn1_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 3, 1, 1, 4, 64, 8, 0, 0),
    "iu8_sw_48x32_1x4_tm3_tn1_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 3, 1, 1, 4, 128, 8, 0, 0),
    "iu8_sw_48x64_1x8_tm3_tn1_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 3, 1, 1, 8, 64, 8, 0, 0),
    "iu8_sw_48x64_1x8_tm3_tn1_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 3, 1, 1, 8, 128, 8, 0, 0),
    "wlds_sw_48x64_1x4_tm3_tp1_k128": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 3, 2, 1, 4, 128, 8, 0, 0),
    # --- BM = 96 & BM = 128 ---
    "iu8_sw_96x64_2x4_tm3_tn2_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 3, 2, 2, 4, 64, 8, 0, 0),
    "iu8_sw_96x64_2x4_tm3_tn2_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 3, 2, 2, 4, 128, 8, 0, 0),
    "wlds_sw_96x64_2x4_tm3_tp1_k128": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 3, 2, 2, 4, 128, 8, 0, 0),
    "iu8_sw_128x64_2x4_tm4_tn2_k64": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 2, 2, 4, 64, 8, 0, 0),
    "iu8_sw_128x64_2x4_tm4_tn2_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 2, 2, 4, 128, 8, 0, 0),
    "iu8_sw_128x64_2x8_tm4_tn1_k128": StrixMidmIu8SwiGluConfig("iu8_ks_sw_split", 4, 1, 2, 8, 128, 8, 0, 0),
    "wlds_sw_128x64_2x4_tm4_tp1_k128": StrixMidmIu8SwiGluConfig("iu8_wlds_sw", 4, 2, 2, 4, 128, 8, 0, 0),
}


# ---------------------------------------------------------------------------
# Design 1A: Sub-Stage DB A-LDS `iu8` GEMM (`split_k in {1, 2, 4}`)
# ---------------------------------------------------------------------------


def _get_iu8_ks_w4a8_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    split_k: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
    w_depth: int = 1,
) -> tuple[Callable, int]:
    key = (
        "strix_midm_iu8_ks_w4a8",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
        split_k,
        group_n,
        seg_parts,
        w_hint,
        w_depth,
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert w_depth in (1, 2, 4)
    # With no activation staging each wave reads its own rows through L0.
    direct = k_stage == 0
    if direct:
        k_stage = 64
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4) or (tiles_m in (5, 7) and tiles_n == 1)
    assert tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n in (2, 4, 8)
    assert seg_parts in (1, 4)
    assert split_k in (1, 2, 4)
    if split_k > 1:
        assert seg_parts == 4 and (k // GROUP) >= 4

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    short_sk, extra_sk = divmod(groups, 4)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    K16_PER_STAGE = k_stage // 16
    K16_SHIFT = 2 if k_stage == 64 else 3
    ROW_SHIFT = 6 if k_stage == 64 else 7
    B32_PER_STAGE = k_stage // 32
    STAGES_PER_G = GROUP // k_stage

    SLOT_BYTES = BM * k_stage
    A_LDS_BYTES = 0 if direct else 2 * SLOT_BYTES
    EP_LDS_BYTES = WAVES * (1024 if split_k > 1 else 512)
    TOTAL_IN_LDS = (split_k == 1) and (seg_parts > 1) and (CELLS >= 64)
    TOT_LDS_BYTES = (WAVES * CELLS * 128) if TOTAL_IN_LDS else 0
    if TOTAL_IN_LDS:
        assert EP_LDS_BYTES <= A_LDS_BYTES
    LDS_BYTES = max(A_LDS_BYTES + TOT_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"LDS={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    depth_tag = f"_d{w_depth}" if w_depth > 1 else ""
    if direct:
        depth_tag += "_reg"
    kname = (
        f"strix_m2_iu8ks{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_sk{split_k}_gn{group_n}_s{seg_parts}_h{w_hint}{depth_tag}{bar_tag}{mut_tag}"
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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        out_rsrc = _buf_rsrc(out)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        last_row = m_u - u32(1)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))
        n_tiles16 = n_u >> u32(4)

        pid = u32(fx.block_idx.x)
        grp_sz = bm_tot * u32(group_n)
        grp_id = pid // grp_sz
        rem = pid - grp_id * grp_sz
        first_n = grp_id * u32(group_n)
        gn_eff = _min_u32(u32(group_n), bn_tot - first_n)
        blk_m = _uniform_u32(rem // gn_eff)
        blk_n = _uniform_u32(first_n + (rem - blk_m * gn_eff))

        tid = u32(fx.thread_idx.x)
        wave = _uniform_u32(tid >> u32(5))
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = arith.cmpi(arith.CmpIPredicate.ne, _raw(half), _raw(u32(0)))

        wm = _uniform_u32(wave // u32(waves_n))
        wn = _uniform_u32(wave - wm * u32(waves_n))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)

        w_soffs, f_dws, tile_oks, out_tiles = [], [], [], []
        for j in range_constexpr(tiles_n):
            raw_t16 = (blk_n * u32(waves_n) + wn) * u32(tiles_n) + u32(j)
            tile_oks.append(raw_t16 < n_tiles16)
            t16 = _min_u32(raw_t16, n_tiles16 - u32(1))
            out_tiles.append(t16)
            strip32 = t16 >> u32(1)
            sub16 = t16 & u32(1)
            w_soffs.append(_uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256)))
            f_dws.append(_uniform_i32(strip32 * u32(groups * 16) + sub16 * u32(8)))

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        a_k16 = tid & u32(K16_PER_STAGE - 1)
        a_r0 = tid >> u32(K16_SHIFT)
        ROWS_PER_STEP = THREADS // K16_PER_STAGE
        A_STEPS = (BM + ROWS_PER_STEP - 1) // ROWS_PER_STEP
        EXACT_A = (A_STEPS * ROWS_PER_STEP) == BM

        a_row_g_offs = []
        a_lds_wr_offs = []
        a_step_valid = []
        for ri in range_constexpr(A_STEPS):
            rl = a_r0 + u32(ri * ROWS_PER_STEP)
            rl_c = rl if EXACT_A else _min_u32(rl, u32(BM - 1))
            a_step_valid.append(
                None if (EXACT_A or ri < A_STEPS - 1) else (rl < u32(BM))
            )
            a_row_g_offs.append(
                _min_u32(row0_wg + rl_c, last_row) * u32(k) + a_k16 * u32(16)
            )
            if const_expr(k_stage == 64):
                sw_w = (rl_c >> u32(1)) & u32(3)
            else:
                sw_w = rl_c & u32(7)
            a_lds_wr_offs.append((rl_c << u32(ROW_SHIFT)) + ((a_k16 ^ sw_w) << u32(4)))

        a_rd_row_bases = [
            ((wm * u32(BM_WAVE) + u32(r * 16) + sub) << u32(ROW_SHIFT))
            for r in range_constexpr(tiles_m)
        ]
        if const_expr(k_stage == 64):
            a_rd_swiz = ((wm * u32(BM_WAVE) + sub) >> u32(1)) & u32(3)
        else:
            a_rd_swiz = (wm * u32(BM_WAVE) + sub) & u32(7)

        mask_s = _uniform_u32(u32(0x0F0F0F0F))

        def fetch_a_stage(g_u: fx.Uint32, s_const: int):
            if direct:
                return []
            g_off = _uniform_u32(g_u * u32(GROUP) + u32(s_const * k_stage))
            return [
                _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                for ri in range_constexpr(A_STEPS)
            ]

        def stage_a_stage(vecs, slot: int):
            if direct:
                return
            s_b = slot * SLOT_BYTES
            for ri in range_constexpr(A_STEPS):
                woff = a_lds_wr_offs[ri] + u32(s_b)
                if a_step_valid[ri] is None:
                    llvm.store(vecs[ri], _gep(lds_ptr, woff), alignment=16)
                else:
                    if a_step_valid[ri]:
                        llvm.store(vecs[ri], _gep(lds_ptr, woff), alignment=16)

        def load_a_k16(g_u, stage: int, r: int, k16_loc: int):
            if direct:
                row = _min_u32(row0_wave + u32(r * 16) + sub, last_row)
                x_off = g_u * u32(GROUP) + u32(stage * k_stage + k16_loc * 16)
                return _buf_load_v4(qx_rsrc, row * u32(k), _uniform_u32(x_off))
            slot = stage & 1
            s_b = slot * SLOT_BYTES
            col_sw = (a_rd_swiz ^ u32(k16_loc)) << u32(4)
            return _load(
                _gep(lds_ptr, a_rd_row_bases[r] + col_sw + u32(s_b)),
                _vec(4, "i32"),
                16,
            )

        def fetch_w(g_u: fx.Uint32, b32: int):
            w_st = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_st, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_f(g_u: fx.Uint32):
            g_dw = fx.Int32(_raw(g_u)) * fx.Int32(16)
            ws_l, of_l = [], []
            for j in range_constexpr(tiles_n):
                wv, ov = _sload_f_pair(ws_ptr, of_ptr, f_dws[j] + g_dw)
                ws_l.append(wv)
                of_l.append(ov)
            return ws_l, of_l

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(
            CELLS if (split_k == 1 and seg_parts > 1 and not TOTAL_IN_LDS) else 1,
            fx.Float32,
        )
        w_buf = fx.make_rmem_tensor(w_depth * tiles_n * 4, fx.Int32)
        tot_wave_base = (
            u32(A_LDS_BYTES) + wave * u32(CELLS * 128) + lane * u32(4)
            if TOTAL_IN_LDS
            else u32(0)
        )

        def run_k_range(g_beg: fx.Uint32, g_cnt: fx.Int32):
            g_cnt_u = u32(_raw(g_cnt))
            g_last = g_beg + g_cnt_u - u32(1)
            a0 = fetch_a_stage(g_beg, 0)
            for d in range_constexpr(w_depth):
                _save_v4_list(w_buf, d * tiles_n * 4, fetch_w(g_beg, d))
            stage_a_stage(a0, 0)
            _lds_barrier(_strip_barrier or direct)

            for step in range(g_cnt):
                g_u = g_beg + u32(_raw(step))
                g_nxt = _min_u32(g_u + u32(1), g_last)
                ws_cur, of_cur = None, None
                sx_cur = None
                acc = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]

                for s_idx in range_constexpr(STAGES_PER_G):
                    slot_cur = s_idx & 1
                    slot_nxt = slot_cur ^ 1
                    g_pf = g_u if (s_idx + 1 < STAGES_PER_G) else g_nxt
                    s_pf = (s_idx + 1) if (s_idx + 1 < STAGES_PER_G) else 0
                    a_nxt_regs = fetch_a_stage(g_pf, s_pf)

                    for b32_loc in range_constexpr(B32_PER_STAGE):
                        b32 = s_idx * B32_PER_STAGE + b32_loc
                        slot = (b32 % w_depth) * tiles_n * 4
                        w_cur = _load_v4_list(w_buf, slot, tiles_n)
                        pf = b32 + w_depth
                        w_nxt = fetch_w(g_u if const_expr(pf < 8) else g_nxt, pf % 8)
                        _save_v4_list(w_buf, slot, w_nxt)
                        if const_expr(b32 == 8 - w_depth):
                            ws_cur, of_cur = fetch_f(g_u)
                            sx_cur = [
                                _buf_load_i32(
                                    sx_rsrc,
                                    sx_voffs[r],
                                    _uniform_u32(g_u * u32(4)),
                                    0,
                                )
                                for r in range_constexpr(tiles_m)
                            ]
                        if const_expr(not direct):
                            fx.rocdl.sched_barrier(0)

                        for t in range_constexpr(2):
                            a_ts = [
                                load_a_k16(g_u, s_idx, r, b32_loc * 2 + t)
                                for r in range_constexpr(tiles_m)
                            ]
                            for j in range_constexpr(tiles_n):
                                w_u8 = _unpack_2words(
                                    _at(w_cur[j], 2 * t),
                                    _at(w_cur[j], 2 * t + 1),
                                    mask_s,
                                )
                                for r in range_constexpr(tiles_m):
                                    acc[r][j] = _wmma_iu8_wx(w_u8, a_ts[r], acc[r][j])
                        if const_expr(not direct):
                            fx.rocdl.sched_barrier(0)

                    stage_a_stage(a_nxt_regs, slot_nxt)
                    _lds_barrier(_strip_barrier or direct)

                sx_f = [
                    fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                    for r in range_constexpr(tiles_m)
                ]
                for j in range_constexpr(tiles_n):
                    ws_j, of_j = ws_cur[j], of_cur[j]
                    for v in range_constexpr(8):
                        w_sc = _select_f16_from_word(ws_j[v], odd)
                        z_of = _select_f16_from_word(of_j[v], odd)
                        for r in range_constexpr(tiles_m):
                            cell = (r * tiles_n + j) * 8 + v
                            dot_f = fx.Float32(
                                llvm.sitofp(_ty("f32"), _at(acc[r][j], v))
                            )
                            _rmem_set(
                                part,
                                cell,
                                _fma(
                                    w_sc,
                                    _fma(z_of, sx_f[r], dot_f),
                                    fx.Float32(part[cell]),
                                ),
                            )

                if const_expr(split_k == 1 and len(ends) > 1):
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            if const_expr(TOTAL_IN_LDS):
                                llvm.store(
                                    _raw(fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_wave_base + u32(cell * 128)),
                                    alignment=4,
                                )
                            else:
                                _rmem_set(total, cell, fx.Float32(part[cell]))
                            _rmem_set(part, cell, fx.Float32(0.0))
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                if const_expr(TOTAL_IN_LDS):
                                    t_addr = _gep(
                                        lds_ptr, tot_wave_base + u32(cell * 128)
                                    )
                                    prev_t = fx.Float32(_load(t_addr, _ty("f32"), 4))
                                    llvm.store(
                                        _raw(prev_t + fx.Float32(part[cell])),
                                        t_addr,
                                        alignment=4,
                                    )
                                else:
                                    _rmem_set(
                                        total,
                                        cell,
                                        fx.Float32(total[cell])
                                        + fx.Float32(part[cell]),
                                    )
                                _rmem_set(part, cell, fx.Float32(0.0))

        def store_partial_f32(seg_slot: fx.Uint32):
            wave_ep_base = wave * u32(1024)
            ep_r0 = lane >> u32(2)
            ep_c4 = lane & u32(3)
            row_stride_f32_b = n_u * u32(4)
            slot_soff = _uniform_u32(seg_slot * m_u * row_stride_f32_b)

            for rm in range_constexpr(tiles_m):
                for j in range_constexpr(tiles_n):
                    tile_lds = wave_ep_base + sub * u32(64)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        col_t = u32(2 * v) + half
                        llvm.store(
                            _raw(fx.Float32(part[cell])),
                            _gep(lds_ptr, tile_lds + col_t * u32(4)),
                            alignment=4,
                        )
                    fx.rocdl.sched_barrier(0)
                    for p in range_constexpr(2):
                        ep_row = ep_r0 + u32(p * 8)
                        out_row = row0_wave + u32(rm * 16) + ep_row
                        v4_f = _load(
                            _gep(
                                lds_ptr,
                                wave_ep_base + ep_row * u32(64) + ep_c4 * u32(16),
                            ),
                            _vec(4, "i32"),
                            16,
                        )
                        if (out_row < m_u) & tile_oks[j]:
                            col_b = (out_tiles[j] * u32(16) + ep_c4 * u32(4)) * u32(4)
                            _buf_store_v4(
                                v4_f,
                                out_rsrc,
                                out_row * row_stride_f32_b + col_b,
                                slot_soff,
                            )

        if const_expr(split_k == 1):
            part.fill(0.0)
            total.fill(0.0)
            g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
            run_k_range(u32(0), fx.Int32(g_eff))

            res_arr = total if seg_parts > 1 else part
            wave_ep_base = wave * u32(512)
            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            row_stride_b = n_u * u32(2)

            for rm in range_constexpr(tiles_m):
                row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
                xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
                out_row = row0_wave + u32(rm * 16) + ep_row
                for j in range_constexpr(tiles_n):
                    tile_lds = wave_ep_base + sub * u32(32)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        if const_expr(TOTAL_IN_LDS):
                            val_f = fx.Float32(
                                _load(
                                    _gep(lds_ptr, tot_wave_base + u32(cell * 128)),
                                    _ty("f32"),
                                    4,
                                )
                            )
                        else:
                            val_f = fx.Float32(res_arr[cell])
                        y_bf = llvm.fptrunc(_ty("bf16"), _raw(val_f * xs_v))
                        col_t = u32(2 * v) + half
                        llvm.store(
                            y_bf, _gep(lds_ptr, tile_lds + col_t * u32(2)), alignment=2
                        )
                    fx.rocdl.sched_barrier(0)
                    v4_bf = _load(
                        _gep(
                            lds_ptr,
                            wave_ep_base + ep_row * u32(32) + ep_hc * u32(16),
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    if (out_row < m_u) & tile_oks[j]:
                        col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                        _buf_store_v4(
                            v4_bf, out_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                        )
        elif const_expr(split_k == 4):
            sk_id = _uniform_u32(u32(fx.block_idx.y))
            part.fill(0.0)
            g_beg = sk_id * u32(short_sk) + _min_u32(sk_id, u32(extra_sk))
            extra_flag = u32(llvm.zext(_ty("i32"), _raw(sk_id < u32(extra_sk))))
            g_cnt_u = u32(short_sk) + extra_flag
            if const_expr(drop_k_mut):
                g_cnt_u = g_cnt_u - u32(llvm.zext(_ty("i32"), _raw(sk_id == u32(3))))
            run_k_range(g_beg, fx.Int32(_raw(g_cnt_u)))
            store_partial_f32(sk_id)
        else:
            # split_k == 2: each split computes 2 exact segments sequentially (0 `total` VGPRs!)
            sk_id = _uniform_u32(u32(fx.block_idx.y))
            for seg_loc in range_constexpr(2):
                seg_idx = sk_id * u32(2) + u32(seg_loc)
                part.fill(0.0)
                g_beg = seg_idx * u32(short_sk) + _min_u32(seg_idx, u32(extra_sk))
                extra_flag = u32(llvm.zext(_ty("i32"), _raw(seg_idx < u32(extra_sk))))
                g_cnt_u = u32(short_sk) + extra_flag
                if const_expr(drop_k_mut):
                    g_cnt_u = g_cnt_u - u32(
                        llvm.zext(_ty("i32"), _raw(seg_idx == u32(3)))
                    )
                run_k_range(g_beg, fx.Int32(_raw(g_cnt_u)))
                store_partial_f32(seg_idx)
                if const_expr(seg_loc == 0):
                    _lds_barrier(_strip_barrier)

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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, out, m, n, blocks_m, blocks_n).launch(
            grid=(grid_total, split_k, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 1B: Sub-Stage DB A-LDS `iu8` Split-Wave Fused SwiGLU (`BN_OUT in {32,64,96,128}`)
# ---------------------------------------------------------------------------


def _get_iu8_ks_swiglu_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    w_hint: int,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
    w_depth: int = 1,
) -> tuple[Callable, int]:
    key = (
        "strix_midm_iu8_ks_swiglu",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
        group_n,
        w_hint,
        bool(single_round),
        w_depth,
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert w_depth in (1, 2, 4)
    # With no activation staging each wave reads its own rows through L0.
    direct = k_stage == 0
    if direct:
        k_stage = 64
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4) or (tiles_m in (5, 7) and tiles_n == 1)
    assert tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n in (4, 8)

    groups = k // GROUP
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    BN_OUT = 16 * tiles_n * (waves_n // 2)  # 32 or 64
    assert BN_OUT in (32, 64, 96, 128)
    CELLS = tiles_m * tiles_n * 8

    K16_PER_STAGE = k_stage // 16
    K16_SHIFT = 2 if k_stage == 64 else 3
    ROW_SHIFT = 6 if k_stage == 64 else 7
    B32_PER_STAGE = k_stage // 32
    STAGES_PER_G = GROUP // k_stage

    CHUNK_ROWS = 16 * waves_m
    SLOT_BYTES = BM * k_stage
    A_LDS_BYTES = 0 if direct else 2 * SLOT_BYTES
    EP_LDS_BYTES = CHUNK_ROWS * BN_OUT * 4
    LDS_BYTES = max(A_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"LDS={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    sr_tag = "_sr1" if single_round else "_sr0"
    depth_tag = f"_d{w_depth}" if w_depth > 1 else ""
    if direct:
        depth_tag += "_reg"
    kname = (
        f"strix_m2_iu8swks{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_h{w_hint}{sr_tag}{depth_tag}{bar_tag}{mut_tag}"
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
        half_n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        h_rsrc = _buf_rsrc(h_out)
        tp_base = _base(tile_peaks)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        last_row = m_u - u32(1)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))
        half_n_u = u32(_raw(half_n))
        half_tiles16 = half_n_u >> u32(4)

        pid = u32(fx.block_idx.x)
        grp_sz = bm_tot * u32(group_n)
        grp_id = pid // grp_sz
        rem = pid - grp_id * grp_sz
        first_n = grp_id * u32(group_n)
        gn_eff = _min_u32(u32(group_n), bn_tot - first_n)
        blk_m = _uniform_u32(rem // gn_eff)
        blk_n = _uniform_u32(first_n + (rem - blk_m * gn_eff))

        tid = u32(fx.thread_idx.x)
        wave = _uniform_u32(tid >> u32(5))
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = arith.cmpi(arith.CmpIPredicate.ne, _raw(half), _raw(u32(0)))

        wm = _uniform_u32(wave // u32(waves_n))
        wn = _uniform_u32(wave - wm * u32(waves_n))
        HALF_WN = waves_n // 2
        WN_SHIFT = 1 if HALF_WN == 2 else 2
        is_up_w = _uniform_u32(wn >> u32(WN_SHIFT))
        wn_local = _uniform_u32(wn & u32(HALF_WN - 1))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)

        w_soffs, f_dws = [], []
        out_t16_per_blk = tiles_n * (waves_n // 2)
        for j in range_constexpr(tiles_n):
            out_t16 = _min_u32(
                blk_n * u32(out_t16_per_blk) + wn_local * u32(tiles_n) + u32(j),
                half_tiles16 - u32(1),
            )
            full_t16 = out_t16 + is_up_w * half_tiles16
            strip32 = full_t16 >> u32(1)
            sub16 = full_t16 & u32(1)
            w_soffs.append(_uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256)))
            f_dws.append(_uniform_i32(strip32 * u32(groups * 16) + sub16 * u32(8)))

        voff16 = sub * u32(16)
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        a_k16 = tid & u32(K16_PER_STAGE - 1)
        a_r0 = tid >> u32(K16_SHIFT)
        ROWS_PER_STEP = THREADS // K16_PER_STAGE
        A_STEPS = (BM + ROWS_PER_STEP - 1) // ROWS_PER_STEP
        EXACT_A = (A_STEPS * ROWS_PER_STEP) == BM

        a_row_g_offs = []
        a_lds_wr_offs = []
        a_step_valid = []
        for ri in range_constexpr(A_STEPS):
            rl = a_r0 + u32(ri * ROWS_PER_STEP)
            rl_c = rl if EXACT_A else _min_u32(rl, u32(BM - 1))
            a_step_valid.append(
                None if (EXACT_A or ri < A_STEPS - 1) else (rl < u32(BM))
            )
            a_row_g_offs.append(
                _min_u32(row0_wg + rl_c, last_row) * u32(k) + a_k16 * u32(16)
            )
            if const_expr(k_stage == 64):
                sw_w = (rl_c >> u32(1)) & u32(3)
            else:
                sw_w = rl_c & u32(7)
            a_lds_wr_offs.append((rl_c << u32(ROW_SHIFT)) + ((a_k16 ^ sw_w) << u32(4)))

        a_rd_row_bases = [
            ((wm * u32(BM_WAVE) + u32(r * 16) + sub) << u32(ROW_SHIFT))
            for r in range_constexpr(tiles_m)
        ]
        if const_expr(k_stage == 64):
            a_rd_swiz = ((wm * u32(BM_WAVE) + sub) >> u32(1)) & u32(3)
        else:
            a_rd_swiz = (wm * u32(BM_WAVE) + sub) & u32(7)

        mask_s = _uniform_u32(u32(0x0F0F0F0F))

        def fetch_a_stage(g_u: fx.Uint32, s_const: int):
            if direct:
                return []
            g_off = _uniform_u32(g_u * u32(GROUP) + u32(s_const * k_stage))
            return [
                _buf_load_v4(qx_rsrc, a_row_g_offs[ri], g_off, 0)
                for ri in range_constexpr(A_STEPS)
            ]

        def stage_a_stage(vecs, slot: int):
            if direct:
                return
            s_b = slot * SLOT_BYTES
            for ri in range_constexpr(A_STEPS):
                woff = a_lds_wr_offs[ri] + u32(s_b)
                if a_step_valid[ri] is None:
                    llvm.store(vecs[ri], _gep(lds_ptr, woff), alignment=16)
                else:
                    if a_step_valid[ri]:
                        llvm.store(vecs[ri], _gep(lds_ptr, woff), alignment=16)

        def load_a_k16(g_u, stage: int, r: int, k16_loc: int):
            if direct:
                row = _min_u32(row0_wave + u32(r * 16) + sub, last_row)
                x_off = g_u * u32(GROUP) + u32(stage * k_stage + k16_loc * 16)
                return _buf_load_v4(qx_rsrc, row * u32(k), _uniform_u32(x_off))
            slot = stage & 1
            s_b = slot * SLOT_BYTES
            col_sw = (a_rd_swiz ^ u32(k16_loc)) << u32(4)
            return _load(
                _gep(lds_ptr, a_rd_row_bases[r] + col_sw + u32(s_b)),
                _vec(4, "i32"),
                16,
            )

        def fetch_w(g_u: fx.Uint32, b32: int):
            w_st = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_st, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_f(g_u: fx.Uint32):
            g_dw = fx.Int32(_raw(g_u)) * fx.Int32(16)
            ws_l, of_l = [], []
            for j in range_constexpr(tiles_n):
                wv, ov = _sload_f_pair(ws_ptr, of_ptr, f_dws[j] + g_dw)
                ws_l.append(wv)
                of_l.append(ov)
            return ws_l, of_l

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0.0)
        w_buf = fx.make_rmem_tensor(w_depth * tiles_n * 4, fx.Int32)
        g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
        g_last = u32(g_eff - 1)

        a0 = fetch_a_stage(u32(0), 0)
        for d in range_constexpr(w_depth):
            _save_v4_list(w_buf, d * tiles_n * 4, fetch_w(u32(0), d))
        stage_a_stage(a0, 0)
        _lds_barrier(_strip_barrier or direct)

        for step in range(g_eff):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            ws_cur, of_cur = None, None
            sx_cur = None
            acc = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]

            for s_idx in range_constexpr(STAGES_PER_G):
                slot_cur = s_idx & 1
                slot_nxt = slot_cur ^ 1
                g_pf = g_u if (s_idx + 1 < STAGES_PER_G) else g_nxt
                s_pf = (s_idx + 1) if (s_idx + 1 < STAGES_PER_G) else 0
                a_nxt_regs = fetch_a_stage(g_pf, s_pf)

                for b32_loc in range_constexpr(B32_PER_STAGE):
                    b32 = s_idx * B32_PER_STAGE + b32_loc
                    slot = (b32 % w_depth) * tiles_n * 4
                    w_cur = _load_v4_list(w_buf, slot, tiles_n)
                    pf = b32 + w_depth
                    w_nxt = fetch_w(g_u if const_expr(pf < 8) else g_nxt, pf % 8)
                    _save_v4_list(w_buf, slot, w_nxt)
                    if const_expr(b32 == 8 - w_depth):
                        ws_cur, of_cur = fetch_f(g_u)
                        sx_cur = [
                            _buf_load_i32(
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    if const_expr(not direct):
                        fx.rocdl.sched_barrier(0)

                    for t in range_constexpr(2):
                        a_ts = [
                            load_a_k16(g_u, s_idx, r, b32_loc * 2 + t)
                            for r in range_constexpr(tiles_m)
                        ]
                        for j in range_constexpr(tiles_n):
                            w_u8 = _unpack_2words(
                                _at(w_cur[j], 2 * t),
                                _at(w_cur[j], 2 * t + 1),
                                mask_s,
                            )
                            for r in range_constexpr(tiles_m):
                                acc[r][j] = _wmma_iu8_wx(w_u8, a_ts[r], acc[r][j])
                    if const_expr(not direct):
                        fx.rocdl.sched_barrier(0)

                stage_a_stage(a_nxt_regs, slot_nxt)
                _lds_barrier(_strip_barrier or direct)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            g_dw_cur = fx.Int32(_raw(g_u)) * fx.Int32(16)
            for j in range_constexpr(tiles_n):
                if const_expr(tiles_n <= 2):
                    ws_j, of_j = ws_cur[j], of_cur[j]
                else:
                    ws_j, of_j = _sload_f_pair(ws_ptr, of_ptr, f_dws[j] + g_dw_cur)
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_j[v], odd)
                    z_of = _select_f16_from_word(of_j[v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc[r][j], v)))
                        _rmem_set(
                            part,
                            cell,
                            _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            ),
                        )

        # Row-Chunked Zero-Extra-LDS Split-Wave SwiGLU Epilogue (`BN_OUT in {32,64,96,128}`)
        gu_half_b = u32(CHUNK_ROWS * BN_OUT * 2)
        my_gu_base = is_up_w * gu_half_b
        my_col_base = wn_local * u32(16 * tiles_n)
        row_lds_stride = u32(BN_OUT * 2)
        h_stride_b = half_n_u * u32(2)

        for rm in range_constexpr(tiles_m):
            c_row_wr = wm * u32(16) + sub
            row_g_wr = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_g_wr * u32(4)), _ty("f32"), 4))
            row_lds_b = my_gu_base + c_row_wr * row_lds_stride
            for j in range_constexpr(tiles_n):
                for v in range_constexpr(8):
                    cell = (rm * tiles_n + j) * 8 + v
                    y_bf = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(part[cell]) * xs_v)
                    )
                    col_c = my_col_base + u32(j * 16 + 2 * v) + half
                    llvm.store(
                        y_bf, _gep(lds_ptr, row_lds_b + col_c * u32(2)), alignment=2
                    )

            _lds_barrier(_strip_barrier)

            if const_expr(BN_OUT in (32, 96)):
                CHUNKS_PER_T = BN_OUT // 32
                c_grp = tid & u32(3)
                r_tid = tid >> u32(2)
                if r_tid < u32(CHUNK_ROWS):
                    wm_ep = r_tid >> u32(4)
                    sub_ep = r_tid & u32(15)
                    row_g = row0_wg + wm_ep * u32(BM_WAVE) + u32(rm * 16) + sub_ep
                    g_off = r_tid * row_lds_stride + c_grp * u32(CHUNKS_PER_T * 16)
                    u_off = gu_half_b + g_off
                    pk = fx.Float32(0.0)
                    col_g_base = blk_n * u32(BN_OUT) + c_grp * u32(CHUNKS_PER_T * 8)
                    for ch in range_constexpr(CHUNKS_PER_T):
                        g_v4 = _load(
                            _gep(lds_ptr, g_off + u32(ch * 16)), _vec(4, "i32"), 16
                        )
                        u_v4 = _load(
                            _gep(lds_ptr, u_off + u32(ch * 16)), _vec(4, "i32"), 16
                        )
                        g_bf8 = llvm.bitcast(_vec(8, "bf16"), g_v4)
                        u_bf8 = llvm.bitcast(_vec(8, "bf16"), u_v4)
                        out_bf8 = llvm.mlir_undef(_vec(8, "bf16"))
                        col_c = col_g_base + u32(ch * 8)
                        col_ok = col_c < half_n_u
                        for e in range_constexpr(8):
                            h_bf, h_f = _swiglu_bf16_from_bf16(
                                _at(g_bf8, e), _at(u_bf8, e), single_round
                            )
                            out_bf8 = llvm.insertelement(
                                out_bf8, h_bf, _raw(fx.Int32(e))
                            )
                            ah = fx.Float32(llvm.intr_fabs(_raw(h_f)))
                            ah = fx.Float32(
                                llvm.select(
                                    _raw(col_ok), _raw(ah), _raw(fx.Float32(0.0))
                                )
                            )
                            pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(ah)))
                        out_v4 = llvm.bitcast(_vec(4, "i32"), out_bf8)
                        if (row_g < m_u) & col_ok:
                            _buf_store_v4(
                                out_v4,
                                h_rsrc,
                                row_g * h_stride_b + col_c * u32(2),
                                fx.Int32(0),
                            )
                    pk = fx.Float32(
                        llvm.intr_maxnum(
                            _raw(pk), _raw(_bperm_f32(pk, (lane ^ u32(1)) << u32(2)))
                        )
                    )
                    pk = fx.Float32(
                        llvm.intr_maxnum(
                            _raw(pk), _raw(_bperm_f32(pk, (lane ^ u32(2)) << u32(2)))
                        )
                    )
                    if (c_grp == u32(0)) & (row_g < m_u):
                        llvm.store(
                            _raw(pk),
                            _gep(tp_base, (row_g * bn_tot + blk_n) * u32(4)),
                            alignment=4,
                        )
            else:
                CHUNKS_PER_T = BN_OUT // 64
                c_grp = tid & u32(7)
                r_tid = tid >> u32(3)
                if r_tid < u32(CHUNK_ROWS):
                    wm_ep = r_tid >> u32(4)
                    sub_ep = r_tid & u32(15)
                    row_g = row0_wg + wm_ep * u32(BM_WAVE) + u32(rm * 16) + sub_ep
                    g_off = r_tid * row_lds_stride + c_grp * u32(CHUNKS_PER_T * 16)
                    u_off = gu_half_b + g_off
                    pk = fx.Float32(0.0)
                    col_g_base = blk_n * u32(BN_OUT) + c_grp * u32(CHUNKS_PER_T * 8)
                    for ch in range_constexpr(CHUNKS_PER_T):
                        g_v4 = _load(
                            _gep(lds_ptr, g_off + u32(ch * 16)), _vec(4, "i32"), 16
                        )
                        u_v4 = _load(
                            _gep(lds_ptr, u_off + u32(ch * 16)), _vec(4, "i32"), 16
                        )
                        g_bf8 = llvm.bitcast(_vec(8, "bf16"), g_v4)
                        u_bf8 = llvm.bitcast(_vec(8, "bf16"), u_v4)
                        out_bf8 = llvm.mlir_undef(_vec(8, "bf16"))
                        col_c = col_g_base + u32(ch * 8)
                        col_ok = col_c < half_n_u
                        for e in range_constexpr(8):
                            h_bf, h_f = _swiglu_bf16_from_bf16(
                                _at(g_bf8, e), _at(u_bf8, e), single_round
                            )
                            out_bf8 = llvm.insertelement(
                                out_bf8, h_bf, _raw(fx.Int32(e))
                            )
                            ah = fx.Float32(llvm.intr_fabs(_raw(h_f)))
                            ah = fx.Float32(
                                llvm.select(
                                    _raw(col_ok), _raw(ah), _raw(fx.Float32(0.0))
                                )
                            )
                            pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(ah)))
                        out_v4 = llvm.bitcast(_vec(4, "i32"), out_bf8)
                        if (row_g < m_u) & col_ok:
                            _buf_store_v4(
                                out_v4,
                                h_rsrc,
                                row_g * h_stride_b + col_c * u32(2),
                                fx.Int32(0),
                            )
                    pk = fx.Float32(
                        llvm.intr_maxnum(
                            _raw(pk), _raw(_bperm_f32(pk, (lane ^ u32(1)) << u32(2)))
                        )
                    )
                    pk = fx.Float32(
                        llvm.intr_maxnum(
                            _raw(pk), _raw(_bperm_f32(pk, (lane ^ u32(2)) << u32(2)))
                        )
                    )
                    pk = fx.Float32(
                        llvm.intr_maxnum(
                            _raw(pk), _raw(_bperm_f32(pk, (lane ^ u32(4)) << u32(2)))
                        )
                    )
                    if (c_grp == u32(0)) & (row_g < m_u):
                        llvm.store(
                            _raw(pk),
                            _gep(tp_base, (row_g * bn_tot + blk_n) * u32(4)),
                            alignment=4,
                        )

            if const_expr(rm + 1 < tiles_m):
                _lds_barrier(_strip_barrier)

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
        half_n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, half_n, blocks_m, blocks_n
        ).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 2A: Ping-Pong DB Unpacked W-in-LDS `iu8` GEMM (`split_k in {1, 2, 4}`)
# ---------------------------------------------------------------------------


def _get_iu8_wlds_w4a8_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    split_k: int,
    group_n: int,
    seg_parts: int,
    w_hint: int,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    key = (
        "strix_midm_iu8_wlds_w4a8",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
        split_k,
        group_n,
        seg_parts,
        w_hint,
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4) and tiles_n in (1, 2)
    assert waves_m in (1, 2, 4) and waves_n in (2, 4, 8)
    assert seg_parts in (1, 4)
    assert split_k in (1, 2, 4)
    if split_k > 1:
        assert seg_parts == 4 and (k // GROUP) >= 4

    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    short_sk, extra_sk = divmod(groups, 4)
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    TOTAL_TILES = waves_n * tiles_n
    CELLS = tiles_m * tiles_n * 8

    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    N_K16 = K_BLK32 * 2
    B_UNITS = K_BLK32 * TOTAL_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    PANEL_BYTES = 512
    STAGE_BYTES = B_UNITS * PANEL_BYTES
    W_LDS_BYTES = 2 * STAGE_BYTES
    EP_LDS_BYTES = WAVES * (1024 if split_k > 1 else 512)
    TOTAL_IN_LDS = (split_k == 1) and (seg_parts > 1) and (CELLS >= 64)
    TOT_LDS_BYTES = (WAVES * CELLS * 128) if TOTAL_IN_LDS else 0
    if TOTAL_IN_LDS:
        assert EP_LDS_BYTES <= W_LDS_BYTES
    LDS_BYTES = max(W_LDS_BYTES + TOT_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"W-LDS={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_m2_wlds{k_stage}_k{k}_tm{tiles_m}_tn{tiles_n}_w{waves_m}x{waves_n}"
        f"_sk{split_k}_gn{group_n}_s{seg_parts}_h{w_hint}{bar_tag}{mut_tag}"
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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        out_rsrc = _buf_rsrc(out)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        last_row = m_u - u32(1)
        max_tiles16 = n_u >> u32(4)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))

        pid = u32(fx.block_idx.x)
        grp_sz = bm_tot * u32(group_n)
        grp_id = pid // grp_sz
        rem = pid - grp_id * grp_sz
        first_n = grp_id * u32(group_n)
        gn_eff = _min_u32(u32(group_n), bn_tot - first_n)
        blk_m = _uniform_u32(rem // gn_eff)
        blk_n = _uniform_u32(first_n + (rem - blk_m * gn_eff))

        tid = u32(fx.thread_idx.x)
        wave = _uniform_u32(tid >> u32(5))
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = arith.cmpi(arith.CmpIPredicate.ne, _raw(half), _raw(u32(0)))

        wm = _uniform_u32(wave // u32(waves_n))
        wn = _uniform_u32(wave - wm * u32(waves_n))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)

        x_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(k)
            for r in range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        f_dws, tile_oks, out_tiles = [], [], []
        for j in range_constexpr(tiles_n):
            raw_t16 = (blk_n * u32(waves_n) + wn) * u32(tiles_n) + u32(j)
            tile_oks.append(raw_t16 < max_tiles16)
            t16 = _min_u32(raw_t16, max_tiles16 - u32(1))
            out_tiles.append(t16)
            strip32 = t16 >> u32(1)
            sub16 = t16 & u32(1)
            f_dws.append(_uniform_i32(strip32 * u32(groups * 16) + sub16 * u32(8)))

        w_voff = sub * u32(16) + half * u32(8)
        w_unit_soffs = []
        w_lds_panel_offs = []
        for c in range_constexpr(B_PER_WAVE):
            u = wave + u32(c * WAVES)
            k32_u = u // u32(TOTAL_TILES)
            t_loc = u - k32_u * u32(TOTAL_TILES)
            t16 = _min_u32(blk_n * u32(TOTAL_TILES) + t_loc, max_tiles16 - u32(1))
            strip32 = t16 >> u32(1)
            sub16 = t16 & u32(1)
            w_unit_soffs.append(
                _uniform_u32(
                    strip32 * u32(16 * k) + sub16 * u32(256) + k32_u * u32(512)
                )
            )
            w_lds_panel_offs.append(_uniform_u32(u * u32(PANEL_BYTES)))

        w_rd_voffs = [
            (wn * u32(tiles_n) + u32(j)) * u32(PANEL_BYTES) + sub * u32(16)
            for j in range_constexpr(tiles_n)
        ]

        mask_s = _uniform_u32(u32(0x0F0F0F0F))
        hold = fx.make_rmem_tensor(B_PER_WAVE * 2, fx.Int32)

        def wfetch_all(g_u, s_idx: int):
            stage_soff = _uniform_u32(g_u * u32(4096) + u32(s_idx * K_BLK32 * 512))
            for c in range_constexpr(B_PER_WAVE):
                v2 = _buf_load_v2(
                    qw_rsrc, w_voff, _uniform_u32(w_unit_soffs[c] + stage_soff), w_hint
                )
                _rmem_set(hold, c * 2 + 0, fx.Int32(_at(v2, 0)))
                _rmem_set(hold, c * 2 + 1, fx.Int32(_at(v2, 1)))

        def wstore(slot: int):
            buf_b = u32(slot * STAGE_BYTES)
            l16 = lane * u32(16)
            for c in range_constexpr(B_PER_WAVE):
                unp = _unpack_2words(
                    _raw(fx.Int32(hold[c * 2 + 0])),
                    _raw(fx.Int32(hold[c * 2 + 1])),
                    mask_s,
                )
                llvm.store(
                    unp, _gep(lds_ptr, buf_b + w_lds_panel_offs[c] + l16), alignment=16
                )

        def load_x_k16(g_u, k_byte: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(k_byte))
            return [
                _buf_load_v4(qx_rsrc, x_voffs[r], soff, 0)
                for r in range_constexpr(tiles_m)
            ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(
            CELLS if (split_k == 1 and seg_parts > 1 and not TOTAL_IN_LDS) else 1,
            fx.Float32,
        )
        tot_wave_base = (
            u32(W_LDS_BYTES) + wave * u32(CELLS * 128) + lane * u32(4)
            if TOTAL_IN_LDS
            else u32(0)
        )

        def run_k_range(g_beg: fx.Uint32, g_cnt: fx.Int32):
            g_cnt_u = u32(_raw(g_cnt))
            g_last = g_beg + g_cnt_u - u32(1)
            wfetch_all(g_beg, 0)
            wstore(0)
            _lds_barrier(_strip_barrier)
            wfetch_all(g_beg, 1)

            for step in range(g_cnt):
                g_u = g_beg + u32(_raw(step))
                g_nxt = _min_u32(g_u + u32(1), g_last)
                acc = [
                    [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                    for _ in range_constexpr(tiles_m)
                ]

                for s_idx in range_constexpr(STAGES_PER_G):
                    slot_cur = s_idx & 1
                    slot_nxt = slot_cur ^ 1
                    k_base_b = s_idx * k_stage
                    if const_expr(s_idx + 2 < STAGES_PER_G):
                        g_pf, s_pf = g_u, s_idx + 2
                    else:
                        g_pf, s_pf = g_nxt, (s_idx + 2) - STAGES_PER_G

                    rx_cur = load_x_k16(g_u, k_base_b)
                    wstore(slot_nxt)
                    fx.rocdl.sched_barrier(0)
                    wfetch_all(g_pf, s_pf)

                    for k16_i in range_constexpr(N_K16):
                        k32 = k16_i // 2
                        k16 = k16_i % 2
                        p_off = u32(slot_cur * STAGE_BYTES) + u32(
                            k32 * TOTAL_TILES * PANEL_BYTES + k16 * 256
                        )
                        if const_expr(k16_i + 1 < N_K16):
                            rx_nxt = load_x_k16(g_u, k_base_b + (k16_i + 1) * 16)
                        elif const_expr(s_idx == STAGES_PER_G - 1):
                            sx_cur = [
                                _buf_load_i32(
                                    sx_rsrc,
                                    sx_voffs[r],
                                    _uniform_u32(g_u * u32(4)),
                                    0,
                                )
                                for r in range_constexpr(tiles_m)
                            ]
                        fx.rocdl.sched_barrier(0)

                        for j in range_constexpr(tiles_n):
                            bw = _load(
                                _gep(lds_ptr, p_off + w_rd_voffs[j]),
                                _vec(4, "i32"),
                                16,
                            )
                            for r in range_constexpr(tiles_m):
                                acc[r][j] = _wmma_iu8_wx(bw, rx_cur[r], acc[r][j])
                        if const_expr(k16_i + 1 < N_K16):
                            rx_cur = rx_nxt
                        fx.rocdl.sched_barrier(0)

                    _lds_barrier(_strip_barrier)

                sx_f = [
                    fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                    for r in range_constexpr(tiles_m)
                ]
                g_dw_cur = fx.Int32(_raw(g_u)) * fx.Int32(16)
                for j in range_constexpr(tiles_n):
                    ws_j, of_j = _sload_f_pair(ws_ptr, of_ptr, f_dws[j] + g_dw_cur)
                    for v in range_constexpr(8):
                        w_sc = _select_f16_from_word(ws_j[v], odd)
                        z_of = _select_f16_from_word(of_j[v], odd)
                        for r in range_constexpr(tiles_m):
                            cell = (r * tiles_n + j) * 8 + v
                            dot_f = fx.Float32(
                                llvm.sitofp(_ty("f32"), _at(acc[r][j], v))
                            )
                            _rmem_set(
                                part,
                                cell,
                                _fma(
                                    w_sc,
                                    _fma(z_of, sx_f[r], dot_f),
                                    fx.Float32(part[cell]),
                                ),
                            )

                if const_expr(split_k == 1 and len(ends) > 1):
                    if g_u == u32(ends[0]):
                        for cell in range_constexpr(CELLS):
                            if const_expr(TOTAL_IN_LDS):
                                llvm.store(
                                    _raw(fx.Float32(part[cell])),
                                    _gep(lds_ptr, tot_wave_base + u32(cell * 128)),
                                    alignment=4,
                                )
                            else:
                                _rmem_set(total, cell, fx.Float32(part[cell]))
                            _rmem_set(part, cell, fx.Float32(0.0))
                    else:
                        is_end = g_u == u32(ends[1])
                        for e_i in range_constexpr(2, len(ends)):
                            is_end = is_end | (g_u == u32(ends[e_i]))
                        if is_end:
                            for cell in range_constexpr(CELLS):
                                if const_expr(TOTAL_IN_LDS):
                                    t_addr = _gep(
                                        lds_ptr, tot_wave_base + u32(cell * 128)
                                    )
                                    prev_t = fx.Float32(_load(t_addr, _ty("f32"), 4))
                                    llvm.store(
                                        _raw(prev_t + fx.Float32(part[cell])),
                                        t_addr,
                                        alignment=4,
                                    )
                                else:
                                    _rmem_set(
                                        total,
                                        cell,
                                        fx.Float32(total[cell])
                                        + fx.Float32(part[cell]),
                                    )
                                _rmem_set(part, cell, fx.Float32(0.0))

        def store_partial_f32(seg_slot: fx.Uint32):
            wave_ep_base = wave * u32(1024)
            ep_r0 = lane >> u32(2)
            ep_c4 = lane & u32(3)
            row_stride_f32_b = n_u * u32(4)
            slot_soff = _uniform_u32(seg_slot * m_u * row_stride_f32_b)

            for rm in range_constexpr(tiles_m):
                for j in range_constexpr(tiles_n):
                    tile_lds = wave_ep_base + sub * u32(64)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        col_t = u32(2 * v) + half
                        llvm.store(
                            _raw(fx.Float32(part[cell])),
                            _gep(lds_ptr, tile_lds + col_t * u32(4)),
                            alignment=4,
                        )
                    fx.rocdl.sched_barrier(0)
                    for p in range_constexpr(2):
                        ep_row = ep_r0 + u32(p * 8)
                        out_row = row0_wave + u32(rm * 16) + ep_row
                        v4_f = _load(
                            _gep(
                                lds_ptr,
                                wave_ep_base + ep_row * u32(64) + ep_c4 * u32(16),
                            ),
                            _vec(4, "i32"),
                            16,
                        )
                        if (out_row < m_u) & tile_oks[j]:
                            col_b = (out_tiles[j] * u32(16) + ep_c4 * u32(4)) * u32(4)
                            _buf_store_v4(
                                v4_f,
                                out_rsrc,
                                out_row * row_stride_f32_b + col_b,
                                slot_soff,
                            )

        if const_expr(split_k == 1):
            part.fill(0.0)
            total.fill(0.0)
            g_eff = groups - 1 if (drop_k_mut and groups > 1) else groups
            run_k_range(u32(0), fx.Int32(g_eff))

            res_arr = total if seg_parts > 1 else part
            wave_ep_base = wave * u32(512)
            ep_row = lane >> u32(1)
            ep_hc = lane & u32(1)
            row_stride_b = n_u * u32(2)

            for rm in range_constexpr(tiles_m):
                row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
                xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
                out_row = row0_wave + u32(rm * 16) + ep_row
                for j in range_constexpr(tiles_n):
                    tile_lds = wave_ep_base + sub * u32(32)
                    for v in range_constexpr(8):
                        cell = (rm * tiles_n + j) * 8 + v
                        if const_expr(TOTAL_IN_LDS):
                            val_f = fx.Float32(
                                _load(
                                    _gep(lds_ptr, tot_wave_base + u32(cell * 128)),
                                    _ty("f32"),
                                    4,
                                )
                            )
                        else:
                            val_f = fx.Float32(res_arr[cell])
                        y_bf = llvm.fptrunc(_ty("bf16"), _raw(val_f * xs_v))
                        col_t = u32(2 * v) + half
                        llvm.store(
                            y_bf, _gep(lds_ptr, tile_lds + col_t * u32(2)), alignment=2
                        )
                    fx.rocdl.sched_barrier(0)
                    v4_bf = _load(
                        _gep(
                            lds_ptr,
                            wave_ep_base + ep_row * u32(32) + ep_hc * u32(16),
                        ),
                        _vec(4, "i32"),
                        16,
                    )
                    if (out_row < m_u) & tile_oks[j]:
                        col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                        _buf_store_v4(
                            v4_bf, out_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                        )
        elif const_expr(split_k == 4):
            sk_id = _uniform_u32(u32(fx.block_idx.y))
            part.fill(0.0)
            g_beg = sk_id * u32(short_sk) + _min_u32(sk_id, u32(extra_sk))
            extra_flag = u32(llvm.zext(_ty("i32"), _raw(sk_id < u32(extra_sk))))
            g_cnt_u = u32(short_sk) + extra_flag
            if const_expr(drop_k_mut):
                g_cnt_u = g_cnt_u - u32(llvm.zext(_ty("i32"), _raw(sk_id == u32(3))))
            run_k_range(g_beg, fx.Int32(_raw(g_cnt_u)))
            store_partial_f32(sk_id)
        else:
            sk_id = _uniform_u32(u32(fx.block_idx.y))
            for seg_loc in range_constexpr(2):
                seg_idx = sk_id * u32(2) + u32(seg_loc)
                part.fill(0.0)
                g_beg = seg_idx * u32(short_sk) + _min_u32(seg_idx, u32(extra_sk))
                extra_flag = u32(llvm.zext(_ty("i32"), _raw(seg_idx < u32(extra_sk))))
                g_cnt_u = u32(short_sk) + extra_flag
                if const_expr(drop_k_mut):
                    g_cnt_u = g_cnt_u - u32(
                        llvm.zext(_ty("i32"), _raw(seg_idx == u32(3)))
                    )
                run_k_range(g_beg, fx.Int32(_raw(g_cnt_u)))
                store_partial_f32(seg_idx)
                if const_expr(seg_loc == 0):
                    _lds_barrier(_strip_barrier)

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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, out, m, n, blocks_m, blocks_n).launch(
            grid=(grid_total, split_k, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 2B: Ping-Pong DB Unpacked W-in-LDS `iu8` In-Register Fused SwiGLU
# ---------------------------------------------------------------------------


def _get_iu8_wlds_swiglu_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    waves_n: int,
    k_stage: int,
    group_n: int,
    w_hint: int,
    single_round: bool,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    key = (
        "strix_midm_iu8_wlds_swiglu",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        waves_n,
        k_stage,
        group_n,
        w_hint,
        bool(single_round),
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and k >= GROUP
    assert k_stage in (64, 128)
    assert tiles_m in (2, 3, 4) and tiles_n in (2, 4)
    assert waves_m in (1, 2, 4) and waves_n in (2, 4)

    groups = k // GROUP
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    TN_PAIR = tiles_n // 2
    OUT_TILES = waves_n * TN_PAIR
    TOTAL_TILES = OUT_TILES * 2
    CELLS = tiles_m * tiles_n * 8

    STAGES_PER_G = GROUP // k_stage
    K_BLK32 = k_stage // 32
    N_K16 = K_BLK32 * 2
    B_UNITS = K_BLK32 * TOTAL_TILES
    assert B_UNITS % WAVES == 0
    B_PER_WAVE = B_UNITS // WAVES
    PANEL_BYTES = 512
    STAGE_BYTES = B_UNITS * PANEL_BYTES
    W_LDS_BYTES = 2 * STAGE_BYTES
    EP_PEAK_OFF = WAVES * 512
    EP_LDS_BYTES = EP_PEAK_OFF + BM * waves_n * 4
    LDS_BYTES = max(W_LDS_BYTES, EP_LDS_BYTES)
    assert LDS_BYTES <= 48 * 1024, f"W-LDS-SW={LDS_BYTES} exceeds 48 KiB Strix cap"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    sr_tag = "_sr1" if single_round else "_sr0"
    kname = (
        f"strix_m2_wldssw{k_stage}_k{k}_tm{tiles_m}_tp{TN_PAIR}_w{waves_m}x{waves_n}"
        f"_gn{group_n}_h{w_hint}{sr_tag}{bar_tag}{mut_tag}"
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
        half_n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        h_rsrc = _buf_rsrc(h_out)
        tp_base = _base(tile_peaks)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        last_row = m_u - u32(1)
        half_n_u = u32(_raw(half_n))
        half_tiles16 = half_n_u >> u32(4)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))

        pid = u32(fx.block_idx.x)
        grp_sz = bm_tot * u32(group_n)
        grp_id = pid // grp_sz
        rem = pid - grp_id * grp_sz
        first_n = grp_id * u32(group_n)
        gn_eff = _min_u32(u32(group_n), bn_tot - first_n)
        blk_m = _uniform_u32(rem // gn_eff)
        blk_n = _uniform_u32(first_n + (rem - blk_m * gn_eff))

        tid = u32(fx.thread_idx.x)
        wave = _uniform_u32(tid >> u32(5))
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = arith.cmpi(arith.CmpIPredicate.ne, _raw(half), _raw(u32(0)))

        wm = _uniform_u32(wave // u32(waves_n))
        wn = _uniform_u32(wave - wm * u32(waves_n))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)

        x_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(k)
            for r in range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        f_dws_g, f_dws_u, tile_oks, out_tiles = [], [], [], []
        for j in range_constexpr(TN_PAIR):
            raw_ot = (blk_n * u32(waves_n) + wn) * u32(TN_PAIR) + u32(j)
            tile_oks.append(raw_ot < half_tiles16)
            ot = _min_u32(raw_ot, half_tiles16 - u32(1))
            out_tiles.append(ot)
            gt = ot
            ut = ot + half_tiles16
            f_dws_g.append(
                _uniform_i32((gt >> u32(1)) * u32(groups * 16) + (gt & u32(1)) * u32(8))
            )
            f_dws_u.append(
                _uniform_i32((ut >> u32(1)) * u32(groups * 16) + (ut & u32(1)) * u32(8))
            )

        w_voff = sub * u32(16) + half * u32(8)
        w_unit_soffs = []
        w_lds_panel_offs = []
        for c in range_constexpr(B_PER_WAVE):
            u = wave + u32(c * WAVES)
            k32_u = u // u32(TOTAL_TILES)
            t_loc = u - k32_u * u32(TOTAL_TILES)
            out_loc = t_loc >> u32(1)
            is_up_u = t_loc & u32(1)
            ot = _min_u32(blk_n * u32(OUT_TILES) + out_loc, half_tiles16 - u32(1))
            t16 = ot + is_up_u * half_tiles16
            strip32 = t16 >> u32(1)
            sub16 = t16 & u32(1)
            w_unit_soffs.append(
                _uniform_u32(
                    strip32 * u32(16 * k) + sub16 * u32(256) + k32_u * u32(512)
                )
            )
            w_lds_panel_offs.append(_uniform_u32(u * u32(PANEL_BYTES)))

        w_rd_g_voffs = [
            ((wn * u32(TN_PAIR) + u32(j)) * u32(2) + u32(0)) * u32(PANEL_BYTES)
            + sub * u32(16)
            for j in range_constexpr(TN_PAIR)
        ]
        w_rd_u_voffs = [
            ((wn * u32(TN_PAIR) + u32(j)) * u32(2) + u32(1)) * u32(PANEL_BYTES)
            + sub * u32(16)
            for j in range_constexpr(TN_PAIR)
        ]

        mask_s = _uniform_u32(u32(0x0F0F0F0F))
        hold = fx.make_rmem_tensor(B_PER_WAVE * 2, fx.Int32)

        def wfetch_all(g_u, s_idx: int):
            stage_soff = _uniform_u32(g_u * u32(4096) + u32(s_idx * K_BLK32 * 512))
            for c in range_constexpr(B_PER_WAVE):
                v2 = _buf_load_v2(
                    qw_rsrc, w_voff, _uniform_u32(w_unit_soffs[c] + stage_soff), w_hint
                )
                _rmem_set(hold, c * 2 + 0, fx.Int32(_at(v2, 0)))
                _rmem_set(hold, c * 2 + 1, fx.Int32(_at(v2, 1)))

        def wstore(slot: int):
            buf_b = u32(slot * STAGE_BYTES)
            l16 = lane * u32(16)
            for c in range_constexpr(B_PER_WAVE):
                unp = _unpack_2words(
                    _raw(fx.Int32(hold[c * 2 + 0])),
                    _raw(fx.Int32(hold[c * 2 + 1])),
                    mask_s,
                )
                llvm.store(
                    unp, _gep(lds_ptr, buf_b + w_lds_panel_offs[c] + l16), alignment=16
                )

        def load_x_k16(g_u, k_byte: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(k_byte))
            return [
                _buf_load_v4(qx_rsrc, x_voffs[r], soff, 0)
                for r in range_constexpr(tiles_m)
            ]

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0.0)

        wfetch_all(u32(0), 0)
        wstore(0)
        _lds_barrier(_strip_barrier)
        wfetch_all(u32(0), 1)

        eff_groups = groups - 1 if (drop_k_mut and groups > 1) else groups
        for step in range(eff_groups):
            g_u = u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), u32(groups - 1))
            acc_g = [
                [_zeros_v8_i32() for _ in range_constexpr(TN_PAIR)]
                for _ in range_constexpr(tiles_m)
            ]
            acc_u = [
                [_zeros_v8_i32() for _ in range_constexpr(TN_PAIR)]
                for _ in range_constexpr(tiles_m)
            ]

            for s_idx in range_constexpr(STAGES_PER_G):
                slot_cur = s_idx & 1
                slot_nxt = slot_cur ^ 1
                k_base_b = s_idx * k_stage
                if const_expr(s_idx + 2 < STAGES_PER_G):
                    g_pf, s_pf = g_u, s_idx + 2
                else:
                    g_pf, s_pf = g_nxt, (s_idx + 2) - STAGES_PER_G

                rx_cur = load_x_k16(g_u, k_base_b)
                wstore(slot_nxt)
                fx.rocdl.sched_barrier(0)
                wfetch_all(g_pf, s_pf)

                for k16_i in range_constexpr(N_K16):
                    k32 = k16_i // 2
                    k16 = k16_i % 2
                    p_off = u32(slot_cur * STAGE_BYTES) + u32(
                        k32 * TOTAL_TILES * PANEL_BYTES + k16 * 256
                    )
                    if const_expr(k16_i + 1 < N_K16):
                        rx_nxt = load_x_k16(g_u, k_base_b + (k16_i + 1) * 16)
                    elif const_expr(s_idx == STAGES_PER_G - 1):
                        sx_cur = [
                            _buf_load_i32(
                                sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                            )
                            for r in range_constexpr(tiles_m)
                        ]
                    fx.rocdl.sched_barrier(0)

                    for j in range_constexpr(TN_PAIR):
                        bw_g = _load(
                            _gep(lds_ptr, p_off + w_rd_g_voffs[j]), _vec(4, "i32"), 16
                        )
                        bw_u = _load(
                            _gep(lds_ptr, p_off + w_rd_u_voffs[j]), _vec(4, "i32"), 16
                        )
                        for r in range_constexpr(tiles_m):
                            acc_g[r][j] = _wmma_iu8_wx(bw_g, rx_cur[r], acc_g[r][j])
                            acc_u[r][j] = _wmma_iu8_wx(bw_u, rx_cur[r], acc_u[r][j])
                    if const_expr(k16_i + 1 < N_K16):
                        rx_cur = rx_nxt
                    fx.rocdl.sched_barrier(0)

                _lds_barrier(_strip_barrier)

            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            g_dw_cur = fx.Int32(_raw(g_u)) * fx.Int32(16)
            for j in range_constexpr(TN_PAIR):
                ws_g, of_g = _sload_f_pair(ws_ptr, of_ptr, f_dws_g[j] + g_dw_cur)
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_g[v], odd)
                    z_of = _select_f16_from_word(of_g[v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = ((r * TN_PAIR + j) * 2 + 0) * 8 + v
                        dot_f = fx.Float32(
                            llvm.sitofp(_ty("f32"), _at(acc_g[r][j], v))
                        )
                        _rmem_set(
                            part,
                            cell,
                            _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            ),
                        )
                ws_u, of_u = _sload_f_pair(ws_ptr, of_ptr, f_dws_u[j] + g_dw_cur)
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_u[v], odd)
                    z_of = _select_f16_from_word(of_u[v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = ((r * TN_PAIR + j) * 2 + 1) * 8 + v
                        dot_f = fx.Float32(
                            llvm.sitofp(_ty("f32"), _at(acc_u[r][j], v))
                        )
                        _rmem_set(
                            part,
                            cell,
                            _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            ),
                        )

        # In-Register Exact BF16 SwiGLU + Wave-Private 512B Transpose + Peak Store
        wave_ep_base = wave * u32(512)
        ep_row = lane >> u32(1)
        ep_hc = lane & u32(1)
        h_stride_b = half_n_u * u32(2)

        for rm in range_constexpr(tiles_m):
            row_r = _min_u32(row0_wave + u32(rm * 16) + sub, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
            out_row = row0_wave + u32(rm * 16) + ep_row
            pk = fx.Float32(0.0)
            for j in range_constexpr(TN_PAIR):
                tile_lds = wave_ep_base + sub * u32(32)
                for v in range_constexpr(8):
                    cg = ((rm * TN_PAIR + j) * 2 + 0) * 8 + v
                    cu = ((rm * TN_PAIR + j) * 2 + 1) * 8 + v
                    g_bf = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(part[cg]) * xs_v))
                    u_bf = llvm.fptrunc(_ty("bf16"), _raw(fx.Float32(part[cu]) * xs_v))
                    h_bf, h_f = _swiglu_bf16_from_bf16(g_bf, u_bf, single_round)
                    ah = fx.Float32(llvm.intr_fabs(_raw(h_f)))
                    ah = fx.Float32(
                        llvm.select(
                            _raw(tile_oks[j]), _raw(ah), _raw(fx.Float32(0.0))
                        )
                    )
                    pk = fx.Float32(llvm.intr_maxnum(_raw(pk), _raw(ah)))
                    col_t = u32(2 * v) + half
                    llvm.store(
                        h_bf, _gep(lds_ptr, tile_lds + col_t * u32(2)), alignment=2
                    )
                fx.rocdl.sched_barrier(0)
                v4_bf = _load(
                    _gep(lds_ptr, wave_ep_base + ep_row * u32(32) + ep_hc * u32(16)),
                    _vec(4, "i32"),
                    16,
                )
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * u32(16) + ep_hc * u32(8)) * u32(2)
                    _buf_store_v4(
                        v4_bf, h_rsrc, out_row * h_stride_b + col_b, fx.Int32(0)
                    )
            pk = fx.Float32(
                llvm.intr_maxnum(
                    _raw(pk), _raw(_bperm_f32(pk, (lane ^ u32(16)) << u32(2)))
                )
            )
            if half == u32(0):
                r_wg = wm * u32(BM_WAVE) + u32(rm * 16) + sub
                p_off = u32(EP_PEAK_OFF) + (r_wg * u32(waves_n) + wn) * u32(4)
                llvm.store(_raw(pk), _gep(lds_ptr, p_off), alignment=4)

        _lds_barrier(_strip_barrier)
        for r_base in range_constexpr(0, BM, THREADS):
            r_l = u32(r_base) + tid
            if r_l < u32(BM):
                row_g = row0_wg + r_l
                if row_g < m_u:
                    acc_pk = fx.Float32(0.0)
                    for wn_i in range_constexpr(waves_n):
                        p_off = u32(EP_PEAK_OFF) + (
                            r_l * u32(waves_n) + u32(wn_i)
                        ) * u32(4)
                        vp = fx.Float32(_load(_gep(lds_ptr, p_off), _ty("f32"), 4))
                        acc_pk = fx.Float32(llvm.intr_maxnum(_raw(acc_pk), _raw(vp)))
                    llvm.store(
                        _raw(acc_pk),
                        _gep(tp_base, (row_g * bn_tot + blk_n) * u32(4)),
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
        half_n: fx.Int32,
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(
            qx, xs, sx, qw, ws, off, h_out, tile_peaks, m, half_n, blocks_m, blocks_n
        ).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Design 2b-A: Zero-K-Barrier In-WG Exact seg_parts=4 K-Split (`iu8_reg_kw4`)
# ---------------------------------------------------------------------------


def _get_iu8_reg_kw4_w4a8_launcher(
    k: int,
    tiles_m: int,
    tiles_n: int,
    waves_m: int,
    group_n: int,
    w_hint: int,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[Callable, int]:
    """Zero-K-barrier in-WG exact 4-segment K-split W4A8 (`diff_bytes == 0`).

    Each of the 4 K-waves (`wk in 0..3`) owns one exact `_share(groups, wk, 4)`
    segment, streaming `qx` directly through L0/L2/MALL with ZERO `s_barrier`
    inside the K-loop and ZERO global `partials` / reduce launch overhead.
    """
    key = (
        "strix_midm_iu8_reg_kw4",
        k,
        tiles_m,
        tiles_n,
        waves_m,
        group_n,
        w_hint,
        bool(_strip_barrier),
        _mutant,
    )
    if key in _builders:
        return _builders[key]

    assert k % GROUP == 0 and (k // GROUP) >= 4
    assert tiles_m in (2, 3, 4) and tiles_n in (1, 2, 4)
    assert waves_m in (1, 2)

    groups = k // GROUP
    short_sk, extra_sk = divmod(groups, 4)
    WAVES = waves_m * 4
    THREADS = 32 * WAVES
    BM_WAVE = 16 * tiles_m
    BM = BM_WAVE * waves_m
    CELLS = tiles_m * tiles_n * 8

    # Per-`rm` 4-wave FP32 epilogue reduction tile: 4 * tiles_n * 1024 B per `wm`.
    UNIT_LDS = 4 * tiles_n * 1024
    LDS_BYTES = waves_m * UNIT_LDS
    assert LDS_BYTES <= 48 * 1024, f"reg_kw4 LDS={LDS_BYTES} exceeds 48 KiB"
    LDS_DW = LDS_BYTES // 4

    drop_k_mut = _mutant == "drop_k_tail"
    bar_tag = "_noracebar" if _strip_barrier else ""
    mut_tag = f"_mut_{_mutant}" if _mutant else ""
    kname = (
        f"strix_m2_regkw4_k{k}_tm{tiles_m}_tn{tiles_n}_wm{waves_m}"
        f"_gn{group_n}_h{w_hint}{bar_tag}{mut_tag}"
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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
    ):
        u32 = fx.Uint32
        qx_rsrc = _buf_rsrc(qx)
        xs_base = _base(xs)
        sx_rsrc = _buf_rsrc(sx)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        out_rsrc = _buf_rsrc(out)

        shared = fx.SharedAllocator()
        lds = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds.ptr)

        m_u = u32(_raw(m))
        n_u = u32(_raw(n))
        last_row = m_u - u32(1)
        n_tiles16 = n_u >> u32(4)
        bm_tot = u32(_raw(blocks_m))
        bn_tot = u32(_raw(blocks_n))

        pid = u32(fx.block_idx.x)
        grp_sz = bm_tot * u32(group_n)
        grp_id = pid // grp_sz
        rem = pid - grp_id * grp_sz
        first_n = grp_id * u32(group_n)
        gn_eff = _min_u32(u32(group_n), bn_tot - first_n)
        blk_m = _uniform_u32(rem // gn_eff)
        blk_n = _uniform_u32(first_n + (rem - blk_m * gn_eff))

        tid = u32(fx.thread_idx.x)
        wave = _uniform_u32(tid >> u32(5))
        lane = tid & u32(31)
        sub = lane & u32(15)
        half = lane >> u32(4)
        odd = arith.cmpi(arith.CmpIPredicate.ne, _raw(half), _raw(u32(0)))

        wm = _uniform_u32(wave >> u32(2))
        wk = _uniform_u32(wave & u32(3))

        row0_wg = blk_m * u32(BM)
        row0_wave = row0_wg + wm * u32(BM_WAVE)

        x_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(k)
            for r in range_constexpr(tiles_m)
        ]
        sx_voffs = [
            _min_u32(row0_wave + u32(r * 16) + sub, last_row) * u32(groups * 4)
            for r in range_constexpr(tiles_m)
        ]

        w_soffs, f_dws, tile_oks, out_tiles = [], [], [], []
        for j in range_constexpr(tiles_n):
            raw_t16 = blk_n * u32(tiles_n) + u32(j)
            tile_oks.append(raw_t16 < n_tiles16)
            t16 = _min_u32(raw_t16, n_tiles16 - u32(1))
            out_tiles.append(t16)
            strip32 = t16 >> u32(1)
            sub16 = t16 & u32(1)
            w_soffs.append(_uniform_u32(strip32 * u32(16 * k) + sub16 * u32(256)))
            f_dws.append(_uniform_i32(strip32 * u32(groups * 16) + sub16 * u32(8)))

        voff16 = sub * u32(16)
        mask_s = _uniform_u32(u32(0x0F0F0F0F))

        def fetch_w(g_u: fx.Uint32, b32: int):
            w_st = _uniform_u32(g_u * u32(4096) + u32(b32 * 512))
            return [
                _buf_load_v4(qw_rsrc, voff16, w_soffs[j] + w_st, w_hint)
                for j in range_constexpr(tiles_n)
            ]

        def fetch_x(g_u: fx.Uint32, k_byte: int):
            soff = _uniform_u32(g_u * u32(GROUP) + u32(k_byte))
            return [
                _buf_load_v4(qx_rsrc, x_voffs[r], soff, 0)
                for r in range_constexpr(tiles_m)
            ]

        def fetch_f(g_u: fx.Uint32):
            g_dw = fx.Int32(_raw(g_u)) * fx.Int32(16)
            ws_l, of_l = [], []
            for j in range_constexpr(tiles_n):
                wv, ov = _sload_f_pair(ws_ptr, of_ptr, f_dws[j] + g_dw)
                ws_l.append(wv)
                of_l.append(ov)
            return ws_l, of_l

        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        part.fill(0.0)
        w_buf = fx.make_rmem_tensor(tiles_n * 4, fx.Int32)

        g_beg = wk * u32(short_sk) + _min_u32(wk, u32(extra_sk))
        extra_flag = u32(llvm.zext(_ty("i32"), _raw(wk < u32(extra_sk))))
        g_cnt_u = u32(short_sk) + extra_flag
        if const_expr(drop_k_mut):
            g_cnt_u = g_cnt_u - u32(llvm.zext(_ty("i32"), _raw(wk == u32(3))))
        g_cnt = fx.Int32(_raw(g_cnt_u))
        g_last = g_beg + g_cnt_u - u32(1)

        _save_v4_list(w_buf, 0, fetch_w(g_beg, 0))

        # ZERO barriers in the entire K-loop!
        for step in range(g_cnt):
            g_u = g_beg + u32(_raw(step))
            g_nxt = _min_u32(g_u + u32(1), g_last)
            w_cur = _load_v4_list(w_buf, 0, tiles_n)
            ws_cur, of_cur = None, None
            sx_cur = None
            acc = [
                [_zeros_v8_i32() for _ in range_constexpr(tiles_n)]
                for _ in range_constexpr(tiles_m)
            ]

            x_cur = fetch_x(g_u, 0)
            for b32 in range_constexpr(8):
                if const_expr(b32 < 7):
                    w_nxt = fetch_w(g_u, b32 + 1)
                else:
                    w_nxt = fetch_w(g_nxt, 0)
                    if const_expr(tiles_n <= 2):
                        ws_cur, of_cur = fetch_f(g_u)
                    sx_cur = [
                        _buf_load_i32(
                            sx_rsrc, sx_voffs[r], _uniform_u32(g_u * u32(4)), 0
                        )
                        for r in range_constexpr(tiles_m)
                    ]
                x_t1 = fetch_x(g_u, b32 * 32 + 16)
                fx.rocdl.sched_barrier(0)

                for j in range_constexpr(tiles_n):
                    w_u8 = _unpack_2words(
                        _at(w_cur[j], 0), _at(w_cur[j], 1), mask_s
                    )
                    for r in range_constexpr(tiles_m):
                        acc[r][j] = _wmma_iu8_wx(w_u8, x_cur[r], acc[r][j])

                if const_expr(b32 < 7):
                    x_cur = fetch_x(g_u, (b32 + 1) * 32)
                fx.rocdl.sched_barrier(0)

                for j in range_constexpr(tiles_n):
                    w_u8 = _unpack_2words(
                        _at(w_cur[j], 2), _at(w_cur[j], 3), mask_s
                    )
                    for r in range_constexpr(tiles_m):
                        acc[r][j] = _wmma_iu8_wx(w_u8, x_t1[r], acc[r][j])
                w_cur = w_nxt
                fx.rocdl.sched_barrier(0)

            _save_v4_list(w_buf, 0, w_cur)
            sx_f = [
                fx.Float32(llvm.sitofp(_ty("f32"), sx_cur[r]))
                for r in range_constexpr(tiles_m)
            ]
            g_dw_cur = fx.Int32(_raw(g_u)) * fx.Int32(16)
            for j in range_constexpr(tiles_n):
                if const_expr(tiles_n <= 2):
                    ws_j, of_j = ws_cur[j], of_cur[j]
                else:
                    ws_j, of_j = _sload_f_pair(ws_ptr, of_ptr, f_dws[j] + g_dw_cur)
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_j[v], odd)
                    z_of = _select_f16_from_word(of_j[v], odd)
                    for r in range_constexpr(tiles_m):
                        cell = (r * tiles_n + j) * 8 + v
                        dot_f = fx.Float32(llvm.sitofp(_ty("f32"), _at(acc[r][j], v)))
                        _rmem_set(
                            part,
                            cell,
                            _fma(
                                w_sc, _fma(z_of, sx_f[r], dot_f), fx.Float32(part[cell])
                            ),
                        )

        # Exact-order 4-wave LDS reduction: (((S0 + S1) + S2) + S3) * xs -> BF16
        wm_base = wm * u32(UNIT_LDS)
        ep_r = wk * u32(4) + (lane >> u32(3))
        ep_c2 = lane & u32(7)
        elem_off = ep_r * u32(64) + ep_c2 * u32(8)
        row_stride_b = n_u * u32(2)

        for rm in range_constexpr(tiles_m):
            for j in range_constexpr(tiles_n):
                wk_tile = wm_base + (wk * u32(tiles_n) + u32(j)) * u32(1024) + sub * u32(64)
                for v in range_constexpr(8):
                    cell = (rm * tiles_n + j) * 8 + v
                    col_t = u32(2 * v) + half
                    llvm.store(
                        _raw(fx.Float32(part[cell])),
                        _gep(lds_ptr, wk_tile + col_t * u32(4)),
                        alignment=4,
                    )
            _lds_barrier(_strip_barrier)

            row_r = _min_u32(row0_wave + u32(rm * 16) + ep_r, last_row)
            xs_v = fx.Float32(_load(_gep(xs_base, row_r * u32(4)), _ty("f32"), 4))
            out_row = row0_wave + u32(rm * 16) + ep_r
            for j in range_constexpr(tiles_n):
                p0 = _load(
                    _gep(lds_ptr, wm_base + u32((0 * tiles_n + j) * 1024) + elem_off),
                    _vec(2, "f32"),
                    8,
                )
                p1 = _load(
                    _gep(lds_ptr, wm_base + u32((1 * tiles_n + j) * 1024) + elem_off),
                    _vec(2, "f32"),
                    8,
                )
                p2 = _load(
                    _gep(lds_ptr, wm_base + u32((2 * tiles_n + j) * 1024) + elem_off),
                    _vec(2, "f32"),
                    8,
                )
                p3 = _load(
                    _gep(lds_ptr, wm_base + u32((3 * tiles_n + j) * 1024) + elem_off),
                    _vec(2, "f32"),
                    8,
                )
                out_bf2 = llvm.mlir_undef(_vec(2, "bf16"))
                for c in range_constexpr(2):
                    s01 = fx.Float32(_at(p0, c)) + fx.Float32(_at(p1, c))
                    s012 = s01 + fx.Float32(_at(p2, c))
                    s0123 = s012 + fx.Float32(_at(p3, c))
                    bf = llvm.fptrunc(_ty("bf16"), _raw(s0123 * xs_v))
                    out_bf2 = llvm.insertelement(out_bf2, bf, _raw(fx.Int32(c)))
                out_i32 = llvm.bitcast(_ty("i32"), out_bf2)
                if (out_row < m_u) & tile_oks[j]:
                    col_b = (out_tiles[j] * u32(16) + ep_c2 * u32(2)) * u32(2)
                    _buf_store_i32(
                        out_i32, out_rsrc, out_row * row_stride_b + col_b, fx.Int32(0)
                    )
            if const_expr(rm + 1 < tiles_m):
                _lds_barrier(_strip_barrier)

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
        blocks_m: fx.Int32,
        blocks_n: fx.Int32,
        grid_total: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _kernel(qx, xs, sx, qw, ws, off, out, m, n, blocks_m, blocks_n).launch(
            grid=(grid_total, 1, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch, LDS_BYTES)
    return _launch, LDS_BYTES


# ---------------------------------------------------------------------------
# Routing & Cached Per-Op Spec Parsing (`VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC`)
# ---------------------------------------------------------------------------


BRIDGE_BUCKETS = (64, 128, 160, 192, 256, 320, 384, 448)
BRIDGE_SHAPES = {
    "gu": (39936, 6656),
    "down": (6656, 19968),
    "qkv": (8704, 6656),
    "o": (6656, 4096),
    "head": (202048, 6656),
}

_OP_TAGS = {shape: op for op, shape in BRIDGE_SHAPES.items()}

# (M tiles, N tiles, M waves, N waves, K stage). A-LDS shares raw INT8
# across N waves. W-LDS shares unpacked weights across up to 192 rows.
_BRIDGE_TILES = {
    "db64": (4, 1, 1, 4, 128),
    "db80": (5, 1, 1, 8, 128),
    "db96": (3, 2, 2, 4, 64),
    "db112": (7, 1, 1, 8, 128),
    "db128": (4, 2, 2, 4, 64),
    "w64": (2, 2, 2, 4, 128),
    "w96": (3, 2, 2, 4, 128),
    "w128": (4, 2, 2, 2, 128),
    "w192": (3, 2, 4, 4, 64),
}


@functools.cache
def bridge_candidates(op: str, bucket: int):
    """Candidate names give BM. Split K only along the four FP32 segments."""
    names = {
        64: ("db64", "w64"),
        128: ("db128", "w128", "db64"),
        160: ("db80", "w96", "db64"),
        192: ("db96", "w192", "db64"),
        256: ("db128", "w128", "db64"),
        320: ("db80", "w128", "db64"),
        384: ("db128", "w192", "db96"),
        448: ("db112", "w96", "db64"),
    }[bucket]
    if op == "gu":
        return {
            name: StrixMidmIu8SwiGluConfig(
                "iu8_wlds_sw" if name.startswith("w") else "iu8_ks_sw_split",
                *_BRIDGE_TILES[name],
            )
            for name in names
        }
    segmented = op != "head"
    configs = {}
    for name in names:
        # 64 cells per lane would require 64 KiB just for segment totals
        # with eight waves. Keep narrow N tiles on the unsplit GEMM.
        if segmented and name == "db128":
            cfg = StrixMidmIu8GemmConfig("iu8_ks_alds", 4, 1, 2, 4, 128)
        else:
            cfg = StrixMidmIu8GemmConfig(
                "iu8_wlds" if name.startswith("w") else "iu8_ks_alds",
                *_BRIDGE_TILES[name],
                split_k=4 if segmented and name == "db112" else 1,
            )
        configs[name] = cfg
    if segmented:
        bm = 64 if bucket == 64 else 128
        configs[f"sk4_{bm}"] = StrixMidmIu8GemmConfig(
            "iu8_ks_alds", 4, 2, bm // 64, 4, 128, split_k=4
        )
    return configs


@functools.lru_cache(maxsize=8)
def parse_bridge_spec(raw: str):
    """Explicit specs opt in only listed cells. Auto leaves decode pins alone."""
    pins = {}
    if raw.strip().lower() == "auto":
        for op in BRIDGE_SHAPES:
            for bucket in BRIDGE_BUCKETS[2:]:
                pins[op, bucket] = next(iter(bridge_candidates(op, bucket).values()))
        return pins
    for item in raw.split(","):
        if not item.strip():
            continue
        key, _, name = item.lower().partition("=")
        op, _, rows = key.partition(":")
        op, name = op.strip(), name.strip()
        bucket = int(rows)
        if (
            op not in BRIDGE_SHAPES
            or bucket not in BRIDGE_BUCKETS
            or (op, bucket) in pins
        ):
            raise ValueError(f"Invalid or repeated Strix bridge pin {item!r}")
        choices = bridge_candidates(op, bucket)
        if name != "off" and name not in choices:
            raise ValueError(f"Invalid Strix bridge tile {item!r}")
        pins[op, bucket] = choices.get(name)
    return pins


def pick_bridge_config(m: int, n: int, k: int, *, swiglu: bool = False):
    if envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1 and (
        m in (64, 128) or 129 <= m < 512
    ):
        op = _op_tag(n, k)
        if op is not None and (op == "gu") == swiglu:
            # 448 also covers the last partial prefill tile (449..511).
            bucket = next((b for b in BRIDGE_BUCKETS if m <= b), 448)
            pins = parse_bridge_spec(envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_BRIDGE_V1_SPEC)
            return pins.get((op, bucket))
    return None


def pick_midm_config(m: int, n: int, k: int, *, swiglu: bool = False):
    """Shared by direct, pinned SwiGLU and pre-capture dispatch on gfx1151."""
    cfg = pick_bridge_config(m, n, k, swiglu=swiglu)
    if cfg is not None:
        return cfg
    if envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2:
        if swiglu:
            return pick_strix_midm_iu8_v2_swiglu(m, n, k)
        return pick_strix_midm_iu8_v2_w4a8(m, n, k)
    return None


def _op_tag(n: int, k: int) -> str | None:
    return _OP_TAGS.get((n, k))


@functools.lru_cache(maxsize=64)
def _parse_spec(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    s = raw.strip()
    if s and s.lower() != "auto":
        for item in s.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                k_s, v_s = item.split("=", 1)
                out[k_s.strip().lower()] = v_s.strip()
            else:
                out["all"] = item
    return out


def _bucket_m(m: int) -> int:
    """Exact ceiling bucket for M in [32, 256] (zero silent fallback)."""
    for b in (32, 48, 64, 96, 128, 160, 192, 256):
        if m <= b:
            return b
    return 256


def pick_strix_midm_iu8_v2_w4a8(
    m: int, n: int, k: int
) -> StrixMidmIu8GemmConfig | None:
    """Select Strix Halo (`gfx1151`) mid-M `iu8` v2 W4A8 config (`32 <= M <= 256`)."""
    if m < 32 or m > 256 or n % 32 != 0 or k % GROUP != 0:
        return None
    op = _op_tag(n, k)
    if op is None or op == "gu":
        return None
    spec = _parse_spec(str(envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC or "auto"))
    bm_key = _bucket_m(m)
    for key in (
        f"{op}:{m}",
        f"{op}:{bm_key}",
        f"{n}x{k}:{m}",
        f"{n}x{k}:{bm_key}",
        f"{n}x{k}",
        op,
        "all",
    ):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = GEMM_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC gemm: {name!r}"
                )
            return cfg
    # Pinned from bare-metal Strix Halo cold-MALL silicon sweep (`stx-67`, 100% db=0):
    if m <= 32:
        if op == "head":
            return None
        return GEMM_CONFIGS["iu8_32x32_1x2_tm2_tn1_k64"]
    if m <= 48:
        if op == "head":
            return GEMM_CONFIGS["iu8_48x64_1x4_tm3_tn1_k64"]
        return GEMM_CONFIGS["iu8_48x64_1x2_tm3_tn2_k64"]
    if m <= 64:
        if op == "head":
            return GEMM_CONFIGS["iu8_64x128_1x4_tm4_tn2_k128"]
        return GEMM_CONFIGS["iu8_64x64_1x4_tm4_tn1_k64"]
    if m <= 96:
        if op == "head":
            return GEMM_CONFIGS["iu8_96x128_2x4_tm3_tn2_k64"]
        if op == "qkv":
            return GEMM_CONFIGS["iu8_48x128_1x4_tm3_tn2_k128_sk4"]
        return GEMM_CONFIGS["iu8_48x64_1x4_tm3_tn1_k64"]
    if op == "head":
        return GEMM_CONFIGS["iu8_128x128_2x4_tm4_tn2_k128"]
    if op == "qkv":
        return GEMM_CONFIGS["iu8_64x64_1x4_tm4_tn1_k128"]
    if op == "o":
        return GEMM_CONFIGS["iu8_64x64_2x2_tm2_tn2_k64"]
    return GEMM_CONFIGS["iu8_128x128_2x4_tm4_tn2_k128_sk4"]


def pick_strix_midm_iu8_v2_swiglu(
    m: int, n: int, k: int
) -> StrixMidmIu8SwiGluConfig | None:
    """Select Strix Halo (`gfx1151`) mid-M `iu8` v2 Fused SwiGLU config (`32 <= M <= 256`)."""
    if m < 32 or m > 256 or n % (2 * GROUP) != 0 or k % GROUP != 0:
        return None
    if (n, k) != (39936, 6656):
        return None
    spec = _parse_spec(str(envs.VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC or "auto"))
    bm_key = _bucket_m(m)
    for key in (
        f"gu:{m}",
        f"gu:{bm_key}",
        f"swiglu:{m}",
        f"swiglu:{bm_key}",
        f"{n}x{k}:{m}",
        f"{n}x{k}:{bm_key}",
        f"{n}x{k}",
        "gu",
        "swiglu",
        "all",
    ):
        name = spec.get(key)
        if name is not None:
            if name.lower() in ("off", "none", "0"):
                return None
            cfg = SWIGLU_CONFIGS.get(name)
            if cfg is None:
                raise ValueError(
                    f"Unknown VLLM_ROCM_GLIMMER_STRIX_MIDM_IU8_V2_SPEC swiglu: {name!r}"
                )
            return cfg
    # Pinned from Strix Halo cold-MALL silicon sweep (`stx-67`; M=32 stays on D1 207 GB/s):
    if m <= 32:
        return None
    if m <= 48:
        return SWIGLU_CONFIGS["iu8_sw_48x32_1x4_tm3_tn1_k64"]
    if m <= 64:
        return SWIGLU_CONFIGS["iu8_sw_64x32_1x4_tm4_tn1_k128"]
    if m <= 96:
        return SWIGLU_CONFIGS["wlds_sw_96x64_2x4_tm3_tp1_k128"]
    return SWIGLU_CONFIGS["iu8_sw_128x64_2x4_tm4_tn2_k64"]


# ---------------------------------------------------------------------------
# Public Entrypoints & Zero-Late-JIT Warmup
# ---------------------------------------------------------------------------


def _effective_split_k(cfg: StrixMidmIu8GemmConfig, k: int, seg_parts: int) -> int:
    """Resolve effective split_k preserving zero-spill / <=48 KiB LDS invariants."""
    if cfg.engine == "iu8_reg_kw4":
        return 1
    if seg_parts != 4 or (k // GROUP) < 4:
        return 1
    if cfg.split_k > 1:
        return cfg.split_k
    cells = cfg.tiles_m * cfg.tiles_n * 8
    if cells < 64:
        return 1
    waves = cfg.waves_m * cfg.waves_n
    if cfg.engine == "iu8_ks_alds":
        base_lds = 2 * cfg.bm * cfg.k_stage
    else:
        base_lds = 2 * (cfg.k_stage // 32) * (cfg.waves_n * cfg.tiles_n) * 512
    tot_lds = waves * cells * 128
    if base_lds + tot_lds > 48 * 1024:
        return 4
    return 1


def strix_midm_iu8_v2_w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: StrixMidmIu8GemmConfig | None = None,
    seg_parts: int | None = None,
    lds_cap_kb: int | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> torch.Tensor:
    m, k = qx.shape
    n = ws.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=qx.device)
    cfg = config or pick_strix_midm_iu8_v2_w4a8(m, n, k)
    if cfg is None:
        raise ValueError(f"No Strix mid-M iu8 v2 W4A8 config for M={m}, N={n}, K={k}")
    sp = _strix_seg_parts(n) if seg_parts is None else seg_parts
    sk = _effective_split_k(cfg, k, sp)
    cap = cfg.lds_cap_kb if lds_cap_kb is None else lds_cap_kb

    logger.info_once(
        "Glimmer Strix mid-M iu8 v2 (%s, sk=%d) is active.",
        cfg.engine,
        sk,
    )

    if cfg.engine == "iu8_ks_alds":
        launch, static_lds = _get_iu8_ks_w4a8_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            sk,
            cfg.group_n,
            sp,
            cfg.w_hint,
            w_depth=cfg.w_depth,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    elif cfg.engine == "iu8_wlds":
        launch, static_lds = _get_iu8_wlds_w4a8_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            sk,
            cfg.group_n,
            sp,
            cfg.w_hint,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    elif cfg.engine == "iu8_reg_kw4":
        assert sp == 4 and (k // GROUP) >= 4
        launch, static_lds = _get_iu8_reg_kw4_w4a8_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.group_n,
            cfg.w_hint,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    else:
        raise ValueError(f"Unknown engine: {cfg.engine!r}")

    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (n + cfg.bn - 1) // cfg.bn
    extra = _extra_smem_bytes(static_lds, cap)
    ckey = (
        "strix_midm_iu8_v2_w4a8",
        cfg.engine,
        qx.device,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        sk,
        cfg.group_n,
        sp,
        cfg.w_depth,
        cfg.w_hint,
        bool(_strip_barrier),
        _mutant,
    )
    if sk == 1:
        y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
        _run_compiled(
            ckey,
            launch,
            (qx, xs, sx, qw, ws, off, y),
            (
                fx.Int32(m),
                fx.Int32(n),
                fx.Int32(blocks_m),
                fx.Int32(blocks_n),
                fx.Int32(blocks_m * blocks_n),
                fx.Int32(extra),
                _stream(qx),
            ),
        )
        return y

    partials = torch.empty((4, m, n), dtype=torch.float32, device=qx.device)
    _run_compiled(
        ckey,
        launch,
        (qx, xs, sx, qw, ws, off, partials),
        (
            fx.Int32(m),
            fx.Int32(n),
            fx.Int32(blocks_m),
            fx.Int32(blocks_n),
            fx.Int32(blocks_m * blocks_n),
            fx.Int32(extra),
            _stream(qx),
        ),
    )
    return strix_midm_iu8_sk4_reduce(partials, xs)


def strix_midm_iu8_v2_swiglu_peaks(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixMidmIu8SwiGluConfig | None = None,
    lds_cap_kb: int | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = qx.shape
    n = ws.shape[0]
    half_n = n // 2
    if m == 0:
        return (
            torch.empty((0, half_n), dtype=torch.bfloat16, device=qx.device),
            torch.empty((0, 1), dtype=torch.float32, device=qx.device),
        )
    cfg = config or pick_strix_midm_iu8_v2_swiglu(m, n, k)
    if cfg is None:
        raise ValueError(
            f"No Strix mid-M iu8 v2 SwiGLU config for M={m}, N={n}, K={k}"
        )
    cap = cfg.lds_cap_kb if lds_cap_kb is None else lds_cap_kb

    logger.info_once(
        "Glimmer Strix mid-M iu8 v2 (%s) is active.",
        cfg.engine,
    )

    if cfg.engine == "iu8_ks_sw_split":
        launch, static_lds = _get_iu8_ks_swiglu_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            cfg.w_hint,
            single_round,
            w_depth=cfg.w_depth,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    elif cfg.engine == "iu8_wlds_sw":
        launch, static_lds = _get_iu8_wlds_swiglu_launcher(
            k,
            cfg.tiles_m,
            cfg.tiles_n,
            cfg.waves_m,
            cfg.waves_n,
            cfg.k_stage,
            cfg.group_n,
            cfg.w_hint,
            single_round,
            _strip_barrier=_strip_barrier,
            _mutant=_mutant,
        )
    else:
        raise ValueError(f"Unknown SwiGLU engine: {cfg.engine!r}")

    blocks_m = (m + cfg.bm - 1) // cfg.bm
    blocks_n = (half_n + cfg.bn_out - 1) // cfg.bn_out
    h_out = torch.empty((m, half_n), dtype=torch.bfloat16, device=qx.device)
    tile_peaks = torch.empty((m, blocks_n), dtype=torch.float32, device=qx.device)
    extra = _extra_smem_bytes(static_lds, cap)
    ckey = (
        "strix_midm_iu8_v2_swiglu",
        cfg.engine,
        qx.device,
        k,
        cfg.tiles_m,
        cfg.tiles_n,
        cfg.waves_m,
        cfg.waves_n,
        cfg.k_stage,
        cfg.group_n,
        cfg.w_depth,
        cfg.w_hint,
        bool(single_round),
        bool(_strip_barrier),
        _mutant,
    )
    _run_compiled(
        ckey,
        launch,
        (qx, xs, sx, qw, ws, off, h_out, tile_peaks),
        (
            fx.Int32(m),
            fx.Int32(half_n),
            fx.Int32(blocks_m),
            fx.Int32(blocks_n),
            fx.Int32(blocks_m * blocks_n),
            fx.Int32(extra),
            _stream(qx),
        ),
    )
    return h_out, tile_peaks


def strix_midm_iu8_v2_swiglu_quant(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    single_round: bool = False,
    config: StrixMidmIu8SwiGluConfig | None = None,
    lds_cap_kb: int | None = None,
    _strip_barrier: bool = False,
    _mutant: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = qx.shape[0]
    half_n = ws.shape[0] // 2
    if m == 0:
        return (
            torch.empty((0, half_n), dtype=torch.int8, device=qx.device),
            torch.empty((0,), dtype=torch.float32, device=qx.device),
            torch.empty((0, half_n // GROUP), dtype=torch.int32, device=qx.device),
        )
    h_out, tile_peaks = strix_midm_iu8_v2_swiglu_peaks(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        single_round=single_round,
        config=config,
        lds_cap_kb=lds_cap_kb,
        _strip_barrier=_strip_barrier,
        _mutant=_mutant,
    )
    row_peaks = strix_midm_iu8_reduce_row_peaks(tile_peaks)
    return strix_midm_iu8_peak_act_quant(h_out, row_peaks)


# Exact decode overrides leave the v2 ceiling pins active at 49..63 and 97..127.
_WARMUP_MS = (32, 48, 63, 96, 127, *BRIDGE_BUCKETS)


def warm_up_strix_midm_iu8_v2_w4a8(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    ms: tuple[int, ...] = _WARMUP_MS,
) -> None:
    """Precompile all active Strix mid-M iu8 v2 W4A8 kernels (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    warmed: set[tuple] = set()
    for m in ms:
        cfg = pick_midm_config(m, n, k)
        if cfg is None:
            continue
        sig = (cfg, _strix_seg_parts(n))
        if sig in warmed:
            continue
        warmed.add(sig)
        qx = torch.zeros((m, k), dtype=torch.int8, device=device)
        xs = torch.ones((m,), dtype=torch.float32, device=device)
        sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
        strix_midm_iu8_v2_w4a8(qx, xs, sx, qw, ws, off, config=cfg)


def warm_up_strix_midm_iu8_v2_swiglu(
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    ms: tuple[int, ...] = _WARMUP_MS,
    single_rounds: tuple[bool, ...] = (False, True),
) -> None:
    """Precompile all active Strix mid-M iu8 v2 Fused SwiGLU kernels (`0` late JIT)."""
    n, groups = ws.shape
    k = groups * GROUP
    device = qw.device
    warmed: set[tuple] = set()
    for m in ms:
        cfg = pick_midm_config(m, n, k, swiglu=True)
        if cfg is None:
            continue
        gpw = _peak_quant_gpw(m, (n // 2) // GROUP)
        for sr in single_rounds:
            sig = (cfg, sr, gpw)
            if sig in warmed:
                continue
            warmed.add(sig)
            qx = torch.zeros((m, k), dtype=torch.int8, device=device)
            xs = torch.ones((m,), dtype=torch.float32, device=device)
            sx = torch.zeros((m, groups), dtype=torch.int32, device=device)
            strix_midm_iu8_v2_swiglu_quant(
                qx, xs, sx, qw, ws, off, single_round=sr, config=cfg
            )
